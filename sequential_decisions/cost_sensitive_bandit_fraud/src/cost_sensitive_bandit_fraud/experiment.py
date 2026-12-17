"""Rolling-window evaluation of scenario-aware model selection for fraud detection."""

from __future__ import annotations

import datetime as dt
import json
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .bandits import (
    AlwaysBestBaseline,
    MABModelSelector,
    OracleBaseline,
    RandomBaseline,
    RoundRobinBaseline,
    compute_interpretability_score,
    compute_reward,
    extract_context,
    get_bayes_threshold,
    get_scenario_from_context,
)
from .config import (
    CONTEXT_FEATURES,
    MODEL_NAMES,
    default_config,
)
from .model_trainer import ModelTrainer, get_model_size_bytes
from .preprocessing import FraudDataPreprocessor
from .synthetic import make_synthetic_transactions
from .utils import Timer, ensure_dir, save_results, save_window_details, set_global_seed


def select_threshold_min_cost(y_true: np.ndarray, y_proba: np.ndarray, c_fn: float, c_fp: float) -> float:
    """Select the probability threshold minimizing empirical misclassification cost."""
    if y_true is None or y_proba is None:
        return 0.5
    y_true, y_proba = np.asarray(y_true).astype(int), np.asarray(y_proba)
    n = len(y_true)
    if n == 0 or n != len(y_proba):
        return 0.5
    order = np.argsort(-y_proba, kind="mergesort")
    p_sorted, y_sorted = y_proba[order], y_true[order]
    pos, neg = (y_sorted == 1).astype(np.int64), (y_sorted == 0).astype(np.int64)
    cum_pos, cum_neg = np.cumsum(pos), np.cumsum(neg)
    total_pos = int(cum_pos[-1])
    if total_pos == 0:
        return 1.0
    if total_pos == n:
        return 0.0
    _, first_idx, counts = np.unique(p_sorted, return_index=True, return_counts=True)
    last_idx = first_idx + counts - 1
    fp, fn = cum_neg[last_idx], total_pos - cum_pos[last_idx]
    costs = (fn * c_fn + fp * c_fp) / max(n, 1)
    return float(p_sorted[last_idx[int(np.argmin(costs))]])


class RollingWindowExperiment:
    """Train on a rolling window, test on the following days, update every selector."""

    def __init__(self, data: pd.DataFrame, config: dict[str, Any] | None = None) -> None:
        self.config = config or default_config()
        self.exp_cfg = self.config["experiment"]
        self.preprocess_cfg = self.config["preprocess"]
        self.model_cfg = self.config["model"]
        self.data = data.copy()
        self.data["day"] = self.data["TransactionDT"] // 86400
        self.min_day, self.max_day = int(self.data["day"].min()), int(self.data["day"].max())
        self.window_results: list[dict[str, Any]] = []
        self.methods: dict[str, Any] = {}

    def _initialize_methods(self, reward_config: dict[str, Any]) -> None:
        seed = self.exp_cfg["random_seed"]
        warmup = self.exp_cfg["warmup_rounds"]
        ctx_dim = self.exp_cfg["context_dim"]
        n_arms = len(MODEL_NAMES)
        self.methods = {
            "Linear TS": MABModelSelector("linear", ctx_dim, reward_config, warmup_rounds=warmup, seed=seed),
            "Simple TS": MABModelSelector("simple", ctx_dim, reward_config, warmup_rounds=warmup, seed=seed + 1),
            "Random": RandomBaseline(n_arms=n_arms, seed=seed + 2, reward_config=reward_config),
            "RoundRobin": RoundRobinBaseline(n_arms=n_arms, reward_config=reward_config),
            "Always-LR": AlwaysBestBaseline(0, reward_config=reward_config),
            "Always-LGB": AlwaysBestBaseline(1, reward_config=reward_config),
            "Always-MLP": AlwaysBestBaseline(2, reward_config=reward_config),
            "Oracle": OracleBaseline(n_arms=n_arms, reward_config=reward_config),
        }
        if self.exp_cfg.get("prefit_context_normalizer", False):
            self._fit_context_normalizers()

    def _fit_context_normalizers(self) -> None:
        contexts = []
        train_days = self.exp_cfg["train_days"]
        test_days = self.exp_cfg["test_days"]
        for w in range(self.exp_cfg["n_windows"]):
            train_start = self.min_day + w * test_days
            train_end = train_start + train_days
            if train_end > self.max_day:
                break
            mask = (self.data["day"] >= train_start) & (self.data["day"] < train_end)
            if mask.any():
                contexts.append(extract_context(self.data[mask]))
        if contexts:
            arr = np.array(contexts)
            for name in ("Linear TS", "Simple TS"):
                self.methods[name].fit_context_normalizer(arr)

    def run(self, reward_config: dict[str, Any] | None = None, verbose: bool = True) -> dict[str, Any]:
        reward_cfg = reward_config or self.config["reward"]
        train_days = self.exp_cfg["train_days"]
        val_days = self.exp_cfg.get("val_days", 7)
        if train_days <= val_days:
            raise ValueError(f"train_days ({train_days}) must be > val_days ({val_days})")
        set_global_seed(self.exp_cfg["random_seed"])
        self._initialize_methods(reward_cfg)
        self.window_results = []
        bayes_threshold = get_bayes_threshold(reward_cfg["c_fn"], reward_cfg["c_fp"])
        test_days, n_windows = self.exp_cfg["test_days"], self.exp_cfg["n_windows"]
        if verbose:
            print(
                f"Experiment: train={train_days}d, test={test_days}d, windows={n_windows}, "
                f"threshold={bayes_threshold:.4f}, days={self.min_day}-{self.max_day}"
            )
        for w in range(n_windows):
            train_start = self.min_day + w * test_days
            train_end = train_start + train_days
            test_end = train_end + test_days
            if test_end > self.max_day:
                break
            wr = self._run_single_window(w, train_start, train_end, test_end, bayes_threshold, reward_cfg, verbose)
            if not wr.get("skipped"):
                self.window_results.append(wr)
        if not self.window_results:
            raise RuntimeError("No complete rolling windows could be evaluated; check the data range.")
        return self._compute_summary()

    def _run_single_window(
        self,
        w: int,
        train_start: int,
        train_end: int,
        test_end: int,
        bayes_threshold: float,
        reward_config: dict[str, Any],
        verbose: bool,
    ) -> dict[str, Any]:
        val_days = self.exp_cfg.get("val_days", 7)
        subtrain_end = train_end - val_days
        subtrain_mask = (self.data["day"] >= train_start) & (self.data["day"] < subtrain_end)
        val_mask = (self.data["day"] >= subtrain_end) & (self.data["day"] < train_end)
        test_mask = (self.data["day"] >= train_end) & (self.data["day"] < test_end)
        train_data_full = self.data[(self.data["day"] >= train_start) & (self.data["day"] < train_end)]
        subtrain_data, val_data, test_data = (
            self.data[subtrain_mask],
            self.data[val_mask],
            self.data[test_mask],
        )
        use_val = len(subtrain_data) > 0 and len(val_data) > 0
        if not use_val:
            subtrain_data = train_data_full
        y_subtrain = subtrain_data["isFraud"].values
        if len(np.unique(y_subtrain)) < 2 and use_val:
            subtrain_data = train_data_full
            y_subtrain = subtrain_data["isFraud"].values
            use_val = False
        if len(subtrain_data) == 0 or len(test_data) == 0:
            return {"window": w, "skipped": True, "reason": "empty_data"}
        if len(np.unique(y_subtrain)) < 2:
            return {"window": w, "skipped": True, "reason": "single_class"}

        context = extract_context(train_data_full)
        scenario = get_scenario_from_context(context)
        y_test = test_data["isFraud"].values
        if verbose:
            print(
                f"Window {w} [{scenario}]: train={train_start}-{train_end}, test={train_end}-{test_end}, "
                f"n_train={len(subtrain_data)}, n_test={len(test_data)}, "
                f"fraud_train={y_subtrain.mean():.2%}, fraud_test={y_test.mean():.2%}"
            )

        prep_tree = FraudDataPreprocessor(self.preprocess_cfg)
        prep_deep = FraudDataPreprocessor(self.preprocess_cfg)
        X_subtrain, _ = prep_tree.fit_transform(subtrain_data, model_type="tree")
        X_test, _ = prep_tree.transform(test_data, model_type="tree")
        X_val = prep_tree.transform(val_data, model_type="tree")[0] if use_val else None
        X_subtrain_scaled, _ = prep_deep.fit_transform(subtrain_data, model_type="deep")
        X_test_scaled, _ = prep_deep.transform(test_data, model_type="deep")
        X_val_scaled = prep_deep.transform(val_data, model_type="deep")[0] if use_val else None

        trainer_seed = int(self.exp_cfg["random_seed"]) + w
        trainer = ModelTrainer(config=self.model_cfg, seed=trainer_seed)
        n_workers = self.exp_cfg.get("n_workers_model", 1) if self.exp_cfg.get("parallel", False) else 1
        trainer.train_all(
            X_subtrain,
            y_subtrain,
            X_train_scaled=X_subtrain_scaled,
            verbose=verbose,
            n_workers=n_workers,
            parallel_threshold=self.exp_cfg.get("parallel_threshold", 20000),
        )

        c_fn, c_fp = reward_config["c_fn"], reward_config["c_fp"]
        predictions, inference_times = {}, {}
        for name in MODEL_NAMES:
            X_use = X_test_scaled if name in ("logistic_regression", "mlp") else X_test
            y_proba, inf_time = trainer.predict_proba_timed(name, X_use)
            inference_times[name] = inf_time
            if use_val and X_val is not None:
                X_val_use = X_val_scaled if name in ("logistic_regression", "mlp") else X_val
                t_star = select_threshold_min_cost(
                    val_data["isFraud"].values, trainer.predict_proba(name, X_val_use), c_fn, c_fp
                )
            else:
                t_star = bayes_threshold
            predictions[name] = {"y_proba": y_proba, "threshold": t_star, "y_pred": (y_proba >= t_star).astype(int)}

        model_rewards: dict[str, float] = {}
        model_details: dict[str, Any] = {}
        model_interp: dict[str, Any] = {}
        actual_meta_map: dict[str, dict[str, float]] = {}
        n_test_samples = len(test_data)
        for name in MODEL_NAMES:
            meta = dict(self.model_cfg[name]["meta"])
            meta["training_cost"] = trainer.training_times[name]
            meta["inference_cost"] = inference_times[name]
            actual_meta_map[name] = meta
            reward, details = compute_reward(
                y_test, predictions[name]["y_pred"], meta, reward_config, context=context, n_samples=n_test_samples
            )
            model_rewards[name], model_details[name] = reward, details
            model_interp[name] = compute_interpretability_score(trainer.models[name], name)
        model_sizes = {n: get_model_size_bytes(trainer.models[n], n) for n in MODEL_NAMES}

        selections = {}
        self.methods["Oracle"].set_all_rewards(model_rewards)
        for method_name, method in self.methods.items():
            arm, model_name = method.select_model(context)
            method.update(
                arm,
                y_test,
                predictions[model_name]["y_pred"],
                actual_meta_map[model_name],
                context,
                n_samples=n_test_samples,
            )
            selections[method_name] = model_name
        if verbose:
            best = max(model_rewards, key=model_rewards.get)
            cost_info = ", ".join(
                f"{n[:3]}:{trainer.training_times[n]:.2f}s/{inference_times[n] * 1000:.1f}ms" for n in MODEL_NAMES
            )
            print(f"  best={best}, linear_ts={selections['Linear TS']}, oracle={selections['Oracle']}")
            print(f"    costs: {cost_info}")
        return {
            "window": w,
            "train_start": train_start,
            "train_end": train_end,
            "test_end": test_end,
            "n_train": len(train_data_full),
            "n_test": len(test_data),
            "fraud_rate_train": float(train_data_full["isFraud"].mean()),
            "fraud_rate_test": float(y_test.mean()),
            "context": context.copy(),
            "scenario": scenario,
            "model_rewards": model_rewards,
            "model_details": model_details,
            "model_interpretability": model_interp,
            "model_sizes": model_sizes,
            "model_thresholds": {n: predictions[n]["threshold"] for n in MODEL_NAMES},
            "selections": selections,
            "train_times": trainer.training_times,
            "inference_times": inference_times,
        }

    def _compute_summary(self) -> dict[str, Any]:
        summary: dict[str, Any] = {}
        for name, method in self.methods.items():
            s = method.get_summary()
            summary[name] = {
                "total_reward": s["total_reward"],
                "avg_reward": s["avg_reward"],
                "selection_counts": s["selection_counts"],
                "cumulative_reward": method.get_cumulative_reward().tolist(),
                "reward_history": list(method.reward_history),
                "selection_history": list(method.selection_history),
            }
        best_per_window = [max(wr["model_rewards"], key=wr["model_rewards"].get) for wr in self.window_results]
        summary["oracle"] = {
            "best_per_window": best_per_window,
            "best_counts": {n: best_per_window.count(n) for n in MODEL_NAMES},
        }
        return {"summary": summary, "windows": self.window_results}


NAVY = "#1B365D"
TEAL = "#2A7B6F"
TERRA = "#C85A32"
AMBER = "#D49A2A"
SLATE = "#7A869A"
INK = "#0F172A"
MUTED = "#64748B"
SPINE = "#475569"
GRID = "#E2E8F0"


def _apply_plot_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.85,
        "xtick.color": SPINE,
        "ytick.color": SPINE,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "text.color": INK,
        "axes.labelcolor": INK,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })


def _style_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)


class ExperimentVisualizer:
    """Plots summarizing cumulative reward, selection distribution, and model scores."""

    def __init__(self, experiment: RollingWindowExperiment) -> None:
        self.exp = experiment
        self.results = experiment._compute_summary()["summary"]

    def plot_cumulative_reward(self, save_path: str | None = None) -> None:
        _apply_plot_style()
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1), facecolor="#FFFFFF")
        for ax in axes:
            _style_axis(ax, grid_axis="y")

        methods = [
            ("Oracle", "#475569", "--", 1.7),
            ("Linear TS", NAVY, "-", 2.3),
            ("Simple TS", TEAL, "-", 1.9),
            ("Random", SLATE, "--", 1.6),
            ("Always-LGB", TERRA, ":", 1.8),
        ]
        n_windows = 0
        cum_endpoints: list[tuple[str, float, str]] = []
        for method, color, style, lw in methods:
            if method in self.results:
                cum = self.results[method]["cumulative_reward"]
                n_windows = max(n_windows, len(cum))
                axes[0].plot(range(len(cum)), cum, label=method, color=color, linestyle=style, linewidth=lw, zorder=3)
                cum_endpoints.append((method, float(cum[-1]), color))

        if n_windows > 0 and cum_endpoints:
            min_gap = max(abs(min(v for _, v, _ in cum_endpoints)) * 0.06, 1.5)
            cum_endpoints.sort(key=lambda item: item[1], reverse=True)
            placed_y: list[float] = []
            for name, val, col in cum_endpoints:
                y_pos = val
                if placed_y and (placed_y[-1] - y_pos) < min_gap:
                    y_pos = placed_y[-1] - min_gap
                placed_y.append(y_pos)
                axes[0].text(
                    n_windows - 1 + 0.6, y_pos, f"{name} ({val:.1f})",
                    va="center", ha="left", fontsize=8.4, color=col,
                    fontweight="bold" if name == "Linear TS" else "normal",
                )
            axes[0].set_xlim(-0.8, n_windows - 1 + max(9.5, n_windows * 0.24))

        axes[0].set_xlabel("Rolling evaluation window", fontsize=9.5, labelpad=6)
        axes[0].set_ylabel("Cumulative reward (higher is better)", fontsize=9.5, labelpad=6)
        axes[0].set_title("Cumulative reward across windows", loc="left", fontsize=10.5, fontweight="bold", pad=8)

        regret_endpoints: list[tuple[str, float, str]] = []
        if "Oracle" in self.results:
            oracle_r = np.array(self.results["Oracle"]["reward_history"], dtype=float)
            regret_curves: dict[str, np.ndarray] = {}
            for method, color, ls, lw in [
                ("Linear TS", NAVY, "-", 2.3),
                ("Simple TS", TEAL, "-", 1.9),
                ("Random", SLATE, "--", 1.7),
            ]:
                if method in self.results:
                    regret = np.cumsum(oracle_r - np.array(self.results[method]["reward_history"], dtype=float))
                    regret_curves[method] = regret
                    axes[1].plot(range(len(regret)), regret, label=method, color=color, linestyle=ls, linewidth=lw, zorder=3)
                    regret_endpoints.append((method, float(regret[-1]), color))
            if "Linear TS" in regret_curves and "Random" in regret_curves:
                axes[1].fill_between(
                    range(len(oracle_r)), regret_curves["Linear TS"], regret_curves["Random"],
                    color=TEAL, alpha=0.10, zorder=1,
                )
                mid_x = int(len(oracle_r) * 0.85)
                if len(oracle_r) > 5 and regret_curves["Random"][mid_x] > regret_curves["Linear TS"][mid_x]:
                    axes[1].text(
                        mid_x, 0.5 * (regret_curves["Random"][mid_x] + max(regret_curves["Linear TS"][mid_x], regret_curves.get("Simple TS", regret_curves["Linear TS"])[mid_x])),
                        "regret saved", fontsize=8.0, color=TEAL, ha="center", va="center",
                    )

        if n_windows > 0 and regret_endpoints:
            max_reg = max(abs(v) for _, v, _ in regret_endpoints)
            min_gap = max(max_reg * 0.08, 0.5)
            regret_endpoints.sort(key=lambda item: item[1], reverse=True)
            placed_y = []
            for name, val, col in regret_endpoints:
                y_pos = val
                if placed_y and (placed_y[-1] - y_pos) < min_gap:
                    y_pos = placed_y[-1] - min_gap
                placed_y.append(y_pos)
                axes[1].text(
                    n_windows - 1 + 0.6, y_pos, f"{name} ({val:.1f})",
                    va="center", ha="left", fontsize=8.4, color=col,
                    fontweight="bold" if name == "Linear TS" else "normal",
                )
            axes[1].set_xlim(-0.8, n_windows - 1 + max(8.5, n_windows * 0.22))

        axes[1].set_xlabel("Rolling evaluation window", fontsize=9.5, labelpad=6)
        axes[1].set_ylabel("Cumulative regret vs. Oracle", fontsize=9.5, labelpad=6)
        axes[1].set_title("Cumulative regret relative to Oracle", loc="left", fontsize=10.5, fontweight="bold", pad=8)

        fig.suptitle(
            f"Online cost-sensitive model selection ({n_windows} rolling windows)",
            x=0.015, ha="left", y=1.03, fontsize=11.5, fontweight="bold", color=INK,
        )
        fig.text(
            0.015, 0.96,
            "Linear Thompson Sampling adapts classifier choice across scenario shifts",
            ha="left", fontsize=9, color=MUTED,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        if save_path:
            fig.savefig(save_path, dpi=240, bbox_inches="tight", facecolor="#FFFFFF", pad_inches=0.14)
        plt.close(fig)

    def plot_selection_distribution(self, save_path: str | None = None) -> None:
        _apply_plot_style()
        fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0), facecolor="#FFFFFF")
        for ax in axes:
            _style_axis(ax, grid_axis="y")

        methods_cfg = [("Linear TS", NAVY), ("Simple TS", TEAL), ("Random", SLATE)]
        x, width = np.arange(3), 0.24
        for i, (method, col) in enumerate(methods_cfg):
            vals = [self.results[method]["selection_counts"][n] for n in MODEL_NAMES]
            axes[0].bar(x + (i - 1) * width, vals, width, label=method, color=col, alpha=0.90, zorder=3)
            for xi, v in zip(x, vals):
                axes[0].text(xi + (i - 1) * width, v + 0.5, str(v), ha="center", va="bottom", fontsize=8.0, color=INK)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(["LR", "LightGBM", "MLP"], fontsize=9.5)
        axes[0].set_xlabel("Candidate classifier", fontsize=9.5, labelpad=6)
        axes[0].set_ylabel("Window selections", fontsize=9.5, labelpad=6)
        axes[0].set_ylim(0, max(max(self.results[m]["selection_counts"][n] for n in MODEL_NAMES) for m, _ in methods_cfg) + 5)
        axes[0].set_title("Selection counts by selector", loc="left", fontsize=10.5, fontweight="bold", pad=22)
        axes[0].legend(loc="upper left", bbox_to_anchor=(0.0, 1.09), ncol=3, frameon=False, fontsize=8.8)

        sels = self.results["Linear TS"]["selection_history"]
        colors = {0: NAVY, 1: TEAL, 2: TERRA}
        axes[1].step(range(len(sels)), sels, where="mid", color=GRID, linewidth=1.0, zorder=1)
        for w, s in enumerate(sels):
            axes[1].scatter(w, s, c=colors[s], s=55, edgecolors="#FFFFFF", linewidths=0.6, zorder=3)
        axes[1].set_xlabel("Rolling evaluation window", fontsize=9.5, labelpad=6)
        axes[1].set_ylabel("Selected classifier", fontsize=9.5, labelpad=6)
        axes[1].set_yticks([0, 1, 2])
        axes[1].set_yticklabels(["LR", "LightGBM", "MLP"], fontsize=9.5)
        axes[1].set_ylim(-0.4, 2.4)
        axes[1].set_title("Linear TS selection trajectory", loc="left", fontsize=10.5, fontweight="bold", pad=22)

        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=240, bbox_inches="tight", facecolor="#FFFFFF", pad_inches=0.14)
        plt.close(fig)

    def plot_model_performance(self, save_path: str | None = None) -> None:
        _apply_plot_style()
        fig, ax = plt.subplots(figsize=(10.2, 4.1), facecolor="#FFFFFF")
        _style_axis(ax, grid_axis="y")
        windows = [wr["window"] for wr in self.exp.window_results]
        specs = [
            ("logistic_regression", "LR", NAVY, "-", "o"),
            ("lightgbm", "LightGBM", TEAL, "--", "s"),
            ("mlp", "MLP", TERRA, "-.", "^"),
        ]
        for name, label, color, ls, marker in specs:
            rewards = [wr["model_rewards"][name] for wr in self.exp.window_results]
            ax.plot(
                windows, rewards, label=label, color=color, linestyle=ls, linewidth=1.8,
                marker=marker, markersize=3.8, markeredgecolor="#FFFFFF", markeredgewidth=0.5, zorder=3,
            )
        ax.set_xlabel("Rolling evaluation window", fontsize=9.5, labelpad=6)
        ax.set_ylabel("Per-window reward (higher is better)", fontsize=9.5, labelpad=6)
        ax.set_title("Candidate classifier rewards across windows", loc="left", fontsize=11, fontweight="bold", pad=22)
        ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.09), ncol=3, frameon=False, fontsize=9)
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=240, bbox_inches="tight", facecolor="#FFFFFF", pad_inches=0.14)
        plt.close(fig)

    def plot_context_weights(self, save_path: str | None = None) -> None:
        _apply_plot_style()
        weights = self.exp.methods["Linear TS"].get_context_weights()
        if not weights:
            return
        labels_4d = ["High risk", "High volume", "Cost sensitive", "Intercept"]
        fig, ax = plt.subplots(figsize=(8.6, 4.2), facecolor="#FFFFFF")
        _style_axis(ax, grid_axis="y")
        n_features = len(list(weights.values())[0])
        x, width, colors = np.arange(n_features), 0.24, [NAVY, TEAL, TERRA]
        for i, (name, weight) in enumerate(weights.items()):
            ax.bar(x + (i - 1) * width, weight, width, label=name.replace("_", " ").title(), color=colors[i], alpha=0.90, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(labels_4d if n_features == 4 else CONTEXT_FEATURES[:n_features], fontsize=9.5)
        ax.set_ylabel("Posterior mean weight", fontsize=9.5, labelpad=6)
        ax.set_title("Linear TS posterior context weights", loc="left", fontsize=11, fontweight="bold", pad=22)
        ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.09), ncol=3, frameon=False, fontsize=9)
        ax.axhline(0, color=SPINE, linewidth=0.8, zorder=1)
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=240, bbox_inches="tight", facecolor="#FFFFFF", pad_inches=0.14)
        plt.close(fig)


class ScenarioAnalysis:
    """Average reward per scenario and best model counts."""

    SCENARIO_DISPLAY = {
        "high_risk": "High-Risk",
        "high_volume": "High-Volume",
        "cost_sensitive": "Cost-Sensitive",
        "normal": "Normal",
    }

    def __init__(self, experiment: RollingWindowExperiment) -> None:
        self.exp = experiment
        self.scenarios: list[dict[str, Any]] = []

    def classify_scenarios(self) -> list[dict[str, Any]]:
        self.scenarios = []
        for wr in self.exp.window_results:
            s = wr.get("scenario", "normal")
            self.scenarios.append(
                {
                    "window": wr["window"],
                    "primary": self.SCENARIO_DISPLAY.get(s, s.title()),
                    "scenario_key": s,
                    "model_rewards": wr["model_rewards"],
                    "best": max(wr["model_rewards"], key=wr["model_rewards"].get),
                }
            )
        return self.scenarios

    def plot_scenario_heatmap(self, save_path: str | None = None) -> None:
        _apply_plot_style()
        if not self.scenarios:
            self.classify_scenarios()
        types = ["Normal", "High-Risk", "High-Volume", "Cost-Sensitive"]
        matrix, valid = [], []
        for t in types:
            wins = [s for s in self.scenarios if s["primary"] == t]
            if wins:
                valid.append(f"{t} (n={len(wins)})")
                matrix.append([np.mean([w["model_rewards"][m] for w in wins]) for m in MODEL_NAMES])
        if not matrix:
            return
        arr = np.array(matrix, dtype=float)
        vmin, vmax = float(arr.min()), float(arr.max())
        mid = 0.5 * (vmin + vmax)
        fig, ax = plt.subplots(figsize=(7.2, 4.2), facecolor="#FFFFFF")
        im = ax.imshow(arr, cmap="YlGnBu_r", aspect="auto")
        ax.set_xticks(range(3))
        ax.set_xticklabels(["LR", "LightGBM", "MLP"], fontsize=9.5)
        ax.set_yticks(range(len(valid)))
        ax.set_yticklabels(valid, fontsize=9.5)
        ax.set_title("Mean per-window reward by scenario (bold = row best)", loc="left", fontsize=10.8, fontweight="bold", pad=10)
        cbar = fig.colorbar(im, ax=ax, shrink=0.88)
        cbar.set_label("Mean reward (less negative is better)", fontsize=9)
        for i, row in enumerate(matrix):
            best_idx = int(np.argmax(row))
            for j, val in enumerate(row):
                ax.text(
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    fontweight="bold" if j == best_idx else "normal",
                    color="#FFFFFF" if val < mid else INK,
                )
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=240, bbox_inches="tight", facecolor="#FFFFFF", pad_inches=0.14)
        plt.close(fig)


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "unknown"


def _git_commit(cwd: Path | None = None) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def write_manifest(
    output_dir: Path,
    config: dict[str, Any],
    config_path: str | None,
    summary: dict[str, Any],
    n_windows: int,
) -> Path:
    """Write a small provenance file next to the result tables and figures."""
    methods = {
        name: {
            "avg_reward": float(values["avg_reward"]),
            "total_reward": float(values["total_reward"]),
            "selection_counts": values["selection_counts"],
        }
        for name, values in summary.items()
        if name != "oracle"
    }
    manifest = {
        "study": "cost_sensitive_bandit_fraud",
        "config": Path(config_path).name if config_path else "default",
        "config_path": str(config_path) if config_path else None,
        "command": f"python -m cost_sensitive_bandit_fraud.cli --config {config_path or '<default>'}",
        "date_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": _git_commit(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {
            pkg: _package_version(pkg)
            for pkg in ("numpy", "pandas", "scikit-learn", "lightgbm", "matplotlib", "pyyaml")
        },
        "seed": config["experiment"]["random_seed"],
        "data_mode": config["experiment"].get("data_mode", "csv"),
        "n_windows": n_windows,
        "methods": methods,
    }
    path = ensure_dir(output_dir) / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def run_pipeline(
    config: dict[str, Any],
    output_dir: str | Path | None = None,
    save_figures: bool | None = None,
    verbose: bool = True,
    config_path: str | None = None,
) -> dict[str, Any]:
    """Run the rolling-window experiment and save tables, figures, and a manifest."""
    exp_cfg = config["experiment"]
    out_dir = Path(output_dir if output_dir is not None else exp_cfg.get("output_dir", "results"))
    save_figs = save_figures if save_figures is not None else bool(exp_cfg.get("save_figures", True))
    set_global_seed(exp_cfg["random_seed"])

    if exp_cfg.get("data_mode", "csv") == "synthetic":
        data = make_synthetic_transactions(**exp_cfg.get("synthetic", {}))
        if verbose:
            print(f"Synthetic data: {data.shape[0]} rows, {data.shape[1]} cols")
    else:
        data_path = Path(exp_cfg.get("data_path", "data/train_transaction.csv"))
        if not data_path.exists():
            raise FileNotFoundError(
                f"Data file not found: {data_path}. Download the IEEE-CIS train_transaction.csv "
                "into data/ or use configs/smoke.yaml."
            )
        if verbose:
            print(f"Loading data: {data_path}")
        data = pd.read_csv(data_path)
        if verbose:
            print(f"Data loaded: {data.shape[0]} rows, {data.shape[1]} cols")

    exp = RollingWindowExperiment(data, config)
    with Timer("Experiment", verbose=verbose):
        result = exp.run(verbose=verbose)
    summary = result["summary"]

    if save_figs:
        ensure_dir(out_dir)
        viz = ExperimentVisualizer(exp)
        scenario = ScenarioAnalysis(exp)
        scenario.classify_scenarios()
        viz.plot_cumulative_reward(str(out_dir / "cumulative_reward.png"))
        viz.plot_selection_distribution(str(out_dir / "selection_distribution.png"))
        viz.plot_model_performance(str(out_dir / "model_performance.png"))
        scenario.plot_scenario_heatmap(str(out_dir / "scenario_heatmap.png"))
        viz.plot_context_weights(str(out_dir / "context_weights.png"))
        save_results(summary, out_dir)
        save_window_details(exp.window_results, CONTEXT_FEATURES, MODEL_NAMES, out_dir)
    write_manifest(out_dir, config, config_path, summary, len(exp.window_results))
    if verbose:
        print(f"Saved results to: {out_dir}")
    return {"experiment": exp, "summary": summary, "windows": exp.window_results, "out_dir": out_dir}
