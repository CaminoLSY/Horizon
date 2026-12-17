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


class ExperimentVisualizer:
    """Plots summarizing cumulative reward, selection distribution, and model scores."""

    def __init__(self, experiment: RollingWindowExperiment) -> None:
        self.exp = experiment
        self.results = experiment._compute_summary()["summary"]

    def plot_cumulative_reward(self, save_path: str | None = None) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        methods = ["Oracle", "Linear TS", "Simple TS", "Random", "Always-LGB"]
        colors = ["#9b59b6", "#2ecc71", "#3498db", "#95a5a6", "#e74c3c"]
        styles = ["--", "-", "-", "--", ":"]
        for method, color, style in zip(methods, colors, styles):
            if method in self.results:
                cum = self.results[method]["cumulative_reward"]
                axes[0].plot(range(len(cum)), cum, label=method, color=color, linestyle=style, linewidth=2)
        axes[0].set_xlabel("Window")
        axes[0].set_ylabel("Cumulative Reward")
        axes[0].set_title("Cumulative Reward")
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        if "Oracle" in self.results:
            oracle_r = self.results["Oracle"]["reward_history"]
            for method, color in [("Linear TS", "#2ecc71"), ("Simple TS", "#3498db"), ("Random", "#95a5a6")]:
                if method in self.results:
                    regret = np.cumsum(np.array(oracle_r) - np.array(self.results[method]["reward_history"]))
                    axes[1].plot(range(len(regret)), regret, label=method, color=color, linewidth=2)
        axes[1].set_xlabel("Window")
        axes[1].set_ylabel("Cumulative Regret")
        axes[1].set_title("Regret vs Oracle")
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

    def plot_selection_distribution(self, save_path: str | None = None) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        methods, x, width = ["Linear TS", "Simple TS", "Random"], np.arange(3), 0.25
        for i, method in enumerate(methods):
            vals = [self.results[method]["selection_counts"][n] for n in MODEL_NAMES]
            axes[0].bar(x + i * width, vals, width, label=method)
        axes[0].set_xticks(x + width)
        axes[0].set_xticklabels(["LR", "LightGBM", "MLP"])
        axes[0].set_xlabel("Model")
        axes[0].set_ylabel("Count")
        axes[0].set_title("Selection Distribution")
        axes[0].legend()
        axes[0].grid(alpha=0.3, axis="y")
        sels = self.results["Linear TS"]["selection_history"]
        colors = {0: "#3498db", 1: "#2ecc71", 2: "#e74c3c"}
        for w, s in enumerate(sels):
            axes[1].scatter(w, s, c=colors[s], s=100)
        for arm, color in colors.items():
            axes[1].scatter([], [], c=color, label=["LR", "LightGBM", "MLP"][arm], s=100)
        axes[1].set_xlabel("Window")
        axes[1].set_ylabel("Selected")
        axes[1].set_yticks([0, 1, 2])
        axes[1].set_yticklabels(["LR", "LightGBM", "MLP"])
        axes[1].set_title("Linear TS Over Time")
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

    def plot_model_performance(self, save_path: str | None = None) -> None:
        fig, ax = plt.subplots(figsize=(14, 6))
        windows = [wr["window"] for wr in self.exp.window_results]
        colors = ["#3498db", "#2ecc71", "#e74c3c"]
        labels = {"logistic_regression": "LR", "lightgbm": "LightGBM", "mlp": "MLP"}
        for name, color in zip(MODEL_NAMES, colors):
            rewards = [wr["model_rewards"][name] for wr in self.exp.window_results]
            ax.plot(windows, rewards, marker="o", label=labels[name], color=color, linewidth=2)
        ax.set_xlabel("Window")
        ax.set_ylabel("Reward")
        ax.set_title("Model Performance")
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

    def plot_context_weights(self, save_path: str | None = None) -> None:
        weights = self.exp.methods["Linear TS"].get_context_weights()
        if not weights:
            return
        labels_4d = ["high_risk", "high_volume", "cost_sensitive", "intercept"]
        fig, ax = plt.subplots(figsize=(10, 5))
        n_features = len(list(weights.values())[0])
        x, width, colors = np.arange(n_features), 0.25, ["#3498db", "#2ecc71", "#e74c3c"]
        for i, (name, weight) in enumerate(weights.items()):
            ax.bar(x + i * width, weight, width, label=name.replace("_", " ").title(), color=colors[i])
        ax.set_xticks(x + width)
        ax.set_xticklabels(labels_4d if n_features == 4 else CONTEXT_FEATURES[:n_features])
        ax.set_ylabel("Weight")
        ax.set_title("Linear TS Context Weights")
        ax.legend()
        ax.axhline(0, color="black", linewidth=0.5)
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()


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
        if not self.scenarios:
            self.classify_scenarios()
        types = ["Normal", "High-Risk", "High-Volume", "Cost-Sensitive"]
        matrix, valid = [], []
        for t in types:
            wins = [s for s in self.scenarios if s["primary"] == t]
            if wins:
                valid.append(t)
                matrix.append([np.mean([w["model_rewards"][m] for w in wins]) for m in MODEL_NAMES])
        if not matrix:
            return
        fig, ax = plt.subplots(figsize=(10, 6))
        im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto")
        ax.set_xticks(range(3))
        ax.set_xticklabels(["LR", "LGB", "MLP"])
        ax.set_yticks(range(len(valid)))
        ax.set_yticklabels(valid)
        ax.set_title("Average Reward by Scenario")
        plt.colorbar(im, label="Reward")
        for i, row in enumerate(matrix):
            best_idx = int(np.argmax(row))
            for j, val in enumerate(row):
                ax.text(
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontweight="bold" if j == best_idx else "normal",
                    color="white" if abs(val) > 0.5 else "black",
                )
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()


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
