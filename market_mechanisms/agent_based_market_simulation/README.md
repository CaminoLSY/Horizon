# Agent-based market simulation: zero-intelligence and value traders in a double auction

![Horizon ABM architecture](../../assets/horizon-abm-architecture.svg)
*Heterogeneous traders, seeded session inputs, two independent engines (Rust/Rayon core and pure-Python reference), exact integer welfare accounting, and benchmark outputs.*

## Research question

How much allocative efficiency can an anonymous, decentralised continuous double auction achieve when traders are simple, myopic and own only private unit valuations? Gode and Sunder (1993) showed that budget-constrained zero-intelligence traders (ZI-C) already realise most of the available gains from trade, whereas unconstrained zero-intelligence traders (ZI-U) can violate their budgets and destroy individual and social surplus. This study rebuilds that contrast as a deterministic multi-agent market with exact integer accounting, then adds a `smart_value` trader that uses a public reference price band and a private surplus margin. The questions are:

1. Does ZI-C remain highly efficient and loss-free relative to ZI-U in a limit-order-book implementation with cancel-and-replace quoting?
2. Does replacing ZI-C or ZI-U traders with `smart_value` traders raise allocative efficiency and reduce downside risk?
3. Can an independent pure-Python reference reproduce the Rust/Rayon core exactly on every integer ledger and trade, and how large is the computational speed-up on identical pre-generated workloads?

This is a stylised computational-economics experiment with synthetic private values; it is not calibrated to any real market and makes no empirical forecast.

## Layout

| Path | Role |
|---|---|
| [`src/lob.rs`](src/lob.rs) | Integer price-time priority limit order book (`BTreeMap` levels, FIFO `VecDeque` queues, maker-price fills, cancel), Rust unit tests |
| [`src/agents.rs`](src/agents.rs) | Market parameters and validation, largest-remainder apportionment, quote rules, exact `i64` trader utility, Rust unit tests |
| [`src/sim.rs`](src/sim.rs) | Single-session simulation, welfare benchmark, exact ledgers and invariants, Rayon batch execution ordered by session, Rust tests |
| [`src/lib.rs`](src/lib.rs) | PyO3 extension `agent_based_market_simulation._core` (NumPy arrays, GIL released during batch runs) |
| [`src/agent_based_market_simulation/surplus.py`](src/agent_based_market_simulation/surplus.py) | Public parameters, weight validation, seeded input generator, independent welfare computation, exact public types |
| [`src/agent_based_market_simulation/reference.py`](src/agent_based_market_simulation/reference.py) | Independent pure-Python limit-order book and market simulator (imports no Rust extension) |
| [`src/agent_based_market_simulation/engine.py`](src/agent_based_market_simulation/engine.py) | Rust wrapper, parity checks, canonical SHA-256 batch digest |
| [`src/agent_based_market_simulation/analyze.py`](src/agent_based_market_simulation/analyze.py) | Config loading, per-session rows, mix/performance aggregation, Agg figures, atomic file writes |
| [`src/agent_based_market_simulation/benchmark.py`](src/agent_based_market_simulation/benchmark.py) | Benchmark CLI: statistics, parity anchors, matched-workload throughput, manifest and `code_pin` |
| [`configs/full.yaml`](configs/full.yaml), [`configs/smoke.yaml`](configs/smoke.yaml) | Full and smoke benchmark protocols |
| [`tests/`](tests/) | Pytest suites for exact parity, thread invariance, welfare, economic properties, validation and end-to-end benchmark outputs |
| `pyproject.toml`, `Cargo.toml`, `Cargo.lock` | Maturin/PyO3 mixed Rust+Python package metadata and locked dependencies |

## Model

### Market, preferences and first-best benchmark

A session is a single-period market for an indivisible unit asset with `N` traders (`N` even) split into `B = N/2` buyers (indices `0..B-1`) and `B` sellers (indices `B..N-1`). Each trader can trade at most one unit:

- Buyer `i` has private redemption value `v_i` in integer ticks; if filled at price `p`, utility is `v_i - p`, otherwise `0`.
- Seller `j` has private unit cost `c_j` in integer ticks; if filled at price `p`, utility is `p - c_j`, otherwise `0`.

Full configuration uses `N = 40`, `v_i ~ U_int[100, 200]`, `c_j ~ U_int[50, 150]`, price grid `[price_floor, price_cap] = [0, 300]`, `steps_per_trader = 2`, margin `M = value_margin = 6`, reference `R = reference_price = 125` and half-width `W = reference_half_width = 12`. `R = 125` is the public prior implied by the midpoint of mean buyer value `150` and mean seller cost `100`; it is not the realised equilibrium of each session. The smoke configuration uses `N = 20` with the same tick ranges and rules.

**First-best surplus.** Sort buyer values descending `v_(1) >= ... >= v_(B)` and seller costs ascending `c_(1) <= ... <= c_(B)`. Define

```text
k*  = #{ i in {1..B} : v_(i) > c_(i) }                    (strict positive marginal gain)
W*  = sum_{i=1..k*} (v_(i) - c_(i))                        (exact integer ticks)
```

Matching top `k` buyers with bottom `k` sellers yields total surplus `sum_{i=1..k} (v_(i) - c_(i))`, whose increments are non-increasing, so `k*` maximises first-best surplus and `W*` is the exact maximum total surplus. Zero-gain ties (`v_(i) = c_(i)`) are excluded by the strict inequality. Note that `k*` is the first-best **quantity**, not an upper bound on individually profitable trades: a market may execute more than `k*` trades at lower total surplus, but no feasible matching can exceed `W*`.

**Competitive-equilibrium price interval.** With one-indexed sorted values and costs:

```text
k* = 0:        [ v_(1), c_(1) ]                                           (no-trade price band)
0 < k* < B:    [ max(v_(k*+1), c_(k*)),  min(v_(k*), c_(k*+1)) ]
k* = B:        [ max(price_floor, c_(B)), min(price_cap, v_(B)) ]
```

Because the price grid is validated to contain all configured values and costs, the all-trade case is `[c_(B), v_(B)]`. At any price in the interval, exactly `k*` units clear the market (`v_(k*+1) <= p <= v_(k*)` and `c_(k*) <= p <= c_(k*+1)`). Hand-checked example: buyers `[90, 80, 70, 60]` and sellers `[40, 55, 65, 95]` give `k* = 3`, `W* = 50 + 25 + 5 = 80`, and interval `[max(60, 65), min(70, 95)] = [65, 70]`. Both the Rust core and the independent Python implementation are unit-tested on this and boundary cases (`k* = 0`, `k* = B`, zero-gain tie).

**Allocative efficiency and loss risk.** For every session:

```text
realized_surplus W = sum_i trader_utility_i                  (exact integer)
allocative_efficiency eta = W / W*                            (0.0 when W* = 0)
frac_negative_utility = #{i : utility_i < 0} / N
mean_spread = (sum of post-step quoted spreads) / (count of post-step two-sided books)
mean_exec_price = sum_exec_price / trades                     (0.0 when trades = 0)
```

### Population mixes and quota apportionment

The five configured mixes are `all_zi_c` (`1.0` ZI-C), `zi_c_value` (`0.5` ZI-C + `0.5` smart value), `all_value` (`1.0` smart value), `all_zi_u` (`1.0` ZI-U) and `zi_u_value` (`0.5` ZI-U + `0.5` smart value). Weights must be finite, non-negative, known kinds and sum to `1` within `1e-9`.

Each side receives `B` seats apportioned by the largest-remainder method: floor each `weight * B`, then give one extra seat to the largest fractional remainders, breaking exact ties by canonical kind order `zi_c`, then `zi_u`, then `smart_value`. The same quota is applied independently to buyers and sellers, so each side has exactly `B` traders and the total is `N`. Within each side, the multi-set of kinds is deterministically shuffled by the seeded generator. This avoids rounding drift and keeps population weights symmetric across the two sides.

### Trader rules (exact integer ticks)

Every configured limit price lies in `[price_floor, price_cap]`. At an active activation, the trader first cancels any own resting order, then observes the public best bid `b` and best ask `a` (if present) after that cancellation. `U_int[L, H]` denotes a uniform integer draw using a pre-generated `u` in `[0, 1)`:

```text
U_int[L, H] = L + floor(u * (H - L + 1)),  clipped to [L, H] for floating-point edges
```

The mapping uses only `u * span` followed by `floor`; both languages perform identical IEEE-754 double multiplication and integer truncation.

| Kind | Side | Quote rule | Individual utility guarantee |
|---|---|---|---|
| `zi_c` (budget/cost-constrained, price-improving) | Buyer | If a best bid `b` exists and `b + 1 <= v`: draw `p ~ U_int[max(price_floor, b + 1), v]`; otherwise `p ~ U_int[price_floor, v]` | `p <= v`, execution price `<= p`, so utility `v - exec >= 0` |
| `zi_c` | Seller | If a best ask `a` exists and `a - 1 >= c`: draw `p ~ U_int[c, min(price_cap, a - 1)]`; otherwise `p ~ U_int[c, price_cap]` | `p >= c`, execution price `>= p`, so utility `exec - c >= 0` |
| `zi_u` (unconstrained zero-intelligence) | Either | Draw `p ~ U_int[price_floor, price_cap]`, ignoring private value or cost | None; can buy above `v` or sell below `c`, giving negative utility |
| `smart_value` (reference-anchored) | Buyer | Let `X = v - M`. If `X < R - W`, abstain; otherwise quote `p = min(X, R + W)` | Active quote `p <= v - M` and `p >= R - W`, so if filled utility `>= M` |
| `smart_value` | Seller | Let `Y = c + M`. If `Y > R + W`, abstain; otherwise quote `p = max(Y, R - W)` | Active quote `p >= c + M`, so if filled utility `>= M` |

The `zi_c` rule is the price-improving budget-constrained ZI-C variant: a trader tries to improve the current touch by one tick when that stays within its own bound, and otherwise draws from the full budget-constrained range. `zi_u` reproduces Gode and Sunder's unconstrained contrast using the wide grid `[0, 300]`, which can exceed buyer values and fall below seller costs. `smart_value` is a stylistic extension, not a claim about a specific published agent: it only trades on the side of a public reference band that leaves its private margin `M`, so it abstains when its own bound is too far from the public reference. An abstaining trader submits no order (after cancelling its previous quote).

Policy and simulation parameters are validated in both Python and Rust: even `N >= 2`, `S >= 1`, non-negative floor, `price_cap > price_floor`, all values/costs inside the price grid, `v_min <= v_max`, `c_min <= c_max`, `M >= 0`, `W >= 0`, and `[R - W, R + W]` inside the price grid. Unknown kinds, malformed arrays, duplicate trader indices in a schedule row, non-finite or out-of-range uniforms and mismatched shapes return `ValueError` (or an error from the Rust core mapped to `ValueError`) rather than panicking.

### Seeded session inputs

One session's inputs are generated by `numpy.random.default_rng(seed)` (PCG64) in this fixed call order, part of the reproducibility contract:

1. `buyer_values = integers(v_min, v_max + 1, size=B)` and `seller_costs = integers(c_min, c_max + 1, size=B)`, both `int64`.
2. Buyer kind slots in canonical kind order `(zi_c, ..., zi_u, ..., smart_value, ...)`, then `permutation`; same for seller kind slots. Concatenate buyers then sellers into `kinds` (`int8` codes `0, 1, 2`).
3. For each round `r = 0..S-1`: `orders[r] = permutation(N)` (`int64`).
4. `uniforms = random((S*N, 4))` (`float64`). Column 0 drives all price draws; columns 1-3 keep a fixed stream layout for reproducibility and future rules.

`values` stores buyer values followed by seller costs. Valuations are drawn before kinds and schedules, so two mixes compared under the same seed and market parameters share identical private valuation vectors and uniform streams; only kind assignment differs.

### Session schedule, matching and spread accounting

The market runs `M = N * S` activation steps. For each round `r`, traders are visited in the order `orders[r][0..N-1]`; the flat uniform row at step `t = r*N + k` corresponds to that activation. The state transition at step `t` for trader `i` is:

1. If `i` is already filled (`qty == 1`), skip order generation (its prior resting order, if any, no longer exists). Spread is still measured after the step.
2. Otherwise, if `i` has a resting order, cancel it (one unit; counted in the order ledger).
3. Compute the quote from the current top of book after cancellation (table above). If `smart_value` abstains, no order is submitted.
4. Otherwise submit a unit limit order (`qty = 1`) with a new sequential order ID. A buy limit matches the lowest resting ask while `best_ask <= p`; a sell limit matches the highest resting bid while `best_bid >= p`. Within a price level execution follows FIFO time priority. Each execution occurs at the **resting maker's price**, removes the maker order, marks both traders filled, and updates exact cash and utility ledgers. Because quantities are one, an incoming order fills completely against at most one maker or rests its full unit at its limit price. Buyers and sellers are disjoint index sets, so self-trades are impossible.
5. After the step, if both best bid and best ask exist, add `best_ask - best_bid` to `spread_sum` and increment `spread_count`. The book is uncrossed after every step, so the quoted spread is strictly positive. `mean_spread = spread_sum / spread_count` if `spread_count > 0`, else `0.0`.

A resting order remains good-till-cancelled until its owner's next activation (cancel-and-replace), its owner fills, or the session ends. Each trader has at most one resting order.

### Exact accounting identities

All ledgers use `i64` integer ticks; no floating point enters prices, cash, utilities or welfare.

- **Trader cash:** buyer `cash_delta -= exec_price` on a fill; seller `cash_delta += exec_price`. At session end

  ```text
  sum_i cash_delta_i = 0                                         (cash conservation, exact)
  utility_i = v_i + cash_delta_i   (filled buyer; otherwise 0)
  utility_i = cash_delta_i - c_i   (filled seller; otherwise 0)
  realized_surplus W = sum_i utility_i = sum(filled buyer values) - sum(filled seller costs)
  ```

  Cash conservation (`sum cash_delta = 0`) is distinct from private-value surplus: utilities include valuations/costs, so `W` is real welfare, not cash. Every feasible set of trades satisfies `W <= W*`.

- **Per-order ledger (unit orders):** each submitted order starts with `initial = 1`, `remaining = 1`, `filled = 0`, `cancelled = 0`. A fill increments `filled` and decrements `remaining`; a cancel increments `cancelled` and decrements `remaining`. For every order, `remaining + filled + cancelled = initial = 1`; `remaining in {0, 1}`.
- **Aggregate order accounting:** each trade fills exactly two orders (one taker and one maker), so

  ```text
  submitted_orders = 2 * trades + cancelled_orders + resting_orders
  sum(ledger.filled) = 2 * trades
  sum(ledger.cancelled) = cancelled_orders
  sum(ledger.remaining) = resting_orders
  ```

  These identities are checked after every session in Rust, in the reference simulator and before benchmark outputs are written.

- **Welfare bound:** `realized_surplus <= max_surplus` is asserted on every session (Rust core, Python reference, and benchmark invariant report).

## Correctness and verification guarantees

- **Independent Python reference.** `reference.py` implements the price-time priority book, quote rules, order ledger, spread accounting and welfare benchmark from scratch without importing the Rust extension. Given identical inputs, both engines return bit-identical values for every field: `k_star`, `max_surplus`, `equilibrium_lower`, `equilibrium_upper`, `realized_surplus`, `trades`, `sum_exec_price`, `submitted_orders`, `cancelled_orders`, `resting_orders`, `spread_sum`, `spread_count`, `min_utility`, `negative_utility_count`, `cash_residual`, the full per-trader `utilities` vector, `cash_deltas`, every entry of the trade sequence (`trades_detail`) and every per-order ledger row (`order_ledger`). There are no approximate tolerances: equality is exact integer/list/tuple equality.
- **Canonical digest.** `digest_batch_result` hashes field names, shapes and little-endian `int64` bytes of all summary fields and utilities with SHA-256. It is identical across Rust thread counts, between Rust and Python, and on every repeated benchmark mode; the manifest records per-mix statistics digests and the performance-workload digest.
- **Rayon determinism.** Independent sessions are distributed over a Rayon thread pool, and indexed parallel collection preserves session order. Single-thread and multi-thread results are bit-identical for any thread count. There is no randomness in the core beyond the supplied arrays.
- **Economic invariants.** Tests assert `W <= W*` and exact cash conservation on every recorded run; ZI-C and smart-value traders never have negative utility; ZI-U exhibits positive loss-making incidence with strictly lower mean efficiency; and ZI-C's high efficiency relative to ZI-U holds robustly on fixed seed blocks.
- **Input robustness.** Malformed parameters, weights, arrays, schedules, uniforms, shapes and configs raise `ValueError` instead of panicking or silently coercing.
- **Benchmark abort-on-mismatch.** The benchmark re-runs the independent Python reference on the first `parity_replications` sessions of every mix (50 per mix in the full protocol), checks all fields, re-executes detailed trade/ledger traces on `trace_sessions_per_mix` sessions per mix (3 in full), and aborts before writing a passing manifest on any mismatch. Every timed performance mode is also checked against the Python result and digest.

## Benchmark protocol

[`configs/full.yaml`](configs/full.yaml) defines the full protocol; [`configs/smoke.yaml`](configs/smoke.yaml) is a fast end-to-end local check (`N = 20`, `50` statistical sessions per mix, all 50 parity-checked, smaller performance workload).

- **Statistical Monte Carlo:** five mixes × `R = 1,000` independent sessions = `5,000` sessions of `N = 40` traders × `S = 2` steps (`80` order steps per session; `400,000` order steps total). Seeds for mix index `m` and replication `r` are `42 + 1,000,003 * m + r`. Sessions are generated once and simulated on Rust/Rayon (`threads = 4`); exact per-session rows are written to `session_summary.csv`, and every per-mix mean, Monte Carlo standard error (`std(ddof=1)/sqrt(R)`) and 95% CI half-width (`1.96 * SE`) is computed from those rows into `mix_summary.csv`.
- **Parity/trace checks:** `50` sessions per mix (`250` sessions) are recomputed by the independent Python reference and compared field-by-field including utilities; `3` detailed sessions per mix (`15` sessions) also compare complete trade sequences, cash deltas and per-order ledgers.
- **Matched-workload throughput:** a separate workload of `500` sessions × (`N = 80` traders × `S = 8` steps = `640` steps/session) = `320,000` order steps uses a mixed population (`zi_c 0.5`, `zi_u 0.25`, `smart_value 0.25`) so all quote branches are exercised. All session inputs are generated once outside the timed region. The timed operation is one complete batch engine call, including matching, ledgers and summary/utility construction. Python receives nested Python lists prepared outside timing and runs its pure-Python reference loop; Rust receives contiguous NumPy arrays, validates inputs, releases the GIL and runs Rayon for each configured thread count `[1, 4, 8, 16]`. Each mode gets `warmup = 1` untimed call and `repetitions = 5` timed calls (`time.perf_counter`). Every mode is measured directly on all `500` sessions (no extrapolation); `performance_trials.csv` stores raw wall times and `performance_summary.csv` stores median, quartiles, IQR, throughput (sessions/s and steps/s) and speedup versus Python. Input generation, CSV/JSON/PNG I/O and parity checks are excluded. Timings are machine- and load-dependent; statistical welfare outputs are deterministic for the stored seeds.

**Outputs written by the benchmark CLI** (atomically, via sibling temp file + `fsync` + `os.replace`):

| File | Content |
|---|---|
| `session_summary.csv` | One auditable row per simulated session: mix, seed, exact `max_surplus`, `realized_surplus`, `allocative_efficiency`, trades, `k_star`, execution-price and spread moments, utility/loss fields, order-accounting counts, cash residual, equilibrium interval bounds |
| `mix_summary.csv` | Per-mix means, Monte Carlo SEs, 95% CI half-widths, minima/maxima, mean equilibrium bounds, max absolute cash residual and surplus-bound flag, all re-derivable from `session_summary.csv` |
| `performance_summary.csv`, `performance_trials.csv` | Per-mode median/quartiles/IQR/throughput/speedup and raw repetition timings for the matched Python vs Rust workload |
| `allocative_efficiency_by_mix.png` | Mean allocative efficiency by mix with 95% CI error bars and first-best reference line at 1.0 |
| `surplus_and_loss_distributions.png` | Left: per-session efficiency boxplots by mix; right: mean share of traders with negative utility and 95% CI |
| `simulation_throughput.png` | Median steps/s on log scale for Python reference and Rust 1/4/8/16 threads with IQR error bars and speedup labels |
| `manifest.json` | Config, seed, git commit/dirty state, platform/package/Rust versions, invariant and parity records, digest values, output list and `code_pin` (SHA-256 of sources, `Cargo.lock`, `pyproject.toml`, configs; repository-relative POSIX paths) |

## Key results

1,000 sessions per mix (mean ± 95% CI half-width) and quiet-machine matched throughput (5 timed repetitions over 320,000 pre-generated steps per workload):

| Mix | Allocative efficiency `W/W*` (95% CI) | Negative-utility share | Mean spread (ticks) |
|---|---:|---:|---:|
| `all_zi_c` | 0.9410 ± 0.0021 | 0.0000 | 29.63 |
| `zi_c_value` | 0.9512 ± 0.0024 | 0.0000 | 35.58 |
| `all_value` | 0.9633 ± 0.0025 | 0.0000 | 3.68 |
| `all_zi_u` | 0.7991 ± 0.0053 | 0.3300 | 90.25 |
| `zi_u_value` | 0.8660 ± 0.0040 | 0.1548 | 78.29 |

| Mode | Median (s) [IQR] | Throughput (steps/s) | Speedup vs. Python |
|---|---:|---:|---:|
| `python_reference` | 0.2659 [0.0036] | 1,203,679 | 1.00× |
| `rust` | 0.0157 [0.0002] | 20,370,229 | 16.92× |
| `rust` | 0.0045 [0.0002] | 70,562,293 | 58.62× |
| `rust` | 0.0027 [0.0002] | 117,143,170 | 97.32× |
| `rust` | 0.0024 [0.0003] | 132,647,987 | 110.20× |

![allocative_efficiency_by_mix.png](results/allocative_efficiency_by_mix.png)

![simulation_throughput.png](results/simulation_throughput.png)

![surplus_and_loss_distributions.png](results/surplus_and_loss_distributions.png)

Per-session data (5,000 rows) in `results/session_summary.csv`; `manifest.json` records `code_pin`.

## Reproduce

Requirements: Python >= 3.10, NumPy, pandas, matplotlib, PyYAML, a Rust toolchain (stable) and `maturin >= 1.7, < 2` (declared as the PEP 517 build backend). From the repository root:

```bash
# Non-editable wheel build and install of this study (requires Rust; does not affect other studies)
python -m pip install ./market_mechanisms/agent_based_market_simulation

# Python tests (exact parity, thread invariance, welfare, economics, validation, end-to-end smoke)
pytest -q market_mechanisms/agent_based_market_simulation

# Rust checks from the study directory
cd market_mechanisms/agent_based_market_simulation
cargo fmt --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --locked

# Fast smoke benchmark (synthetic data, no downloads)
python -m agent_based_market_simulation.benchmark --config configs/smoke.yaml --output results_smoke

# Full benchmark: writes results/ (statistics, parity records, figures, manifest)
python -m agent_based_market_simulation.benchmark --config configs/full.yaml --output results
```

The package builds an extension module `agent_based_market_simulation._core` from `src/lib.rs` with PyO3 `0.30`, NumPy `0.30` and Rayon `1.12`. Editable installs require a virtual environment (`maturin develop`); plain `pip install <study-dir>` builds a regular wheel. The CLI resolves the study and repository roots from the current working directory (run from the study directory or repository root) so the manifest never contains machine-specific absolute paths. Re-running the full command overwrites the tracked outputs atomically; compare `manifest.json` and `code_pin` to identify the code version that produced them.

## Limitations

- **Stylised private-value double auction, not empirical order flow.** Values and costs are independent uniform integer draws; traders are symmetric within a side, risk-neutral, myopic and have unit demand with no inventory, capital constraints, learning across sessions, or correlated/heterogeneous distributions beyond kind. Real markets have persistent private information, multi-unit orders, latency, fees and strategic timing.
- **No claim of external validity or optimal mechanism design.** Efficiency is measured relative to simulated private valuations (`W*` from the realised draws of each session), not to any real-world welfare benchmark. The first-best benchmark is a theoretical upper bound for feasible matchings under these preferences.
- **`smart_value` is a stylised benchmark agent.** It is a reference-band, margin-taking rule using a fixed public reference `R = 125`, not a Bayesian equilibrium solver or a learned agent. It never loses money when filled, but it can under-trade when the realised equilibrium is far from `R`; with only two activation slots per trader, quotes are coarse and `all_value` efficiency is high but well below 100%. It also abstains (no order) rather than posting a loss-making quote.
- **Simplified order-book microstructure.** All orders are unit size and good-till-cancelled, each trader has at most one resting order (cancel-and-replace on activation), there is no hidden liquidity, partial fills, pro-rata priority or exchange latency, and the activation schedule is synchronous, shuffled round-robin rather than a continuous-time arrival process. The Rust LOB itself is tested on multi-unit sweeps and partial remainders, but the market simulation submits unit orders only. Spread is a post-step quoted spread whenever both sides exist, including skipped filled-trader activations; it is not a trade-weighted effective spread.
- **Fixed horizon and population parameters.** The headline protocol uses `S = 2` steps per trader (`80` steps per 40-trader session) so that ZI-C remains high but incomplete while differences across behavioural mixes are measurable; longer horizons and larger populations are supported by configuration but were not the pre-registered full protocol. Monte Carlo standard errors quantify finite-sample uncertainty across sessions, not across alternative model specifications.
- **Throughput is a narrow engine measurement on one shared machine.** Timings exclude input generation, file I/O, figure rendering and parity checking by design; they include one batch engine call with summary/utility construction, Python list inputs for the reference and NumPy input/output conversion plus validation for the Rust path. Absolute numbers depend on CPU, thread count, load, compiler and Python version; relative medians and IQRs are the meaningful output, and shared-machine timings are indicative rather than a dedicated quiet-box benchmark.
- **Parity scope.** Exact parity is verified on configured sessions and detailed traces, not by a formal proof over all possible integer inputs. Uniform draws require finite `u in [0, 1)` and integer prices within the validated bounds; very large parameters can overflow `i64` and are rejected by validation.

## Citations

- Gode, D. K., & Sunder, S. (1993). Allocative Efficiency of Markets with Zero-Intelligence Traders: Market as a Partial Substitute for Individual Rationality. *Journal of Political Economy*, 101(1), 119-137.
- Smith, V. L. (1962). An Experimental Study of Competitive Market Behavior. *Journal of Political Economy*, 70(2), 111-137.
- Farmer, J. D., & Foley, D. (2009). The economy needs agent-based modelling. *Nature*, 460(7256), 685-686.

The budget-constrained versus unconstrained zero-intelligence contrast is motivated by Gode and Sunder's double-auction experiments; the `smart_value` rule, integer limit-order-book implementation, exact welfare accounting and Rust/Python reference pair are specific to this study.

## 中文摘要

本研究构建了一个**连续双向拍卖（限价订单簿）多智能体市场模拟**，用于回答“去中心化匿名市场在交易者仅掌握私人价值且行为简单时能实现多高配置效率”这一计算经济学问题。市场中有 `N` 个交易者（买卖双方各 `N/2`，每人最多交易 1 单位），买方拥有私人赎回价值 `v_i`，卖方拥有私人成本 `c_j`，均以整数 tick 表示。基准配置为 `N=40`、每位交易者 2 次报价机会（共 80 步），买方价值来自 `U_int[100,200]`、卖方成本来自 `U_int[50,150]`。

交易者分为三类：**ZI-C（受预算/成本约束的零智力交易者）**在自身价值或成本内随机报价并尝试改善最优买卖价，成交后个体效用必非负；**ZI-U（无约束零智力）**忽略自身价值/成本，在整个价格区间 `[0,300]` 内随机报价，因此可能亏损；**smart_value** 以公开参考价 `R=125` 为中心、在带宽 `[R-W, R+W]` 内结合自身价值与边际收益 `M` 报价，若无法保留边际收益则弃权。种群权重通过最大余数法精确分配为买卖两侧的整数配额，随机种子驱动估值、类型排列、逐轮激活顺序与均匀随机数流，输入生成顺序固定可复现。

每次激活时，未成交交易者先撤销自己的挂单，再按规则提交 1 单位限价单；订单簿严格按**价格-时间优先**撮合，成交价为**挂单方（maker）价格**。全部价格、现金、效用和订单账本使用 `i64` 整数，因而满足精确的**现金守恒**（`sum(cash_delta)=0`）、逐订单账本恒等式（`remaining + filled + cancelled = 1`）与汇总订单恒等式（`submitted = 2*trades + cancelled + resting`）。研究从每场实际的 `v_i, c_j` 精确计算第一最优交易量 `k*`、最大总剩余 `W*`（按买方价值降序、卖方成本升序配对，只纳入 `v_(i) > c_(i)` 的严格正边际）及竞争均衡价格区间，并定义配置效率 `η = W/W*`（任何可行交易组合均满足 `W <= W*`，核心、参考实现与基准测试均逐场断言）、亏损交易者比例、平均报价价差等指标。

软件上采用 **Rust（PyO3 + Rayon）与纯 Python 参考实现双引擎**：Rust 核在整数订单簿中执行撮合与账本核算，并按独立市场种子用 Rayon 并行；Python 参考实现不导入 Rust 扩展，独立实现同一套规则，对每个子集的全部汇总字段、逐交易者效用、完整成交序列和逐订单账本进行**精确整数相等**核对；线程数变化不改变任何输出，规范 SHA-256 摘要保持不变。基准包含五类交易者组合（全 ZI-C、ZI-C+smart_value、全 smart_value、全 ZI-U、ZI-U+smart_value）的确定性蒙特卡洛统计（全量每组合 1000 场）、精确一致性核对，以及同一预生成工作负载（500 场 × 80 交易者 × 8 步 = 320,000 步）上 Python 参考与 Rust 1/4/8/16 线程的吞吐对比。全部结果由 `session_summary.csv` 等原始数据表支撑，具体数值与图见上方“Key results”及 `RESULTS.md`。

局限性：这是私人价值、单位需求、同质均匀分布的程式化双向拍卖，并非真实订单流校准；smart_value 是固定参考带的规则型基准智能体，不等同于贝叶斯均衡或学习型策略；每名交易者每次仅提交 1 单位限价单且最多一笔挂单，采用同步乱序轮转激活，忽略真实市场中的延迟、多单位订单、手续费与策略性择时；吞吐数字是单机引擎批处理测量，绝对值随硬件、负载与线程数变化，仅相对中位数与 IQR 有解释意义。
