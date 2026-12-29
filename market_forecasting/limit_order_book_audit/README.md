# Limit order book and hash-chained audit trail

![Horizon LOB architecture](../../assets/horizon-lob-architecture.svg)
*Rust price-time priority matching core and the independent Python auditor that re-executes the same trace.*

## Question

Can a standard price-time priority limit order book be built from exact integer arithmetic in a Rust core (PyO3 extension, GIL released per batch), and can every processed event be bound into a SHA-256 hash chain that an independent pure-Python reference engine reproduces byte for byte? The study is deliberately an engineering and verification exercise: the order flow is synthetic, and no forecasting, alpha or market-truth claim is made.

## Layout

| Path | Role |
|---|---|
| `Cargo.toml`, `Cargo.lock`, `src/lib.rs` | PyO3 extension `_core` (module `limit_order_book_audit._core`), columnar NumPy input, GIL release |
| `src/book.rs` | `OrderBook`: `BTreeMap` price levels + FIFO `VecDeque` queues, per-order ledger, invariants, Rust unit tests |
| `src/hash_chain.rs` | Canonical binary encoding and rolling SHA-256 chain (`sha2`), Rust unit tests |
| `src/limit_order_book_audit/reference.py` | Pure-Python reference engine and reference hash chain (standard library only: `hashlib`, `struct`, `deque`, `bisect`) |
| `src/limit_order_book_audit/engine.py` | Python wrapper `OrderBookEngine`, `to_columns`, and the independent auditor `verify_chain` |
| `src/limit_order_book_audit/synthetic.py` | Seeded synthetic order-flow generator (`numpy.random.default_rng`) with named profiles (`baseline`, `cancel_stress`) |
| `src/limit_order_book_audit/benchmark.py` | Benchmark CLI (2×2 engine × hash-chain grid, micro-batch tail latency), figures and manifest with `code_pin` hashes |
| `src/limit_order_book_audit/io_utils.py` | Crash-safe atomic writes (sibling temp file, `fsync`, `os.replace`) |
| `tests/` | Matching, parity, hash-chain, tamper, conservation, validation, determinism, profile, matched-metric, atomic-write and benchmark smoke tests |
| `configs/smoke.yaml`, `configs/full.yaml` | Benchmark grids (profiles, trace sizes, repetitions, micro-batch latency settings) |

## Matching semantics and complexity

- **Prices are integer ticks** (`i64`, positive; conceptually 1 tick = 0.01 currency unit, but the unit is arbitrary). **Quantities** are positive `i64`. **Order IDs** are positive `u64` and unique across all submitted limit orders: reusing an ID — whether the original order is resting, filled or cancelled — is rejected with `ValueError` in Python and an error (never a panic) in Rust. No floating-point value ever enters matching.
- **Events** are rows `(event_type, order_id, side, price_ticks, qty)`:
  - `Limit`: `event_type = 1`, `side` 0 = buy / 1 = sell, `price_ticks > 0`, `qty > 0`.
  - `Cancel`: `event_type = 2`, `side = -1`, `price_ticks = 0`, `qty = 0`; only `order_id` is used.
  - `seq` is the strictly increasing input index `0, 1, ...`. Columnar inputs and 5-tuples are positional; explicit `seq` values (6-tuples `(seq, event_type, order_id, side, price_ticks, qty)` or dicts carrying `seq`) must equal the next expected index, otherwise `ValueError` ("non-monotonic seq").
- **Batch input (Rust fast path)**: five parallel one-dimensional `numpy.int64` arrays, either as a dict with keys `event_type, order_id, side, price_ticks, qty` or as a 5-tuple of arrays. Contiguous arrays are read zero-copy through `PyReadonlyArray1<i64>`; non-contiguous views are copied once. Dicts, 5-tuples and 6-tuples of events are also accepted and parsed under the GIL before the Rust loop runs inside `Python::detach` (GIL released).
- **Matching rule**: a buy limit matches while `best_ask <= price_ticks`; a sell limit matches while `best_bid >= price_ticks`. Trades execute at the **resting maker's price** (price priority), and at one price level the FIFO queue decides which maker fills first (time priority). The unfilled remainder of the incoming order rests at its own limit price. Because every marketable part trades immediately, `best_bid < best_ask` holds whenever both sides are non-empty after every event.
- **Cancel rule**: cancelling a resting order removes its full remaining quantity (`cancelled_qty = remaining`); cancelling an unknown, already filled or already cancelled ID is a deterministic no-op recorded with `cancelled_qty = 0` rather than an error, so replayed or imperfectly informed streams stay aligned. IDs are never reused.
- **Atomic validation**: a whole batch is validated (field domains, column lengths, sequence arithmetic, duplicate IDs across the batch and against previously seen IDs, cumulative quantity overflow) before any state is mutated, so a `ValueError` leaves the engine unchanged.

Data structures and honest complexity (P = active distinct price levels, V = price levels visited while matching one order, F = fills produced by that order, q_level = resting orders at one price level):

- Bids: `BTreeMap<Reverse<i64>, VecDeque<Order>>`; asks: `BTreeMap<i64, VecDeque<Order>>`. `first_key_value()` yields the highest bid / lowest ask in `O(log P)` tree descent (not `O(1)`).
- **Limit order**: `O((V + 1) log P + F)`. Each visited level costs a `first_key_value` and, when emptied, a `BTreeMap::remove` (`O(log P)`); each fill pops or decrements the front of a `VecDeque` in `O(1)` amortized; resting a remainder is one `BTreeMap` entry lookup plus `push_back` (`O(log P)`). When an order sweeps a single price level this is `O(log P + F)`; sweeping many levels pays `O(log P)` per level crossed.
- **Cancel**: an auxiliary `HashMap<order_id, (side, price_ticks)>` locates the level in `O(1)`, then `VecDeque::remove(position)` shifts the entries behind the cancelled order: `O(q_level)`, plus `O(log P)` if the level becomes empty. Cancel is therefore **not** `O(1)` worst case; with bounded depth per level it is fast in practice, but a level holding thousands of resting orders makes cancellation linear in that queue length.
- **Per-order ledger**: `order_id -> {initial_qty, remaining_resting, filled, cancelled}`. For every order, `remaining_resting + filled + cancelled == initial_qty`, and `filled <= initial_qty`. Each trade adds its quantity to **both** the maker's and the taker's own `filled` quantity, so the per-order filled total equals `2 * total_traded_qty` (traded volume counted once per fill). Global counters satisfy `total_limit_qty_submitted == total_filled_qty + total_open_resting_qty + total_cancelled_qty` (`qty_residual == 0`) after every event in `O(1)`.
- **Memory**: `O(submitted orders + active levels + resting orders)`, plus collected output when `collect=True`.

## Hash-chain audit trail

### Canonical message layout (version 1)

`chain_0 = SHA256(b"horizon-lob-audit-v1")` (32 raw bytes; hex `11b126cb0ecfb40b6104d9d472a17aa372ea3cfbfbd8628557e7cdb89468e1ff`). For each processed event `i` (0-based `seq`), the canonical message `msg_i` is little-endian throughout:

| Offset | Field | Type | Bytes |
|---:|---|---|---:|
| 0 | `seq` | `u64` LE | 8 |
| 8 | `event_tag` | `u8` (`1` = limit, `2` = cancel) | 1 |
| 9 | `side` | `u8` (`0` buy, `1` sell, `0xFF` cancel) | 1 |
| 10 | `price_ticks` | `i64` LE | 8 |
| 18 | `qty` | `i64` LE | 8 |
| 26 | `order_id` | `u64` LE | 8 |
| 34 | `num_fills` | `u32` LE | 4 |
| 38 | `fills[k]` (execution order) | `maker_order_id u64`, `taker_order_id u64`, `price_ticks i64`, `qty i64`, all LE | 32 each |
| `38 + 32 * num_fills` | `cancelled_qty` | `u64` LE | 8 |

A message is `46 + 32 * num_fills` bytes. Cancel events carry `side = 0xFF`, `price_ticks = 0`, `qty = 0`, no fills and `cancelled_qty` equal to the removed resting quantity (0 for a no-op). Limit events carry `cancelled_qty = 0`. The chain is

```text
chain_{i+1} = SHA256(chain_i || msg_i)
```

with raw 32-byte digests concatenated; Python displays digests as 64 lowercase hex characters. `seq` is inside the message, so swapping two events — even two orders that both produce no fills — changes `chain_{i+1}`.

The Rust implementation (`sha2::Sha256` in `src/hash_chain.rs`) and the Python reference (`struct.pack` + `hashlib.sha256` in `reference.py`) implement this layout independently. The tests assert that the lists of per-event hex digests and the final head are identical for a deterministic burst trace and seeded synthetic traces (both profiles), and re-derive the whole chain a third time from `int.to_bytes` + `hashlib`. `OrderBookEngine(hash_chain=False)` and `ReferenceEngine(hash_chain=False)` run the same matching core without absorbing messages: `process_batch` returns `(records, [], "")`, `current_chain_hex` is `""`, and collected records carry `chain_hash = ""`; with hashing disabled neither engine calls its SHA-256 routine or encodes a canonical message (asserted in tests by monkeypatching both away). This isolates the exact cost of the audit trail in the benchmark and lets the 2×2 design compare Python and Rust under matched hash-chain conditions.

### Verification and threat model

`verify_chain(events, chain_hashes, fills=None, *, final_chain_hex=None) -> int | None` is the independent auditor. It never calls the Rust engine: it re-executes the original input `events` from scratch with the pure-Python `ReferenceEngine` and recomputes every fill, every `cancelled_qty` and every intermediate digest. It then compares the claimed log (`chain_hashes`, plus `fills` as a flat list of `(seq, maker, taker, price, qty)`, a per-event nested list, or the engine's record list) and returns the index of the first mismatch, or `None` when the entire claimed log matches.

- **What is detected**: an edited fill quantity or price; reordered fills inside a multi-fill event; reordered input events (first swapped index); a modified input field against an unmodified log; a claimed log shorter than the input trace (first missing index); a claimed log or flat fill list longer than the trace, or a forged trailing digest (reported at `len(events)`); a forged final head (`len(events)`).
- **What the guarantee means**: for a fixed anchor digest `h_N` obtained out of band (committed to a repository, timestamped, signed, or published), any other trace/log pair with the same head would require a SHA-256 collision or second preimage; the hash chain is a standard collision-resistance assumption on the 256-bit digest, not a formal proof.
- **What it does not mean**: without an external anchor, someone who can rewrite the whole log can recompute a self-consistent chain for a different trace, including truncating the tail — the chain is tamper-evident relative to an anchored head, not tamper-proof on its own. Re-execution verification trusts the verifier's own reference implementation, not the engine under audit. Most importantly, the chain attests only that the engine logged these outputs for these input events; it does **not** prove that the input events reflect real market activity, that the matching rules match a particular venue's rulebook, or that the operator did not fabricate events before hashing.

## Reproduce

Requirements: Python >= 3.10, a Rust toolchain (tested with `rustc 1.101.0`, MSVC toolchain on Windows; stable on Linux/macOS) and `maturin >= 1.7, < 2` (declared as the PEP 517 build backend, so `pip install` builds the wheel).

```bash
# From the repository root: non-editable wheel build (requires Rust + network for build backend)
python -m pip install ./market_forecasting/limit_order_book_audit

# Python tests (includes cross-language parity, tamper and 10,000-event conservation tests)
pytest -q market_forecasting/limit_order_book_audit

# Rust checks (from the study directory)
cd market_forecasting/limit_order_book_audit
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test

# Benchmarks (synthetic data, no downloads)
python -m limit_order_book_audit.benchmark --config configs/smoke.yaml --output results_smoke
python -m limit_order_book_audit.benchmark --config configs/full.yaml --output results
```

Editable installs of this mixed Rust/Python project require a virtual environment (`maturin develop` / `pip install -e .`); plain `pip install <dir>` works with a system Python because it builds a regular wheel. CI (`.github/workflows/ci.yml`) installs this study non-editably and runs the Rust steps; `.github/workflows/cross-platform.yml` repeats the LOB test-suite on Ubuntu, Windows and macOS (weekly and on demand) to check that the SHA-256 chain is byte-identical across platforms. `python scripts/check.py` at the repository root runs lint, Rust checks and all study tests locally.

**Benchmark protocol** (`configs/full.yaml`): seeded synthetic order flow (`seed = 42`), two order-flow profiles (`baseline`, `cancel_stress`), trace sizes `N ∈ {100_000, 1_000_000}`, 1 warm-up run and 3 measured repetitions per cell and mode (fresh engine per repetition, identical pre-generated input arrays reused). Order-flow generation and NumPy-to-list conversion are **not** timed; engine processing is. All four modes run with `collect=False` (matching and hashing run in full, per-event Python output objects are not materialised), forming a complete 2×2 factorial grid (engine × SHA-256 chain):

| Mode | Engine | SHA-256 chain | Input representation |
|---|---|---|---|
| `python_nohash` | pure-Python `ReferenceEngine(hash_chain=False)` | off (no digest/message work) | pre-converted Python `int` lists |
| `python_hashchain` | pure-Python `ReferenceEngine(hash_chain=True)` | on | pre-converted Python `int` lists |
| `rust_nohash` | Rust `OrderBookEngine(hash_chain=False)` | off | zero-copy `numpy.int64` columns, GIL released |
| `rust_hashchain` | Rust `OrderBookEngine(hash_chain=True)` | on | zero-copy `numpy.int64` columns, GIL released |

Only matched hash-chain conditions are compared. For a given profile and trace length `N`:

- `speedup_matching_only = median_sec(python_nohash) / median_sec(rust_nohash)` = `throughput(rust_nohash) / throughput(python_nohash)` (pure matching; neither side hashes). Filled on the `rust_nohash` summary row.
- `speedup_with_hash_chain = median_sec(python_hashchain) / median_sec(rust_hashchain)` = `throughput(rust_hashchain) / throughput(python_hashchain)` (both sides build the full SHA-256 chain). Filled on the `rust_hashchain` summary row.
- `hash_overhead_pct` per engine = `(median_sec(engine, hash=True) / median_sec(engine, hash=False) - 1) * 100` = `(throughput(engine, nohash) / throughput(engine, hash) - 1) * 100`, i.e. the relative wall-time cost of the audit trail inside Python and inside Rust separately (carried on both rows of that engine).
- `matched_speedup_vs_python` is `1.0` on Python rows and equals the matched speedup above on the corresponding Rust row. Cross-condition ratios (for example unhashed Rust vs. hashed Python) are not reported as speedups.

Reported per configuration: median and interquartile-range wall time, throughput (events/s), fills/s, median latency per event, matched speedups, per-engine hash overhead and `hash_delta_us_per_event` (hash-on minus hash-off median time per event for that engine). Outputs are written atomically (`io_utils.py`): `lob_benchmark_summary.csv`, `lob_benchmark_trials.csv`, `lob_tail_latency_summary.csv`, `lob_tail_latency_trials.csv`, `manifest.json` (CPU model, OS, Python, NumPy/pandas/matplotlib, `rustc`/`cargo`, locked `pyo3`/`numpy`/`sha2` crate versions, seed, config, git commit, UTC timestamp, matched-metric definitions, cross-engine parity records keyed by `<profile>:n=<N>` and `<profile>:latency_n=<N>`, and a `code_pin` map of SHA-256 hashes over the Rust sources, `Cargo.lock`, Python reference/engine/synthetic/benchmark modules and both config files) and the figures `lob_throughput.png`, `lob_overhead_and_latency.png` and `lob_tail_latency.png`. For every trace the benchmark asserts that all four modes agree exactly on trade count, traded/filled/cancelled quantities, open orders, best bid/ask and quantity residual, that both hash-chain modes end on the same 64-hex chain head, and that both no-hash modes report an empty chain; any mismatch raises and aborts the run.

**Order-flow profiles** (`synthetic.py`, `PROFILES`; deterministic seeded `numpy.random.default_rng(seed)`):

| Parameter | `baseline` (original generator) | `cancel_stress` |
|---|---|---|
| Event mix | 70% limit / 30% cancel | 50% limit / 50% cancel |
| Aggressive share of limits | 50%, crossing opposite touch by 0–2 ticks (`cross_offsets = 3`) | 2%, priced at opposite touch with 0 extra ticks (`cross_offsets = 1`) |
| Passive share of limits | 50%, touch minus offset 0–3 ticks (`touch_offsets = 4`) | 98%, touch minus offset 0–1 ticks (`touch_offsets = 2`) |
| Block orders | 2% in qty 101–500 | none |
| Regular quantity | lognormal(2.3, 0.75) rounded and clipped to 1–100 | same |
| Mid-price | ±1 tick mean-reverting step every event, drift `(target - mid) / 4000` clamped to ±0.45 | fixed at `start_price_ticks` on every event |
| Cancel target | uniform random id from the active pool of recent limit ids (bounded by `max_recent_pool = 50_000`; the picked id is removed from the pool) | same pool rule at a 50% cancel rate |

The `baseline` profile is byte-identical to the original generator (guarded by a SHA-256 regression test). `cancel_stress` concentrates all passive flow on four price levels (`mid ± 1`, `mid ± 2`) with a 50% cancel rate; because cancels pick uniformly from the active pool of recent limits and every limit adds to a queue, resting FIFO queues behave like a reflected random walk that thickens with trace length on those four levels instead of dispersing across the book, exercising the documented `O(q_level)` cancellation cost (Rust `VecDeque::remove` memmove vs. the Python reference's linear position scan and `list` delete). Both profiles use the same seed (`42`) but separate generators, and the first `k` events of an `N`-event trace equal a `k`-event trace for the same profile and seed.

**Micro-batch tail latency**: for each profile a trace of `latency_events = 300_000` events (`seed = 42`) is generated once and sliced into fixed `latency_chunk_events = 2_000` event slices (150 slices per pass). Each mode runs 1 untimed warm-up pass and then `latency_passes = 2` timed passes, with a fresh engine per pass, processing all slices sequentially through the normal `process_batch(slice, collect=False)` call (Rust releases the GIL inside the same wrapper call, so per-slice Python wrapper/validation overhead applies identically to all four modes). Every slice timing (`time.perf_counter` around the call) is saved in `lob_tail_latency_trials.csv` (`slice_sec`, `slice_ms`, `us_per_event = slice_sec / slice_size * 1e6`). P50/P95/P99 are computed with `numpy.percentile` linear interpolation over all timed slices per profile and mode (2 passes × 150 slices = 300 slices per mode) in `lob_tail_latency_summary.csv`, reported both as slice milliseconds (`p50_slice_ms`, `p95_slice_ms`, `p99_slice_ms`) and as microseconds per event (`p50_us_per_event`, `p95_us_per_event`, `p99_us_per_event = slice_percentile_seconds / chunk_events * 1e6`). These are micro-batch systems measurements that include per-slice Python wrapper/validation overhead, not exchange colocation or per-order gateway latency.

## Benchmark results

AMD Ryzen 9 5950X (`seed = 42`, 3 timed repetitions after 1 warm-up; 300 timed micro-batch slices per mode/profile of 2,000 events each).

| Profile | N | Python (no hash) ev/s | Python (chain) ev/s | Rust (no hash) ev/s | Rust (chain) ev/s | No-hash speedup | With-chain speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 100,000 | 584,715 | 288,553 | 4,532,414 | 2,770,075 | 7.75× | 9.60× |
| baseline | 1,000,000 | 329,603 | 192,362 | 3,574,524 | 2,335,623 | 10.84× | 12.14× |
| cancel_stress | 100,000 | 518,232 | 293,777 | 6,172,344 | 3,463,839 | 11.91× | 11.79× |
| cancel_stress | 1,000,000 | 277,318 | 188,532 | 3,901,909 | 2,567,560 | 14.07× | 13.62× |

| Profile | Mode | P50 µs/event | P95 µs/event | P99 µs/event |
|---|---|---:|---:|---:|
| baseline | python_nohash | 1.763 | 2.274 | 3.179 |
| baseline | python_hashchain | 3.773 | 4.642 | 5.446 |
| baseline | rust_nohash | 0.197 | 0.244 | 2.182 |
| baseline | rust_hashchain | 0.332 | 0.403 | 2.293 |
| cancel_stress | python_nohash | 2.852 | 4.198 | 4.524 |
| cancel_stress | python_hashchain | 4.482 | 5.981 | 6.584 |
| cancel_stress | rust_nohash | 0.174 | 0.219 | 1.994 |
| cancel_stress | rust_hashchain | 0.302 | 0.356 | 2.062 |

![lob_overhead_and_latency.png](results/lob_overhead_and_latency.png)

![lob_tail_latency.png](results/lob_tail_latency.png)

![lob_throughput.png](results/lob_throughput.png)

Matched speedups compare equal hash-chain conditions only. Raw CSVs and `manifest.json` (`code_pin`) live in `results/`.

## Limitations

- **Synthetic order flow, not exchange-calibrated.** Two seeded generator profiles are used: `baseline` (70% limits / 30% cancels, half passive near touch, half crossing, 2% block orders) and `cancel_stress` (50% limits / 50% cancels, 98% passive within two ticks of a fixed mid-price with no block orders, concentrating queues on four price levels); exact parameters are tabulated above. The generator does not simulate matching, so some cancels target orders already filled or cancelled and become valid no-ops. Absolute throughput, depth and fill rates depend on these generators and say nothing about real venues.
- **Single-threaded deterministic core by design.** One `OrderBookEngine` processes a total order of events so the audit chain is unambiguous; the GIL is released during the Rust batch loop, which allows other Python threads or processes to run independent books/traces concurrently, not parallelism inside one book.
- **Batch throughput and micro-batch tail latency, not exchange latency.** Batch timings are median wall-clock times and tail latencies are P50/P95/P99 over sequential fixed-size `2_000`-event micro-batch slices (fresh engine per pass) on a throughput-oriented desktop CPU (AMD Ryzen 9 5950X in the committed run) with `collect=False`. They exclude order-flow generation, file I/O and Python object marshalling, but micro-batch latency includes the per-slice Python wrapper and validation call overhead identically for all four modes; neither is a colocation, order-gateway or hardware tail-latency benchmark. Relative orders (Python vs. Rust within matched hash-chain conditions, hashed vs. unhashed within each engine, `baseline` vs. `cancel_stress`) are the meaningful output; absolute numbers shift with CPU, Rust version and machine load, so IQRs and raw slice trials are reported.
- **Hash overhead is material.** Matching an integer-tick order is cheap in Rust, so one SHA-256 compression over a fresh message per event is a large *relative* addition (see `hash_overhead_pct` per engine in the results). The chain hashes every event individually; batching, Merkle trees or deferred anchoring are not implemented.
- **Data-structure costs.** Best-price lookup is `O(log P)` and cancel is `O(q_level)` at its price level: Rust shifts a `VecDeque` (`VecDeque::remove`), while the Python reference scans the level for the order position and deletes from a `list`; the `cancel_stress` profile concentrates passive flow on four price levels to exercise this path and the measured effect is reported in the results. There are no intrusive order lists, no price-level hash maps and no snapshot serialization of book state. Memory grows with submitted order IDs (duplicate prevention and ledger).
- **Audit scope.** See the threat model above: tamper-evidence for a logged trace relative to an anchored head, not proof of external market truth, not tamper-proofness against an attacker who rewrites the entire log without an anchor.

## 中文摘要

本研究用 Rust 实现整数 tick 的价格-时间优先限价订单簿（PyO3 扩展，批量处理时释放 GIL，列式 `numpy.int64` 零拷贝输入），并为每个已处理事件构造规范小端二进制消息、计算 `chain_{i+1} = SHA256(chain_i || msg_i)` 的 SHA-256 哈希链。纯 Python 参考引擎只依赖标准库独立实现相同撮合规则与相同字节布局，测试逐事件断言两种语言的全部成交、盘口快照与中间摘要逐字节一致。独立审计函数 `verify_chain` 仅凭原始输入事件用 Python 参考引擎从头重放，返回首个不一致下标（全部一致则为 `None`），可检测成交量/价格篡改、事件或成交顺序重排、输入字段修改、日志截断与追加。守恒与账本不变量在 ≥10,000 条随机事件上逐事件校验（每笔成交同时计入 maker 与 taker 自身订单的已成交量，故逐订单已成交合计为成交量的两倍；全局满足 `submitted = filled + open + cancelled`）。基准使用带种子的合成订单流（非真实行情），采用完整的 2×2 因子设计（Python 参考 / Rust × 无哈希 / 带 SHA-256 链），仅在相同哈希链条件下比较加速比：`speedup_matching_only`（双方均无哈希）与 `speedup_with_hash_chain`（双方均带完整哈希链），并分别报告 Python 与 Rust 自身的哈希链时间开销；另提供 `baseline` 与 `cancel_stress`（50% 撤单、限价单集中于四个价位）两种订单流分布，以及固定 2,000 事件微批切片的尾部延迟（P50/P95/P99，含各模式相同的逐切片 Python 包装调用开销）。具体数值与图表见结果部分；合成数据与微批延迟的分析结论以实测表格为准。局限：合成数据未经交易所校准；单线程确定性核心是为保证全序可审计而做的设计取舍；延迟为批处理吞吐与微批切片延迟而非交易所共置或网关延迟；哈希链只证明日志在锚定摘要之后未被修改，不证明输入事件真实反映市场，也不能单独防止整份日志被重写或尾部被截断（需外部锚定头部摘要）。
