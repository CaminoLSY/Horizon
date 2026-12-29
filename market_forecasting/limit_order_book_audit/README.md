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
| `src/limit_order_book_audit/synthetic.py` | Seeded synthetic order-flow generator (`numpy.random.default_rng`) |
| `src/limit_order_book_audit/benchmark.py` | Benchmark CLI, figures and manifest with `code_pin` hashes |
| `src/limit_order_book_audit/io_utils.py` | Crash-safe atomic writes (sibling temp file, `fsync`, `os.replace`) |
| `tests/` | Matching, parity, hash-chain, tamper, conservation, validation, determinism, atomic-write and benchmark smoke tests |
| `configs/smoke.yaml`, `configs/full.yaml` | Benchmark grids |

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

The Rust implementation (`sha2::Sha256` in `src/hash_chain.rs`) and the Python reference (`struct.pack` + `hashlib.sha256` in `reference.py`) implement this layout independently. The tests assert that the lists of per-event hex digests and the final head are identical for a deterministic burst trace and two seeded synthetic traces, and re-derive the whole chain a third time from `int.to_bytes` + `hashlib`. `OrderBookEngine(hash_chain=False)` runs the same matching core without absorbing messages, which isolates the exact cost of the audit trail in the benchmark.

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

**Benchmark protocol** (`configs/full.yaml`): seeded synthetic order flow (`seed = 42`), trace sizes `N ∈ {100_000, 1_000_000}`, 2 warm-up runs and 7 measured repetitions per engine and size, fresh engine per repetition, identical pre-generated input arrays reused. Order-flow generation and NumPy-to-list conversion are **not** timed; engine processing is. Three modes run with `collect=False` (matching and hashing run in full, per-event Python output objects are not materialised):

1. `python_reference` — `ReferenceEngine(hash_chain=True)` on pre-converted Python int lists;
2. `rust_nohash` — Rust core with the hash chain disabled;
3. `rust_hashchain` — Rust core with the SHA-256 chain enabled.

Reported per configuration: median and interquartile-range wall time, throughput (events/s), fills/s, median latency per event, speedup vs. the Python reference, and `hash_overhead_pct = (rust_hashchain / rust_nohash - 1) * 100`. Outputs are written atomically (`io_utils.py`): `lob_benchmark_summary.csv`, `lob_benchmark_trials.csv`, `manifest.json` (CPU model, OS, Python, NumPy/pandas/matplotlib, `rustc`/`cargo`, locked `pyo3`/`numpy`/`sha2` crate versions, seed, config, git commit, UTC timestamp, cross-engine parity check, and a `code_pin` map of SHA-256 hashes over the Rust sources, `Cargo.lock`, Python reference/engine/synthetic/benchmark modules and both config files) and the figures `lob_throughput.png` and `lob_overhead_and_latency.png`.

## Benchmark results

Hardware: AMD Ryzen 9 5950X (16 cores / 32 threads), `seed = 42`, 2 warm-ups + 7 measured repetitions per mode and size (`collect=False`; generation and input conversion untimed). Raw trials (42 rows) in `results/lob_benchmark_trials.csv`; manifest with `code_pin` in `results/manifest.json`. All Rust final chain heads matched the Python reference chain (`parity.final_chain_hex_matches_reference = true`).

![LOB throughput](results/lob_throughput.png)
*Engine throughput (events/s, median with IQR error bars) across modes and trace sizes.*

![Hash-chain overhead and latency](results/lob_overhead_and_latency.png)
*Per-event latency and relative cost of enabling the per-event SHA-256 hash chain.*

| Events `N` | Mode | Median (s) [IQR] | Throughput (events/s) | Latency (µs/event) | Speedup vs. Python | Hash overhead |
|---:|---|---:|---:|---:|---:|---:|
| 100,000 | Python reference (+ SHA-256) | 0.5436 [0.0547] | 183,958 | 5.436 | 1.00× | — |
| 100,000 | Rust (no hash chain) | 0.0312 [0.0027] | 3,209,356 | 0.312 | 17.45× | — |
| 100,000 | Rust (+ SHA-256 chain) | 0.0473 [0.0027] | 2,114,089 | 0.473 | 11.49× | 51.8% |
| 1,000,000 | Python reference (+ SHA-256) | 6.4948 [0.1702] | 153,970 | 6.495 | 1.00× | — |
| 1,000,000 | Rust (no hash chain) | 0.3799 [0.0362] | 2,632,532 | 0.380 | 17.10× | — |
| 1,000,000 | Rust (+ SHA-256 chain) | 0.5398 [0.0240] | 1,852,547 | 0.540 | 12.03× | 42.1% |

Summary ranges: Rust matching without hashing is **17.10–17.45×** faster than the Python reference; adding per-event SHA-256 chaining still gives **11.49–12.03×** throughput over Python, at a **42.1–51.8%** time overhead relative to unhashed Rust.

*Committed full-run tables, manifest and figures live in `results/` (`lob_benchmark_summary.csv`, `lob_benchmark_trials.csv`, `manifest.json`, `lob_throughput.png`, `lob_overhead_and_latency.png`).*

## Limitations

- **Synthetic order flow, not exchange-calibrated.** Prices follow a mean-reverting integer random walk with a one-tick half-spread; 70% limits (half passive near touch, half crossing), 30% cancels drawn from a bounded pool of recent IDs. The generator does not simulate matching, so some cancels target orders already filled or cancelled and become valid no-ops. Absolute throughput and fill rates depend on this generator and say nothing about real venues.
- **Single-threaded deterministic core by design.** One `OrderBookEngine` processes a total order of events so the audit chain is unambiguous; the GIL is released during the Rust batch loop, which allows other Python threads or processes to run independent books/traces concurrently, not parallelism inside one book.
- **Batch throughput, not exchange latency.** Timings are median wall-clock batch times on a throughput-oriented desktop CPU (AMD Ryzen 9 5950X in the committed run) with `collect=False`; they exclude generator, file I/O and Python object marshalling, and are not colocation, tail-latency or order-gateway benchmarks. Relative orders (Python vs. Rust, hashed vs. unhashed) are the meaningful output; absolute numbers shift with CPU, Rust version and machine load, so IQRs and raw trials are reported.
- **Hash overhead is material.** Matching an integer-tick order is cheap in Rust, so one SHA-256 compression over a fresh message per event is a large *relative* addition (see `hash_overhead_pct` in the committed results). The chain hashes every event individually; batching, Merkle trees or deferred anchoring are not implemented.
- **Data-structure costs.** Best-price lookup is `O(log P)` and cancel is `O(q_level)` at its price level (`VecDeque::remove` shift); there are no intrusive order lists, no price-level hash maps and no snapshot serialization of book state. Memory grows with submitted order IDs (duplicate prevention and ledger).
- **Audit scope.** See the threat model above: tamper-evidence for a logged trace relative to an anchored head, not proof of external market truth, not tamper-proofness against an attacker who rewrites the entire log without an anchor.

## 中文摘要

本研究用 Rust 实现整数 tick 的价格-时间优先限价订单簿（PyO3 扩展，批量处理时释放 GIL，列式 `numpy.int64` 零拷贝输入），并为每个已处理事件构造规范小端二进制消息、计算 `chain_{i+1} = SHA256(chain_i || msg_i)` 的 SHA-256 哈希链。纯 Python 参考引擎只依赖标准库独立实现相同撮合规则与相同字节布局，测试逐事件断言两种语言的全部成交、盘口快照与中间摘要逐字节一致。独立审计函数 `verify_chain` 仅凭原始输入事件用 Python 参考引擎从头重放，返回首个不一致下标（全部一致则为 `None`），可检测成交量/价格篡改、事件或成交顺序重排、输入字段修改、日志截断与追加。守恒与账本不变量在 ≥10,000 条随机事件上逐事件校验（每笔成交同时计入 maker 与 taker 自身订单的已成交量，故逐订单已成交合计为成交量的两倍；全局满足 `submitted = filled + open + cancelled`）。基准使用带种子的合成订单流（非真实行情），只计时引擎处理本身，并对比 Python 参考、无哈希 Rust 与带哈希链 Rust 三种模式以量化审计链开销。Ryzen 9 5950X 实测：无哈希 Rust 吞吐比 Python 参考快 17.10–17.45×；开启逐事件 SHA-256 链后仍快 11.49–12.03×（哈希链相对无哈希 Rust 增加 42.1–51.8% 时间开销），且 Rust 与 Python 最终链哈希逐字节一致。局限：合成数据未经交易所校准；单线程确定性核心是为保证全序可审计而做的设计取舍；延迟为批处理吞吐而非交易所共置延迟；哈希链只证明日志在锚定摘要之后未被修改，不证明输入事件真实反映市场，也不能单独防止整份日志被重写或尾部被截断（需外部锚定头部摘要）。
