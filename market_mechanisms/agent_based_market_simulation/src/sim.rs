//! Deterministic single-market simulation and parallel Monte Carlo batch execution.
//!
//! A session is a sequence of `steps_per_trader * n_traders` activation events. Each event
//! addresses one trader through a supplied permutation schedule. Active (unfilled) traders
//! cancel their previous resting order, compute a fresh limit quote from their rule and the
//! current top of book, and submit a unit limit order. The order book matches at the resting
//! maker's price; any remainder rests. All ledgers are exact `i64` ticks.

use crate::agents::{
    apportion_counts, quote_price, side_of_index, MarketParams, Trader, KIND_NAMES,
};
use crate::lob::{LimitOrderBook, Side};
use rayon::prelude::*;

/// First-best welfare and competitive-equilibrium price interval for a single-unit
/// private-value double auction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Welfare {
    pub k_star: usize,
    pub max_surplus: i64,
    pub equilibrium_lower: i64,
    pub equilibrium_upper: i64,
}

/// Exact welfare benchmark: sort buyer values descending and seller costs ascending, then
/// `k* = #{ i : v_(i) > c_(i) }` and `W* = sum_{i <= k*} (v_(i) - c_(i))`.
///
/// The competitive-equilibrium price interval is:
/// * `k* = 0`: `[v_(1), c_(1)]` (the no-trade price band; `v_(1) <= c_(1)`);
/// * `0 < k* < B`: `[max(v_(k*+1), c_(k*)), min(v_(k*), c_(k*+1))]`;
/// * `k* = B`: `[max(price_floor, c_(B)), min(price_cap, v_(B))]`.
pub fn compute_welfare(
    buyer_values: &[i64],
    seller_costs: &[i64],
    price_floor: i64,
    price_cap: i64,
) -> Result<Welfare, String> {
    let n = buyer_values.len();
    if n == 0 || seller_costs.len() != n {
        return Err(format!(
            "welfare needs equal non-empty sides (got {} buyers, {} sellers)",
            buyer_values.len(),
            seller_costs.len()
        ));
    }
    let mut vs = buyer_values.to_vec();
    let mut cs = seller_costs.to_vec();
    vs.sort_unstable_by(|a, b| b.cmp(a));
    cs.sort_unstable();
    let mut k_star = 0usize;
    let mut total: i128 = 0;
    while k_star < n && vs[k_star] > cs[k_star] {
        total += (vs[k_star] - cs[k_star]) as i128;
        k_star += 1;
    }
    let max_surplus =
        i64::try_from(total).map_err(|_| "maximum surplus overflowed i64".to_string())?;
    let (equilibrium_lower, equilibrium_upper) = if k_star == 0 {
        (vs[0], cs[0])
    } else if k_star == n {
        (price_floor.max(cs[n - 1]), price_cap.min(vs[n - 1]))
    } else {
        (
            vs[k_star].max(cs[k_star - 1]),
            vs[k_star - 1].min(cs[k_star]),
        )
    };
    if equilibrium_lower > equilibrium_upper {
        return Err(format!(
            "empty competitive-equilibrium interval [{equilibrium_lower}, {equilibrium_upper}]"
        ));
    }
    Ok(Welfare {
        k_star,
        max_surplus,
        equilibrium_lower,
        equilibrium_upper,
    })
}

/// One executed trade in the optional detailed trace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TradeRecord {
    pub step: u64,
    pub taker_order_id: u64,
    pub maker_order_id: u64,
    pub price: i64,
    pub qty: i64,
    pub buyer_trader: usize,
    pub seller_trader: usize,
    pub taker_side: Side,
}

/// Per-order ledger entry in the optional detailed trace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrderLedgerEntry {
    pub order_id: u64,
    pub trader: usize,
    pub side: Side,
    pub price: i64,
    pub initial_qty: i64,
    pub filled_qty: i64,
    pub cancelled_qty: i64,
    pub remaining_qty: i64,
}

/// Complete exact outcome of one market session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionResult {
    pub k_star: i64,
    pub max_surplus: i64,
    pub equilibrium_lower: i64,
    pub equilibrium_upper: i64,
    pub realized_surplus: i64,
    pub trades: i64,
    pub sum_exec_price: i64,
    pub submitted_orders: i64,
    pub cancelled_orders: i64,
    pub resting_orders: i64,
    pub spread_sum: i64,
    pub spread_count: i64,
    pub min_utility: i64,
    pub negative_utility_count: i64,
    pub cash_residual: i64,
    pub utilities: Vec<i64>,
    pub cash_deltas: Vec<i64>,
    /// Present only when `record_trace = true`; otherwise empty.
    pub trades_detail: Vec<TradeRecord>,
    /// Present only when `record_trace = true`; otherwise empty.
    pub order_ledger: Vec<OrderLedgerEntry>,
}

/// Validate one session's arrays against the market parameters before any state is created.
pub fn validate_session_inputs(
    kinds: &[i64],
    values: &[i64],
    order: &[i64],
    uniforms: &[f64],
    params: &MarketParams,
) -> Result<(), String> {
    params.validate()?;
    let n = params.n_traders;
    let steps = params.steps_per_trader;
    let half = n / 2;
    if kinds.len() != n {
        return Err(format!("kinds length {} != n_traders {n}", kinds.len()));
    }
    if values.len() != n {
        return Err(format!("values length {} != n_traders {n}", values.len()));
    }
    let total_steps = n
        .checked_mul(steps)
        .ok_or_else(|| "n_traders * steps_per_trader overflows".to_string())?;
    if order.len() != total_steps {
        return Err(format!(
            "order length {} != steps_per_trader * n_traders {total_steps}",
            order.len()
        ));
    }
    let expected_uniforms = total_steps
        .checked_mul(4)
        .ok_or_else(|| "uniforms length overflows".to_string())?;
    if uniforms.len() != expected_uniforms {
        return Err(format!(
            "uniforms length {} != 4 * steps_per_trader * n_traders {expected_uniforms}",
            uniforms.len()
        ));
    }
    for (i, &kind) in kinds.iter().enumerate() {
        if !(0..KIND_NAMES.len() as i64).contains(&kind) {
            return Err(format!("unknown trader kind code {kind} at index {i}"));
        }
    }
    for (i, &value) in values.iter().enumerate() {
        let (lo, hi, label) = if i < half {
            (params.v_min, params.v_max, "buyer value")
        } else {
            (params.c_min, params.c_max, "seller cost")
        };
        if value < lo || value > hi {
            return Err(format!(
                "{label} {value} at trader {i} outside configured range [{lo}, {hi}]"
            ));
        }
    }
    let mut seen = vec![false; n];
    for round in 0..steps {
        seen.fill(false);
        for k in 0..n {
            let idx = order[round * n + k];
            if idx < 0 || idx >= n as i64 {
                return Err(format!(
                    "order entry {idx} at step {} is not a trader index in [0, {n})",
                    round * n + k
                ));
            }
            let trader = idx as usize;
            if seen[trader] {
                return Err(format!(
                    "order row {round} contains duplicate trader index {trader}"
                ));
            }
            seen[trader] = true;
        }
    }
    for (i, &u) in uniforms.iter().enumerate() {
        if !u.is_finite() || !(0.0..1.0).contains(&u) {
            return Err(format!(
                "uniform draw {u} at flat index {i} must be finite and in [0, 1)"
            ));
        }
    }
    Ok(())
}

struct SessionState {
    book: LimitOrderBook,
    traders: Vec<Trader>,
    ledger: Vec<OrderLedgerEntry>,
    trades_detail: Vec<TradeRecord>,
    record_trace: bool,
    submitted_orders: i64,
    cancelled_orders: i64,
    trades: i64,
    sum_exec_price: i64,
    spread_sum: i64,
    spread_count: i64,
}

impl SessionState {
    fn new(
        kinds: &[i64],
        values: &[i64],
        params: &MarketParams,
        record_trace: bool,
    ) -> Result<Self, String> {
        let n = params.n_traders;
        let mut traders = Vec::with_capacity(n);
        for i in 0..n {
            traders.push(Trader::new(kinds[i], side_of_index(i, n), values[i])?);
        }
        Ok(Self {
            book: LimitOrderBook::new(),
            traders,
            ledger: Vec::new(),
            trades_detail: Vec::new(),
            record_trace,
            submitted_orders: 0,
            cancelled_orders: 0,
            trades: 0,
            sum_exec_price: 0,
            spread_sum: 0,
            spread_count: 0,
        })
    }

    fn cancel_resting(&mut self, trader: usize) -> Result<(), String> {
        let Some(order_id) = self.traders[trader].resting_order_id.take() else {
            return Ok(());
        };
        let removed = self
            .book
            .cancel_order(order_id)
            .ok_or_else(|| format!("resting order {order_id} of trader {trader} missing"))?;
        if removed.qty != 1 {
            return Err(format!(
                "unit-order market expected cancelled qty 1, got {}",
                removed.qty
            ));
        }
        self.cancelled_orders += 1;
        if self.record_trace {
            let entry = self
                .ledger
                .get_mut(order_id as usize)
                .ok_or_else(|| format!("ledger missing cancelled order {order_id}"))?;
            if entry.remaining_qty != 1 {
                return Err(format!(
                    "order {order_id} cancelled with remaining qty {}",
                    entry.remaining_qty
                ));
            }
            entry.cancelled_qty += 1;
            entry.remaining_qty -= 1;
        }
        Ok(())
    }

    fn submit_unit_order(
        &mut self,
        trader: usize,
        side: Side,
        price: i64,
        step: usize,
    ) -> Result<(), String> {
        let order_id = self.submitted_orders;
        let order_id_u64 = order_id as u64;
        self.submitted_orders += 1;
        if self.record_trace {
            self.ledger.push(OrderLedgerEntry {
                order_id: order_id_u64,
                trader,
                side,
                price,
                initial_qty: 1,
                filled_qty: 0,
                cancelled_qty: 0,
                remaining_qty: 1,
            });
        }
        let fills = self
            .book
            .submit_limit_order(order_id_u64, trader, side, price, 1)?;
        if fills.len() > 1 {
            return Err(format!(
                "unit order {order_id} produced {} fills",
                fills.len()
            ));
        }
        let filled_now = !fills.is_empty();
        for fill in fills {
            if fill.qty != 1 || fill.taker_order_id != order_id_u64 {
                return Err(format!("unexpected fill on unit order {order_id}"));
            }
            let maker = fill.maker_trader;
            let (buyer, seller) = match side {
                Side::Buy => (trader, maker),
                Side::Sell => (maker, trader),
            };
            if self.traders[maker].filled {
                return Err(format!("maker trader {maker} was already filled"));
            }
            if self.traders[maker].resting_order_id != Some(fill.maker_order_id) {
                return Err(format!(
                    "maker trader {maker} does not own resting order {}",
                    fill.maker_order_id
                ));
            }
            self.traders[buyer].cash_delta -= fill.price;
            self.traders[seller].cash_delta += fill.price;
            self.traders[trader].filled = true;
            self.traders[maker].filled = true;
            self.traders[maker].resting_order_id = None;
            if self.record_trace {
                let taker_entry = self
                    .ledger
                    .get_mut(order_id as usize)
                    .ok_or_else(|| format!("ledger missing taker order {order_id}"))?;
                taker_entry.filled_qty += 1;
                taker_entry.remaining_qty -= 1;
                let maker_entry = self
                    .ledger
                    .get_mut(fill.maker_order_id as usize)
                    .ok_or_else(|| format!("ledger missing maker order {}", fill.maker_order_id))?;
                maker_entry.filled_qty += 1;
                maker_entry.remaining_qty -= 1;
                self.trades_detail.push(TradeRecord {
                    step: step as u64,
                    taker_order_id: order_id_u64,
                    maker_order_id: fill.maker_order_id,
                    price: fill.price,
                    qty: 1,
                    buyer_trader: buyer,
                    seller_trader: seller,
                    taker_side: side,
                });
            }
            self.trades += 1;
            self.sum_exec_price += fill.price;
        }
        if !filled_now {
            self.traders[trader].resting_order_id = Some(order_id_u64);
        }
        Ok(())
    }
}

/// Run one session with already validated inputs.
fn run_session_validated(
    kinds: &[i64],
    values: &[i64],
    order: &[i64],
    uniforms: &[f64],
    params: &MarketParams,
    record_trace: bool,
) -> Result<SessionResult, String> {
    let n = params.n_traders;
    let steps = params.steps_per_trader;
    let half = n / 2;
    let mut state = SessionState::new(kinds, values, params, record_trace)?;
    let mut step = 0usize;
    for _round in 0..steps {
        for _k in 0..n {
            let trader = order[step] as usize;
            if !state.traders[trader].filled {
                state.cancel_resting(trader)?;
                let side = state.traders[trader].side;
                let kind = state.traders[trader].kind;
                let limit_value = state.traders[trader].limit_value;
                let u = uniforms[step * 4];
                let best_bid = state.book.best_bid();
                let best_ask = state.book.best_ask();
                if let Some(price) =
                    quote_price(kind, side, limit_value, u, best_bid, best_ask, params)?
                {
                    state.submit_unit_order(trader, side, price, step)?;
                }
            }
            // Post-step quoted spread whenever both sides are present (including skipped steps).
            if let (Some(bid), Some(ask)) = (state.book.best_bid(), state.book.best_ask()) {
                if ask < bid {
                    return Err(format!(
                        "crossed book after step {step}: bid {bid} > ask {ask}"
                    ));
                }
                state.spread_sum += ask - bid;
                state.spread_count += 1;
            }
            step += 1;
        }
    }

    state.book.assert_uncrossed()?;
    let utilities: Vec<i64> = state.traders.iter().map(Trader::utility).collect();
    let cash_deltas: Vec<i64> = state.traders.iter().map(|t| t.cash_delta).collect();
    let realized_surplus: i64 = utilities
        .iter()
        .try_fold(0i64, |acc, &u| acc.checked_add(u))
        .ok_or_else(|| "realized surplus overflowed i64".to_string())?;
    let cash_residual: i64 = cash_deltas
        .iter()
        .try_fold(0i64, |acc, &c| acc.checked_add(c))
        .ok_or_else(|| "cash residual overflowed i64".to_string())?;
    if cash_residual != 0 {
        return Err(format!(
            "cash conservation violated: residual {cash_residual}"
        ));
    }
    let resting_orders = state.book.resting_count() as i64;
    let filled_orders = state
        .trades
        .checked_mul(2)
        .ok_or_else(|| "trade count overflow".to_string())?;
    if state.submitted_orders != filled_orders + state.cancelled_orders + resting_orders {
        return Err(format!(
            "order accounting violated: submitted {} != 2*trades {} + cancelled {} + resting {}",
            state.submitted_orders, filled_orders, state.cancelled_orders, resting_orders
        ));
    }
    let (min_utility, negative_utility_count) =
        utilities.iter().fold((i64::MAX, 0i64), |(min_u, neg), &u| {
            (min_u.min(u), neg + i64::from(u < 0))
        });
    let welfare = compute_welfare(
        &values[0..half],
        &values[half..n],
        params.price_floor,
        params.price_cap,
    )?;
    if realized_surplus > welfare.max_surplus {
        return Err(format!(
            "realized surplus {realized_surplus} exceeded first-best maximum {}",
            welfare.max_surplus
        ));
    }
    if record_trace {
        if state.ledger.len() as i64 != state.submitted_orders {
            return Err("ledger length does not match submitted orders".to_string());
        }
        let mut ledger_filled = 0i64;
        let mut ledger_cancelled = 0i64;
        let mut ledger_remaining = 0i64;
        for (idx, entry) in state.ledger.iter().enumerate() {
            if entry.order_id as usize != idx {
                return Err(format!("ledger order id mismatch at index {idx}"));
            }
            if entry.initial_qty != 1
                || entry.remaining_qty < 0
                || entry.remaining_qty > 1
                || entry.filled_qty + entry.cancelled_qty + entry.remaining_qty != entry.initial_qty
            {
                return Err(format!(
                    "per-order accounting violated for order {}",
                    entry.order_id
                ));
            }
            ledger_filled += entry.filled_qty;
            ledger_cancelled += entry.cancelled_qty;
            ledger_remaining += entry.remaining_qty;
        }
        if ledger_filled != filled_orders
            || ledger_cancelled != state.cancelled_orders
            || ledger_remaining != resting_orders
        {
            return Err(format!(
                "ledger aggregates mismatch: filled {ledger_filled}, cancelled {ledger_cancelled}, \
                 remaining {ledger_remaining}"
            ));
        }
    }
    Ok(SessionResult {
        k_star: welfare.k_star as i64,
        max_surplus: welfare.max_surplus,
        equilibrium_lower: welfare.equilibrium_lower,
        equilibrium_upper: welfare.equilibrium_upper,
        realized_surplus,
        trades: state.trades,
        sum_exec_price: state.sum_exec_price,
        submitted_orders: state.submitted_orders,
        cancelled_orders: state.cancelled_orders,
        resting_orders,
        spread_sum: state.spread_sum,
        spread_count: state.spread_count,
        min_utility,
        negative_utility_count,
        cash_residual,
        utilities,
        cash_deltas,
        trades_detail: state.trades_detail,
        order_ledger: state.ledger,
    })
}

/// Validate and run one market session.
pub fn run_session(
    kinds: &[i64],
    values: &[i64],
    order: &[i64],
    uniforms: &[f64],
    params: &MarketParams,
    record_trace: bool,
) -> Result<SessionResult, String> {
    validate_session_inputs(kinds, values, order, uniforms, params)?;
    run_session_validated(kinds, values, order, uniforms, params, record_trace)
}

/// Columnar batch view over `n_sessions` independent markets with identical size parameters.
pub struct BatchInput<'a> {
    pub n_sessions: usize,
    pub kinds: &'a [i8],
    pub values: &'a [i64],
    pub orders: &'a [i64],
    pub uniforms: &'a [f64],
}

/// Run many independent sessions, parallelising across sessions with Rayon when `threads > 1`.
/// Indexed parallel collection preserves session order, so every field is bit-identical for
/// any thread count.
pub fn run_batch(
    input: &BatchInput<'_>,
    params: &MarketParams,
    threads: usize,
) -> Result<Vec<SessionResult>, String> {
    params.validate()?;
    if threads == 0 {
        return Err("threads must be >= 1".to_string());
    }
    let n = params.n_traders;
    let steps = params.steps_per_trader;
    let r = input.n_sessions;
    let total_steps = n
        .checked_mul(steps)
        .ok_or_else(|| "n_traders * steps_per_trader overflows".to_string())?;
    if input.kinds.len() != r * n
        || input.values.len() != r * n
        || input.orders.len() != r * total_steps
        || input.uniforms.len() != r * total_steps * 4
    {
        return Err(format!(
            "batch array lengths do not match {r} sessions x {n} traders x {steps} steps"
        ));
    }
    let run_one = |session: usize| -> Result<SessionResult, String> {
        let kind_bytes = &input.kinds[session * n..(session + 1) * n];
        let kinds: Vec<i64> = kind_bytes.iter().map(|&k| i64::from(k)).collect();
        let values = &input.values[session * n..(session + 1) * n];
        let orders = &input.orders[session * total_steps..(session + 1) * total_steps];
        let uniforms = &input.uniforms[session * total_steps * 4..(session + 1) * total_steps * 4];
        validate_session_inputs(&kinds, values, orders, uniforms, params)?;
        run_session_validated(&kinds, values, orders, uniforms, params, false)
    };
    if r == 0 {
        return Ok(Vec::new());
    }
    if threads == 1 {
        (0..r).map(run_one).collect()
    } else {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|err| format!("failed to build Rayon thread pool: {err}"))?;
        pool.install(|| (0..r).into_par_iter().map(run_one).collect())
    }
}

/// Reference `apportion_counts` wrapper exposed for tests and Python parity checks.
pub fn canonical_apportion(weights: [f64; 3], seats: usize) -> Result<[usize; 3], String> {
    apportion_counts(weights, seats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agents::{KIND_SMART_VALUE, KIND_ZI_C, KIND_ZI_U};

    fn sample_params() -> MarketParams {
        MarketParams {
            n_traders: 40,
            steps_per_trader: 2,
            v_min: 100,
            v_max: 200,
            c_min: 50,
            c_max: 150,
            price_floor: 0,
            price_cap: 300,
            value_margin: 6,
            reference_price: 125,
            reference_half_width: 12,
        }
    }

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^ (z >> 31)
        }

        fn uniform(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
        }

        fn below(&mut self, bound: usize) -> usize {
            (self.next_u64() % bound as u64) as usize
        }
    }

    struct RawSession {
        kinds: Vec<i64>,
        values: Vec<i64>,
        order: Vec<i64>,
        uniforms: Vec<f64>,
    }

    fn build_session(seed: u64, params: &MarketParams, kind_weights: [f64; 3]) -> RawSession {
        let mut rng = SplitMix64(seed);
        let n = params.n_traders;
        let b = n / 2;
        let steps = params.steps_per_trader;
        let quota = apportion_counts(kind_weights, b).unwrap();
        let mut buyer_kinds: Vec<i64> = Vec::new();
        let mut seller_kinds: Vec<i64> = Vec::new();
        for (kind, &count) in quota.iter().enumerate() {
            for _ in 0..count {
                buyer_kinds.push(kind as i64);
                seller_kinds.push(kind as i64);
            }
        }
        // Fisher-Yates shuffle each side's kinds.
        for i in (1..b).rev() {
            let j = rng.below(i + 1);
            buyer_kinds.swap(i, j);
            seller_kinds.swap(i, j);
        }
        let mut kinds = buyer_kinds;
        kinds.extend(seller_kinds);
        let mut values = Vec::with_capacity(n);
        for _ in 0..b {
            values
                .push(params.v_min + rng.below((params.v_max - params.v_min + 1) as usize) as i64);
        }
        for _ in 0..b {
            values
                .push(params.c_min + rng.below((params.c_max - params.c_min + 1) as usize) as i64);
        }
        let mut order = Vec::with_capacity(n * steps);
        for _ in 0..steps {
            let mut perm: Vec<i64> = (0..n as i64).collect();
            for i in (1..n).rev() {
                let j = rng.below(i + 1);
                perm.swap(i, j);
            }
            order.extend(perm);
        }
        let uniforms: Vec<f64> = (0..n * steps * 4).map(|_| rng.uniform()).collect();
        RawSession {
            kinds,
            values,
            order,
            uniforms,
        }
    }

    fn batch_from_sessions(sessions: &[RawSession]) -> (Vec<i8>, Vec<i64>, Vec<i64>, Vec<f64>) {
        let mut kinds = Vec::new();
        let mut values = Vec::new();
        let mut orders = Vec::new();
        let mut uniforms = Vec::new();
        for session in sessions {
            kinds.extend(session.kinds.iter().map(|&k| k as i8));
            values.extend_from_slice(&session.values);
            orders.extend_from_slice(&session.order);
            uniforms.extend_from_slice(&session.uniforms);
        }
        (kinds, values, orders, uniforms)
    }

    #[test]
    fn welfare_hand_computed_examples() {
        let w = compute_welfare(&[90, 80, 70, 60], &[40, 55, 65, 95], 0, 300).unwrap();
        assert_eq!(w.k_star, 3);
        assert_eq!(w.max_surplus, 50 + 25 + 5);
        assert_eq!(w.equilibrium_lower, 65);
        assert_eq!(w.equilibrium_upper, 70);

        let none = compute_welfare(&[50, 40], &[60, 80], 0, 300).unwrap();
        assert_eq!(none.k_star, 0);
        assert_eq!(none.max_surplus, 0);
        assert_eq!((none.equilibrium_lower, none.equilibrium_upper), (50, 60));

        let all = compute_welfare(&[100, 90], &[10, 20], 0, 300).unwrap();
        assert_eq!(all.k_star, 2);
        assert_eq!(all.max_surplus, 90 + 70);
        assert_eq!((all.equilibrium_lower, all.equilibrium_upper), (20, 90));

        let tie = compute_welfare(&[100, 80], &[70, 80], 0, 300).unwrap();
        assert_eq!(tie.k_star, 1);
        assert_eq!(tie.max_surplus, 30);
        assert_eq!((tie.equilibrium_lower, tie.equilibrium_upper), (80, 80));

        assert!(compute_welfare(&[100], &[10, 20], 0, 300).is_err());
        assert!(compute_welfare(&[], &[], 0, 300).is_err());
    }

    #[test]
    fn all_zi_c_session_has_nonnegative_utilities_and_exact_ledgers() {
        let params = sample_params();
        let raw = build_session(7, &params, [1.0, 0.0, 0.0]);
        let result = run_session(
            &raw.kinds,
            &raw.values,
            &raw.order,
            &raw.uniforms,
            &params,
            true,
        )
        .unwrap();
        assert!(result.utilities.iter().all(|&u| u >= 0));
        assert!(result.min_utility >= 0);
        assert_eq!(result.negative_utility_count, 0);
        assert_eq!(result.cash_residual, 0);
        assert!(result.realized_surplus <= result.max_surplus);
        assert_eq!(
            result.submitted_orders,
            2 * result.trades + result.cancelled_orders + result.resting_orders
        );
        assert_eq!(result.order_ledger.len() as i64, result.submitted_orders);
        for entry in &result.order_ledger {
            assert_eq!(
                entry.filled_qty + entry.cancelled_qty + entry.remaining_qty,
                entry.initial_qty
            );
        }
        assert_eq!(result.trades_detail.len() as i64, result.trades);
        assert_eq!(
            result.trades_detail.iter().map(|t| t.qty).sum::<i64>(),
            result.trades
        );
    }

    #[test]
    fn all_zi_u_can_generate_negative_individual_utility() {
        let params = sample_params();
        let mut found = false;
        for seed in 1..=20u64 {
            let raw = build_session(seed, &params, [0.0, 1.0, 0.0]);
            let result = run_session(
                &raw.kinds,
                &raw.values,
                &raw.order,
                &raw.uniforms,
                &params,
                false,
            )
            .unwrap();
            assert_eq!(result.cash_residual, 0);
            assert!(result.realized_surplus <= result.max_surplus);
            if result.negative_utility_count > 0 {
                assert!(result.min_utility < 0);
                found = true;
                break;
            }
        }
        assert!(found, "ZI-U should produce at least one negative utility");
    }

    #[test]
    fn smart_value_agents_never_have_negative_utility() {
        let params = sample_params();
        for seed in 1..=10u64 {
            let raw = build_session(seed, &params, [0.0, 0.0, 1.0]);
            let result = run_session(
                &raw.kinds,
                &raw.values,
                &raw.order,
                &raw.uniforms,
                &params,
                false,
            )
            .unwrap();
            for (i, &u) in result.utilities.iter().enumerate() {
                if raw.kinds[i] == KIND_SMART_VALUE {
                    assert!(u >= 0, "smart-value trader {i} utility {u} at seed {seed}");
                }
            }
            assert!(result.realized_surplus <= result.max_surplus);
        }
    }

    #[test]
    fn mixed_batch_is_thread_count_invariant() {
        let params = MarketParams {
            n_traders: 20,
            steps_per_trader: 3,
            ..sample_params()
        };
        let weights = [0.34, 0.33, 0.33];
        let sessions: Vec<RawSession> = (0..8u64)
            .map(|i| build_session(100 + i, &params, weights))
            .collect();
        let (kinds, values, orders, uniforms) = batch_from_sessions(&sessions);
        let input = BatchInput {
            n_sessions: sessions.len(),
            kinds: &kinds,
            values: &values,
            orders: &orders,
            uniforms: &uniforms,
        };
        let one = run_batch(&input, &params, 1).unwrap();
        let two = run_batch(&input, &params, 2).unwrap();
        let four = run_batch(&input, &params, 4).unwrap();
        assert_eq!(one, two);
        assert_eq!(one, four);
        assert_eq!(one.len(), 8);
        for result in &one {
            assert_eq!(result.cash_residual, 0);
            assert!(result.realized_surplus <= result.max_surplus);
        }
    }

    #[test]
    fn batch_matches_individual_sessions_exactly() {
        let params = sample_params();
        let sessions: Vec<RawSession> = (0..4u64)
            .map(|i| build_session(50 + i, &params, [0.5, 0.0, 0.5]))
            .collect();
        let (kinds, values, orders, uniforms) = batch_from_sessions(&sessions);
        let input = BatchInput {
            n_sessions: sessions.len(),
            kinds: &kinds,
            values: &values,
            orders: &orders,
            uniforms: &uniforms,
        };
        let batch = run_batch(&input, &params, 2).unwrap();
        for (i, raw) in sessions.iter().enumerate() {
            let single = run_session(
                &raw.kinds,
                &raw.values,
                &raw.order,
                &raw.uniforms,
                &params,
                false,
            )
            .unwrap();
            assert_eq!(batch[i], single);
        }
    }

    #[test]
    fn invalid_inputs_return_errors_without_panics() {
        let params = MarketParams {
            n_traders: 4,
            steps_per_trader: 1,
            ..sample_params()
        };
        let kinds = vec![0, 0, 0, 0];
        let values = vec![150, 120, 80, 60];
        let order = vec![0, 1, 2, 3];
        let uniforms = vec![0.5; 4 * 4];
        run_session(&kinds, &values, &order, &uniforms, &params, false).unwrap();

        let mut dup = order.clone();
        dup[1] = 0;
        assert!(run_session(&kinds, &values, &dup, &uniforms, &params, false).is_err());

        let mut bad_kind = kinds.clone();
        bad_kind[2] = 9;
        assert!(run_session(&bad_kind, &values, &order, &uniforms, &params, false).is_err());

        let mut bad_u = uniforms.clone();
        bad_u[0] = 1.0;
        assert!(run_session(&kinds, &values, &order, &bad_u, &params, false).is_err());

        let mut bad_value = values.clone();
        bad_value[0] = 999;
        assert!(run_session(&kinds, &bad_value, &order, &uniforms, &params, false).is_err());

        assert!(run_session(&kinds[..3], &values, &order, &uniforms, &params, false).is_err());
        assert!(run_session(&kinds, &values, &order, &uniforms[..15], &params, false).is_err());

        let input = BatchInput {
            n_sessions: 1,
            kinds: &[0, 0, 0, 0],
            values: &values,
            orders: &order,
            uniforms: &uniforms,
        };
        assert!(run_batch(&input, &params, 0).is_err());
    }

    #[test]
    fn zero_steps_or_odd_traders_rejected() {
        let mut p = sample_params();
        p.steps_per_trader = 0;
        assert!(p.validate().is_err());
        let mut p = sample_params();
        p.n_traders = 21;
        assert!(p.validate().is_err());
        let mut p = sample_params();
        p.n_traders = 0;
        assert!(p.validate().is_err());
    }

    #[test]
    fn canonical_apportion_matches_expected() {
        assert_eq!(
            canonical_apportion([0.5, 0.25, 0.25], 20).unwrap(),
            [10, 5, 5]
        );
        assert!(canonical_apportion([0.6, 0.6, 0.0], 20).is_err());
    }

    #[test]
    fn kind_constants_are_stable() {
        assert_eq!(
            KIND_NAMES,
            ["zi_c", "zi_u", "smart_value"],
            "kind ordering is part of the config and serialization contract"
        );
        assert_eq!(KIND_ZI_C, 0);
        assert_eq!(KIND_ZI_U, 1);
        assert_eq!(KIND_SMART_VALUE, 2);
    }
}
