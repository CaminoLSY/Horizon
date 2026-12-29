//! Heterogeneous trader rules, market parameters, deterministic weight apportionment and
//! exact integer utility accounting for the double-auction market.

use crate::lob::Side;

pub const KIND_ZI_C: i64 = 0;
pub const KIND_ZI_U: i64 = 1;
pub const KIND_SMART_VALUE: i64 = 2;
pub const N_KINDS: usize = 3;
pub const KIND_NAMES: [&str; N_KINDS] = ["zi_c", "zi_u", "smart_value"];

/// Validation tolerance for fractional population weights (sum must equal one).
pub const WEIGHT_SUM_TOL: f64 = 1e-9;

/// Complete market configuration. Values and costs are private integer ticks bounded by the
/// public price tick grid `[price_floor, price_cap]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MarketParams {
    pub n_traders: usize,
    pub steps_per_trader: usize,
    pub v_min: i64,
    pub v_max: i64,
    pub c_min: i64,
    pub c_max: i64,
    pub price_floor: i64,
    pub price_cap: i64,
    pub value_margin: i64,
    pub reference_price: i64,
    pub reference_half_width: i64,
}

impl MarketParams {
    /// Validate all parameter ranges. Returns a human-readable error instead of panicking.
    pub fn validate(&self) -> Result<(), String> {
        if self.n_traders < 2 || self.n_traders % 2 != 0 {
            return Err(format!(
                "n_traders must be a positive even integer >= 2 (got {})",
                self.n_traders
            ));
        }
        if self.steps_per_trader < 1 {
            return Err(format!(
                "steps_per_trader must be >= 1 (got {})",
                self.steps_per_trader
            ));
        }
        if self.price_floor < 0 {
            return Err(format!(
                "price_floor must be non-negative (got {})",
                self.price_floor
            ));
        }
        if self.price_cap <= self.price_floor {
            return Err(format!(
                "price_cap ({}) must exceed price_floor ({})",
                self.price_cap, self.price_floor
            ));
        }
        if self.price_cap > 1_000_000_000 {
            return Err(format!(
                "price_cap must be <= 1_000_000_000 to keep integer sums safe (got {})",
                self.price_cap
            ));
        }
        if self.v_min > self.v_max {
            return Err(format!(
                "v_min ({}) must be <= v_max ({})",
                self.v_min, self.v_max
            ));
        }
        if self.c_min > self.c_max {
            return Err(format!(
                "c_min ({}) must be <= c_max ({})",
                self.c_min, self.c_max
            ));
        }
        if self.v_min < self.price_floor || self.v_max > self.price_cap {
            return Err(format!(
                "buyer values [{}, {}] must lie inside the price grid [{}, {}]",
                self.v_min, self.v_max, self.price_floor, self.price_cap
            ));
        }
        if self.c_min < self.price_floor || self.c_max > self.price_cap {
            return Err(format!(
                "seller costs [{}, {}] must lie inside the price grid [{}, {}]",
                self.c_min, self.c_max, self.price_floor, self.price_cap
            ));
        }
        if self.value_margin < 0 {
            return Err(format!(
                "value_margin must be non-negative (got {})",
                self.value_margin
            ));
        }
        if self.reference_half_width < 0 {
            return Err(format!(
                "reference_half_width must be non-negative (got {})",
                self.reference_half_width
            ));
        }
        let anchor_lo = self
            .reference_price
            .checked_sub(self.reference_half_width)
            .ok_or_else(|| "reference_price - reference_half_width underflows".to_string())?;
        let anchor_hi = self
            .reference_price
            .checked_add(self.reference_half_width)
            .ok_or_else(|| "reference_price + reference_half_width overflows".to_string())?;
        if anchor_lo < self.price_floor || anchor_hi > self.price_cap {
            return Err(format!(
                "smart-value reference band [{anchor_lo}, {anchor_hi}] must lie inside the price grid [{}, {}]",
                self.price_floor, self.price_cap
            ));
        }
        Ok(())
    }

    /// Inclusive smart-value reference band `[reference_price - half_width, reference_price + half_width]`.
    pub fn anchor_bounds(&self) -> (i64, i64) {
        (
            self.reference_price - self.reference_half_width,
            self.reference_price + self.reference_half_width,
        )
    }
}

/// Largest-remainder apportionment of fractional weights into integer seats.
///
/// `weights` are ordered `[zi_c, zi_u, smart_value]`. Each weight must be finite and
/// non-negative, the weights must sum to one within `WEIGHT_SUM_TOL`, and the seat counts are
/// `floor(weight * seats)` plus one seat for each of the largest fractional remainders (ties
/// broken by canonical kind order).
pub fn apportion_counts(weights: [f64; N_KINDS], seats: usize) -> Result<[usize; N_KINDS], String> {
    if weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
        return Err("weights must be finite and non-negative".to_string());
    }
    let total: f64 = weights.iter().sum();
    if (total - 1.0).abs() > WEIGHT_SUM_TOL {
        return Err(format!(
            "weights must sum to 1 within {WEIGHT_SUM_TOL} (got {total})"
        ));
    }
    let mut counts = [0usize; N_KINDS];
    let mut remainders = [0f64; N_KINDS];
    let mut assigned = 0usize;
    for (kind, weight) in weights.iter().enumerate() {
        let raw = weight * seats as f64;
        let floored = raw.floor();
        counts[kind] = floored as usize;
        remainders[kind] = raw - floored;
        assigned += counts[kind];
    }
    if assigned > seats {
        return Err(format!(
            "weight apportionment assigned {assigned} seats out of {seats}"
        ));
    }
    let mut order: Vec<usize> = (0..N_KINDS).collect();
    order.sort_by(|&a, &b| {
        remainders[b]
            .total_cmp(&remainders[a])
            .then_with(|| a.cmp(&b))
    });
    let mut remaining = seats - assigned;
    let mut cursor = 0usize;
    while remaining > 0 {
        if cursor >= N_KINDS {
            return Err(format!(
                "weight apportionment left {remaining} unassigned seats"
            ));
        }
        counts[order[cursor]] += 1;
        remaining -= 1;
        cursor += 1;
    }
    Ok(counts)
}

/// Map a uniform draw `u` in `[0, 1)` to an integer in `[lo, hi]` (inclusive):
/// `lo + floor(u * (hi - lo + 1))`, clipped to the range to guard floating-point edge cases.
pub fn uniform_int(lo: i64, hi: i64, u: f64) -> Result<i64, String> {
    if lo > hi {
        return Err(format!("empty integer price range [{lo}, {hi}]"));
    }
    if !u.is_finite() || !(0.0..1.0).contains(&u) {
        return Err(format!(
            "uniform draw must be finite and in [0, 1) (got {u})"
        ));
    }
    let span = (hi - lo + 1) as f64;
    let offset = ((u * span).floor() as i64).clamp(0, hi - lo);
    Ok(lo + offset)
}

/// Compute the limit price for a trader's activation. `best_bid` / `best_ask` are the public
/// top-of-book quotes after the trader's previous resting order has been cancelled.
///
/// Rules (all integer ticks):
/// * `zi_c` buyer: `U_int[max(price_floor, best_bid + 1), v]` if `best_bid + 1 <= v` and a
///   best bid exists, otherwise `U_int[price_floor, v]`.
/// * `zi_c` seller: `U_int[c, min(price_cap, best_ask - 1)]` if `best_ask - 1 >= c` and a best
///   ask exists, otherwise `U_int[c, price_cap]`.
/// * `zi_u`: `U_int[price_floor, price_cap]` ignoring private value/cost.
/// * `smart_value` buyer: abstain unless `v - margin >= anchor_lo`; otherwise quote
///   `min(v - margin, anchor_hi)`.
/// * `smart_value` seller: abstain unless `c + margin <= anchor_hi`; otherwise quote
///   `max(c + margin, anchor_lo)`.
///
/// `anchor_lo = reference_price - reference_half_width`, `anchor_hi = reference_price +
/// reference_half_width`.
#[allow(clippy::too_many_arguments)]
pub fn quote_price(
    kind: i64,
    side: Side,
    limit_value: i64,
    u: f64,
    best_bid: Option<i64>,
    best_ask: Option<i64>,
    params: &MarketParams,
) -> Result<Option<i64>, String> {
    let (anchor_lo, anchor_hi) = params.anchor_bounds();
    let quote = match (kind, side) {
        (KIND_ZI_C, Side::Buy) => {
            let lo = match best_bid {
                Some(b) if b.saturating_add(1) <= limit_value => {
                    params.price_floor.max(b.saturating_add(1))
                }
                _ => params.price_floor,
            };
            Some(uniform_int(lo, limit_value, u)?)
        }
        (KIND_ZI_C, Side::Sell) => {
            let hi = match best_ask {
                Some(a) if a.saturating_sub(1) >= limit_value => {
                    params.price_cap.min(a.saturating_sub(1))
                }
                _ => params.price_cap,
            };
            Some(uniform_int(limit_value, hi, u)?)
        }
        (KIND_ZI_U, _) => Some(uniform_int(params.price_floor, params.price_cap, u)?),
        (KIND_SMART_VALUE, Side::Buy) => {
            let max_pay = limit_value
                .checked_sub(params.value_margin)
                .ok_or_else(|| "buyer value minus margin underflows".to_string())?;
            if max_pay >= anchor_lo {
                Some(max_pay.min(anchor_hi))
            } else {
                None
            }
        }
        (KIND_SMART_VALUE, Side::Sell) => {
            let min_recv = limit_value
                .checked_add(params.value_margin)
                .ok_or_else(|| "seller cost plus margin overflows".to_string())?;
            if min_recv <= anchor_hi {
                Some(min_recv.max(anchor_lo))
            } else {
                None
            }
        }
        _ => return Err(format!("unknown trader kind code {kind}")),
    };
    if let Some(p) = quote {
        if p < params.price_floor || p > params.price_cap {
            return Err(format!(
                "trader quote {p} escaped the price grid [{}, {}]",
                params.price_floor, params.price_cap
            ));
        }
    }
    Ok(quote)
}

/// Private state and ledger of one trader within a session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Trader {
    pub kind: i64,
    pub side: Side,
    pub limit_value: i64,
    pub filled: bool,
    pub cash_delta: i64,
    pub resting_order_id: Option<u64>,
}

impl Trader {
    pub fn new(kind: i64, side: Side, limit_value: i64) -> Result<Self, String> {
        if !(0..N_KINDS as i64).contains(&kind) {
            return Err(format!("unknown trader kind code {kind}"));
        }
        Ok(Self {
            kind,
            side,
            limit_value,
            filled: false,
            cash_delta: 0,
            resting_order_id: None,
        })
    }

    /// Realized private-value utility in integer ticks.
    ///
    /// Buyers: `v * qty - cash_spent = v + cash_delta` when filled, otherwise 0.
    /// Sellers: `cash_received - c * qty = cash_delta - c` when filled, otherwise 0.
    pub fn utility(&self) -> i64 {
        if self.filled {
            match self.side {
                Side::Buy => self.limit_value + self.cash_delta,
                Side::Sell => self.cash_delta - self.limit_value,
            }
        } else {
            0
        }
    }
}

/// Side of trader index `i`: the first `n_traders / 2` indices are buyers, the rest sellers.
pub fn side_of_index(index: usize, n_traders: usize) -> Side {
    if index < n_traders / 2 {
        Side::Buy
    } else {
        Side::Sell
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn apportion_counts_is_exact_largest_remainder() {
        assert_eq!(apportion_counts([1.0, 0.0, 0.0], 20).unwrap(), [20, 0, 0]);
        assert_eq!(apportion_counts([0.5, 0.0, 0.5], 20).unwrap(), [10, 0, 10]);
        assert_eq!(apportion_counts([0.5, 0.25, 0.25], 10).unwrap(), [5, 3, 2]);
        // 10 * 0.4 = 4.0, 10 * 0.35 = 3.5, 10 * 0.25 = 2.5: tie at 0.5 goes to lower kind code.
        assert_eq!(apportion_counts([0.4, 0.35, 0.25], 10).unwrap(), [4, 4, 2]);
        let counts = apportion_counts([0.34, 0.33, 0.33], 20).unwrap();
        assert_eq!(counts.iter().sum::<usize>(), 20);
    }

    #[test]
    fn apportion_counts_rejects_invalid_weights() {
        assert!(apportion_counts([0.5, 0.5, 0.5], 10).is_err());
        assert!(apportion_counts([0.8, 0.1, 0.0], 10).is_err());
        assert!(apportion_counts([-0.1, 0.6, 0.5], 10).is_err());
        assert!(apportion_counts([f64::NAN, 0.5, 0.5], 10).is_err());
        assert!(apportion_counts([f64::INFINITY, 0.0, 0.0], 10).is_err());
    }

    #[test]
    fn uniform_int_respects_bounds_and_truncation() {
        assert_eq!(uniform_int(10, 10, 0.9999).unwrap(), 10);
        assert_eq!(uniform_int(0, 9, 0.0).unwrap(), 0);
        assert_eq!(uniform_int(0, 9, 0.999999).unwrap(), 9);
        assert_eq!(uniform_int(5, 7, 0.34).unwrap(), 6); // floor(0.34 * 3) = 1
        assert!(uniform_int(5, 4, 0.5).is_err());
        assert!(uniform_int(0, 10, 1.0).is_err());
        assert!(uniform_int(0, 10, -0.1).is_err());
        assert!(uniform_int(0, 10, f64::NAN).is_err());
    }

    #[test]
    fn params_validate_rejects_bad_ranges() {
        sample_params().validate().unwrap();
        let mut p = sample_params();
        p.n_traders = 39;
        assert!(p.validate().is_err());
        let mut p = sample_params();
        p.v_min = 201;
        assert!(p.validate().is_err());
        let mut p = sample_params();
        p.c_min = 151;
        assert!(p.validate().is_err());
        let mut p = sample_params();
        p.price_cap = p.price_floor;
        assert!(p.validate().is_err());
        let mut p = sample_params();
        p.reference_price = 500;
        assert!(p.validate().is_err());
        let mut p = sample_params();
        p.value_margin = -1;
        assert!(p.validate().is_err());
    }

    #[test]
    fn zi_c_quotes_never_violate_private_bounds() {
        let params = sample_params();
        for seed in 0..10_000u64 {
            let u = ((seed.wrapping_mul(6364136223846793005).wrapping_add(1)) >> 11) as f64
                / ((1u64 << 53) as f64);
            for v in [100, 125, 150, 200] {
                let bb = Some(120 + (seed as i64 % 90));
                let q = quote_price(KIND_ZI_C, Side::Buy, v, u, bb, None, &params)
                    .unwrap()
                    .unwrap();
                assert!(q <= v && q >= params.price_floor);
                let c = 50 + (seed as i64 % 101);
                let ba = Some(60 + (seed as i64 % 200));
                let q = quote_price(KIND_ZI_C, Side::Sell, c, u, None, ba, &params)
                    .unwrap()
                    .unwrap();
                assert!(q >= c && q <= params.price_cap);
            }
        }
    }

    #[test]
    fn smart_value_respects_band_margin_and_abstention() {
        let params = sample_params();
        // Buyer with v=110: max_pay=104 < anchor_lo=113 -> abstain.
        assert_eq!(
            quote_price(KIND_SMART_VALUE, Side::Buy, 110, 0.5, None, None, &params).unwrap(),
            None
        );
        // Buyer with v=190: max_pay=184, capped at anchor_hi=137.
        assert_eq!(
            quote_price(KIND_SMART_VALUE, Side::Buy, 190, 0.5, None, None, &params).unwrap(),
            Some(137)
        );
        // Buyer with v=125: max_pay=119 within band.
        assert_eq!(
            quote_price(KIND_SMART_VALUE, Side::Buy, 125, 0.5, None, None, &params).unwrap(),
            Some(119)
        );
        // Seller with c=140: min_recv=146 > anchor_hi=137 -> abstain.
        assert_eq!(
            quote_price(KIND_SMART_VALUE, Side::Sell, 140, 0.5, None, None, &params).unwrap(),
            None
        );
        // Seller with c=50: min_recv=56, floored at anchor_lo=113.
        assert_eq!(
            quote_price(KIND_SMART_VALUE, Side::Sell, 50, 0.5, None, None, &params).unwrap(),
            Some(113)
        );
        // Seller with c=100: min_recv=106 floored at 113.
        assert_eq!(
            quote_price(KIND_SMART_VALUE, Side::Sell, 100, 0.5, None, None, &params).unwrap(),
            Some(113)
        );
    }

    #[test]
    fn trader_utility_accounting_is_exact() {
        let mut buyer = Trader::new(KIND_ZI_C, Side::Buy, 150).unwrap();
        assert_eq!(buyer.utility(), 0);
        buyer.filled = true;
        buyer.cash_delta = -120;
        assert_eq!(buyer.utility(), 30);
        let mut seller = Trader::new(KIND_ZI_U, Side::Sell, 80).unwrap();
        seller.filled = true;
        seller.cash_delta = 95;
        assert_eq!(seller.utility(), 15);
        seller.cash_delta = 60;
        assert_eq!(seller.utility(), -20);
        assert_eq!(side_of_index(0, 40), Side::Buy);
        assert_eq!(side_of_index(19, 40), Side::Buy);
        assert_eq!(side_of_index(20, 40), Side::Sell);
    }
}
