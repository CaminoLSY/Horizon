//! Integer-tick limit order book with strict price-time priority.
//!
//! The engine is self-contained: a `BTreeMap` per side maps price levels to FIFO `VecDeque`
//! queues, and an auxiliary `HashMap` locates resting orders for cancellation. Incoming limit
//! orders match against the opposite side while the limit price allows it and trade at the
//! resting maker's price; any unfilled remainder rests at the incoming order's limit price.
//! Quantities are generic positive integers in this module (the agent market submits unit
//! orders, while unit tests exercise multi-unit fills and partial remainders).

use std::collections::{BTreeMap, HashMap, VecDeque};

/// Side of an order or trade. Numeric values are the canonical wire encoding: 0 = buy, 1 = sell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Buy,
    Sell,
}

impl Side {
    pub fn code(self) -> i64 {
        match self {
            Side::Buy => 0,
            Side::Sell => 1,
        }
    }
}

/// A resting order with remaining quantity at a price level.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RestingOrder {
    pub order_id: u64,
    pub trader: usize,
    pub price: i64,
    pub qty: i64,
}

/// One execution against a resting order, at the maker's price.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fill {
    pub maker_order_id: u64,
    pub taker_order_id: u64,
    pub maker_trader: usize,
    pub taker_trader: usize,
    pub price: i64,
    pub qty: i64,
}

/// Limit order book with price-time priority.
#[derive(Clone, Debug, Default)]
pub struct LimitOrderBook {
    bids: BTreeMap<i64, VecDeque<RestingOrder>>,
    asks: BTreeMap<i64, VecDeque<RestingOrder>>,
    loc: HashMap<u64, (Side, i64)>,
    resting_count: usize,
}

impl LimitOrderBook {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn best_bid(&self) -> Option<i64> {
        self.bids.keys().next_back().copied()
    }

    pub fn best_ask(&self) -> Option<i64> {
        self.asks.keys().next().copied()
    }

    pub fn resting_count(&self) -> usize {
        self.resting_count
    }

    pub fn bid_levels(&self) -> usize {
        self.bids.len()
    }

    pub fn ask_levels(&self) -> usize {
        self.asks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.resting_count == 0
    }

    /// Submit a limit order with `qty > 0`. Matches opposite-side resting orders in price-time
    /// priority at their resting prices and emits one `Fill` per execution. Any unfilled
    /// remainder rests at `price`. Returns `Err` only for non-positive quantity.
    pub fn submit_limit_order(
        &mut self,
        order_id: u64,
        trader: usize,
        side: Side,
        price: i64,
        qty: i64,
    ) -> Result<Vec<Fill>, String> {
        if qty <= 0 {
            return Err("order quantity must be positive".to_string());
        }
        let mut remaining = qty;
        let mut fills: Vec<Fill> = Vec::new();
        match side {
            Side::Buy => {
                while remaining > 0 {
                    let Some((&ask_price, _)) = self.asks.first_key_value() else {
                        break;
                    };
                    if ask_price > price {
                        break;
                    }
                    let level_empty = {
                        let queue = self
                            .asks
                            .get_mut(&ask_price)
                            .expect("best ask level must exist");
                        let mut resting = queue
                            .pop_front()
                            .expect("ask price level must not be empty");
                        let fill_qty = remaining.min(resting.qty);
                        fills.push(Fill {
                            maker_order_id: resting.order_id,
                            taker_order_id: order_id,
                            maker_trader: resting.trader,
                            taker_trader: trader,
                            price: ask_price,
                            qty: fill_qty,
                        });
                        remaining -= fill_qty;
                        if resting.qty > fill_qty {
                            resting.qty -= fill_qty;
                            queue.push_front(resting);
                        } else {
                            self.loc.remove(&resting.order_id);
                            self.resting_count -= 1;
                        }
                        queue.is_empty()
                    };
                    if level_empty {
                        self.asks.remove(&ask_price);
                    }
                }
                if remaining > 0 {
                    self.insert_resting(order_id, trader, Side::Buy, price, remaining);
                }
            }
            Side::Sell => {
                while remaining > 0 {
                    let Some((&bid_price, _)) = self.bids.last_key_value() else {
                        break;
                    };
                    if bid_price < price {
                        break;
                    }
                    let level_empty = {
                        let queue = self
                            .bids
                            .get_mut(&bid_price)
                            .expect("best bid level must exist");
                        let mut resting = queue
                            .pop_front()
                            .expect("bid price level must not be empty");
                        let fill_qty = remaining.min(resting.qty);
                        fills.push(Fill {
                            maker_order_id: resting.order_id,
                            taker_order_id: order_id,
                            maker_trader: resting.trader,
                            taker_trader: trader,
                            price: bid_price,
                            qty: fill_qty,
                        });
                        remaining -= fill_qty;
                        if resting.qty > fill_qty {
                            resting.qty -= fill_qty;
                            queue.push_front(resting);
                        } else {
                            self.loc.remove(&resting.order_id);
                            self.resting_count -= 1;
                        }
                        queue.is_empty()
                    };
                    if level_empty {
                        self.bids.remove(&bid_price);
                    }
                }
                if remaining > 0 {
                    self.insert_resting(order_id, trader, Side::Sell, price, remaining);
                }
            }
        }
        Ok(fills)
    }

    fn insert_resting(&mut self, order_id: u64, trader: usize, side: Side, price: i64, qty: i64) {
        let order = RestingOrder {
            order_id,
            trader,
            price,
            qty,
        };
        match side {
            Side::Buy => {
                self.bids.entry(price).or_default().push_back(order);
            }
            Side::Sell => {
                self.asks.entry(price).or_default().push_back(order);
            }
        }
        self.loc.insert(order_id, (side, price));
        self.resting_count += 1;
    }

    /// Cancel a resting order and return its remaining quantity. Unknown or already-filled IDs
    /// are a deterministic no-op returning `None`.
    pub fn cancel_order(&mut self, order_id: u64) -> Option<RestingOrder> {
        let (side, price) = self.loc.remove(&order_id)?;
        let removed = match side {
            Side::Buy => {
                let queue = self.bids.get_mut(&price).expect("resting bid level");
                let position = queue.iter().position(|o| o.order_id == order_id)?;
                let removed = queue.remove(position).expect("located resting order");
                if queue.is_empty() {
                    self.bids.remove(&price);
                }
                removed
            }
            Side::Sell => {
                let queue = self.asks.get_mut(&price).expect("resting ask level");
                let position = queue.iter().position(|o| o.order_id == order_id)?;
                let removed = queue.remove(position).expect("located resting order");
                if queue.is_empty() {
                    self.asks.remove(&price);
                }
                removed
            }
        };
        self.resting_count -= 1;
        Some(removed)
    }

    /// Book hygiene invariant used in tests and after session end: bids strictly below asks.
    pub fn assert_uncrossed(&self) -> Result<(), String> {
        if let (Some(b), Some(a)) = (self.best_bid(), self.best_ask()) {
            if b >= a {
                return Err(format!("crossed book: best bid {b} >= best ask {a}"));
            }
        }
        if self.resting_count != self.loc.len() {
            return Err(format!(
                "resting count {} does not match location index {}",
                self.resting_count,
                self.loc.len()
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn price_priority_and_maker_price_execution() {
        let mut book = LimitOrderBook::new();
        assert!(book
            .submit_limit_order(1, 10, Side::Sell, 105, 1)
            .unwrap()
            .is_empty());
        assert!(book
            .submit_limit_order(2, 11, Side::Sell, 101, 1)
            .unwrap()
            .is_empty());
        assert!(book
            .submit_limit_order(3, 12, Side::Sell, 103, 1)
            .unwrap()
            .is_empty());
        assert_eq!(book.best_ask(), Some(101));
        let fills = book.submit_limit_order(4, 1, Side::Buy, 105, 1).unwrap();
        assert_eq!(fills.len(), 1);
        // Best-priced ask (101) executes first, at the maker's ask price.
        assert_eq!(fills[0].maker_order_id, 2);
        assert_eq!(fills[0].price, 101);
        assert_eq!(book.best_ask(), Some(103));
        assert_eq!(book.resting_count(), 2);
        book.assert_uncrossed().unwrap();
    }

    #[test]
    fn time_priority_fifo_at_same_price() {
        let mut book = LimitOrderBook::new();
        for (id, trader) in [(1, 1), (2, 2), (3, 3)] {
            book.submit_limit_order(id, trader, Side::Buy, 100, 1)
                .unwrap();
        }
        let fills = book.submit_limit_order(4, 9, Side::Sell, 100, 2).unwrap();
        assert_eq!(fills.len(), 2);
        assert_eq!(fills[0].maker_order_id, 1);
        assert_eq!(fills[0].taker_order_id, 4);
        assert_eq!(fills[1].maker_order_id, 2);
        assert_eq!(fills[0].price, 100);
        assert_eq!(fills[1].price, 100);
        assert_eq!(book.resting_count(), 1);
        let fills2 = book.submit_limit_order(5, 10, Side::Sell, 99, 1).unwrap();
        assert_eq!(fills2[0].maker_order_id, 3);
        assert_eq!(fills2[0].price, 100);
        assert!(book.is_empty());
    }

    #[test]
    fn multi_unit_sweep_and_partial_remainder_executes_at_maker_prices() {
        let mut book = LimitOrderBook::new();
        book.submit_limit_order(1, 1, Side::Sell, 100, 2).unwrap();
        book.submit_limit_order(2, 2, Side::Sell, 102, 3).unwrap();
        let fills = book.submit_limit_order(3, 7, Side::Buy, 102, 4).unwrap();
        assert_eq!(fills.len(), 2);
        assert_eq!(fills[0].qty, 2);
        assert_eq!(fills[0].price, 100);
        assert_eq!(fills[1].qty, 2);
        assert_eq!(fills[1].price, 102);
        // One unit of order 2 remains at the front of the 102 ask level.
        assert_eq!(book.resting_count(), 1);
        assert_eq!(book.best_ask(), Some(102));
        let fills2 = book.submit_limit_order(4, 8, Side::Buy, 101, 1).unwrap();
        assert_eq!(fills2.len(), 0);
        assert_eq!(book.best_bid(), Some(101));
        assert_eq!(book.best_ask(), Some(102));
        book.assert_uncrossed().unwrap();
    }

    #[test]
    fn unfilled_remainder_rests_at_incoming_limit_price() {
        let mut book = LimitOrderBook::new();
        book.submit_limit_order(1, 1, Side::Sell, 105, 1).unwrap();
        let fills = book.submit_limit_order(2, 2, Side::Buy, 110, 3).unwrap();
        assert_eq!(fills.len(), 1);
        assert_eq!(fills[0].qty, 1);
        assert_eq!(fills[0].price, 105);
        assert_eq!(book.best_bid(), Some(110));
        assert_eq!(book.best_ask(), None);
        assert_eq!(book.resting_count(), 1);
    }

    #[test]
    fn cancel_removes_only_target_and_unknown_is_noop() {
        let mut book = LimitOrderBook::new();
        book.submit_limit_order(1, 1, Side::Buy, 99, 1).unwrap();
        book.submit_limit_order(2, 2, Side::Buy, 99, 1).unwrap();
        book.submit_limit_order(3, 3, Side::Buy, 98, 1).unwrap();
        let removed = book.cancel_order(1).unwrap();
        assert_eq!(removed.order_id, 1);
        assert_eq!(removed.qty, 1);
        assert!(book.cancel_order(1).is_none());
        assert!(book.cancel_order(999).is_none());
        assert_eq!(book.resting_count(), 2);
        assert_eq!(book.best_bid(), Some(99));
        // Remaining order at 99 still has priority over the 98 bid.
        let fills = book.submit_limit_order(4, 4, Side::Sell, 98, 1).unwrap();
        assert_eq!(fills[0].maker_order_id, 2);
        assert_eq!(fills[0].price, 99);
        assert_eq!(book.best_bid(), Some(98));
    }

    #[test]
    fn empty_book_quotes_and_zero_qty_validation() {
        let mut book = LimitOrderBook::new();
        assert_eq!(book.best_bid(), None);
        assert_eq!(book.best_ask(), None);
        assert!(book.submit_limit_order(1, 0, Side::Buy, 100, 0).is_err());
        assert!(book.submit_limit_order(1, 0, Side::Buy, 100, -3).is_err());
        assert_eq!(book.resting_count(), 0);
    }
}
