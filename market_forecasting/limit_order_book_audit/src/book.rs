//! Deterministic integer-tick limit order book with price-time priority.
//!
//! * Bids live in `BTreeMap<Reverse<i64>, VecDeque<Order>>` so `first_key_value()` is the highest
//!   bid; asks live in `BTreeMap<i64, VecDeque<Order>>` so `first_key_value()` is the lowest ask.
//! * A limit order matches immediately while the opposite best price crosses its limit
//!   (buy: `best_ask <= limit_price`, sell: `best_bid >= limit_price`). Trades execute at the
//!   resting maker's price, and at equal prices the FIFO queue decides which maker fills first.
//! * An auxiliary `index: HashMap<order_id, (side, price)>` locates a resting order's price level
//!   in O(1); removing it from that level's `VecDeque` is O(orders at that level).
//! * A per-order ledger records initial, resting, filled and cancelled quantity so that
//!   `remaining + filled + cancelled == initial` can be audited for every order, while global
//!   counters allow an O(1) conservation check after every event.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt;

use crate::hash_chain::{
    EventHeader, Fill, HashChain, EVENT_TAG_CANCEL, EVENT_TAG_LIMIT, SIDE_BUY_BYTE,
    SIDE_CANCEL_BYTE, SIDE_SELL_BYTE,
};

/// Raw event type tag for a new limit order.
pub const RAW_LIMIT: i64 = 1;
/// Raw event type tag for a cancel request.
pub const RAW_CANCEL: i64 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Buy,
    Sell,
}

impl Side {
    fn byte(self) -> u8 {
        match self {
            Side::Buy => SIDE_BUY_BYTE,
            Side::Sell => SIDE_SELL_BYTE,
        }
    }
}

/// A resting order: unique id and strictly positive remaining quantity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Order {
    pub order_id: u64,
    pub qty: i64,
}

/// Validated input event. `side` is 0 (buy) or 1 (sell) for limits and -1 for cancels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InputEvent {
    pub event_type: u8,
    pub order_id: u64,
    pub side: i8,
    pub price_ticks: i64,
    pub qty: i64,
}

/// Per-order accounting ledger entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrderLedger {
    pub initial_qty: i64,
    pub remaining_resting: i64,
    pub filled: i64,
    pub cancelled: i64,
}

/// Columnar int64 event batch (one slice per field, all of equal length).
#[derive(Clone, Copy, Debug)]
pub struct Columns<'a> {
    pub event_type: &'a [i64],
    pub order_id: &'a [i64],
    pub side: &'a [i64],
    pub price_ticks: &'a [i64],
    pub qty: &'a [i64],
}

impl Columns<'_> {
    pub fn len(&self) -> usize {
        self.event_type.len()
    }

    pub fn is_empty(&self) -> bool {
        self.event_type.is_empty()
    }

    /// Lengths of all five columns must match.
    pub fn check_lengths(&self) -> Result<usize, BookError> {
        let n = self.event_type.len();
        if self.order_id.len() != n
            || self.side.len() != n
            || self.price_ticks.len() != n
            || self.qty.len() != n
        {
            return Err(BookError::ColumnLengthMismatch {
                event_type: n,
                order_id: self.order_id.len(),
                side: self.side.len(),
                price_ticks: self.price_ticks.len(),
                qty: self.qty.len(),
            });
        }
        Ok(n)
    }

    fn parse(&self, i: usize) -> Result<InputEvent, BookError> {
        validate_raw(
            self.event_type[i],
            self.order_id[i],
            self.side[i],
            self.price_ticks[i],
            self.qty[i],
        )
    }
}

/// Output record for one processed event.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EventRecord {
    pub seq: u64,
    pub event: InputEvent,
    pub fills: Vec<Fill>,
    pub cancelled_qty: i64,
    /// Chain value after this event (meaningful only when hashing is enabled).
    pub chain_hash: [u8; 32],
}

impl EventRecord {
    fn empty() -> Self {
        Self {
            seq: 0,
            event: InputEvent {
                event_type: 0,
                order_id: 0,
                side: 0,
                price_ticks: 0,
                qty: 0,
            },
            fills: Vec::new(),
            cancelled_qty: 0,
            chain_hash: [0u8; 32],
        }
    }
}

/// Result of processing a batch.
#[derive(Clone, Debug)]
pub struct BatchOutput {
    /// Per-event records; empty when `collect` is false.
    pub records: Vec<EventRecord>,
    /// Per-event chain values; empty when `collect` is false or hashing is disabled.
    pub chain_hashes: Vec<[u8; 32]>,
    pub events_processed: usize,
}

/// O(1) snapshot of the book's counters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Summary {
    pub events_processed: u64,
    pub open_orders: usize,
    pub best_bid: Option<i64>,
    pub best_ask: Option<i64>,
    pub total_limit_qty_submitted: i64,
    pub total_open_resting_qty: i64,
    /// Sum over orders of their own filled quantity. Each trade adds its quantity to both the
    /// maker and the taker order, so this equals twice `total_traded_qty`.
    pub total_filled_qty: i64,
    /// Traded volume: every fill counted once.
    pub total_traded_qty: i64,
    pub total_cancelled_qty: i64,
    pub qty_residual: i64,
    pub submitted_orders: usize,
    pub trade_count: u64,
    pub hash_chain_enabled: bool,
    pub final_chain_hex: String,
}

/// Validation / bookkeeping errors. All of them are reported to Python as `ValueError`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BookError {
    ColumnLengthMismatch {
        event_type: usize,
        order_id: usize,
        side: usize,
        price_ticks: usize,
        qty: usize,
    },
    InvalidEventType(i64),
    InvalidOrderId(i64),
    InvalidSide(i64),
    InvalidPrice(i64),
    InvalidQty(i64),
    InvalidCancelFields {
        side: i64,
        price_ticks: i64,
        qty: i64,
    },
    DuplicateOrderId(u64),
    QuantityOverflow,
    SeqOverflow,
}

impl fmt::Display for BookError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BookError::ColumnLengthMismatch { event_type, order_id, side, price_ticks, qty } => write!(
                f,
                "column length mismatch: event_type={event_type}, order_id={order_id}, side={side}, \
                 price_ticks={price_ticks}, qty={qty}"
            ),
            BookError::InvalidEventType(v) => write!(f, "invalid event_type {v}: expected 1 (limit) or 2 (cancel)"),
            BookError::InvalidOrderId(v) => write!(f, "invalid order_id {v}: must be a positive integer"),
            BookError::InvalidSide(v) => write!(f, "invalid side {v}: expected 0 (buy) or 1 (sell)"),
            BookError::InvalidPrice(v) => write!(f, "invalid price_ticks {v}: must be a positive integer"),
            BookError::InvalidQty(v) => write!(f, "invalid qty {v}: must be a positive integer"),
            BookError::InvalidCancelFields { side, price_ticks, qty } => write!(
                f,
                "invalid cancel event fields: side={side}, price_ticks={price_ticks}, qty={qty}; \
                 cancel events require side=-1, price_ticks=0, qty=0"
            ),
            BookError::DuplicateOrderId(id) => write!(f, "duplicate order_id {id}: limit order ids must be unique"),
            BookError::QuantityOverflow => write!(f, "cumulative quantity overflow"),
            BookError::SeqOverflow => write!(f, "sequence number overflow"),
        }
    }
}

impl std::error::Error for BookError {}

/// Validate raw integer fields and normalise them into an [`InputEvent`].
pub fn validate_raw(
    event_type: i64,
    order_id: i64,
    side: i64,
    price_ticks: i64,
    qty: i64,
) -> Result<InputEvent, BookError> {
    if order_id <= 0 {
        return Err(BookError::InvalidOrderId(order_id));
    }
    match event_type {
        RAW_LIMIT => {
            if side != 0 && side != 1 {
                return Err(BookError::InvalidSide(side));
            }
            if price_ticks <= 0 {
                return Err(BookError::InvalidPrice(price_ticks));
            }
            if qty <= 0 {
                return Err(BookError::InvalidQty(qty));
            }
            Ok(InputEvent {
                event_type: EVENT_TAG_LIMIT,
                order_id: order_id as u64,
                side: side as i8,
                price_ticks,
                qty,
            })
        }
        RAW_CANCEL => {
            if side != -1 || price_ticks != 0 || qty != 0 {
                return Err(BookError::InvalidCancelFields {
                    side,
                    price_ticks,
                    qty,
                });
            }
            Ok(InputEvent {
                event_type: EVENT_TAG_CANCEL,
                order_id: order_id as u64,
                side: -1,
                price_ticks: 0,
                qty: 0,
            })
        }
        other => Err(BookError::InvalidEventType(other)),
    }
}

/// Validate a typed event (used by Rust callers and unit tests).
pub fn validate_typed(ev: &InputEvent) -> Result<InputEvent, BookError> {
    if ev.order_id > i64::MAX as u64 {
        return Err(BookError::InvalidOrderId(-1));
    }
    validate_raw(
        i64::from(ev.event_type),
        ev.order_id as i64,
        i64::from(ev.side),
        ev.price_ticks,
        ev.qty,
    )
}

fn remove_from_level<K: Ord>(
    map: &mut BTreeMap<K, VecDeque<Order>>,
    key: K,
    order_id: u64,
) -> Option<i64> {
    let level = map.get_mut(&key)?;
    let pos = level.iter().position(|o| o.order_id == order_id)?;
    let removed = level.remove(pos)?;
    let empty = level.is_empty();
    if empty {
        map.remove(&key);
    }
    Some(removed.qty)
}

/// The limit order book plus its audit chain and accounting state.
#[derive(Debug)]
pub struct OrderBook {
    bids: BTreeMap<Reverse<i64>, VecDeque<Order>>,
    asks: BTreeMap<i64, VecDeque<Order>>,
    index: HashMap<u64, (Side, i64)>,
    seen_ids: HashSet<u64>,
    ledger: HashMap<u64, OrderLedger>,
    chain: HashChain,
    next_seq: u64,
    total_submitted_qty: i64,
    total_filled_qty: i64,
    total_traded_qty: i64,
    total_open_resting_qty: i64,
    total_cancelled_qty: i64,
    trade_count: u64,
    open_orders: usize,
    fills_scratch: Vec<Fill>,
}

impl OrderBook {
    pub fn new(hash_chain_enabled: bool) -> Self {
        Self {
            bids: BTreeMap::new(),
            asks: BTreeMap::new(),
            index: HashMap::new(),
            seen_ids: HashSet::new(),
            ledger: HashMap::new(),
            chain: HashChain::new(hash_chain_enabled),
            next_seq: 0,
            total_submitted_qty: 0,
            total_filled_qty: 0,
            total_traded_qty: 0,
            total_open_resting_qty: 0,
            total_cancelled_qty: 0,
            trade_count: 0,
            open_orders: 0,
            fills_scratch: Vec::with_capacity(16),
        }
    }

    pub fn next_seq(&self) -> u64 {
        self.next_seq
    }

    pub fn chain_enabled(&self) -> bool {
        self.chain.is_enabled()
    }

    pub fn chain_hex(&self) -> String {
        self.chain.hex()
    }

    pub fn best_bid(&self) -> Option<i64> {
        self.bids
            .first_key_value()
            .map(|(Reverse(price), _)| *price)
    }

    pub fn best_ask(&self) -> Option<i64> {
        self.asks.first_key_value().map(|(price, _)| *price)
    }

    pub fn ledger_entry(&self, order_id: u64) -> Option<OrderLedger> {
        self.ledger.get(&order_id).copied()
    }

    pub fn summary(&self) -> Summary {
        Summary {
            events_processed: self.next_seq,
            open_orders: self.open_orders,
            best_bid: self.best_bid(),
            best_ask: self.best_ask(),
            total_limit_qty_submitted: self.total_submitted_qty,
            total_open_resting_qty: self.total_open_resting_qty,
            total_filled_qty: self.total_filled_qty,
            total_traded_qty: self.total_traded_qty,
            total_cancelled_qty: self.total_cancelled_qty,
            qty_residual: self.total_submitted_qty
                - self.total_filled_qty
                - self.total_open_resting_qty
                - self.total_cancelled_qty,
            submitted_orders: self.seen_ids.len(),
            trade_count: self.trade_count,
            hash_chain_enabled: self.chain.is_enabled(),
            final_chain_hex: self.chain.hex(),
        }
    }

    /// Validate a whole typed batch before any state is mutated (atomic error semantics).
    pub fn validate_batch(&self, events: &[InputEvent]) -> Result<(), BookError> {
        let mut batch_ids: HashSet<u64> = HashSet::with_capacity(events.len());
        let mut submitted: i64 = 0;
        for ev in events {
            let parsed = validate_typed(ev)?;
            if parsed.event_type == EVENT_TAG_LIMIT {
                if self.seen_ids.contains(&parsed.order_id) || !batch_ids.insert(parsed.order_id) {
                    return Err(BookError::DuplicateOrderId(parsed.order_id));
                }
                submitted = submitted
                    .checked_add(parsed.qty)
                    .ok_or(BookError::QuantityOverflow)?;
            }
        }
        self.total_submitted_qty
            .checked_add(submitted)
            .ok_or(BookError::QuantityOverflow)?;
        self.next_seq
            .checked_add(events.len() as u64)
            .ok_or(BookError::SeqOverflow)?;
        Ok(())
    }

    /// Validate a whole columnar batch before any state is mutated.
    pub fn validate_columns(&self, cols: &Columns<'_>) -> Result<(), BookError> {
        let n = cols.check_lengths()?;
        let mut batch_ids: HashSet<u64> = HashSet::with_capacity(n);
        let mut submitted: i64 = 0;
        for i in 0..n {
            let ev = cols.parse(i)?;
            if ev.event_type == EVENT_TAG_LIMIT {
                if self.seen_ids.contains(&ev.order_id) || !batch_ids.insert(ev.order_id) {
                    return Err(BookError::DuplicateOrderId(ev.order_id));
                }
                submitted = submitted
                    .checked_add(ev.qty)
                    .ok_or(BookError::QuantityOverflow)?;
            }
        }
        self.total_submitted_qty
            .checked_add(submitted)
            .ok_or(BookError::QuantityOverflow)?;
        self.next_seq
            .checked_add(n as u64)
            .ok_or(BookError::SeqOverflow)?;
        Ok(())
    }

    /// Process one already validated event at `self.next_seq`. Never panics and cannot fail once
    /// [`OrderBook::validate_batch`] / [`OrderBook::validate_columns`] has accepted the batch.
    fn process_validated(&mut self, ev: InputEvent, record: Option<&mut EventRecord>) {
        let seq = self.next_seq;
        self.fills_scratch.clear();
        let mut cancelled_qty: i64 = 0;
        let header: EventHeader = match ev.event_type {
            EVENT_TAG_LIMIT => {
                let side = if ev.side == 0 { Side::Buy } else { Side::Sell };
                let order_id = ev.order_id;
                self.seen_ids.insert(order_id);
                self.ledger.insert(
                    order_id,
                    OrderLedger {
                        initial_qty: ev.qty,
                        remaining_resting: 0,
                        filled: 0,
                        cancelled: 0,
                    },
                );
                self.total_submitted_qty += ev.qty;
                let mut remaining = ev.qty;

                match side {
                    Side::Buy => {
                        while remaining > 0 {
                            let Some((&best_ask, _)) = self.asks.first_key_value() else {
                                break;
                            };
                            if best_ask > ev.price_ticks {
                                break;
                            }
                            let Some(level) = self.asks.get_mut(&best_ask) else {
                                break;
                            };
                            while remaining > 0 {
                                let Some(front) = level.front_mut() else {
                                    break;
                                };
                                let maker_id = front.order_id;
                                let trade_qty = remaining.min(front.qty);
                                front.qty -= trade_qty;
                                let maker_done = front.qty == 0;
                                if maker_done {
                                    level.pop_front();
                                    self.index.remove(&maker_id);
                                    self.open_orders -= 1;
                                }
                                if let Some(maker) = self.ledger.get_mut(&maker_id) {
                                    maker.remaining_resting -= trade_qty;
                                    maker.filled += trade_qty;
                                }
                                if let Some(taker) = self.ledger.get_mut(&order_id) {
                                    taker.filled += trade_qty;
                                }
                                remaining -= trade_qty;
                                // Each trade fills the maker's and the taker's own order quantity.
                                self.total_filled_qty += 2 * trade_qty;
                                self.total_traded_qty += trade_qty;
                                self.total_open_resting_qty -= trade_qty;
                                self.trade_count += 1;
                                self.fills_scratch.push(Fill {
                                    maker_order_id: maker_id,
                                    taker_order_id: order_id,
                                    price_ticks: best_ask,
                                    qty: trade_qty,
                                });
                            }
                            if level.is_empty() {
                                self.asks.remove(&best_ask);
                            }
                        }
                        if remaining > 0 {
                            self.rest_order(Side::Buy, ev.price_ticks, order_id, remaining);
                        }
                    }
                    Side::Sell => {
                        while remaining > 0 {
                            let Some((&Reverse(best_bid), _)) = self.bids.first_key_value() else {
                                break;
                            };
                            if best_bid < ev.price_ticks {
                                break;
                            }
                            let Some(level) = self.bids.get_mut(&Reverse(best_bid)) else {
                                break;
                            };
                            while remaining > 0 {
                                let Some(front) = level.front_mut() else {
                                    break;
                                };
                                let maker_id = front.order_id;
                                let trade_qty = remaining.min(front.qty);
                                front.qty -= trade_qty;
                                let maker_done = front.qty == 0;
                                if maker_done {
                                    level.pop_front();
                                    self.index.remove(&maker_id);
                                    self.open_orders -= 1;
                                }
                                if let Some(maker) = self.ledger.get_mut(&maker_id) {
                                    maker.remaining_resting -= trade_qty;
                                    maker.filled += trade_qty;
                                }
                                if let Some(taker) = self.ledger.get_mut(&order_id) {
                                    taker.filled += trade_qty;
                                }
                                remaining -= trade_qty;
                                // Each trade fills the maker's and the taker's own order quantity.
                                self.total_filled_qty += 2 * trade_qty;
                                self.total_traded_qty += trade_qty;
                                self.total_open_resting_qty -= trade_qty;
                                self.trade_count += 1;
                                self.fills_scratch.push(Fill {
                                    maker_order_id: maker_id,
                                    taker_order_id: order_id,
                                    price_ticks: best_bid,
                                    qty: trade_qty,
                                });
                            }
                            if level.is_empty() {
                                self.bids.remove(&Reverse(best_bid));
                            }
                        }
                        if remaining > 0 {
                            self.rest_order(Side::Sell, ev.price_ticks, order_id, remaining);
                        }
                    }
                }

                EventHeader {
                    seq,
                    event_tag: EVENT_TAG_LIMIT,
                    side: side.byte(),
                    price_ticks: ev.price_ticks,
                    qty: ev.qty,
                    order_id,
                }
            }
            _ => {
                // Cancel: unknown, already filled or already cancelled ids are deterministic no-ops.
                let order_id = ev.order_id;
                if let Some(&(side, price)) = self.index.get(&order_id) {
                    let removed = match side {
                        Side::Buy => remove_from_level(&mut self.bids, Reverse(price), order_id),
                        Side::Sell => remove_from_level(&mut self.asks, price, order_id),
                    };
                    if let Some(qty) = removed {
                        self.index.remove(&order_id);
                        if let Some(entry) = self.ledger.get_mut(&order_id) {
                            entry.remaining_resting -= qty;
                            entry.cancelled += qty;
                        }
                        cancelled_qty = qty;
                        self.total_cancelled_qty += qty;
                        self.total_open_resting_qty -= qty;
                        self.open_orders -= 1;
                    }
                }
                EventHeader {
                    seq,
                    event_tag: EVENT_TAG_CANCEL,
                    side: SIDE_CANCEL_BYTE,
                    price_ticks: 0,
                    qty: 0,
                    order_id,
                }
            }
        };

        self.chain
            .advance(&header, &self.fills_scratch, cancelled_qty as u64);
        self.next_seq = seq + 1;

        if let Some(rec) = record {
            rec.seq = seq;
            rec.event = ev;
            rec.fills.clear();
            rec.fills.extend_from_slice(&self.fills_scratch);
            rec.cancelled_qty = cancelled_qty;
            rec.chain_hash = if self.chain.is_enabled() {
                self.chain.state()
            } else {
                [0u8; 32]
            };
        }
    }

    fn rest_order(&mut self, side: Side, price: i64, order_id: u64, qty: i64) {
        let order = Order { order_id, qty };
        match side {
            Side::Buy => self
                .bids
                .entry(Reverse(price))
                .or_default()
                .push_back(order),
            Side::Sell => self.asks.entry(price).or_default().push_back(order),
        }
        self.index.insert(order_id, (side, price));
        if let Some(entry) = self.ledger.get_mut(&order_id) {
            entry.remaining_resting = qty;
        }
        self.total_open_resting_qty += qty;
        self.open_orders += 1;
    }

    /// Process a single typed event, returning its full record.
    pub fn process_event(&mut self, ev: InputEvent) -> Result<EventRecord, BookError> {
        self.validate_batch(std::slice::from_ref(&ev))?;
        let mut record = EventRecord::empty();
        self.process_validated(ev, Some(&mut record));
        Ok(record)
    }

    fn push_validated(&mut self, ev: InputEvent, out: &mut BatchOutput, collect: bool) {
        if collect {
            out.records.push(EventRecord::empty());
            if let Some(rec) = out.records.last_mut() {
                self.process_validated(ev, Some(rec));
                if self.chain.is_enabled() {
                    out.chain_hashes.push(rec.chain_hash);
                }
            }
        } else {
            self.process_validated(ev, None);
        }
    }

    /// Process a batch of typed events. The batch is validated before any state changes.
    pub fn process_batch(
        &mut self,
        events: &[InputEvent],
        collect: bool,
    ) -> Result<BatchOutput, BookError> {
        self.validate_batch(events)?;
        let mut out = BatchOutput {
            records: if collect {
                Vec::with_capacity(events.len())
            } else {
                Vec::new()
            },
            chain_hashes: if collect && self.chain.is_enabled() {
                Vec::with_capacity(events.len())
            } else {
                Vec::new()
            },
            events_processed: events.len(),
        };
        for &ev in events {
            self.push_validated(ev, &mut out, collect);
        }
        Ok(out)
    }

    /// Process a columnar int64 batch. The batch is validated before any state changes.
    pub fn process_columns(
        &mut self,
        cols: &Columns<'_>,
        collect: bool,
    ) -> Result<BatchOutput, BookError> {
        self.validate_columns(cols)?;
        let n = cols.len();
        let mut out = BatchOutput {
            records: if collect {
                Vec::with_capacity(n)
            } else {
                Vec::new()
            },
            chain_hashes: if collect && self.chain.is_enabled() {
                Vec::with_capacity(n)
            } else {
                Vec::new()
            },
            events_processed: n,
        };
        for i in 0..n {
            let ev = cols.parse(i)?;
            self.push_validated(ev, &mut out, collect);
        }
        Ok(out)
    }

    /// Full O(orders + levels + resting orders) audit of conservation and market-hygiene invariants.
    pub fn check_invariants(&self) -> Result<(), String> {
        let mut sum_initial: i64 = 0;
        let mut sum_filled: i64 = 0;
        let mut sum_cancelled: i64 = 0;
        let mut sum_remaining: i64 = 0;
        let mut ledger_open: usize = 0;

        for (&id, entry) in &self.ledger {
            if entry.initial_qty <= 0 {
                return Err(format!(
                    "order {id}: initial qty {} is not positive",
                    entry.initial_qty
                ));
            }
            if entry.remaining_resting < 0 || entry.filled < 0 || entry.cancelled < 0 {
                return Err(format!("order {id}: negative ledger quantity {entry:?}"));
            }
            if entry.remaining_resting + entry.filled + entry.cancelled != entry.initial_qty {
                return Err(format!(
                    "order {id}: per-order conservation violated {entry:?}"
                ));
            }
            if entry.remaining_resting > 0 {
                ledger_open += 1;
                if !self.index.contains_key(&id) {
                    return Err(format!("order {id}: has resting qty but is not indexed"));
                }
            } else if self.index.contains_key(&id) {
                return Err(format!("order {id}: indexed with zero resting qty"));
            }
            sum_initial += entry.initial_qty;
            sum_filled += entry.filled;
            sum_cancelled += entry.cancelled;
            sum_remaining += entry.remaining_resting;
        }

        if self.ledger.len() != self.seen_ids.len() {
            return Err(format!(
                "ledger has {} orders but {} order ids were submitted",
                self.ledger.len(),
                self.seen_ids.len()
            ));
        }
        if sum_initial != self.total_submitted_qty {
            return Err(format!(
                "submitted total {} != ledger sum {sum_initial}",
                self.total_submitted_qty
            ));
        }
        if sum_filled != self.total_filled_qty {
            return Err(format!(
                "filled total {} != ledger sum {sum_filled}",
                self.total_filled_qty
            ));
        }
        if sum_cancelled != self.total_cancelled_qty {
            return Err(format!(
                "cancelled total {} != ledger sum {sum_cancelled}",
                self.total_cancelled_qty
            ));
        }
        if sum_remaining != self.total_open_resting_qty {
            return Err(format!(
                "open resting total {} != ledger sum {sum_remaining}",
                self.total_open_resting_qty
            ));
        }
        if self.total_traded_qty * 2 != self.total_filled_qty {
            return Err(format!(
                "traded volume {} does not match per-order filled total {}",
                self.total_traded_qty, self.total_filled_qty
            ));
        }
        if ledger_open != self.open_orders || self.index.len() != self.open_orders {
            return Err(format!(
                "open order count mismatch: ledger={ledger_open}, index={}, counter={}",
                self.index.len(),
                self.open_orders
            ));
        }
        if self.total_submitted_qty
            != self.total_filled_qty + self.total_open_resting_qty + self.total_cancelled_qty
        {
            return Err("global quantity conservation violated".to_string());
        }

        let mut book_qty: i64 = 0;
        let mut book_count: usize = 0;
        for (key, level) in &self.bids {
            if level.is_empty() {
                return Err(format!("empty bid price level {}", key.0));
            }
            for order in level {
                if order.qty <= 0 {
                    return Err(format!(
                        "resting bid {} has non-positive qty {}",
                        order.order_id, order.qty
                    ));
                }
                if self.index.get(&order.order_id) != Some(&(Side::Buy, key.0)) {
                    return Err(format!(
                        "resting bid {} is not indexed consistently",
                        order.order_id
                    ));
                }
                book_qty += order.qty;
                book_count += 1;
            }
        }
        for (price, level) in &self.asks {
            if level.is_empty() {
                return Err(format!("empty ask price level {price}"));
            }
            for order in level {
                if order.qty <= 0 {
                    return Err(format!(
                        "resting ask {} has non-positive qty {}",
                        order.order_id, order.qty
                    ));
                }
                if self.index.get(&order.order_id) != Some(&(Side::Sell, *price)) {
                    return Err(format!(
                        "resting ask {} is not indexed consistently",
                        order.order_id
                    ));
                }
                book_qty += order.qty;
                book_count += 1;
            }
        }
        if book_qty != self.total_open_resting_qty || book_count != self.open_orders {
            return Err(format!(
                "book totals mismatch: qty={book_qty} vs {}, orders={book_count} vs {}",
                self.total_open_resting_qty, self.open_orders
            ));
        }
        if let (Some(bid), Some(ask)) = (self.best_bid(), self.best_ask()) {
            if bid >= ask {
                return Err(format!("crossed book: best bid {bid} >= best ask {ask}"));
            }
        }
        Ok(())
    }

    /// Count of distinct price levels currently on each side (diagnostics / tests).
    pub fn level_counts(&self) -> (usize, usize) {
        (self.bids.len(), self.asks.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash_chain::{initial_state, to_hex};

    fn limit(order_id: u64, side: i8, price_ticks: i64, qty: i64) -> InputEvent {
        InputEvent {
            event_type: EVENT_TAG_LIMIT,
            order_id,
            side,
            price_ticks,
            qty,
        }
    }

    fn cancel(order_id: u64) -> InputEvent {
        InputEvent {
            event_type: EVENT_TAG_CANCEL,
            order_id,
            side: -1,
            price_ticks: 0,
            qty: 0,
        }
    }

    fn fill(maker: u64, taker: u64, price: i64, qty: i64) -> Fill {
        Fill {
            maker_order_id: maker,
            taker_order_id: taker,
            price_ticks: price,
            qty,
        }
    }

    struct XorShift64(u64);

    impl XorShift64 {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn below(&mut self, bound: u64) -> u64 {
            self.next() % bound
        }
    }

    #[test]
    fn price_time_priority_walks_levels_at_maker_prices() {
        let mut book = OrderBook::new(true);
        let setup = [
            limit(1, 1, 101, 4),
            limit(2, 1, 101, 3),
            limit(3, 1, 102, 6),
            limit(4, 1, 105, 2),
            limit(5, 0, 100, 10),
        ];
        let out = book.process_batch(&setup, false).expect("setup valid");
        assert_eq!(out.events_processed, 5);
        assert_eq!(book.summary().best_bid, Some(100));
        assert_eq!(book.summary().best_ask, Some(101));

        // Buy 12 @ 103 sweeps 101 (orders 1 then 2, FIFO), then 102 (order 3, partial).
        let sweep = book.process_event(limit(6, 0, 103, 12)).expect("valid");
        assert_eq!(
            sweep.fills,
            vec![fill(1, 6, 101, 4), fill(2, 6, 101, 3), fill(3, 6, 102, 5)]
        );
        assert_eq!(sweep.cancelled_qty, 0);
        assert_eq!(book.ledger_entry(3).expect("order 3").remaining_resting, 1);
        assert_eq!(book.ledger_entry(3).expect("order 3").filled, 5);
        assert_eq!(book.summary().best_ask, Some(102));
        assert_eq!(book.summary().best_bid, Some(100));

        // Buy 2 @ 104 lifts the remaining 1 @ 102 (order 3) and rests 1 @ 104.
        let lift = book.process_event(limit(8, 0, 104, 2)).expect("valid");
        assert_eq!(lift.fills, vec![fill(3, 8, 102, 1)]);
        assert_eq!(book.ledger_entry(8).expect("order 8").remaining_resting, 1);

        // Order 9 @ 103 arrives after order 8 @ 104; both are bids, price priority decides.
        let rest = book.process_event(limit(9, 0, 103, 2)).expect("valid");
        assert!(rest.fills.is_empty());
        assert_eq!(book.summary().best_bid, Some(104));
        let hit = book.process_event(limit(10, 1, 103, 3)).expect("valid");
        assert_eq!(hit.fills, vec![fill(8, 10, 104, 1), fill(9, 10, 103, 2)]);
        assert_eq!(book.summary().best_bid, Some(100));
        assert_eq!(book.summary().best_ask, Some(105));

        // Sell 3 @ 105 rests (it cannot hit a bid at 100). A buy @ 105 then hits ask 4 at 105.
        let ask_rest = book.process_event(limit(11, 1, 105, 3)).expect("valid");
        assert!(ask_rest.fills.is_empty());
        let ask_hit = book.process_event(limit(12, 0, 105, 3)).expect("valid");
        assert_eq!(
            ask_hit.fills,
            vec![fill(4, 12, 105, 2), fill(11, 12, 105, 1)]
        );
        assert_eq!(book.ledger_entry(11).expect("order 11").filled, 1);
        assert_eq!(
            book.ledger_entry(11).expect("order 11").remaining_resting,
            2
        );
        assert_eq!(book.summary().best_bid, Some(100));
        assert_eq!(book.summary().best_ask, Some(105));
        book.check_invariants().expect("invariants hold");
    }

    #[test]
    fn fifo_tie_breaking_and_non_crossing_rest() {
        let mut book = OrderBook::new(true);
        book.process_batch(&[limit(2, 1, 200, 2), limit(3, 1, 200, 2)], false)
            .expect("valid");
        let out = book.process_event(limit(4, 0, 200, 3)).expect("valid");
        assert_eq!(out.fills, vec![fill(2, 4, 200, 2), fill(3, 4, 200, 1)]);

        // Non-crossing bid rests; a later ask at 200 queues behind order 3.
        let rest = book.process_event(limit(5, 0, 150, 7)).expect("valid");
        assert!(rest.fills.is_empty());
        assert_eq!(book.summary().best_bid, Some(150));
        assert_eq!(book.summary().best_ask, Some(200));
        book.process_event(limit(6, 1, 200, 3)).expect("valid");
        let out = book.process_event(limit(7, 0, 200, 2)).expect("valid");
        assert_eq!(out.fills, vec![fill(3, 7, 200, 1), fill(6, 7, 200, 1)]);
        assert_eq!(book.ledger_entry(6).expect("order 6").remaining_resting, 2);
        book.check_invariants().expect("invariants hold");
    }

    #[test]
    fn cancel_partial_and_unknown_ids_are_noops() {
        let mut book = OrderBook::new(true);
        let events = [
            limit(1, 0, 100, 5),
            limit(2, 0, 100, 7),
            limit(3, 0, 99, 4),
            limit(4, 1, 100, 3),
            cancel(1),
            cancel(1),
            cancel(99),
            limit(5, 1, 105, 10),
            limit(6, 0, 105, 4),
            cancel(5),
        ];
        let out = book.process_batch(&events, true).expect("valid");
        assert_eq!(out.records[3].fills, vec![fill(1, 4, 100, 3)]);
        assert_eq!(out.records[4].cancelled_qty, 2);
        assert_eq!(out.records[5].cancelled_qty, 0);
        assert_eq!(out.records[6].cancelled_qty, 0);
        assert_eq!(out.records[8].fills, vec![fill(5, 6, 105, 4)]);
        assert_eq!(out.records[9].cancelled_qty, 6);

        // Order 5 was partially filled (4) and then cancelled (6).
        assert_eq!(
            book.ledger_entry(5).expect("order 5"),
            OrderLedger {
                initial_qty: 10,
                remaining_resting: 0,
                filled: 4,
                cancelled: 6
            }
        );
        let summary = book.summary();
        assert_eq!(summary.best_bid, Some(100));
        assert_eq!(summary.best_ask, None);
        assert_eq!(summary.open_orders, 2);
        assert_eq!(summary.qty_residual, 0);
        assert_eq!(summary.total_cancelled_qty, 8);
        book.check_invariants().expect("invariants hold");
    }

    #[test]
    fn duplicate_and_invalid_inputs_are_rejected_atomically() {
        let mut book = OrderBook::new(true);
        book.process_event(limit(1, 0, 100, 5)).expect("valid");
        assert_eq!(
            book.process_event(limit(1, 1, 101, 5)),
            Err(BookError::DuplicateOrderId(1))
        );
        assert_eq!(
            book.process_batch(&[limit(2, 0, 100, 1), limit(2, 1, 101, 1)], false)
                .unwrap_err(),
            BookError::DuplicateOrderId(2)
        );
        assert_eq!(
            book.process_event(limit(3, 0, 0, 5)),
            Err(BookError::InvalidPrice(0))
        );
        assert_eq!(
            book.process_event(limit(3, 0, -7, 5)),
            Err(BookError::InvalidPrice(-7))
        );
        assert_eq!(
            book.process_event(limit(3, 0, 100, 0)),
            Err(BookError::InvalidQty(0))
        );
        assert_eq!(
            book.process_event(limit(0, 0, 100, 5)),
            Err(BookError::InvalidOrderId(0))
        );
        assert_eq!(
            book.process_event(limit(3, 2, 100, 5)),
            Err(BookError::InvalidSide(2))
        );
        let bad_type = InputEvent {
            event_type: 9,
            order_id: 3,
            side: 0,
            price_ticks: 100,
            qty: 5,
        };
        assert_eq!(
            book.process_event(bad_type),
            Err(BookError::InvalidEventType(9))
        );
        let bad_cancel = InputEvent {
            event_type: EVENT_TAG_CANCEL,
            order_id: 1,
            side: -1,
            price_ticks: 100,
            qty: 0,
        };
        assert!(matches!(
            book.process_event(bad_cancel),
            Err(BookError::InvalidCancelFields { .. })
        ));

        // Nothing above changed the book.
        let summary = book.summary();
        assert_eq!(summary.events_processed, 1);
        assert_eq!(summary.open_orders, 1);
        assert_eq!(summary.total_filled_qty, 0);
        book.check_invariants().expect("invariants hold");

        let columns = Columns {
            event_type: &[1, 1],
            order_id: &[10, 11],
            side: &[0],
            price_ticks: &[100, 101],
            qty: &[1, 1],
        };
        assert!(matches!(
            book.validate_columns(&columns),
            Err(BookError::ColumnLengthMismatch { .. })
        ));
    }

    #[test]
    fn quantity_conservation_and_market_hygiene_on_random_trace() {
        let mut book = OrderBook::new(true);
        let mut rng = XorShift64(0x9E37_79B9_7F4A_7C15);
        let mut mid: i64 = 1_000_000;
        let mut recent: VecDeque<u64> = VecDeque::new();
        let mut next_order_id: u64 = 1;

        for step in 0..10_000u64 {
            let u = rng.below(100);
            if u < 30 && !recent.is_empty() {
                let idx = rng.below(recent.len() as u64) as usize;
                let id = recent[idx];
                let _ = recent.remove(idx);
                // Cancel a tracked id (may already be filled in the engine -> no-op).
                let rec = book.process_event(cancel(id)).expect("valid cancel");
                assert_eq!(rec.seq, step);
            } else {
                let side: i8 = if rng.below(2) == 0 { 0 } else { 1 };
                let aggressive = rng.below(2) == 0;
                let offset = rng.below(4) as i64;
                let price = if aggressive {
                    if side == 0 {
                        mid + 1 + rng.below(3) as i64
                    } else {
                        mid - 1 - rng.below(3) as i64
                    }
                } else if side == 0 {
                    mid - 1 - offset
                } else {
                    mid + 1 + offset
                };
                let qty = 1 + rng.below(60) as i64;
                let id = next_order_id;
                next_order_id += 1;
                let rec = book
                    .process_event(limit(id, side, price, qty))
                    .expect("valid limit");
                assert_eq!(rec.seq, step);
                if recent.len() >= 2_000 {
                    recent.pop_front();
                }
                recent.push_back(id);
            }

            if rng.below(2) == 0 {
                mid = (mid + (rng.below(3) as i64 - 1)).max(100);
            }

            // O(1) conservation and hygiene checks after every event.
            let s = book.summary();
            assert_eq!(s.qty_residual, 0, "residual at step {step}");
            assert_eq!(
                s.total_limit_qty_submitted,
                s.total_filled_qty + s.total_open_resting_qty + s.total_cancelled_qty,
                "conservation at step {step}"
            );
            if let (Some(bid), Some(ask)) = (s.best_bid, s.best_ask) {
                assert!(bid < ask, "crossed book at step {step}: {bid} >= {ask}");
            }
            // Full per-order ledger + book audit periodically and at the end of the trace.
            if step % 20 == 0 || step == 9_999 {
                if let Err(msg) = book.check_invariants() {
                    panic!("invariant failure at step {step}: {msg}");
                }
            }
        }

        let s = book.summary();
        assert_eq!(s.events_processed, 10_000);
        assert!(s.trade_count > 0, "random trace should generate trades");
        assert!(
            s.total_cancelled_qty > 0,
            "random trace should cancel resting qty"
        );
        assert_eq!(s.submitted_orders, next_order_id as usize - 1);
    }

    #[test]
    fn hash_chain_mode_does_not_change_matching_result() {
        let mut plain = OrderBook::new(false);
        let mut hashed = OrderBook::new(true);
        let mut rng = XorShift64(0x1234_5678_9ABC_DEF1);
        let mut events = Vec::new();
        let mut id = 1u64;
        for i in 0..500u64 {
            if i % 4 == 3 && id > 3 {
                events.push(cancel(id - 2));
            } else {
                let side = if rng.below(2) == 0 { 0 } else { 1 };
                let price = 1000 + rng.below(8) as i64 - 4;
                events.push(limit(id, side, price, 1 + rng.below(9) as i64));
                id += 1;
            }
        }
        let a = plain.process_batch(&events, true).expect("valid");
        let b = hashed.process_batch(&events, true).expect("valid");
        assert_eq!(a.records.len(), b.records.len());
        for (ra, rb) in a.records.iter().zip(b.records.iter()) {
            assert_eq!(ra.seq, rb.seq);
            assert_eq!(ra.event, rb.event);
            assert_eq!(ra.fills, rb.fills);
            assert_eq!(ra.cancelled_qty, rb.cancelled_qty);
            assert_eq!(ra.chain_hash, [0u8; 32]);
            assert_ne!(rb.chain_hash, [0u8; 32]);
        }
        assert!(a.chain_hashes.is_empty());
        assert_eq!(b.chain_hashes.len(), events.len());
        assert!(plain.chain_hex().is_empty());
        assert_eq!(
            to_hex(b.chain_hashes.last().expect("hashes present")),
            hashed.chain_hex()
        );
        assert_eq!(
            plain.summary().total_filled_qty,
            hashed.summary().total_filled_qty
        );
        assert_eq!(plain.summary().trade_count, hashed.summary().trade_count);
        assert_eq!(plain.summary().open_orders, hashed.summary().open_orders);
        plain.check_invariants().expect("plain invariants hold");
        hashed.check_invariants().expect("hashed invariants hold");
    }

    #[test]
    fn sequential_batches_continue_the_same_hash_chain() {
        let events: Vec<InputEvent> = vec![
            limit(1, 0, 100, 5),
            limit(2, 1, 101, 3),
            limit(3, 0, 101, 2),
            cancel(2),
            limit(4, 1, 100, 4),
        ];
        let mut one_shot = OrderBook::new(true);
        let full = one_shot.process_batch(&events, true).expect("valid");

        let mut split = OrderBook::new(true);
        let first = split.process_batch(&events[..2], true).expect("valid");
        let second = split.process_batch(&events[2..], true).expect("valid");
        assert_eq!(first.records.len(), 2);
        assert_eq!(second.records.len(), 3);
        assert_eq!(second.records[0].seq, 2);
        let combined_hashes: Vec<[u8; 32]> = first
            .chain_hashes
            .iter()
            .chain(second.chain_hashes.iter())
            .copied()
            .collect();
        assert_eq!(combined_hashes, full.chain_hashes);
        assert_eq!(split.chain_hex(), one_shot.chain_hex());
        assert_eq!(split.summary(), one_shot.summary());
    }

    #[test]
    fn collect_false_and_columns_path_agree_with_record_path() {
        let events: Vec<InputEvent> = vec![
            limit(1, 1, 100, 4),
            limit(2, 1, 100, 4),
            limit(3, 0, 100, 6),
            cancel(1),
            limit(4, 0, 100, 10),
            cancel(4),
            cancel(4),
        ];
        let event_type: Vec<i64> = events.iter().map(|e| i64::from(e.event_type)).collect();
        let order_id: Vec<i64> = events.iter().map(|e| e.order_id as i64).collect();
        let side: Vec<i64> = events.iter().map(|e| i64::from(e.side)).collect();
        let price_ticks: Vec<i64> = events.iter().map(|e| e.price_ticks).collect();
        let qty: Vec<i64> = events.iter().map(|e| e.qty).collect();
        let cols = Columns {
            event_type: &event_type,
            order_id: &order_id,
            side: &side,
            price_ticks: &price_ticks,
            qty: &qty,
        };

        let mut typed_book = OrderBook::new(true);
        let typed = typed_book.process_batch(&events, true).expect("valid");

        let mut col_book = OrderBook::new(true);
        let fast = col_book.process_columns(&cols, false).expect("valid");
        assert!(fast.records.is_empty());
        assert!(fast.chain_hashes.is_empty());
        assert_eq!(col_book.chain_hex(), typed_book.chain_hex());
        assert_eq!(col_book.summary(), typed_book.summary());
        assert_eq!(col_book.next_seq(), events.len() as u64);

        let mut col_book_collect = OrderBook::new(true);
        let collected = col_book_collect
            .process_columns(&cols, true)
            .expect("valid");
        assert_eq!(collected.records, typed.records);
        assert_eq!(collected.chain_hashes, typed.chain_hashes);
        assert_eq!(
            to_hex(&collected.chain_hashes[0]),
            to_hex(&typed.chain_hashes[0])
        );
        assert_ne!(typed.chain_hashes[0], initial_state());
    }
}
