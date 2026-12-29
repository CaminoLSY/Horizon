//! PyO3 bindings for the limit order book and audit chain.
//!
//! Python-facing API (module `limit_order_book_audit._core`):
//!
//! * `OrderBookEngine(hash_chain=True)` with `process_event`, `process_batch`,
//!   `snapshot_summary`, `ledger_entry`, `check_invariants` and read-only properties.
//! * `process_batch` accepts either five parallel 1-D `numpy.int64` arrays
//!   (`event_type, order_id, side, price_ticks, qty`) — zero-copy, read via the `numpy` crate —
//!   or a sequence of event dicts / 5-tuples / 6-tuples. The Rust processing loop runs inside
//!   `Python::detach`, i.e. with the GIL released.

pub mod book;
pub mod hash_chain;

use book::{
    validate_raw, BatchOutput, BookError, Columns, EventRecord, InputEvent, OrderBook, RAW_LIMIT,
};
use hash_chain::{initial_state, to_hex};
use numpy::PyReadonlyArray1;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

const COLUMN_NAMES: [&str; 5] = ["event_type", "order_id", "side", "price_ticks", "qty"];

fn value_error(err: BookError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

/// A column is either borrowed zero-copy from a contiguous NumPy array or copied once when the
/// caller passed a non-contiguous view.
enum ColSource<'a> {
    Borrowed(&'a [i64]),
    Owned(Vec<i64>),
}

impl ColSource<'_> {
    fn as_slice(&self) -> &[i64] {
        match self {
            ColSource::Borrowed(slice) => slice,
            ColSource::Owned(vec) => vec.as_slice(),
        }
    }
}

fn col_source<'g>(guard: &'g PyReadonlyArray1<'_, i64>) -> ColSource<'g> {
    match guard.as_slice() {
        Ok(slice) => ColSource::Borrowed(slice),
        Err(_) => ColSource::Owned(guard.as_array().iter().copied().collect()),
    }
}

fn extract_array<'py>(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<PyReadonlyArray1<'py, i64>> {
    obj.extract::<PyReadonlyArray1<'py, i64>>().map_err(|err| {
        PyTypeError::new_err(format!(
            "column '{name}' must be a 1-D numpy int64 array ({err})"
        ))
    })
}

/// Detect and extract a columnar batch: a dict with the five column keys, or a 5-tuple/list of
/// NumPy arrays (detected by `__array_interface__` on the first element).
fn try_extract_columnar<'py>(
    events: &Bound<'py, PyAny>,
) -> PyResult<Option<[PyReadonlyArray1<'py, i64>; 5]>> {
    let mut arrays: Vec<PyReadonlyArray1<'py, i64>> = Vec::with_capacity(5);
    if let Ok(dict) = events.cast::<PyDict>() {
        for name in COLUMN_NAMES {
            let value = dict.get_item(name)?.ok_or_else(|| {
                PyValueError::new_err(format!("columnar input dict is missing key '{name}'"))
            })?;
            arrays.push(extract_array(&value, name)?);
        }
    } else if (events.is_instance_of::<PyTuple>() || events.is_instance_of::<PyList>())
        && events.len()? == 5
        && events.get_item(0)?.hasattr("__array_interface__")?
    {
        for (i, name) in COLUMN_NAMES.iter().enumerate() {
            let item = events.get_item(i)?;
            arrays.push(extract_array(&item, name)?);
        }
    } else {
        return Ok(None);
    }
    let array: [PyReadonlyArray1<'py, i64>; 5] = arrays
        .try_into()
        .map_err(|_| PyValueError::new_err("expected exactly five columns"))?;
    Ok(Some(array))
}

struct RawEvent {
    seq: Option<i64>,
    event_type: i64,
    order_id: i64,
    side: i64,
    price_ticks: i64,
    qty: i64,
}

impl RawEvent {
    fn into_input(self, expected_seq: i64) -> PyResult<InputEvent> {
        let seq = self.seq.unwrap_or(expected_seq);
        if seq != expected_seq {
            return Err(PyValueError::new_err(format!(
                "non-monotonic seq {seq}: expected {expected_seq}"
            )));
        }
        validate_raw(
            self.event_type,
            self.order_id,
            self.side,
            self.price_ticks,
            self.qty,
        )
        .map_err(value_error)
    }
}

fn event_type_value(obj: &Bound<'_, PyAny>) -> PyResult<i64> {
    if let Ok(text) = obj.extract::<String>() {
        return match text.as_str() {
            "limit" => Ok(RAW_LIMIT),
            "cancel" => Ok(book::RAW_CANCEL),
            other => Err(PyValueError::new_err(format!(
                "unknown event type '{other}': expected 'limit' or 'cancel'"
            ))),
        };
    }
    obj.extract::<i64>()
}

fn dict_field(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<i64>> {
    match dict.get_item(key)? {
        Some(value) => Ok(Some(value.extract::<i64>()?)),
        None => Ok(None),
    }
}

fn raw_from_dict(dict: &Bound<'_, PyDict>) -> PyResult<RawEvent> {
    let type_value = match dict.get_item("event_type")? {
        Some(value) => value,
        None => dict
            .get_item("type")?
            .ok_or_else(|| PyValueError::new_err("event dict requires 'event_type' (or 'type')"))?,
    };
    let event_type = event_type_value(&type_value)?;
    let order_id = dict_field(dict, "order_id")?
        .ok_or_else(|| PyValueError::new_err("event dict requires 'order_id'"))?;
    let seq = dict_field(dict, "seq")?;

    let (default_side, default_price, default_qty) = if event_type == book::RAW_CANCEL {
        (-1, 0, 0)
    } else {
        (0, 0, 0)
    };
    let side = match dict_field(dict, "side")? {
        Some(value) => value,
        None if event_type == book::RAW_CANCEL => default_side,
        None => return Err(PyValueError::new_err("limit event dict requires 'side'")),
    };
    let price_ticks = match dict_field(dict, "price_ticks")? {
        Some(value) => value,
        None if event_type == book::RAW_CANCEL => default_price,
        None => {
            return Err(PyValueError::new_err(
                "limit event dict requires 'price_ticks'",
            ))
        }
    };
    let qty = match dict_field(dict, "qty")? {
        Some(value) => value,
        None if event_type == book::RAW_CANCEL => default_qty,
        None => return Err(PyValueError::new_err("limit event dict requires 'qty'")),
    };
    Ok(RawEvent {
        seq,
        event_type,
        order_id,
        side,
        price_ticks,
        qty,
    })
}

fn raw_from_sequence(obj: &Bound<'_, PyAny>) -> PyResult<RawEvent> {
    let len = obj.len()?;
    let field = |i: usize| -> PyResult<i64> { obj.get_item(i)?.extract::<i64>() };
    match len {
        5 => Ok(RawEvent {
            seq: None,
            event_type: field(0)?,
            order_id: field(1)?,
            side: field(2)?,
            price_ticks: field(3)?,
            qty: field(4)?,
        }),
        6 => Ok(RawEvent {
            seq: Some(field(0)?),
            event_type: field(1)?,
            order_id: field(2)?,
            side: field(3)?,
            price_ticks: field(4)?,
            qty: field(5)?,
        }),
        other => Err(PyValueError::new_err(format!(
            "event tuple must have 5 fields (event_type, order_id, side, price_ticks, qty) \
             or 6 fields with a leading seq (found {other})"
        ))),
    }
}

fn raw_from_py(obj: &Bound<'_, PyAny>) -> PyResult<RawEvent> {
    if let Ok(dict) = obj.cast::<PyDict>() {
        raw_from_dict(dict)
    } else if obj.is_instance_of::<PyTuple>() || obj.is_instance_of::<PyList>() {
        raw_from_sequence(obj)
    } else {
        Err(PyTypeError::new_err(
            "event must be a dict, 5-tuple or 6-tuple",
        ))
    }
}

fn record_to_py(py: Python<'_>, record: &EventRecord, chain_enabled: bool) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("seq", record.seq)?;
    dict.set_item("event_type", record.event.event_type)?;
    dict.set_item("order_id", record.event.order_id)?;
    dict.set_item("side", record.event.side)?;
    dict.set_item("price_ticks", record.event.price_ticks)?;
    dict.set_item("qty", record.event.qty)?;
    let fills = PyList::empty(py);
    for fill in &record.fills {
        fills.append((
            fill.maker_order_id,
            fill.taker_order_id,
            fill.price_ticks,
            fill.qty,
        ))?;
    }
    dict.set_item("fills", fills)?;
    dict.set_item("cancelled_qty", record.cancelled_qty)?;
    let chain_hash = if chain_enabled {
        to_hex(&record.chain_hash)
    } else {
        String::new()
    };
    dict.set_item("chain_hash", chain_hash)?;
    Ok(dict.unbind())
}

fn output_to_py(
    py: Python<'_>,
    output: &BatchOutput,
    chain_enabled: bool,
    collect: bool,
    final_chain_hex: String,
) -> PyResult<(Py<PyAny>, Vec<String>, String)> {
    let records_obj: Py<PyAny> = if collect {
        let records = PyList::empty(py);
        for record in &output.records {
            records.append(record_to_py(py, record, chain_enabled)?)?;
        }
        records.into_any().unbind()
    } else {
        py.None()
    };
    let chain_hashes: Vec<String> = output.chain_hashes.iter().map(to_hex).collect();
    Ok((records_obj, chain_hashes, final_chain_hex))
}

/// Integer-tick price-time priority limit order book with an optional SHA-256 hash-chained
/// audit log. One instance is a single deterministic matching thread.
#[pyclass(module = "limit_order_book_audit._core")]
struct OrderBookEngine {
    inner: OrderBook,
}

#[pymethods]
impl OrderBookEngine {
    #[new]
    #[pyo3(signature = (hash_chain = true))]
    fn new(hash_chain: bool) -> Self {
        Self {
            inner: OrderBook::new(hash_chain),
        }
    }

    /// Process one event and return its full output record.
    #[pyo3(signature = (event, seq = None))]
    fn process_event(
        &mut self,
        py: Python<'_>,
        event: &Bound<'_, PyAny>,
        seq: Option<i64>,
    ) -> PyResult<Py<PyDict>> {
        let mut raw = raw_from_py(event)?;
        if let Some(explicit) = seq {
            if let Some(from_event) = raw.seq {
                if from_event != explicit {
                    return Err(PyValueError::new_err(format!(
                        "seq argument {explicit} conflicts with event seq {from_event}"
                    )));
                }
            }
            raw.seq = Some(explicit);
        }
        let expected = i64::try_from(self.inner.next_seq())
            .map_err(|_| PyValueError::new_err("sequence number overflow"))?;
        let input = raw.into_input(expected)?;
        let record = self.inner.process_event(input).map_err(value_error)?;
        let enabled = self.inner.chain_enabled();
        record_to_py(py, &record, enabled)
    }

    /// Process a batch of events.
    ///
    /// `events` is either columnar (five parallel 1-D `numpy.int64` arrays in a dict or 5-tuple:
    /// `event_type, order_id, side, price_ticks, qty`) or a sequence of event dicts / 5-tuples /
    /// 6-tuples `(seq, event_type, order_id, side, price_ticks, qty)`.
    ///
    /// Returns `(records, chain_hashes, final_chain_hex)`. With `collect=False`, `records` is
    /// `None` and `chain_hashes` is empty; matching and hash chaining still run in full, which is
    /// the benchmark path that avoids materialising per-event Python objects. The batch is
    /// validated before any state changes, so a `ValueError` leaves the engine untouched.
    #[pyo3(signature = (events, collect = true))]
    fn process_batch(
        &mut self,
        py: Python<'_>,
        events: &Bound<'_, PyAny>,
        collect: bool,
    ) -> PyResult<(Py<PyAny>, Vec<String>, String)> {
        if let Some(guards) = try_extract_columnar(events)? {
            let c0 = col_source(&guards[0]);
            let c1 = col_source(&guards[1]);
            let c2 = col_source(&guards[2]);
            let c3 = col_source(&guards[3]);
            let c4 = col_source(&guards[4]);
            let cols = Columns {
                event_type: c0.as_slice(),
                order_id: c1.as_slice(),
                side: c2.as_slice(),
                price_ticks: c3.as_slice(),
                qty: c4.as_slice(),
            };
            let outcome = py.detach(|| self.inner.process_columns(&cols, collect));
            let output = outcome.map_err(value_error)?;
            let enabled = self.inner.chain_enabled();
            let final_hex = self.inner.chain_hex();
            return output_to_py(py, &output, enabled, collect, final_hex);
        }

        // Sequence of Python events: parse under the GIL, then process with the GIL released.
        let expected = i64::try_from(self.inner.next_seq())
            .map_err(|_| PyValueError::new_err("sequence number overflow"))?;
        let mut parsed: Vec<InputEvent> = Vec::new();
        for (i, item) in events.try_iter()?.enumerate() {
            let raw = raw_from_py(&item?)?;
            let expected_seq = expected
                .checked_add(i as i64)
                .ok_or_else(|| PyValueError::new_err("sequence number overflow"))?;
            parsed.push(raw.into_input(expected_seq)?);
        }
        let outcome = py.detach(|| self.inner.process_batch(&parsed, collect));
        let output = outcome.map_err(value_error)?;
        let enabled = self.inner.chain_enabled();
        let final_hex = self.inner.chain_hex();
        output_to_py(py, &output, enabled, collect, final_hex)
    }

    /// O(1) counters, best bid/ask and the running chain hex.
    fn snapshot_summary(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let summary = self.inner.summary();
        let dict = PyDict::new(py);
        dict.set_item("events_processed", summary.events_processed)?;
        dict.set_item("open_orders", summary.open_orders)?;
        dict.set_item("best_bid", summary.best_bid)?;
        dict.set_item("best_ask", summary.best_ask)?;
        dict.set_item(
            "total_limit_qty_submitted",
            summary.total_limit_qty_submitted,
        )?;
        dict.set_item("total_open_resting_qty", summary.total_open_resting_qty)?;
        dict.set_item("total_filled_qty", summary.total_filled_qty)?;
        dict.set_item("total_traded_qty", summary.total_traded_qty)?;
        dict.set_item("total_cancelled_qty", summary.total_cancelled_qty)?;
        dict.set_item("qty_residual", summary.qty_residual)?;
        dict.set_item("submitted_orders", summary.submitted_orders)?;
        dict.set_item("trade_count", summary.trade_count)?;
        dict.set_item("hash_chain_enabled", summary.hash_chain_enabled)?;
        dict.set_item("final_chain_hex", summary.final_chain_hex)?;
        Ok(dict.unbind())
    }

    /// Per-order accounting ledger entry, or `None` for an unknown order id.
    fn ledger_entry(&self, py: Python<'_>, order_id: u64) -> PyResult<Option<Py<PyDict>>> {
        let Some(entry) = self.inner.ledger_entry(order_id) else {
            return Ok(None);
        };
        let dict = PyDict::new(py);
        dict.set_item("initial_qty", entry.initial_qty)?;
        dict.set_item("remaining_resting", entry.remaining_resting)?;
        dict.set_item("filled", entry.filled)?;
        dict.set_item("cancelled", entry.cancelled)?;
        Ok(Some(dict.unbind()))
    }

    /// Full O(orders + levels + resting orders) audit of conservation and book-hygiene invariants.
    /// Raises `ValueError` with a diagnostic if any invariant is violated.
    fn check_invariants(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        if let Err(message) = self.inner.check_invariants() {
            return Err(PyValueError::new_err(message));
        }
        let summary = self.inner.summary();
        let (bid_levels, ask_levels) = self.inner.level_counts();
        let dict = PyDict::new(py);
        dict.set_item("ok", true)?;
        dict.set_item("orders", summary.submitted_orders)?;
        dict.set_item("open_orders", summary.open_orders)?;
        dict.set_item("bid_levels", bid_levels)?;
        dict.set_item("ask_levels", ask_levels)?;
        Ok(dict.unbind())
    }

    #[getter]
    fn next_seq(&self) -> u64 {
        self.inner.next_seq()
    }

    #[getter]
    fn hash_chain_enabled(&self) -> bool {
        self.inner.chain_enabled()
    }

    #[getter]
    fn current_chain_hex(&self) -> String {
        self.inner.chain_hex()
    }
}

/// Hex digest of the initial chain state `SHA256(b"horizon-lob-audit-v1")`.
#[pyfunction]
fn initial_chain_hex() -> String {
    to_hex(&initial_state())
}

/// Identifier of the canonical encoding version.
#[pyfunction]
fn format_version() -> &'static str {
    "horizon-lob-audit-v1"
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<OrderBookEngine>()?;
    m.add_function(wrap_pyfunction!(initial_chain_hex, m)?)?;
    m.add_function(wrap_pyfunction!(format_version, m)?)?;
    Ok(())
}
