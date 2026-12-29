//! PyO3 bindings for the agent-based market simulation core.
//!
//! Python-facing API (module `agent_based_market_simulation._core`):
//!
//! * `compute_welfare(buyer_values, seller_costs, price_floor=0, price_cap=300)`
//! * `apportion_counts(weights, seats)`
//! * `run_session_detail(kinds, values, order, uniforms, ...)` — one session with full trade
//!   and per-order ledger traces.
//! * `run_batch(kinds, values, orders, uniforms, ..., threads=1)` — independent sessions
//!   parallelised across a Rayon thread pool, GIL released, returning columnar summary arrays.

pub mod agents;
pub mod lob;
pub mod sim;

use crate::agents::{apportion_counts, MarketParams, N_KINDS};
use crate::sim::{
    compute_welfare, run_batch as run_batch_core, run_session, BatchInput, OrderLedgerEntry,
    SessionResult, TradeRecord,
};
use numpy::{
    PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

fn value_error(message: impl Into<String>) -> PyErr {
    PyValueError::new_err(message.into())
}

fn slice_1d_i64<'a>(array: &'a PyReadonlyArray1<'_, i64>, name: &str) -> PyResult<&'a [i64]> {
    array
        .as_slice()
        .map_err(|_| value_error(format!("array '{name}' must be C-contiguous")))
}

fn slice_1d_f64<'a>(array: &'a PyReadonlyArray1<'_, f64>, name: &str) -> PyResult<&'a [f64]> {
    array
        .as_slice()
        .map_err(|_| value_error(format!("array '{name}' must be C-contiguous")))
}

fn slice_2d_i64<'a>(array: &'a PyReadonlyArray2<'_, i64>, name: &str) -> PyResult<&'a [i64]> {
    array
        .as_slice()
        .map_err(|_| value_error(format!("array '{name}' must be C-contiguous")))
}

fn slice_3d_i64<'a>(array: &'a PyReadonlyArray3<'_, i64>, name: &str) -> PyResult<&'a [i64]> {
    array
        .as_slice()
        .map_err(|_| value_error(format!("array '{name}' must be C-contiguous")))
}

fn default_anchor_band(
    price_floor: i64,
    price_cap: i64,
    value_margin: i64,
    reference_price: i64,
    reference_half_width: i64,
    n_traders: usize,
    steps_per_trader: usize,
) -> MarketParams {
    MarketParams {
        n_traders,
        steps_per_trader,
        v_min: 0,
        v_max: 0,
        c_min: 0,
        c_max: 0,
        price_floor,
        price_cap,
        value_margin,
        reference_price,
        reference_half_width,
    }
}

/// Exact first-best welfare and competitive-equilibrium interval for one market.
#[pyfunction]
#[pyo3(name = "compute_welfare")]
#[pyo3(signature = (buyer_values, seller_costs, price_floor = 0, price_cap = 300))]
fn compute_welfare_py(
    buyer_values: PyReadonlyArray1<'_, i64>,
    seller_costs: PyReadonlyArray1<'_, i64>,
    price_floor: i64,
    price_cap: i64,
) -> PyResult<(usize, i64, i64, i64)> {
    let buyers = slice_1d_i64(&buyer_values, "buyer_values")?;
    let sellers = slice_1d_i64(&seller_costs, "seller_costs")?;
    let welfare = compute_welfare(buyers, sellers, price_floor, price_cap).map_err(value_error)?;
    Ok((
        welfare.k_star,
        welfare.max_surplus,
        welfare.equilibrium_lower,
        welfare.equilibrium_upper,
    ))
}

/// Largest-remainder apportionment of `[zi_c, zi_u, smart_value]` weights into `seats`.
#[pyfunction]
#[pyo3(name = "apportion_counts")]
fn apportion_counts_py(weights: Vec<f64>, seats: usize) -> PyResult<Vec<usize>> {
    if weights.len() != N_KINDS {
        return Err(PyValueError::new_err(format!(
            "weights must have exactly {N_KINDS} entries [zi_c, zi_u, smart_value]"
        )));
    }
    let array: [f64; N_KINDS] = [weights[0], weights[1], weights[2]];
    let counts = apportion_counts(array, seats).map_err(value_error)?;
    Ok(counts.to_vec())
}

fn insert_trade_tuple(list: &Bound<'_, PyList>, trade: &TradeRecord) -> PyResult<()> {
    list.append((
        trade.step,
        trade.taker_order_id,
        trade.maker_order_id,
        trade.price,
        trade.qty,
        trade.buyer_trader,
        trade.seller_trader,
        trade.taker_side.code(),
    ))?;
    Ok(())
}

fn insert_ledger_tuple(list: &Bound<'_, PyList>, entry: &OrderLedgerEntry) -> PyResult<()> {
    list.append((
        entry.order_id,
        entry.trader,
        entry.side.code(),
        entry.price,
        entry.initial_qty,
        entry.filled_qty,
        entry.cancelled_qty,
        entry.remaining_qty,
    ))?;
    Ok(())
}

fn result_to_dict(py: Python<'_>, result: &SessionResult, detailed: bool) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("k_star", result.k_star)?;
    dict.set_item("max_surplus", result.max_surplus)?;
    dict.set_item("equilibrium_lower", result.equilibrium_lower)?;
    dict.set_item("equilibrium_upper", result.equilibrium_upper)?;
    dict.set_item("realized_surplus", result.realized_surplus)?;
    dict.set_item("trades", result.trades)?;
    dict.set_item("sum_exec_price", result.sum_exec_price)?;
    dict.set_item("submitted_orders", result.submitted_orders)?;
    dict.set_item("cancelled_orders", result.cancelled_orders)?;
    dict.set_item("resting_orders", result.resting_orders)?;
    dict.set_item("spread_sum", result.spread_sum)?;
    dict.set_item("spread_count", result.spread_count)?;
    dict.set_item("min_utility", result.min_utility)?;
    dict.set_item("negative_utility_count", result.negative_utility_count)?;
    dict.set_item("cash_residual", result.cash_residual)?;
    dict.set_item("utilities", result.utilities.clone())?;
    if detailed {
        dict.set_item("cash_deltas", result.cash_deltas.clone())?;
        let trades = PyList::empty(py);
        for trade in &result.trades_detail {
            insert_trade_tuple(&trades, trade)?;
        }
        dict.set_item("trades_detail", trades)?;
        let ledger = PyList::empty(py);
        for entry in &result.order_ledger {
            insert_ledger_tuple(&ledger, entry)?;
        }
        dict.set_item("order_ledger", ledger)?;
    }
    Ok(dict.unbind())
}

/// Run one session with detailed trade and per-order ledger traces.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (kinds, values, order, uniforms, price_floor = 0, price_cap = 300, value_margin = 6, reference_price = 125, reference_half_width = 12))]
fn run_session_detail(
    py: Python<'_>,
    kinds: PyReadonlyArray1<'_, i64>,
    values: PyReadonlyArray1<'_, i64>,
    order: PyReadonlyArray1<'_, i64>,
    uniforms: PyReadonlyArray1<'_, f64>,
    price_floor: i64,
    price_cap: i64,
    value_margin: i64,
    reference_price: i64,
    reference_half_width: i64,
) -> PyResult<Py<PyDict>> {
    let kinds_slice = slice_1d_i64(&kinds, "kinds")?;
    let values_slice = slice_1d_i64(&values, "values")?;
    let order_slice = slice_1d_i64(&order, "order")?;
    let uniforms_slice = slice_1d_f64(&uniforms, "uniforms")?;
    let n = kinds_slice.len();
    if n < 2 || n % 2 != 0 {
        return Err(value_error(format!(
            "kinds must contain an even number >= 2 of traders (got {n})"
        )));
    }
    if values_slice.len() != n {
        return Err(value_error(format!(
            "values length {} does not match kinds length {n}",
            values_slice.len()
        )));
    }
    if order_slice.is_empty() || order_slice.len() % n != 0 {
        return Err(value_error(format!(
            "order length {} must be a positive multiple of n_traders {n}",
            order_slice.len()
        )));
    }
    if uniforms_slice.len() != order_slice.len() * 4 {
        return Err(value_error(format!(
            "uniforms length {} must equal 4 * order length {}",
            uniforms_slice.len(),
            order_slice.len()
        )));
    }
    let steps = order_slice.len() / n;
    let half = n / 2;
    let buyer_values = &values_slice[..half];
    let seller_costs = &values_slice[half..];
    let v_min = *buyer_values.iter().min().expect("non-empty buyers");
    let v_max = *buyer_values.iter().max().expect("non-empty buyers");
    let c_min = *seller_costs.iter().min().expect("non-empty sellers");
    let c_max = *seller_costs.iter().max().expect("non-empty sellers");
    let mut params = default_anchor_band(
        price_floor,
        price_cap,
        value_margin,
        reference_price,
        reference_half_width,
        n,
        steps,
    );
    params.v_min = v_min;
    params.v_max = v_max;
    params.c_min = c_min;
    params.c_max = c_max;
    let result = py
        .detach(|| {
            run_session(
                kinds_slice,
                values_slice,
                order_slice,
                uniforms_slice,
                &params,
                true,
            )
        })
        .map_err(value_error)?;
    result_to_dict(py, &result, true)
}

fn insert_i64_array(
    py: Python<'_>,
    dict: &Bound<'_, PyDict>,
    name: &str,
    vec: Vec<i64>,
) -> PyResult<()> {
    dict.set_item(name, PyArray1::from_vec(py, vec))
}

/// Run a batch of independent market sessions (columnar arrays), parallelised across Rayon
/// worker threads when `threads > 1`. Results are ordered by session index.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (kinds, values, orders, uniforms, v_min, v_max, c_min, c_max, price_floor, price_cap, value_margin, reference_price, reference_half_width, threads = 1))]
fn run_batch(
    py: Python<'_>,
    kinds: PyReadonlyArray2<'_, i8>,
    values: PyReadonlyArray2<'_, i64>,
    orders: PyReadonlyArray3<'_, i64>,
    uniforms: PyReadonlyArray3<'_, f64>,
    v_min: i64,
    v_max: i64,
    c_min: i64,
    c_max: i64,
    price_floor: i64,
    price_cap: i64,
    value_margin: i64,
    reference_price: i64,
    reference_half_width: i64,
    threads: usize,
) -> PyResult<Py<PyDict>> {
    let kinds_shape = kinds.shape().to_vec();
    let values_shape = values.shape().to_vec();
    let orders_shape = orders.shape().to_vec();
    let uniforms_shape = uniforms.shape().to_vec();
    if kinds_shape.len() != 2
        || values_shape.len() != 2
        || orders_shape.len() != 3
        || uniforms_shape.len() != 3
    {
        return Err(value_error(
            "expected kinds (R, N), values (R, N), orders (R, S, N), uniforms (R, S*N, 4)",
        ));
    }
    let r = kinds_shape[0];
    let n = kinds_shape[1];
    let steps = orders_shape[1];
    if r < 1 || n < 2 || n % 2 != 0 || steps < 1 {
        return Err(value_error(format!(
            "invalid batch shape: R={r}, N={n}, S={steps} (need R>=1, even N>=2, S>=1)"
        )));
    }
    if values_shape != [r, n]
        || orders_shape != [r, steps, n]
        || uniforms_shape != [r, steps * n, 4]
    {
        return Err(value_error(format!(
            "shape mismatch: kinds {:?}, values {:?}, orders {:?}, uniforms {:?}; expected \
             ({r},{n}), ({r},{n}), ({r},{steps},{n}), ({r},{},4)",
            kinds_shape,
            values_shape,
            orders_shape,
            uniforms_shape,
            steps * n
        )));
    }
    let params = MarketParams {
        n_traders: n,
        steps_per_trader: steps,
        v_min,
        v_max,
        c_min,
        c_max,
        price_floor,
        price_cap,
        value_margin,
        reference_price,
        reference_half_width,
    };
    params.validate().map_err(value_error)?;
    let kinds_slice = kinds
        .as_slice()
        .map_err(|_| value_error("array 'kinds' must be C-contiguous"))?;
    let values_slice = slice_2d_i64(&values, "values")?;
    let orders_slice = slice_3d_i64(&orders, "orders")?;
    let uniforms_slice = uniforms
        .as_slice()
        .map_err(|_| value_error("array 'uniforms' must be C-contiguous"))?;
    let input = BatchInput {
        n_sessions: r,
        kinds: kinds_slice,
        values: values_slice,
        orders: orders_slice,
        uniforms: uniforms_slice,
    };
    let results = py
        .detach(|| run_batch_core(&input, &params, threads))
        .map_err(value_error)?;

    let mut k_star = Vec::with_capacity(r);
    let mut max_surplus = Vec::with_capacity(r);
    let mut equilibrium_lower = Vec::with_capacity(r);
    let mut equilibrium_upper = Vec::with_capacity(r);
    let mut realized_surplus = Vec::with_capacity(r);
    let mut trades = Vec::with_capacity(r);
    let mut sum_exec_price = Vec::with_capacity(r);
    let mut submitted_orders = Vec::with_capacity(r);
    let mut cancelled_orders = Vec::with_capacity(r);
    let mut resting_orders = Vec::with_capacity(r);
    let mut spread_sum = Vec::with_capacity(r);
    let mut spread_count = Vec::with_capacity(r);
    let mut min_utility = Vec::with_capacity(r);
    let mut negative_utility_count = Vec::with_capacity(r);
    let mut cash_residual = Vec::with_capacity(r);
    let mut utilities = Vec::with_capacity(r * n);
    for result in &results {
        k_star.push(result.k_star);
        max_surplus.push(result.max_surplus);
        equilibrium_lower.push(result.equilibrium_lower);
        equilibrium_upper.push(result.equilibrium_upper);
        realized_surplus.push(result.realized_surplus);
        trades.push(result.trades);
        sum_exec_price.push(result.sum_exec_price);
        submitted_orders.push(result.submitted_orders);
        cancelled_orders.push(result.cancelled_orders);
        resting_orders.push(result.resting_orders);
        spread_sum.push(result.spread_sum);
        spread_count.push(result.spread_count);
        min_utility.push(result.min_utility);
        negative_utility_count.push(result.negative_utility_count);
        cash_residual.push(result.cash_residual);
        utilities.extend_from_slice(&result.utilities);
    }
    let dict = PyDict::new(py);
    insert_i64_array(py, &dict, "k_star", k_star)?;
    insert_i64_array(py, &dict, "max_surplus", max_surplus)?;
    insert_i64_array(py, &dict, "equilibrium_lower", equilibrium_lower)?;
    insert_i64_array(py, &dict, "equilibrium_upper", equilibrium_upper)?;
    insert_i64_array(py, &dict, "realized_surplus", realized_surplus)?;
    insert_i64_array(py, &dict, "trades", trades)?;
    insert_i64_array(py, &dict, "sum_exec_price", sum_exec_price)?;
    insert_i64_array(py, &dict, "submitted_orders", submitted_orders)?;
    insert_i64_array(py, &dict, "cancelled_orders", cancelled_orders)?;
    insert_i64_array(py, &dict, "resting_orders", resting_orders)?;
    insert_i64_array(py, &dict, "spread_sum", spread_sum)?;
    insert_i64_array(py, &dict, "spread_count", spread_count)?;
    insert_i64_array(py, &dict, "min_utility", min_utility)?;
    insert_i64_array(py, &dict, "negative_utility_count", negative_utility_count)?;
    insert_i64_array(py, &dict, "cash_residual", cash_residual)?;
    insert_i64_array(py, &dict, "utilities", utilities)?;
    dict.set_item("n_sessions", r)?;
    dict.set_item("n_traders", n)?;
    dict.set_item("steps_per_trader", steps)?;
    dict.set_item("threads", threads)?;
    Ok(dict.unbind())
}

#[pyfunction]
fn format_version() -> &'static str {
    "horizon-abm-v1"
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(compute_welfare_py, m)?)?;
    m.add_function(wrap_pyfunction!(apportion_counts_py, m)?)?;
    m.add_function(wrap_pyfunction!(run_session_detail, m)?)?;
    m.add_function(wrap_pyfunction!(run_batch, m)?)?;
    m.add_function(wrap_pyfunction!(format_version, m)?)?;
    Ok(())
}
