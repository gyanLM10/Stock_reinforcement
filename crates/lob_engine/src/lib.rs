mod book;
mod engine;
use engine::{SimulationEngine, TickEvent, OBS_DIM};
use book::Side;
use numpy::{PyArray1, IntoPyArray};
use pyo3::prelude::*;
use pyo3::exceptions::PyValueError;
#[pyclass]
struct RustLOBEngine {
    engine: SimulationEngine,
}
#[pymethods]
impl RustLOBEngine {
    #[new]
    #[pyo3(signature = (max_steps = 1000, depth_levels = 5))]
    fn new(max_steps: u64, depth_levels: usize) -> Self {
        Self {
            engine: SimulationEngine::new(max_steps, depth_levels),
        }
    }
    #[pyo3(signature = (initial_mid_price = 1_000_000, tick_size = 1_000, qty_per_level = 100))]
    fn reset<'py>(
        &mut self,
        py: Python<'py>,
        initial_mid_price: i64,
        tick_size: i64,
        qty_per_level: u64,
    ) -> Bound<'py, PyArray1<f32>> {
        self.engine.reset(initial_mid_price, tick_size, qty_per_level);
        let obs = self.engine.get_observation();
        obs.to_vec().into_pyarray_bound(py)
    }
    #[pyo3(signature = (side, price_offset, qty))]
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        side: u8,
        price_offset: i64,
        qty: u64,
    ) -> PyResult<(Bound<'py, PyArray1<f32>>, f32, bool, PyObject)> {
        let order_side = match side {
            0 => Side::Bid,
            1 => Side::Ask,
            _ => return Err(PyValueError::new_err("side must be 0 (Bid) or 1 (Ask)")),
        };
        let mid = self
            .engine
            .book
            .mid_price()
            .unwrap_or(self.engine.agent.arrival_price);
        let target_price = mid + price_offset * 1_000; 
        self.engine.agent_cancel_all();
        if qty > 0 {
            self.engine.agent_limit_order(order_side, target_price, qty);
        }
        let external_side = match order_side {
            Side::Bid => Side::Ask,
            Side::Ask => Side::Bid,
        };
        let external_qty = 5u64; 
        let _agent_fills = self.engine.process_tick(TickEvent::MarketOrder {
            side: external_side,
            qty: external_qty,
        });
        let replenish_price_bid = mid - 3_000;
        let replenish_price_ask = mid + 3_000;
        self.engine.process_tick(TickEvent::LimitOrder {
            side: Side::Bid,
            price: replenish_price_bid,
            qty: 20,
        });
        self.engine.process_tick(TickEvent::LimitOrder {
            side: Side::Ask,
            price: replenish_price_ask,
            qty: 20,
        });
        let current_mid = self
            .engine
            .book
            .mid_price()
            .unwrap_or(self.engine.agent.arrival_price);
        let step_pnl = self.engine.agent.step_pnl(current_mid) as f32
            / self.engine.agent.arrival_price.max(1) as f32;
        self.engine.snapshot_mtm();
        let obs = self.engine.get_observation();
        let done = self.engine.is_done();
        let info = pyo3::types::PyDict::new_bound(py);
        info.set_item("inventory", self.engine.agent.inventory)?;
        info.set_item("cash", self.engine.agent.cash)?;
        info.set_item("step_count", self.engine.step_count)?;
        info.set_item(
            "unrealized_pnl",
            self.engine.agent.unrealized_pnl(current_mid),
        )?;
        info.set_item("realized_pnl", self.engine.agent.realized_pnl)?;
        info.set_item(
            "implementation_shortfall",
            self.engine.agent.implementation_shortfall(current_mid),
        )?;
        Ok((obs.to_vec().into_pyarray_bound(py), step_pnl, done, info.into()))
    }
    fn get_state<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        let obs = self.engine.get_observation();
        obs.to_vec().into_pyarray_bound(py)
    }
    fn submit_limit_order(&mut self, side: u8, price: i64, qty: u64) -> PyResult<u64> {
        let order_side = match side {
            0 => Side::Bid,
            1 => Side::Ask,
            _ => return Err(PyValueError::new_err("side must be 0 (Bid) or 1 (Ask)")),
        };
        Ok(self.engine.agent_limit_order(order_side, price, qty))
    }
    fn submit_market_order(&mut self, side: u8, qty: u64) -> PyResult<usize> {
        let order_side = match side {
            0 => Side::Bid,
            1 => Side::Ask,
            _ => return Err(PyValueError::new_err("side must be 0 (Bid) or 1 (Ask)")),
        };
        let fills = self.engine.agent_market_order(order_side, qty);
        Ok(fills.len())
    }
    fn cancel_order(&mut self, order_id: u64) -> bool {
        self.engine.agent_cancel_order(order_id)
    }
    fn cancel_all_orders(&mut self) {
        self.engine.agent_cancel_all();
    }
    #[staticmethod]
    fn obs_dim() -> usize {
        OBS_DIM
    }
    fn current_step(&self) -> u64 {
        self.engine.step_count
    }
    fn inventory(&self) -> i64 {
        self.engine.agent.inventory
    }
    fn best_bid(&self) -> i64 {
        self.engine.book.best_bid().unwrap_or(-1)
    }
    fn best_ask(&self) -> i64 {
        self.engine.book.best_ask().unwrap_or(-1)
    }
    fn mid_price(&self) -> i64 {
        self.engine.book.mid_price().unwrap_or(-1)
    }
    fn spread(&self) -> i64 {
        self.engine.book.spread().unwrap_or(-1)
    }
}
#[pymodule]
fn lob_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustLOBEngine>()?;
    Ok(())
}
