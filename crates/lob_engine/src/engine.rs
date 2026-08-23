use crate::book::{Fill, OrderBook, OrderId, Side, PRICE_SCALE};
#[derive(Debug, Clone)]
pub enum TickEvent {
    LimitOrder {
        side: Side,
        price: i64,
        qty: u64,
    },
    MarketOrder {
        side: Side,
        qty: u64,
    },
    CancelOrder {
        order_id: OrderId,
    },
}
#[derive(Debug, Clone)]
pub struct AgentState {
    pub inventory: i64,
    pub cash: i64,
    pub realized_pnl: i64,
    pub active_orders: Vec<OrderId>,
    pub arrival_price: i64,
    pub prev_mark_to_market: i64,
}
impl AgentState {
    pub fn new(arrival_price: i64) -> Self {
        Self {
            inventory: 0,
            cash: 0,
            realized_pnl: 0,
            active_orders: Vec::new(),
            arrival_price,
            prev_mark_to_market: 0,
        }
    }
    pub fn mark_to_market(&self, mid_price: i64) -> i64 {
        self.cash + self.inventory * mid_price
    }
    pub fn unrealized_pnl(&self, mid_price: i64) -> i64 {
        self.inventory * mid_price + self.cash - self.realized_pnl
    }
    pub fn implementation_shortfall(&self, mid_price: i64) -> i64 {
        let current_value = self.mark_to_market(mid_price);
        -current_value 
    }
    pub fn step_pnl(&self, current_mid: i64) -> i64 {
        let current_mtm = self.mark_to_market(current_mid);
        current_mtm - self.prev_mark_to_market
    }
}
pub const OBS_DIM: usize = 20;
pub struct SimulationEngine {
    pub book: OrderBook,
    pub agent: AgentState,
    pub step_count: u64,
    pub max_steps: u64,
    pub depth_levels: usize,
}
impl SimulationEngine {
    pub fn new(max_steps: u64, depth_levels: usize) -> Self {
        Self {
            book: OrderBook::new(),
            agent: AgentState::new(0),
            step_count: 0,
            max_steps,
            depth_levels,
        }
    }
    pub fn reset(&mut self, initial_mid_price: i64, tick_size: i64, qty_per_level: u64) {
        self.book.clear();
        self.step_count = 0;
        for i in 1..=(self.depth_levels as i64) {
            let bid_price = initial_mid_price - i * tick_size;
            let ask_price = initial_mid_price + i * tick_size;
            self.book
                .add_limit_order(Side::Bid, bid_price, qty_per_level, false);
            self.book
                .add_limit_order(Side::Ask, ask_price, qty_per_level, false);
        }
        self.agent = AgentState::new(initial_mid_price);
        if let Some(mid) = self.book.mid_price() {
            self.agent.prev_mark_to_market = self.agent.mark_to_market(mid);
        }
    }
    pub fn agent_limit_order(&mut self, side: Side, price: i64, qty: u64) -> OrderId {
        let id = self.book.add_limit_order(side, price, qty, true);
        self.agent.active_orders.push(id);
        id
    }
    pub fn agent_market_order(&mut self, side: Side, qty: u64) -> Vec<Fill> {
        let (fills, _total) = self.book.match_market_order(side, qty);
        for fill in &fills {
            match side {
                Side::Bid => {
                    self.agent.inventory += fill.qty as i64;
                    self.agent.cash -= fill.price * fill.qty as i64 / PRICE_SCALE;
                }
                Side::Ask => {
                    self.agent.inventory -= fill.qty as i64;
                    self.agent.cash += fill.price * fill.qty as i64 / PRICE_SCALE;
                }
            }
        }
        fills
    }
    pub fn agent_cancel_order(&mut self, order_id: OrderId) -> bool {
        let cancelled = self.book.cancel_order(order_id);
        if cancelled {
            self.agent.active_orders.retain(|&id| id != order_id);
        }
        cancelled
    }
    pub fn agent_cancel_all(&mut self) {
        let ids: Vec<OrderId> = self.agent.active_orders.clone();
        for id in ids {
            self.book.cancel_order(id);
        }
        self.agent.active_orders.clear();
    }
    pub fn process_tick(&mut self, event: TickEvent) -> Vec<Fill> {
        let mut agent_fills: Vec<Fill> = Vec::new();
        match event {
            TickEvent::LimitOrder { side, price, qty } => {
                self.book.add_limit_order(side, price, qty, false);
            }
            TickEvent::MarketOrder { side, qty } => {
                let (fills, _) = self.book.match_market_order(side, qty);
                for fill in &fills {
                    if fill.maker_is_agent {
                        match side {
                            Side::Bid => {
                                self.agent.inventory -= fill.qty as i64;
                                self.agent.cash +=
                                    fill.price * fill.qty as i64 / PRICE_SCALE;
                            }
                            Side::Ask => {
                                self.agent.inventory += fill.qty as i64;
                                self.agent.cash -=
                                    fill.price * fill.qty as i64 / PRICE_SCALE;
                            }
                        }
                        agent_fills.push(fill.clone());
                        self.agent
                            .active_orders
                            .retain(|&id| id != fill.maker_order_id);
                    }
                }
            }
            TickEvent::CancelOrder { order_id } => {
                self.book.cancel_order(order_id);
            }
        }
        self.step_count += 1;
        agent_fills
    }
    pub fn get_observation(&self) -> [f32; OBS_DIM] {
        let mut obs = [0.0f32; OBS_DIM];
        let arrival = self.agent.arrival_price.max(1) as f32;
        let mid = self.book.mid_price().unwrap_or(self.agent.arrival_price) as f32;
        let spread = self.book.spread().unwrap_or(0) as f32;
        let mid_i64 = self.book.mid_price().unwrap_or(self.agent.arrival_price);
        obs[0] = mid / arrival;
        obs[1] = spread / arrival;
        let bids = self.book.top_n_bids(self.depth_levels);
        for (i, (_price, vol)) in bids.iter().enumerate().take(5) {
            obs[2 + i] = *vol as f32 / 1000.0;
        }
        let asks = self.book.top_n_asks(self.depth_levels);
        for (i, (_price, vol)) in asks.iter().enumerate().take(5) {
            obs[7 + i] = *vol as f32 / 1000.0;
        }
        obs[12] = self.agent.inventory as f32 / 100.0;
        obs[13] = self.agent.cash as f32 / (arrival * 100.0);
        obs[14] = self.agent.unrealized_pnl(mid_i64) as f32 / arrival;
        obs[15] = self.agent.realized_pnl as f32 / arrival;
        obs[16] = self.agent.implementation_shortfall(mid_i64) as f32 / arrival;
        obs[17] = self.agent.step_pnl(mid_i64) as f32 / arrival;
        obs[18] = 1.0 - (self.step_count as f32 / self.max_steps.max(1) as f32);
        obs[19] = self.agent.active_orders.len() as f32 / 10.0;
        obs
    }
    pub fn snapshot_mtm(&mut self) {
        let mid = self.book.mid_price().unwrap_or(self.agent.arrival_price);
        self.agent.prev_mark_to_market = self.agent.mark_to_market(mid);
    }
    pub fn is_done(&self) -> bool {
        self.step_count >= self.max_steps
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::book::Side;
    #[test]
    fn test_reset_and_observation() {
        let mut engine = SimulationEngine::new(1000, 5);
        engine.reset(1_000_000, 1_000, 100);
        let obs = engine.get_observation();
        assert_eq!(obs.len(), OBS_DIM);
        assert!((obs[0] - 1.0).abs() < 0.01);
        assert_eq!(obs[12], 0.0);
    }
    #[test]
    fn test_agent_market_order_updates_state() {
        let mut engine = SimulationEngine::new(1000, 5);
        engine.reset(1_000_000, 1_000, 100);
        let fills = engine.agent_market_order(Side::Bid, 50);
        assert!(!fills.is_empty());
        assert!(engine.agent.inventory > 0);
    }
    #[test]
    fn test_passive_fill_detection() {
        let mut engine = SimulationEngine::new(1000, 5);
        engine.reset(1_000_000, 1_000, 100);
        let _agent_order = engine.agent_limit_order(Side::Bid, 1_000_000, 25);
        let agent_fills = engine.process_tick(TickEvent::MarketOrder {
            side: Side::Ask,
            qty: 25,
        });
        assert!(!agent_fills.is_empty());
        assert_eq!(engine.agent.inventory, 25);
    }
    #[test]
    fn test_episode_termination() {
        let mut engine = SimulationEngine::new(5, 5);
        engine.reset(1_000_000, 1_000, 100);
        for _ in 0..5 {
            engine.process_tick(TickEvent::LimitOrder {
                side: Side::Bid,
                price: 990_000,
                qty: 10,
            });
        }
        assert!(engine.is_done());
    }
}
