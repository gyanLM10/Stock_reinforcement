use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, VecDeque};
pub const PRICE_SCALE: i64 = 10_000;
pub type OrderId = u64;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Bid,
    Ask,
}
#[derive(Debug, Clone)]
pub struct Order {
    pub id: OrderId,
    pub side: Side,
    pub price: i64,
    pub remaining_qty: u64,
    pub is_agent: bool,
}
#[derive(Debug, Clone)]
pub struct OrderInfo {
    pub side: Side,
    pub price: i64,
    pub queue_position: usize,
}
#[derive(Debug, Clone)]
pub struct PriceLevel {
    pub total_volume: u64,
    pub orders: VecDeque<Order>,
}
impl PriceLevel {
    pub fn new() -> Self {
        Self {
            total_volume: 0,
            orders: VecDeque::new(),
        }
    }
    pub fn push_order(&mut self, order: Order) {
        self.total_volume += order.remaining_qty;
        self.orders.push_back(order);
    }
    pub fn remove_order_at(&mut self, idx: usize) -> Order {
        let order = self.orders.remove(idx).expect("invalid queue index");
        self.total_volume -= order.remaining_qty;
        order
    }
    pub fn is_empty(&self) -> bool {
        self.orders.is_empty()
    }
}
#[derive(Debug, Clone)]
pub struct Fill {
    pub maker_order_id: OrderId,
    pub price: i64,
    pub qty: u64,
    pub maker_is_agent: bool,
}
pub struct OrderBook {
    bids: BTreeMap<Reverse<i64>, PriceLevel>,
    asks: BTreeMap<i64, PriceLevel>,
    order_map: HashMap<OrderId, OrderInfo>,
    next_order_id: OrderId,
}
impl OrderBook {
    pub fn new() -> Self {
        Self {
            bids: BTreeMap::new(),
            asks: BTreeMap::new(),
            order_map: HashMap::new(),
            next_order_id: 1,
        }
    }
    pub fn clear(&mut self) {
        self.bids.clear();
        self.asks.clear();
        self.order_map.clear();
        self.next_order_id = 1;
    }
    fn alloc_order_id(&mut self) -> OrderId {
        let id = self.next_order_id;
        self.next_order_id += 1;
        id
    }
    pub fn add_limit_order(
        &mut self,
        side: Side,
        price: i64,
        qty: u64,
        is_agent: bool,
    ) -> OrderId {
        let id = self.alloc_order_id();
        let order = Order {
            id,
            side,
            price,
            remaining_qty: qty,
            is_agent,
        };
        let queue_position = match side {
            Side::Bid => {
                let level = self.bids.entry(Reverse(price)).or_insert_with(PriceLevel::new);
                let pos = level.orders.len();
                level.push_order(order);
                pos
            }
            Side::Ask => {
                let level = self.asks.entry(price).or_insert_with(PriceLevel::new);
                let pos = level.orders.len();
                level.push_order(order);
                pos
            }
        };
        self.order_map.insert(
            id,
            OrderInfo {
                side,
                price,
                queue_position,
            },
        );
        id
    }
    pub fn cancel_order(&mut self, order_id: OrderId) -> bool {
        let info = match self.order_map.remove(&order_id) {
            Some(info) => info,
            None => return false,
        };
        let removed = match info.side {
            Side::Bid => {
                if let Some(level) = self.bids.get_mut(&Reverse(info.price)) {
                    let idx = level
                        .orders
                        .iter()
                        .position(|o| o.id == order_id);
                    if let Some(idx) = idx {
                        level.remove_order_at(idx);
                        for (new_pos, o) in level.orders.iter().enumerate().skip(idx) {
                            if let Some(entry) = self.order_map.get_mut(&o.id) {
                                entry.queue_position = new_pos;
                            }
                        }
                        if level.is_empty() {
                            self.bids.remove(&Reverse(info.price));
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
            Side::Ask => {
                if let Some(level) = self.asks.get_mut(&info.price) {
                    let idx = level
                        .orders
                        .iter()
                        .position(|o| o.id == order_id);
                    if let Some(idx) = idx {
                        level.remove_order_at(idx);
                        for (new_pos, o) in level.orders.iter().enumerate().skip(idx) {
                            if let Some(entry) = self.order_map.get_mut(&o.id) {
                                entry.queue_position = new_pos;
                            }
                        }
                        if level.is_empty() {
                            self.asks.remove(&info.price);
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
        };
        removed
    }
    pub fn match_market_order(&mut self, side: Side, mut qty: u64) -> (Vec<Fill>, u64) {
        let mut fills: Vec<Fill> = Vec::new();
        let mut total_filled: u64 = 0;
        match side {
            Side::Bid => {
                while qty > 0 {
                    let best_ask = match self.asks.keys().next().copied() {
                        Some(p) => p,
                        None => break,
                    };
                    let level = self.asks.get_mut(&best_ask).unwrap();
                    while qty > 0 && !level.orders.is_empty() {
                        let front = level.orders.front_mut().unwrap();
                        let fill_qty = qty.min(front.remaining_qty);
                        fills.push(Fill {
                            maker_order_id: front.id,
                            price: best_ask,
                            qty: fill_qty,
                            maker_is_agent: front.is_agent,
                        });
                        front.remaining_qty -= fill_qty;
                        level.total_volume -= fill_qty;
                        qty -= fill_qty;
                        total_filled += fill_qty;
                        if front.remaining_qty == 0 {
                            let removed = level.orders.pop_front().unwrap();
                            self.order_map.remove(&removed.id);
                            for (new_pos, o) in level.orders.iter().enumerate() {
                                if let Some(entry) = self.order_map.get_mut(&o.id) {
                                    entry.queue_position = new_pos;
                                }
                            }
                        }
                    }
                    if level.is_empty() {
                        self.asks.remove(&best_ask);
                    }
                }
            }
            Side::Ask => {
                while qty > 0 {
                    let best_bid = match self.bids.keys().next().copied() {
                        Some(Reverse(p)) => p,
                        None => break,
                    };
                    let level = self.bids.get_mut(&Reverse(best_bid)).unwrap();
                    while qty > 0 && !level.orders.is_empty() {
                        let front = level.orders.front_mut().unwrap();
                        let fill_qty = qty.min(front.remaining_qty);
                        fills.push(Fill {
                            maker_order_id: front.id,
                            price: best_bid,
                            qty: fill_qty,
                            maker_is_agent: front.is_agent,
                        });
                        front.remaining_qty -= fill_qty;
                        level.total_volume -= fill_qty;
                        qty -= fill_qty;
                        total_filled += fill_qty;
                        if front.remaining_qty == 0 {
                            let removed = level.orders.pop_front().unwrap();
                            self.order_map.remove(&removed.id);
                            for (new_pos, o) in level.orders.iter().enumerate() {
                                if let Some(entry) = self.order_map.get_mut(&o.id) {
                                    entry.queue_position = new_pos;
                                }
                            }
                        }
                    }
                    if level.is_empty() {
                        self.bids.remove(&Reverse(best_bid));
                    }
                }
            }
        }
        (fills, total_filled)
    }
    pub fn best_bid(&self) -> Option<i64> {
        self.bids.keys().next().map(|Reverse(p)| *p)
    }
    pub fn best_ask(&self) -> Option<i64> {
        self.asks.keys().next().copied()
    }
    pub fn mid_price(&self) -> Option<i64> {
        match (self.best_bid(), self.best_ask()) {
            (Some(b), Some(a)) => Some((b + a) / 2),
            _ => None,
        }
    }
    pub fn spread(&self) -> Option<i64> {
        match (self.best_bid(), self.best_ask()) {
            (Some(b), Some(a)) => Some(a - b),
            _ => None,
        }
    }
    pub fn top_n_bids(&self, n: usize) -> Vec<(i64, u64)> {
        self.bids
            .iter()
            .take(n)
            .map(|(Reverse(price), level)| (*price, level.total_volume))
            .collect()
    }
    pub fn top_n_asks(&self, n: usize) -> Vec<(i64, u64)> {
        self.asks
            .iter()
            .take(n)
            .map(|(price, level)| (*price, level.total_volume))
            .collect()
    }
    pub fn depth(&self) -> (usize, usize) {
        (self.bids.len(), self.asks.len())
    }
    pub fn queue_position(&self, order_id: OrderId) -> Option<usize> {
        self.order_map.get(&order_id).map(|info| info.queue_position)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_add_and_best_bid_ask() {
        let mut book = OrderBook::new();
        book.add_limit_order(Side::Bid, 1_000_000, 100, false);
        book.add_limit_order(Side::Bid, 1_001_000, 50, false);
        book.add_limit_order(Side::Ask, 1_002_000, 200, false);
        book.add_limit_order(Side::Ask, 1_003_000, 150, false);
        assert_eq!(book.best_bid(), Some(1_001_000));
        assert_eq!(book.best_ask(), Some(1_002_000));
        assert_eq!(book.spread(), Some(1_000));
        assert_eq!(book.mid_price(), Some(1_001_500));
    }
    #[test]
    fn test_market_order_fills() {
        let mut book = OrderBook::new();
        book.add_limit_order(Side::Ask, 1_000_000, 100, false);
        book.add_limit_order(Side::Ask, 1_001_000, 200, false);
        let (fills, total) = book.match_market_order(Side::Bid, 150);
        assert_eq!(total, 150);
        assert_eq!(fills.len(), 2);
        assert_eq!(fills[0].qty, 100);
        assert_eq!(fills[0].price, 1_000_000);
        assert_eq!(fills[1].qty, 50);
        assert_eq!(fills[1].price, 1_001_000);
        assert_eq!(book.best_ask(), Some(1_001_000));
    }
    #[test]
    fn test_cancel_order() {
        let mut book = OrderBook::new();
        let id1 = book.add_limit_order(Side::Bid, 1_000_000, 100, false);
        let id2 = book.add_limit_order(Side::Bid, 1_000_000, 200, false);
        assert!(book.cancel_order(id1));
        assert!(!book.cancel_order(id1)); 
        assert_eq!(book.queue_position(id2), Some(0));
        assert_eq!(book.best_bid(), Some(1_000_000));
    }
    #[test]
    fn test_fifo_matching() {
        let mut book = OrderBook::new();
        let id1 = book.add_limit_order(Side::Ask, 1_000_000, 50, true);
        let _id2 = book.add_limit_order(Side::Ask, 1_000_000, 50, false);
        let (fills, _) = book.match_market_order(Side::Bid, 50);
        assert_eq!(fills.len(), 1);
        assert_eq!(fills[0].maker_order_id, id1);
        assert!(fills[0].maker_is_agent);
    }
    #[test]
    fn test_depth_snapshot() {
        let mut book = OrderBook::new();
        book.add_limit_order(Side::Bid, 1_000_000, 100, false);
        book.add_limit_order(Side::Bid, 999_000, 200, false);
        book.add_limit_order(Side::Bid, 998_000, 300, false);
        let top = book.top_n_bids(2);
        assert_eq!(top.len(), 2);
        assert_eq!(top[0], (1_000_000, 100));
        assert_eq!(top[1], (999_000, 200));
    }
    #[test]
    fn test_empty_book_queries() {
        let book = OrderBook::new();
        assert_eq!(book.best_bid(), None);
        assert_eq!(book.best_ask(), None);
        assert_eq!(book.mid_price(), None);
        assert_eq!(book.spread(), None);
    }
}
