//! Macro graph: cities are nodes, highways are edges. People leave a city through a gate,
//! accumulate on the edge, travel as a packet, and arrive at the other end — either into
//! a dormant city's district bucket, or as freshly hydrated agents (a breach event).

use crate::world::Edge;

/// World units a packet covers per tick (≈24 units/s at 30 Hz: vehicles, not walkers).
pub const TRANSIT_SPEED: f32 = 0.8;
/// Minimum people on an edge before a packet departs.
pub const CONVOY: f32 = 3.0;

#[derive(Clone, Debug)]
pub struct Packet {
    pub edge: usize,
    /// true = travelling from edge.a to edge.b.
    pub forward: bool,
    pub h: u32,
    pub i: u32,
    pub z: u32,
    pub depart: u64,
    pub arrive: u64,
}

impl Packet {
    pub fn total(&self) -> u32 { self.h + self.i + self.z }
    pub fn dest(&self, edges: &[Edge]) -> usize {
        let e = &edges[self.edge];
        if self.forward { e.b } else { e.a }
    }
}

pub struct MacroGraph {
    pub packets: Vec<Packet>,
    /// [edge][direction][kind] fractional people waiting to depart.
    acc: Vec<[[f32; 3]; 2]>,
    pub delivered: u64,
}

impl MacroGraph {
    pub fn new(edges: usize) -> Self {
        MacroGraph { packets: Vec::new(), acc: vec![[[0.0; 3]; 2]; edges], delivered: 0 }
    }

    pub fn add(&mut self, edge: usize, forward: bool, kind: usize, amount: f32) {
        self.acc[edge][forward as usize][kind] += amount;
    }

    pub fn in_transit(&self) -> (u32, u32, u32) {
        self.packets.iter().fold((0, 0, 0), |a, p| (a.0 + p.h, a.1 + p.i, a.2 + p.z))
    }

    pub fn dispatch(&mut self, tick: u64, edges: &[Edge]) {
        for (e, dirs) in self.acc.iter_mut().enumerate() {
            for (d, k) in dirs.iter_mut().enumerate() {
                if k[0] + k[1] + k[2] < CONVOY { continue; }
                let take = |v: &mut f32| { let n = v.floor(); *v -= n; n as u32 };
                let (h, i, z) = (take(&mut k[0]), take(&mut k[1]), take(&mut k[2]));
                if h + i + z == 0 { continue; }
                let travel = (edges[e].length_units / TRANSIT_SPEED) as u64;
                self.packets.push(Packet { edge: e, forward: d == 1, h, i, z, depart: tick, arrive: tick + travel });
            }
        }
    }

    pub fn take_arrivals(&mut self, tick: u64) -> Vec<Packet> {
        let mut out = Vec::new();
        let mut k = 0;
        while k < self.packets.len() {
            if self.packets[k].arrive <= tick { out.push(self.packets.swap_remove(k)); } else { k += 1; }
        }
        self.delivered += out.len() as u64;
        out
    }

    /// Interpolated position of a packet along its highway (world units).
    pub fn position(p: &Packet, edges: &[Edge], tick: f32) -> (f32, f32) {
        let e = &edges[p.edge];
        let span = (p.arrive - p.depart).max(1) as f32;
        let t = ((tick - p.depart as f32) / span).clamp(0.0, 1.0);
        let (a, b) = if p.forward { (e.from, e.to) } else { (e.to, e.from) };
        (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t)
    }
}
