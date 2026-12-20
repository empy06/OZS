//! The simulation: one hydrated ("live") city of SoA agents, aggregated buckets for every
//! other city, and the macro graph between them. Deterministic fixed timestep.

use crate::agents::{flag, state, variant, Agents, HUMAN, INFECTED, POOL, ZOMBIE};
use crate::flow::{FlowField, DIR_VEC, NONE, UNREACHED};
use crate::grid::Grid;
use crate::lod::{Buckets, DormantParams};
use crate::macro_graph::MacroGraph;
use crate::rng::Rng;
use crate::world::{walkable, World, DISTRICT, TILE};
use std::time::Instant;

pub const HZ: f64 = 30.0;
pub const DT: f64 = 1.0 / HZ;
/// Off-screen districts update every Nth tick with an N× step.
pub const LOD_STRIDE: u32 = 4;
/// Slow tick (dormant buckets, migration, arrivals) every N ticks = 0.5 s.
pub const SLOW_EVERY: u64 = 15;
/// Sense radius; the grid cell equals it so a 3×3 query covers it.
pub const SENSE: f32 = 12.0;
pub const SEP_RADIUS: f32 = 2.6;
/// Flow-field node visits per field per tick.
pub const FIELD_BUDGET: usize = 32_000;
/// Healthy humans only run the local zombie query when the threat field says a zombie
/// was within this many tiles at its last rebuild (it's at most ~16 ticks stale).
pub const THREAT_GATE: u16 = 8;
/// Zombies only run the local human query when the hunt field says a healthy human was
/// within this many tiles (the field is up to ~30 ticks stale, hence the margin).
pub const HUNT_GATE: u16 = 10;

/// Per-tick (30 Hz) speeds in world units, and behaviour odds.
pub struct Params {
    pub human_wander: f32,
    pub human_flee: f32,
    pub infected_flee: f32,
    pub evac_speed: f32,
    pub zombie_chase: f32,
    pub zombie_hunt: f32,
    pub zombie_wander: f32,
    pub bite_range: f32,
    pub turn_min: u16,
    pub turn_span: u16,
    pub shoot_range: f32,
    pub hit_chance: f32,
    pub armed_frac: f32,
    pub evac_chance: f32,
    pub zombie_exit_chance: f32,
    /// Gate zombie grid queries on the hunt field (see HUNT_GATE).
    pub zombie_gate: bool,
    /// Share of new zombies that are Screamers.
    pub screamer_frac: f32,
    pub scream_radius: f32,
    pub scream_ticks: u8,
    pub scream_cooldown: u16,
    /// Noise radius of a gunshot / a bitten human's cry (world units).
    pub gun_noise: f32,
    pub bite_noise: f32,
    /// Feeding (and the victim being held) lasts feed_min + rand(feed_span) ticks.
    pub feed_min: u8,
    pub feed_span: u8,
    /// How long a zombie keeps walking to a noise before giving up.
    pub investigate_ticks: u8,
    pub investigate_speed: f32,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            human_wander: 0.28,
            human_flee: 0.84,
            infected_flee: 0.58,
            evac_speed: 0.72,
            zombie_chase: 0.70,
            zombie_hunt: 0.52,
            zombie_wander: 0.14,
            bite_range: 3.6,
            turn_min: 150,
            turn_span: 120,
            shoot_range: 26.0,
            hit_chance: 0.35,
            armed_frac: 0.1,
            evac_chance: 0.0015,
            zombie_exit_chance: 0.01,
            zombie_gate: true,
            screamer_frac: 0.04,
            scream_radius: 140.0,
            scream_ticks: 45,
            scream_cooldown: 600,
            gun_noise: 70.0,
            bite_noise: 36.0,
            feed_min: 30,
            feed_span: 30,
            investigate_ticks: 150,
            investigate_speed: 0.6,
        }
    }
}

/// The hydrated city: tile walkability, flow fields, decals and the spatial grid.
pub struct Live {
    pub city: usize,
    pub ox: i32,
    pub oy: i32,
    pub s: usize,
    pub dn: usize,
    pub walk: Vec<u8>,
    /// Gate index (into `world.cities[city].gates`) per local tile, 255 if none.
    pub gate_of: Vec<u8>,
    pub evac: FlowField,
    pub hunt: FlowField,
    pub threat: FlowField,
    /// Blood decals per world unit inside the city.
    pub decals: Vec<u8>,
    pub grid: Grid,
    /// Per district: full-rate (visible) or LOD stride.
    pub full_rate: Vec<bool>,
}

impl Live {
    fn new(world: &World, ci: usize) -> Live {
        let c = &world.cities[ci];
        let s = c.s as usize;
        let mut walk = vec![0u8; s * s];
        for ly in 0..s {
            for lx in 0..s {
                walk[ly * s + lx] = walkable(world.tile(c.x + lx as i32, c.y + ly as i32)) as u8;
            }
        }
        let mut gate_of = vec![255u8; s * s];
        let mut gate_tiles = Vec::new();
        for (gi, g) in c.gates.iter().enumerate() {
            for &(tx, ty) in &g.tiles {
                let li = ((ty - c.y) as usize) * s + (tx - c.x) as usize;
                gate_of[li] = gi as u8;
                gate_tiles.push(li as u32);
            }
        }
        let mut evac = FlowField::new(s, s);
        evac.build(&walk, gate_tiles, UNREACHED - 1, false);
        let units = s as f32 * TILE;
        Live {
            city: ci,
            ox: c.x,
            oy: c.y,
            s,
            dn: c.dn(),
            walk,
            gate_of,
            evac,
            hunt: FlowField::new(s, s),
            threat: FlowField::new(s, s),
            decals: vec![0; (s * 4) * (s * 4)],
            grid: Grid::new(c.x as f32 * TILE, c.y as f32 * TILE, units, units, SENSE),
            full_rate: vec![false; c.districts()],
        }
    }

    #[inline]
    pub fn local_tile(&self, x: f32, y: f32) -> usize {
        let s = self.s as i32;
        let tx = ((x * 0.25) as i32 - self.ox).clamp(0, s - 1);
        let ty = ((y * 0.25) as i32 - self.oy).clamp(0, s - 1);
        (ty * s + tx) as usize
    }
    #[inline]
    pub fn district(&self, x: f32, y: f32) -> usize {
        let t = self.local_tile(x, y);
        let (tx, ty) = (t % self.s, t / self.s);
        (ty / DISTRICT as usize) * self.dn + tx / DISTRICT as usize
    }
    #[inline]
    fn solid(&self, x: f32, y: f32) -> bool {
        let tx = (x * 0.25).floor() as i32 - self.ox;
        let ty = (y * 0.25).floor() as i32 - self.oy;
        let s = self.s as i32;
        tx < 0 || ty < 0 || tx >= s || ty >= s || self.walk[(ty * s + tx) as usize] == 0
    }
    #[inline]
    fn free(&self, x: f32, y: f32) -> bool {
        !(self.solid(x - 1.6, y - 1.6) || self.solid(x + 1.5, y - 1.6) || self.solid(x - 1.6, y + 1.5) || self.solid(x + 1.5, y + 1.5))
    }
    /// Move with wall sliding. Returns which axes were blocked (bit 0 = x, bit 1 = y);
    /// 3 means the agent didn't move.
    #[inline]
    fn try_move(&self, x: &mut f32, y: &mut f32, dx: f32, dy: f32) -> u8 {
        let (nx, ny) = (*x + dx, *y + dy);
        if self.free(nx, ny) { *x = nx; *y = ny; return 0; }
        if dx != 0.0 && self.free(nx, *y) { *x = nx; return 2; }
        if dy != 0.0 && self.free(*x, ny) { *y = ny; return 1; }
        3
    }
    #[inline]
    fn los(&self, x0: f32, y0: f32, x1: f32, y1: f32) -> bool {
        let d = ((x1 - x0).powi(2) + (y1 - y0).powi(2)).sqrt();
        let n = (d * 0.5).ceil() as i32;
        for k in 1..n {
            let t = k as f32 / n as f32;
            if self.solid(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t) { return false; }
        }
        true
    }
    fn splat(&mut self, rng: &mut Rng, x: f32, y: f32, r: f32) {
        let w = self.s * 4;
        let (ux0, uy0) = (self.ox as f32 * TILE, self.oy as f32 * TILE);
        for _ in 0..(r * 3.0) as usize {
            let px = x + (rng.f32() - 0.5) * r;
            let py = y + (rng.f32() - 0.5) * r;
            if self.solid(px, py) { continue; }
            let (lx, ly) = ((px - ux0) as usize, (py - uy0) as usize);
            if lx < w && ly < w { self.decals[ly * w + lx] = 1; }
        }
    }
}

pub struct Tracer { pub x0: f32, pub y0: f32, pub x1: f32, pub y1: f32, pub t: u8 }
pub struct Marker { pub x: f32, pub y: f32, pub t: u16 }

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NoiseKind { Gunshot, Scream, Cry }

/// A sound event. Queued during a tick and heard at the start of the next one, so state
/// changes it causes are bucketed by the dispatch pass like any other transition.
#[derive(Clone, Copy, Debug)]
pub struct Noise { pub x: f32, pub y: f32, pub r: f32, pub kind: NoiseKind }

/// Visual echo of a noise (expanding ring).
pub struct Ripple { pub x: f32, pub y: f32, pub r: f32, pub t: u8, pub kind: NoiseKind }
pub const RIPPLE_TICKS: u8 = 24;
pub struct Flare { pub x: f32, pub y: f32, pub t: u16 }
pub struct Event { pub tick: u64, pub text: String }

/// Milliseconds spent in each system on the most recent tick.
#[derive(Default, Clone, Copy, Debug)]
pub struct Timing {
    pub grid: f64,
    pub fields: f64,
    pub agents: f64,
    pub separation: f64,
    pub slow: f64,
    pub total: f64,
    pub processed: usize,
}

pub struct Sim {
    pub world: World,
    pub agents: Agents,
    pub live: Live,
    pub buckets: Vec<Buckets>,
    pub graph: MacroGraph,
    pub params: Params,
    pub dormant: DormantParams,
    pub tick: u64,
    pub rng: Rng,
    pub tracers: Vec<Tracer>,
    pub markers: Vec<Marker>,
    pub flares: Vec<Flare>,
    pub ripples: Vec<Ripple>,
    pending_noise: Vec<Noise>,
    /// Noises heard so far, by kind (gunshot, scream, cry).
    pub noise_count: [u64; 3],
    pub events: Vec<Event>,
    pub timing: Timing,
    /// When false every district runs at full rate (for comparison benchmarks).
    pub lod_enabled: bool,
    pub alpha: f32,
    acc: f64,
    scratch: Vec<u32>,
    exits: Vec<(u8, u8)>,
    /// Per-state work lists, rebuilt every tick by the dispatch pass.
    lists: Vec<Vec<u32>>,
}

#[inline]
fn facing_from(cur: u8, dx: f32, dy: f32) -> u8 {
    let (ax, ay) = (dx.abs(), dy.abs());
    if ax < 1e-4 && ay < 1e-4 { return cur; }
    // Hysteresis keeps 4-way facing from flickering on diagonals.
    let horiz = if cur & 1 == 1 { ax * 1.25 > ay } else { ax > ay * 1.25 };
    if horiz { if dx > 0.0 { 1 } else { 3 } } else if dy < 0.0 { 0 } else { 2 }
}

impl Sim {
    pub fn new(seed: u64) -> Sim {
        let world = World::generate(seed);
        let mut buckets: Vec<Buckets> = (0..world.cities.len())
            .map(|ci| {
                let mut b = Buckets::new(world.district_walk(ci), world.cities[ci].dn());
                b.seed_population(world.cities[ci].pop as f32);
                b
            })
            .collect();
        // Patient zero: a cluster in Metro's centre district.
        let dn = world.cities[0].dn();
        let centre = (dn / 2) * dn + dn / 2;
        buckets[0].z[centre] = 24.0;
        let live = Live::new(&world, 0);
        let edges = world.edges.len();
        let mut sim = Sim {
            world,
            agents: Agents::with_capacity(POOL),
            live,
            buckets,
            graph: MacroGraph::new(edges),
            params: Params::default(),
            dormant: DormantParams::default(),
            tick: 0,
            rng: Rng::new(seed.wrapping_mul(31).wrapping_add(7)),
            tracers: Vec::new(),
            markers: Vec::new(),
            flares: Vec::new(),
            ripples: Vec::new(),
            pending_noise: Vec::new(),
            noise_count: [0; 3],
            events: Vec::new(),
            timing: Timing::default(),
            lod_enabled: true,
            alpha: 0.0,
            acc: 0.0,
            scratch: Vec::new(),
            exits: Vec::new(),
            lists: (0..state::COUNT).map(|_| Vec::with_capacity(POOL)).collect(),
        };
        sim.hydrate(0);
        sim
    }

    pub fn log(&mut self, text: String) {
        self.events.push(Event { tick: self.tick, text });
        if self.events.len() > 40 { self.events.remove(0); }
    }

    // ---------------------------------------------------------------- hydration

    fn spawn_in_tiles(&mut self, tiles: &dyn Fn(&mut Rng) -> (i32, i32), kind: u8, n: u32) {
        for _ in 0..n {
            for _try in 0..40 {
                let (lx, ly) = tiles(&mut self.rng);
                let s = self.live.s as i32;
                if lx < 0 || ly < 0 || lx >= s || ly >= s { continue; }
                if self.live.walk[(ly * s + lx) as usize] == 0 { continue; }
                let x = (self.live.ox + lx) as f32 * TILE + 2.0 + (self.rng.f32() - 0.5) * 0.6;
                let y = (self.live.oy + ly) as f32 * TILE + 2.0 + (self.rng.f32() - 0.5) * 0.6;
                let armed = kind == HUMAN && self.rng.f32() < self.params.armed_frac;
                let timer = if kind == INFECTED { self.params.turn_min + self.rng.below(self.params.turn_span as u32) as u16 } else { 0 };
                let (h, ph) = (self.rng.angle(), self.rng.below(256) as u8);
                if self.agents.len() < POOL {
                    let k = self.agents.push(x, y, kind, if armed { flag::ARMED } else { 0 }, timer, h, ph) as usize;
                    if kind == ZOMBIE && self.rng.f32() < self.params.screamer_frac { self.agents.variant[k] = variant::SCREAMER; }
                }
                break;
            }
        }
    }

    fn stochastic_round(&mut self, v: f32) -> u32 {
        let f = v.max(0.0).floor();
        f as u32 + (self.rng.f32() < v - f) as u32
    }

    /// Turn a city's buckets into individual agents.
    pub fn hydrate(&mut self, ci: usize) {
        self.agents.clear();
        self.live = Live::new(&self.world, ci);
        self.tracers.clear();
        self.flares.clear();
        let dn = self.live.dn;
        for d in 0..dn * dn {
            let (x0, y0) = ((d % dn) as i32 * DISTRICT, (d / dn) as i32 * DISTRICT);
            let pick = move |r: &mut Rng| (x0 + r.below(DISTRICT as u32) as i32, y0 + r.below(DISTRICT as u32) as i32);
            let (h, i, z) = (self.buckets[ci].h[d], self.buckets[ci].i[d], self.buckets[ci].z[d]);
            let (h, i, z) = (self.stochastic_round(h), self.stochastic_round(i), self.stochastic_round(z));
            self.spawn_in_tiles(&pick, HUMAN, h);
            self.spawn_in_tiles(&pick, INFECTED, i);
            self.spawn_in_tiles(&pick, ZOMBIE, z);
        }
        self.recount_live();
        self.live.grid.rebuild(&self.agents.x, &self.agents.y);
    }

    /// Fold the live agents back into the city's buckets.
    pub fn dehydrate(&mut self) {
        self.recount_live();
        self.agents.clear();
    }

    /// Make `ci` the hydrated city (no-op if it already is).
    pub fn set_focus(&mut self, ci: usize) {
        if ci == self.live.city { return; }
        let t = Instant::now();
        let from = self.world.cities[self.live.city].name;
        self.dehydrate();
        self.hydrate(ci);
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        self.log(format!("{} DORMANT, {} LIVE: {} AGENTS ({:.0} MS)", from, self.world.cities[ci].name, self.agents.len(), ms));
    }

    fn recount_live(&mut self) {
        let ci = self.live.city;
        self.buckets[ci].clear();
        for k in 0..self.agents.len() {
            if self.agents.flags[k] & (flag::DEAD | flag::EXITED) != 0 { continue; }
            let d = self.live.district(self.agents.x[k], self.agents.y[k]);
            match self.agents.kind[k] {
                HUMAN => self.buckets[ci].h[d] += 1.0,
                INFECTED => self.buckets[ci].i[d] += 1.0,
                _ => self.buckets[ci].z[d] += 1.0,
            }
        }
    }

    /// Mark districts touched by the view rect (plus a margin) as full rate.
    /// `None` (zoomed out) puts every district on the LOD stride.
    pub fn set_view(&mut self, rect: Option<(f32, f32, f32, f32)>) {
        let dn = self.live.dn;
        if !self.lod_enabled {
            self.live.full_rate.fill(true);
            return;
        }
        self.live.full_rate.fill(false);
        let Some((x0, y0, x1, y1)) = rect else { return };
        let m = 24.0;
        let du = DISTRICT as f32 * TILE;
        let (cx, cy) = (self.live.ox as f32 * TILE, self.live.oy as f32 * TILE);
        let dx0 = (((x0 - m - cx) / du).floor() as i32).max(0);
        let dy0 = (((y0 - m - cy) / du).floor() as i32).max(0);
        let dx1 = (((x1 + m - cx) / du).floor() as i32).min(dn as i32 - 1);
        let dy1 = (((y1 + m - cy) / du).floor() as i32).min(dn as i32 - 1);
        for dy in dy0..=dy1 {
            for dx in dx0..=dx1 {
                self.live.full_rate[dy as usize * dn + dx as usize] = true;
            }
        }
    }

    pub fn drop_flare(&mut self, x: f32, y: f32) {
        if self.world.cities[self.live.city].contains_unit(x, y) {
            self.flares.push(Flare { x, y, t: 300 });
            if self.flares.len() > 6 { self.flares.remove(0); }
        }
    }

    // ---------------------------------------------------------------- timestep

    /// Fixed-timestep accumulator. Returns ticks run; `alpha` is left for interpolation.
    pub fn advance(&mut self, real_dt: f64, speed: f64) -> u32 {
        self.acc += real_dt.clamp(0.0, 0.25) * speed;
        let max_steps = (6.0 * speed.max(1.0)).ceil() as u32;
        let mut steps = 0;
        while self.acc >= DT {
            if steps >= max_steps { self.acc = 0.0; break; }
            self.step();
            self.acc -= DT;
            steps += 1;
        }
        self.alpha = (self.acc / DT) as f32;
        steps
    }

    pub fn step(&mut self) {
        let t_all = Instant::now();
        self.tick += 1;
        self.agents.px.copy_from_slice(&self.agents.x);
        self.agents.py.copy_from_slice(&self.agents.y);

        let t = Instant::now();
        self.live.grid.rebuild(&self.agents.x, &self.agents.y);
        self.timing.grid = ms(t);

        let t = Instant::now();
        self.update_fields();
        self.timing.fields = ms(t);

        let t = Instant::now();
        self.timing.processed = self.update_agents();
        self.timing.agents = ms(t);

        let t = Instant::now();
        self.separation();
        self.timing.separation = ms(t);

        let mut exits = std::mem::take(&mut self.exits);
        self.agents.compact(|g, k| exits.push((g, k)));
        let ci = self.live.city;
        for (g, k) in exits.drain(..) {
            let edge = self.world.cities[ci].gates[g as usize].edge;
            let forward = self.world.edges[edge].a == ci;
            self.graph.add(edge, forward, k as usize, 1.0);
        }
        self.exits = exits;

        for tr in &mut self.tracers { tr.t = tr.t.saturating_sub(1); }
        self.tracers.retain(|t| t.t > 0);
        for m in &mut self.markers { m.t = m.t.saturating_sub(1); }
        self.markers.retain(|m| m.t > 0);
        for r in &mut self.ripples { r.t = r.t.saturating_sub(1); }
        self.ripples.retain(|r| r.t > 0);
        for f in &mut self.flares { f.t = f.t.saturating_sub(1); }
        self.flares.retain(|f| f.t > 0);

        let t = Instant::now();
        if self.tick % SLOW_EVERY == 0 { self.slow_step(); }
        self.timing.slow = ms(t);
        self.timing.total = ms(t_all);
    }

    /// Time-sliced flow fields: start a rebuild when the previous one finished and its
    /// refresh interval has passed, then spend a fixed node budget per tick.
    fn update_fields(&mut self) {
        let start_hunt = self.live.hunt.idle() && self.tick % 16 == 0;
        let start_threat = self.live.threat.idle() && self.tick % 8 == 4;
        for (go, want) in [(start_hunt, HUMAN), (start_threat, ZOMBIE)] {
            if !go { continue; }
            self.scratch.clear();
            for k in 0..self.agents.len() {
                if self.agents.kind[k] == want {
                    self.scratch.push(self.live.local_tile(self.agents.x[k], self.agents.y[k]) as u32);
                }
            }
            let Live { hunt, threat, walk, .. } = &mut self.live;
            if want == HUMAN {
                // Hunt: zombies descend toward the nearest healthy humans (≤ 96 tiles).
                hunt.begin(walk, self.scratch.iter().copied(), 96, false);
            } else {
                // Threat: humans ascend away from zombies (≤ 12 tiles).
                threat.begin(walk, self.scratch.iter().copied(), 12, true);
            }
        }
        let Live { hunt, threat, walk, .. } = &mut self.live;
        hunt.work(walk, FIELD_BUDGET);
        threat.work(walk, FIELD_BUDGET);
    }

    /// FSM update. A dispatch pass applies the LOD stride, shared timers and the lifecycle
    /// FSM, then buckets due agents by behaviour state; each state then runs as its own
    /// tight loop. Transitions are Mealy-style: a handler that changes state also performs
    /// the new state's action this tick, so no agent is processed twice.
    fn update_agents(&mut self) -> usize {
        self.hear_noises();
        let tick = self.tick;
        let Sim { agents: a, live, lists, rng, params, .. } = self;
        for l in lists.iter_mut() { l.clear(); }
        for i in 0..a.len() {
            if a.flags[i] & (flag::DEAD | flag::EXITED) != 0 { continue; }
            let full = live.full_rate[live.district(a.x[i], a.y[i])];
            if !full && (tick as u32).wrapping_add(a.phase[i] as u32) % LOD_STRIDE != 0 { continue; }
            let st = if full { 1 } else { LOD_STRIDE as u8 };
            a.flash[i] = a.flash[i].saturating_sub(st);
            a.hit[i] = a.hit[i].saturating_sub(st);
            a.cool[i] = a.cool[i].saturating_sub(st);
            a.ability[i] = a.ability[i].saturating_sub(st as u16);
            a.flags[i] &= !(flag::MOVING | flag::FAST);
            // Lifecycle FSM: INFECTED → ZOMBIE when the countdown runs out.
            if a.kind[i] == INFECTED {
                if a.timer[i] <= st as u16 {
                    a.kind[i] = ZOMBIE;
                    a.flash[i] = 6;
                    a.flags[i] &= !flag::ARMED;
                    a.behavior[i] = state::Z_WANDER;
                    a.variant[i] = if rng.f32() < params.screamer_frac { variant::SCREAMER } else { variant::NORMAL };
                    continue;
                }
                a.timer[i] -= st as u16;
            }
            lists[a.behavior[i] as usize].push(i as u32 | if full { 0 } else { SLOW_BIT });
        }

        let Sim { agents, live, rng, params, tracers, flares, lists, pending_noise, .. } = self;
        let mut c = Ctx { a: agents, live, rng, p: params, tracers, flares: &flares[..], noise: pending_noise };
        let mut processed = 0;
        for (s, list) in lists.iter().enumerate() {
            processed += list.len();
            match s as u8 {
                state::H_IDLE => for &w in list { c.h_idle(w) },
                state::H_WANDER => for &w in list { c.h_wander(w) },
                state::H_ALERT => for &w in list { c.h_alert(w) },
                state::H_FLEE => for &w in list { c.h_flee(w) },
                state::H_AVOID => for &w in list { c.h_avoid(w) },
                state::H_EVAC => for &w in list { c.h_evac(w) },
                state::Z_WANDER => for &w in list { c.z_wander(w) },
                state::Z_HUNT => for &w in list { c.z_hunt(w) },
                state::Z_LURED => for &w in list { c.z_lured(w) },
                state::Z_CHASE => for &w in list { c.z_chase(w) },
                state::H_GRABBED => for &w in list { c.h_grabbed(w) },
                state::Z_INVESTIGATE => for &w in list { c.z_investigate(w) },
                state::Z_SCREAM => for &w in list { c.z_scream(w) },
                state::Z_FEED => for &w in list { c.z_feed(w) },
                _ => unreachable!("unknown behaviour state {s}"),
            }
        }
        processed
    }

    /// Deliver last tick's noises: every zombie in range that isn't busy (chasing,
    /// feeding, screaming) switches to INVESTIGATE with the noise as its goal.
    /// Event-driven: one grid sweep per noise, instead of every zombie polling every tick.
    fn hear_noises(&mut self) {
        if self.pending_noise.is_empty() { return; }
        let mut noises = std::mem::take(&mut self.pending_noise);
        let Sim { agents: a, live, rng, params: p, ripples, noise_count, .. } = self;
        for n in &noises {
            noise_count[n.kind as usize] += 1;
            if n.kind != NoiseKind::Cry {
                ripples.push(Ripple { x: n.x, y: n.y, r: n.r, t: RIPPLE_TICKS, kind: n.kind });
            }
            let g = &live.grid;
            let (cx0, cy0) = g.cell_xy(n.x - n.r, n.y - n.r);
            let (cx1, cy1) = g.cell_xy(n.x + n.r, n.y + n.r);
            let r2 = n.r * n.r;
            for gy in cy0..=cy1 {
                for gx in cx0..=cx1 {
                    for &j in g.cell(gx, gy) {
                        let j = j as usize;
                        if j >= a.len() || a.kind[j] != ZOMBIE || a.flags[j] & (flag::DEAD | flag::EXITED) != 0 { continue; }
                        if !matches!(a.behavior[j], state::Z_WANDER | state::Z_HUNT | state::Z_LURED | state::Z_INVESTIGATE) { continue; }
                        if (a.x[j] - n.x).powi(2) + (a.y[j] - n.y).powi(2) > r2 { continue; }
                        a.behavior[j] = state::Z_INVESTIGATE;
                        a.state_t[j] = p.investigate_ticks;
                        a.goal_x[j] = n.x + (rng.f32() - 0.5) * n.r * 0.15;
                        a.goal_y[j] = n.y + (rng.f32() - 0.5) * n.r * 0.15;
                    }
                }
            }
        }
        noises.clear();
        self.pending_noise = noises;
    }

    /// Soft separation, full-rate districts only (it only matters where sprites are visible).
    fn separation(&mut self) {
        let Sim { agents: a, live, .. } = self;
        let r2 = SEP_RADIUS * SEP_RADIUS;
        for i in 0..a.len() {
            let (x, y) = (a.x[i], a.y[i]);
            if !live.full_rate[live.district(x, y)] { continue; }
            // A feeding zombie and its victim are pinned together.
            if matches!(a.behavior[i], state::H_GRABBED | state::Z_FEED) { continue; }
            let (mut px, mut py) = (0.0f32, 0.0f32);
            live.grid.for_neighbors(x, y, |j| {
                let j = j as usize;
                if j == i { return; }
                let (dx, dy) = (x - a.x[j], y - a.y[j]);
                let d2 = dx * dx + dy * dy;
                if d2 < r2 && d2 > 1e-4 {
                    let d = d2.sqrt();
                    let k = (SEP_RADIUS - d) * 0.15 / d;
                    px += dx * k;
                    py += dy * k;
                }
            });
            if px != 0.0 || py != 0.0 {
                live.try_move(&mut a.x[i], &mut a.y[i], px, py);
            }
        }
    }

    // ---------------------------------------------------------------- slow tick

    fn slow_step(&mut self) {
        let dt = (SLOW_EVERY as f64 * DT) as f32;
        self.recount_live();
        let live_ci = self.live.city;
        for ci in 0..self.buckets.len() {
            if ci == live_ci { continue; }
            self.buckets[ci].step(dt, &self.dormant);
            // Migration out of dormant cities through their gates.
            let (h, i, z) = self.buckets[ci].totals();
            let panic = (z / (h + i + z + 1.0) * 5.0).min(1.0);
            for g in 0..self.world.cities[ci].gates.len() {
                let gate = &self.world.cities[ci].gates[g];
                let (d, edge) = (gate.district, gate.edge);
                let forward = self.world.edges[edge].a == ci;
                let b = &mut self.buckets[ci];
                let fh = b.h[d] * 0.02 * panic * dt;
                let fi = b.i[d] * 0.02 * panic * dt;
                let fz = b.z[d] * 0.002 * dt;
                b.h[d] -= fh;
                b.i[d] -= fi;
                b.z[d] -= fz;
                self.graph.add(edge, forward, 0, fh);
                self.graph.add(edge, forward, 1, fi);
                self.graph.add(edge, forward, 2, fz);
            }
        }
        self.graph.dispatch(self.tick, &self.world.edges);
        for pk in self.graph.take_arrivals(self.tick) {
            let dest = pk.dest(&self.world.edges);
            let Some(gi) = self.world.cities[dest].gates.iter().position(|g| g.edge == pk.edge) else { continue };
            let gate = self.world.cities[dest].gates[gi].clone();
            let src = if pk.forward { self.world.edges[pk.edge].a } else { self.world.edges[pk.edge].b };
            let (sname, dname) = (self.world.cities[src].name, self.world.cities[dest].name);
            if dest == live_ci {
                // Breach: hydrate arrivals as agents just inside the gate.
                let (gx, gy) = ((gate.tiles[1].0 - self.live.ox), (gate.tiles[1].1 - self.live.oy));
                let pick = move |r: &mut Rng| (gx + r.below(9) as i32 - 4, gy + r.below(9) as i32 - 4);
                self.spawn_in_tiles(&pick, HUMAN, pk.h);
                self.spawn_in_tiles(&pick, INFECTED, pk.i);
                self.spawn_in_tiles(&pick, ZOMBIE, pk.z);
                self.markers.push(Marker { x: gate.center.0, y: gate.center.1, t: 90 });
            } else {
                let b = &mut self.buckets[dest];
                b.h[gate.district] += pk.h as f32;
                b.i[gate.district] += pk.i as f32;
                b.z[gate.district] += pk.z as f32;
            }
            if pk.i + pk.z > 0 {
                self.log(format!("BREACH {} FROM {}: {} REFUGEES, {} BITTEN, {} ZOMBIES", dname, sname, pk.h, pk.i, pk.z));
            }
        }
    }

    // ---------------------------------------------------------------- stats

    /// Exact counts for the live city (from agents) and every dormant city (from buckets).
    pub fn city_totals(&self) -> Vec<(f32, f32, f32)> {
        (0..self.buckets.len())
            .map(|ci| {
                if ci == self.live.city {
                    let mut c = (0.0, 0.0, 0.0);
                    for &k in &self.agents.kind {
                        match k { HUMAN => c.0 += 1.0, INFECTED => c.1 += 1.0, _ => c.2 += 1.0 }
                    }
                    c
                } else {
                    self.buckets[ci].totals()
                }
            })
            .collect()
    }
}


/// Work item: agent index, with SLOW_BIT set when the agent is on the LOD stride.
const SLOW_BIT: u32 = 1 << 31;

#[inline]
fn unpack(w: u32) -> (usize, f32, bool) {
    if w & SLOW_BIT != 0 { ((w & !SLOW_BIT) as usize, LOD_STRIDE as f32, false) } else { (w as usize, 1.0, true) }
}

/// Borrowed view of everything a state handler may touch.
struct Ctx<'a> {
    a: &'a mut Agents,
    live: &'a mut Live,
    rng: &'a mut Rng,
    p: &'a Params,
    tracers: &'a mut Vec<Tracer>,
    flares: &'a [Flare],
    noise: &'a mut Vec<Noise>,
}

impl Ctx<'_> {
    // ------------------------------------------------------------ shared helpers

    #[inline]
    fn set(&mut self, i: usize, s: u8, t: u8) {
        self.a.behavior[i] = s;
        self.a.state_t[i] = t;
    }

    #[inline]
    fn tick_timer(&mut self, i: usize, step: f32) -> bool {
        let st = step as u8;
        if self.a.state_t[i] <= st { self.a.state_t[i] = 0; true } else { self.a.state_t[i] -= st; false }
    }

    /// Nearest agent of `want` kind in the 3×3 grid block with line of sight.
    #[inline]
    fn nearest(&self, i: usize, want: u8) -> Option<(usize, f32)> {
        let a = &*self.a;
        let (x, y) = (a.x[i], a.y[i]);
        let mut best = usize::MAX;
        let mut bd = SENSE * SENSE;
        self.live.grid.for_neighbors(x, y, |j| {
            let j = j as usize;
            if a.kind[j] == want && a.flags[j] & (flag::DEAD | flag::EXITED) == 0 {
                let d2 = (a.x[j] - x).powi(2) + (a.y[j] - y).powi(2);
                if d2 < bd { bd = d2; best = j; }
            }
        });
        (best != usize::MAX && self.live.los(x, y, a.x[best], a.y[best])).then_some((best, bd))
    }

    #[inline]
    fn lt(&self, i: usize) -> usize { self.live.local_tile(self.a.x[i], self.a.y[i]) }

    /// Move along the current heading; reflect off walls; set facing.
    #[inline]
    fn mv(&mut self, i: usize, speed: f32, step: f32, fast: bool, look: Option<(f32, f32)>) {
        let a = &mut *self.a;
        if speed > 0.0 {
            let (dx, dy) = (a.heading[i].cos() * speed * step, a.heading[i].sin() * speed * step);
            match self.live.try_move(&mut a.x[i], &mut a.y[i], dx, dy) {
                3 => a.heading[i] = self.rng.angle(),
                blocked => {
                    a.flags[i] |= flag::MOVING;
                    if fast { a.flags[i] |= flag::FAST; }
                    if blocked == 1 { a.heading[i] = std::f32::consts::PI - a.heading[i]; }
                    if blocked == 2 { a.heading[i] = -a.heading[i]; }
                }
            }
            let (lx, ly) = look.unwrap_or((dx, dy));
            a.facing[i] = facing_from(a.facing[i], lx, ly);
        } else if let Some((lx, ly)) = look {
            a.facing[i] = facing_from(a.facing[i], lx, ly);
        }
    }

    #[inline]
    fn follow(&mut self, i: usize, dir: u8, jitter: f32) {
        let v = DIR_VEC[dir as usize];
        self.a.heading[i] = v.1.atan2(v.0) + (self.rng.f32() - 0.5) * jitter;
    }

    // ------------------------------------------------------------ human states

    /// Guard shared by every human state: FLEE if a zombie is in sight, AVOID if the
    /// threat field says one is close. Returns true if it took over this tick.
    #[inline]
    fn h_guard(&mut self, w: u32) -> bool {
        let (i, _, _) = unpack(w);
        let lt = self.lt(i);
        let td = self.live.threat.dist[lt];
        if td > THREAT_GATE { return false; }
        if let Some(z) = self.nearest(i, ZOMBIE) {
            self.set(i, state::H_FLEE, 0);
            self.flee_from(w, z);
            return true;
        }
        if td <= 4 && self.live.threat.dir[lt] != NONE {
            self.set(i, state::H_AVOID, 0);
            self.avoid(w, lt);
            return true;
        }
        false
    }

    fn flee_from(&mut self, w: u32, (j, d2): (usize, f32)) {
        let (i, step, full) = unpack(w);
        let infected = self.a.kind[i] == INFECTED;
        let (ax, ay) = (self.a.x[i] - self.a.x[j], self.a.y[i] - self.a.y[j]);
        let d = d2.sqrt();
        self.a.heading[i] = ay.atan2(ax) + (self.rng.f32() - 0.5) * 0.6;
        let mut look = None;
        let a = &mut *self.a;
        if a.flags[i] & flag::ARMED != 0 && a.ammo[i] > 0 && a.cool[i] == 0 && !infected && d > 4.0 && d < self.p.shoot_range {
            a.ammo[i] -= 1;
            self.noise.push(Noise { x: a.x[i], y: a.y[i], r: self.p.gun_noise, kind: NoiseKind::Gunshot });
            a.cool[i] = 36;
            if full { self.tracers.push(Tracer { x0: a.x[i], y0: a.y[i], x1: a.x[j], y1: a.y[j], t: 3 }); }
            if self.rng.f32() < self.p.hit_chance {
                a.flags[j] |= flag::DEAD;
                if full { let (zx, zy) = (a.x[j], a.y[j]); self.live.splat(self.rng, zx, zy, 3.0); }
            }
            look = Some((-ax, -ay));
        }
        let speed = if infected { self.p.infected_flee } else { self.p.human_flee };
        self.mv(i, speed, step, true, look);
    }

    fn avoid(&mut self, w: u32, lt: usize) {
        let (i, step, _) = unpack(w);
        let d = self.live.threat.dir[lt];
        self.follow(i, d, 0.3);
        self.mv(i, self.p.human_flee * 0.9, step, true, None);
    }

    fn h_idle(&mut self, w: u32) {
        if self.h_guard(w) { return; }
        let (i, step, _) = unpack(w);
        if self.tick_timer(i, step) {
            let t = 60 + self.rng.below(120) as u8;
            self.set(i, state::H_WANDER, t);
        }
    }

    fn h_wander(&mut self, w: u32) {
        if self.h_guard(w) { return; }
        let (i, step, _) = unpack(w);
        self.a.heading[i] += (self.rng.f32() - 0.5) * 0.3;
        self.mv(i, self.p.human_wander, step, false, None);
        if self.tick_timer(i, step) {
            if self.rng.f32() < 0.15 {
                let t = 30 + self.rng.below(90) as u8;
                self.set(i, state::H_IDLE, t);
            } else {
                self.a.state_t[i] = 60 + self.rng.below(120) as u8;
            }
        }
    }

    fn h_alert(&mut self, w: u32) {
        if self.h_guard(w) { return; }
        let (i, step, _) = unpack(w);
        if self.rng.f32() < self.p.evac_chance * step {
            self.set(i, state::H_EVAC, 0);
            return self.h_evac(w);
        }
        self.a.heading[i] += (self.rng.f32() - 0.5) * 0.4;
        self.mv(i, self.p.human_wander * 1.6, step, false, None);
        if self.tick_timer(i, step) { self.set(i, state::H_WANDER, 120); }
    }

    fn h_flee(&mut self, w: u32) {
        let (i, _, _) = unpack(w);
        if let Some(z) = self.nearest(i, ZOMBIE) { return self.flee_from(w, z); }
        let lt = self.lt(i);
        if self.live.threat.dist[lt] <= 4 && self.live.threat.dir[lt] != NONE {
            self.set(i, state::H_AVOID, 0);
            return self.avoid(w, lt);
        }
        self.set(i, state::H_ALERT, 90);
        self.h_alert(w);
    }

    fn h_avoid(&mut self, w: u32) {
        let (i, _, _) = unpack(w);
        if let Some(z) = self.nearest(i, ZOMBIE) {
            self.set(i, state::H_FLEE, 0);
            return self.flee_from(w, z);
        }
        let lt = self.lt(i);
        if self.live.threat.dist[lt] <= 4 && self.live.threat.dir[lt] != NONE { return self.avoid(w, lt); }
        self.set(i, state::H_ALERT, 60);
        self.h_alert(w);
    }

    fn h_evac(&mut self, w: u32) {
        if self.h_guard(w) { return; }
        let (i, step, _) = unpack(w);
        let lt = self.lt(i);
        if self.live.gate_of[lt] != 255 {
            self.a.flags[i] |= flag::EXITED;
            self.a.gate[i] = self.live.gate_of[lt];
            return;
        }
        let d = self.live.evac.dir[lt];
        if d != NONE { self.follow(i, d, 0.2); }
        self.mv(i, self.p.evac_speed, step, false, None);
    }

    // ------------------------------------------------------------ zombie states

    /// Guard shared by zombie states: CHASE if a healthy human is in sight. The grid query
    /// only runs when the hunt field says humans were nearby (`zombie_gate`).
    #[inline]
    fn z_guard(&mut self, w: u32) -> bool {
        let (i, step, _) = unpack(w);
        let lt = self.lt(i);
        if self.live.gate_of[lt] != 255 && self.rng.f32() < self.p.zombie_exit_chance * step {
            self.a.flags[i] |= flag::EXITED;
            self.a.gate[i] = self.live.gate_of[lt];
            return true;
        }
        if self.p.zombie_gate && self.live.hunt.dist[lt] > HUNT_GATE { return false; }
        if let Some(h) = self.nearest(i, HUMAN) {
            if self.a.variant[i] == variant::SCREAMER && self.a.ability[i] == 0 {
                self.start_scream(i, h.0);
            } else {
                self.set(i, state::Z_CHASE, 0);
                self.chase(w, h);
            }
            return true;
        }
        false
    }

    fn start_scream(&mut self, i: usize, target: usize) {
        self.set(i, state::Z_SCREAM, self.p.scream_ticks);
        self.a.ability[i] = self.p.scream_cooldown;
        let (x, y) = (self.a.x[i], self.a.y[i]);
        self.noise.push(Noise { x, y, r: self.p.scream_radius, kind: NoiseKind::Scream });
        let (dx, dy) = (self.a.x[target] - x, self.a.y[target] - y);
        self.a.facing[i] = facing_from(self.a.facing[i], dx, dy);
    }

    fn chase(&mut self, w: u32, (j, d2): (usize, f32)) {
        let (i, step, full) = unpack(w);
        let a = &mut *self.a;
        let (dx, dy) = (a.x[j] - a.x[i], a.y[j] - a.y[i]);
        a.heading[i] = dy.atan2(dx);
        if d2.sqrt() < self.p.bite_range && a.cool[i] == 0 {
            // Bite: the victim is infected and held; the zombie feeds and is busy.
            let hold = self.p.feed_min + self.rng.below(self.p.feed_span as u32) as u8;
            a.kind[j] = INFECTED;
            a.timer[j] = self.p.turn_min + self.rng.below(self.p.turn_span as u32) as u16;
            a.hit[j] = 12;
            a.behavior[j] = state::H_GRABBED;
            a.state_t[j] = hold;
            a.behavior[i] = state::Z_FEED;
            a.state_t[i] = hold;
            a.cool[i] = 30;
            let (bx, by) = (a.x[j], a.y[j]);
            self.noise.push(Noise { x: bx, y: by, r: self.p.bite_noise, kind: NoiseKind::Cry });
            if full { self.live.splat(self.rng, bx, by, 1.5); }
            return self.mv(i, 0.0, step, false, Some((dx, dy)));
        }
        self.mv(i, self.p.zombie_chase, step, true, Some((dx, dy)));
    }

    fn flare_near(&self, i: usize) -> Option<(f32, f32)> {
        let (x, y) = (self.a.x[i], self.a.y[i]);
        self.flares.iter().find(|f| (f.x - x).powi(2) + (f.y - y).powi(2) < 240.0 * 240.0).map(|f| (f.x, f.y))
    }

    fn z_wander(&mut self, w: u32) {
        if self.z_guard(w) { return; }
        let (i, step, _) = unpack(w);
        if self.flare_near(i).is_some() { self.set(i, state::Z_LURED, 0); return self.z_lured(w); }
        let lt = self.lt(i);
        if self.live.hunt.dir[lt] != NONE { self.set(i, state::Z_HUNT, 0); return self.z_hunt(w); }
        self.a.heading[i] += (self.rng.f32() - 0.5) * 0.5;
        self.mv(i, self.p.zombie_wander, step, false, None);
    }

    fn z_hunt(&mut self, w: u32) {
        if self.z_guard(w) { return; }
        let (i, step, _) = unpack(w);
        if self.flare_near(i).is_some() { self.set(i, state::Z_LURED, 0); return self.z_lured(w); }
        let lt = self.lt(i);
        let d = self.live.hunt.dir[lt];
        if d == NONE {
            self.set(i, state::Z_WANDER, 0);
            self.a.heading[i] += (self.rng.f32() - 0.5) * 0.5;
            return self.mv(i, self.p.zombie_wander, step, false, None);
        }
        self.follow(i, d, 0.3);
        self.mv(i, self.p.zombie_hunt, step, false, None);
    }

    fn z_lured(&mut self, w: u32) {
        if self.z_guard(w) { return; }
        let (i, step, _) = unpack(w);
        let Some((fx, fy)) = self.flare_near(i) else {
            self.set(i, state::Z_HUNT, 0);
            return self.z_hunt(w);
        };
        let (x, y) = (self.a.x[i], self.a.y[i]);
        self.a.heading[i] = (fy - y).atan2(fx - x) + (self.rng.f32() - 0.5) * 0.4;
        self.mv(i, self.p.zombie_hunt, step, false, None);
    }

    fn z_chase(&mut self, w: u32) {
        let (i, _, _) = unpack(w);
        if let Some(h) = self.nearest(i, HUMAN) { return self.chase(w, h); }
        self.set(i, state::Z_HUNT, 0);
        self.z_hunt(w);
    }

    /// Walk toward the remembered noise. Seeing a human still wins.
    fn z_investigate(&mut self, w: u32) {
        if self.z_guard(w) { return; }
        let (i, step, _) = unpack(w);
        let (x, y) = (self.a.x[i], self.a.y[i]);
        let (dx, dy) = (self.a.goal_x[i] - x, self.a.goal_y[i] - y);
        if self.tick_timer(i, step) || dx * dx + dy * dy < 36.0 {
            self.set(i, state::Z_WANDER, 0);
            self.a.heading[i] += (self.rng.f32() - 0.5) * 0.5;
            return self.mv(i, self.p.zombie_wander, step, false, None);
        }
        self.a.heading[i] = dy.atan2(dx) + (self.rng.f32() - 0.5) * 0.25;
        self.mv(i, self.p.investigate_speed, step, true, None);
    }

    /// Screamer: rooted in place for the scream, then joins the chase.
    fn z_scream(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        if self.tick_timer(i, step) {
            self.set(i, state::Z_CHASE, 0);
            return self.z_chase(w);
        }
    }

    /// Feeding: deaf and blind until the timer ends.
    fn z_feed(&mut self, w: u32) {
        let (i, step, full) = unpack(w);
        if full && self.rng.f32() < 0.04 {
            let (x, y) = (self.a.x[i], self.a.y[i]);
            self.live.splat(self.rng, x, y, 2.0);
        }
        if self.tick_timer(i, step) { self.set(i, state::Z_HUNT, 0); }
    }

    /// Held by a feeding zombie. Released into ALERT when the feeding ends.
    fn h_grabbed(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        if self.tick_timer(i, step) {
            self.set(i, state::H_ALERT, 90);
            self.h_alert(w);
        }
    }
}

#[inline]
fn ms(t: Instant) -> f64 { t.elapsed().as_secs_f64() * 1000.0 }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hydrates_metro_and_round_trips() {
        let mut sim = Sim::new(1);
        let n = sim.agents.len();
        assert!(n > 60_000, "metro should hydrate 60k+ agents, got {n}");
        for _ in 0..60 { sim.step(); }
        let before: f32 = { let t = sim.city_totals()[0]; t.0 + t.1 + t.2 };
        sim.set_focus(1);
        let metro = sim.buckets[0].totals();
        assert!((metro.0 + metro.1 + metro.2 - before).abs() < 1.0);
        assert!(sim.agents.len() > 29_000);
        sim.set_focus(0);
        assert!((sim.agents.len() as f32 - before).abs() < 50.0);
    }
    /// Clear the live city and put agents on Metro's central east-west road.
    fn lab() -> (Sim, f32, f32) {
        let mut sim = Sim::new(3);
        sim.agents.clear();
        sim.lod_enabled = false;
        sim.set_view(None);
        sim.params.zombie_gate = false;
        sim.params.armed_frac = 0.0;
        let y = (sim.live.oy + 256) as f32 * TILE + 2.0; // road centre line
        let x = (sim.live.ox + 100) as f32 * TILE + 2.0;
        (sim, x, y)
    }

    #[test]
    fn screamer_pulls_distant_zombies() {
        let (mut sim, x, y) = lab();
        let s = sim.agents.push(x, y, ZOMBIE, 0, 0, 0.0, 0) as usize;
        sim.agents.variant[s] = variant::SCREAMER;
        sim.agents.push(x + 9.0, y, HUMAN, 0, 0, 0.0, 1);
        let far = sim.agents.push(x + 110.0, y, ZOMBIE, 0, 0, 0.0, 2) as usize;
        let deaf = sim.agents.push(x + 300.0, y, ZOMBIE, 0, 0, 0.0, 3) as usize;
        sim.step();
        assert_eq!(sim.agents.behavior[s], state::Z_SCREAM);
        sim.step();
        let fb = sim.agents.behavior[far];
        assert!(fb == state::Z_INVESTIGATE || fb == state::Z_CHASE, "far zombie heard the scream: {fb}");
        assert_ne!(sim.agents.behavior[deaf], state::Z_INVESTIGATE, "out of range");
        assert_eq!(sim.noise_count[NoiseKind::Scream as usize], 1);
        // The investigator closes in on the screamer.
        let d0 = (sim.agents.x[far] - x).abs();
        for _ in 0..40 { sim.step(); }
        assert!((sim.agents.x[far] - x).abs() < d0 - 15.0);
    }

    #[test]
    fn bite_starts_feeding_and_holds_victim() {
        let (mut sim, x, y) = lab();
        let z = sim.agents.push(x, y, ZOMBIE, 0, 0, 0.0, 0) as usize;
        let h = sim.agents.push(x + 2.0, y, HUMAN, 0, 0, 0.0, 1) as usize;
        sim.step();
        assert_eq!(sim.agents.kind[h], INFECTED);
        assert_eq!(sim.agents.behavior[h], state::H_GRABBED);
        assert_eq!(sim.agents.behavior[z], state::Z_FEED);
        let (hx, zx) = (sim.agents.x[h], sim.agents.x[z]);
        for _ in 0..40 { sim.step(); }
        assert_eq!(sim.agents.x[h], hx, "victim is held");
        assert_eq!(sim.agents.x[z], zx, "feeding zombie stays put");
        for _ in 0..80 { sim.step(); }
        assert_ne!(sim.agents.behavior[h], state::H_GRABBED, "released after feeding");
        assert_ne!(sim.agents.behavior[z], state::Z_FEED);
    }

    #[test]
    fn deterministic() {
        let mut a = Sim::new(9);
        let mut b = Sim::new(9);
        for _ in 0..90 { a.step(); b.step(); }
        assert_eq!(a.agents.len(), b.agents.len());
        assert_eq!(a.agents.x, b.agents.x);
    }
}
