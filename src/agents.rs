//! Structure-of-arrays agent storage. One contiguous `Vec` per field, preallocated pool,
//! dense `u32` indices, swap-remove compaction. No per-agent heap objects.

pub const HUMAN: u8 = 0;
pub const INFECTED: u8 = 1;
pub const ZOMBIE: u8 = 2;

pub mod flag {
    pub const ARMED: u8 = 1;
    pub const EVAC: u8 = 2;
    pub const MOVING: u8 = 4;
    pub const FAST: u8 = 8;
    pub const DEAD: u8 = 16;
    pub const EXITED: u8 = 32;
    /// Infected who hides the bite: no visible tell, tries to slip into a holdout or out of town.
    pub const CONCEALED: u8 = 64;
    /// Passed a checkpoint inspection.
    pub const CLEARED: u8 = 128;
}

pub const POOL: usize = 1 << 17; // 131,072
/// "No agent" in index fields such as `leader`.
pub const NO_AGENT: u32 = u32::MAX;

/// Behaviour FSM states. Lifecycle (`kind`) is a separate, coarser FSM:
/// HUMAN → INFECTED → ZOMBIE, with DEAD / EXITED as terminal flags.
/// Humans and infected use the H_* states; zombies use the Z_* states.
pub mod state {
    pub const H_IDLE: u8 = 0;
    pub const H_WANDER: u8 = 1;
    pub const H_ALERT: u8 = 2;
    pub const H_FLEE: u8 = 3;
    pub const H_AVOID: u8 = 4;
    pub const H_EVAC: u8 = 5;
    pub const Z_WANDER: u8 = 6;
    pub const Z_HUNT: u8 = 7;
    pub const Z_LURED: u8 = 8;
    pub const Z_CHASE: u8 = 9;
    /// Held by a feeding zombie; can't move until released.
    pub const H_GRABBED: u8 = 10;
    /// Walking to the last noise heard.
    pub const Z_INVESTIGATE: u8 = 11;
    /// Screamer standing still and shrieking; pulls zombies in from far away.
    pub const Z_SCREAM: u8 = 12;
    /// Busy biting a grabbed victim; deaf and blind until done.
    pub const Z_FEED: u8 = 13;
    /// Heading for the nearest reachable holdout (rally flow field).
    pub const H_RALLY: u8 = 14;
    /// Inside a holdout: stays in, shoots what comes through the door.
    pub const H_HOLD: u8 = 15;
    /// Walking to a holdout door and barricading it.
    pub const H_FORTIFY: u8 = 16;
    /// Armed squad leader: recruits nearby civilians, leads them to a holdout or a gate.
    pub const H_LEAD: u8 = 17;
    /// Squad member keeping formation on its leader.
    pub const H_FOLLOW: u8 = 18;
    /// Pounding on a holdout's walls and barricades.
    pub const Z_SIEGE: u8 = 19;
    /// Brute smashing a barricade or a fortified door.
    pub const Z_BASH: u8 = 20;
    /// Bitten and hiding it: heading for a holdout or a gate.
    pub const H_CONCEAL: u8 = 21;
    /// Waiting to be inspected at a gate checkpoint.
    pub const H_QUEUE: u8 = 22;
    /// Checkpoint guard holding a post by a gate.
    pub const H_GUARD: u8 = 23;
    /// Night: heading indoors.
    pub const H_SHELTER: u8 = 24;
    pub const COUNT: usize = 25;
    pub const NAMES: [&str; COUNT] = [
        "IDLE", "WANDER", "ALERT", "FLEE", "AVOID", "EVAC", "Z-WANDER", "HUNT", "LURED", "CHASE",
        "GRABBED", "INVESTIGATE", "SCREAM", "FEED", "RALLY", "HOLD", "FORTIFY", "LEAD", "FOLLOW", "SIEGE", "BASH",
        "CONCEAL", "QUEUE", "GUARD", "SHELTER",
    ];
}

/// Zombie variants (`Agents::variant`).
pub mod variant {
    pub const NORMAL: u8 = 0;
    pub const SCREAMER: u8 = 1;
    /// Slow, takes three hits, smashes barricades and fortified doors.
    pub const BRUTE: u8 = 2;
    /// Fast flanker/chaser variant with higher top speed and faster animation cycle.
    pub const SPRINTER: u8 = 3;
}

#[derive(Default)]
pub struct Agents {
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    /// Position at the start of the last tick, for render interpolation.
    pub px: Vec<f32>,
    pub py: Vec<f32>,
    pub heading: Vec<f32>,
    pub kind: Vec<u8>,
    pub flags: Vec<u8>,
    /// Infection countdown in ticks (infected only).
    pub timer: Vec<u16>,
    /// Behaviour FSM state (see [`state`]).
    pub behavior: Vec<u8>,
    /// Ticks left in timed states (IDLE / WANDER / ALERT).
    pub state_t: Vec<u8>,
    pub cool: Vec<u8>,
    pub ammo: Vec<u8>,
    pub facing: Vec<u8>,
    /// Animation phase seed (spec: `phase + agent_id`), also staggers LOD ticks.
    pub phase: Vec<u8>,
    /// Visual-only: conversion flash and bite blink, in ticks.
    pub flash: Vec<u8>,
    pub hit: Vec<u8>,
    /// Exit gate (index into the live city's gate list) when EXITED.
    pub gate: Vec<u8>,
    /// Zombie variant (see [`variant`]).
    pub variant: Vec<u8>,
    /// Remembered target point (INVESTIGATE).
    pub goal_x: Vec<f32>,
    pub goal_y: Vec<f32>,
    /// Zombies: special-ability cooldown in ticks (screams).
    /// Humans: task slot (the holdout door index a FORTIFY agent is working on).
    pub ability: Vec<u16>,
    /// Squad leader's index (kept valid across compaction), or NO_AGENT.
    pub leader: Vec<u32>,
    /// Leaders: members recruited so far.
    pub squad: Vec<u8>,
    /// Holders: the building id (world index + 1) they're holding, 0 = none.
    pub home: Vec<u16>,
}

macro_rules! each_field {
    ($s:ident, $m:ident $(, $a:expr)*) => {
        $s.x.$m($($a),*); $s.y.$m($($a),*); $s.px.$m($($a),*); $s.py.$m($($a),*);
        $s.heading.$m($($a),*); $s.kind.$m($($a),*); $s.flags.$m($($a),*); $s.timer.$m($($a),*);
        $s.behavior.$m($($a),*); $s.state_t.$m($($a),*); $s.cool.$m($($a),*); $s.ammo.$m($($a),*); $s.facing.$m($($a),*);
        $s.phase.$m($($a),*); $s.flash.$m($($a),*); $s.hit.$m($($a),*); $s.gate.$m($($a),*);
        $s.variant.$m($($a),*); $s.goal_x.$m($($a),*); $s.goal_y.$m($($a),*); $s.ability.$m($($a),*);
        $s.leader.$m($($a),*); $s.squad.$m($($a),*); $s.home.$m($($a),*);
    };
}

impl Agents {
    pub fn with_capacity(n: usize) -> Self {
        let mut a = Agents::default();
        each_field!(a, reserve_exact, n);
        a
    }
    #[inline]
    pub fn len(&self) -> usize { self.x.len() }
    pub fn is_empty(&self) -> bool { self.x.is_empty() }
    pub fn clear(&mut self) { each_field!(self, clear); }

    #[allow(clippy::too_many_arguments)]
    pub fn push(&mut self, x: f32, y: f32, kind: u8, flags: u8, timer: u16, heading: f32, phase: u8) -> u32 {
        let i = self.len() as u32;
        self.x.push(x); self.y.push(y); self.px.push(x); self.py.push(y);
        self.heading.push(heading); self.kind.push(kind); self.flags.push(flags); self.timer.push(timer);
        self.behavior.push(if kind == ZOMBIE { state::Z_WANDER } else { state::H_WANDER });
        self.state_t.push(phase); self.cool.push(0); self.ammo.push(if flags & flag::ARMED != 0 { 6 } else { 0 });
        self.facing.push(phase & 3); self.phase.push(phase); self.flash.push(0); self.hit.push(0); self.gate.push(255);
        self.variant.push(variant::NORMAL); self.goal_x.push(x); self.goal_y.push(y); self.ability.push(0);
        self.leader.push(NO_AGENT); self.squad.push(0); self.home.push(0);
        i
    }

    pub fn swap_remove(&mut self, i: usize) { each_field!(self, swap_remove, i); }

    /// Agents per behaviour state.
    pub fn state_histogram(&self) -> [usize; state::COUNT] {
        let mut h = [0; state::COUNT];
        for &b in &self.behavior { h[b as usize] += 1; }
        h
    }

    /// Live zombies per variant: `[normal, screamer, brute, sprinter]`.
    pub fn variant_counts(&self) -> [usize; 4] {
        let mut c = [0usize; 4];
        for i in 0..self.len() {
            if self.kind[i] == ZOMBIE && self.flags[i] & (flag::DEAD | flag::EXITED) == 0 {
                let v = (self.variant[i] as usize).min(3);
                c[v] += 1;
            }
        }
        c
    }

    /// Remove every agent flagged DEAD or EXITED. Calls `on_exit(gate, kind)` for leavers.
    /// Index references (`leader`) are remapped so squads survive the swap-removes; a
    /// reference to a removed agent becomes NO_AGENT.
    pub fn compact(&mut self, scratch: &mut Vec<u32>, mut on_exit: impl FnMut(u8, u8)) -> usize {
        let n = self.len();
        let mut removed = 0;
        // scratch[k] = original index of the agent now at k.
        scratch.clear();
        scratch.extend(0..n as u32);
        let mut i = 0;
        while i < self.len() {
            let f = self.flags[i];
            if f & (flag::DEAD | flag::EXITED) != 0 {
                if f & flag::EXITED != 0 { on_exit(self.gate[i], self.kind[i]); }
                self.swap_remove(i);
                scratch.swap_remove(i);
                removed += 1;
            } else {
                i += 1;
            }
        }
        if removed > 0 && self.leader.iter().any(|&l| l != NO_AGENT) {
            let mut remap = vec![NO_AGENT; n];
            for (k, &orig) in scratch.iter().enumerate() { remap[orig as usize] = k as u32; }
            for l in self.leader.iter_mut() {
                if *l != NO_AGENT { *l = remap.get(*l as usize).copied().unwrap_or(NO_AGENT); }
            }
        }
        removed
    }
}
