//! Structure-of-arrays agent storage. One contiguous `Vec` per field, preallocated pool,
//! dense `u32` indices, swap-remove compaction. No per-agent heap objects.

pub const HUMAN: u8 = 0;
pub const INFECTED: u8 = 1;
pub const ZOMBIE: u8 = 2;
pub const CULTIST: u8 = 3;
pub const ALIEN: u8 = 4;
pub const ROBOT: u8 = 5;
pub const ARMY: u8 = 6;
pub const TENTACLE: u8 = 7;
pub const BLOB: u8 = 8;
pub const HAZMAT: u8 = 9;
pub const SCAVENGER: u8 = 10;
pub const RIOT_POLICE: u8 = 11;
pub const WILDLIFE: u8 = 12;
pub const ROGUE_TRAFFIC: u8 = 13;
pub const PIGEONS: u8 = 14;
pub const TOURIST_BUS: u8 = 15;
pub const MIMES: u8 = 16;
pub const MYCELIUM: u8 = 17;

/// Compact 17-faction IDs and `u32` bitmask hostility lookup table.
/// Keeping hostility in a fixed `[u32; 17]` mask table avoids nested branching in hot loops.
/// Default is all-vs-all hostile (irreflexive) with explicit symmetric non-hostile overrides.
pub mod faction {
    use super::*;

    pub const CIVILIAN: u8 = 0;
    pub const ZOMBIE: u8 = 1;
    pub const CULT: u8 = 2;
    pub const ALIEN: u8 = 3;
    pub const ROBOT: u8 = 4;
    pub const ARMY: u8 = 5;
    pub const TENTACLE: u8 = 6;
    pub const BLOB: u8 = 7;
    pub const HAZMAT: u8 = 8;
    pub const SCAVENGER: u8 = 9;
    pub const RIOT_POLICE: u8 = 10;
    pub const WILDLIFE: u8 = 11;
    pub const ROGUE_TRAFFIC: u8 = 12;
    pub const PIGEONS: u8 = 13;
    pub const TOURIST_BUS: u8 = 14;
    pub const MIMES: u8 = 15;
    pub const MYCELIUM: u8 = 16;
    pub const COUNT: usize = 17;
    pub const NAMES: [&str; COUNT] = [
        "CIVILIAN", "ZOMBIE", "CULT", "ALIEN", "ROBOT", "ARMY",
        "TENTACLE", "BLOB", "HAZMAT", "SCAVENGER", "RIOT_POLICE",
        "WILDLIFE", "ROGUE_TRAFFIC", "PIGEONS", "TOURIST_BUS", "MIMES", "MYCELIUM",
    ];

    /// Bitmask covering all 17 factions.
    pub const ALL_MASK: u32 = (1u32 << COUNT) - 1;

    const fn clear_pair(m: &mut [u32; COUNT], a: u8, b: u8) {
        m[a as usize] &= !(1u32 << b);
        m[b as usize] &= !(1u32 << a);
    }

    const fn build_hostility_matrix() -> [u32; COUNT] {
        let mut m = [0u32; COUNT];
        let mut i = 0usize;
        while i < COUNT {
            m[i] = ALL_MASK & !(1u32 << i);
            i += 1;
        }
        // Explicit symmetric non-hostile overrides:
        clear_pair(&mut m, CIVILIAN, ARMY);
        clear_pair(&mut m, CIVILIAN, RIOT_POLICE);
        clear_pair(&mut m, CIVILIAN, HAZMAT);
        clear_pair(&mut m, CIVILIAN, TOURIST_BUS);
        clear_pair(&mut m, CIVILIAN, PIGEONS);
        clear_pair(&mut m, ARMY, RIOT_POLICE);
        clear_pair(&mut m, ARMY, HAZMAT);
        clear_pair(&mut m, RIOT_POLICE, HAZMAT);
        m
    }

    /// Flat hostility bitmask table: default all-vs-all hostile with explicit overrides.
    pub const HOSTILITY_MASK: [u32; COUNT] = build_hostility_matrix();

    /// Build a pure all-vs-all hostility matrix (every faction hostile to every other, irreflexive).
    pub const fn build_all_vs_all_matrix() -> [u32; COUNT] {
        let mut m = [0u32; COUNT];
        let mut i = 0usize;
        while i < COUNT {
            m[i] = ALL_MASK & !(1u32 << i);
            i += 1;
        }
        m
    }

    /// Flat all-vs-all chaos hostility bitmask table.
    pub const ALL_VS_ALL_MASK: [u32; COUNT] = build_all_vs_all_matrix();

    /// Symmetrically toggle hostility between factions `a` and `b` in a configurable matrix.
    /// No-op if `a == b` or out of bounds.
    #[inline]
    pub fn set_hostile_pair(matrix: &mut [u32; COUNT], a: u8, b: u8, hostile: bool) {
        if a == b || a as usize >= COUNT || b as usize >= COUNT {
            return;
        }
        if hostile {
            matrix[a as usize] |= 1u32 << b;
            matrix[b as usize] |= 1u32 << a;
        } else {
            matrix[a as usize] &= !(1u32 << b);
            matrix[b as usize] &= !(1u32 << a);
        }
    }

    /// Maps compact agent `kind` IDs to their faction ID. `HUMAN` and `INFECTED` share `CIVILIAN`.
    pub const KIND_TO_FACTION: [u8; 18] = [
        CIVILIAN, CIVILIAN, ZOMBIE, CULT, ALIEN, ROBOT, ARMY,
        TENTACLE, BLOB, HAZMAT, SCAVENGER, RIOT_POLICE,
        WILDLIFE, ROGUE_TRAFFIC, PIGEONS, TOURIST_BUS, MIMES, MYCELIUM,
    ];

    #[inline]
    pub const fn of_kind(kind: u8) -> u8 {
        if (kind as usize) < KIND_TO_FACTION.len() {
            KIND_TO_FACTION[kind as usize]
        } else {
            CIVILIAN
        }
    }

    #[inline]
    pub const fn bit(f: u8) -> u32 {
        1u32 << f
    }

    #[inline]
    pub const fn hostile_mask(f: u8) -> u32 {
        HOSTILITY_MASK[f as usize]
    }

    #[inline]
    pub const fn is_hostile(a: u8, b: u8) -> bool {
        (HOSTILITY_MASK[a as usize] & (1u32 << b)) != 0
    }

    #[inline]
    pub const fn kinds_hostile(ka: u8, kb: u8) -> bool {
        is_hostile(of_kind(ka), of_kind(kb))
    }

    /// Returns the perceived faction for stealth/disguise checks.
    #[inline]
    pub const fn effective_faction(kind: u8, disguise: u16, exposure: u16) -> u8 {
        if kind == CULTIST && disguise > 0 && exposure == 0 {
            CIVILIAN
        } else {
            of_kind(kind)
        }
    }

    /// Checks whether `observer_faction` perceives a target as hostile, accounting for
    /// Cultist disguise state, blend-in grace window (`disguise >= 2`), and close detection.
    #[inline]
    pub const fn is_hostile_perceived(
        observer_faction: u8,
        target_kind: u8,
        target_disguise: u16,
        target_exposure: u16,
        close_detect: bool,
    ) -> bool {
        if target_kind == CULTIST && target_disguise >= 2 {
            return is_hostile(observer_faction, CIVILIAN);
        }
        if target_kind == CULTIST && target_disguise == 1 && !close_detect && target_exposure == 0 {
            return is_hostile(observer_faction, CIVILIAN);
        }
        is_hostile(observer_faction, of_kind(target_kind))
    }
}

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
    /// Held captive by a carrying Alien.
    pub const H_CAPTURED: u8 = 25;
    /// Cults (hybrid bounded GOAP + FSM).
    pub const C_PATROL: u8 = 26;
    pub const C_APPROACH: u8 = 27;
    pub const C_CONVERT: u8 = 28;
    pub const C_GATHER: u8 = 29;
    pub const C_RETREAT: u8 = 30;
    pub const C_FIGHT: u8 = 31;
    /// Aliens (Xenomorph-style FSM).
    pub const A_LURK: u8 = 32;
    pub const A_AMBUSH: u8 = 33;
    pub const A_CARRY: u8 = 34;
    pub const A_DELIVER: u8 = 35;
    pub const A_BUILD_HIVE: u8 = 36;
    pub const A_DEFEND: u8 = 37;
    /// Robots (scenery harvesting + Factories FSM).
    pub const R_SCOUT: u8 = 38;
    pub const R_HARVEST: u8 = 39;
    pub const R_RETURN: u8 = 40;
    pub const R_BUILD: u8 = 41;
    pub const R_ELIMINATE: u8 = 42;
    /// Cultist evasion / crowd-shielding & tactical scatter.
    pub const C_EVADE: u8 = 43;
    pub const C_SCATTER: u8 = 44;
    /// Army FSM (shared by infantry and vehicle chassis).
    pub const M_PATROL: u8 = 45;
    pub const M_ADVANCE: u8 = 46;
    pub const M_SUPPRESS: u8 = 47;
    pub const M_REGROUP: u8 = 48;
    pub const M_RTB: u8 = 49;
    pub const M_ENGAGE: u8 = 50;
    pub const M_DEPLOY: u8 = 51;
    /// Tentacles (sewer/crack-anchored multi-segment chain FSM).
    pub const T_DORMANT: u8 = 52;
    pub const T_SENSE: u8 = 53;
    pub const T_ERUPT: u8 = 54;
    pub const T_SWEEP: u8 = 55;
    pub const T_DRAG: u8 = 56;
    pub const T_RETRACT: u8 = 57;
    /// Blob Monster (large-entity chassis FSM).
    pub const B_OOZE: u8 = 58;
    pub const B_ENGULF: u8 = 59;
    pub const B_DIGEST: u8 = 60;
    pub const B_SPLIT: u8 = 61;
    /// Mycelium / Spore-Walkers (grid-spreading fungus & reanimated corpses).
    pub const S_SHAMBLE: u8 = 62;
    pub const S_INFECT: u8 = 63;
    pub const S_BLOOM: u8 = 64;
    /// Hazmat / Fire Crew (GOAP + FSM: rescue vs. containment).
    pub const HZ_PATROL: u8 = 65;
    pub const HZ_EXTINGUISH: u8 = 66;
    pub const HZ_QUARANTINE: u8 = 67;
    pub const HZ_RESCUE: u8 = 68;
    pub const HZ_RETREAT: u8 = 69;
    /// Scavengers (GOAP + FSM: stealth/cover looting, safehouse hoarding).
    pub const SC_SCOUT: u8 = 70;
    pub const SC_LOOT: u8 = 71;
    pub const SC_HOARD: u8 = 72;
    pub const SC_FLEE: u8 = 73;
    /// Riot Police (FSM: chokepoint hold & crowd-push suppression).
    pub const RP_HOLD: u8 = 74;
    pub const RP_PUSH: u8 = 75;
    pub const RP_REFORM: u8 = 76;
    /// Wild Dogs / Rats (FSM: lightweight pack-flankers + scent scavenging).
    pub const WL_ROAM: u8 = 77;
    pub const WL_SCAVENGE: u8 = 78;
    pub const WL_FLANK: u8 = 79;
    pub const WL_FLEE: u8 = 80;
    /// Sentient Traffic / Rogue Cars (FSM: road-lane bias + panic ramming).
    pub const RT_CRUISE: u8 = 81;
    pub const RT_PANIC_RAM: u8 = 82;
    pub const RT_ABANDONED: u8 = 83;
    /// Pigeons (FSM: roof/sky swarms startled by gunfire/explosions).
    pub const PG_ROOST: u8 = 84;
    pub const PG_FLOCK: u8 = 85;
    pub const PG_STARTLED: u8 = 86;
    /// Time-Loop Tourist Bus (GOAP + FSM: routes landmarks & drops tourists).
    pub const TB_ROUTE: u8 = 87;
    pub const TB_DROPOFF: u8 = 88;
    pub const TB_LOOP_RESET: u8 = 89;
    /// Clowns / Mime Syndicate (GOAP + FSM: mime boxes & vehicle hijacking).
    pub const MM_SNEAK: u8 = 90;
    pub const MM_BOX: u8 = 91;
    pub const MM_HIJACK: u8 = 92;
    pub const MM_DRIVE: u8 = 93;
    pub const MM_FLEE: u8 = 94;
    pub const COUNT: usize = 95;
    pub const NAMES: [&str; COUNT] = [
        "IDLE", "WANDER", "ALERT", "FLEE", "AVOID", "EVAC", "Z-WANDER", "HUNT", "LURED", "CHASE",
        "GRABBED", "INVESTIGATE", "SCREAM", "FEED", "RALLY", "HOLD", "FORTIFY", "LEAD", "FOLLOW", "SIEGE", "BASH",
        "CONCEAL", "QUEUE", "GUARD", "SHELTER",
        "CAPTURED",
        "C-PATROL", "C-APPROACH", "C-CONVERT", "C-GATHER", "C-RETREAT", "C-FIGHT",
        "A-LURK", "A-AMBUSH", "A-CARRY", "A-DELIVER", "A-HIVE", "A-DEFEND",
        "R-SCOUT", "R-HARVEST", "R-RETURN", "R-BUILD", "R-ELIM",
        "C-EVADE", "C-SCATTER",
        "M-PATROL", "M-ADVANCE", "M-SUPPRESS", "M-REGROUP", "M-RTB",
        "M-ENGAGE", "M-DEPLOY",
        "T-DORMANT", "T-SENSE", "T-ERUPT", "T-SWEEP", "T-DRAG", "T-RETRACT",
        "B-OOZE", "B-ENGULF", "B-DIGEST", "B-SPLIT",
        "S-SHAMBLE", "S-INFECT", "S-BLOOM",
        "HZ-PATROL", "HZ-EXTING", "HZ-QUARAN", "HZ-RESCUE", "HZ-RETREAT",
        "SC-SCOUT", "SC-LOOT", "SC-HOARD", "SC-FLEE",
        "RP-HOLD", "RP-PUSH", "RP-REFORM",
        "WL-ROAM", "WL-SCAV", "WL-FLANK", "WL-FLEE",
        "RT-CRUISE", "RT-RAM", "RT-ABAND",
        "PG-ROOST", "PG-FLOCK", "PG-STARTL",
        "TB-ROUTE", "TB-DROP", "TB-RESET",
        "MM-SNEAK", "MM-BOX", "MM-HIJACK", "MM-DRIVE", "MM-FLEE",
    ];
}

/// Zombie and Army variants (`Agents::variant`).
pub mod variant {
    pub const NORMAL: u8 = 0;
    pub const SCREAMER: u8 = 1;
    /// Slow, takes three hits, smashes barricades and fortified doors.
    pub const BRUTE: u8 = 2;
    /// Fast flanker/chaser variant with higher top speed and faster animation cycle.
    pub const SPRINTER: u8 = 3;
    /// Army foot infantry.
    pub const ARMY_INFANTRY: u8 = 0;
    /// Army armored vehicle backed by `Live::chassis`.
    pub const ARMY_VEHICLE: u8 = 1;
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
    /// Bidirectional Alien↔Victim capture index, or Cultist→Target conversion index (`NO_AGENT` = none).
    pub partner: Vec<u32>,
    /// Robot harvested material count / Cultist current GOAP goal ID.
    pub cargo: Vec<u8>,
    /// Cultist disguise state: `0` = exposed, `1` = steady Civilian disguise,
    /// `>= 2` = active blend-in grace window (`disguise - 1` ticks remaining).
    pub disguise: Vec<u16>,
    /// Ticks left before an exposed Cultist can re-blend into Civilian disguise.
    pub exposure: Vec<u16>,
    /// Index into `Live::chassis` for multi-cell vehicles (`u16::MAX` = foot agent).
    pub chassis: Vec<u16>,
}

macro_rules! each_field {
    ($s:ident, $m:ident $(, $a:expr)*) => {
        $s.x.$m($($a),*); $s.y.$m($($a),*); $s.px.$m($($a),*); $s.py.$m($($a),*);
        $s.heading.$m($($a),*); $s.kind.$m($($a),*); $s.flags.$m($($a),*); $s.timer.$m($($a),*);
        $s.behavior.$m($($a),*); $s.state_t.$m($($a),*); $s.cool.$m($($a),*); $s.ammo.$m($($a),*); $s.facing.$m($($a),*);
        $s.phase.$m($($a),*); $s.flash.$m($($a),*); $s.hit.$m($($a),*); $s.gate.$m($($a),*);
        $s.variant.$m($($a),*); $s.goal_x.$m($($a),*); $s.goal_y.$m($($a),*); $s.ability.$m($($a),*);
        $s.leader.$m($($a),*); $s.squad.$m($($a),*); $s.home.$m($($a),*);
        $s.partner.$m($($a),*); $s.cargo.$m($($a),*);
        $s.disguise.$m($($a),*); $s.exposure.$m($($a),*); $s.chassis.$m($($a),*);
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
        let init_behavior = match kind {
            ZOMBIE => state::Z_WANDER,
            CULTIST => state::C_PATROL,
            ALIEN => state::A_LURK,
            ROBOT => state::R_SCOUT,
            ARMY => state::M_PATROL,
            TENTACLE => state::T_DORMANT,
            BLOB => state::B_OOZE,
            MYCELIUM => state::S_SHAMBLE,
            HAZMAT => state::HZ_PATROL,
            SCAVENGER => state::SC_SCOUT,
            RIOT_POLICE => state::RP_HOLD,
            WILDLIFE => state::WL_ROAM,
            ROGUE_TRAFFIC => state::RT_CRUISE,
            PIGEONS => state::PG_ROOST,
            TOURIST_BUS => state::TB_ROUTE,
            MIMES => state::MM_SNEAK,
            _ => state::H_WANDER,
        };
        let init_ammo = match kind {
            ARMY => 12,
            ALIEN => 3,
            ROBOT => 4,
            TENTACLE => 6,
            MYCELIUM => 2,
            HAZMAT => 4,
            SCAVENGER => 3,
            RIOT_POLICE => 5,
            WILDLIFE => 2,
            PIGEONS => 1,
            MIMES => 3,
            _ if flags & flag::ARMED != 0 => 6,
            _ => 0,
        };
        self.behavior.push(init_behavior);
        self.state_t.push(phase); self.cool.push(0); self.ammo.push(init_ammo);
        self.facing.push(phase & 3); self.phase.push(phase); self.flash.push(0); self.hit.push(0); self.gate.push(255);
        self.variant.push(variant::NORMAL); self.goal_x.push(x); self.goal_y.push(y); self.ability.push(0);
        self.leader.push(NO_AGENT); self.squad.push(0); self.home.push(0);
        self.partner.push(NO_AGENT); self.cargo.push(0);
        self.disguise.push(if kind == CULTIST { 1 } else { 0 });
        self.exposure.push(0);
        self.chassis.push(u16::MAX);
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
    /// Index references (`leader`, `partner`) are remapped using preallocated `remap` buffer
    /// so squads/partners survive swap-removes with zero heap allocations, and `on_remap`
    /// lets external index pools (e.g. `Chassis::passengers`) stay in sync.
    pub fn compact(
        &mut self,
        scratch: &mut Vec<u32>,
        remap: &mut Vec<u32>,
        mut on_exit: impl FnMut(u8, u8),
        mut on_remap: impl FnMut(&[u32]),
    ) -> usize {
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
        if removed > 0 {
            remap.clear();
            remap.resize(n, NO_AGENT);
            for (k, &orig) in scratch.iter().enumerate() { remap[orig as usize] = k as u32; }
            for l in self.leader.iter_mut() {
                if *l != NO_AGENT { *l = remap.get(*l as usize).copied().unwrap_or(NO_AGENT); }
            }
            for p in self.partner.iter_mut() {
                if *p != NO_AGENT { *p = remap.get(*p as usize).copied().unwrap_or(NO_AGENT); }
            }
            on_remap(remap);
        }
        removed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn faction_hostility_matrix_is_all_vs_all_and_irreflexive() {
        let is_override = |a: u8, b: u8| {
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            matches!(
                (lo, hi),
                (faction::CIVILIAN, faction::ARMY)
                    | (faction::CIVILIAN, faction::RIOT_POLICE)
                    | (faction::CIVILIAN, faction::HAZMAT)
                    | (faction::CIVILIAN, faction::TOURIST_BUS)
                    | (faction::CIVILIAN, faction::PIGEONS)
                    | (faction::ARMY, faction::RIOT_POLICE)
                    | (faction::ARMY, faction::HAZMAT)
                    | (faction::HAZMAT, faction::RIOT_POLICE)
            )
        };
        for a in 0..faction::COUNT as u8 {
            assert!(!faction::is_hostile(a, a), "faction {} must not be hostile to itself", faction::NAMES[a as usize]);
            for b in 0..faction::COUNT as u8 {
                if a == b { continue; }
                let expected_hostile = !is_override(a, b);
                assert_eq!(
                    faction::is_hostile(a, b),
                    expected_hostile,
                    "{} vs {} hostility mismatch",
                    faction::NAMES[a as usize],
                    faction::NAMES[b as usize]
                );
                assert_eq!(faction::is_hostile(a, b), faction::is_hostile(b, a));
            }
        }
        assert_eq!(faction::COUNT, 17);
        assert_eq!(faction::of_kind(HUMAN), faction::CIVILIAN);
        assert_eq!(faction::of_kind(INFECTED), faction::CIVILIAN);
        assert_eq!(faction::of_kind(ARMY), faction::ARMY);
        assert_eq!(faction::of_kind(TENTACLE), faction::TENTACLE);
        assert_eq!(faction::of_kind(BLOB), faction::BLOB);
        assert_eq!(faction::of_kind(HAZMAT), faction::HAZMAT);
        assert_eq!(faction::of_kind(SCAVENGER), faction::SCAVENGER);
        assert_eq!(faction::of_kind(RIOT_POLICE), faction::RIOT_POLICE);
        assert_eq!(faction::of_kind(WILDLIFE), faction::WILDLIFE);
        assert_eq!(faction::of_kind(ROGUE_TRAFFIC), faction::ROGUE_TRAFFIC);
        assert_eq!(faction::of_kind(PIGEONS), faction::PIGEONS);
        assert_eq!(faction::of_kind(TOURIST_BUS), faction::TOURIST_BUS);
        assert_eq!(faction::of_kind(MIMES), faction::MIMES);
        assert_eq!(faction::of_kind(MYCELIUM), faction::MYCELIUM);
        assert!(!faction::kinds_hostile(HUMAN, INFECTED));
        assert!(!faction::kinds_hostile(HUMAN, ARMY));
        assert!(!faction::kinds_hostile(ARMY, HUMAN));
        assert!(!faction::kinds_hostile(ARMY, RIOT_POLICE));
        assert!(!faction::kinds_hostile(ARMY, HAZMAT));
        assert!(faction::kinds_hostile(HUMAN, ZOMBIE));
        assert!(faction::kinds_hostile(HUMAN, CULTIST));
        assert!(faction::kinds_hostile(ARMY, ZOMBIE));
        assert!(faction::kinds_hostile(ARMY, CULTIST));
        assert!(faction::kinds_hostile(ARMY, ALIEN));
        assert!(faction::kinds_hostile(ARMY, ROBOT));
        assert!(faction::kinds_hostile(ZOMBIE, ALIEN));
        assert!(faction::kinds_hostile(ALIEN, ROBOT));
        assert!(faction::kinds_hostile(ROBOT, CULTIST));
        assert!(faction::kinds_hostile(TENTACLE, MYCELIUM));
        assert!(faction::kinds_hostile(MIMES, PIGEONS));
        // Stealth / disguise helpers
        assert_eq!(faction::effective_faction(CULTIST, 1, 0), faction::CIVILIAN);
        assert_eq!(faction::effective_faction(CULTIST, 1, 5), faction::CULT);
        assert_eq!(faction::effective_faction(CULTIST, 0, 0), faction::CULT);
        assert!(!faction::is_hostile_perceived(faction::ARMY, CULTIST, 1, 0, false));
        assert!(faction::is_hostile_perceived(faction::ARMY, CULTIST, 1, 0, true));
        assert!(!faction::is_hostile_perceived(faction::ARMY, CULTIST, 20, 0, true));
        assert!(faction::is_hostile_perceived(faction::ZOMBIE, CULTIST, 20, 0, false));
    }
}
