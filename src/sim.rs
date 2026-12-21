//! The simulation: one hydrated ("live") city of SoA agents, aggregated buckets for every
//! other city, and the macro graph between them. Deterministic fixed timestep.

use crate::agents::{faction, flag, state, variant, Agents, ALIEN, ARMY, BLOB, CULTIST, HAZMAT, HUMAN, INFECTED, MIMES, MYCELIUM, NO_AGENT, PIGEONS, POOL, RIOT_POLICE, ROBOT, ROGUE_TRAFFIC, SCAVENGER, TENTACLE, TOURIST_BUS, WILDLIFE, ZOMBIE};
use crate::buildings::{Door, Kind};
use std::collections::HashMap;
use crate::flow::{DirtyTracker, FlowField, DIR_VEC, NONE, UNREACHED};
use crate::grid::Grid;
use crate::lod::{Buckets, DormantParams};
use crate::macro_graph::MacroGraph;
use crate::rng::Rng;
use crate::world::{default_tile_flags, tile, tile_flag, walkable, World, DISTRICT, TILE};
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
/// Maximum fixed-size segment count per Tentacle chain.
pub const TENTACLE_SEGS: usize = 6;
/// Update interval for coarse mycelium spreading and corpse reanimation (1s at 30 Hz).
pub const MYCELIUM_EVERY: u64 = 30;
/// Cap on tracked biological corpses awaiting potential mycelium reanimation.
pub const MAX_CORPSES: usize = 256;
/// Update interval for active fire/quarantine hazards and coarse wildlife scent (0.5s at 30 Hz).
pub const HAZARD_EVERY: u64 = 15;
pub const SCENT_EVERY: u64 = 15;
/// Caps on active fires, temporary quarantine barriers, and mime boxes.
pub const MAX_FIRES: usize = 256;
pub const MAX_QUARANTINES: usize = 256;
pub const MAX_MIME_BOXES: usize = 256;
/// Flow-field node visits per field per tick.
pub const FIELD_BUDGET: usize = 32_000;
/// Healthy humans only run the local zombie query when the threat field says a zombie
/// was within this many tiles at its last rebuild (it's at most ~16 ticks stale).
pub const THREAT_GATE: u16 = 8;
/// Zombies only run the local human query when the hunt field says a healthy human was
/// within this many tiles (the field is up to ~30 ticks stale, hence the margin).
pub const HUNT_GATE: u16 = 10;
/// The rally field expands this far (tiles) from holdout interiors.
pub const RALLY_CAP: u16 = 200;
/// Contacts considered per agent per tick in separation, and agents examined per sense
/// query. Bounds the cost inside packed holdouts and hordes.
pub const SEP_CONTACTS: u32 = 8;
/// Positional separation: contact distance (units), passes for on-screen districts
/// (off-screen agents get one pass on their LOD tick), tangential slide share, the most a
/// pass may move an agent, and the relaxation factor of the Jacobi step.
pub const SEP_DIST: f32 = 3.0;
pub const SEP_PASSES: usize = 2;
pub const SEP_SLIDE: f32 = 0.25;
pub const SEP_MAX: f32 = 1.0;
pub const SEP_RELAX: f32 = 0.8;
/// Crush slowdown: walking speed falls linearly from full at COMFORT agents in a 12×12-unit
/// grid cell (about half the sprites that fit shoulder to shoulder) to CRUSH_MIN_SPEED at
/// CRUSH agents. The denser of the current and the destination cell counts, so crowds
/// compress and creep rather than piling through each other.
pub const COMFORT: usize = 8;
pub const CRUSH: usize = 28;
pub const CRUSH_MIN_SPEED: f32 = 0.15;
/// Flow-field chunk size (tiles) for dirty tracking, and the share of chunks above which a
/// full time-sliced rebuild beats a regional one (regional rebuilds run inside one tick,
/// so this also bounds their cost).
pub const FIELD_CHUNK: usize = 32;
pub const REGION_MAX: f32 = 0.10;
/// Field caps (tiles).
pub const HUNT_CAP: u16 = 96;
pub const THREAT_CAP: u16 = 12;
pub const SHELTER_CAP: u16 = 32;
/// The evacuation field is rebuilt at most this often (ticks) after tile changes.
pub const EVAC_REBUILD_EVERY: u64 = 150;
/// Penetration (units) below which an on-screen contact counts as resolved.
pub const SEP_RESOLVED: f32 = 0.6;
/// Danger grid cell size (units), update interval (ticks) and per-update decay. Deposits
/// scale with the interval so the steady state doesn't depend on it.
pub const DANGER_CELL: f32 = 16.0;
pub const DANGER_EVERY: u64 = 4;
pub const DANGER_DECAY: f32 = 0.81;
pub const SENSE_BUDGET: u32 = 96;
/// Agents heading for a gate are stopped for inspection within this many tiles of it.
pub const CHECK_ZONE: u16 = 8;

/// Per-faction spawn toggles and relative weights so the same binary can run
/// pure outbreak, 5-way war, or full 17-faction chaos.
/// Default per-faction live population caps (0 = uncapped, bounded only by `POOL`).
pub const DEFAULT_FACTION_CAPS: [usize; faction::COUNT] = [
    60_000, // CIVILIAN
    60_000, // ZOMBIE
    2_500,  // CULT
    2_000,  // ALIEN
    2_000,  // ROBOT
    2_500,  // ARMY
    256,    // TENTACLE
    32,     // BLOB
    1_000,  // HAZMAT
    1_500,  // SCAVENGER
    1_500,  // RIOT_POLICE
    2_000,  // WILDLIFE
    512,    // ROGUE_TRAFFIC
    2_000,  // PIGEONS
    64,     // TOURIST_BUS
    512,    // MIMES
    2_500,  // MYCELIUM
];

#[derive(Clone, Copy, Debug)]
pub struct FactionConfig {
    pub enabled: [bool; faction::COUNT],
    pub weights: [f32; faction::COUNT],
    /// Per-faction live population budget (0 = uncapped, bounded only by `POOL`).
    pub caps: [usize; faction::COUNT],
}

impl FactionConfig {
    /// Only Civilians and Zombies enabled.
    pub fn pure_outbreak() -> Self {
        let mut enabled = [false; faction::COUNT];
        enabled[faction::CIVILIAN as usize] = true;
        enabled[faction::ZOMBIE as usize] = true;
        Self { enabled, weights: [1.0; faction::COUNT], caps: DEFAULT_FACTION_CAPS }
    }

    /// Classic 5-way war: Civilians, Zombies, Cult, Alien, Robot, Army.
    pub fn five_way_war() -> Self {
        let mut cfg = Self::pure_outbreak();
        for f in [faction::CULT, faction::ALIEN, faction::ROBOT, faction::ARMY] {
            cfg.enabled[f as usize] = true;
        }
        cfg
    }

    /// All 17 factions enabled at weight 1.0.
    pub fn full_chaos() -> Self {
        Self { enabled: [true; faction::COUNT], weights: [1.0; faction::COUNT], caps: DEFAULT_FACTION_CAPS }
    }

    /// Resolve preset name: `"outbreak"|"pure"`, `"5way"|"five"`, `"chaos"|"17"|"full"`.
    pub fn from_preset_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "outbreak" | "pure" | "pure-outbreak" | "pure_outbreak" => Some(Self::pure_outbreak()),
            "5way" | "5-way" | "five" | "five-way" | "five_way" | "war" => Some(Self::five_way_war()),
            "chaos" | "17" | "17way" | "full" | "full-chaos" | "full_chaos" | "all" => Some(Self::full_chaos()),
            _ => None,
        }
    }

    /// Case-insensitive lookup of a faction ID by name or common alias.
    pub fn faction_id_by_name(name: &str) -> Option<u8> {
        let low = name.trim().to_ascii_lowercase();
        for (i, &n) in faction::NAMES.iter().enumerate() {
            if n.to_ascii_lowercase() == low {
                return Some(i as u8);
            }
        }
        match low.as_str() {
            "civ" | "civilians" | "human" | "humans" => Some(faction::CIVILIAN),
            "zombies" | "z" => Some(faction::ZOMBIE),
            "cultist" | "cultists" | "cults" => Some(faction::CULT),
            "aliens" => Some(faction::ALIEN),
            "robots" | "bots" => Some(faction::ROBOT),
            "military" => Some(faction::ARMY),
            "tentacles" => Some(faction::TENTACLE),
            "blobs" => Some(faction::BLOB),
            "fire" | "firecrew" => Some(faction::HAZMAT),
            "scav" | "scavs" | "scavengers" => Some(faction::SCAVENGER),
            "riot" | "police" | "riotpolice" => Some(faction::RIOT_POLICE),
            "dogs" | "rats" | "wild" => Some(faction::WILDLIFE),
            "rogue" | "cars" | "traffic" | "rogue_cars" | "roguetraffic" => Some(faction::ROGUE_TRAFFIC),
            "pigeon" | "birds" => Some(faction::PIGEONS),
            "bus" | "tourist" | "touristbus" => Some(faction::TOURIST_BUS),
            "mime" | "clown" | "clowns" => Some(faction::MIMES),
            "myc" | "spore" | "spores" | "fungus" => Some(faction::MYCELIUM),
            _ => None,
        }
    }

    #[inline]
    pub fn is_enabled(&self, f: u8) -> bool {
        (f as usize) < faction::COUNT && self.enabled[f as usize]
    }

    #[inline]
    pub fn set_enabled(&mut self, f: u8, on: bool) {
        if (f as usize) < faction::COUNT {
            self.enabled[f as usize] = on;
        }
    }

    #[inline]
    pub fn set_weight(&mut self, f: u8, w: f32) {
        if (f as usize) < faction::COUNT {
            self.weights[f as usize] = w.max(0.0);
        }
    }

    /// Set the live population cap for faction `f` (`0` = uncapped).
    #[inline]
    pub fn set_cap(&mut self, f: u8, cap: usize) {
        if (f as usize) < faction::COUNT {
            self.caps[f as usize] = cap;
        }
    }

    /// Configured live population cap for faction `f` (`0` = uncapped).
    #[inline]
    pub fn cap(&self, f: u8) -> usize {
        if (f as usize) < faction::COUNT {
            self.caps[f as usize]
        } else {
            0
        }
    }

    /// Scale a base spawn count by faction toggle and weight.
    #[inline]
    pub fn scaled_count(&self, f: u8, base: usize) -> usize {
        if !self.is_enabled(f) || base == 0 { return 0; }
        let w = self.weights[f as usize];
        if w <= 0.0 { return 0; }
        ((base as f32) * w).round().max(1.0) as usize
    }

    /// True if any faction beyond Civilian and Zombie is enabled.
    pub fn any_extra_enabled(&self) -> bool {
        (2..faction::COUNT).any(|i| self.enabled[i])
    }

    /// Short human-readable label for the current toggle set.
    pub fn preset_label(&self) -> &'static str {
        let count = self.enabled.iter().filter(|&&b| b).count();
        if count <= 2 { "OUTBREAK" }
        else if count == faction::COUNT { "17-CHAOS" }
        else if count == 6 && self.enabled[faction::CULT as usize] && self.enabled[faction::ALIEN as usize]
            && self.enabled[faction::ROBOT as usize] && self.enabled[faction::ARMY as usize] { "5-WAY" }
        else { "CUSTOM" }
    }
}

impl Default for FactionConfig {
    /// Matches the Phase 0–3 default starter set so existing determinism tests stay unchanged.
    fn default() -> Self {
        let mut cfg = Self::five_way_war();
        for f in [faction::TENTACLE, faction::BLOB, faction::MYCELIUM] {
            cfg.enabled[f as usize] = true;
        }
        cfg
    }
}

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
    /// Share of new zombies that are Brutes, and how many hits a Brute takes.
    pub brute_frac: f32,
    pub brute_hp: u8,
    /// Per-tick odds, while ALERT, of heading for a holdout / of an armed human taking charge.
    pub rally_chance: f32,
    pub lead_chance: f32,
    /// Holdouts further than this (tiles of walking) are ignored.
    pub rally_reach: u16,
    /// Odds that a new holder goes to barricade an open door.
    pub fortify_chance: f32,
    pub squad_size: u8,
    /// Hit points of a fortified door / a street barricade, and damage per tick.
    pub fort_hp: i32,
    pub barricade_hp: i32,
    pub bash_damage: i32,
    pub siege_damage: i32,
    /// Hammering and bashing noise radius.
    pub hammer_noise: f32,
    /// Odds a bitten human hides it.
    pub conceal_chance: f32,
    /// Odds a checkpoint spots an infected who hides it / who doesn't.
    pub detect_concealed: f32,
    pub detect_visible: f32,
    pub inspect_ticks: u8,
    pub guards_per_gate: u32,
    pub guard_ammo: u8,
    /// Length of a full day/night cycle in ticks (7200 = 4 minutes at 1x).
    pub day_ticks: u64,
    /// Extra zombie speed at full night (0.25 = +25%).
    pub night_zombie_boost: f32,
    /// Extra noise reach at full night.
    pub night_noise_boost: f32,
    /// Danger grid: steering strength (0 disables steering and fear contagion), the level
    /// below which it's ignored, the level at full steering strength, the level at which
    /// calm civilians turn ALERT, and the panic level above which caution gives way.
    pub danger_weight: f32,
    pub danger_min: f32,
    pub danger_ref: f32,
    pub danger_alert: f32,
    pub danger_panic: f32,
    /// Agents in one grid cell above which a crowd stops picking its way around danger.
    pub dense_override: usize,
    /// Crush slowdown on/off.
    pub crush: bool,
    /// Regional (dirty-chunk) rebuilds for the hunt and threat fields; off = always full.
    pub regional_fields: bool,
    /// Share of new zombies that are Sprinters (fast chasers).
    pub sprinter_frac: f32,
    pub sprinter_speed_mult: f32,
    /// Dynamic weather cycling settings.
    pub weather_enabled: bool,
    pub weather_min_ticks: u64,
    pub weather_span_ticks: u64,
    pub rain_noise_mult: f32,
    pub rain_speed_mult: f32,
    pub fog_sense_mult: f32,
    /// Supply drops (0 interval = manual only) and sandbox god-tool parameters.
    pub supply_drop_interval: u64,
    pub supply_charges: u8,
    pub supply_ttl: u16,
    pub supply_radius: f32,
    pub supply_noise: f32,
    pub airstrike_radius: f32,
    pub airstrike_noise: f32,
    /// Cults (hybrid bounded GOAP + FSM) tuning knobs.
    pub cult_speed: f32,
    pub cult_replan_ticks: u16,
    pub cult_convert_range: f32,
    pub cult_convert_ticks: u16,
    pub cult_shrine_threshold: usize,
    pub max_shrines: usize,
    /// Congregation cap: the cult stops converting at `cult_base_cap + cult_cap_per_shrine ×
    /// shrines` live cultists, so it grows by raising shrines instead of snowballing.
    pub cult_base_cap: usize,
    pub cult_cap_per_shrine: usize,
    /// Aliens (Xenomorph-style capture + Hives) tuning knobs.
    pub alien_speed: f32,
    pub alien_carry_speed: f32,
    pub alien_capture_range: f32,
    pub alien_gestation_ticks: u16,
    pub alien_hive_threshold: usize,
    pub max_hives: usize,
    /// Robots (scenery harvesting + Factories) tuning knobs.
    pub robot_speed: f32,
    pub robot_harvest_ticks: u16,
    pub robot_harvest_yield: u8,
    pub robot_carry_cap: u8,
    pub robot_factory_cost: u8,
    pub robot_build_cost: u16,
    pub robot_build_ticks: u16,
    pub robot_shoot_range: f32,
    pub max_factories: usize,
    /// Same-city starter bases (Army, Cult, Alien, Robot).
    pub seed_same_city_bases: bool,
    /// Cultist stealth / blend-in grace / crowd-shielding.
    pub cult_blend_grace_ticks: u16,
    pub cult_exposure_ticks: u16,
    pub cult_detect_range: f32,
    /// Army infantry & vehicle chassis tuning knobs.
    pub army_speed: f32,
    pub army_shoot_range: f32,
    pub army_ammo: u8,
    pub vehicle_speed: f32,
    pub vehicle_shoot_range: f32,
    pub vehicle_ammo: u8,
    pub vehicle_hp: u16,
    pub max_outposts: usize,
    /// Tentacles (sewer/crack-anchored multi-segment chain FSM).
    pub tentacle_reach: f32,
    pub tentacle_sense_range: f32,
    pub tentacle_grapple_range: f32,
    pub tentacle_vibration_thresh: f32,
    pub tentacle_sense_ticks: u8,
    pub tentacle_erupt_ticks: u8,
    pub tentacle_sweep_ticks: u8,
    pub tentacle_cooldown: u16,
    pub tentacle_hp: u8,
    /// Blob Monster (large-entity chassis FSM).
    pub blob_speed: f32,
    pub blob_init_mass: f32,
    pub blob_mass_per_kill: f32,
    pub blob_split_mass: f32,
    pub blob_engulf_ticks: u8,
    pub blob_digest_ticks: u8,
    pub max_blobs: usize,
    /// Mycelium / Spore-Walkers (coarse-grid spreading fungus & corpse reanimation).
    pub mycelium_slow_mult: f32,
    pub mycelium_panic_deposit: f32,
    pub mycelium_spread_thresh: f32,
    pub max_mycelium_tiles: usize,
    pub corpse_ttl: u16,
    pub spore_speed: f32,
    pub spore_hp: u8,
    pub spore_attack_range: f32,
    /// Configurable per-faction hostility matrix (defaults to `faction::HOSTILITY_MASK`).
    pub hostility: [u32; faction::COUNT],
    /// Hazmat / Fire Crew (GOAP + FSM: rescue vs. containment).
    pub hazmat_speed: f32,
    pub hazmat_replan_ticks: u16,
    pub hazmat_rescue_weight: f32,
    pub hazmat_contain_weight: f32,
    pub hazmat_sense_fire: f32,
    pub fire_ttl: u16,
    pub quarantine_ttl: u16,
    pub hazmat_hp: u8,
    /// Scavengers (GOAP + FSM: stealth/cover looting, safehouse hoarding).
    pub scav_speed: f32,
    pub scav_flee_speed: f32,
    pub scav_replan_ticks: u16,
    pub scav_loot_ticks: u8,
    pub scav_carry_cap: u8,
    pub max_safehouses: usize,
    pub scav_hp: u8,
    /// Riot Police (FSM: chokepoint hold & crowd-push suppression).
    pub riot_speed: f32,
    pub riot_push_range: f32,
    pub riot_push_force: f32,
    pub riot_panic_suppress: f32,
    pub riot_crush_density: usize,
    pub riot_hp: u8,
    /// Wild Dogs / Rats (FSM: lightweight pack-flankers + coarse scent).
    pub wildlife_speed: f32,
    pub wildlife_flank_speed: f32,
    pub wildlife_flee_speed: f32,
    pub wildlife_scent_thresh: f32,
    pub wildlife_hp: u8,
    /// Per-faction toggles and spawn weights.
    pub factions: FactionConfig,
    /// Sentient Traffic / Rogue Cars (FSM: road-lane bias + panic ramming).
    pub rogue_cruise_speed: f32,
    pub rogue_panic_speed: f32,
    pub rogue_hp: u16,
    pub rogue_panic_danger: f32,
    /// Pigeons (FSM: roof/sky swarms startled by gunfire/explosions).
    pub pigeon_speed: f32,
    pub pigeon_startle_speed: f32,
    pub pigeon_startle_ticks: u8,
    pub pigeon_panic_deposit: f32,
    pub pigeon_hp: u8,
    /// Time-Loop Tourist Bus (GOAP + FSM: routes landmarks & drops tourists).
    pub bus_speed: f32,
    pub bus_hp: u16,
    pub bus_dropoff_ticks: u8,
    pub bus_tourists_per_stop: usize,
    pub bus_replan_ticks: u16,
    /// Clowns / Mime Syndicate (GOAP + FSM: mime boxes & vehicle hijacking).
    pub mime_speed: f32,
    pub mime_box_ttl: u16,
    pub mime_replan_ticks: u16,
    pub mime_hijack_range: f32,
    pub mime_hp: u8,
}

impl Params {
    #[inline]
    pub fn hostile_mask(&self, f: u8) -> u32 {
        self.hostility[f as usize]
    }

    #[inline]
    pub fn is_hostile(&self, a: u8, b: u8) -> bool {
        (self.hostility[a as usize] & (1u32 << b)) != 0
    }

    #[inline]
    pub fn set_hostile(&mut self, a: u8, b: u8, hostile: bool) {
        faction::set_hostile_pair(&mut self.hostility, a, b, hostile);
    }

    /// Toggle pure all-vs-all chaos (true) vs. default faction alliances (false).
    pub fn set_all_vs_all_chaos(&mut self, enabled: bool) {
        self.hostility = if enabled {
            faction::ALL_VS_ALL_MASK
        } else {
            faction::HOSTILITY_MASK
        };
    }

    /// Effective live population cap for faction `f` (never exceeds `POOL`).
    /// For `BLOB`, combines `factions.caps[BLOB]` with `max_blobs` so whichever non-zero limit is smaller wins.
    #[inline]
    pub fn effective_faction_cap(&self, f: u8) -> usize {
        let cap = self.factions.cap(f);
        if f == faction::BLOB {
            match (cap, self.max_blobs) {
                (0, 0) => POOL,
                (0, m) => m.min(POOL),
                (c, 0) => c.min(POOL),
                (c, m) => c.min(m).min(POOL),
            }
        } else if cap == 0 {
            POOL
        } else {
            cap.min(POOL)
        }
    }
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
            brute_frac: 0.03,
            brute_hp: 3,
            rally_chance: 0.012,
            lead_chance: 0.02,
            rally_reach: 160,
            fortify_chance: 0.35,
            squad_size: 6,
            fort_hp: 400,
            barricade_hp: 240,
            bash_damage: 6,
            siege_damage: 1,
            hammer_noise: 45.0,
            conceal_chance: 0.5,
            detect_concealed: 0.6,
            detect_visible: 0.95,
            inspect_ticks: 45,
            guards_per_gate: 4,
            guard_ammo: 20,
            day_ticks: 7200,
            night_zombie_boost: 0.25,
            night_noise_boost: 0.5,
            danger_weight: 1.0,
            danger_min: 0.05,
            danger_ref: 2.0,
            danger_alert: 6.0,
            danger_panic: 25.0,
            dense_override: 24,
            crush: true,
            regional_fields: true,
            sprinter_frac: 0.05,
            sprinter_speed_mult: 1.35,
            weather_enabled: true,
            weather_min_ticks: 2700,
            weather_span_ticks: 2700,
            rain_noise_mult: 0.65,
            rain_speed_mult: 0.92,
            fog_sense_mult: 0.65,
            supply_drop_interval: 0,
            supply_charges: 12,
            supply_ttl: 3600,
            supply_radius: 18.0,
            supply_noise: 120.0,
            airstrike_radius: 28.0,
            airstrike_noise: 220.0,
            cult_speed: 0.50,
            cult_replan_ticks: 45,
            cult_convert_range: 6.0,
            cult_convert_ticks: 60,
            cult_shrine_threshold: 4,
            max_shrines: 8,
            cult_base_cap: 50,
            cult_cap_per_shrine: 40,
            alien_speed: 0.86,
            alien_carry_speed: 0.58,
            alien_capture_range: 4.5,
            alien_gestation_ticks: 180,
            alien_hive_threshold: 3,
            max_hives: 8,
            robot_speed: 0.48,
            robot_harvest_ticks: 30,
            robot_harvest_yield: 4,
            robot_carry_cap: 12,
            robot_factory_cost: 8,
            robot_build_cost: 12,
            robot_build_ticks: 120,
            robot_shoot_range: 18.0,
            max_factories: 8,
            seed_same_city_bases: true,
            cult_blend_grace_ticks: 90,
            cult_exposure_ticks: 45,
            cult_detect_range: 4.5,
            army_speed: 0.22,
            army_shoot_range: 13.0,
            army_ammo: 16,
            vehicle_speed: 0.34,
            vehicle_shoot_range: 16.5,
            vehicle_ammo: 40,
            vehicle_hp: 18,
            max_outposts: 4,
            tentacle_reach: 18.0,
            tentacle_sense_range: 16.0,
            tentacle_grapple_range: 4.5,
            tentacle_vibration_thresh: 1.2,
            tentacle_sense_ticks: 20,
            tentacle_erupt_ticks: 12,
            tentacle_sweep_ticks: 75,
            tentacle_cooldown: 90,
            tentacle_hp: 6,
            blob_speed: 0.20,
            blob_init_mass: 4.0,
            blob_mass_per_kill: 1.5,
            blob_split_mass: 10.0,
            blob_engulf_ticks: 15,
            blob_digest_ticks: 30,
            max_blobs: 32,
            mycelium_slow_mult: 0.55,
            mycelium_panic_deposit: 1.2,
            mycelium_spread_thresh: 0.22,
            max_mycelium_tiles: 2400,
            corpse_ttl: 600,
            spore_speed: 0.24,
            spore_hp: 2,
            spore_attack_range: 4.5,
            hostility: faction::HOSTILITY_MASK,
            hazmat_speed: 0.42,
            hazmat_replan_ticks: 30,
            hazmat_rescue_weight: 1.4,
            hazmat_contain_weight: 1.2,
            hazmat_sense_fire: 72.0,
            fire_ttl: 900,
            quarantine_ttl: 900,
            hazmat_hp: 4,
            scav_speed: 0.48,
            scav_flee_speed: 0.78,
            scav_replan_ticks: 30,
            scav_loot_ticks: 36,
            scav_carry_cap: 6,
            max_safehouses: 8,
            scav_hp: 3,
            riot_speed: 0.34,
            riot_push_range: 8.5,
            riot_push_force: 2.2,
            riot_panic_suppress: 2.5,
            riot_crush_density: 16,
            riot_hp: 5,
            wildlife_speed: 0.62,
            wildlife_flank_speed: 0.76,
            wildlife_flee_speed: 0.85,
            wildlife_scent_thresh: 0.08,
            wildlife_hp: 2,
            factions: FactionConfig::default(),
            rogue_cruise_speed: 0.28,
            rogue_panic_speed: 0.48,
            rogue_hp: 12,
            rogue_panic_danger: 2.5,
            pigeon_speed: 0.45,
            pigeon_startle_speed: 0.92,
            pigeon_startle_ticks: 60,
            pigeon_panic_deposit: 2.8,
            pigeon_hp: 1,
            bus_speed: 0.30,
            bus_hp: 26,
            bus_dropoff_ticks: 36,
            bus_tourists_per_stop: 2,
            bus_replan_ticks: 30,
            mime_speed: 0.46,
            mime_box_ttl: 450,
            mime_replan_ticks: 30,
            mime_hijack_range: 6.5,
            mime_hp: 3,
        }
    }
}

/// A holdout building in the live city.
pub struct Holdout {
    /// Building id (world index + 1).
    pub bld: u16,
    pub kind: Kind,
    pub doors: Vec<Door>,
    pub fortified: Vec<bool>,
    pub holders: u32,
    pub breached: bool,
    /// Building rect in world tiles (x, y, w, h).
    pub rect: (i32, i32, i32, i32),
    /// Holders it takes before the doors close to newcomers.
    pub capacity: u32,
    /// Its interior tiles (rally-field sources while it has room).
    sources: Vec<u32>,
    /// Per door: a small flow field over the building leading to that doorway,
    /// built the first time a fortifier needs it.
    paths: Vec<Option<FlowField>>,
}

/// A manned checkpoint just inside a gate.
pub struct Checkpoint {
    pub name: String,
    /// Gate centre and the guards' post (world units).
    pub gate: (f32, f32),
    pub post: (f32, f32),
    pub guards: u32,
    pub inspected: u32,
    pub caught: u32,
}

/// Alien Hive / egg site that incubates captured hosts into new Aliens.
#[derive(Clone, Copy, Debug)]
pub struct Hive {
    pub tx: i32,
    pub ty: i32,
    pub x: f32,
    pub y: f32,
    pub hosts: u16,
    pub gestation: u16,
}

/// Robot Factory that consumes harvested materials to manufacture new Robots.
#[derive(Clone, Copy, Debug)]
pub struct Factory {
    pub tx: i32,
    pub ty: i32,
    pub x: f32,
    pub y: f32,
    pub materials: u16,
    pub progress: u16,
}

/// Cult Shrine that anchors a congregation and speeds up nearby conversions.
#[derive(Clone, Copy, Debug)]
pub struct Shrine {
    pub tx: i32,
    pub ty: i32,
    pub x: f32,
    pub y: f32,
}

/// Army Outpost / motor-pool pad that repairs and resupplies Army units and vehicles.
#[derive(Clone, Copy, Debug)]
pub struct Outpost {
    pub tx: i32,
    pub ty: i32,
    pub x: f32,
    pub y: f32,
    pub vehicles: u8,
}

/// Maximum passenger index slots on a reusable [`Chassis`].
pub const MAX_PASSENGERS: usize = 6;

/// Shared large-entity chassis state (multi-cell footprint, radius/mass, turn inertia,
/// momentum, road vs. off-road speed, ramming/crush, cargo/passenger slots, scaled sprite, HP).
#[derive(Clone, Copy, Debug)]
pub struct Chassis {
    pub hp: u16,
    pub max_hp: u16,
    pub radius: f32,
    pub half_extent: f32,
    pub mass: f32,
    pub turn_rate: f32,
    pub speed: f32,
    pub accel: f32,
    pub road_speed: f32,
    pub offroad_speed: f32,
    pub max_speed: f32,
    pub cargo: u8,
    pub max_cargo: u8,
    pub passengers: [u32; MAX_PASSENGERS],
    pub ram_cool: u8,
    pub outpost: u16,
    pub sprite_scale: f32,
    pub sprite_kind: usize,
    pub alive: bool,
}

impl Chassis {
    /// Board an agent index into the first open passenger slot.
    #[inline]
    pub fn board(&mut self, agent_idx: u32) -> bool {
        for slot in &mut self.passengers {
            if *slot == NO_AGENT {
                *slot = agent_idx;
                return true;
            }
        }
        false
    }

    /// Disembark the last occupied passenger slot.
    #[inline]
    pub fn disembark(&mut self) -> Option<u32> {
        for slot in self.passengers.iter_mut().rev() {
            if *slot != NO_AGENT {
                let idx = *slot;
                *slot = NO_AGENT;
                return Some(idx);
            }
        }
        None
    }

    #[inline]
    pub fn passenger_count(&self) -> usize {
        self.passengers.iter().filter(|&&p| p != NO_AGENT).count()
    }

    /// Keep passenger agent indices valid across SoA compaction.
    #[inline]
    pub fn remap_passengers(&mut self, remap: &[u32]) {
        for slot in &mut self.passengers {
            if *slot != NO_AGENT {
                *slot = remap.get(*slot as usize).copied().unwrap_or(NO_AGENT);
            }
        }
    }
}

/// Fixed-size multi-segment Tentacle chain anchored in a sewer manhole or street crack.
/// Zero heap allocations per chain.
#[derive(Clone, Copy, Debug)]
pub struct TentacleChain {
    pub anchor_x: f32,
    pub anchor_y: f32,
    pub seg_x: [f32; TENTACLE_SEGS],
    pub seg_y: [f32; TENTACLE_SEGS],
    /// Normalized extension `[0.0, 1.0]` out of the anchor hole.
    pub extend: f32,
    pub sweep_angle: f32,
    pub sweep_dir: f32,
    pub alive: bool,
}

impl TentacleChain {
    pub fn new(anchor_x: f32, anchor_y: f32, angle: f32) -> Self {
        Self {
            anchor_x,
            anchor_y,
            seg_x: [anchor_x; TENTACLE_SEGS],
            seg_y: [anchor_y; TENTACLE_SEGS],
            extend: 0.0,
            sweep_angle: angle,
            sweep_dir: 1.0,
            alive: true,
        }
    }

    /// Recompute segment positions along a whip-like curve (or taut line while dragging).
    #[inline]
    pub fn update_chain(&mut self, reach: f32, wave_phase: f32, taut: bool) {
        let len = (reach * self.extend).max(0.0);
        let (ca, sa) = (self.sweep_angle.cos(), self.sweep_angle.sin());
        let (px, py) = (-sa, ca);
        for k in 0..TENTACLE_SEGS {
            let t = (k + 1) as f32 / TENTACLE_SEGS as f32;
            let amp = if taut { 0.0 } else { (wave_phase + t * 2.6).sin() * 2.5 * t * self.extend };
            self.seg_x[k] = self.anchor_x + ca * len * t + px * amp;
            self.seg_y[k] = self.anchor_y + sa * len * t + py * amp;
        }
    }

    #[inline]
    pub fn tip(&self) -> (f32, f32) {
        (self.seg_x[TENTACLE_SEGS - 1], self.seg_y[TENTACLE_SEGS - 1])
    }
}

/// Recently deceased biological agent awaiting potential mycelium reanimation.
#[derive(Clone, Copy, Debug)]
pub struct Corpse {
    pub x: f32,
    pub y: f32,
    pub ttl: u16,
}

/// Active fire tile burning in the live city.
#[derive(Clone, Copy, Debug)]
pub struct FireCell {
    pub li: u32,
    pub ttl: u16,
    pub prev_tile: u8,
}

/// Temporary Hazmat quarantine barrier placed on a chokepoint/road tile.
#[derive(Clone, Copy, Debug)]
pub struct QuarantineCell {
    pub li: u32,
    pub ttl: u16,
    pub prev_tile: u8,
}

/// Temporary Mime invisible-wall box placed in a panic zone.
#[derive(Clone, Copy, Debug)]
pub struct MimeBoxCell {
    pub li: u32,
    pub ttl: u16,
    pub prev_tile: u8,
}

/// Scavenger safehouse where loot is hoarded.
#[derive(Clone, Copy, Debug)]
pub struct Safehouse {
    pub tx: i32,
    pub ty: i32,
    pub x: f32,
    pub y: f32,
    pub stash: u16,
}

#[inline]
fn blob_chassis_from_mass(mass: f32, speed: f32) -> Chassis {
    let radius = (2.0 + mass * 0.25).clamp(2.2, 6.0);
    let half_extent = (radius * 0.7).clamp(1.5, 4.0);
    let sprite_scale = (0.75 + mass * 0.12).clamp(0.8, 2.4);
    let hp = (mass * 3.0).round().clamp(4.0, 200.0) as u16;
    let max_hp = (mass * 4.0).round().clamp(6.0, 250.0) as u16;
    Chassis {
        hp,
        max_hp,
        radius,
        half_extent,
        mass,
        turn_rate: 0.22,
        speed: 0.0,
        accel: 0.04,
        road_speed: speed,
        offroad_speed: speed,
        max_speed: speed,
        cargo: 0,
        max_cargo: 20,
        passengers: [NO_AGENT; MAX_PASSENGERS],
        ram_cool: 0,
        outpost: 0,
        sprite_scale,
        sprite_kind: crate::sprites::KIND_BLOB,
        alive: true,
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
    /// The same, per spatial-grid cell: one lookup through the grid index instead of
    /// computing every agent's district each tick.
    pub cell_full: Vec<bool>,
    /// The city's tiles, local copy: fortified doors and smashed barricades change it,
    /// and it is written back to the world on dehydrate.
    pub tiles: Vec<u8>,
    /// Per-tile flags (destructible, harvestable, road, protected, structure).
    pub tile_flags: Vec<u8>,
    /// Building id per local tile (world index + 1, 0 = none).
    pub bld: Vec<u16>,
    pub holdouts: Vec<Holdout>,
    pub holdout_of: HashMap<u16, usize>,
    /// Rally field: descend toward the nearest reachable holdout interior.
    pub rally: FlowField,
    pub(crate) rally_sources: Vec<u32>,
    pub rally_dirty: bool,
    /// Damaged barricades / fortified doors: local tile → (hit points left, tile underneath).
    pub damage: HashMap<u32, (i32, u8)>,
    /// One per gate, same order as the city's gates.
    pub checkpoints: Vec<Checkpoint>,
    /// Shelter field: descend toward the nearest indoor floor (used at night).
    pub shelter: FlowField,
    /// Dirty-region tracking for the capped dynamic fields, and flags for the fields that
    /// only change with tiles (barricaded doors, smashed barricades).
    pub hunt_dirty: DirtyTracker,
    pub threat_dirty: DirtyTracker,
    pub shelter_dirty: DirtyTracker,
    pub shelter_stale: bool,
    pub evac_stale: bool,
    evac_sources: Vec<u32>,
    /// Coarse danger grid (DANGER_CELL units per cell), double-buffered: zombies and
    /// panicking civilians deposit, it decays and diffuses, civilians read the gradient.
    pub danger: Vec<f32>,
    danger_b: Vec<f32>,
    /// 1 where any cell in the 3×3 around it is above `danger_min`: lets calm areas skip
    /// the bilinear samples entirely.
    pub(crate) danger_mask: Vec<u8>,
    pub dw: usize,
    /// Faction structures in the live city.
    pub hives: Vec<Hive>,
    pub factories: Vec<Factory>,
    pub shrines: Vec<Shrine>,
    pub outposts: Vec<Outpost>,
    /// Shared large-entity chassis slots indexed by `Agents::chassis`.
    pub chassis: Vec<Chassis>,
    /// Fixed-size multi-segment Tentacle chains anchored in sewer manholes/cracks.
    pub tentacles: Vec<TentacleChain>,
    /// Coarse mycelium fungal density grid (same `dw × dw` layout as `danger`).
    pub mycelium_coarse: Vec<f32>,
    mycelium_coarse_b: Vec<f32>,
    /// Count of world tiles currently converted to `tile::MYCELIUM`.
    pub mycelium_tiles: usize,
    /// Biological corpses eligible for mycelium reanimation and wildlife scavenging.
    pub corpses: Vec<Corpse>,
    /// Active fire tiles and temporary Hazmat quarantine barriers.
    pub fires: Vec<FireCell>,
    pub quarantines: Vec<QuarantineCell>,
    /// Scavenger safehouses holding hoarded loot.
    pub safehouses: Vec<Safehouse>,
    /// Coarse scent grid (same `dw × dw` layout as `danger`) for wildlife pack scavenging.
    pub scent: Vec<f32>,
    scent_b: Vec<f32>,
    /// Count of crowd-crush injury/death events triggered by Riot Police pushes.
    pub riot_crush_events: u64,
    /// Temporary Mime invisible-wall blockers.
    pub mime_boxes: Vec<MimeBoxCell>,
    /// Landmark POI coordinates (world units) for the Time-Loop Tourist Bus.
    pub landmarks: Vec<(f32, f32)>,
    /// Count of oblivious tourist drop-offs and Mime vehicle hijacks.
    pub tourist_dropoffs: u64,
    pub mime_hijacks: u64,
}

impl Live {
    fn new(world: &World, ci: usize) -> Live {
        let c = &world.cities[ci];
        let s = c.s as usize;
        let mut walk = vec![0u8; s * s];
        let mut tiles = vec![0u8; s * s];
        let mut tile_flags = vec![0u8; s * s];
        let mut bld = vec![0u16; s * s];
        for ly in 0..s {
            for lx in 0..s {
                let (tx, ty) = (c.x + lx as i32, c.y + ly as i32);
                let t = world.tile(tx, ty);
                let li = ly * s + lx;
                tiles[li] = t;
                tile_flags[li] = world.tile_flag(tx, ty);
                walk[li] = walkable(t) as u8;
                bld[li] = world.bld[(ty * world.w + tx) as usize];
            }
        }
        let mut holdouts = Vec::new();
        let mut holdout_of = HashMap::new();
        let mut rally_sources = Vec::new();
        for (bi, b) in world.buildings.iter().enumerate() {
            if b.city != ci || !b.kind.holdout() { continue; }
            let id = bi as u16 + 1;
            holdout_of.insert(id, holdouts.len());
            let mut sources = Vec::new();
            for ty in b.y..b.y + b.h {
                for tx in b.x..b.x + b.w {
                    let li = ((ty - c.y) as usize) * s + (tx - c.x) as usize;
                    if walk[li] != 0 { sources.push(li as u32); }
                }
            }
            rally_sources.extend_from_slice(&sources);
            let fortified = b.doors.iter().map(|d| d.tiles.iter().all(|&(tx, ty)| world.tile(tx, ty) == tile::FORT)).collect();
            holdouts.push(Holdout {
                bld: id,
                kind: b.kind,
                doors: b.doors.clone(),
                fortified,
                holders: 0,
                breached: false,
                rect: (b.x, b.y, b.w, b.h),
                paths: vec![None; b.doors.len()],
                capacity: (sources.len() as u32 / 4).max(8),
                sources,
            });
        }
        let mut rally = FlowField::new(s, s);
        rally.build(&walk, rally_sources.iter().copied(), RALLY_CAP, false);
        let indoor: Vec<u32> = (0..s * s)
            .filter(|&li| bld[li] != 0 && matches!(tiles[li], tile::FLOOR | tile::FLOOR_CIVIC))
            .map(|li| li as u32)
            .collect();
        let mut shelter = FlowField::new(s, s);
        shelter.build(&walk, indoor.iter().copied(), SHELTER_CAP, false);
        let shelter_dirty = DirtyTracker::new(s, s, FIELD_CHUNK);
        let (ccx, ccy) = c.center_units();
        let checkpoints = c
            .gates
            .iter()
            .map(|g| {
                let (dx, dy) = (ccx - g.center.0, ccy - g.center.1);
                let (ix, iy, side) = if dx.abs() > dy.abs() {
                    if dx > 0.0 { (1.0, 0.0, "WEST") } else { (-1.0, 0.0, "EAST") }
                } else if dy > 0.0 {
                    (0.0, 1.0, "NORTH")
                } else {
                    (0.0, -1.0, "SOUTH")
                };
                Checkpoint {
                    name: format!("{} {} GATE", c.name, side),
                    gate: g.center,
                    post: (g.center.0 + ix * 5.0 * TILE, g.center.1 + iy * 5.0 * TILE),
                    guards: 0,
                    inspected: 0,
                    caught: 0,
                }
            })
            .collect();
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
        evac.build(&walk, gate_tiles.iter().copied(), UNREACHED - 1, false);
        let mut landmarks = Vec::new();
        for b in &world.buildings {
            if b.city != ci || !b.kind.landmark() { continue; }
            let (bcx, bcy) = b.center_tile();
            let (tx0, ty0) = (bcx as i32, bcy as i32);
            let mut found = None;
            'lm: for r in 0..=16i32 {
                for dy in -r..=r {
                    for dx in -r..=r {
                        if r > 0 && dx.abs() != r && dy.abs() != r { continue; }
                        let (lx, ly) = (tx0 + dx - c.x, ty0 + dy - c.y);
                        if lx < 1 || ly < 1 || lx >= s as i32 - 1 || ly >= s as i32 - 1 { continue; }
                        let li = ly as usize * s + lx as usize;
                        if walk[li] != 0 && (tile_flags[li] & tile_flag::ROAD != 0 || tiles[li] == tile::SIDEWALK) {
                            found = Some(((tx0 + dx) as f32 * TILE + 2.0, (ty0 + dy) as f32 * TILE + 2.0));
                            break 'lm;
                        }
                    }
                }
            }
            if let Some(pt) = found {
                landmarks.push(pt);
            }
        }
        if landmarks.is_empty() {
            landmarks.push(ccx_ccy_fallback(ccx, ccy));
        }
        let units = s as f32 * TILE;
        let dw = (units / DANGER_CELL).ceil() as usize;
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
            cell_full: vec![false; ((units / SENSE).ceil() as usize).pow(2)],
            tiles,
            tile_flags,
            bld,
            holdouts,
            holdout_of,
            rally,
            rally_sources,
            rally_dirty: false,
            damage: HashMap::new(),
            checkpoints,
            shelter,
            hunt_dirty: DirtyTracker::new(s, s, FIELD_CHUNK),
            threat_dirty: DirtyTracker::new(s, s, FIELD_CHUNK),
            shelter_dirty,
            shelter_stale: false,
            evac_stale: false,
            evac_sources: gate_tiles,
            danger: vec![0.0; dw * dw],
            danger_b: vec![0.0; dw * dw],
            danger_mask: vec![0; dw * dw],
            dw,
            hives: Vec::new(),
            factories: Vec::new(),
            shrines: Vec::new(),
            outposts: Vec::new(),
            chassis: Vec::new(),
            tentacles: Vec::new(),
            mycelium_coarse: vec![0.0; dw * dw],
            mycelium_coarse_b: vec![0.0; dw * dw],
            mycelium_tiles: 0,
            corpses: Vec::new(),
            fires: Vec::new(),
            quarantines: Vec::new(),
            safehouses: Vec::new(),
            scent: vec![0.0; dw * dw],
            scent_b: vec![0.0; dw * dw],
            riot_crush_events: 0,
            mime_boxes: Vec::new(),
            landmarks,
            tourist_dropoffs: 0,
            mime_hijacks: 0,
        }
    }

    /// Multi-cell footprint walkability check for large chassis (checks all 4 corners).
    #[inline]
    pub fn chassis_free(&self, x: f32, y: f32, r: f32) -> bool {
        self.free(x - r, y - r)
            && self.free(x + r, y - r)
            && self.free(x - r, y + r)
            && self.free(x + r, y + r)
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
    /// Recompute `cell_full` from `full_rate` (after the view changes).
    pub fn refresh_cell_full(&mut self) {
        let g = &self.grid;
        let du = DISTRICT as f32 * TILE;
        let last = self.dn - 1;
        self.cell_full.resize(g.cw * g.ch, false);
        for cy in 0..g.ch {
            let dy = (((cy as f32 + 0.5) * g.cell / du) as usize).min(last);
            for cx in 0..g.cw {
                let dx = (((cx as f32 + 0.5) * g.cell / du) as usize).min(last);
                self.cell_full[cy * g.cw + cx] = self.full_rate[dy * self.dn + dx];
            }
        }
    }

    /// Mark all flow fields dirty for a changed tile index `li`.
    #[inline]
    pub fn mark_dirty_region(&mut self, li: usize) {
        self.rally_dirty = true;
        self.evac_stale = true;
        self.shelter_stale = true;
        self.hunt_dirty.mark_wall(li, self.s);
        self.threat_dirty.mark_wall(li, self.s);
        self.shelter_dirty.mark_wall(li, self.s);
    }

    /// Change a tile (fortify / smash / harvest) and keep walkability, flags, and flow fields in step.
    pub fn set_tile(&mut self, li: usize, t: u8) {
        self.tiles[li] = t;
        self.walk[li] = walkable(t) as u8;
        self.tile_flags[li] = (self.tile_flags[li] & tile_flag::PROTECTED) | default_tile_flags(t);
        self.mark_dirty_region(li);
    }

    #[inline]
    pub fn is_destructible(&self, li: usize) -> bool {
        let f = self.tile_flags[li];
        (f & tile_flag::DESTRUCTIBLE) != 0 && (f & tile_flag::PROTECTED) == 0
    }

    #[inline]
    pub fn is_harvestable(&self, li: usize) -> bool {
        let f = self.tile_flags[li];
        (f & tile_flag::HARVESTABLE) != 0 && (f & tile_flag::PROTECTED) == 0
    }

    #[inline]
    pub fn destroy_tile(&mut self, li: usize, replacement: u8) -> bool {
        if !self.is_destructible(li) { return false; }
        self.damage.remove(&(li as u32));
        self.set_tile(li, replacement);
        true
    }

    #[inline]
    pub fn harvest_tile(&mut self, li: usize) -> bool {
        if !self.is_harvestable(li) { return false; }
        self.damage.remove(&(li as u32));
        self.set_tile(li, tile::HARVESTED);
        true
    }

    /// Cheap pre-check: could there be any danger around this point?
    #[inline]
    pub fn danger_near(&self, x: f32, y: f32) -> bool {
        let m = self.dw as i32 - 1;
        let cx = (((x - self.ox as f32 * TILE) / DANGER_CELL) as i32).clamp(0, m) as usize;
        let cy = (((y - self.oy as f32 * TILE) / DANGER_CELL) as i32).clamp(0, m) as usize;
        self.danger_mask[cy * self.dw + cx] != 0
    }

    /// Central-difference gradient of the danger grid at the cell containing a point.
    #[inline]
    pub fn danger_grad(&self, x: f32, y: f32) -> (f32, f32) {
        let m = self.dw as i32 - 1;
        let cx = (((x - self.ox as f32 * TILE) / DANGER_CELL) as i32).clamp(0, m);
        let cy = (((y - self.oy as f32 * TILE) / DANGER_CELL) as i32).clamp(0, m);
        let at = |x: i32, y: i32| self.danger[(y.clamp(0, m) as usize) * self.dw + x.clamp(0, m) as usize];
        (at(cx + 1, cy) - at(cx - 1, cy), at(cx, cy + 1) - at(cx, cy - 1))
    }

    /// Bilinear sample of the danger grid at a world point.
    #[inline]
    pub fn danger_at(&self, x: f32, y: f32) -> f32 {
        let fx = (x - self.ox as f32 * TILE) / DANGER_CELL - 0.5;
        let fy = (y - self.oy as f32 * TILE) / DANGER_CELL - 0.5;
        let m = self.dw as i32 - 1;
        let (x0, y0) = (fx.floor() as i32, fy.floor() as i32);
        let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
        let at = |x: i32, y: i32| self.danger[(y.clamp(0, m) as usize) * self.dw + x.clamp(0, m) as usize];
        let top = at(x0, y0) + (at(x0 + 1, y0) - at(x0, y0)) * tx;
        let bot = at(x0, y0 + 1) + (at(x0 + 1, y0 + 1) - at(x0, y0 + 1)) * tx;
        top + (bot - top) * ty
    }

    /// Inside a building, on its floor.
    #[inline]
    pub fn indoor(&self, li: usize) -> bool {
        self.bld[li] != 0 && matches!(self.tiles[li], tile::FLOOR | tile::FLOOR_CIVIC)
    }

    #[inline]
    pub fn holdout_at(&self, li: usize) -> Option<usize> {
        match self.bld[li] { 0 => None, b => self.holdout_of.get(&b).copied() }
    }

    #[inline]
    pub fn local_index(&self, tx: i32, ty: i32) -> Option<usize> {
        let (lx, ly) = (tx - self.ox, ty - self.oy);
        (lx >= 0 && ly >= 0 && (lx as usize) < self.s && (ly as usize) < self.s).then(|| ly as usize * self.s + lx as usize)
    }

    #[inline]
    fn solid(&self, x: f32, y: f32) -> bool {
        let tx = (x * 0.25).floor() as i32 - self.ox;
        let ty = (y * 0.25).floor() as i32 - self.oy;
        let s = self.s as i32;
        tx < 0 || ty < 0 || tx >= s || ty >= s || self.walk[(ty * s + tx) as usize] == 0
    }
    #[inline]
    pub(crate) fn free(&self, x: f32, y: f32) -> bool {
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
        self.spray(rng, x, y, r, decal::BLOOD, decal::BLOOD, 0.0);
    }

    /// Scatter decals around (x, y): each fleck is `alt` with probability `alt_share`, else
    /// `main`. With `alt_share` 0 no extra random numbers are drawn, so blood stays identical.
    fn spray(&mut self, rng: &mut Rng, x: f32, y: f32, r: f32, main: u8, alt: u8, alt_share: f32) {
        let w = self.s * 4;
        let (ux0, uy0) = (self.ox as f32 * TILE, self.oy as f32 * TILE);
        for _ in 0..(r * 3.0) as usize {
            let px = x + (rng.f32() - 0.5) * r;
            let py = y + (rng.f32() - 0.5) * r;
            if self.solid(px, py) { continue; }
            let (lx, ly) = ((px - ux0) as usize, (py - uy0) as usize);
            if lx < w && ly < w {
                self.decals[ly * w + lx] = if alt_share > 0.0 && rng.f32() < alt_share { alt } else { main };
            }
        }
    }

    /// The mark left where an agent of `kind` is killed or hit: robots don't bleed (a dark
    /// oil slick with flecks of scrap metal), aliens and the Blob bleed acid green, everyone
    /// else red. Vehicles (chassis agents) get a bigger wreck in `damage_agent`.
    fn remains(&mut self, rng: &mut Rng, x: f32, y: f32, r: f32, kind: u8) {
        match kind {
            ROBOT => self.spray(rng, x, y, r, decal::OIL, decal::SCRAP, 0.3),
            ALIEN | BLOB => self.spray(rng, x, y, r, decal::ACID, decal::ACID, 0.0),
            _ => self.splat(rng, x, y, r),
        }
    }
}

/// Values in `Live::decals` (0 = clean).
pub mod decal {
    pub const BLOOD: u8 = 1;
    pub const OIL: u8 = 2;
    pub const SCRAP: u8 = 3;
    pub const ACID: u8 = 4;
}

pub struct Tracer { pub x0: f32, pub y0: f32, pub x1: f32, pub y1: f32, pub t: u8 }
pub struct Marker { pub x: f32, pub y: f32, pub t: u16 }

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NoiseKind { Gunshot, Scream, Cry, Bash }

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Weather { Clear, Rain, Fog }

impl Weather {
    pub fn name(self) -> &'static str {
        match self { Weather::Clear => "CLEAR", Weather::Rain => "RAIN", Weather::Fog => "FOG" }
    }
    pub fn next(self) -> Weather {
        match self { Weather::Clear => Weather::Rain, Weather::Rain => Weather::Fog, Weather::Fog => Weather::Clear }
    }
}

/// An air-dropped supply crate that arms and resupplies nearby humans.
#[derive(Clone, Copy, Debug)]
pub struct SupplyDrop {
    pub x: f32,
    pub y: f32,
    pub charges: u8,
    pub ttl: u16,
}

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
    pub danger: f64,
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
    pub noise_count: [u64; 4],
    pending_events: Vec<String>,
    pending_deploys: Vec<(f32, f32, u16)>,
    pending_blob_splits: Vec<(f32, f32, f32)>,
    pending_corpses: Vec<(f32, f32)>,
    pending_tourists: Vec<(f32, f32)>,
    compact_scratch: Vec<u32>,
    compact_remap: Vec<u32>,
    /// Checkpoint guards per city (dormant cities keep the number; the live city has agents).
    pub guards: Vec<f32>,
    /// Separation scratch, reused every tick: work list and per-agent corrections.
    sep_list: Vec<u32>,
    sep_cx: Vec<f32>,
    sep_cy: Vec<f32>,
    pub events: Vec<Event>,
    pub timing: Timing,
    /// Current dynamic weather, ticks remaining before next transition, and manual lock.
    pub weather: Weather,
    pub weather_timer: u64,
    pub weather_locked: bool,
    /// Active air-dropped supply crates and total pickups so far.
    pub supply_drops: Vec<SupplyDrop>,
    pub supply_pickups: u64,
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
fn ccx_ccy_fallback(ccx: f32, ccy: f32) -> (f32, f32) { (ccx, ccy) }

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
            noise_count: [0; 4],
            pending_events: Vec::new(),
            pending_deploys: Vec::new(),
            pending_blob_splits: Vec::new(),
            pending_corpses: Vec::new(),
            pending_tourists: Vec::new(),
            compact_scratch: Vec::new(),
            compact_remap: Vec::with_capacity(POOL),
            guards: Vec::new(),
            sep_list: Vec::with_capacity(POOL),
            sep_cx: Vec::with_capacity(POOL),
            sep_cy: Vec::with_capacity(POOL),
            events: Vec::new(),
            timing: Timing::default(),
            weather: Weather::Clear,
            weather_timer: Params::default().weather_min_ticks,
            weather_locked: false,
            supply_drops: Vec::new(),
            supply_pickups: 0,
            lod_enabled: true,
            alpha: 0.0,
            acc: 0.0,
            scratch: Vec::new(),
            exits: Vec::new(),
            lists: (0..state::COUNT).map(|_| Vec::with_capacity(POOL)).collect(),
        };
        sim.guards = sim.world.cities.iter().map(|c| (c.gates.len() as u32 * sim.params.guards_per_gate) as f32).collect();
        sim.hydrate(0);
        if sim.params.seed_same_city_bases {
            sim.seed_same_city_bases();
        }
        sim
    }

    /// Construct a simulation with explicit faction toggles/weights and optional all-vs-all chaos hostility.
    pub fn new_with_config(seed: u64, factions: FactionConfig, chaos_hostility: bool) -> Sim {
        let mut sim = Sim::new(seed);
        // Clear any default-seeded extra factions/structures if the caller wants a different preset.
        sim.params.factions = factions;
        sim.params.seed_same_city_bases = factions.any_extra_enabled();
        sim.params.set_all_vs_all_chaos(chaos_hostility);
        // Reset live city agents & bases cleanly according to the requested config.
        sim.agents.clear();
        sim.live.hives.clear();
        sim.live.factories.clear();
        sim.live.shrines.clear();
        sim.live.outposts.clear();
        sim.live.chassis.clear();
        sim.live.tentacles.clear();
        sim.live.corpses.clear();
        sim.live.fires.clear();
        sim.live.quarantines.clear();
        sim.live.safehouses.clear();
        sim.live.mime_boxes.clear();
        sim.live.mycelium_tiles = 0;
        sim.live.mycelium_coarse.fill(0.0);
        sim.live.scent.fill(0.0);
        sim.live.danger.fill(0.0);
        sim.live.riot_crush_events = 0;
        sim.live.tourist_dropoffs = 0;
        sim.live.mime_hijacks = 0;
        sim.events.clear();
        sim.hydrate(0);
        if factions.any_extra_enabled() {
            sim.seed_same_city_bases();
            sim.spawn_phase3_and_4_enabled();
        }
        sim
    }

    /// Spawn starter groups for enabled Phase 3 & Phase 4 factions scaled by `params.factions.weights`.
    pub fn spawn_phase3_and_4_enabled(&mut self) {
        let (cx, cy) = self.world.cities[self.live.city].center_units();
        let fc = self.params.factions;
        let hz = fc.scaled_count(faction::HAZMAT, 6);
        if hz > 0 {
            self.spawn_hazmat(cx - 20.0, cy - 36.0, hz);
            self.ignite_fire(cx - 12.0, cy - 36.0, 1);
        }
        let sc = fc.scaled_count(faction::SCAVENGER, 8);
        if sc > 0 { self.spawn_scavengers(cx + 20.0, cy - 36.0, sc); }
        let rp = fc.scaled_count(faction::RIOT_POLICE, 6);
        if rp > 0 { self.spawn_riot_police(cx, cy - 20.0, rp); }
        let wl = fc.scaled_count(faction::WILDLIFE, 8);
        if wl > 0 { self.spawn_wildlife(cx + 40.0, cy + 28.0, wl); }
        let rt = fc.scaled_count(faction::ROGUE_TRAFFIC, 4);
        if rt > 0 { self.spawn_rogue_traffic(cx - 32.0, cy + 16.0, rt); }
        let pg = fc.scaled_count(faction::PIGEONS, 16);
        if pg > 0 { self.spawn_pigeons(cx + 10.0, cy - 10.0, pg); }
        let tb = fc.scaled_count(faction::TOURIST_BUS, 1);
        if tb > 0 { self.spawn_tourist_bus(cx + 24.0, cy + 8.0, tb); }
        let mm = fc.scaled_count(faction::MIMES, 6);
        if mm > 0 { self.spawn_mimes(cx - 16.0, cy + 24.0, mm); }
    }

    /// Spawn a fresh wave of all enabled extra factions (scaled by `params.factions.weights`).
    pub fn spawn_enabled_factions(&mut self) {
        let (cx, cy) = self.world.cities[self.live.city].center_units();
        let fc = self.params.factions;
        let (sx, sy) = self.live.shrines.first().map(|b| (b.x, b.y)).unwrap_or((cx - 24.0, cy - 16.0));
        let (hx, hy) = self.live.hives.first().map(|b| (b.x, b.y)).unwrap_or((cx + 24.0, cy - 16.0));
        let (fx, fy) = self.live.factories.first().map(|b| (b.x, b.y)).unwrap_or((cx - 24.0, cy + 24.0));
        let (ox, oy) = self.live.outposts.first().map(|b| (b.x, b.y)).unwrap_or((cx + 24.0, cy + 24.0));
        let c = fc.scaled_count(faction::CULT, 12);
        if c > 0 { self.spawn_cultists(sx, sy, c); }
        let a = fc.scaled_count(faction::ALIEN, 8);
        if a > 0 { self.spawn_aliens(hx, hy, a); }
        let r = fc.scaled_count(faction::ROBOT, 8);
        if r > 0 { self.spawn_robots(fx, fy, r); }
        let m_inf = fc.scaled_count(faction::ARMY, 6);
        let m_veh = if fc.is_enabled(faction::ARMY) && fc.weights[faction::ARMY as usize] > 0.0 { 1 } else { 0 };
        if m_inf > 0 || m_veh > 0 { self.spawn_army(ox, oy, m_inf, m_veh); }
        let t = fc.scaled_count(faction::TENTACLE, 1);
        for k in 0..t { self.spawn_tentacle(cx + 36.0 + k as f32 * 8.0, cy); }
        let b = fc.scaled_count(faction::BLOB, 1);
        for k in 0..b { self.spawn_blob(cx - 36.0 - k as f32 * 6.0, cy, self.params.blob_init_mass); }
        let my = fc.scaled_count(faction::MYCELIUM, 2);
        if my > 0 { self.seed_mycelium(cx, cy + 36.0, my as i32); }
        self.spawn_phase3_and_4_enabled();
    }

    /// 0 = full day, 1 = full night, ramping through dusk and dawn.
    pub fn night(&self) -> f32 {
        let f = (self.tick % self.params.day_ticks) as f32 / self.params.day_ticks as f32;
        if f < 0.45 { 0.0 } else if f < 0.55 { (f - 0.45) / 0.1 } else if f < 0.9 { 1.0 } else { 1.0 - (f - 0.9) / 0.1 }
    }

    /// "DAY 1 08:00". The cycle starts at 08:00.
    pub fn clock(&self) -> String {
        let d = self.params.day_ticks;
        let mins = ((self.tick % d) as f64 / d as f64 * 1440.0 + 480.0) as u64 % 1440;
        let day = (self.tick + d / 3) / d + 1;
        format!("DAY {} {:02}:{:02}", day, mins / 60, mins % 60)
    }

    /// Set weather directly. When `lock` is true, automatic weather cycling pauses.
    pub fn set_weather(&mut self, w: Weather, lock: bool) {
        self.weather = w;
        self.weather_locked = lock;
        self.weather_timer = self.params.weather_min_ticks
            + if self.params.weather_span_ticks > 0 {
                self.rng.below(self.params.weather_span_ticks.min(u32::MAX as u64) as u32) as u64
            } else {
                0
            };
        self.log(format!("WEATHER: {}{}", w.name(), if lock { " (LOCKED)" } else { "" }));
    }

    /// Cycle weather `CLEAR -> RAIN -> FOG -> CLEAR` and return the new weather.
    pub fn cycle_weather(&mut self) -> Weather {
        let next = self.weather.next();
        self.set_weather(next, self.weather_locked);
        next
    }

    /// Combined noise-reach multiplier from day/night and weather.
    #[inline]
    pub fn noise_mult(&self) -> f32 {
        let night = 1.0 + self.params.night_noise_boost * self.night();
        let weather = if self.weather == Weather::Rain { self.params.rain_noise_mult } else { 1.0 };
        night * weather
    }

    /// Combined sight/sense multiplier from weather.
    #[inline]
    pub fn sense_mult(&self) -> f32 {
        if self.weather == Weather::Fog { self.params.fog_sense_mult } else { 1.0 }
    }

    /// Combined outdoor movement speed multiplier from weather.
    #[inline]
    pub fn outdoor_speed_mult(&self) -> f32 {
        if self.weather == Weather::Rain { self.params.rain_speed_mult } else { 1.0 }
    }

    /// Put `n` armed guards on checkpoint `k` of the live city.
    pub fn spawn_guards(&mut self, k: usize, n: u32) {
        let (px, py) = self.live.checkpoints[k].post;
        for g in 0..n {
            let a = g as f32 * 1.7;
            let (x, y) = (px + a.cos() * 3.0, py + a.sin() * 3.0);
            let (x, y) = if self.live.free(x, y) { (x, y) } else { (px, py) };
            let ph = self.rng.below(256) as u8;
            let i = self.agents.push(x, y, HUMAN, flag::ARMED, 0, 0.0, ph) as usize;
            self.agents.ammo[i] = self.params.guard_ammo;
            self.agents.behavior[i] = state::H_GUARD;
            self.agents.ability[i] = k as u16;
        }
        self.live.checkpoints[k].guards += n;
    }

    pub fn log(&mut self, text: String) {
        self.events.push(Event { tick: self.tick, text });
        if self.events.len() > 40 { self.events.remove(0); }
    }

    // ---------------------------------------------------------------- hydration

    fn spawn_in_tiles(&mut self, tiles: &dyn Fn(&mut Rng) -> (i32, i32), kind: u8, n: u32) {
        for _ in 0..n {
            for _try in 0..200 {
                let (lx, ly) = tiles(&mut self.rng);
                let s = self.live.s as i32;
                if lx < 0 || ly < 0 || lx >= s || ly >= s { continue; }
                if self.live.walk[(ly * s + lx) as usize] == 0 { continue; }
                let x = (self.live.ox + lx) as f32 * TILE + 2.0 + (self.rng.f32() - 0.5) * 0.6;
                let y = (self.live.oy + ly) as f32 * TILE + 2.0 + (self.rng.f32() - 0.5) * 0.6;
                // Police HQs start full of armed officers; fire stations have a few.
                let site = self.world.building_at(self.live.ox + lx, self.live.oy + ly).map(|b| b.kind);
                let armed_p = match site { Some(Kind::Police) => 0.75, Some(Kind::FireStation) => 0.3, _ => self.params.armed_frac };
                let armed = kind == HUMAN && self.rng.f32() < armed_p;
                let timer = if kind == INFECTED { self.params.turn_min + self.rng.below(self.params.turn_span as u32) as u16 } else { 0 };
                let (h, ph) = (self.rng.angle(), self.rng.below(256) as u8);
                if self.agents.len() < POOL {
                    let k = self.agents.push(x, y, kind, if armed { flag::ARMED } else { 0 }, timer, h, ph) as usize;
                    if armed && site == Some(Kind::Police) { self.agents.ammo[k] = 12; }
                    if kind == ZOMBIE {
                        let v = pick_variant(self.rng.f32(), &self.params);
                        self.agents.variant[k] = v;
                        if v == variant::BRUTE { self.agents.ammo[k] = self.params.brute_hp; }
                        if v == variant::SPRINTER { self.agents.flags[k] |= flag::FAST; }
                    }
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
        self.supply_drops.clear();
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
        let gates = self.live.checkpoints.len().max(1) as f32;
        for k in 0..self.live.checkpoints.len() {
            let n = (self.guards[ci] / gates).round() as u32;
            self.spawn_guards(k, n);
        }
        self.recount_live();
        self.live.grid.rebuild(&self.agents.x, &self.agents.y);
    }

    /// Fold the live agents back into the city's buckets, and persist tile changes
    /// (barricaded doors, smashed barricades) into the world.
    pub fn dehydrate(&mut self) {
        self.recount_live();
        self.guards[self.live.city] = self.count_guards().iter().sum::<u32>() as f32;
        self.agents.clear();
        let l = &self.live;
        for ly in 0..l.s {
            for lx in 0..l.s {
                let (tx, ty) = (l.ox + lx as i32, l.oy + ly as i32);
                let wi = (ty * self.world.w + tx) as usize;
                let li = ly * l.s + lx;
                self.world.tiles[wi] = l.tiles[li];
                self.world.tile_flags[wi] = l.tile_flags[li];
            }
        }
    }

    /// Tile at world tile coords, seeing the live city's changes.
    #[inline]
    pub fn tile_at(&self, tx: i32, ty: i32) -> u8 {
        match self.live.local_index(tx, ty) { Some(li) => self.live.tiles[li], None => self.world.tile(tx, ty) }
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

    /// Live guards per checkpoint.
    fn count_guards(&self) -> Vec<u32> {
        let mut n = vec![0u32; self.live.checkpoints.len()];
        for k in 0..self.agents.len() {
            if self.agents.behavior[k] == state::H_GUARD && self.agents.kind[k] == HUMAN && self.agents.flags[k] & flag::DEAD == 0 {
                if let Some(c) = n.get_mut(self.agents.ability[k] as usize) { *c += 1; }
            }
        }
        n
    }

    fn recount_live(&mut self) {
        let ci = self.live.city;
        self.buckets[ci].clear();
        for k in 0..self.agents.len() {
            if self.agents.flags[k] & (flag::DEAD | flag::EXITED) != 0 { continue; }
            // Guards are tracked separately (Sim::guards), not in the district buckets.
            if self.agents.behavior[k] == state::H_GUARD && self.agents.kind[k] == HUMAN { continue; }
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
        self.mark_view(rect);
        self.live.refresh_cell_full();
    }

    fn mark_view(&mut self, rect: Option<(f32, f32, f32, f32)>) {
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

    /// Find the nearest walkable world-unit position near `(x, y)` inside the live city.
    fn nearest_walkable(&self, x: f32, y: f32) -> Option<(f32, f32)> {
        if !self.world.cities[self.live.city].contains_unit(x, y) { return None; }
        let (tx0, ty0) = ((x * 0.25).floor() as i32, (y * 0.25).floor() as i32);
        for r in 0..=8i32 {
            for dy in -r..=r {
                for dx in -r..=r {
                    if dx.abs() != r && dy.abs() != r { continue; }
                    if let Some(li) = self.live.local_index(tx0 + dx, ty0 + dy) {
                        if self.live.walk[li] != 0 {
                            return Some((((tx0 + dx) as f32 + 0.5) * TILE, ((ty0 + dy) as f32 + 0.5) * TILE));
                        }
                    }
                }
            }
        }
        None
    }

    /// Drop a supply crate near `(x, y)` that arms and resupplies nearby humans.
    /// Emits loud landing noise that draws zombies toward it.
    pub fn drop_supply(&mut self, x: f32, y: f32) -> bool {
        let Some((sx, sy)) = self.nearest_walkable(x, y) else { return false };
        self.supply_drops.push(SupplyDrop {
            x: sx,
            y: sy,
            charges: self.params.supply_charges,
            ttl: self.params.supply_ttl,
        });
        if self.supply_drops.len() > 16 { self.supply_drops.remove(0); }
        self.pending_noise.push(Noise { x: sx, y: sy, r: self.params.supply_noise, kind: NoiseKind::Bash });
        self.markers.push(Marker { x: sx, y: sy, t: 120 });
        self.log(format!("SUPPLY DROP LANDED ({} CHARGES)", self.params.supply_charges));
        true
    }

    /// Spawn `count` zombies near `(x, y)` on walkable tiles inside the live city.
    pub fn spawn_outbreak(&mut self, x: f32, y: f32, count: usize) -> usize {
        if !self.world.cities[self.live.city].contains_unit(x, y) || count == 0 { return 0; }
        let count = count.min(self.remaining_faction_budget(faction::ZOMBIE));
        if count == 0 { return 0; }
        let mut spawned = 0;
        for _ in 0..count {
            if self.agents.len() >= POOL { break; }
            for _try in 0..16 {
                let ox = (self.rng.f32() - 0.5) * 16.0;
                let oy = (self.rng.f32() - 0.5) * 16.0;
                if let Some((zx, zy)) = self.nearest_walkable(x + ox, y + oy) {
                    let h = self.rng.angle();
                    let ph = self.rng.below(256) as u8;
                    let k = self.agents.push(zx, zy, ZOMBIE, 0, 0, h, ph) as usize;
                    let v = pick_variant(self.rng.f32(), &self.params);
                    self.agents.variant[k] = v;
                    if v == variant::BRUTE { self.agents.ammo[k] = self.params.brute_hp; }
                    if v == variant::SPRINTER { self.agents.flags[k] |= flag::FAST; }
                    spawned += 1;
                    break;
                }
            }
        }
        if spawned > 0 {
            self.markers.push(Marker { x, y, t: 90 });
            self.log(format!("OUTBREAK SPAWNED ({spawned} ZOMBIES)"));
        }
        spawned
    }

    fn spawn_faction_near(&mut self, x: f32, y: f32, count: usize, kind: u8, label: &str) -> usize {
        if !self.world.cities[self.live.city].contains_unit(x, y) || count == 0 { return 0; }
        let count = count.min(self.remaining_faction_budget(faction::of_kind(kind)));
        if count == 0 { return 0; }
        let mut spawned = 0;
        for _ in 0..count {
            if self.agents.len() >= POOL { break; }
            for _try in 0..16 {
                let ox = (self.rng.f32() - 0.5) * 16.0;
                let oy = (self.rng.f32() - 0.5) * 16.0;
                if let Some((sx, sy)) = self.nearest_walkable(x + ox, y + oy) {
                    let h = self.rng.angle();
                    let ph = self.rng.below(256) as u8;
                    self.agents.push(sx, sy, kind, 0, 0, h, ph);
                    spawned += 1;
                    break;
                }
            }
        }
        if spawned > 0 {
            self.markers.push(Marker { x, y, t: 90 });
            self.log(format!("SPAWNED {spawned} {label}"));
        }
        spawned
    }

    pub fn spawn_cultists(&mut self, x: f32, y: f32, count: usize) -> usize {
        self.spawn_faction_near(x, y, count, CULTIST, "CULTISTS")
    }

    pub fn spawn_aliens(&mut self, x: f32, y: f32, count: usize) -> usize {
        self.spawn_faction_near(x, y, count, ALIEN, "ALIENS")
    }

    pub fn spawn_robots(&mut self, x: f32, y: f32, count: usize) -> usize {
        self.spawn_faction_near(x, y, count, ROBOT, "ROBOTS")
    }

    /// Spawn Army infantry and armored vehicles (backed by `Live::chassis`) near `(x, y)`.
    pub fn spawn_army(&mut self, x: f32, y: f32, infantry: usize, vehicles: usize) -> usize {
        if !self.world.cities[self.live.city].contains_unit(x, y) || (infantry == 0 && vehicles == 0) {
            return 0;
        }
        let outpost_idx = self.live.outposts.iter().enumerate().min_by(|a, b| {
            let da = (a.1.x - x).powi(2) + (a.1.y - y).powi(2);
            let db = (b.1.x - x).powi(2) + (b.1.y - y).powi(2);
            da.partial_cmp(&db).unwrap()
        }).map(|(i, _)| i as u16).unwrap_or(0);
        let mut budget = self.remaining_faction_budget(faction::ARMY);
        let mut spawned = 0usize;
        for _ in 0..infantry {
            if budget == 0 || self.agents.len() >= POOL { break; }
            for _try in 0..16 {
                let ox = (self.rng.f32() - 0.5) * 16.0;
                let oy = (self.rng.f32() - 0.5) * 16.0;
                if let Some((sx, sy)) = self.nearest_walkable(x + ox, y + oy) {
                    let h = self.rng.angle();
                    let ph = self.rng.below(256) as u8;
                    let idx = self.agents.push(sx, sy, ARMY, flag::ARMED, 0, h, ph) as usize;
                    self.agents.variant[idx] = variant::ARMY_INFANTRY;
                    self.agents.ammo[idx] = self.params.army_ammo;
                    self.agents.home[idx] = outpost_idx.saturating_add(1);
                    self.agents.behavior[idx] = state::M_PATROL;
                    spawned += 1;
                    budget -= 1;
                    break;
                }
            }
        }
        for _ in 0..vehicles {
            if budget == 0 || self.agents.len() >= POOL || self.live.chassis.len() >= u16::MAX as usize { break; }
            for _try in 0..24 {
                let ox = (self.rng.f32() - 0.5) * 20.0;
                let oy = (self.rng.f32() - 0.5) * 20.0;
                if let Some((sx, sy)) = self.nearest_walkable(x + ox, y + oy) {
                    if !self.live.chassis_free(sx, sy, 2.5) { continue; }
                    let ci = self.live.chassis.len() as u16;
                    self.live.chassis.push(Chassis {
                        hp: self.params.vehicle_hp,
                        max_hp: self.params.vehicle_hp,
                        radius: 3.0,
                        half_extent: 2.5,
                        mass: 6.0,
                        turn_rate: 0.14,
                        speed: 0.0,
                        accel: 0.06,
                        road_speed: self.params.vehicle_speed,
                        offroad_speed: self.params.vehicle_speed * 0.62,
                        max_speed: self.params.vehicle_speed,
                        cargo: 3,
                        max_cargo: 3,
                        passengers: [NO_AGENT; MAX_PASSENGERS],
                        ram_cool: 0,
                        outpost: outpost_idx,
                        sprite_scale: 1.75,
                        sprite_kind: crate::sprites::KIND_VEHICLE,
                        alive: true,
                    });
                    let h = self.rng.angle();
                    let ph = self.rng.below(256) as u8;
                    let idx = self.agents.push(sx, sy, ARMY, flag::ARMED, 0, h, ph) as usize;
                    self.agents.variant[idx] = variant::ARMY_VEHICLE;
                    self.agents.ammo[idx] = self.params.vehicle_ammo;
                    self.agents.chassis[idx] = ci;
                    self.agents.home[idx] = outpost_idx.saturating_add(1);
                    self.agents.behavior[idx] = state::M_PATROL;
                    if let Some(op) = self.live.outposts.get_mut(outpost_idx as usize) {
                        op.vehicles = op.vehicles.saturating_add(1);
                    }
                    spawned += 1;
                    budget -= 1;
                    break;
                }
            }
        }
        if spawned > 0 {
            self.markers.push(Marker { x, y, t: 90 });
            self.log(format!("SPAWNED {spawned} ARMY UNIT(S)"));
        }
        spawned
    }

    /// Find a walkable tile near `(tx0, ty0)` satisfying `prefer`, falling back to any walkable tile.
    fn find_base_tile(&self, tx0: i32, ty0: i32, max_r: i32, prefer: impl Fn(u8, i32, i32) -> bool) -> Option<(i32, i32)> {
        let s = self.live.s as i32;
        let mut fallback = None;
        for r in 0..=max_r {
            for dy in -r..=r {
                for dx in -r..=r {
                    if r > 0 && dx.abs() != r && dy.abs() != r { continue; }
                    let (tx, ty) = (tx0 + dx, ty0 + dy);
                    let (lx, ly) = (tx - self.live.ox, ty - self.live.oy);
                    if lx < 4 || ly < 4 || lx >= s - 4 || ly >= s - 4 { continue; }
                    let li = (ly * s + lx) as usize;
                    if self.live.walk[li] == 0 { continue; }
                    let t = self.live.tiles[li];
                    if matches!(t, tile::HIVE | tile::FACTORY | tile::SHRINE | tile::OUTPOST) { continue; }
                    if prefer(t, tx, ty) {
                        return Some((tx, ty));
                    }
                    if fallback.is_none() {
                        fallback = Some((tx, ty));
                    }
                }
            }
        }
        fallback
    }

    fn stamp_base(&mut self, tx: i32, ty: i32, size: i32, t: u8) {
        for dy in 0..size {
            for dx in 0..size {
                if let Some(li) = self.live.local_index(tx + dx, ty + dy) {
                    if self.live.walk[li] != 0 {
                        self.live.set_tile(li, t);
                    }
                }
            }
        }
    }

    /// Place Army, Cult, Alien, and Robot starter bases (plus Zombie pockets) in distinct
    /// quadrants/sectors of the same starting city (Metro) with separation buffers so they
    /// don't overlap on tick 0.
    /// Spawn a sewer-anchored Tentacle chain at `(x, y)` (snapped to the nearest walkable tile).
    pub fn spawn_tentacle(&mut self, x: f32, y: f32) -> Option<usize> {
        let (sx, sy) = self.nearest_walkable(x, y)?;
        if self.remaining_faction_budget(faction::TENTACLE) == 0 { return None; }
        let li = self.live.local_tile(sx, sy);
        self.live.set_tile(li, tile::SEWER);
        let ang = self.rng.angle();
        let chain_idx = self.live.tentacles.len();
        self.live.tentacles.push(TentacleChain::new(sx, sy, ang));
        let ph = self.rng.below(256) as u8;
        let idx = self.agents.push(sx, sy, TENTACLE, 0, 0, ang, ph) as usize;
        self.agents.behavior[idx] = state::T_DORMANT;
        self.agents.home[idx] = (chain_idx + 1) as u16;
        self.agents.ammo[idx] = self.params.tentacle_hp;
        self.agents.goal_x[idx] = sx;
        self.agents.goal_y[idx] = sy;
        Some(idx)
    }

    /// Spawn a Blob Monster backed by a reusable [`Chassis`] sized to `mass`.
    pub fn spawn_blob(&mut self, x: f32, y: f32, mass: f32) -> Option<usize> {
        let (sx, sy) = self.nearest_walkable(x, y)?;
        if self.remaining_faction_budget(faction::BLOB) == 0 { return None; }
        let ci = self.live.chassis.len();
        if ci >= u16::MAX as usize { return None; }
        self.live.chassis.push(blob_chassis_from_mass(mass.max(1.5), self.params.blob_speed));
        let h = self.rng.angle();
        let ph = self.rng.below(256) as u8;
        let idx = self.agents.push(sx, sy, BLOB, 0, 0, h, ph) as usize;
        self.agents.chassis[idx] = ci as u16;
        self.agents.behavior[idx] = state::B_OOZE;
        self.agents.goal_x[idx] = sx;
        self.agents.goal_y[idx] = sy;
        Some(idx)
    }

    /// Seed a spreading Mycelium patch centered on `(x, y)` and spawn 2 starter spore-walkers.
    pub fn seed_mycelium(&mut self, x: f32, y: f32, radius_tiles: i32) -> usize {
        let (tx0, ty0) = ((x * 0.25).floor() as i32, (y * 0.25).floor() as i32);
        let mut stamped = 0usize;
        let r2 = radius_tiles * radius_tiles;
        for dy in -radius_tiles..=radius_tiles {
            for dx in -radius_tiles..=radius_tiles {
                if dx * dx + dy * dy > r2 { continue; }
                let Some(li) = self.live.local_index(tx0 + dx, ty0 + dy) else { continue; };
                if self.live.walk[li] == 0 { continue; }
                if self.live.tile_flags[li] & tile_flag::PROTECTED != 0 { continue; }
                if self.live.tiles[li] != tile::MYCELIUM {
                    self.live.set_tile(li, tile::MYCELIUM);
                    self.live.mycelium_tiles += 1;
                    stamped += 1;
                }
            }
        }
        let (ox, oy) = (self.live.ox as f32 * TILE, self.live.oy as f32 * TILE);
        let w = self.live.dw;
        let cx = (((x - ox) / DANGER_CELL) as i32).clamp(0, w as i32 - 1) as usize;
        let cy = (((y - oy) / DANGER_CELL) as i32).clamp(0, w as i32 - 1) as usize;
        self.live.mycelium_coarse[cy * w + cx] = self.live.mycelium_coarse[cy * w + cx].max(0.8);
        let mut myc_budget = self.remaining_faction_budget(faction::MYCELIUM);
        for _ in 0..2 {
            if myc_budget == 0 || self.agents.len() >= POOL { break; }
            let ox = (self.rng.f32() - 0.5) * 8.0;
            let oy = (self.rng.f32() - 0.5) * 8.0;
            if let Some((sx, sy)) = self.nearest_walkable(x + ox, y + oy) {
                let h = self.rng.angle();
                let ph = self.rng.below(256) as u8;
                let idx = self.agents.push(sx, sy, MYCELIUM, 0, 0, h, ph) as usize;
                self.agents.behavior[idx] = state::S_SHAMBLE;
                self.agents.ammo[idx] = self.params.spore_hp;
                myc_budget -= 1;
            }
        }
        stamped
    }

    /// Spawn Hazmat / Fire Crew agents (GOAP + FSM: rescue vs. containment).
    pub fn spawn_hazmat(&mut self, x: f32, y: f32, count: usize) -> usize {
        let count = count.min(self.remaining_faction_budget(faction::HAZMAT));
        let mut spawned = 0usize;
        for _ in 0..count {
            if self.agents.len() >= POOL { break; }
            let ox = (self.rng.f32() - 0.5) * 10.0;
            let oy = (self.rng.f32() - 0.5) * 10.0;
            if let Some((sx, sy)) = self.nearest_walkable(x + ox, y + oy) {
                let h = self.rng.angle();
                let ph = self.rng.below(256) as u8;
                let idx = self.agents.push(sx, sy, HAZMAT, 0, 0, h, ph) as usize;
                self.agents.behavior[idx] = state::HZ_PATROL;
                self.agents.ammo[idx] = self.params.hazmat_hp;
                self.agents.goal_x[idx] = sx;
                self.agents.goal_y[idx] = sy;
                spawned += 1;
            }
        }
        spawned
    }

    /// Spawn Scavengers (GOAP + FSM: stealth/cover looting & safehouse hoarding).
    pub fn spawn_scavengers(&mut self, x: f32, y: f32, count: usize) -> usize {
        let count = count.min(self.remaining_faction_budget(faction::SCAVENGER));
        let mut spawned = 0usize;
        for _ in 0..count {
            if self.agents.len() >= POOL { break; }
            let ox = (self.rng.f32() - 0.5) * 10.0;
            let oy = (self.rng.f32() - 0.5) * 10.0;
            if let Some((sx, sy)) = self.nearest_walkable(x + ox, y + oy) {
                let h = self.rng.angle();
                let ph = self.rng.below(256) as u8;
                let idx = self.agents.push(sx, sy, SCAVENGER, 0, 0, h, ph) as usize;
                self.agents.behavior[idx] = state::SC_SCOUT;
                self.agents.ammo[idx] = self.params.scav_hp;
                self.agents.goal_x[idx] = sx;
                self.agents.goal_y[idx] = sy;
                spawned += 1;
            }
        }
        spawned
    }

    /// Spawn Riot Police holding a chokepoint at `(x, y)`.
    pub fn spawn_riot_police(&mut self, x: f32, y: f32, count: usize) -> usize {
        let count = count.min(self.remaining_faction_budget(faction::RIOT_POLICE));
        let mut spawned = 0usize;
        for k in 0..count {
            if self.agents.len() >= POOL { break; }
            let spread = (k as f32 - (count.saturating_sub(1) as f32 * 0.5)) * 3.5;
            if let Some((sx, sy)) = self.nearest_walkable(x + spread, y) {
                let h = self.rng.angle();
                let ph = self.rng.below(256) as u8;
                let idx = self.agents.push(sx, sy, RIOT_POLICE, flag::ARMED, 0, h, ph) as usize;
                self.agents.behavior[idx] = state::RP_HOLD;
                self.agents.ammo[idx] = self.params.riot_hp;
                self.agents.goal_x[idx] = sx;
                self.agents.goal_y[idx] = sy;
                spawned += 1;
            }
        }
        spawned
    }

    /// Spawn a pack of Wild Dogs / Rats (lightweight boids + coarse scent scavengers).
    pub fn spawn_wildlife(&mut self, x: f32, y: f32, count: usize) -> usize {
        if !self.world.cities[self.live.city].contains_unit(x, y) { return 0; }
        let count = count.min(self.remaining_faction_budget(faction::WILDLIFE));
        let mut spawned = 0usize;
        for _ in 0..count {
            if self.agents.len() >= POOL { break; }
            let ox = (self.rng.f32() - 0.5) * 10.0;
            let oy = (self.rng.f32() - 0.5) * 10.0;
            if let Some((sx, sy)) = self.nearest_walkable(x + ox, y + oy) {
                let h = self.rng.angle();
                let ph = self.rng.below(256) as u8;
                let idx = self.agents.push(sx, sy, WILDLIFE, 0, 0, h, ph) as usize;
                self.agents.behavior[idx] = state::WL_ROAM;
                self.agents.ammo[idx] = self.params.wildlife_hp;
                self.agents.goal_x[idx] = sx;
                self.agents.goal_y[idx] = sy;
                spawned += 1;
            }
        }
        spawned
    }

    /// Spawn Sentient Traffic / Rogue Cars on road tiles near `(x, y)` reusing `Live::chassis`.
    pub fn spawn_rogue_traffic(&mut self, x: f32, y: f32, count: usize) -> usize {
        if !self.world.cities[self.live.city].contains_unit(x, y) { return 0; }
        let count = count.min(self.remaining_faction_budget(faction::ROGUE_TRAFFIC));
        let mut spawned = 0usize;
        for _ in 0..count {
            if self.agents.len() >= POOL || self.live.chassis.len() >= u16::MAX as usize { break; }
            for _try in 0..24 {
                let ox = (self.rng.f32() - 0.5) * 28.0;
                let oy = (self.rng.f32() - 0.5) * 28.0;
                if let Some((sx, sy)) = self.nearest_walkable(x + ox, y + oy) {
                    if !self.live.chassis_free(sx, sy, 2.2) { continue; }
                    let ci = self.live.chassis.len() as u16;
                    self.live.chassis.push(Chassis {
                        hp: self.params.rogue_hp,
                        max_hp: self.params.rogue_hp,
                        radius: 2.6,
                        half_extent: 2.2,
                        mass: 4.5,
                        turn_rate: 0.16,
                        speed: 0.0,
                        accel: 0.08,
                        road_speed: self.params.rogue_panic_speed,
                        offroad_speed: self.params.rogue_cruise_speed * 0.55,
                        max_speed: self.params.rogue_panic_speed,
                        cargo: 0,
                        max_cargo: 0,
                        passengers: [NO_AGENT; MAX_PASSENGERS],
                        ram_cool: 0,
                        outpost: 0,
                        sprite_scale: 1.5,
                        sprite_kind: crate::sprites::KIND_ROGUE_CAR,
                        alive: true,
                    });
                    let h = (self.rng.below(4) as f32) * std::f32::consts::FRAC_PI_2;
                    let ph = self.rng.below(256) as u8;
                    let idx = self.agents.push(sx, sy, ROGUE_TRAFFIC, 0, 0, h, ph) as usize;
                    self.agents.chassis[idx] = ci;
                    self.agents.behavior[idx] = state::RT_CRUISE;
                    self.agents.state_t[idx] = 60;
                    spawned += 1;
                    break;
                }
            }
        }
        spawned
    }

    /// Spawn a roof/sky swarm of Pigeons near `(x, y)` (ignores ground wall walkability).
    pub fn spawn_pigeons(&mut self, x: f32, y: f32, count: usize) -> usize {
        let c = &self.world.cities[self.live.city];
        if !c.contains_unit(x, y) { return 0; }
        let (x0, y0) = (c.x as f32 * TILE + 8.0, c.y as f32 * TILE + 8.0);
        let (x1, y1) = ((c.x + c.s) as f32 * TILE - 8.0, (c.y + c.s) as f32 * TILE - 8.0);
        let count = count.min(self.remaining_faction_budget(faction::PIGEONS));
        let mut spawned = 0usize;
        for _ in 0..count {
            if self.agents.len() >= POOL { break; }
            let sx = (x + (self.rng.f32() - 0.5) * 14.0).clamp(x0, x1);
            let sy = (y + (self.rng.f32() - 0.5) * 14.0).clamp(y0, y1);
            let h = self.rng.angle();
            let ph = self.rng.below(256) as u8;
            let idx = self.agents.push(sx, sy, PIGEONS, 0, 0, h, ph) as usize;
            self.agents.behavior[idx] = state::PG_ROOST;
            self.agents.ammo[idx] = self.params.pigeon_hp;
            self.agents.state_t[idx] = 45 + self.rng.below(60) as u8;
            spawned += 1;
        }
        spawned
    }

    /// Spawn a Time-Loop Tourist Bus reusing `Live::chassis` routed between city landmarks.
    pub fn spawn_tourist_bus(&mut self, x: f32, y: f32, count: usize) -> usize {
        if !self.world.cities[self.live.city].contains_unit(x, y) { return 0; }
        let goal = self.live.landmarks.first().copied().unwrap_or((x, y));
        let count = count.min(self.remaining_faction_budget(faction::TOURIST_BUS));
        let mut spawned = 0usize;
        for _ in 0..count {
            if self.agents.len() >= POOL || self.live.chassis.len() >= u16::MAX as usize { break; }
            for _try in 0..24 {
                let ox = (self.rng.f32() - 0.5) * 20.0;
                let oy = (self.rng.f32() - 0.5) * 20.0;
                if let Some((sx, sy)) = self.nearest_walkable(x + ox, y + oy) {
                    if !self.live.chassis_free(sx, sy, 2.6) { continue; }
                    let ci = self.live.chassis.len() as u16;
                    self.live.chassis.push(Chassis {
                        hp: self.params.bus_hp,
                        max_hp: self.params.bus_hp,
                        radius: 3.2,
                        half_extent: 2.6,
                        mass: 7.5,
                        turn_rate: 0.12,
                        speed: 0.0,
                        accel: 0.05,
                        road_speed: self.params.bus_speed,
                        offroad_speed: self.params.bus_speed * 0.65,
                        max_speed: self.params.bus_speed,
                        cargo: 0,
                        max_cargo: 0,
                        passengers: [NO_AGENT; MAX_PASSENGERS],
                        ram_cool: 0,
                        outpost: 0,
                        sprite_scale: 2.0,
                        sprite_kind: crate::sprites::KIND_BUS,
                        alive: true,
                    });
                    let h = (goal.1 - sy).atan2(goal.0 - sx);
                    let ph = self.rng.below(256) as u8;
                    let idx = self.agents.push(sx, sy, TOURIST_BUS, 0, 0, h, ph) as usize;
                    self.agents.chassis[idx] = ci;
                    self.agents.behavior[idx] = state::TB_ROUTE;
                    self.agents.cargo[idx] = 0;
                    self.agents.goal_x[idx] = goal.0;
                    self.agents.goal_y[idx] = goal.1;
                    self.agents.ability[idx] = 600;
                    spawned += 1;
                    break;
                }
            }
        }
        spawned
    }

    /// Spawn Clowns / Mime Syndicate operatives near `(x, y)`.
    pub fn spawn_mimes(&mut self, x: f32, y: f32, count: usize) -> usize {
        if !self.world.cities[self.live.city].contains_unit(x, y) { return 0; }
        let count = count.min(self.remaining_faction_budget(faction::MIMES));
        let mut spawned = 0usize;
        for _ in 0..count {
            if self.agents.len() >= POOL { break; }
            let ox = (self.rng.f32() - 0.5) * 12.0;
            let oy = (self.rng.f32() - 0.5) * 12.0;
            if let Some((sx, sy)) = self.nearest_walkable(x + ox, y + oy) {
                let h = self.rng.angle();
                let ph = self.rng.below(256) as u8;
                let idx = self.agents.push(sx, sy, MIMES, 0, 0, h, ph) as usize;
                self.agents.behavior[idx] = state::MM_SNEAK;
                self.agents.ammo[idx] = self.params.mime_hp;
                self.agents.goal_x[idx] = sx;
                self.agents.goal_y[idx] = sy;
                spawned += 1;
            }
        }
        spawned
    }

    /// Ignite a fire hazard patch centered on `(x, y)` (walkable, non-protected tiles only).
    pub fn ignite_fire(&mut self, x: f32, y: f32, radius_tiles: i32) -> usize {
        let (tx0, ty0) = ((x * 0.25).floor() as i32, (y * 0.25).floor() as i32);
        let mut ignited = 0usize;
        let r2 = radius_tiles * radius_tiles;
        for dy in -radius_tiles..=radius_tiles {
            for dx in -radius_tiles..=radius_tiles {
                if self.live.fires.len() >= MAX_FIRES { return ignited; }
                if dx * dx + dy * dy > r2 { continue; }
                let Some(li) = self.live.local_index(tx0 + dx, ty0 + dy) else { continue; };
                if self.live.walk[li] == 0 || self.live.tiles[li] == tile::FIRE { continue; }
                if self.live.tile_flags[li] & tile_flag::PROTECTED != 0 { continue; }
                let prev = self.live.tiles[li];
                self.live.set_tile(li, tile::FIRE);
                self.live.fires.push(FireCell { li: li as u32, ttl: self.params.fire_ttl, prev_tile: prev });
                ignited += 1;
            }
        }
        ignited
    }

    pub fn seed_same_city_bases(&mut self) {
        const BASE_SEP: f32 = 96.0;
        let c = self.world.cities[self.live.city].clone();
        let (ccx, ccy) = c.center_units();
        let ctx = (ccx / TILE) as i32;
        let cty = (ccy / TILE) as i32;
        let off = 42; // ~168 world units from center, >200 units between opposite quadrants
        let mut placed: Vec<(f32, f32)> = Vec::with_capacity(6);
        let far_enough = |list: &[(f32, f32)], ux: f32, uy: f32| -> bool {
            list.iter().all(|&(px, py)| (ux - px).powi(2) + (uy - py).powi(2) >= BASE_SEP * BASE_SEP)
        };

        // 1. Army Outpost (NW-central road/parking pad)
        let fc = self.params.factions;
        if fc.is_enabled(faction::ARMY) {
            if let Some((tx, ty)) = self.find_base_tile(ctx - off, cty - off, 24, |t, _, _| {
                matches!(t, tile::ROAD | tile::DASH_H | tile::DASH_V | tile::PARKING)
            }) {
                self.stamp_base(tx, ty, 3, tile::OUTPOST);
                let (ox, oy) = ((tx as f32 + 1.5) * TILE, (ty as f32 + 1.5) * TILE);
                self.live.outposts.push(Outpost { tx, ty, x: ox, y: oy, vehicles: 0 });
                let inf = fc.scaled_count(faction::ARMY, 12);
                let veh = if fc.weights[faction::ARMY as usize] > 0.0 { 2 } else { 0 };
                self.spawn_army(ox, oy, inf, veh);
                placed.push((ox, oy));
                self.log("ARMY OUTPOST ESTABLISHED".into());
            }
        }

        // 2. Alien Hive (NE-central)
        if fc.is_enabled(faction::ALIEN) {
            if let Some((tx, ty)) = self.find_base_tile(ctx + off, cty - off, 24, |t, wx, wy| {
                let (ux, uy) = ((wx as f32 + 1.0) * TILE, (wy as f32 + 1.0) * TILE);
                !matches!(t, tile::ROAD | tile::DASH_H | tile::DASH_V) && far_enough(&placed, ux, uy)
            }) {
                self.stamp_base(tx, ty, 2, tile::HIVE);
                let (hx, hy) = ((tx as f32 + 1.0) * TILE, (ty as f32 + 1.0) * TILE);
                self.live.hives.push(Hive { tx, ty, x: hx, y: hy, hosts: 0, gestation: 0 });
                self.spawn_aliens(hx, hy, fc.scaled_count(faction::ALIEN, 12));
                placed.push((hx, hy));
                self.log("ALIEN HIVE ESTABLISHED".into());
            }
        }

        // 3. Robot Factory (SW-central)
        if fc.is_enabled(faction::ROBOT) {
            if let Some((tx, ty)) = self.find_base_tile(ctx - off, cty + off, 24, |t, wx, wy| {
                let (ux, uy) = ((wx as f32 + 1.0) * TILE, (wy as f32 + 1.0) * TILE);
                matches!(t, tile::SIDEWALK | tile::PARKING | tile::FLOOR | tile::FLOOR_CIVIC) && far_enough(&placed, ux, uy)
            }) {
                self.stamp_base(tx, ty, 2, tile::FACTORY);
                let (fx, fy) = ((tx as f32 + 1.0) * TILE, (ty as f32 + 1.0) * TILE);
                self.live.factories.push(Factory { tx, ty, x: fx, y: fy, materials: 0, progress: 0 });
                self.spawn_robots(fx, fy, fc.scaled_count(faction::ROBOT, 12));
                placed.push((fx, fy));
                self.log("ROBOT FACTORY ESTABLISHED".into());
            }
        }

        // 4. Cult Hidden Shrine (SE-central alley/side-street, away from roads, other bases, and checkpoints)
        let checkpoints: Vec<(f32, f32)> = self.live.checkpoints.iter().map(|cp| cp.post).collect();
        if fc.is_enabled(faction::CULT) {
            if let Some((tx, ty)) = self.find_base_tile(ctx + off, cty + off, 28, |t, wx, wy| {
                if matches!(t, tile::ROAD | tile::DASH_H | tile::DASH_V) { return false; }
                let (ux, uy) = ((wx as f32 + 0.5) * TILE, (wy as f32 + 0.5) * TILE);
                if !far_enough(&placed, ux, uy) { return false; }
                if checkpoints.iter().any(|&(px, py)| (ux - px).powi(2) + (uy - py).powi(2) < 80.0 * 80.0) {
                    return false;
                }
                // Prefer alley/side-street tiles tucked next to a wall.
                [(1, 0), (-1, 0), (0, 1), (0, -1)].iter().any(|&(dx, dy)| {
                    self.tile_at(wx + dx, wy + dy) == tile::WALL
                })
            }) {
                self.stamp_base(tx, ty, 2, tile::SHRINE);
                let (sx, sy) = ((tx as f32 + 1.0) * TILE, (ty as f32 + 1.0) * TILE);
                self.live.shrines.push(Shrine { tx, ty, x: sx, y: sy });
                let start = self.agents.len();
                self.spawn_cultists(sx, sy, fc.scaled_count(faction::CULT, 18));
                // Spawn blend-in grace window so Cultists slip into the city organically.
                for idx in start..self.agents.len() {
                    if self.agents.kind[idx] == CULTIST {
                        self.agents.disguise[idx] = 1 + 180;
                    }
                }
                placed.push((sx, sy));
                self.log("CULT SHRINE HIDDEN IN ALLEY".into());
            }
        }

        // 5. Two initial Zombie pockets in distinct mid-ring sectors, buffered from starter bases.
        for (px, py) in [(ctx, cty - off - 12), (ctx, cty + off + 12)] {
            if let Some((tx, ty)) = self.find_base_tile(px, py, 20, |_, wx, wy| {
                let (ux, uy) = ((wx as f32 + 0.5) * TILE, (wy as f32 + 0.5) * TILE);
                far_enough(&placed, ux, uy)
            }) {
                let (zx, zy) = ((tx as f32 + 0.5) * TILE, (ty as f32 + 0.5) * TILE);
                self.spawn_outbreak(zx, zy, fc.scaled_count(faction::ZOMBIE, 12));
                placed.push((zx, zy));
            }
        }

        // 6. Phase 2 grid-native horrors: 3 sewer Tentacles, 1 Blob Monster, 1 Mycelium patch.
        if fc.is_enabled(faction::TENTACLE) {
            for (px, py) in [(ctx - off - 28, cty), (ctx + off + 28, cty), (ctx - off - 28, cty - off - 24)] {
                if let Some((tx, ty)) = self.find_base_tile(px, py, 24, |t, wx, wy| {
                    let (ux, uy) = ((wx as f32 + 0.5) * TILE, (wy as f32 + 0.5) * TILE);
                    matches!(t, tile::ROAD | tile::DASH_H | tile::DASH_V | tile::SIDEWALK) && far_enough(&placed, ux, uy)
                }) {
                    let (sx, sy) = ((tx as f32 + 0.5) * TILE, (ty as f32 + 0.5) * TILE);
                    if self.spawn_tentacle(sx, sy).is_some() {
                        placed.push((sx, sy));
                    }
                }
            }
        }
        if fc.is_enabled(faction::BLOB) {
            if let Some((tx, ty)) = self.find_base_tile(ctx + off + 28, cty + off + 24, 24, |_, wx, wy| {
                let (ux, uy) = ((wx as f32 + 0.5) * TILE, (wy as f32 + 0.5) * TILE);
                far_enough(&placed, ux, uy)
            }) {
                let (bx, by) = ((tx as f32 + 0.5) * TILE, (ty as f32 + 0.5) * TILE);
                let m = self.params.blob_init_mass;
                if self.spawn_blob(bx, by, m).is_some() {
                    placed.push((bx, by));
                    self.log("BLOB MONSTER DETECTED".into());
                }
            }
        }
        if fc.is_enabled(faction::MYCELIUM) {
            if let Some((tx, ty)) = self.find_base_tile(ctx + off + 28, cty - off - 24, 24, |_, wx, wy| {
                let (ux, uy) = ((wx as f32 + 0.5) * TILE, (wy as f32 + 0.5) * TILE);
                far_enough(&placed, ux, uy)
            }) {
                let (mx, my) = ((tx as f32 + 0.5) * TILE, (ty as f32 + 0.5) * TILE);
                if self.seed_mycelium(mx, my, 2) > 0 {
                    placed.push((mx, my));
                    self.log("MYCELIUM SPORE BLOOM".into());
                }
            }
        }
        self.live.grid.rebuild(&self.agents.x, &self.agents.y);
    }

    /// Live agent counts per faction (17 factions indexed by `faction::*`).
    pub fn faction_counts(&self) -> [usize; faction::COUNT] {
        let mut c = [0usize; faction::COUNT];
        for i in 0..self.agents.len() {
            if self.agents.flags[i] & (flag::DEAD | flag::EXITED) == 0 {
                c[faction::of_kind(self.agents.kind[i]) as usize] += 1;
            }
        }
        c
    }

    /// Live agent count for a single faction (zero allocations).
    #[inline]
    pub fn faction_count(&self, f: u8) -> usize {
        let mut c = 0usize;
        for i in 0..self.agents.len() {
            if self.agents.flags[i] & (flag::DEAD | flag::EXITED) == 0
                && faction::of_kind(self.agents.kind[i]) == f
            {
                c += 1;
            }
        }
        c
    }

    /// Remaining spawn budget for faction `f`, bounded by both its cap and `POOL`.
    #[inline]
    pub fn remaining_faction_budget(&self, f: u8) -> usize {
        self.params
            .effective_faction_cap(f)
            .saturating_sub(self.faction_count(f))
            .min(POOL.saturating_sub(self.agents.len()))
    }

    /// Toggle all-vs-all chaos hostility matrix on the live simulation.
    pub fn set_all_vs_all_chaos(&mut self, enabled: bool) {
        self.params.set_all_vs_all_chaos(enabled);
        self.log(if enabled {
            "HOSTILITY: ALL-VS-ALL CHAOS ENABLED".into()
        } else {
            "HOSTILITY: DEFAULT ALLIANCES RESTORED".into()
        });
    }

    /// Call an airstrike on `(x, y)`: kills live agents in `airstrike_radius`, damages
    /// nearby barricades/fortified doors, adds blood/scorch decals, and emits loud noise.
    pub fn airstrike(&mut self, x: f32, y: f32) -> usize {
        if !self.world.cities[self.live.city].contains_unit(x, y) { return 0; }
        let r = self.params.airstrike_radius;
        let r2 = r * r;
        let mut casualties = 0usize;
        for i in 0..self.agents.len() {
            if self.agents.flags[i] & (flag::DEAD | flag::EXITED) != 0 { continue; }
            let dx = self.agents.x[i] - x;
            let dy = self.agents.y[i] - y;
            if dx * dx + dy * dy <= r2 {
                self.agents.flags[i] |= flag::DEAD;
                casualties += 1;
            }
        }
        // Damage fortified doors / barricades within the blast radius.
        let tr = (r / TILE).ceil() as i32;
        let (tx0, ty0) = ((x * 0.25).floor() as i32, (y * 0.25).floor() as i32);
        for dy in -tr..=tr {
            for dx in -tr..=tr {
                if let Some(li) = self.live.local_index(tx0 + dx, ty0 + dy) {
                    let t = self.live.tiles[li];
                    if matches!(t, tile::FORT | tile::BARRICADE) {
                        let cx = ((tx0 + dx) as f32 + 0.5) * TILE;
                        let cy = ((ty0 + dy) as f32 + 0.5) * TILE;
                        if (cx - x).powi(2) + (cy - y).powi(2) <= r2 {
                            let under = self.live.damage.remove(&(li as u32)).map(|e| e.1)
                                .unwrap_or(if t == tile::FORT { tile::FLOOR } else { tile::ROAD });
                            self.live.set_tile(li, under);
                        }
                    }
                }
            }
        }
        self.live.splat(&mut self.rng, x, y, r * 0.6);
        self.pending_noise.push(Noise { x, y, r: self.params.airstrike_noise, kind: NoiseKind::Gunshot });
        self.markers.push(Marker { x, y, t: 120 });
        self.log(format!("AIRSTRIKE HIT ({casualties} CASUALTIES)"));
        casualties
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
        self.update_danger();
        self.timing.danger = ms(t);

        let t = Instant::now();
        self.timing.processed = self.update_agents();
        self.timing.agents = ms(t);

        let t = Instant::now();
        self.separation();
        self.timing.separation = ms(t);

        let mut exits = std::mem::take(&mut self.exits);
        let chassis = &mut self.live.chassis;
        self.agents.compact(
            &mut self.compact_scratch,
            &mut self.compact_remap,
            |g, k| exits.push((g, k)),
            |remap| {
                for ch in chassis.iter_mut() {
                    ch.remap_passengers(remap);
                }
            },
        );
        let ci = self.live.city;
        for (g, k) in exits.drain(..) {
            let edge = self.world.cities[ci].gates[g as usize].edge;
            let forward = self.world.edges[edge].a == ci;
            self.graph.add(edge, forward, (k as usize).min(2), 1.0);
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

        self.update_structures();
        self.update_mycelium();
        self.update_hazards();
        self.update_scent();
        self.update_weather();
        self.update_supply_drops();

        let t = Instant::now();
        if self.tick % SLOW_EVERY == 0 { self.slow_step(); }
        self.timing.slow = ms(t);
        self.timing.total = ms(t_all);
    }

    fn update_structures(&mut self) {
        if self.live.hives.is_empty() && self.live.factories.is_empty() { return; }
        let mut pop = self.faction_counts();
        let alien_cap = self.params.effective_faction_cap(faction::ALIEN);
        let robot_cap = self.params.effective_faction_cap(faction::ROBOT);
        let mut new_aliens = 0usize;
        let mut new_robots = 0usize;
        let gest = self.params.alien_gestation_ticks;
        for i in 0..self.live.hives.len() {
            let h = &mut self.live.hives[i];
            if h.hosts == 0 { continue; }
            h.gestation = h.gestation.saturating_add(1).min(gest);
            if h.gestation >= gest
                && pop[faction::ALIEN as usize] < alien_cap
                && self.agents.len() < POOL
            {
                h.gestation = 0;
                h.hosts -= 1;
                let (hx, hy) = (h.x, h.y);
                let ang = self.rng.angle();
                let ph = self.rng.below(256) as u8;
                let idx = self.agents.push(hx, hy, ALIEN, 0, 0, ang, ph) as usize;
                self.agents.flash[idx] = 6;
                pop[faction::ALIEN as usize] += 1;
                new_aliens += 1;
            }
        }
        let cost = self.params.robot_build_cost;
        let bticks = self.params.robot_build_ticks;
        for i in 0..self.live.factories.len() {
            let f = &mut self.live.factories[i];
            if f.materials < cost { continue; }
            f.progress = f.progress.saturating_add(1).min(bticks);
            if f.progress >= bticks
                && pop[faction::ROBOT as usize] < robot_cap
                && self.agents.len() < POOL
            {
                f.progress = 0;
                f.materials -= cost;
                let (fx, fy) = (f.x, f.y);
                let ang = self.rng.angle();
                let ph = self.rng.below(256) as u8;
                let idx = self.agents.push(fx, fy, ROBOT, 0, 0, ang, ph) as usize;
                self.agents.flash[idx] = 6;
                pop[faction::ROBOT as usize] += 1;
                new_robots += 1;
            }
        }
        if new_aliens > 0 { self.log(format!("HIVE INCUBATED {new_aliens} ALIEN(S)")); }
        if new_robots > 0 { self.log(format!("FACTORY BUILT {new_robots} ROBOT(S)")); }
    }

    /// Coarse-grid mycelium diffusion, fungal tile spreading, and corpse reanimation.
    fn update_mycelium(&mut self) {
        if self.tick % MYCELIUM_EVERY != 0 { return; }
        let w = self.live.dw;
        let has_active = self.live.mycelium_tiles > 0
            || !self.live.corpses.is_empty()
            || self.live.mycelium_coarse.iter().any(|&v| v > 0.05);
        if !has_active { return; }

        // 1. Diffuse & grow coarse fungal density (double-buffered).
        {
            let (src, dst) = (&self.live.mycelium_coarse, &mut self.live.mycelium_coarse_b);
            for y in 0..w {
                for x in 0..w {
                    let c = y * w + x;
                    let v = src[c];
                    let l = if x > 0 { src[c - 1] } else { 0.0 };
                    let r = if x + 1 < w { src[c + 1] } else { 0.0 };
                    let u = if y > 0 { src[c - w] } else { 0.0 };
                    let dn = if y + 1 < w { src[c + w] } else { 0.0 };
                    let nmax = l.max(r).max(u).max(dn);
                    let next = if v > 0.05 {
                        (v * 0.94 + (l + r + u + dn) * 0.04 + 0.025).min(1.0)
                    } else if nmax > 0.35 {
                        (nmax * 0.35).min(1.0)
                    } else {
                        v * 0.9
                    };
                    dst[c] = next;
                }
            }
        }
        std::mem::swap(&mut self.live.mycelium_coarse, &mut self.live.mycelium_coarse_b);

        // 2. Convert up to 2 walkable tiles per active coarse cell into MYCELIUM.
        let spread_th = self.params.mycelium_spread_thresh;
        let max_tiles = self.params.max_mycelium_tiles;
        let tiles_per_cell = (DANGER_CELL / TILE) as i32;
        if self.live.mycelium_tiles < max_tiles && tiles_per_cell > 0 {
            let s = self.live.s as i32;
            let mut added = 0usize;
            for cy in 0..w {
                if self.live.mycelium_tiles >= max_tiles { break; }
                for cx in 0..w {
                    if self.live.mycelium_tiles >= max_tiles { break; }
                    let val = self.live.mycelium_coarse[cy * w + cx];
                    if val < spread_th { continue; }
                    let bx = cx as i32 * tiles_per_cell;
                    let by = cy as i32 * tiles_per_cell;
                    let mut stamped_here = 0usize;
                    for _ in 0..4 {
                        if stamped_here >= 2 || self.live.mycelium_tiles >= max_tiles { break; }
                        let lx = bx + self.rng.below(tiles_per_cell as u32) as i32;
                        let ly = by + self.rng.below(tiles_per_cell as u32) as i32;
                        if lx < 0 || ly < 0 || lx >= s || ly >= s { continue; }
                        let li = (ly * s + lx) as usize;
                        if self.live.walk[li] == 0 || self.live.tiles[li] == tile::MYCELIUM { continue; }
                        if self.live.tile_flags[li] & tile_flag::PROTECTED != 0 { continue; }
                        self.live.set_tile(li, tile::MYCELIUM);
                        self.live.mycelium_tiles += 1;
                        stamped_here += 1;
                        added += 1;
                    }
                    if added >= 64 { break; }
                }
            }
        }

        // 3. Decay corpses and reanimate those resting on mycelium into spore-walkers.
        let mut myc_pop = self.faction_count(faction::MYCELIUM);
        let myc_cap = self.params.effective_faction_cap(faction::MYCELIUM);
        let (ox, oy) = (self.live.ox as f32 * TILE, self.live.oy as f32 * TILE);
        let inv = 1.0 / DANGER_CELL;
        let m = w as i32 - 1;
        let mut reanimated = 0usize;
        let mut idx = 0usize;
        while idx < self.live.corpses.len() {
            let corpse = self.live.corpses[idx];
            if corpse.ttl <= MYCELIUM_EVERY as u16 {
                self.live.corpses.swap_remove(idx);
                continue;
            }
            let cx = (((corpse.x - ox) * inv) as i32).clamp(0, m) as usize;
            let cy = (((corpse.y - oy) * inv) as i32).clamp(0, m) as usize;
            let li = self.live.local_tile(corpse.x, corpse.y);
            let on_myc = self.live.tiles[li] == tile::MYCELIUM || self.live.mycelium_coarse[cy * w + cx] >= 0.25;
            if on_myc && myc_pop < myc_cap && self.agents.len() < POOL {
                self.live.corpses.swap_remove(idx);
                let h = self.rng.angle();
                let ph = self.rng.below(256) as u8;
                let ni = self.agents.push(corpse.x, corpse.y, MYCELIUM, 0, 0, h, ph) as usize;
                self.agents.behavior[ni] = state::S_SHAMBLE;
                self.agents.ammo[ni] = self.params.spore_hp;
                self.agents.flash[ni] = 6;
                myc_pop += 1;
                reanimated += 1;
                continue;
            }
            self.live.corpses[idx].ttl -= MYCELIUM_EVERY as u16;
            idx += 1;
        }
        if reanimated > 0 {
            self.log(format!("MYCELIUM REANIMATED {reanimated} SPORE-WALKER(S)"));
        }
    }

    /// Active fire TTL/spread/damage and temporary Hazmat quarantine barrier expiry.
    /// Zero allocations; runs every `HAZARD_EVERY` ticks.
    fn update_hazards(&mut self) {
        if self.tick % HAZARD_EVERY != 0 { return; }
        let s = self.live.s as i32;
        let (ox, oy) = (self.live.ox as f32 * TILE, self.live.oy as f32 * TILE);
        // 1. Decay & extinguish expired fires, burn non-Hazmat agents standing on fire,
        //    and occasionally spread to one adjacent walkable tile.
        let mut idx = 0usize;
        let mut spread_li: Option<usize> = None;
        while idx < self.live.fires.len() {
            let fc = self.live.fires[idx];
            if fc.ttl <= HAZARD_EVERY as u16 {
                self.live.fires.swap_remove(idx);
                if self.live.tiles[fc.li as usize] == tile::FIRE {
                    self.live.set_tile(fc.li as usize, fc.prev_tile);
                }
                continue;
            }
            self.live.fires[idx].ttl -= HAZARD_EVERY as u16;
            let li = fc.li as usize;
            let lx = (li % self.live.s) as i32;
            let ly = (li / self.live.s) as i32;
            let fx = ox + (lx as f32 + 0.5) * TILE;
            let fy = oy + (ly as f32 + 0.5) * TILE;
            // Light contact damage for non-Hazmat agents directly on the burning tile.
            let g = &self.live.grid;
            let (gx, gy) = g.cell_xy(fx, fy);
            let a = &mut self.agents;
            for &j in g.cell(gx, gy) {
                let j = j as usize;
                if j >= a.len() || a.flags[j] & (flag::DEAD | flag::EXITED) != 0 { continue; }
                let k = a.kind[j];
                if k == HAZMAT || k == TENTACLE { continue; }
                if (a.x[j] - fx).abs() <= TILE * 0.65 && (a.y[j] - fy).abs() <= TILE * 0.65 {
                    if a.hit[j] == 0 {
                        a.hit[j] = 8;
                        if matches!(k, ALIEN | ROBOT | MYCELIUM | SCAVENGER | RIOT_POLICE | WILDLIFE) {
                            if a.ammo[j] > 1 { a.ammo[j] -= 1; } else { a.flags[j] |= flag::DEAD; }
                        } else if self.rng.f32() < 0.08 {
                            a.flags[j] |= flag::DEAD;
                        }
                    }
                }
            }
            // Occasional slow spread (at most 1 new tile per hazard tick).
            if spread_li.is_none() && self.live.fires.len() < MAX_FIRES && self.rng.f32() < 0.012 {
                let dir = self.rng.below(4) as usize;
                const D4: [(i32, i32); 4] = [(0, -1), (1, 0), (0, 1), (-1, 0)];
                let (nx, ny) = (lx + D4[dir].0, ly + D4[dir].1);
                if nx >= 0 && ny >= 0 && nx < s && ny < s {
                    let nli = (ny * s + nx) as usize;
                    let nt = self.live.tiles[nli];
                    if self.live.walk[nli] != 0 && nt != tile::FIRE && nt != tile::SEWER && nt != tile::GATE
                        && self.live.tile_flags[nli] & tile_flag::PROTECTED == 0
                    {
                        spread_li = Some(nli);
                    }
                }
            }
            idx += 1;
        }
        if let Some(nli) = spread_li {
            let prev = self.live.tiles[nli];
            self.live.set_tile(nli, tile::FIRE);
            self.live.fires.push(FireCell { li: nli as u32, ttl: self.params.fire_ttl, prev_tile: prev });
        }

        // 2. Expire temporary Hazmat quarantine barriers and trigger localized flow-field update.
        let mut qidx = 0usize;
        while qidx < self.live.quarantines.len() {
            let qc = self.live.quarantines[qidx];
            if qc.ttl <= HAZARD_EVERY as u16 {
                self.live.quarantines.swap_remove(qidx);
                if self.live.tiles[qc.li as usize] == tile::QUARANTINE {
                    self.live.set_tile(qc.li as usize, qc.prev_tile);
                }
                continue;
            }
            self.live.quarantines[qidx].ttl -= HAZARD_EVERY as u16;
            qidx += 1;
        }

        // 3. Expire temporary Mime invisible-wall blockers and restore underlying tile.
        let mut midx = 0usize;
        while midx < self.live.mime_boxes.len() {
            let mc = self.live.mime_boxes[midx];
            if mc.ttl <= HAZARD_EVERY as u16 {
                self.live.mime_boxes.swap_remove(midx);
                if self.live.tiles[mc.li as usize] == tile::MIME_BOX {
                    self.live.set_tile(mc.li as usize, mc.prev_tile);
                }
                continue;
            }
            self.live.mime_boxes[midx].ttl -= HAZARD_EVERY as u16;
            midx += 1;
        }
    }

    /// Coarse scent grid for wildlife pack scavenging (corpses + wounded/bleeding prey).
    /// Zero allocations; runs every `SCENT_EVERY` ticks.
    fn update_scent(&mut self) {
        if self.tick % SCENT_EVERY != 0 { return; }
        let w = self.live.dw;
        let has_scent = !self.live.corpses.is_empty() || self.live.scent.iter().any(|&v| v > 0.02);
        if !has_scent { return; }
        {
            let (src, dst) = (&self.live.scent, &mut self.live.scent_b);
            for y in 0..w {
                for x in 0..w {
                    let c = y * w + x;
                    let v = src[c];
                    let l = if x > 0 { src[c - 1] } else { v };
                    let r = if x + 1 < w { src[c + 1] } else { v };
                    let u = if y > 0 { src[c - w] } else { v };
                    let dn = if y + 1 < w { src[c + w] } else { v };
                    dst[c] = (v * 0.62 + (l + r + u + dn) * 0.095) * 0.92;
                }
            }
        }
        let (ox, oy) = (self.live.ox as f32 * TILE, self.live.oy as f32 * TILE);
        let inv = 1.0 / DANGER_CELL;
        let m = w as i32 - 1;
        for corpse in &self.live.corpses {
            let cx = (((corpse.x - ox) * inv) as i32).clamp(0, m) as usize;
            let cy = (((corpse.y - oy) * inv) as i32).clamp(0, m) as usize;
            self.live.scent_b[cy * w + cx] = (self.live.scent_b[cy * w + cx] + 1.5).min(6.0);
        }
        let a = &self.agents;
        for k in 0..a.len() {
            if a.hit[k] == 0 || a.flags[k] & (flag::DEAD | flag::EXITED) != 0 { continue; }
            if !matches!(a.kind[k], HUMAN | INFECTED | ZOMBIE | CULTIST | ARMY | SCAVENGER | HAZMAT | RIOT_POLICE) { continue; }
            let cx = (((a.x[k] - ox) * inv) as i32).clamp(0, m) as usize;
            let cy = (((a.y[k] - oy) * inv) as i32).clamp(0, m) as usize;
            self.live.scent_b[cy * w + cx] = (self.live.scent_b[cy * w + cx] + 0.35).min(6.0);
        }
        std::mem::swap(&mut self.live.scent, &mut self.live.scent_b);
    }

    fn update_weather(&mut self) {
        if !self.params.weather_enabled || self.weather_locked { return; }
        if self.weather_timer > 0 {
            self.weather_timer -= 1;
            return;
        }
        let next = self.weather.next();
        self.set_weather(next, false);
    }

    fn update_supply_drops(&mut self) {
        if self.params.supply_drop_interval > 0 && self.tick > 0 && self.tick % self.params.supply_drop_interval == 0 {
            let c = &self.world.cities[self.live.city];
            let margin = 12i32;
            let span = (c.s - margin * 2).max(1) as u32;
            let x = (c.x + margin + self.rng.below(span) as i32) as f32 * TILE;
            let y = (c.y + margin + self.rng.below(span) as i32) as f32 * TILE;
            self.drop_supply(x, y);
        }
        if self.supply_drops.is_empty() { return; }
        let r = self.params.supply_radius;
        let r2 = r * r;
        let mut drops = std::mem::take(&mut self.supply_drops);
        for d in drops.iter_mut() {
            d.ttl = d.ttl.saturating_sub(1);
            if d.ttl == 0 || d.charges == 0 { continue; }
            let mut pickups = 0u64;
            let a = &mut self.agents;
            self.live.grid.for_within(d.x, d.y, r, |j| {
                if d.charges == 0 { return false; }
                let j = j as usize;
                if j >= a.len() || a.kind[j] != HUMAN || a.flags[j] & (flag::DEAD | flag::EXITED) != 0 {
                    return true;
                }
                let dx = a.x[j] - d.x;
                let dy = a.y[j] - d.y;
                if dx * dx + dy * dy > r2 { return true; }
                let needs = a.flags[j] & flag::ARMED == 0 || a.ammo[j] < 16;
                if needs {
                    a.flags[j] |= flag::ARMED;
                    a.ammo[j] = 20;
                    d.charges -= 1;
                    pickups += 1;
                }
                d.charges > 0
            });
            self.supply_pickups += pickups;
        }
        drops.retain(|d| d.ttl > 0 && d.charges > 0);
        self.supply_drops = drops;
    }

    /// Flow fields. Hunt (every 16 ticks) and threat (every 8) compare per-chunk source
    /// signatures and wall changes with their last rebuild: nothing changed → skip; a small
    /// share of chunks → synchronous regional rebuild of those chunks plus a cap-wide halo;
    /// otherwise a full rebuild, time-sliced across ticks. Evacuation and shelter only
    /// change with tiles (barricaded doors, smashed barricades) and rebuild when that
    /// happens. Rally rebuilds when holdouts fill up or tiles change.
    fn update_fields(&mut self) {
        let start_hunt = self.live.hunt.idle() && self.tick % 16 == 0;
        let start_threat = self.live.threat.idle() && self.tick % 8 == 4;
        for (go, want) in [(start_hunt, HUMAN), (start_threat, ZOMBIE)] {
            if !go { continue; }
            self.scratch.clear();
            for k in 0..self.agents.len() {
                let ak = self.agents.kind[k];
                let hit = if want == HUMAN { ak == HUMAN } else { ak >= ZOMBIE };
                if hit {
                    self.scratch.push(self.live.local_tile(self.agents.x[k], self.agents.y[k]) as u32);
                }
            }
            let s = self.live.s;
            let Live { hunt, threat, walk, hunt_dirty, threat_dirty, .. } = &mut self.live;
            // Hunt: zombies descend toward healthy humans. Threat: humans flee zombies.
            let (field, tracker, cap, ascend) = if want == HUMAN { (hunt, hunt_dirty, HUNT_CAP, false) } else { (threat, threat_dirty, THREAT_CAP, true) };
            let share = if self.params.regional_fields { tracker.diff(s, &self.scratch, cap) } else { 1.0 };
            if share == 0.0 {
                tracker.counts[0] += 1;
            } else if share > REGION_MAX {
                tracker.counts[2] += 1;
                field.begin(walk, self.scratch.iter().copied(), cap, ascend);
            } else {
                tracker.counts[1] += 1;
                field.rebuild_region(walk, tracker, &self.scratch, cap, ascend);
            }
        }
        let tick = self.tick;
        let live = &mut self.live;
        // Shelter sources (indoor floor) only change where tiles change, so the dirty chunks
        // are the changed chunks and only their indoor tiles need listing.
        if live.shelter_stale && live.shelter.idle() {
            live.shelter_stale = false;
            let share = live.shelter_dirty.diff_walls(SHELTER_CAP);
            if share > 0.0 {
                let s = live.s;
                self.scratch.clear();
                for li in live.shelter_dirty.masked_tiles(s, s) {
                    if live.indoor(li) { self.scratch.push(li as u32); }
                }
                let Live { shelter, shelter_dirty, walk, .. } = live;
                shelter_dirty.counts[1] += 1;
                shelter.rebuild_region(walk, shelter_dirty, &self.scratch, SHELTER_CAP, false);
            }
        }
        let Live { hunt, threat, rally, evac, shelter, walk, rally_dirty, rally_sources, evac_stale, evac_sources, .. } = live;
        if *rally_dirty && rally.idle() {
            rally.begin(walk, rally_sources.iter().copied(), RALLY_CAP, false);
            *rally_dirty = false;
        }
        // Uncapped: a blocked or opened door can change paths across the whole city, so it
        // is a full (time-sliced) rebuild, batched to at most once every 5 s. Doors being
        // barricaded rarely change street routes to the gates, so a short lag is harmless.
        if *evac_stale && evac.idle() && tick % EVAC_REBUILD_EVERY == 0 {
            evac.begin(walk, evac_sources.iter().copied(), UNREACHED - 1, false);
            *evac_stale = false;
        }
        hunt.work(walk, FIELD_BUDGET);
        threat.work(walk, FIELD_BUDGET);
        rally.work(walk, FIELD_BUDGET);
        evac.work(walk, FIELD_BUDGET);
        shelter.work(walk, FIELD_BUDGET);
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
            let full = live.cell_full[live.grid.cell_index(i)];
            if !full && (tick as u32).wrapping_add(a.phase[i] as u32) % LOD_STRIDE != 0 { continue; }
            let st = if full { 1 } else { LOD_STRIDE as u8 };
            a.flash[i] = a.flash[i].saturating_sub(st);
            a.hit[i] = a.hit[i].saturating_sub(st);
            a.cool[i] = a.cool[i].saturating_sub(st);
            a.ability[i] = a.ability[i].saturating_sub(st as u16);
            if a.disguise[i] > 1 {
                a.disguise[i] = (a.disguise[i].saturating_sub(st as u16)).max(1);
            }
            a.exposure[i] = a.exposure[i].saturating_sub(st as u16);
            let ci = a.chassis[i];
            if ci != u16::MAX {
                if let Some(ch) = live.chassis.get_mut(ci as usize) {
                    ch.ram_cool = ch.ram_cool.saturating_sub(st);
                }
            }
            a.flags[i] &= !(flag::MOVING | flag::FAST);
            // Lifecycle FSM: INFECTED → ZOMBIE when the countdown runs out.
            if a.kind[i] == INFECTED {
                if a.timer[i] <= st as u16 {
                    a.kind[i] = ZOMBIE;
                    a.flash[i] = 6;
                    a.flags[i] &= !flag::ARMED;
                    a.behavior[i] = state::Z_WANDER;
                    a.variant[i] = pick_variant(rng.f32(), params);
                    if a.variant[i] == variant::BRUTE { a.ammo[i] = params.brute_hp; }
                    if a.variant[i] == variant::SPRINTER { a.flags[i] |= flag::FAST; }
                    a.leader[i] = NO_AGENT;
                    continue;
                }
                a.timer[i] -= st as u16;
            }
            lists[a.behavior[i] as usize].push(i as u32 | if full { 0 } else { SLOW_BIT });
        }

        let night = self.night();
        let weather = self.weather;
        let faction_pop = self.faction_counts();
        // The cult stops converting at the lower of its shrine-backed congregation cap and its
        // faction population budget. Conversions bypass spawn budgets, so without this the
        // cult snowballs through the whole city.
        let cult_cap = (self.params.cult_base_cap + self.params.cult_cap_per_shrine * self.live.shrines.len())
            .min(self.params.effective_faction_cap(faction::CULT));
        let cult_room = faction_pop[faction::CULT as usize] < cult_cap;
        let Sim { agents, live, rng, params, tracers, flares, lists, pending_noise, pending_events, pending_deploys, pending_blob_splits, pending_corpses, pending_tourists, .. } = self;
        pending_deploys.clear();
        pending_blob_splits.clear();
        pending_corpses.clear();
        pending_tourists.clear();
        let mut c = Ctx { a: agents, live, rng, p: params, tracers, flares: &flares[..], noise: pending_noise, events: pending_events, deploys: pending_deploys, blob_splits: pending_blob_splits, corpses_out: pending_corpses, tourists_out: pending_tourists, faction_pop, tick, night, weather, cult_room };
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
                state::H_RALLY => for &w in list { c.h_rally(w) },
                state::H_HOLD => for &w in list { c.h_hold(w) },
                state::H_FORTIFY => for &w in list { c.h_fortify(w) },
                state::H_LEAD => for &w in list { c.h_lead(w) },
                state::H_FOLLOW => for &w in list { c.h_follow(w) },
                state::Z_SIEGE => for &w in list { c.z_siege(w) },
                state::Z_BASH => for &w in list { c.z_bash(w) },
                state::H_CONCEAL => for &w in list { c.h_conceal(w) },
                state::H_QUEUE => for &w in list { c.h_queue(w) },
                state::H_GUARD => for &w in list { c.h_sentry(w) },
                state::H_SHELTER => for &w in list { c.h_shelter(w) },
                state::H_CAPTURED => for &w in list { c.h_captured(w) },
                state::C_PATROL => for &w in list { c.c_patrol(w) },
                state::C_APPROACH => for &w in list { c.c_approach(w) },
                state::C_CONVERT => for &w in list { c.c_convert(w) },
                state::C_GATHER => for &w in list { c.c_gather(w) },
                state::C_RETREAT => for &w in list { c.c_retreat(w) },
                state::C_FIGHT => for &w in list { c.c_fight(w) },
                state::C_EVADE => for &w in list { c.c_evade(w) },
                state::C_SCATTER => for &w in list { c.c_scatter(w) },
                state::A_LURK => for &w in list { c.a_lurk(w) },
                state::A_AMBUSH => for &w in list { c.a_ambush(w) },
                state::A_CARRY => for &w in list { c.a_carry(w) },
                state::A_DELIVER => for &w in list { c.a_deliver(w) },
                state::A_BUILD_HIVE => for &w in list { c.a_build_hive(w) },
                state::A_DEFEND => for &w in list { c.a_defend(w) },
                state::R_SCOUT => for &w in list { c.r_scout(w) },
                state::R_HARVEST => for &w in list { c.r_harvest(w) },
                state::R_RETURN => for &w in list { c.r_return(w) },
                state::R_BUILD => for &w in list { c.r_build(w) },
                state::R_ELIMINATE => for &w in list { c.r_eliminate(w) },
                state::M_PATROL => for &w in list { c.m_patrol(w) },
                state::M_ADVANCE => for &w in list { c.m_advance(w) },
                state::M_SUPPRESS => for &w in list { c.m_suppress(w) },
                state::M_REGROUP => for &w in list { c.m_regroup(w) },
                state::M_RTB => for &w in list { c.m_rtb(w) },
                state::M_ENGAGE => for &w in list { c.m_engage(w) },
                state::M_DEPLOY => for &w in list { c.m_deploy(w) },
                state::T_DORMANT => for &w in list { c.t_dormant(w) },
                state::T_SENSE => for &w in list { c.t_sense(w) },
                state::T_ERUPT => for &w in list { c.t_erupt(w) },
                state::T_SWEEP => for &w in list { c.t_sweep(w) },
                state::T_DRAG => for &w in list { c.t_drag(w) },
                state::T_RETRACT => for &w in list { c.t_retract(w) },
                state::B_OOZE => for &w in list { c.b_ooze(w) },
                state::B_ENGULF => for &w in list { c.b_engulf(w) },
                state::B_DIGEST => for &w in list { c.b_digest(w) },
                state::B_SPLIT => for &w in list { c.b_split(w) },
                state::S_SHAMBLE => for &w in list { c.s_shamble(w) },
                state::S_INFECT => for &w in list { c.s_infect(w) },
                state::S_BLOOM => for &w in list { c.s_bloom(w) },
                state::HZ_PATROL => for &w in list { c.hz_patrol(w) },
                state::HZ_EXTINGUISH => for &w in list { c.hz_extinguish(w) },
                state::HZ_QUARANTINE => for &w in list { c.hz_quarantine(w) },
                state::HZ_RESCUE => for &w in list { c.hz_rescue(w) },
                state::HZ_RETREAT => for &w in list { c.hz_retreat(w) },
                state::SC_SCOUT => for &w in list { c.sc_scout(w) },
                state::SC_LOOT => for &w in list { c.sc_loot(w) },
                state::SC_HOARD => for &w in list { c.sc_hoard(w) },
                state::SC_FLEE => for &w in list { c.sc_flee(w) },
                state::RP_HOLD => for &w in list { c.rp_hold(w) },
                state::RP_PUSH => for &w in list { c.rp_push(w) },
                state::RP_REFORM => for &w in list { c.rp_reform(w) },
                state::WL_ROAM => for &w in list { c.wl_roam(w) },
                state::WL_SCAVENGE => for &w in list { c.wl_scavenge(w) },
                state::WL_FLANK => for &w in list { c.wl_flank(w) },
                state::WL_FLEE => for &w in list { c.wl_flee(w) },
                state::RT_CRUISE => for &w in list { c.rt_cruise(w) },
                state::RT_PANIC_RAM => for &w in list { c.rt_panic_ram(w) },
                state::RT_ABANDONED => for &w in list { c.rt_abandoned(w) },
                state::PG_ROOST => for &w in list { c.pg_roost(w) },
                state::PG_FLOCK => for &w in list { c.pg_flock(w) },
                state::PG_STARTLED => for &w in list { c.pg_startled(w) },
                state::TB_ROUTE => for &w in list { c.tb_route(w) },
                state::TB_DROPOFF => for &w in list { c.tb_dropoff(w) },
                state::TB_LOOP_RESET => for &w in list { c.tb_loop_reset(w) },
                state::MM_SNEAK => for &w in list { c.mm_sneak(w) },
                state::MM_BOX => for &w in list { c.mm_box(w) },
                state::MM_HIJACK => for &w in list { c.mm_hijack(w) },
                state::MM_DRIVE => for &w in list { c.mm_drive(w) },
                state::MM_FLEE => for &w in list { c.mm_flee(w) },
                _ => unreachable!("unknown behaviour state {s}"),
            }
        }
        // Apply deferred infantry deployments from Army vehicles (outside the borrow of Ctx).
        if !self.pending_deploys.is_empty() {
            let mut army_budget = self.remaining_faction_budget(faction::ARMY);
            let mut deploys = std::mem::take(&mut self.pending_deploys);
            for (dx, dy, home) in deploys.drain(..) {
                if army_budget == 0 || self.agents.len() >= POOL { break; }
                if self.live.free(dx, dy) {
                    let h = self.rng.angle();
                    let ph = self.rng.below(256) as u8;
                    let idx = self.agents.push(dx, dy, ARMY, flag::ARMED, 0, h, ph) as usize;
                    self.agents.variant[idx] = variant::ARMY_INFANTRY;
                    self.agents.ammo[idx] = self.params.army_ammo;
                    self.agents.home[idx] = home;
                    self.agents.behavior[idx] = state::M_ADVANCE;
                    army_budget -= 1;
                }
            }
            self.pending_deploys = deploys;
        }
        if !self.pending_blob_splits.is_empty() {
            let mut splits = std::mem::take(&mut self.pending_blob_splits);
            for (bx, by, mass) in splits.drain(..) {
                self.spawn_blob(bx, by, mass);
            }
            self.pending_blob_splits = splits;
        }
        if !self.pending_corpses.is_empty() {
            let mut new_corpses = std::mem::take(&mut self.pending_corpses);
            let ttl = self.params.corpse_ttl;
            for (cx, cy) in new_corpses.drain(..) {
                if self.live.corpses.len() >= MAX_CORPSES {
                    self.live.corpses.swap_remove(0);
                }
                self.live.corpses.push(Corpse { x: cx, y: cy, ttl });
            }
            self.pending_corpses = new_corpses;
        }
        if !self.pending_tourists.is_empty() {
            let mut civ_budget = self.remaining_faction_budget(faction::CIVILIAN);
            let mut new_tourists = std::mem::take(&mut self.pending_tourists);
            for (tx, ty) in new_tourists.drain(..) {
                if civ_budget == 0 || self.agents.len() >= POOL { break; }
                if let Some((sx, sy)) = self.nearest_walkable(tx, ty) {
                    let h = self.rng.angle();
                    let ph = self.rng.below(256) as u8;
                    let idx = self.agents.push(sx, sy, HUMAN, 0, 0, h, ph) as usize;
                    self.agents.behavior[idx] = state::H_WANDER;
                    self.agents.state_t[idx] = 90;
                    civ_budget -= 1;
                }
            }
            self.pending_tourists = new_tourists;
        }
        if !self.pending_events.is_empty() {
            let mut events = std::mem::take(&mut self.pending_events);
            for e in events.drain(..) { self.log(e); }
            self.pending_events = events;
        }
        processed
    }

    /// Deliver last tick's noises: every zombie in range that isn't busy (chasing,
    /// feeding, screaming) switches to INVESTIGATE with the noise as its goal.
    /// Event-driven: one grid sweep per noise, instead of every zombie polling every tick.
    fn hear_noises(&mut self) {
        if self.pending_noise.is_empty() { return; }
        let mut noises = std::mem::take(&mut self.pending_noise);
        let reach = self.noise_mult();
        let Sim { agents: a, live, rng, params: p, ripples, noise_count, .. } = self;
        for n in noises.iter_mut() {
            n.r *= reach;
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
                        if j >= a.len() || a.flags[j] & (flag::DEAD | flag::EXITED) != 0 { continue; }
                        if (a.x[j] - n.x).powi(2) + (a.y[j] - n.y).powi(2) > r2 { continue; }
                        if a.kind[j] == TENTACLE {
                            if a.behavior[j] == state::T_DORMANT && a.ability[j] == 0 {
                                a.behavior[j] = state::T_SENSE;
                                a.state_t[j] = p.tentacle_sense_ticks;
                                a.goal_x[j] = n.x;
                                a.goal_y[j] = n.y;
                            }
                            continue;
                        }
                        if a.kind[j] == WILDLIFE {
                            if a.behavior[j] == state::WL_ROAM {
                                a.behavior[j] = state::WL_SCAVENGE;
                                a.goal_x[j] = n.x;
                                a.goal_y[j] = n.y;
                                a.state_t[j] = 90;
                            }
                            continue;
                        }
                        if a.kind[j] == PIGEONS {
                            if matches!(n.kind, NoiseKind::Gunshot | NoiseKind::Bash)
                                && matches!(a.behavior[j], state::PG_ROOST | state::PG_FLOCK)
                            {
                                a.behavior[j] = state::PG_STARTLED;
                                a.state_t[j] = p.pigeon_startle_ticks;
                                let (dx, dy) = (a.x[j] - n.x, a.y[j] - n.y);
                                a.heading[j] = if dx * dx + dy * dy > 1e-4 { dy.atan2(dx) } else { rng.angle() };
                            }
                            continue;
                        }
                        if a.kind[j] == ROGUE_TRAFFIC {
                            if matches!(n.kind, NoiseKind::Gunshot | NoiseKind::Bash) && a.behavior[j] == state::RT_CRUISE {
                                a.behavior[j] = state::RT_PANIC_RAM;
                                a.state_t[j] = 90;
                            }
                            continue;
                        }
                        if a.kind[j] != ZOMBIE { continue; }
                        if !matches!(a.behavior[j], state::Z_WANDER | state::Z_HUNT | state::Z_LURED | state::Z_INVESTIGATE | state::Z_SIEGE) { continue; }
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

    /// Coarse danger grid, every DANGER_EVERY ticks: decay + 5-point diffusion into the back
    /// buffer, then deposits (zombies by state, civilians who are actually fleeing), swap.
    /// Only civilians who have seen a threat deposit, so fear spreads without feeding on
    /// itself.
    fn update_danger(&mut self) {
        if self.tick % DANGER_EVERY != 0 { return; }
        let Sim { agents: a, live, .. } = self;
        let w = live.dw;
        {
            let (d, b) = (&live.danger, &mut live.danger_b);
            for y in 0..w {
                for x in 0..w {
                    let c = y * w + x;
                    let v = d[c];
                    let l = if x > 0 { d[c - 1] } else { v };
                    let r = if x + 1 < w { d[c + 1] } else { v };
                    let u = if y > 0 { d[c - w] } else { v };
                    let dn = if y + 1 < w { d[c + w] } else { v };
                    b[c] = (v * 0.6 + (l + r + u + dn) * 0.1) * DANGER_DECAY;
                }
            }
        }
        let (ox, oy) = (live.ox as f32 * TILE, live.oy as f32 * TILE);
        let inv = 1.0 / DANGER_CELL;
        let m = w as i32 - 1;
        for k in 0..a.len() {
            let amount = match (a.kind[k], a.behavior[k]) {
                (ZOMBIE, state::Z_SCREAM) => 4.0,
                (ZOMBIE, _) if a.variant[k] == variant::BRUTE => 2.0,
                (ZOMBIE, state::Z_WANDER) => 0.5,
                (CULTIST, _) if a.disguise[k] > 0 => 0.0,
                (TENTACLE, state::T_DORMANT) => 0.0,
                (TENTACLE, _) => 1.5,
                (BLOB, _) => 2.0,
                (MYCELIUM, _) => 0.8,
                (WILDLIFE, _) => 0.5,
                (HAZMAT | SCAVENGER | RIOT_POLICE, _) => 0.0,
                (PIGEONS, state::PG_STARTLED) => self.params.pigeon_panic_deposit,
                (PIGEONS, _) => 0.0,
                (ROGUE_TRAFFIC, state::RT_PANIC_RAM) => 2.0,
                (ROGUE_TRAFFIC | TOURIST_BUS | MIMES, _) => 0.0,
                (ZOMBIE | CULTIST | ALIEN | ROBOT, _) => 1.0,
                (ARMY, _) => 0.0,
                (_, state::H_FLEE | state::H_AVOID | state::H_GRABBED | state::H_CAPTURED) => 0.4,
                _ => 0.0,
            };
            if amount == 0.0 { continue; }
            let amount = amount * (DANGER_EVERY as f32 * 0.5);
            let cx = (((a.x[k] - ox) * inv) as i32).clamp(0, m) as usize;
            let cy = (((a.y[k] - oy) * inv) as i32).clamp(0, m) as usize;
            live.danger_b[cy * w + cx] += amount;
        }
        let myc_panic = self.params.mycelium_panic_deposit;
        for c in 0..(w * w) {
            let mv = live.mycelium_coarse[c];
            if mv > 0.05 {
                live.danger_b[c] += mv * myc_panic;
            }
        }
        for fc in &live.fires {
            let lx = (fc.li as usize % live.s) as f32;
            let ly = (fc.li as usize / live.s) as f32;
            let cx = ((lx * TILE * inv) as i32).clamp(0, m) as usize;
            let cy = ((ly * TILE * inv) as i32).clamp(0, m) as usize;
            live.danger_b[cy * w + cx] += 1.5;
        }
        let rp_sup = self.params.riot_panic_suppress;
        for k in 0..a.len() {
            if a.kind[k] == RIOT_POLICE && matches!(a.behavior[k], state::RP_HOLD | state::RP_PUSH) {
                let cx = (((a.x[k] - ox) * inv) as i32).clamp(0, m) as usize;
                let cy = (((a.y[k] - oy) * inv) as i32).clamp(0, m) as usize;
                let cell = &mut live.danger_b[cy * w + cx];
                *cell = (*cell - rp_sup).max(0.0);
            }
        }
        std::mem::swap(&mut live.danger, &mut live.danger_b);
        // Mask = cells above danger_min, dilated by one cell: a horizontal pass into the
        // back buffer (reused as scratch), then a vertical pass.
        let th = self.params.danger_min;
        let (d, row, mask) = (&live.danger, &mut live.danger_b, &mut live.danger_mask);
        for y in 0..w {
            for x in 0..w {
                let c = y * w + x;
                let hot = d[c] > th || (x > 0 && d[c - 1] > th) || (x + 1 < w && d[c + 1] > th);
                row[c] = hot as u8 as f32;
            }
        }
        for y in 0..w {
            for x in 0..w {
                let c = y * w + x;
                mask[c] = (row[c] > 0.0 || (y > 0 && row[c - w] > 0.0) || (y + 1 < w && row[c + w] > 0.0)) as u8;
            }
        }
    }

    /// Crowd separation for on-screen (full-rate) districts: positional separation, Jacobi
    /// style. (Off-screen crowds are handled by the crush slowdown in `Ctx::mv`.)
    ///
    /// - Positional separation, Jacobi style. Each
    ///   agent gathers up to SEP_CONTACTS overlapping neighbours from the grid and moves
    ///   its share of each penetration along the pair normal plus a small right-hand
    ///   tangential slide, so head-on crowds flow past each other instead of deadlocking.
    ///   Corrections are collected first and applied after the pass through wall-sliding
    ///   moves (deterministic, at most SEP_MAX units per pass, no tunnelling). A second
    ///   pass runs only for agents that still had contacts in the first.
    ///
    /// Feeding zombies and their victims are pinned (infinite mass: they push, they
    /// aren't pushed); Brutes count triple.
    fn separation(&mut self) {
        let Sim { agents: a, live, sep_list, sep_cx, sep_cy, .. } = self;
        let n = a.len();
        let g = &live.grid;
        sep_list.clear();
        let pinned = |k: usize| matches!(a.behavior[k], state::H_GRABBED | state::Z_FEED | state::H_CAPTURED) || a.kind[k] == TENTACLE || a.kind[k] == PIGEONS;
        let inv_mass = |k: usize| -> f32 {
            if pinned(k) { 0.0 }
            else if a.kind[k] == BLOB { 1.0 / 6.0 }
            else if a.kind[k] == RIOT_POLICE { 1.0 / 3.0 }
            else if a.kind[k] == ZOMBIE && a.variant[k] == variant::BRUTE { 1.0 / 3.0 }
            else { 1.0 }
        };
        // On-screen cells feed the positional work list (off-screen crowds are handled by
        // the crush slowdown in `Ctx::mv`).
        for cy in 0..g.ch {
            for cx in 0..g.cw {
                if !live.cell_full[cy * g.cw + cx] { continue; }
                for &i in g.cell(cx, cy) {
                    let i = i as usize;
                    if i < n && a.flags[i] & (flag::DEAD | flag::EXITED) == 0 && !pinned(i) { sep_list.push(i as u32); }
                }
            }
        }
        // Correction buffers stay all-zero between uses (entries are reset after applying),
        // so they only ever grow, never get cleared.
        if sep_cx.len() < n {
            sep_cx.resize(n, 0.0);
            sep_cy.resize(n, 0.0);
        }
        let d2max = SEP_DIST * SEP_DIST;
        for _pass in 0..SEP_PASSES {
            if sep_list.is_empty() { break; }
            let mut touched = 0;
            for w in 0..sep_list.len() {
                let i = sep_list[w] as usize;
                let (x, y) = (a.x[i], a.y[i]);
                let wi = inv_mass(i);
                let (mut cx, mut cy) = (0.0f32, 0.0f32);
                let mut contacts = 0;
                let mut deepest = 0.0f32;
                g.for_within(x, y, SEP_DIST, |j| {
                    let j = j as usize;
                    if j == i || j >= n || a.flags[j] & (flag::DEAD | flag::EXITED) != 0 || a.kind[j] == PIGEONS { return true; }
                    let (dx, dy) = (x - a.x[j], y - a.y[j]);
                    let d2 = dx * dx + dy * dy;
                    if d2 >= d2max { return true; }
                    let (nx, ny, d) = if d2 > 1e-6 {
                        let d = d2.sqrt();
                        (dx / d, dy / d, d)
                    } else {
                        // Coincident: split along a deterministic direction per pair.
                        let ang = i.min(j) as f32 * 2.399_963 + if i < j { 0.0 } else { std::f32::consts::PI };
                        (ang.cos(), ang.sin(), 0.0)
                    };
                    let wj = inv_mass(j);
                    deepest = deepest.max(SEP_DIST - d);
                    let k = (SEP_DIST - d) * SEP_RELAX * wi / (wi + wj);
                    cx += (nx - ny * SEP_SLIDE) * k;
                    cy += (ny + nx * SEP_SLIDE) * k;
                    contacts += 1;
                    contacts < SEP_CONTACTS
                });
                if contacts > 0 {
                    sep_cx[i] = cx;
                    sep_cy[i] = cy;
                    // Only real overlaps (not grazing contacts) earn a second pass.
                    if deepest > SEP_RESOLVED {
                        sep_list[touched] = i as u32;
                        touched += 1;
                    } else {
                        live.try_move(&mut a.x[i], &mut a.y[i], cx.clamp(-SEP_MAX, SEP_MAX), cy.clamp(-SEP_MAX, SEP_MAX));
                        sep_cx[i] = 0.0;
                        sep_cy[i] = 0.0;
                    }
                }
            }
            sep_list.truncate(touched);
            for &i in sep_list.iter() {
                let i = i as usize;
                let (mut cx, mut cy) = (sep_cx[i], sep_cy[i]);
                let m = (cx * cx + cy * cy).sqrt();
                if m > SEP_MAX {
                    cx *= SEP_MAX / m;
                    cy *= SEP_MAX / m;
                }
                live.try_move(&mut a.x[i], &mut a.y[i], cx, cy);
                sep_cx[i] = 0.0;
                sep_cy[i] = 0.0;
            }
        }
    }

    // ---------------------------------------------------------------- slow tick

    fn slow_step(&mut self) {
        let dt = (SLOW_EVERY as f64 * DT) as f32;
        self.recount_live();
        for (k, n) in self.count_guards().into_iter().enumerate() { self.live.checkpoints[k].guards = n; }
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
            let (mut pi, mut pz) = (pk.i, pk.z);
            if dest == live_ci {
                // Arrivals hydrate just inside the gate; people queue for the checkpoint,
                // and anyone bitten on the road is hiding it.
                let (gx, gy) = ((gate.tiles[1].0 - self.live.ox), (gate.tiles[1].1 - self.live.oy));
                let pick = move |r: &mut Rng| (gx + r.below(9) as i32 - 4, gy + r.below(9) as i32 - 4);
                let first = self.agents.len();
                self.spawn_in_tiles(&pick, HUMAN, pk.h);
                self.spawn_in_tiles(&pick, INFECTED, pk.i);
                let people = self.agents.len();
                self.spawn_in_tiles(&pick, ZOMBIE, pk.z);
                for k in first..people {
                    if self.agents.kind[k] == INFECTED { self.agents.flags[k] |= flag::CONCEALED; }
                    if self.live.checkpoints[gi].guards > 0 {
                        self.agents.behavior[k] = state::H_QUEUE;
                        self.agents.state_t[k] = self.params.inspect_ticks;
                        self.agents.gate[k] = gi as u8;
                        self.agents.ability[k] = 1; // inbound
                    }
                }
                self.markers.push(Marker { x: gate.center.0, y: gate.center.1, t: 90 });
            } else {
                // Dormant checkpoint, in aggregate: spot some infected, shoot most zombies,
                // lose a guard now and then.
                if self.guards[dest] >= 1.0 {
                    let caught = (0..pk.i).filter(|_| self.rng.f32() < self.params.detect_concealed).count() as u32;
                    let mut killed = 0;
                    for _ in 0..pk.z {
                        if self.rng.f32() < 0.75 { killed += 1; } else if self.rng.f32() < 0.3 { self.guards[dest] = (self.guards[dest] - 1.0).max(0.0); }
                    }
                    pi -= caught;
                    pz -= killed;
                    if caught + killed > 0 {
                        self.log(format!("{} CHECKPOINT STOPPED {} BITTEN, {} ZOMBIES FROM {}", dname, caught, killed, sname));
                    }
                }
                let b = &mut self.buckets[dest];
                b.h[gate.district] += pk.h as f32;
                b.i[gate.district] += pi as f32;
                b.z[gate.district] += pz as f32;
            }
            if pi + pz > 0 {
                self.log(format!("BREACH {} FROM {}: {} REFUGEES, {} BITTEN, {} ZOMBIES", dname, sname, pk.h, pi, pz));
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
    events: &'a mut Vec<String>,
    deploys: &'a mut Vec<(f32, f32, u16)>,
    blob_splits: &'a mut Vec<(f32, f32, f32)>,
    corpses_out: &'a mut Vec<(f32, f32)>,
    tourists_out: &'a mut Vec<(f32, f32)>,
    faction_pop: [usize; faction::COUNT],
    tick: u64,
    /// 0 day … 1 night.
    night: f32,
    weather: Weather,
    /// False once the cult has reached its congregation cap this tick: no new conversions.
    cult_room: bool,
}

/// Walking pace in a grid cell holding `n` agents (see COMFORT / CRUSH).
#[inline]
pub fn crush_factor(n: usize) -> f32 {
    if n <= COMFORT { 1.0 } else { (1.0 - (n - COMFORT) as f32 / (CRUSH - COMFORT) as f32).max(CRUSH_MIN_SPEED) }
}

fn pick_variant(r: f32, p: &Params) -> u8 {
    if r < p.screamer_frac {
        variant::SCREAMER
    } else if r < p.screamer_frac + p.brute_frac {
        variant::BRUTE
    } else if r < p.screamer_frac + p.brute_frac + p.sprinter_frac {
        variant::SPRINTER
    } else {
        variant::NORMAL
    }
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

    /// Count nearby live civilians (HUMAN/INFECTED) acting as a crowd-shield body-buffer
    /// around agent `j`. Early-exits at 3 for minimal hot-loop cost.
    #[inline]
    fn cultist_crowd_shield(&self, j: usize) -> usize {
        let a = &*self.a;
        let (x, y) = (a.x[j], a.y[j]);
        let mut count = 0usize;
        self.live.grid.for_within(x, y, 8.0, |k| {
            let k = k as usize;
            if k != j
                && k < a.len()
                && matches!(a.kind[k], HUMAN | INFECTED)
                && a.flags[k] & (flag::DEAD | flag::EXITED) == 0
            {
                count += 1;
            }
            count < 3
        });
        count
    }

    /// Disguise, blend-in grace window, and crowd-shielding target acquisition filter.
    /// Armed factions (`ARMY`, `ROBOT`, armed `HUMAN`) cannot instantly lock onto
    /// Civilian-disguised or blend-in-grace Cultists, or exposed Cultists buffered by a crowd.
    #[inline]
    fn can_acquire_target(&self, viewer: usize, target: usize, d2: f32) -> bool {
        let a = &*self.a;
        if a.kind[target] != CULTIST { return true; }
        let vk = a.kind[viewer];
        let is_armed_watcher = vk == ARMY || vk == ROBOT || (vk == HUMAN && a.flags[viewer] & flag::ARMED != 0);
        if !is_armed_watcher { return true; }
        let d = a.disguise[target];
        if d >= 2 { return false; } // active blend-in grace window
        let b = a.behavior[target];
        if d == 1 {
            if matches!(b, state::C_CONVERT | state::C_FIGHT) {
                return true;
            }
            let det = self.p.cult_detect_range;
            return d2 <= det * det && self.cultist_crowd_shield(target) < 2;
        }
        // Even when exposed (`disguise == 0`), a panicked civilian crowd buffers ranged acquisition.
        if d2 > 5.0 * 5.0 && self.cultist_crowd_shield(target) >= 2 {
            return false;
        }
        true
    }

    /// Apply lethal damage to foot agents, or subtract HP from an Army vehicle chassis
    /// (and multi-hit Alien/Robot foot agents using `ammo` as HP).
    #[inline]
    fn damage_agent(&mut self, j: usize, dmg: u16, full: bool) -> bool {
        let ci = self.a.chassis[j];
        if ci != u16::MAX {
            if let Some(ch) = self.live.chassis.get_mut(ci as usize) {
                if ch.alive {
                    if ch.hp > dmg {
                        ch.hp -= dmg;
                        self.a.hit[j] = 6;
                        return false;
                    }
                    ch.hp = 0;
                    ch.alive = false;
                }
            }
        } else if matches!(self.a.kind[j], ALIEN | ROBOT | TENTACLE | MYCELIUM | HAZMAT | SCAVENGER | RIOT_POLICE | WILDLIFE | PIGEONS | MIMES) {
            let d = dmg.min(u8::MAX as u16) as u8;
            if self.a.ammo[j] > d {
                self.a.ammo[j] -= d;
                self.a.hit[j] = 6;
                return false;
            }
            self.a.ammo[j] = 0;
        }
        let dead_kind = self.a.kind[j];
        let (tx, ty) = (self.a.x[j], self.a.y[j]);
        if dead_kind == TENTACLE {
            let hi = self.a.home[j];
            if hi > 0 {
                if let Some(ch) = self.live.tentacles.get_mut(hi as usize - 1) {
                    ch.alive = false;
                    ch.extend = 0.0;
                }
            }
            let p = self.a.partner[j];
            if p != NO_AGENT && (p as usize) < self.a.len() && self.a.behavior[p as usize] == state::H_CAPTURED {
                self.a.partner[p as usize] = NO_AGENT;
                self.a.behavior[p as usize] = if self.a.kind[p as usize] == CULTIST {
                    state::C_PATROL
                } else if self.a.kind[p as usize] == ARMY {
                    state::M_PATROL
                } else {
                    state::H_ALERT
                };
                self.a.state_t[p as usize] = 60;
            }
            self.a.partner[j] = NO_AGENT;
        } else if matches!(dead_kind, HUMAN | INFECTED | ZOMBIE | CULTIST | ALIEN | ARMY | HAZMAT | SCAVENGER | RIOT_POLICE | WILDLIFE | MIMES) {
            self.corpses_out.push((tx, ty));
        }
        self.a.flags[j] |= flag::DEAD;
        if full {
            if ci != u16::MAX && dead_kind != BLOB {
                // A destroyed vehicle leaves a bigger wreck of oil and scrap, not blood.
                self.live.spray(self.rng, tx, ty, 3.0, decal::OIL, decal::SCRAP, 0.4);
            } else {
                self.live.remains(self.rng, tx, ty, 2.0, dead_kind);
            }
        }
        true
    }

    /// Nearest live agent matching a faction bitmask (excluding `exclude_kind` when < 255)
    /// within sense radius with line of sight. Zero-allocation, branch-light hot path.
    #[inline]
    fn nearest_mask(&self, i: usize, faction_mask: u32, exclude_kind: u8) -> Option<(usize, f32)> {
        let a = &*self.a;
        let (x, y) = (a.x[i], a.y[i]);
        let sense = if self.weather == Weather::Fog { SENSE * self.p.fog_sense_mult } else { SENSE };
        let vk = a.kind[i];
        let check_stealth = vk == ARMY || vk == ROBOT || (vk == HUMAN && a.flags[i] & flag::ARMED != 0);
        let mut best = usize::MAX;
        let mut bd = sense * sense;
        let mut seen = 0;
        self.live.grid.for_within(x, y, sense, |j| {
            let j = j as usize;
            seen += 1;
            let k = a.kind[j];
            if j != i
                && k != exclude_kind
                && (faction_mask & faction::bit(faction::of_kind(k))) != 0
                && a.flags[j] & (flag::DEAD | flag::EXITED) == 0
                && !(k == TENTACLE && a.behavior[j] == state::T_DORMANT)
            {
                let d2 = (a.x[j] - x).powi(2) + (a.y[j] - y).powi(2);
                if d2 < bd && (!check_stealth || self.can_acquire_target(i, j, d2)) {
                    bd = d2;
                    best = j;
                }
            }
            seen < SENSE_BUDGET
        });
        (best != usize::MAX && self.live.los(x, y, a.x[best], a.y[best])).then_some((best, bd))
    }

    /// Nearest hostile agent according to the 5-faction bitmask hostility table.
    #[inline]
    fn nearest_hostile(&self, i: usize) -> Option<(usize, f32)> {
        let mask = self.p.hostile_mask(faction::of_kind(self.a.kind[i]));
        self.nearest_mask(i, mask, u8::MAX)
    }

    /// Nearest hostile target for a zombie (ignores already-`INFECTED` agents so bite/conceal
    /// mechanics remain intact).
    #[inline]
    fn nearest_zombie_target(&self, i: usize) -> Option<(usize, f32)> {
        let mask = self.p.hostile_mask(faction::ZOMBIE);
        self.nearest_mask(i, mask, INFECTED)
    }

    #[inline]
    fn lt(&self, i: usize) -> usize { self.live.local_tile(self.a.x[i], self.a.y[i]) }

    /// Move along the current heading; reflect off walls; set facing. Returns which axes
    /// were blocked (0 none, 1 x, 2 y, 3 both). A Brute that walks into a barricade or a
    /// fortified door switches to BASH.
    #[inline]
    fn mv(&mut self, i: usize, speed: f32, step: f32, fast: bool, look: Option<(f32, f32)>) -> u8 {
        if speed > 0.0 && self.a.kind[i] != ZOMBIE && self.p.danger_weight > 0.0 { self.steer_around_danger(i); }
        let a = &mut *self.a;
        let is_zombie = a.kind[i] == ZOMBIE;
        let brute = is_zombie && a.variant[i] == variant::BRUTE;
        let sprinter = is_zombie && a.variant[i] == variant::SPRINTER;
        let speed = if brute {
            speed * 0.8
        } else if sprinter {
            speed * self.p.sprinter_speed_mult
        } else {
            speed
        };
        let speed = if is_zombie { speed * (1.0 + self.p.night_zombie_boost * self.night) } else { speed };
        let speed = if self.weather == Weather::Rain && !self.live.indoor(self.live.local_tile(a.x[i], a.y[i])) {
            speed * self.p.rain_speed_mult
        } else {
            speed
        };
        let mut speed = speed;
        let cur_li = self.live.local_tile(a.x[i], a.y[i]);
        if self.live.tiles[cur_li] == tile::MYCELIUM && !matches!(a.kind[i], MYCELIUM | BLOB | TENTACLE) {
            speed *= self.p.mycelium_slow_mult;
            if self.rng.f32() < 0.08 {
                a.heading[i] += (self.rng.f32() - 0.5) * 1.1;
            }
        }
        let fast = fast || sprinter;
        let mut blocked = 0;
        if speed > 0.0 {
            let (dx, dy) = (a.heading[i].cos() * speed * step, a.heading[i].sin() * speed * step);
            // Crush slowdown: the denser of this cell and the next one sets the pace
            // (counts from this tick's grid).
            let pace = if self.p.crush {
                let g = &self.live.grid;
                let here = if i < g.items.len() { g.cell_index(i) } else { g.cell_at(a.x[i], a.y[i]) };
                let there = g.cell_at(a.x[i] + dx, a.y[i] + dy);
                let mut crowd = g.count(here);
                if there != here { crowd = crowd.max(g.count(there)); }
                crush_factor(crowd)
            } else {
                1.0
            };
            blocked = self.live.try_move(&mut a.x[i], &mut a.y[i], dx * pace, dy * pace);
            match blocked {
                3 => a.heading[i] = self.rng.angle(),
                b => {
                    a.flags[i] |= flag::MOVING;
                    if fast { a.flags[i] |= flag::FAST; }
                    if b == 1 { a.heading[i] = std::f32::consts::PI - a.heading[i]; }
                    if b == 2 { a.heading[i] = -a.heading[i]; }
                }
            }
            let (lx, ly) = look.unwrap_or((dx, dy));
            a.facing[i] = facing_from(a.facing[i], lx, ly);
            if brute && blocked != 0 && a.behavior[i] != state::Z_BASH {
                let n = (dx * dx + dy * dy).sqrt().max(1e-4);
                let (px, py) = (a.x[i] + dx / n * 3.5, a.y[i] + dy / n * 3.5);
                if let Some(li) = self.live.local_index((px * 0.25).floor() as i32, (py * 0.25).floor() as i32) {
                    if matches!(self.live.tiles[li], tile::BARRICADE | tile::FORT) {
                        let (tx, ty) = ((li % self.live.s) as i32 + self.live.ox, (li / self.live.s) as i32 + self.live.oy);
                        a.behavior[i] = state::Z_BASH;
                        a.goal_x[i] = (tx as f32 + 0.5) * TILE;
                        a.goal_y[i] = (ty as f32 + 0.5) * TILE;
                    }
                }
            }
        } else if let Some((lx, ly)) = look {
            a.facing[i] = facing_from(a.facing[i], lx, ly);
        }
        blocked
    }

    /// Fire at zombie `j`. Brutes soak up several hits.
    fn shoot(&mut self, w: u32, j: usize) {
        let (i, _, full) = unpack(w);
        let a = &mut *self.a;
        a.ammo[i] -= 1;
        a.cool[i] = 36;
        self.noise.push(Noise { x: a.x[i], y: a.y[i], r: self.p.gun_noise, kind: NoiseKind::Gunshot });
        if full { self.tracers.push(Tracer { x0: a.x[i], y0: a.y[i], x1: a.x[j], y1: a.y[j], t: 3 }); }
        if self.rng.f32() < self.p.hit_chance {
            if a.chassis[j] != u16::MAX {
                // Armoured vehicle: a rifle round chips the chassis instead of killing outright.
                self.damage_agent(j, 1, full);
            } else if a.variant[j] == variant::BRUTE && a.ammo[j] > 1 {
                a.ammo[j] -= 1;
                a.hit[j] = 6;
            } else {
                a.flags[j] |= flag::DEAD;
                if full { let (zx, zy, zk) = (a.x[j], a.y[j], a.kind[j]); self.live.remains(self.rng, zx, zy, 3.0, zk); }
            }
        }
        let a = &mut *self.a;
        let (dx, dy) = (a.x[j] - a.x[i], a.y[j] - a.y[i]);
        a.facing[i] = facing_from(a.facing[i], dx, dy);
    }

    #[inline]
    fn can_shoot(&self, i: usize, d2: f32) -> bool {
        let a = &*self.a;
        a.flags[i] & flag::ARMED != 0 && a.ammo[i] > 0 && a.cool[i] == 0 && a.kind[i] == HUMAN
            && d2 > 16.0 && d2 < self.p.shoot_range * self.p.shoot_range
    }

    /// Bend a civilian's heading down the danger gradient. Calm and wandering states get the
    /// full weight, goal-directed ones (evacuating, rallying, following) half, fleeing and
    /// stationary ones none. Caution gives way when danger is at panic level (the flee
    /// logic owns that) or the local crowd is too dense to pick a way through.
    #[inline]
    fn steer_around_danger(&mut self, i: usize) {
        let wb = match self.a.behavior[i] {
            state::H_WANDER | state::H_ALERT | state::H_IDLE => 1.0,
            state::H_EVAC | state::H_RALLY | state::H_SHELTER | state::H_CONCEAL | state::H_LEAD | state::H_FOLLOW => 0.5,
            _ => return,
        };
        let (x, y) = (self.a.x[i], self.a.y[i]);
        if !self.live.danger_near(x, y) { return; }
        let d0 = self.live.danger_at(x, y);
        if d0 < self.p.danger_min || d0 > self.p.danger_panic { return; }
        let (gx0, gy0) = self.live.grid.cell_xy(x, y);
        if self.live.grid.cell(gx0, gy0).len() > self.p.dense_override { return; }
        let (gx, gy) = self.live.danger_grad(x, y);
        let gm = (gx * gx + gy * gy).sqrt();
        if gm < 1e-4 { return; }
        let k = wb * self.p.danger_weight * (d0 / self.p.danger_ref).min(1.0);
        let (hx, hy) = (self.a.heading[i].cos(), self.a.heading[i].sin());
        self.a.heading[i] = (hy - gy / gm * k).atan2(hx - gx / gm * k);
    }

    /// Calm civilians who wander into a strong danger gradient get nervous (fear contagion).
    #[inline]
    fn uneasy(&mut self, i: usize) -> bool {
        let (x, y) = (self.a.x[i], self.a.y[i]);
        self.p.danger_weight > 0.0 && self.live.danger_near(x, y) && self.live.danger_at(x, y) > self.p.danger_alert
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
        // At night people notice zombies later.
        let gate = if self.night > 0.5 { THREAT_GATE / 2 } else { THREAT_GATE };
        if td > gate { return false; }
        if let Some(z) = self.nearest_hostile(i) {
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
        let _ = (d, full);
        if self.can_shoot(i, d2) {
            self.shoot(w, j);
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
        if self.uneasy(i) {
            self.set(i, state::H_ALERT, 90);
            return self.h_alert(w);
        }
        if self.tick_timer(i, step) {
            // Stay in for the night.
            if self.night > 0.5 && self.live.indoor(self.lt(i)) { self.a.state_t[i] = 255; return; }
            let t = 60 + self.rng.below(120) as u8;
            self.set(i, state::H_WANDER, t);
        }
    }

    fn h_wander(&mut self, w: u32) {
        if self.h_guard(w) { return; }
        let (i, step, _) = unpack(w);
        if self.uneasy(i) {
            self.set(i, state::H_ALERT, 90);
            return self.h_alert(w);
        }
        if self.night > 0.5 && self.rng.f32() < 0.02 * step {
            if self.live.indoor(self.lt(i)) { return self.set(i, state::H_IDLE, 255); }
            self.set(i, state::H_SHELTER, 0);
            return self.h_shelter(w);
        }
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
        if self.a.flags[i] & flag::CONCEALED != 0 && self.a.kind[i] == INFECTED {
            self.set(i, state::H_CONCEAL, 0);
            return self.h_conceal(w);
        }
        let lt = self.lt(i);
        // An armed survivor may take charge of a squad.
        if self.a.flags[i] & flag::ARMED != 0 && self.a.kind[i] == HUMAN && self.rng.f32() < self.p.lead_chance * step {
            self.set(i, state::H_LEAD, 0);
            self.a.squad[i] = 0;
            return self.h_lead(w);
        }
        // Head for a holdout if one is reachable.
        if self.live.rally.dist[lt] <= self.p.rally_reach && self.rng.f32() < self.p.rally_chance * step {
            self.set(i, state::H_RALLY, 0);
            return self.h_rally(w);
        }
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
        if let Some(z) = self.nearest_hostile(i) { return self.flee_from(w, z); }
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
        if let Some(z) = self.nearest_hostile(i) {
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
        if self.stop_for_checkpoint(i, lt) { return; }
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
        if let Some(h) = self.nearest_zombie_target(i) {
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
        if d2.sqrt() < self.p.bite_range && self.a.cool[i] == 0 {
            if self.a.kind[j] != HUMAN {
                // Non-human hostiles (Cultist / Alien / Robot / Army) take damage via
                // damage_agent so armored vehicles and multi-hit factions survive bites.
                self.damage_agent(j, 1, full);
                self.a.cool[i] = 30;
                self.mv(i, 0.0, step, false, Some((dx, dy)));
                return;
            }
            let a = &mut *self.a;
            // Bite: the victim is infected and held; the zombie feeds and is busy.
            let hold = self.p.feed_min + self.rng.below(self.p.feed_span as u32) as u8;
            a.kind[j] = INFECTED;
            a.timer[j] = self.p.turn_min + self.rng.below(self.p.turn_span as u32) as u16;
            a.hit[j] = 12;
            if self.rng.f32() < self.p.conceal_chance { a.flags[j] |= flag::CONCEALED; }
            a.behavior[j] = state::H_GRABBED;
            a.state_t[j] = hold;
            a.behavior[i] = state::Z_FEED;
            a.state_t[i] = hold;
            a.cool[i] = 30;
            let (bx, by) = (a.x[j], a.y[j]);
            self.noise.push(Noise { x: bx, y: by, r: self.p.bite_noise, kind: NoiseKind::Cry });
            if full { self.live.splat(self.rng, bx, by, 1.5); }
            self.mv(i, 0.0, step, false, Some((dx, dy)));
            return;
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
            self.mv(i, self.p.zombie_wander, step, false, None);
            return;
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
        if let Some(h) = self.nearest_zombie_target(i) { return self.chase(w, h); }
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
            self.mv(i, self.p.zombie_wander, step, false, None);
            return;
        }
        self.a.heading[i] = dy.atan2(dx) + (self.rng.f32() - 0.5) * 0.25;
        let blocked = self.mv(i, self.p.investigate_speed, step, true, None);
        // Walked into the walls of a holdout the noise came from: lay siege.
        if blocked != 0 && dx * dx + dy * dy < 60.0 * 60.0 && self.a.behavior[i] == state::Z_INVESTIGATE {
            let gt = self.live.local_tile(self.a.goal_x[i], self.a.goal_y[i]);
            if self.live.holdout_at(gt).is_some() { self.set(i, state::Z_SIEGE, 240); }
        }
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
            if self.a.flags[i] & flag::CONCEALED != 0 {
                self.set(i, state::H_CONCEAL, 0);
                return self.h_conceal(w);
            }
            self.set(i, state::H_ALERT, 90);
            self.h_alert(w);
        }
    }
    // ------------------------------------------------------------ holdouts

    /// Follow the rally field to the nearest holdout; become a holder on arrival.
    fn h_rally(&mut self, w: u32) {
        if self.h_guard(w) { return; }
        let (i, step, _) = unpack(w);
        let lt = self.lt(i);
        if let Some(h) = self.live.holdout_at(lt) { return self.enter_hold(i, h); }
        let d = self.live.rally.dir[lt];
        if d == NONE || self.live.rally.dist[lt] > self.p.rally_reach {
            self.set(i, state::H_ALERT, 60);
            return;
        }
        self.follow(i, d, 0.2);
        self.mv(i, self.p.evac_speed, step, false, None);
    }

    fn enter_hold(&mut self, i: usize, h: usize) {
        let ho = &mut self.live.holdouts[h];
        if ho.holders >= ho.capacity {
            // Full: turned away.
            return self.set(i, state::H_ALERT, 90);
        }
        ho.holders += 1;
        if ho.holders == ho.capacity {
            // Doors close to newcomers: drop this holdout from the rally field.
            let name = ho.kind.name();
            self.live.rally_sources = self.live.holdouts.iter().filter(|h| h.holders < h.capacity).flat_map(|h| h.sources.iter().copied()).collect();
            self.live.rally_dirty = true;
            self.events.push(format!("{name} IS FULL"));
        }
        let ho = &mut self.live.holdouts[h];
        self.a.home[i] = ho.bld;
        self.a.leader[i] = NO_AGENT;
        let open = ho.fortified.iter().position(|f| !f);
        match open {
            Some(k) if self.rng.f32() < self.p.fortify_chance => {
                self.set(i, state::H_FORTIFY, 255);
                self.a.ability[i] = k as u16;
            }
            _ => self.set(i, state::H_HOLD, 0),
        }
    }

    /// Undo a move that left the holder's building.
    #[inline]
    fn confine(&mut self, i: usize, ox: f32, oy: f32) {
        let lt = self.lt(i);
        if self.live.bld[lt] != self.a.home[i] {
            self.a.x[i] = ox;
            self.a.y[i] = oy;
            self.a.heading[i] += std::f32::consts::PI;
        }
    }

    /// Shared by HOLD and FORTIFY: shoot a visible zombie if armed, otherwise back away
    /// inside the building. Returns true if it took over this tick.
    fn defend(&mut self, w: u32) -> bool {
        let (i, step, _) = unpack(w);
        let lt = self.lt(i);
        if self.live.threat.dist[lt] > THREAT_GATE { return false; }
        let Some((j, d2)) = self.nearest_hostile(i) else { return false };
        if self.can_shoot(i, d2) {
            self.shoot(w, j);
            return true;
        }
        if d2 < 100.0 {
            let (ox, oy) = (self.a.x[i], self.a.y[i]);
            let (ax, ay) = (ox - self.a.x[j], oy - self.a.y[j]);
            self.a.heading[i] = ay.atan2(ax) + (self.rng.f32() - 0.5) * 0.8;
            self.mv(i, self.p.human_flee, step, true, None);
            self.confine(i, ox, oy);
            return true;
        }
        false
    }

    /// Inside a holdout: mill about, defend, never leave.
    fn h_hold(&mut self, w: u32) {
        if self.defend(w) { return; }
        let (i, step, _) = unpack(w);
        if self.a.home[i] == 0 { return self.set(i, state::H_ALERT, 60); }
        let (ox, oy) = (self.a.x[i], self.a.y[i]);
        self.a.heading[i] += (self.rng.f32() - 0.5) * 0.5;
        if self.a.phase[i] & 3 != 0 { self.mv(i, 0.12, step, false, None); }
        self.confine(i, ox, oy);
    }

    /// Walk to an open door of the holdout and barricade it (loud work).
    fn h_fortify(&mut self, w: u32) {
        if self.defend(w) { return; }
        let (i, step, _) = unpack(w);
        let Some(h) = self.live.holdout_of.get(&self.a.home[i]).copied() else { return self.set(i, state::H_HOLD, 0) };
        let k = self.a.ability[i] as usize;
        if k >= self.live.holdouts[h].doors.len() || self.live.holdouts[h].fortified[k] {
            return self.set(i, state::H_HOLD, 0);
        }
        let door = self.live.holdouts[h].doors[k].clone();
        let (x, y) = (self.a.x[i], self.a.y[i]);
        let Some((dist, dir)) = self.door_path(h, k, x, y) else { return self.set(i, state::H_HOLD, 0) };
        if self.a.state_t[i] == 255 {
            if dist > 3 {
                // Walk to the door through the building's rooms.
                if dir != NONE { self.follow(i, dir, 0.2); }
                self.mv(i, self.p.evac_speed, step, false, None);
                self.confine(i, x, y);
                return;
            }
            if dist <= 1 {
                // Too close: step back inside so the barricade doesn't trap us.
                self.a.heading[i] = (door.inward.1 as f32).atan2(door.inward.0 as f32);
                self.mv(i, 0.4, step, false, None);
                self.confine(i, x, y);
                return;
            }
            self.a.state_t[i] = 75;
        }
        if self.rng.f32() < 0.05 * step {
            self.noise.push(Noise { x, y, r: self.p.hammer_noise, kind: NoiseKind::Bash });
        }
        if !self.tick_timer(i, step) { return; }
        // Only seal an empty doorway.
        let mut busy = false;
        for &(tx, ty) in &door.tiles {
            let (cx, cy) = ((tx as f32 + 0.5) * TILE, (ty as f32 + 0.5) * TILE);
            let a = &*self.a;
            self.live.grid.for_neighbors(cx, cy, |j| {
                let j = j as usize;
                if j < a.len() && (a.x[j] - cx).abs() < 3.6 && (a.y[j] - cy).abs() < 3.6 { busy = true; }
            });
        }
        if busy {
            self.a.state_t[i] = 10;
            return;
        }
        for &(tx, ty) in &door.tiles {
            if let Some(li) = self.live.local_index(tx, ty) {
                let under = self.live.tiles[li];
                self.live.damage.insert(li as u32, (self.p.fort_hp, under));
                self.live.set_tile(li, tile::FORT);
            }
        }
        let ho = &mut self.live.holdouts[h];
        ho.fortified[k] = true;
        let done = ho.fortified.iter().filter(|f| **f).count();
        self.events.push(format!("{} DOOR BARRICADED ({}/{})", ho.kind.name(), done, ho.doors.len()));
        self.set(i, state::H_HOLD, 0);
    }

    /// (tiles to the doorway, direction) from (x, y) along holdout `h`'s door `k` path.
    fn door_path(&mut self, h: usize, k: usize, x: f32, y: f32) -> Option<(u16, u8)> {
        let (rx, ry, rw, rh) = self.live.holdouts[h].rect;
        if self.live.holdouts[h].paths[k].is_none() {
            let mut walk = vec![0u8; (rw * rh) as usize];
            for by in 0..rh {
                for bx in 0..rw {
                    if let Some(li) = self.live.local_index(rx + bx, ry + by) { walk[(by * rw + bx) as usize] = self.live.walk[li]; }
                }
            }
            let src: Vec<u32> = self.live.holdouts[h].doors[k].tiles.iter().map(|&(tx, ty)| ((ty - ry) * rw + (tx - rx)) as u32).collect();
            let mut f = FlowField::new(rw as usize, rh as usize);
            f.build(&walk, src, 80, false);
            self.live.holdouts[h].paths[k] = Some(f);
        }
        let (tx, ty) = ((x / TILE).floor() as i32 - rx, (y / TILE).floor() as i32 - ry);
        if tx < 0 || ty < 0 || tx >= rw || ty >= rh { return None; }
        let f = self.live.holdouts[h].paths[k].as_ref()?;
        let bi = (ty * rw + tx) as usize;
        (f.dist[bi] != UNREACHED).then(|| (f.dist[bi], f.dir[bi]))
    }

    // ------------------------------------------------------------ squads

    /// Armed squad leader: fights, recruits civilians, heads for a holdout or a gate.
    fn h_lead(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let lt = self.lt(i);
        if self.live.threat.dist[lt] <= THREAT_GATE {
            if let Some((j, d2)) = self.nearest_hostile(i) {
                if self.a.ammo[i] > 0 {
                    if self.can_shoot(i, d2) { self.shoot(w, j); }
                    return;
                }
                return self.flee_from(w, (j, d2));
            }
        }
        if (self.tick as u32).wrapping_add(self.a.phase[i] as u32) % 32 == 0 && self.a.squad[i] < self.p.squad_size {
            self.recruit(i);
        }
        if let Some(h) = self.live.holdout_at(lt) { return self.enter_hold(i, h); }
        if self.live.rally.dist[lt] <= self.p.rally_reach && self.live.rally.dir[lt] != NONE {
            let d = self.live.rally.dir[lt];
            self.follow(i, d, 0.15);
        } else if self.stop_for_checkpoint(i, lt) {
            return;
        } else if self.live.gate_of[lt] != 255 {
            self.a.flags[i] |= flag::EXITED;
            self.a.gate[i] = self.live.gate_of[lt];
            return;
        } else if self.live.evac.dir[lt] != NONE {
            let d = self.live.evac.dir[lt];
            self.follow(i, d, 0.15);
        } else {
            self.a.heading[i] += (self.rng.f32() - 0.5) * 0.3;
        }
        self.mv(i, 0.5, step, false, None);
    }

    fn recruit(&mut self, i: usize) {
        let room = (self.p.squad_size - self.a.squad[i]) as usize;
        let mut picked = [0usize; 8];
        let mut n = 0;
        {
            let a = &*self.a;
            let (x, y) = (a.x[i], a.y[i]);
            self.live.grid.for_neighbors(x, y, |j| {
                let j = j as usize;
                if n >= room.min(8) || j == i || j >= a.len() { return; }
                if a.kind[j] != HUMAN || a.flags[j] & (flag::ARMED | flag::DEAD | flag::EXITED) != 0 { return; }
                if !matches!(a.behavior[j], state::H_IDLE | state::H_WANDER | state::H_ALERT) { return; }
                if (a.x[j] - x).powi(2) + (a.y[j] - y).powi(2) < 256.0 { picked[n] = j; n += 1; }
            });
        }
        for &j in &picked[..n] {
            self.a.behavior[j] = state::H_FOLLOW;
            self.a.leader[j] = i as u32;
        }
        self.a.squad[i] += n as u8;
    }

    /// Keep formation on the leader; scatter briefly if a zombie gets close.
    fn h_follow(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let l = self.a.leader[i];
        let a = &*self.a;
        let valid = l != NO_AGENT && (l as usize) < a.len() && a.kind[l as usize] != ZOMBIE
            && a.flags[l as usize] & (flag::DEAD | flag::EXITED) == 0
            && matches!(a.behavior[l as usize], state::H_LEAD | state::H_HOLD | state::H_FORTIFY | state::H_QUEUE);
        if !valid {
            self.a.leader[i] = NO_AGENT;
            return self.set(i, state::H_ALERT, 60);
        }
        let l = l as usize;
        if self.a.behavior[l] == state::H_QUEUE {
            // The leader is at a checkpoint: everyone queues on their own.
            self.a.leader[i] = NO_AGENT;
            self.set(i, state::H_EVAC, 0);
            return self.h_evac(w);
        }
        if self.a.behavior[l] != state::H_LEAD {
            // The leader made it into a holdout: everyone in.
            self.a.leader[i] = NO_AGENT;
            self.set(i, state::H_RALLY, 0);
            return self.h_rally(w);
        }
        let lt = self.lt(i);
        if self.stop_for_checkpoint(i, lt) { return; }
        if self.live.gate_of[lt] != 255 {
            self.a.flags[i] |= flag::EXITED;
            self.a.gate[i] = self.live.gate_of[lt];
            return;
        }
        if self.live.threat.dist[lt] <= 3 {
            if let Some((j, d2)) = self.nearest_hostile(i) {
                if d2 < 64.0 { return self.flee_from(w, (j, d2)); }
            }
        }
        let ang = self.a.phase[i] as f32 * (std::f32::consts::TAU / 256.0);
        let (tx, ty) = (self.a.x[l] + ang.cos() * 5.0, self.a.y[l] + ang.sin() * 5.0);
        let (dx, dy) = (tx - self.a.x[i], ty - self.a.y[i]);
        let d = (dx * dx + dy * dy).sqrt();
        if d > 1.5 {
            self.a.heading[i] = dy.atan2(dx);
            self.mv(i, (0.12 + d * 0.06).min(self.p.human_flee), step, d > 8.0, None);
        }
    }

    // ------------------------------------------------------------ sieges

    /// Damage a barricade or fortified door; smash it when its hit points run out.
    fn damage(&mut self, li: usize, amount: i32) {
        let t = self.live.tiles[li];
        if !matches!(t, tile::FORT | tile::BARRICADE) { return; }
        let (hp, under) = if t == tile::FORT { (self.p.fort_hp, tile::FLOOR) } else { (self.p.barricade_hp, tile::ROAD) };
        let e = self.live.damage.entry(li as u32).or_insert((hp, under));
        e.0 -= amount;
        if e.0 > 0 { return; }
        let under = e.1;
        self.live.damage.remove(&(li as u32));
        self.live.set_tile(li, under);
        let (tx, ty) = ((li % self.live.s) as i32 + self.live.ox, (li / self.live.s) as i32 + self.live.oy);
        let (x, y) = ((tx as f32 + 0.5) * TILE, (ty as f32 + 0.5) * TILE);
        self.noise.push(Noise { x, y, r: self.p.hammer_noise * 1.8, kind: NoiseKind::Bash });
        if t == tile::FORT {
            if let Some(h) = self.live.holdout_at(li) {
                let ho = &mut self.live.holdouts[h];
                for (k, d) in ho.doors.iter().enumerate() {
                    if d.tiles.contains(&(tx, ty)) { ho.fortified[k] = false; }
                }
                if !ho.breached { self.events.push(format!("BREACH: {} DOOR SMASHED", ho.kind.name())); }
                ho.breached = true;
            }
        }
    }

    /// Pound on a holdout: hurt any fortified door within reach, push at the walls.
    fn z_siege(&mut self, w: u32) {
        if self.z_guard(w) { return; }
        let (i, step, _) = unpack(w);
        if self.tick_timer(i, step) { return self.set(i, state::Z_WANDER, 0); }
        let lt = self.lt(i);
        let s = self.live.s as i32;
        let (tx, ty) = ((lt as i32) % s, (lt as i32) / s);
        for (dx, dy) in [(0, -1), (1, 0), (0, 1), (-1, 0), (1, -1), (1, 1), (-1, 1), (-1, -1)] {
            let (nx, ny) = (tx + dx, ty + dy);
            if nx < 0 || ny < 0 || nx >= s || ny >= s { continue; }
            let li = (ny * s + nx) as usize;
            if self.live.tiles[li] == tile::FORT {
                if self.a.variant[i] == variant::BRUTE {
                    self.a.behavior[i] = state::Z_BASH;
                    self.a.goal_x[i] = ((nx + self.live.ox) as f32 + 0.5) * TILE;
                    self.a.goal_y[i] = ((ny + self.live.oy) as f32 + 0.5) * TILE;
                    return;
                }
                self.damage(li, self.p.siege_damage * step as i32);
                return;
            }
        }
        let (x, y) = (self.a.x[i], self.a.y[i]);
        self.a.heading[i] = (self.a.goal_y[i] - y).atan2(self.a.goal_x[i] - x) + (self.rng.f32() - 0.5) * 1.2;
        self.mv(i, 0.25, step, false, None);
    }

    // ------------------------------------------------------------ checkpoints & night

    /// If this agent is in the inspection zone of a manned gate and hasn't been cleared,
    /// put it in the queue. Returns true when it did.
    fn stop_for_checkpoint(&mut self, i: usize, lt: usize) -> bool {
        if self.a.flags[i] & flag::CLEARED != 0 || self.live.evac.dist[lt] > CHECK_ZONE { return false; }
        let (x, y) = (self.a.x[i], self.a.y[i]);
        let Some((k, _)) = self
            .live
            .checkpoints
            .iter()
            .enumerate()
            .map(|(k, c)| (k, (c.gate.0 - x).powi(2) + (c.gate.1 - y).powi(2)))
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
        else { return false };
        if self.live.checkpoints[k].guards == 0 { return false; }
        self.set(i, state::H_QUEUE, self.p.inspect_ticks);
        self.a.gate[i] = k as u8;
        self.a.ability[i] = 0; // outbound
        self.a.leader[i] = NO_AGENT;
        true
    }

    /// Wait for inspection near the post; a zombie in sight breaks the queue.
    fn h_queue(&mut self, w: u32) {
        if self.h_guard(w) { return; }
        let (i, step, full) = unpack(w);
        let k = self.a.gate[i] as usize;
        let Some(cp) = self.live.checkpoints.get(k) else { return self.set(i, state::H_ALERT, 60) };
        let (px, py) = cp.post;
        let (x, y) = (self.a.x[i], self.a.y[i]);
        if (px - x).powi(2) + (py - y).powi(2) > 100.0 {
            self.a.heading[i] = (py - y).atan2(px - x) + (self.rng.f32() - 0.5) * 0.6;
            self.mv(i, 0.2, step, false, None);
        }
        if !self.tick_timer(i, step) { return; }
        let inbound = self.a.ability[i] == 1;
        let cp = &mut self.live.checkpoints[k];
        if cp.guards > 0 {
            cp.inspected += 1;
            if self.a.kind[i] == INFECTED {
                let p = if self.a.flags[i] & flag::CONCEALED != 0 { self.p.detect_concealed } else { self.p.detect_visible };
                if self.rng.f32() < p {
                    cp.caught += 1;
                    let (name, caught) = (cp.name.clone(), cp.caught);
                    self.a.flags[i] |= flag::DEAD;
                    self.noise.push(Noise { x: px, y: py, r: self.p.gun_noise, kind: NoiseKind::Gunshot });
                    if full {
                        self.tracers.push(Tracer { x0: px, y0: py, x1: x, y1: y, t: 4 });
                        self.live.splat(self.rng, x, y, 3.0);
                    }
                    self.events.push(format!("{name}: CHECKPOINT CAUGHT A BITTEN {} ({caught})", if inbound { "ARRIVAL" } else { "EVACUEE" }));
                    return;
                }
            }
        }
        self.a.flags[i] |= flag::CLEARED;
        if inbound { self.set(i, state::H_WANDER, 120) } else { self.set(i, state::H_EVAC, 0) }
    }

    /// Checkpoint guard: shoot what comes, stay at the post, slowly resupply.
    fn h_sentry(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let k = self.a.ability[i] as usize;
        let Some(cp) = self.live.checkpoints.get(k) else { return self.set(i, state::H_ALERT, 60) };
        let ((px, py), (gx, gy)) = (cp.post, cp.gate);
        let lt = self.lt(i);
        if self.live.threat.dist[lt] <= THREAT_GATE + 4 {
            if let Some((j, d2)) = self.nearest_hostile(i) {
                if self.can_shoot(i, d2) { return self.shoot(w, j); }
                if d2 < 16.0 { return self.flee_from(w, (j, d2)); }
            }
        }
        if self.a.ammo[i] < self.p.guard_ammo && self.rng.f32() < 0.004 * step { self.a.ammo[i] += 1; }
        let (x, y) = (self.a.x[i], self.a.y[i]);
        if (px - x).powi(2) + (py - y).powi(2) > 16.0 {
            self.a.heading[i] = (py - y).atan2(px - x);
            self.mv(i, 0.4, step, false, None);
        } else {
            self.a.facing[i] = facing_from(self.a.facing[i], gx - x, gy - y);
        }
    }

    /// Bitten and hiding it: sneak into a holdout if one is reachable, else make for a gate.
    fn h_conceal(&mut self, w: u32) {
        if self.h_guard(w) { return; }
        let (i, step, _) = unpack(w);
        let lt = self.lt(i);
        if let Some(h) = self.live.holdout_at(lt) { return self.enter_hold(i, h); }
        if self.stop_for_checkpoint(i, lt) { return; }
        if self.live.gate_of[lt] != 255 {
            self.a.flags[i] |= flag::EXITED;
            self.a.gate[i] = self.live.gate_of[lt];
            return;
        }
        let d = if self.live.rally.dist[lt] <= self.p.rally_reach && self.live.rally.dir[lt] != NONE {
            self.live.rally.dir[lt]
        } else {
            self.live.evac.dir[lt]
        };
        if d != NONE { self.follow(i, d, 0.25); }
        self.mv(i, self.p.evac_speed * 0.9, step, false, None);
    }

    /// Night: head indoors along the shelter field, then stay put.
    fn h_shelter(&mut self, w: u32) {
        if self.h_guard(w) { return; }
        let (i, step, _) = unpack(w);
        let lt = self.lt(i);
        if self.live.indoor(lt) { return self.set(i, state::H_IDLE, 255); }
        let d = self.live.shelter.dir[lt];
        if d == NONE || self.night < 0.3 { return self.set(i, state::H_WANDER, 60); }
        self.follow(i, d, 0.25);
        self.mv(i, self.p.human_wander * 1.8, step, false, None);
    }

    /// Brute smashing the barricade / fortified door at its goal tile.
    fn z_bash(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let li = self.live.local_tile(self.a.goal_x[i], self.a.goal_y[i]);
        if !matches!(self.live.tiles[li], tile::FORT | tile::BARRICADE) {
            return self.set(i, state::Z_HUNT, 0);
        }
        let (dx, dy) = (self.a.goal_x[i] - self.a.x[i], self.a.goal_y[i] - self.a.y[i]);
        if dx * dx + dy * dy > 64.0 {
            // Drifted away: walk back to it.
            self.a.heading[i] = dy.atan2(dx);
            self.mv(i, self.p.zombie_hunt, step, false, None);
            return;
        }
        self.a.facing[i] = facing_from(self.a.facing[i], dx, dy);
        if self.rng.f32() < 0.03 * step {
            let (x, y) = (self.a.x[i], self.a.y[i]);
            self.noise.push(Noise { x, y, r: self.p.hammer_noise, kind: NoiseKind::Bash });
        }
        self.damage(li, self.p.bash_damage * step as i32);
    }

    // ------------------------------------------------------------ Phase 2: Robots (harvest + Factories)

    #[inline]
    fn structure_tile(t: u8) -> bool {
        matches!(t, tile::HIVE | tile::FACTORY | tile::SHRINE | tile::OUTPOST)
    }

    /// Bounded spiral scan around `(x, y)` for a harvestable tile, excluding the outer 2-tile border.
    fn find_harvestable(&self, x: f32, y: f32, max_r: i32) -> Option<(i32, i32)> {
        let s = self.live.s as i32;
        let (tx0, ty0) = ((x * 0.25).floor() as i32, (y * 0.25).floor() as i32);
        for r in 1..=max_r {
            for dy in -r..=r {
                for dx in -r..=r {
                    if dx.abs() != r && dy.abs() != r { continue; }
                    let (tx, ty) = (tx0 + dx, ty0 + dy);
                    let (lx, ly) = (tx - self.live.ox, ty - self.live.oy);
                    if lx < 2 || ly < 2 || lx >= s - 2 || ly >= s - 2 { continue; }
                    let li = (ly * s + lx) as usize;
                    if self.live.is_harvestable(li) {
                        return Some((tx, ty));
                    }
                }
            }
        }
        None
    }

    fn nearest_factory(&self, x: f32, y: f32) -> Option<(usize, f32)> {
        self.live
            .factories
            .iter()
            .enumerate()
            .map(|(idx, f)| (idx, (f.x - x).powi(2) + (f.y - y).powi(2)))
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
    }

    fn r_scout(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        if self.nearest_hostile(i).is_some() {
            self.a.behavior[i] = state::R_ELIMINATE;
            return self.r_eliminate(w);
        }
        let (x, y) = (self.a.x[i], self.a.y[i]);
        let need_factory = self.live.factories.is_empty()
            || (self.live.factories.len() < self.p.max_factories
                && self.nearest_factory(x, y).map_or(true, |(_, d2)| d2 > 160.0 * 160.0));
        if self.a.cargo[i] >= self.p.robot_factory_cost && need_factory {
            self.a.behavior[i] = state::R_BUILD;
            return self.r_build(w);
        }
        if !self.live.factories.is_empty() && self.a.cargo[i] >= self.p.robot_carry_cap {
            self.a.behavior[i] = state::R_RETURN;
            return self.r_return(w);
        }
        if let Some((tx, ty)) = self.find_harvestable(x, y, 6) {
            let (gx, gy) = ((tx as f32 + 0.5) * TILE, (ty as f32 + 0.5) * TILE);
            self.a.goal_x[i] = gx;
            self.a.goal_y[i] = gy;
            let (dx, dy) = (gx - x, gy - y);
            if dx * dx + dy * dy <= 6.5 * 6.5 {
                self.a.behavior[i] = state::R_HARVEST;
                self.a.timer[i] = self.p.robot_harvest_ticks;
                self.a.facing[i] = facing_from(self.a.facing[i], dx, dy);
                return;
            }
            self.a.heading[i] = dy.atan2(dx);
            self.mv(i, self.p.robot_speed, step, false, None);
            return;
        }
        self.a.heading[i] += (self.rng.f32() - 0.5) * 0.4;
        self.mv(i, self.p.robot_speed * 0.9, step, false, None);
    }

    fn r_harvest(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        if let Some((_, d2)) = self.nearest_hostile(i) {
            if d2 < 8.0 * 8.0 {
                self.a.behavior[i] = state::R_ELIMINATE;
                return self.r_eliminate(w);
            }
        }
        let (tx, ty) = ((self.a.goal_x[i] * 0.25).floor() as i32, (self.a.goal_y[i] * 0.25).floor() as i32);
        let Some(li) = self.live.local_index(tx, ty) else {
            self.a.behavior[i] = state::R_SCOUT;
            return;
        };
        if !self.live.is_harvestable(li) {
            self.a.behavior[i] = state::R_SCOUT;
            return;
        }
        let (dx, dy) = (self.a.goal_x[i] - self.a.x[i], self.a.goal_y[i] - self.a.y[i]);
        self.a.facing[i] = facing_from(self.a.facing[i], dx, dy);
        let st = step as u16;
        if self.a.timer[i] > st {
            self.a.timer[i] -= st;
            return;
        }
        self.a.timer[i] = 0;
        self.live.harvest_tile(li);
        self.a.cargo[i] = self.a.cargo[i].saturating_add(self.p.robot_harvest_yield);
        self.noise.push(Noise { x: self.a.goal_x[i], y: self.a.goal_y[i], r: self.p.hammer_noise * 0.8, kind: NoiseKind::Bash });
        let (x, y) = (self.a.x[i], self.a.y[i]);
        let need_factory = self.live.factories.is_empty()
            || (self.live.factories.len() < self.p.max_factories
                && self.nearest_factory(x, y).map_or(true, |(_, d2)| d2 > 160.0 * 160.0));
        if self.a.cargo[i] >= self.p.robot_factory_cost && need_factory {
            self.a.behavior[i] = state::R_BUILD;
        } else if !self.live.factories.is_empty() && self.a.cargo[i] >= self.p.robot_carry_cap {
            self.a.behavior[i] = state::R_RETURN;
        } else {
            self.a.behavior[i] = state::R_SCOUT;
        }
    }

    fn r_return(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        if let Some((_, d2)) = self.nearest_hostile(i) {
            if d2 < 9.0 * 9.0 {
                self.a.behavior[i] = state::R_ELIMINATE;
                return self.r_eliminate(w);
            }
        }
        let (x, y) = (self.a.x[i], self.a.y[i]);
        let Some((fidx, d2)) = self.nearest_factory(x, y) else {
            self.a.behavior[i] = if self.a.cargo[i] >= self.p.robot_factory_cost { state::R_BUILD } else { state::R_SCOUT };
            return;
        };
        if d2 <= 6.0 * 6.0 {
            let amt = self.a.cargo[i] as u16;
            self.live.factories[fidx].materials = self.live.factories[fidx].materials.saturating_add(amt);
            self.a.cargo[i] = 0;
            self.a.behavior[i] = state::R_SCOUT;
            return;
        }
        let (fx, fy) = (self.live.factories[fidx].x, self.live.factories[fidx].y);
        self.a.heading[i] = (fy - y).atan2(fx - x);
        self.mv(i, self.p.robot_speed, step, false, None);
    }

    fn r_build(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        if self.a.cargo[i] < self.p.robot_factory_cost || self.live.factories.len() >= self.p.max_factories {
            self.a.behavior[i] = if !self.live.factories.is_empty() && self.a.cargo[i] > 0 { state::R_RETURN } else { state::R_SCOUT };
            return;
        }
        let (tx, ty) = ((self.a.x[i] * 0.25).floor() as i32, (self.a.y[i] * 0.25).floor() as i32);
        if let Some(li) = self.live.local_index(tx, ty) {
            let t = self.live.tiles[li];
            if self.live.walk[li] != 0 && !Self::structure_tile(t) {
                self.a.cargo[i] -= self.p.robot_factory_cost;
                self.live.set_tile(li, tile::FACTORY);
                let (fx, fy) = ((tx as f32 + 0.5) * TILE, (ty as f32 + 0.5) * TILE);
                self.live.factories.push(Factory { tx, ty, x: fx, y: fy, materials: 0, progress: 0 });
                self.events.push(format!("ROBOT FACTORY BUILT ({}/{})", self.live.factories.len(), self.p.max_factories));
                self.a.behavior[i] = state::R_SCOUT;
                return;
            }
        }
        self.a.heading[i] += (self.rng.f32() - 0.5) * 0.6;
        self.mv(i, self.p.robot_speed, step, false, None);
    }

    fn r_eliminate(&mut self, w: u32) {
        let (i, step, full) = unpack(w);
        let Some((j, d2)) = self.nearest_hostile(i) else {
            self.a.behavior[i] = if !self.live.factories.is_empty() && self.a.cargo[i] >= self.p.robot_carry_cap {
                state::R_RETURN
            } else {
                state::R_SCOUT
            };
            return;
        };
        let (dx, dy) = (self.a.x[j] - self.a.x[i], self.a.y[j] - self.a.y[i]);
        let r = self.p.robot_shoot_range;
        if d2 <= r * r && self.a.cool[i] == 0 {
            self.a.cool[i] = 26;
            self.noise.push(Noise { x: self.a.x[i], y: self.a.y[i], r: self.p.gun_noise * 0.85, kind: NoiseKind::Gunshot });
            if full {
                self.tracers.push(Tracer { x0: self.a.x[i], y0: self.a.y[i], x1: self.a.x[j], y1: self.a.y[j], t: 3 });
            }
            self.damage_agent(j, 2, full);
            self.a.facing[i] = facing_from(self.a.facing[i], dx, dy);
            return;
        }
        self.a.heading[i] = dy.atan2(dx);
        self.mv(i, self.p.robot_speed, step, false, Some((dx, dy)));
    }

    // ------------------------------------------------------------ Phase 2: Aliens (capture + Hives)

    fn nearest_hive(&self, x: f32, y: f32) -> Option<(usize, f32)> {
        self.live
            .hives
            .iter()
            .enumerate()
            .map(|(idx, h)| (idx, (h.x - x).powi(2) + (h.y - y).powi(2)))
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
    }

    fn count_allies_near(&self, i: usize, want_kind: u8) -> usize {
        let a = &*self.a;
        let (x, y) = (a.x[i], a.y[i]);
        let mut count = 0usize;
        self.live.grid.for_within(x, y, SENSE, |j| {
            let j = j as usize;
            if j != i && j < a.len() && a.kind[j] == want_kind && a.flags[j] & (flag::DEAD | flag::EXITED) == 0 {
                count += 1;
            }
            count < 8
        });
        count
    }

    fn nearest_capturable(&self, i: usize) -> Option<(usize, f32)> {
        let a = &*self.a;
        let (x, y) = (a.x[i], a.y[i]);
        let mask = faction::bit(faction::CIVILIAN) | faction::bit(faction::CULT);
        let sense = if self.weather == Weather::Fog { SENSE * self.p.fog_sense_mult } else { SENSE };
        let mut best = usize::MAX;
        let mut bd = sense * sense;
        let mut seen = 0;
        self.live.grid.for_within(x, y, sense, |j| {
            let j = j as usize;
            seen += 1;
            let k = a.kind[j];
            if j != i
                && (mask & faction::bit(faction::of_kind(k))) != 0
                && a.flags[j] & (flag::DEAD | flag::EXITED) == 0
                && a.behavior[j] != state::H_CAPTURED
            {
                let d2 = (a.x[j] - x).powi(2) + (a.y[j] - y).powi(2);
                if d2 < bd { bd = d2; best = j; }
            }
            seen < SENSE_BUDGET
        });
        (best != usize::MAX && self.live.los(x, y, a.x[best], a.y[best])).then_some((best, bd))
    }

    fn a_lurk(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let (x, y) = (self.a.x[i], self.a.y[i]);
        let want_hive = self.live.hives.is_empty()
            || (self.live.hives.len() < self.p.max_hives
                && self.nearest_hive(x, y).map_or(true, |(_, d2)| d2 > 140.0 * 140.0)
                && self.count_allies_near(i, ALIEN) + 1 >= self.p.alien_hive_threshold);
        if want_hive {
            self.a.behavior[i] = state::A_BUILD_HIVE;
            return self.a_build_hive(w);
        }
        if let Some((v, _)) = self.nearest_capturable(i) {
            self.a.partner[i] = v as u32;
            self.a.behavior[i] = state::A_AMBUSH;
            return self.a_ambush(w);
        }
        if self.nearest_hostile(i).is_some() {
            self.a.behavior[i] = state::A_DEFEND;
            return self.a_defend(w);
        }
        let lt = self.lt(i);
        let d = self.live.hunt.dir[lt];
        if d != NONE {
            self.follow(i, d, 0.35);
        } else {
            self.a.heading[i] += (self.rng.f32() - 0.5) * 0.5;
        }
        self.mv(i, self.p.alien_speed * 0.72, step, false, None);
    }

    fn a_ambush(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let v = match self.nearest_capturable(i) {
            Some((j, _)) => {
                self.a.partner[i] = j as u32;
                j
            }
            None => {
                self.a.partner[i] = NO_AGENT;
                self.a.behavior[i] = state::A_LURK;
                return;
            }
        };
        let (dx, dy) = (self.a.x[v] - self.a.x[i], self.a.y[v] - self.a.y[i]);
        let r = self.p.alien_capture_range;
        if dx * dx + dy * dy <= r * r {
            self.a.behavior[v] = state::H_CAPTURED;
            self.a.partner[v] = i as u32;
            self.a.leader[v] = NO_AGENT;
            self.a.hit[v] = 12;
            self.a.partner[i] = v as u32;
            self.a.behavior[i] = state::A_CARRY;
            return self.a_carry(w);
        }
        self.a.heading[i] = dy.atan2(dx);
        self.mv(i, self.p.alien_speed, step, true, Some((dx, dy)));
    }

    fn a_carry_or_deliver(&mut self, w: u32) {
        let (i, step, full) = unpack(w);
        let vp = self.a.partner[i];
        let valid = vp != NO_AGENT
            && (vp as usize) < self.a.len()
            && self.a.flags[vp as usize] & (flag::DEAD | flag::EXITED) == 0
            && self.a.behavior[vp as usize] == state::H_CAPTURED
            && self.a.partner[vp as usize] == i as u32;
        if !valid {
            self.a.partner[i] = NO_AGENT;
            self.a.behavior[i] = state::A_LURK;
            return;
        }
        let v = vp as usize;
        let (x, y) = (self.a.x[i], self.a.y[i]);
        if self.live.hives.is_empty() {
            let (tx, ty) = ((x * 0.25).floor() as i32, (y * 0.25).floor() as i32);
            if let Some(li) = self.live.local_index(tx, ty) {
                if self.live.walk[li] != 0 && !Self::structure_tile(self.live.tiles[li]) {
                    self.live.set_tile(li, tile::HIVE);
                    let (hx, hy) = ((tx as f32 + 0.5) * TILE, (ty as f32 + 0.5) * TILE);
                    self.live.hives.push(Hive { tx, ty, x: hx, y: hy, hosts: 0, gestation: 0 });
                    self.events.push(format!("ALIEN HIVE ESTABLISHED ({}/{})", self.live.hives.len(), self.p.max_hives));
                }
            }
            if self.live.hives.is_empty() {
                self.a.heading[i] += (self.rng.f32() - 0.5) * 0.6;
                self.mv(i, self.p.alien_carry_speed, step, false, None);
                return;
            }
        }
        let Some((hidx, d2)) = self.nearest_hive(x, y) else {
            self.a.behavior[i] = state::A_LURK;
            return;
        };
        if d2 <= 6.0 * 6.0 {
            self.live.hives[hidx].hosts = self.live.hives[hidx].hosts.saturating_add(1);
            self.a.flags[v] |= flag::DEAD;
            self.a.partner[v] = NO_AGENT;
            self.a.partner[i] = NO_AGENT;
            if full {
                let (hx, hy) = (self.live.hives[hidx].x, self.live.hives[hidx].y);
                self.live.splat(self.rng, hx, hy, 2.0);
            }
            self.a.behavior[i] = state::A_LURK;
            return;
        }
        self.a.behavior[i] = state::A_DELIVER;
        let (hx, hy) = (self.live.hives[hidx].x, self.live.hives[hidx].y);
        let h = (hy - y).atan2(hx - x);
        self.a.heading[i] = h;
        self.mv(i, self.p.alien_carry_speed, step, false, None);
        // Drag the captured victim just behind the Alien onto a free tile.
        let (vx, vy) = (self.a.x[i] - h.cos() * 2.4, self.a.y[i] - h.sin() * 2.4);
        if self.live.free(vx, vy) {
            self.a.x[v] = vx;
            self.a.y[v] = vy;
        } else {
            self.a.x[v] = self.a.x[i];
            self.a.y[v] = self.a.y[i];
        }
    }

    #[inline]
    fn a_carry(&mut self, w: u32) { self.a_carry_or_deliver(w); }

    #[inline]
    fn a_deliver(&mut self, w: u32) { self.a_carry_or_deliver(w); }

    fn a_build_hive(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        if self.live.hives.len() >= self.p.max_hives {
            self.a.behavior[i] = state::A_LURK;
            return;
        }
        let (tx, ty) = ((self.a.x[i] * 0.25).floor() as i32, (self.a.y[i] * 0.25).floor() as i32);
        if let Some(li) = self.live.local_index(tx, ty) {
            if self.live.walk[li] != 0 && !Self::structure_tile(self.live.tiles[li]) {
                self.live.set_tile(li, tile::HIVE);
                let (hx, hy) = ((tx as f32 + 0.5) * TILE, (ty as f32 + 0.5) * TILE);
                self.live.hives.push(Hive { tx, ty, x: hx, y: hy, hosts: 0, gestation: 0 });
                self.events.push(format!("ALIEN HIVE ESTABLISHED ({}/{})", self.live.hives.len(), self.p.max_hives));
                self.a.behavior[i] = state::A_LURK;
                return;
            }
        }
        self.a.heading[i] += (self.rng.f32() - 0.5) * 0.6;
        self.mv(i, self.p.alien_speed * 0.7, step, false, None);
    }

    fn a_defend(&mut self, w: u32) {
        let (i, step, full) = unpack(w);
        let Some((j, d2)) = self.nearest_hostile(i) else {
            self.a.behavior[i] = state::A_LURK;
            return;
        };
        let (dx, dy) = (self.a.x[j] - self.a.x[i], self.a.y[j] - self.a.y[i]);
        let r = self.p.bite_range * 1.1;
        if d2 <= r * r && self.a.cool[i] == 0 {
            self.damage_agent(j, 2, full);
            self.a.cool[i] = 20;
            self.a.facing[i] = facing_from(self.a.facing[i], dx, dy);
            return;
        }
        self.a.heading[i] = dy.atan2(dx);
        self.mv(i, self.p.alien_speed, step, true, Some((dx, dy)));
    }

    fn h_captured(&mut self, w: u32) {
        let (i, _, _) = unpack(w);
        let cp = self.a.partner[i];
        let held = cp != NO_AGENT
            && (cp as usize) < self.a.len()
            && self.a.flags[cp as usize] & (flag::DEAD | flag::EXITED) == 0
            && self.a.partner[cp as usize] == i as u32
            && ((self.a.kind[cp as usize] == ALIEN
                && matches!(self.a.behavior[cp as usize], state::A_CARRY | state::A_DELIVER))
                || (self.a.kind[cp as usize] == TENTACLE
                    && matches!(self.a.behavior[cp as usize], state::T_SWEEP | state::T_DRAG)));
        if !held {
            self.a.partner[i] = NO_AGENT;
            self.a.behavior[i] = match self.a.kind[i] {
                ZOMBIE => state::Z_WANDER,
                CULTIST => state::C_PATROL,
                ALIEN => state::A_LURK,
                ROBOT => state::R_SCOUT,
                ARMY => state::M_PATROL,
                MYCELIUM => state::S_SHAMBLE,
                _ => state::H_ALERT,
            };
            self.a.state_t[i] = 90;
        }
    }

    // ------------------------------------------------------------ Phase 2: Cults (bounded zero-alloc GOAP + FSM + Stealth)

    const CULT_THREAT_MASK: u32 = faction::bit(faction::ZOMBIE)
        | faction::bit(faction::ALIEN)
        | faction::bit(faction::ROBOT)
        | faction::bit(faction::ARMY);

    #[inline]
    fn tile_is_open_road(&self, x: f32, y: f32) -> bool {
        let li = self.live.local_tile(x, y);
        matches!(self.live.tiles[li], tile::ROAD | tile::DASH_H | tile::DASH_V)
    }

    #[inline]
    fn near_wall_cover(&self, x: f32, y: f32) -> bool {
        let (tx, ty) = ((x * 0.25).floor() as i32, (y * 0.25).floor() as i32);
        [(1, 0), (-1, 0), (0, 1), (0, -1)].iter().any(|&(dx, dy)| {
            if let Some(li) = self.live.local_index(tx + dx, ty + dy) {
                self.live.tiles[li] == tile::WALL
            } else {
                false
            }
        })
    }

    /// Steer away from open roads toward nearby wall-adjacent alleys or civilian crowds.
    fn steer_cult_cover(&self, i: usize, away_from: Option<(f32, f32)>) -> f32 {
        let (x, y) = (self.a.x[i], self.a.y[i]);
        let base_h = match away_from {
            Some((tx, ty)) => (y - ty).atan2(x - tx),
            None => self.a.heading[i],
        };
        let mut best_h = base_h;
        let mut best_score = f32::NEG_INFINITY;
        // Sample 5 fan angles: zero-alloc.
        for ang in [-1.05f32, -0.52, 0.0, 0.52, 1.05] {
            let h = base_h + ang;
            let (nx, ny) = (x + h.cos() * 6.0, y + h.sin() * 6.0);
            if !self.live.free(nx, ny) { continue; }
            let mut score = -ang.abs() * 0.4;
            if self.tile_is_open_road(nx, ny) { score -= 1.2; }
            if self.near_wall_cover(nx, ny) { score += 1.0; }
            if let Some((tx, ty)) = away_from {
                if !self.live.los(nx, ny, tx, ty) { score += 1.6; }
            }
            // Bias slightly toward panicked civilians to crowd-shield.
            let mut civs = 0usize;
            self.live.grid.for_within(nx, ny, 6.0, |k| {
                let k = k as usize;
                if k != i && k < self.a.len() && matches!(self.a.kind[k], HUMAN | INFECTED) && self.a.flags[k] & (flag::DEAD | flag::EXITED) == 0 {
                    civs += 1;
                }
                civs < 4
            });
            score += (civs as f32) * 0.35;
            if score > best_score {
                best_score = score;
                best_h = h;
            }
        }
        best_h
    }

    /// Fixed-priority zero-alloc GOAP goal evaluator for Cultists.
    /// Goal IDs stored in `a.cargo[i]`: 0 = GrowCongregation, 1 = ConvertTarget,
    /// 2 = EstablishShrine, 3 = Survive.
    fn cult_replan(&mut self, i: usize) {
        let threat = self.nearest_mask(i, Self::CULT_THREAT_MASK, u8::MAX);
        let allies = self.count_allies_near(i, CULTIST);
        if self.a.hit[i] > 0 {
            self.a.cargo[i] = 3;
            self.a.partner[i] = NO_AGENT;
            // Smoke/decoy brief blend-in grace when scattering from fire.
            self.a.disguise[i] = 1 + 75;
            self.a.behavior[i] = state::C_SCATTER;
            self.a.state_t[i] = 36;
            self.a.ability[i] = self.p.cult_replan_ticks;
            return;
        }
        if let Some((_, d2)) = threat {
            self.a.cargo[i] = 3; // Survive
            self.a.partner[i] = NO_AGENT;
            if d2 < 5.5 * 5.5 && allies < 2 {
                self.a.behavior[i] = state::C_SCATTER;
                self.a.state_t[i] = 30;
            } else if allies >= 3 && self.a.disguise[i] == 0 {
                self.a.behavior[i] = state::C_FIGHT;
            } else if self.a.disguise[i] > 0 {
                self.a.behavior[i] = state::C_EVADE;
            } else {
                self.a.behavior[i] = state::C_RETREAT;
            }
            self.a.ability[i] = self.p.cult_replan_ticks;
            return;
        }
        // Look for a convertible Civilian not already captured by an Alien (when its conversion cooldown is ready and the
        // congregation is below its cap).
        if self.a.cool[i] == 0 && self.cult_room {
            let victim = {
                let a = &*self.a;
                let (x, y) = (a.x[i], a.y[i]);
                let sense = if self.weather == Weather::Fog { SENSE * self.p.fog_sense_mult } else { SENSE };
                let mut best = usize::MAX;
                let mut bd = sense * sense;
                let mut seen = 0;
                self.live.grid.for_within(x, y, sense, |j| {
                    let j = j as usize;
                    seen += 1;
                    if j != i
                        && matches!(a.kind[j], HUMAN | INFECTED)
                        && a.flags[j] & (flag::DEAD | flag::EXITED) == 0
                        && a.behavior[j] != state::H_CAPTURED
                    {
                        let d2 = (a.x[j] - x).powi(2) + (a.y[j] - y).powi(2);
                        if d2 < bd { bd = d2; best = j; }
                    }
                    seen < SENSE_BUDGET
                });
                (best != usize::MAX && self.live.los(x, y, a.x[best], a.y[best])).then_some(best)
            };
            if let Some(v) = victim {
                self.a.cargo[i] = 1; // ConvertTarget
                self.a.partner[i] = v as u32;
                self.a.behavior[i] = state::C_APPROACH;
                self.a.ability[i] = self.p.cult_replan_ticks;
                return;
            }
        }
        if self.live.shrines.len() < self.p.max_shrines
            && allies + 1 >= self.p.cult_shrine_threshold
            && self.live.shrines.iter().all(|s| (s.x - self.a.x[i]).powi(2) + (s.y - self.a.y[i]).powi(2) > 120.0 * 120.0)
        {
            self.a.cargo[i] = 2; // EstablishShrine
            self.a.partner[i] = NO_AGENT;
            self.a.behavior[i] = state::C_GATHER;
            self.a.ability[i] = self.p.cult_replan_ticks;
            return;
        }
        self.a.cargo[i] = 0; // GrowCongregation
        self.a.partner[i] = NO_AGENT;
        self.a.behavior[i] = state::C_PATROL;
        self.a.ability[i] = self.p.cult_replan_ticks;
    }

    fn c_patrol(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        if self.a.hit[i] > 0 || self.a.ability[i] == 0 {
            self.cult_replan(i);
            if self.a.behavior[i] != state::C_PATROL { return; }
        }
        let lt = self.lt(i);
        let d = self.live.hunt.dir[lt];
        if d != NONE {
            self.follow(i, d, 0.35);
        } else {
            self.a.heading[i] += (self.rng.f32() - 0.5) * 0.45;
        }
        // Avoid lingering in open avenues; gently prefer wall cover/alleys even when calm.
        if self.tile_is_open_road(self.a.x[i], self.a.y[i]) {
            self.a.heading[i] = self.steer_cult_cover(i, None);
        }
        self.mv(i, self.p.cult_speed, step, false, None);
    }

    fn c_approach(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        if self.a.hit[i] > 0 {
            self.cult_replan(i);
            return;
        }
        if let Some((_, d2)) = self.nearest_mask(i, Self::CULT_THREAT_MASK, u8::MAX) {
            if d2 < 7.5 * 7.5 && self.a.disguise[i] == 0 {
                self.cult_replan(i);
                return;
            }
        }
        let tp = self.a.partner[i];
        let valid = tp != NO_AGENT
            && (tp as usize) < self.a.len()
            && matches!(self.a.kind[tp as usize], HUMAN | INFECTED)
            && self.a.flags[tp as usize] & (flag::DEAD | flag::EXITED) == 0
            && self.a.behavior[tp as usize] != state::H_CAPTURED;
        if !valid {
            self.a.partner[i] = NO_AGENT;
            self.cult_replan(i);
            return;
        }
        let t = tp as usize;
        let (dx, dy) = (self.a.x[t] - self.a.x[i], self.a.y[t] - self.a.y[i]);
        let r = self.p.cult_convert_range;
        if dx * dx + dy * dy <= r * r {
            let near_shrine = self.live.shrines.iter().any(|s| (s.x - self.a.x[i]).powi(2) + (s.y - self.a.y[i]).powi(2) <= 36.0 * 36.0);
            let dur = if near_shrine { (self.p.cult_convert_ticks * 3) / 4 } else { self.p.cult_convert_ticks };
            self.a.behavior[i] = state::C_CONVERT;
            self.a.timer[i] = dur.max(1);
            // Active chanting pulse temporarily breaks disguise.
            self.a.disguise[i] = 0;
            self.a.exposure[i] = self.p.cult_exposure_ticks;
            self.a.facing[i] = facing_from(self.a.facing[i], dx, dy);
            return;
        }
        self.a.heading[i] = dy.atan2(dx);
        self.mv(i, self.p.cult_speed * 1.15, step, false, Some((dx, dy)));
    }

    fn c_convert(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        if self.a.hit[i] > 0 {
            self.a.partner[i] = NO_AGENT;
            self.cult_replan(i);
            return;
        }
        if let Some((_, d2)) = self.nearest_mask(i, Self::CULT_THREAT_MASK, u8::MAX) {
            if d2 < 6.0 * 6.0 {
                self.a.partner[i] = NO_AGENT;
                self.cult_replan(i);
                return;
            }
        }
        let tp = self.a.partner[i];
        let valid = tp != NO_AGENT
            && (tp as usize) < self.a.len()
            && matches!(self.a.kind[tp as usize], HUMAN | INFECTED)
            && self.a.flags[tp as usize] & (flag::DEAD | flag::EXITED) == 0
            && self.a.behavior[tp as usize] != state::H_CAPTURED;
        if !valid {
            self.a.partner[i] = NO_AGENT;
            self.cult_replan(i);
            return;
        }
        if !self.cult_room {
            self.a.partner[i] = NO_AGENT;
            self.cult_replan(i);
            return;
        }
        let t = tp as usize;
        let (dx, dy) = (self.a.x[t] - self.a.x[i], self.a.y[t] - self.a.y[i]);
        let max_r = self.p.cult_convert_range * 1.8;
        if dx * dx + dy * dy > max_r * max_r {
            self.a.partner[i] = NO_AGENT;
            self.cult_replan(i);
            return;
        }
        self.a.facing[i] = facing_from(self.a.facing[i], dx, dy);
        let st = step as u16;
        if self.a.timer[i] > st {
            self.a.timer[i] -= st;
            return;
        }
        // Conversion complete! Grant brief blend-in grace to both so they slip into the crowd.
        self.a.timer[i] = 0;
        let grace = 1 + self.p.cult_blend_grace_ticks;
        self.a.kind[t] = CULTIST;
        self.a.flags[t] &= !(flag::ARMED | flag::CONCEALED);
        self.a.behavior[t] = state::C_PATROL;
        self.a.leader[t] = NO_AGENT;
        self.a.partner[t] = NO_AGENT;
        self.a.disguise[t] = grace;
        self.a.exposure[t] = 0;
        self.a.flash[t] = 8;
        self.a.cool[i] = 75;
        self.a.cool[t] = 75;
        self.a.partner[i] = NO_AGENT;
        if self.cultist_crowd_shield(i) >= 1 {
            self.a.disguise[i] = grace;
            self.a.exposure[i] = 0;
        }
        self.cult_replan(i);
    }

    fn c_gather(&mut self, w: u32) {
        let (i, _, _) = unpack(w);
        if self.live.shrines.len() < self.p.max_shrines {
            let (tx, ty) = ((self.a.x[i] * 0.25).floor() as i32, (self.a.y[i] * 0.25).floor() as i32);
            if let Some(li) = self.live.local_index(tx, ty) {
                if self.live.walk[li] != 0 && !Self::structure_tile(self.live.tiles[li]) {
                    self.live.set_tile(li, tile::SHRINE);
                    let (sx, sy) = ((tx as f32 + 0.5) * TILE, (ty as f32 + 0.5) * TILE);
                    self.live.shrines.push(Shrine { tx, ty, x: sx, y: sy });
                    self.events.push(format!("CULT SHRINE ESTABLISHED ({}/{})", self.live.shrines.len(), self.p.max_shrines));
                }
            }
        }
        self.cult_replan(i);
    }

    fn c_retreat(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let Some((j, d2)) = self.nearest_mask(i, Self::CULT_THREAT_MASK, u8::MAX) else {
            if self.a.exposure[i] == 0 {
                self.a.disguise[i] = 1 + self.p.cult_blend_grace_ticks;
            }
            self.cult_replan(i);
            return;
        };
        if d2 > 9.0 * 9.0 || self.cultist_crowd_shield(i) >= 2 {
            self.a.behavior[i] = state::C_EVADE;
            return self.c_evade(w);
        }
        self.a.heading[i] = self.steer_cult_cover(i, Some((self.a.x[j], self.a.y[j])));
        self.mv(i, self.p.cult_speed * 1.25, step, true, None);
        if self.a.ability[i] == 0 { self.cult_replan(i); }
    }

    fn c_evade(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let threat = self.nearest_mask(i, Self::CULT_THREAT_MASK, u8::MAX);
        if let Some((j, d2)) = threat {
            self.a.heading[i] = self.steer_cult_cover(i, Some((self.a.x[j], self.a.y[j])));
            self.mv(i, self.p.cult_speed * 1.15, step, false, None);
            if d2 > 7.0 * 7.0 && self.cultist_crowd_shield(i) >= 2 && self.a.exposure[i] == 0 {
                self.a.disguise[i] = 1 + self.p.cult_blend_grace_ticks;
                self.cult_replan(i);
            }
            return;
        }
        if self.a.exposure[i] == 0 {
            self.a.disguise[i] = 1 + self.p.cult_blend_grace_ticks;
        }
        self.cult_replan(i);
    }

    fn c_scatter(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        if self.a.state_t[i] == 36 || self.a.state_t[i] == 30 {
            self.noise.push(Noise { x: self.a.x[i], y: self.a.y[i], r: 22.0, kind: NoiseKind::Cry });
        }
        let away = self.nearest_mask(i, Self::CULT_THREAT_MASK, u8::MAX).map(|(j, _)| (self.a.x[j], self.a.y[j]));
        self.a.heading[i] = self.steer_cult_cover(i, away);
        self.mv(i, self.p.cult_speed * 1.35, step, true, None);
        if self.tick_timer(i, step) {
            self.a.behavior[i] = state::C_EVADE;
            self.a.ability[i] = self.p.cult_replan_ticks;
        }
    }

    fn c_fight(&mut self, w: u32) {
        let (i, step, full) = unpack(w);
        let Some((j, d2)) = self.nearest_mask(i, Self::CULT_THREAT_MASK, u8::MAX) else {
            self.cult_replan(i);
            return;
        };
        let (dx, dy) = (self.a.x[j] - self.a.x[i], self.a.y[j] - self.a.y[i]);
        let r = self.p.bite_range * 1.1;
        if d2 <= r * r && self.a.cool[i] == 0 {
            self.a.disguise[i] = 0;
            self.a.exposure[i] = self.p.cult_exposure_ticks;
            self.damage_agent(j, 1, full);
            self.a.cool[i] = 28;
            self.a.facing[i] = facing_from(self.a.facing[i], dx, dy);
            return;
        }
        self.a.heading[i] = dy.atan2(dx);
        self.mv(i, self.p.cult_speed * 1.1, step, false, Some((dx, dy)));
        if self.a.ability[i] == 0 { self.cult_replan(i); }
    }

    // ------------------------------------------------------------ Army FSM (infantry + vehicle chassis)

    #[inline]
    fn nearest_outpost(&self, x: f32, y: f32) -> Option<(usize, f32)> {
        self.live
            .outposts
            .iter()
            .enumerate()
            .map(|(idx, o)| (idx, (o.x - x).powi(2) + (o.y - y).powi(2)))
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
    }

    #[inline]
    fn is_vehicle(&self, i: usize) -> bool {
        self.a.variant[i] == variant::ARMY_VEHICLE && self.a.chassis[i] != u16::MAX
    }

    /// Reusable large-entity chassis movement: turn inertia, momentum, road vs. off-road
    /// speed, road bias, multi-cell footprint collision, and faction-agnostic ramming/crush
    /// (nudging non-hostile agents clear harmlessly).
    fn mv_chassis(&mut self, i: usize, desired_h: f32, speed: f32, step: f32) {
        let ci = self.a.chassis[i] as usize;
        let Some(mut ch) = self.live.chassis.get(ci).copied() else { return; };
        let (x, y) = (self.a.x[i], self.a.y[i]);
        // Pick best heading among desired and ±0.45 with road bias.
        let mut target_h = desired_h;
        let mut best_score = f32::NEG_INFINITY;
        for ang in [-0.45f32, 0.0, 0.45] {
            let h = desired_h + ang;
            let (px, py) = (x + h.cos() * 6.0, y + h.sin() * 6.0);
            if !self.live.chassis_free(px, py, ch.half_extent) { continue; }
            let li = self.live.local_tile(px, py);
            let road_bonus = if (self.live.tile_flags[li] & tile_flag::ROAD) != 0 {
                1.0
            } else {
                0.0
            };
            let score = road_bonus - ang.abs() * 0.5;
            if score > best_score {
                best_score = score;
                target_h = h;
            }
        }
        // Apply turn inertia.
        let mut diff = target_h - self.a.heading[i];
        while diff > std::f32::consts::PI { diff -= std::f32::consts::TAU; }
        while diff < -std::f32::consts::PI { diff += std::f32::consts::TAU; }
        let max_turn = ch.turn_rate * step;
        self.a.heading[i] += diff.clamp(-max_turn, max_turn);
        let h = self.a.heading[i];

        // Road vs. off-road speed cap and momentum.
        let cur_li = self.live.local_tile(x, y);
        let on_road = (self.live.tile_flags[cur_li] & tile_flag::ROAD) != 0;
        let surface_cap = if on_road { ch.road_speed } else { ch.offroad_speed };
        let target_v = speed.min(surface_cap);
        let dv = (target_v - ch.speed).clamp(-ch.accel * step, ch.accel * step);
        ch.speed = (ch.speed + dv).clamp(0.0, surface_cap);

        let (dx, dy) = (h.cos() * ch.speed * step, h.sin() * ch.speed * step);
        let (nx, ny) = (x + dx, y + dy);
        if self.live.chassis_free(nx, ny, ch.half_extent) {
            self.a.x[i] = nx;
            self.a.y[i] = ny;
            self.a.flags[i] |= flag::MOVING;
        } else if self.live.chassis_free(nx, y, ch.half_extent) {
            self.a.x[i] = nx;
            self.a.flags[i] |= flag::MOVING;
            ch.speed *= 0.65;
        } else if self.live.chassis_free(x, ny, ch.half_extent) {
            self.a.y[i] = ny;
            self.a.flags[i] |= flag::MOVING;
            ch.speed *= 0.65;
        } else {
            self.a.heading[i] += 0.6;
            ch.speed *= 0.35;
        }
        self.a.facing[i] = facing_from(self.a.facing[i], h.cos(), h.sin());

        // Ram/crush hostiles in front/under footprint; nudge non-hostiles clear.
        if ch.ram_cool == 0 && ch.speed >= ch.offroad_speed * 0.4 {
            let (vx, vy) = (self.a.x[i], self.a.y[i]);
            let r = ch.radius + 1.5;
            let r2 = r * r;
            let my_faction = faction::of_kind(self.a.kind[i]);
            let hostile_mask = self.p.hostile_mask(my_faction);
            let ram_dmg = ((ch.mass * ch.speed).ceil() as u16).max(2);
            let mut rammed = false;
            let mut victims: [usize; 4] = [usize::MAX; 4];
            let mut vc = 0usize;
            let mut nudges: [(usize, f32, f32); 4] = [(usize::MAX, 0.0, 0.0); 4];
            let mut nc = 0usize;
            self.live.grid.for_within(vx, vy, r, |j| {
                let j = j as usize;
                if j != i && j < self.a.len() && self.a.flags[j] & (flag::DEAD | flag::EXITED) == 0 {
                    let rx = self.a.x[j] - vx;
                    let ry = self.a.y[j] - vy;
                    let d2 = rx * rx + ry * ry;
                    if d2 <= r2 {
                        let f = faction::of_kind(self.a.kind[j]);
                        if (hostile_mask & faction::bit(f)) != 0 {
                            if vc < 4 && self.can_acquire_target(i, j, d2) {
                                victims[vc] = j;
                                vc += 1;
                            }
                        } else if nc < 4 && d2 > 1e-4 {
                            let inv = 1.5 / d2.sqrt();
                            nudges[nc] = (j, rx * inv, ry * inv);
                            nc += 1;
                        }
                    }
                }
                vc < 4 || nc < 4
            });
            for &(j, nx, ny) in &nudges[..nc] {
                let (px, py) = (self.a.x[j] + nx, self.a.y[j] + ny);
                if self.live.free(px, py) {
                    self.a.x[j] = px;
                    self.a.y[j] = py;
                }
            }
            for &j in &victims[..vc] {
                self.damage_agent(j, ram_dmg, true);
                rammed = true;
            }
            if rammed {
                ch.ram_cool = 12;
            }
        }
        if let Some(cm) = self.live.chassis.get_mut(ci) {
            cm.speed = ch.speed;
            cm.ram_cool = ch.ram_cool;
        }
    }

    #[inline]
    fn count_hostiles_near(&self, i: usize, r: f32) -> usize {
        let a = &*self.a;
        let (x, y) = (a.x[i], a.y[i]);
        let r2 = r * r;
        let mask = self.p.hostile_mask(faction::of_kind(a.kind[i]));
        let vk = a.kind[i];
        let check_stealth = vk == ARMY || vk == ROBOT || (vk == HUMAN && a.flags[i] & flag::ARMED != 0);
        let mut count = 0usize;
        self.live.grid.for_within(x, y, r, |j| {
            let j = j as usize;
            if j != i
                && j < a.len()
                && (mask & faction::bit(faction::of_kind(a.kind[j]))) != 0
                && a.flags[j] & (flag::DEAD | flag::EXITED) == 0
            {
                let d2 = (a.x[j] - x).powi(2) + (a.y[j] - y).powi(2);
                if d2 <= r2 && (!check_stealth || self.can_acquire_target(i, j, d2)) {
                    count += 1;
                }
            }
            count < 3
        });
        count
    }

    fn army_shoot(&mut self, w: u32, j: usize, suppress: bool) {
        let (i, _, full) = unpack(w);
        if self.a.ammo[i] == 0 || self.a.cool[i] > 0 { return; }
        let is_veh = self.is_vehicle(i);
        self.a.ammo[i] -= 1;
        self.a.cool[i] = match (is_veh, suppress) {
            (true, true) => 12,
            (true, false) => 18,
            (false, true) => 18,
            (false, false) => 28,
        };
        let noise_mult = if suppress { 1.15 } else { 1.0 };
        self.noise.push(Noise {
            x: self.a.x[i],
            y: self.a.y[i],
            r: (if is_veh { self.p.gun_noise * 1.25 } else { self.p.gun_noise }) * noise_mult,
            kind: NoiseKind::Gunshot,
        });
        if full {
            self.tracers.push(Tracer { x0: self.a.x[i], y0: self.a.y[i], x1: self.a.x[j], y1: self.a.y[j], t: 3 });
        }
        if suppress {
            self.a.hit[j] = self.a.hit[j].max(6);
        }
        let hit_p = match (is_veh, suppress) {
            (true, true) => 0.45,
            (true, false) => 0.65,
            (false, true) => 0.30,
            (false, false) => 0.45,
        };
        if self.rng.f32() < hit_p {
            let dmg = if is_veh { 3 } else { 1 };
            if self.a.variant[j] == variant::BRUTE && self.a.kind[j] == ZOMBIE && self.a.ammo[j] > dmg as u8 {
                self.a.ammo[j] -= dmg as u8;
                self.a.hit[j] = 6;
            } else {
                self.damage_agent(j, dmg, full);
            }
        }
        let (dx, dy) = (self.a.x[j] - self.a.x[i], self.a.y[j] - self.a.y[i]);
        self.a.facing[i] = facing_from(self.a.facing[i], dx, dy);
    }

    fn army_needs_rtb(&self, i: usize) -> bool {
        if self.live.outposts.is_empty() { return false; }
        if self.a.ammo[i] == 0 { return true; }
        if self.is_vehicle(i) {
            if let Some(ch) = self.live.chassis.get(self.a.chassis[i] as usize) {
                return ch.hp * 3 <= ch.max_hp;
            }
        }
        false
    }

    fn m_patrol(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        if self.army_needs_rtb(i) {
            self.a.behavior[i] = state::M_RTB;
            return self.m_rtb(w);
        }
        if let Some((j, _)) = self.nearest_hostile(i) {
            self.a.goal_x[i] = self.a.x[j];
            self.a.goal_y[i] = self.a.y[j];
            self.a.behavior[i] = state::M_ADVANCE;
            return self.m_advance(w);
        }
        let (x, y) = (self.a.x[i], self.a.y[i]);
        let mut h = self.a.heading[i] + (self.rng.f32() - 0.5) * 0.25;
        if self.live.danger_near(x, y) && self.live.danger_at(x, y) >= self.p.danger_alert {
            let (gx, gy) = self.live.danger_grad(x, y);
            if gx * gx + gy * gy > 1e-4 {
                h = gy.atan2(gx);
            }
        } else if let Some((oidx, d2)) = self.nearest_outpost(x, y) {
            if d2 > 180.0 * 180.0 {
                let op = &self.live.outposts[oidx];
                h = (op.y - y).atan2(op.x - x);
            }
        }
        if self.is_vehicle(i) {
            self.mv_chassis(i, h, self.p.vehicle_speed * 0.7, step);
        } else {
            self.a.heading[i] = h;
            self.mv(i, self.p.army_speed * 0.85, step, false, None);
        }
    }

    fn m_advance(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        if self.army_needs_rtb(i) {
            self.a.behavior[i] = state::M_RTB;
            return self.m_rtb(w);
        }
        let Some((j, d2)) = self.nearest_hostile(i) else {
            self.a.behavior[i] = state::M_REGROUP;
            self.a.state_t[i] = 45;
            return;
        };
        let (dx, dy) = (self.a.x[j] - self.a.x[i], self.a.y[j] - self.a.y[i]);
        let is_veh = self.is_vehicle(i);
        let range = if is_veh { self.p.vehicle_shoot_range } else { self.p.army_shoot_range };
        if d2 <= range * range {
            if is_veh {
                let has_cargo = self.live.chassis.get(self.a.chassis[i] as usize).map_or(false, |ch| ch.cargo > 0);
                if has_cargo {
                    self.a.behavior[i] = state::M_DEPLOY;
                    self.a.state_t[i] = 18;
                    return self.m_deploy(w);
                }
            }
            self.a.behavior[i] = state::M_ENGAGE;
            return self.m_engage(w);
        }
        let h = dy.atan2(dx);
        if is_veh {
            self.mv_chassis(i, h, self.p.vehicle_speed, step);
        } else {
            self.a.heading[i] = h;
            self.mv(i, self.p.army_speed * 1.15, step, true, Some((dx, dy)));
        }
    }

    fn m_engage(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        if self.army_needs_rtb(i) {
            self.a.behavior[i] = state::M_RTB;
            return self.m_rtb(w);
        }
        let Some((j, d2)) = self.nearest_hostile(i) else {
            self.a.behavior[i] = state::M_REGROUP;
            self.a.state_t[i] = 45;
            return;
        };
        let is_veh = self.is_vehicle(i);
        let range = if is_veh { self.p.vehicle_shoot_range } else { self.p.army_shoot_range };
        if d2 > (range * 1.2).powi(2) {
            self.a.behavior[i] = state::M_ADVANCE;
            return;
        }
        if is_veh {
            let has_cargo = self.live.chassis.get(self.a.chassis[i] as usize).map_or(false, |ch| ch.cargo > 0);
            if has_cargo && d2 <= range * range {
                self.a.behavior[i] = state::M_DEPLOY;
                self.a.state_t[i] = 18;
                return self.m_deploy(w);
            }
        }
        if self.count_hostiles_near(i, range) >= 2 {
            self.a.behavior[i] = state::M_SUPPRESS;
            return self.m_suppress(w);
        }
        self.army_shoot(w, j, false);
        let _ = step;
    }

    fn m_suppress(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        if self.army_needs_rtb(i) {
            self.a.behavior[i] = state::M_RTB;
            return self.m_rtb(w);
        }
        let Some((j, d2)) = self.nearest_hostile(i) else {
            self.a.behavior[i] = state::M_REGROUP;
            self.a.state_t[i] = 45;
            return;
        };
        let is_veh = self.is_vehicle(i);
        let range = if is_veh { self.p.vehicle_shoot_range } else { self.p.army_shoot_range };
        if d2 > (range * 1.25).powi(2) {
            self.a.behavior[i] = state::M_ADVANCE;
            return;
        }
        if self.count_hostiles_near(i, range) < 2 {
            self.a.behavior[i] = state::M_ENGAGE;
            return;
        }
        self.army_shoot(w, j, true);
        let _ = step;
    }

    fn m_deploy(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        if self.army_needs_rtb(i) {
            self.a.behavior[i] = state::M_RTB;
            return self.m_rtb(w);
        }
        let is_veh = self.is_vehicle(i);
        let done = self.tick_timer(i, step);
        if is_veh {
            let ci = self.a.chassis[i] as usize;
            let mut cargo_left = 0u8;
            let mut deployed = false;
            if let Some(ch) = self.live.chassis.get_mut(ci) {
                ch.speed *= 0.5;
                if ch.cargo > 0 && (done || self.a.state_t[i] % 6 == 0) {
                    ch.cargo -= 1;
                    deployed = true;
                }
                cargo_left = ch.cargo;
            }
            if deployed {
                let h = self.a.heading[i];
                let (dx, dy) = (self.a.x[i] - h.cos() * 4.0, self.a.y[i] - h.sin() * 4.0);
                self.deploys.push((dx, dy, self.a.home[i]));
            }
            if cargo_left == 0 || done {
                self.a.behavior[i] = if self.nearest_hostile(i).is_some() { state::M_ENGAGE } else { state::M_PATROL };
            }
        } else if done {
            self.a.behavior[i] = state::M_ENGAGE;
        }
    }

    fn m_regroup(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        if self.army_needs_rtb(i) {
            self.a.behavior[i] = state::M_RTB;
            return self.m_rtb(w);
        }
        if self.nearest_hostile(i).is_some() {
            self.a.behavior[i] = state::M_ADVANCE;
            return self.m_advance(w);
        }
        if let Some((oidx, _)) = self.nearest_outpost(self.a.x[i], self.a.y[i]) {
            let op = &self.live.outposts[oidx];
            let h = (op.y - self.a.y[i]).atan2(op.x - self.a.x[i]);
            if self.is_vehicle(i) {
                self.mv_chassis(i, h, self.p.vehicle_speed * 0.65, step);
            } else {
                self.a.heading[i] = h;
                self.mv(i, self.p.army_speed * 0.9, step, false, None);
            }
        }
        if self.tick_timer(i, step) {
            self.a.behavior[i] = state::M_PATROL;
        }
    }

    fn m_rtb(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let (x, y) = (self.a.x[i], self.a.y[i]);
        let Some((oidx, d2)) = self.nearest_outpost(x, y) else {
            self.a.behavior[i] = state::M_PATROL;
            return;
        };
        if d2 <= 10.0 * 10.0 {
            if self.is_vehicle(i) {
                self.a.ammo[i] = self.p.vehicle_ammo;
                if let Some(ch) = self.live.chassis.get_mut(self.a.chassis[i] as usize) {
                    ch.hp = ch.max_hp;
                    ch.cargo = ch.max_cargo;
                }
            } else {
                self.a.ammo[i] = self.p.army_ammo;
            }
            self.a.behavior[i] = state::M_PATROL;
            return;
        }
        let op = &self.live.outposts[oidx];
        let h = (op.y - y).atan2(op.x - x);
        if self.is_vehicle(i) {
            self.mv_chassis(i, h, self.p.vehicle_speed * 0.85, step);
        } else {
            self.a.heading[i] = h;
            self.mv(i, self.p.army_speed, step, false, None);
        }
    }

    // ------------------------------------------------------------ Phase 2: Tentacles (fixed-size sewer chain FSM)

    #[inline]
    fn tentacle_chain_idx(&self, i: usize) -> Option<usize> {
        let h = self.a.home[i];
        (h > 0 && (h as usize - 1) < self.live.tentacles.len()).then_some(h as usize - 1)
    }

    fn tentacle_sync_chain(&mut self, i: usize, extend: f32, angle: f32, taut: bool) -> (f32, f32) {
        let Some(ci) = self.tentacle_chain_idx(i) else { return (self.a.x[i], self.a.y[i]); };
        let reach = self.p.tentacle_reach;
        let phase = (self.tick as f32) * 0.14 + self.a.phase[i] as f32 * 0.1;
        let ch = &mut self.live.tentacles[ci];
        ch.extend = extend.clamp(0.0, 1.0);
        ch.sweep_angle = angle;
        ch.update_chain(reach, phase, taut);
        ch.tip()
    }

    fn tentacle_release_partner(&mut self, i: usize) {
        let p = self.a.partner[i];
        if p != NO_AGENT && (p as usize) < self.a.len() && self.a.partner[p as usize] == i as u32 {
            self.a.partner[p as usize] = NO_AGENT;
            if self.a.behavior[p as usize] == state::H_CAPTURED {
                self.a.behavior[p as usize] = match self.a.kind[p as usize] {
                    ZOMBIE => state::Z_WANDER,
                    CULTIST => state::C_PATROL,
                    ALIEN => state::A_LURK,
                    ROBOT => state::R_SCOUT,
                    ARMY => state::M_PATROL,
                    MYCELIUM => state::S_SHAMBLE,
                    _ => state::H_ALERT,
                };
                self.a.state_t[p as usize] = 60;
            }
        }
        self.a.partner[i] = NO_AGENT;
    }

    fn t_dormant(&mut self, w: u32) {
        let (i, _, _) = unpack(w);
        self.tentacle_sync_chain(i, 0.0, self.a.heading[i], false);
        if self.a.ability[i] > 0 { return; }
        let (ax, ay) = (self.a.x[i], self.a.y[i]);
        let r = self.p.tentacle_sense_range;
        let r2 = r * r;
        let danger = if self.live.danger_near(ax, ay) { self.live.danger_at(ax, ay) } else { 0.0 };
        let mut vib_target: Option<(f32, f32)> = None;
        let mut seen = 0usize;
        self.live.grid.for_within(ax, ay, r, |j| {
            let j = j as usize;
            seen += 1;
            if j != i
                && j < self.a.len()
                && self.a.kind[j] != TENTACLE
                && self.a.flags[j] & (flag::DEAD | flag::EXITED) == 0
                && (self.a.x[j] - ax).powi(2) + (self.a.y[j] - ay).powi(2) <= r2
                && (self.a.flags[j] & flag::MOVING != 0 || danger >= self.p.tentacle_vibration_thresh)
            {
                vib_target = Some((self.a.x[j], self.a.y[j]));
                return false;
            }
            seen < 24
        });
        if let Some((gx, gy)) = vib_target {
            self.a.goal_x[i] = gx;
            self.a.goal_y[i] = gy;
            self.a.behavior[i] = state::T_SENSE;
            self.a.state_t[i] = self.p.tentacle_sense_ticks;
            self.a.heading[i] = (gy - ay).atan2(gx - ax);
        }
    }

    fn t_sense(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let (ax, ay) = (self.a.x[i], self.a.y[i]);
        let ang = (self.a.goal_y[i] - ay).atan2(self.a.goal_x[i] - ax);
        self.a.heading[i] = ang;
        self.tentacle_sync_chain(i, 0.08, ang, false);
        if self.tick_timer(i, step) {
            self.a.behavior[i] = state::T_ERUPT;
            self.a.state_t[i] = self.p.tentacle_erupt_ticks;
            self.a.flash[i] = 4;
            self.noise.push(Noise { x: ax, y: ay, r: 32.0, kind: NoiseKind::Bash });
        }
    }

    fn t_erupt(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let (ax, ay) = (self.a.x[i], self.a.y[i]);
        let ang = (self.a.goal_y[i] - ay).atan2(self.a.goal_x[i] - ax);
        let total = self.p.tentacle_erupt_ticks.max(1) as f32;
        let prog = 1.0 - (self.a.state_t[i] as f32 / total);
        self.a.heading[i] = ang;
        self.tentacle_sync_chain(i, prog.clamp(0.1, 1.0), ang, false);
        if self.tick_timer(i, step) {
            self.a.behavior[i] = state::T_SWEEP;
            self.a.state_t[i] = self.p.tentacle_sweep_ticks;
        }
    }

    fn t_sweep(&mut self, w: u32) {
        let (i, step, full) = unpack(w);
        let (ax, ay) = (self.a.x[i], self.a.y[i]);
        let mut sweep_dir = 1.0f32;
        if let Some(ci) = self.tentacle_chain_idx(i) {
            sweep_dir = self.live.tentacles[ci].sweep_dir;
        }
        let ang = self.a.heading[i] + sweep_dir * 0.09 * step;
        self.a.heading[i] = ang;
        self.a.facing[i] = facing_from(self.a.facing[i], ang.cos(), ang.sin());
        let (tip_x, tip_y) = self.tentacle_sync_chain(i, 1.0, ang, false);

        let gr = self.p.tentacle_grapple_range;
        let gr2 = gr * gr;
        let mask = self.p.hostile_mask(faction::TENTACLE);
        let mut victim = usize::MAX;
        let mut bd = gr2;
        let mut seen = 0usize;
        self.live.grid.for_within(tip_x, tip_y, gr, |j| {
            let j = j as usize;
            seen += 1;
            if j != i
                && j < self.a.len()
                && (mask & faction::bit(faction::of_kind(self.a.kind[j]))) != 0
                && self.a.flags[j] & (flag::DEAD | flag::EXITED) == 0
                && self.a.kind[j] != BLOB
                && self.a.behavior[j] != state::H_CAPTURED
                && self.a.chassis[j] == u16::MAX
            {
                let d2 = (self.a.x[j] - tip_x).powi(2) + (self.a.y[j] - tip_y).powi(2);
                if d2 < bd {
                    bd = d2;
                    victim = j;
                }
            }
            seen < 16
        });
        if victim != usize::MAX {
            self.a.partner[i] = victim as u32;
            self.a.partner[victim] = i as u32;
            self.a.behavior[victim] = state::H_CAPTURED;
            self.a.heading[i] = (self.a.y[victim] - ay).atan2(self.a.x[victim] - ax);
            self.a.behavior[i] = state::T_DRAG;
            self.a.state_t[i] = 90;
            if full { self.a.flash[i] = 4; }
            return;
        }
        if self.tick_timer(i, step) {
            if let Some(ci) = self.tentacle_chain_idx(i) {
                self.live.tentacles[ci].sweep_dir = -sweep_dir;
            }
            self.a.behavior[i] = state::T_RETRACT;
            self.a.state_t[i] = self.p.tentacle_erupt_ticks;
        }
    }

    fn t_drag(&mut self, w: u32) {
        let (i, step, full) = unpack(w);
        let p = self.a.partner[i];
        let valid = p != NO_AGENT
            && (p as usize) < self.a.len()
            && self.a.flags[p as usize] & (flag::DEAD | flag::EXITED) == 0
            && self.a.partner[p as usize] == i as u32;
        if !valid {
            self.a.partner[i] = NO_AGENT;
            self.a.behavior[i] = state::T_RETRACT;
            self.a.state_t[i] = self.p.tentacle_erupt_ticks;
            return;
        }
        let v = p as usize;
        let (ax, ay) = (self.a.x[i], self.a.y[i]);
        let Some(ci) = self.tentacle_chain_idx(i) else {
            self.tentacle_release_partner(i);
            self.a.behavior[i] = state::T_RETRACT;
            self.a.state_t[i] = self.p.tentacle_erupt_ticks;
            return;
        };
        let next_ext = (self.live.tentacles[ci].extend - 0.045 * step).max(0.0);
        let ang = (self.a.y[v] - ay).atan2(self.a.x[v] - ax);
        self.a.heading[i] = ang;
        let (tip_x, tip_y) = self.tentacle_sync_chain(i, next_ext, ang, true);
        self.a.x[v] = tip_x;
        self.a.y[v] = tip_y;
        self.a.behavior[v] = state::H_CAPTURED;
        if next_ext <= 0.12 {
            self.tentacle_release_partner(i);
            self.damage_agent(v, 99, full);
            self.a.behavior[i] = state::T_RETRACT;
            self.a.state_t[i] = self.p.tentacle_erupt_ticks;
            if full { self.live.splat(self.rng, ax, ay, 3.5); }
            return;
        }
        if self.tick_timer(i, step) {
            self.tentacle_release_partner(i);
            self.a.behavior[i] = state::T_RETRACT;
            self.a.state_t[i] = self.p.tentacle_erupt_ticks;
        }
    }

    fn t_retract(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let total = self.p.tentacle_erupt_ticks.max(1) as f32;
        let prog = (self.a.state_t[i] as f32 / total).clamp(0.0, 1.0);
        self.tentacle_sync_chain(i, prog, self.a.heading[i], false);
        if self.tick_timer(i, step) {
            self.tentacle_sync_chain(i, 0.0, self.a.heading[i], false);
            self.a.behavior[i] = state::T_DORMANT;
            self.a.ability[i] = self.p.tentacle_cooldown;
        }
    }

    // ------------------------------------------------------------ Phase 2: Blob Monster (chassis ooze/engulf/digest/split FSM)

    fn b_ooze(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let ci = self.a.chassis[i] as usize;
        if ci >= self.live.chassis.len() || !self.live.chassis[ci].alive {
            self.a.flags[i] |= flag::DEAD;
            return;
        }
        let mass = self.live.chassis[ci].mass;
        let radius = self.live.chassis[ci].radius;
        if mass >= self.p.blob_split_mass {
            self.a.behavior[i] = state::B_SPLIT;
            return self.b_split(w);
        }
        let (x, y) = (self.a.x[i], self.a.y[i]);
        let r_eng = radius + 2.5;
        let r_eng2 = r_eng * r_eng;
        let mask = self.p.hostile_mask(faction::BLOB);
        let mut prey = false;
        let mut seen = 0usize;
        self.live.grid.for_within(x, y, r_eng, |j| {
            let j = j as usize;
            seen += 1;
            if j != i
                && j < self.a.len()
                && (mask & faction::bit(faction::of_kind(self.a.kind[j]))) != 0
                && self.a.flags[j] & (flag::DEAD | flag::EXITED) == 0
                && (self.a.x[j] - x).powi(2) + (self.a.y[j] - y).powi(2) <= r_eng2
            {
                prey = true;
                return false;
            }
            seen < 16
        });
        if prey {
            self.a.behavior[i] = state::B_ENGULF;
            self.a.state_t[i] = self.p.blob_engulf_ticks;
            return self.b_engulf(w);
        }

        // Ooze toward the highest-density coarse grid cell in a 5×5 neighborhood.
        let g = &self.live.grid;
        let (cx, cy) = g.cell_xy(x, y);
        let x0 = cx.saturating_sub(2);
        let y0 = cy.saturating_sub(2);
        let x1 = (cx + 2).min(g.cw - 1);
        let y1 = (cy + 2).min(g.ch - 1);
        let mut best_count = 1usize;
        let mut target_h = self.a.heading[i] + (self.rng.f32() - 0.5) * 0.12;
        for gy in y0..=y1 {
            for gx in x0..=x1 {
                if gx == cx && gy == cy { continue; }
                let cnt = g.count(gy * g.cw + gx);
                if cnt > best_count {
                    best_count = cnt;
                    let tx = g.ox + (gx as f32 + 0.5) * g.cell;
                    let ty = g.oy + (gy as f32 + 0.5) * g.cell;
                    target_h = (ty - y).atan2(tx - x);
                }
            }
        }
        self.mv_chassis(i, target_h, self.p.blob_speed, step);
    }

    fn b_engulf(&mut self, w: u32) {
        let (i, step, full) = unpack(w);
        let ci = self.a.chassis[i] as usize;
        if ci >= self.live.chassis.len() || !self.live.chassis[ci].alive {
            self.a.flags[i] |= flag::DEAD;
            return;
        }
        let (x, y) = (self.a.x[i], self.a.y[i]);
        let r = self.live.chassis[ci].radius + 2.5;
        let r2 = r * r;
        let mask = self.p.hostile_mask(faction::BLOB);
        let mut victims = [usize::MAX; 3];
        let mut vc = 0usize;
        let mut seen = 0usize;
        self.live.grid.for_within(x, y, r, |j| {
            let j = j as usize;
            seen += 1;
            if j != i
                && j < self.a.len()
                && (mask & faction::bit(faction::of_kind(self.a.kind[j]))) != 0
                && self.a.flags[j] & (flag::DEAD | flag::EXITED) == 0
                && (self.a.x[j] - x).powi(2) + (self.a.y[j] - y).powi(2) <= r2
                && vc < 3
            {
                victims[vc] = j;
                vc += 1;
            }
            vc < 3 && seen < 20
        });
        for &v in &victims[..vc] {
            if self.damage_agent(v, 99, full) {
                let ch = &mut self.live.chassis[ci];
                ch.cargo = ch.cargo.saturating_add(1).min(ch.max_cargo);
            }
        }
        if self.live.chassis[ci].cargo > 0 || self.tick_timer(i, step) {
            if self.live.chassis[ci].cargo > 0 {
                self.a.behavior[i] = state::B_DIGEST;
                self.a.state_t[i] = self.p.blob_digest_ticks;
            } else {
                self.a.behavior[i] = state::B_OOZE;
            }
        }
    }

    fn b_digest(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let ci = self.a.chassis[i] as usize;
        if ci >= self.live.chassis.len() || !self.live.chassis[ci].alive {
            self.a.flags[i] |= flag::DEAD;
            return;
        }
        if self.tick_timer(i, step) {
            let split_ready = {
                let ch = &mut self.live.chassis[ci];
                let gain = ch.cargo as f32 * self.p.blob_mass_per_kill;
                ch.cargo = 0;
                ch.mass += gain;
                let updated = blob_chassis_from_mass(ch.mass, self.p.blob_speed);
                ch.radius = updated.radius;
                ch.half_extent = updated.half_extent;
                ch.sprite_scale = updated.sprite_scale;
                ch.max_hp = updated.max_hp;
                ch.hp = updated.max_hp.min(ch.hp.saturating_add((gain * 2.0) as u16));
                ch.mass >= self.p.blob_split_mass
            };
            if split_ready {
                self.a.behavior[i] = state::B_SPLIT;
            } else {
                self.a.behavior[i] = state::B_OOZE;
            }
        }
    }

    fn b_split(&mut self, w: u32) {
        let (i, _, full) = unpack(w);
        let ci = self.a.chassis[i] as usize;
        if ci >= self.live.chassis.len() || !self.live.chassis[ci].alive {
            self.a.flags[i] |= flag::DEAD;
            return;
        }
        let blob_cap = self.p.effective_faction_cap(faction::BLOB);
        if self.faction_pop[faction::BLOB as usize] + self.blob_splits.len() >= blob_cap {
            self.a.behavior[i] = state::B_OOZE;
            return;
        }
        let child_mass = {
            let ch = &mut self.live.chassis[ci];
            let half = (ch.mass * 0.5).max(self.p.blob_init_mass * 0.75);
            ch.mass = half;
            let updated = blob_chassis_from_mass(half, self.p.blob_speed);
            ch.radius = updated.radius;
            ch.half_extent = updated.half_extent;
            ch.sprite_scale = updated.sprite_scale;
            ch.max_hp = updated.max_hp;
            ch.hp = updated.hp;
            half
        };
        let ang = self.rng.angle();
        let off = 4.0;
        self.blob_splits.push((self.a.x[i] + ang.cos() * off, self.a.y[i] + ang.sin() * off, child_mass));
        if full { self.a.flash[i] = 6; }
        self.a.behavior[i] = state::B_OOZE;
    }

    // ------------------------------------------------------------ Phase 2: Mycelium Spore-Walkers

    fn s_shamble(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        if let Some((j, d2)) = self.nearest_hostile(i) {
            self.a.goal_x[i] = self.a.x[j];
            self.a.goal_y[i] = self.a.y[j];
            let h = (self.a.y[j] - self.a.y[i]).atan2(self.a.x[j] - self.a.x[i]);
            self.a.heading[i] = h;
            let ar = self.p.spore_attack_range;
            if d2 <= ar * ar {
                self.a.behavior[i] = state::S_INFECT;
                self.a.state_t[i] = 15;
                return self.s_infect(w);
            }
            self.mv(i, self.p.spore_speed * 1.15, step, false, Some((self.a.x[j] - self.a.x[i], self.a.y[j] - self.a.y[i])));
            return;
        }
        // Periodically bloom a fungal patch beneath itself.
        if self.a.ability[i] == 0 {
            let li = self.live.local_tile(self.a.x[i], self.a.y[i]);
            if self.live.tiles[li] != tile::MYCELIUM && self.live.mycelium_tiles < self.p.max_mycelium_tiles {
                self.a.behavior[i] = state::S_BLOOM;
                self.a.state_t[i] = 20;
                return;
            }
        }
        self.a.heading[i] += (self.rng.f32() - 0.5) * 0.25;
        self.mv(i, self.p.spore_speed, step, false, None);
    }

    fn s_infect(&mut self, w: u32) {
        let (i, step, full) = unpack(w);
        if let Some((j, d2)) = self.nearest_hostile(i) {
            let ar = self.p.spore_attack_range;
            if d2 <= ar * ar && self.a.cool[i] == 0 {
                self.a.cool[i] = 25;
                let li = self.live.local_tile(self.a.x[j], self.a.y[j]);
                if self.live.tiles[li] != tile::MYCELIUM && self.live.walk[li] != 0 && self.live.tile_flags[li] & tile_flag::PROTECTED == 0 {
                    self.live.set_tile(li, tile::MYCELIUM);
                    self.live.mycelium_tiles += 1;
                }
                self.damage_agent(j, 1, full);
            }
        }
        if self.tick_timer(i, step) {
            self.a.behavior[i] = state::S_SHAMBLE;
        }
    }

    fn s_bloom(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        if self.tick_timer(i, step) {
            let (x, y) = (self.a.x[i], self.a.y[i]);
            let li = self.live.local_tile(x, y);
            if self.live.walk[li] != 0
                && self.live.tiles[li] != tile::MYCELIUM
                && self.live.tile_flags[li] & tile_flag::PROTECTED == 0
                && self.live.mycelium_tiles < self.p.max_mycelium_tiles
            {
                self.live.set_tile(li, tile::MYCELIUM);
                self.live.mycelium_tiles += 1;
            }
            let (ox, oy) = (self.live.ox as f32 * TILE, self.live.oy as f32 * TILE);
            let dw = self.live.dw;
            let cx = (((x - ox) / DANGER_CELL) as i32).clamp(0, dw as i32 - 1) as usize;
            let cy = (((y - oy) / DANGER_CELL) as i32).clamp(0, dw as i32 - 1) as usize;
            self.live.mycelium_coarse[cy * dw + cx] = (self.live.mycelium_coarse[cy * dw + cx] + 0.35).min(1.0);
            self.a.ability[i] = 180;
            self.a.behavior[i] = state::S_SHAMBLE;
        }
    }

    // -------------------------------------------------------- Hazmat / Fire Crew (GOAP + FSM)

    /// Fixed-priority zero-alloc GOAP planner for Hazmat crews weighing rescue vs. containment.
    fn hazmat_replan(&mut self, i: usize) {
        let (x, y) = (self.a.x[i], self.a.y[i]);
        // 1. Retreat if injured or outnumbered by close hostiles.
        if let Some((hj, d2)) = self.nearest_hostile(i) {
            let near_cnt = self.count_hostiles_near(i, 8.0);
            if d2 < 6.0 * 6.0 && (self.a.hit[i] > 0 || near_cnt >= 2) {
                self.a.goal_x[i] = self.a.x[hj];
                self.a.goal_y[i] = self.a.y[hj];
                self.a.behavior[i] = state::HZ_RETREAT;
                self.a.state_t[i] = 36;
                self.a.ability[i] = self.p.hazmat_replan_ticks;
                return;
            }
        }
        // 2. Score nearest fire within hazmat_sense_fire.
        let (ox, oy) = (self.live.ox as f32 * TILE, self.live.oy as f32 * TILE);
        let s = self.live.s;
        let max_f2 = self.p.hazmat_sense_fire * self.p.hazmat_sense_fire;
        let mut best_fire: Option<(usize, f32, f32, f32)> = None;
        for (fi, fc) in self.live.fires.iter().enumerate() {
            let lx = (fc.li as usize % s) as f32;
            let ly = (fc.li as usize / s) as f32;
            let fx = ox + (lx + 0.5) * TILE;
            let fy = oy + (ly + 0.5) * TILE;
            let d2 = (fx - x).powi(2) + (fy - y).powi(2);
            if d2 <= max_f2 && best_fire.map_or(true, |b| d2 < b.3) {
                best_fire = Some((fi, fx, fy, d2));
            }
        }
        // 3. Score nearest threatened/panicked civilian within SENSE.
        let mut best_civ: Option<(usize, f32)> = None;
        let a = &*self.a;
        let mut bd = SENSE * SENSE;
        let mut seen = 0u32;
        self.live.grid.for_within(x, y, SENSE, |j| {
            let j = j as usize;
            seen += 1;
            if j != i
                && j < a.len()
                && a.kind[j] == HUMAN
                && a.flags[j] & (flag::DEAD | flag::EXITED) == 0
                && matches!(a.behavior[j], state::H_FLEE | state::H_AVOID | state::H_ALERT | state::H_GRABBED)
            {
                let d2 = (a.x[j] - x).powi(2) + (a.y[j] - y).powi(2);
                if d2 < bd { bd = d2; best_civ = Some((j, d2)); }
            }
            seen < SENSE_BUDGET
        });

        let rescue_score = best_civ
            .map(|(_, d2)| self.p.hazmat_rescue_weight * (1.0 - (d2.sqrt() / SENSE).min(1.0) + 0.25))
            .unwrap_or(0.0);
        let contain_score = best_fire
            .map(|(_, _, _, d2)| self.p.hazmat_contain_weight * (1.0 - (d2.sqrt() / self.p.hazmat_sense_fire).min(1.0) + 0.35))
            .unwrap_or(0.0);

        if rescue_score > contain_score && rescue_score > 0.0 {
            if let Some((cj, _)) = best_civ {
                self.a.partner[i] = cj as u32;
                self.a.behavior[i] = state::HZ_RESCUE;
                self.a.state_t[i] = 45;
                self.a.ability[i] = self.p.hazmat_replan_ticks;
                return;
            }
        }
        if let Some((_, fx, fy, _)) = best_fire {
            // Alternate between extinguishing fires and erecting a temporary quarantine barrier nearby.
            if self.a.cool[i] == 0
                && self.live.quarantines.len() < MAX_QUARANTINES
                && (self.a.phase[i] & 3) == 0
            {
                self.a.goal_x[i] = fx;
                self.a.goal_y[i] = fy;
                self.a.behavior[i] = state::HZ_QUARANTINE;
                self.a.state_t[i] = 40;
            } else {
                self.a.goal_x[i] = fx;
                self.a.goal_y[i] = fy;
                self.a.behavior[i] = state::HZ_EXTINGUISH;
                self.a.state_t[i] = 60;
            }
            self.a.ability[i] = self.p.hazmat_replan_ticks;
            return;
        }
        // Fallback: if standing near mycelium or elevated danger with barrier budget, quarantine a road tile.
        if self.a.cool[i] == 0 && self.live.quarantines.len() < MAX_QUARANTINES {
            let li = self.live.local_tile(x, y);
            let danger_here = self.live.danger_at(x, y);
            if self.live.tiles[li] == tile::MYCELIUM || danger_here > 1.5 {
                self.a.goal_x[i] = x;
                self.a.goal_y[i] = y;
                self.a.behavior[i] = state::HZ_QUARANTINE;
                self.a.state_t[i] = 30;
                self.a.ability[i] = self.p.hazmat_replan_ticks;
                return;
            }
        }
        self.a.behavior[i] = state::HZ_PATROL;
        self.a.ability[i] = self.p.hazmat_replan_ticks;
    }

    fn hz_patrol(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        if self.a.ability[i] == 0 {
            self.hazmat_replan(i);
            if self.a.behavior[i] != state::HZ_PATROL { return; }
        }
        self.a.heading[i] += (self.rng.f32() - 0.5) * 0.22;
        self.mv(i, self.p.hazmat_speed * 0.75, step, false, None);
    }

    fn hz_extinguish(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let (x, y) = (self.a.x[i], self.a.y[i]);
        let (gx, gy) = (self.a.goal_x[i], self.a.goal_y[i]);
        let dx = gx - x;
        let dy = gy - y;
        let d2 = dx * dx + dy * dy;
        if d2 <= 5.5 * 5.5 {
            let li = self.live.local_tile(gx, gy) as u32;
            if let Some(pos) = self.live.fires.iter().position(|f| f.li == li) {
                let fc = self.live.fires.swap_remove(pos);
                self.live.set_tile(fc.li as usize, fc.prev_tile);
                self.a.flash[i] = 5;
                // Reduce local danger after extinguishing the fire.
                let (ox, oy) = (self.live.ox as f32 * TILE, self.live.oy as f32 * TILE);
                let dw = self.live.dw;
                let cx = (((gx - ox) / DANGER_CELL) as i32).clamp(0, dw as i32 - 1) as usize;
                let cy = (((gy - oy) / DANGER_CELL) as i32).clamp(0, dw as i32 - 1) as usize;
                self.live.danger[cy * dw + cx] = (self.live.danger[cy * dw + cx] - 2.0).max(0.0);
            }
            self.a.behavior[i] = state::HZ_PATROL;
            self.a.ability[i] = 10;
            return;
        }
        if self.tick_timer(i, step) {
            self.a.behavior[i] = state::HZ_PATROL;
            return;
        }
        self.a.heading[i] = dy.atan2(dx);
        self.mv(i, self.p.hazmat_speed, step, false, Some((gx, gy)));
    }

    fn hz_quarantine(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let (x, y) = (self.a.x[i], self.a.y[i]);
        let (tx, ty) = ((x * 0.25).floor() as i32, (y * 0.25).floor() as i32);
        // Place barrier on an adjacent road/walkable tile so Hazmat doesn't trap itself inside.
        let mut placed = false;
        if self.live.quarantines.len() < MAX_QUARANTINES {
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let Some(li) = self.live.local_index(tx + dx, ty + dy) else { continue; };
                let t = self.live.tiles[li];
                if self.live.walk[li] == 0 || t == tile::QUARANTINE || t == tile::FIRE || t == tile::GATE || t == tile::SEWER {
                    continue;
                }
                if self.live.tile_flags[li] & tile_flag::PROTECTED != 0 { continue; }
                let is_road = matches!(t, tile::ROAD | tile::DASH_H | tile::DASH_V | tile::SIDEWALK);
                if !is_road { continue; }
                let prev = t;
                // set_tile calls mark_dirty_region -> triggers localized flow-field updates.
                self.live.set_tile(li, tile::QUARANTINE);
                self.live.quarantines.push(QuarantineCell {
                    li: li as u32,
                    ttl: self.p.quarantine_ttl,
                    prev_tile: prev,
                });
                self.a.cool[i] = 120;
                self.a.flash[i] = 5;
                placed = true;
                break;
            }
        }
        if placed || self.tick_timer(i, step) {
            self.a.behavior[i] = state::HZ_PATROL;
            self.a.ability[i] = self.p.hazmat_replan_ticks;
        }
    }

    fn hz_rescue(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let p = self.a.partner[i] as usize;
        if self.a.partner[i] == NO_AGENT
            || p >= self.a.len()
            || self.a.flags[p] & (flag::DEAD | flag::EXITED) != 0
        {
            self.a.partner[i] = NO_AGENT;
            self.a.behavior[i] = state::HZ_PATROL;
            return;
        }
        let (px, py) = (self.a.x[p], self.a.y[p]);
        let (dx, dy) = (px - self.a.x[i], py - self.a.y[i]);
        let d2 = dx * dx + dy * dy;
        if d2 <= 5.5 * 5.5 {
            // Calm the civilian and nudge them toward lower danger.
            if matches!(self.a.behavior[p], state::H_FLEE | state::H_AVOID | state::H_ALERT) {
                self.a.behavior[p] = state::H_EVAC;
                self.a.state_t[p] = 60;
            }
            self.a.flash[i] = 3;
            self.a.partner[i] = NO_AGENT;
            self.a.behavior[i] = state::HZ_PATROL;
            self.a.ability[i] = self.p.hazmat_replan_ticks;
            return;
        }
        if self.tick_timer(i, step) {
            self.a.partner[i] = NO_AGENT;
            self.a.behavior[i] = state::HZ_PATROL;
            return;
        }
        self.a.heading[i] = dy.atan2(dx);
        self.mv(i, self.p.hazmat_speed, step, false, Some((px, py)));
    }

    fn hz_retreat(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let h = self.steer_cult_cover(i, Some((self.a.goal_x[i], self.a.goal_y[i])));
        self.a.heading[i] = h;
        self.mv(i, self.p.hazmat_speed * 1.15, step, true, None);
        if self.tick_timer(i, step) {
            self.a.behavior[i] = state::HZ_PATROL;
            self.a.ability[i] = 15;
        }
    }

    // -------------------------------------------------------- Scavengers (GOAP + FSM)

    fn nearest_safehouse(&self, x: f32, y: f32) -> Option<(usize, f32)> {
        let mut best: Option<(usize, f32)> = None;
        for (idx, sh) in self.live.safehouses.iter().enumerate() {
            let d2 = (sh.x - x).powi(2) + (sh.y - y).powi(2);
            if best.map_or(true, |b| d2 < b.1) {
                best = Some((idx, d2));
            }
        }
        best
    }

    /// Fixed-priority zero-alloc GOAP planner for Scavengers (stealth/cover loot & hoard).
    fn scav_replan(&mut self, i: usize) {
        // Always flee active combat or visible hostiles.
        if self.a.hit[i] > 0 {
            if let Some((hj, _)) = self.nearest_hostile(i) {
                self.a.goal_x[i] = self.a.x[hj];
                self.a.goal_y[i] = self.a.y[hj];
            } else {
                self.a.goal_x[i] = self.a.x[i] - self.a.heading[i].cos() * 8.0;
                self.a.goal_y[i] = self.a.y[i] - self.a.heading[i].sin() * 8.0;
            }
            self.a.behavior[i] = state::SC_FLEE;
            self.a.state_t[i] = 45;
            self.a.ability[i] = self.p.scav_replan_ticks;
            return;
        }
        if let Some((hj, _)) = self.nearest_hostile(i) {
            self.a.goal_x[i] = self.a.x[hj];
            self.a.goal_y[i] = self.a.y[hj];
            self.a.behavior[i] = state::SC_FLEE;
            self.a.state_t[i] = 40;
            self.a.ability[i] = self.p.scav_replan_ticks;
            return;
        }
        if self.a.cargo[i] >= self.p.scav_carry_cap {
            self.a.behavior[i] = state::SC_HOARD;
            self.a.ability[i] = self.p.scav_replan_ticks;
            return;
        }
        let li = self.live.local_tile(self.a.x[i], self.a.y[i]);
        if self.live.indoor(li) && self.live.tiles[li] != tile::SAFEHOUSE {
            self.a.behavior[i] = state::SC_LOOT;
            self.a.state_t[i] = self.p.scav_loot_ticks;
            self.a.ability[i] = self.p.scav_replan_ticks;
            return;
        }
        self.a.behavior[i] = state::SC_SCOUT;
        self.a.ability[i] = self.p.scav_replan_ticks;
    }

    fn sc_scout(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        if self.a.ability[i] == 0 {
            self.scav_replan(i);
            if self.a.behavior[i] != state::SC_SCOUT { return; }
        }
        let (x, y) = (self.a.x[i], self.a.y[i]);
        let li = self.live.local_tile(x, y);
        if self.live.indoor(li) && self.live.tiles[li] != tile::SAFEHOUSE {
            self.a.behavior[i] = state::SC_LOOT;
            self.a.state_t[i] = self.p.scav_loot_ticks;
            return;
        }
        // Blend shelter flow-field direction (leads to buildings) with cover-hugging heuristic.
        let sdir = self.live.shelter.dir[li];
        if sdir != NONE {
            let (vx, vy) = DIR_VEC[sdir as usize];
            let base = vy.atan2(vx);
            self.a.heading[i] = base;
        }
        let cover_h = self.steer_cult_cover(i, None);
        self.a.heading[i] = cover_h;
        self.mv(i, self.p.scav_speed, step, false, None);
    }

    fn sc_loot(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        if let Some((hj, _)) = self.nearest_hostile(i) {
            self.a.goal_x[i] = self.a.x[hj];
            self.a.goal_y[i] = self.a.y[hj];
            self.a.behavior[i] = state::SC_FLEE;
            self.a.state_t[i] = 45;
            return;
        }
        if self.tick_timer(i, step) {
            self.a.cargo[i] = self.a.cargo[i].saturating_add(2).min(self.p.scav_carry_cap);
            self.a.flash[i] = 3;
            if self.a.cargo[i] >= self.p.scav_carry_cap {
                self.a.behavior[i] = state::SC_HOARD;
            } else {
                self.a.behavior[i] = state::SC_SCOUT;
                self.a.ability[i] = self.p.scav_replan_ticks;
            }
        }
    }

    fn sc_hoard(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        if let Some((hj, _)) = self.nearest_hostile(i) {
            self.a.goal_x[i] = self.a.x[hj];
            self.a.goal_y[i] = self.a.y[hj];
            self.a.behavior[i] = state::SC_FLEE;
            self.a.state_t[i] = 45;
            return;
        }
        let (x, y) = (self.a.x[i], self.a.y[i]);
        let sh = self.nearest_safehouse(x, y);
        if sh.is_none() {
            let li = self.live.local_tile(x, y);
            if self.live.safehouses.len() < self.p.max_safehouses
                && self.live.walk[li] != 0
                && self.live.tile_flags[li] & tile_flag::PROTECTED == 0
            {
                let (tx, ty) = ((x * 0.25).floor() as i32, (y * 0.25).floor() as i32);
                self.live.set_tile(li, tile::SAFEHOUSE);
                self.live.safehouses.push(Safehouse {
                    tx,
                    ty,
                    x,
                    y,
                    stash: self.a.cargo[i] as u16,
                });
                self.a.cargo[i] = 0;
                self.a.flash[i] = 6;
                self.a.behavior[i] = state::SC_SCOUT;
                self.a.ability[i] = self.p.scav_replan_ticks;
                return;
            }
        }
        if let Some((si, d2)) = sh {
            let (sx, sy) = (self.live.safehouses[si].x, self.live.safehouses[si].y);
            if d2 <= 6.0 * 6.0 {
                self.live.safehouses[si].stash = self.live.safehouses[si].stash.saturating_add(self.a.cargo[i] as u16);
                self.a.cargo[i] = 0;
                self.a.flash[i] = 5;
                self.a.behavior[i] = state::SC_SCOUT;
                self.a.ability[i] = self.p.scav_replan_ticks;
                return;
            }
            self.a.heading[i] = (sy - y).atan2(sx - x);
            self.mv(i, self.p.scav_speed, step, false, Some((sx, sy)));
        } else {
            self.a.behavior[i] = state::SC_SCOUT;
        }
    }

    fn sc_flee(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let h = self.steer_cult_cover(i, Some((self.a.goal_x[i], self.a.goal_y[i])));
        self.a.heading[i] = h;
        self.mv(i, self.p.scav_flee_speed, step, true, None);
        if self.tick_timer(i, step) {
            self.a.behavior[i] = state::SC_SCOUT;
            self.a.ability[i] = 15;
        }
    }

    // -------------------------------------------------------- Riot Police (FSM)

    fn rp_hold(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let (x, y) = (self.a.x[i], self.a.y[i]);
        let (gx, gy) = (self.a.goal_x[i], self.a.goal_y[i]);
        if (x - gx).powi(2) + (y - gy).powi(2) > 16.0 * 16.0 {
            self.a.behavior[i] = state::RP_REFORM;
            self.a.state_t[i] = 60;
            return;
        }
        // Check for hostiles or dense/panicking crowd pressing the chokepoint.
        let pr2 = self.p.riot_push_range * self.p.riot_push_range;
        let my_f = faction::RIOT_POLICE;
        let mask = self.p.hostile_mask(my_f);
        let a = &*self.a;
        let mut trigger = false;
        let mut seen = 0u32;
        self.live.grid.for_within(x, y, self.p.riot_push_range, |j| {
            let j = j as usize;
            seen += 1;
            if j != i && j < a.len() && a.flags[j] & (flag::DEAD | flag::EXITED) == 0 {
                let d2 = (a.x[j] - x).powi(2) + (a.y[j] - y).powi(2);
                if d2 <= pr2 {
                    let f = faction::of_kind(a.kind[j]);
                    if (mask & faction::bit(f)) != 0
                        || (a.kind[j] == HUMAN && matches!(a.behavior[j], state::H_FLEE | state::H_ALERT))
                    {
                        trigger = true;
                        return false;
                    }
                }
            }
            seen < SENSE_BUDGET
        });
        if trigger {
            self.a.behavior[i] = state::RP_PUSH;
            self.a.state_t[i] = 20;
            return;
        }
        let _ = step;
    }

    fn rp_push(&mut self, w: u32) {
        let (i, step, full) = unpack(w);
        let (x, y) = (self.a.x[i], self.a.y[i]);
        let pr = self.p.riot_push_range;
        let pr2 = pr * pr;
        let force = self.p.riot_push_force;
        let mask = self.p.hostile_mask(faction::RIOT_POLICE);
        let crush_th = self.p.riot_crush_density;
        let mut pushed = 0u32;
        let mut first_target: Option<(usize, f32)> = None;
        let mut targets = [(0usize, 0.0f32, false); 6];
        let mut tcount = 0usize;
        {
            let g = &self.live.grid;
            let (cx0, cy0) = g.cell_xy(x - pr, y - pr);
            let (cx1, cy1) = g.cell_xy(x + pr, y + pr);
            for gy in cy0..=cy1 {
                for gx in cx0..=cx1 {
                    if tcount >= 6 { break; }
                    for &j in g.cell(gx, gy) {
                        if tcount >= 6 { break; }
                        let j = j as usize;
                        if j == i || j >= self.a.len() || self.a.flags[j] & (flag::DEAD | flag::EXITED) != 0 {
                            continue;
                        }
                        let fk = faction::of_kind(self.a.kind[j]);
                        // Never shove allied Army/Hazmat/Riot Police.
                        if fk == faction::RIOT_POLICE || fk == faction::ARMY || fk == faction::HAZMAT {
                            continue;
                        }
                        let is_hostile = (mask & faction::bit(fk)) != 0;
                        let dx = self.a.x[j] - x;
                        let dy = self.a.y[j] - y;
                        let d2 = dx * dx + dy * dy;
                        if d2 > pr2 { continue; }
                        targets[tcount] = (j, d2, is_hostile);
                        tcount += 1;
                    }
                }
            }
        }
        for &(j, d2, is_hostile) in &targets[..tcount] {
            let dx = self.a.x[j] - x;
            let dy = self.a.y[j] - y;
            let d = d2.sqrt().max(0.1);
            let (nx, ny) = (dx / d, dy / d);
            let (mut px, mut py) = (self.a.x[j], self.a.y[j]);
            self.live.try_move(&mut px, &mut py, nx * force, ny * force);
            self.a.x[j] = px;
            self.a.y[j] = py;
            if !is_hostile && self.a.kind[j] == HUMAN && matches!(self.a.behavior[j], state::H_FLEE | state::H_ALERT) {
                self.a.behavior[j] = state::H_AVOID;
                self.a.state_t[j] = 15;
            }
            if is_hostile && first_target.is_none() {
                first_target = Some((j, d2));
            }
            // Crush pileup risk: if pushed into a densely packed cell, inflict crush damage.
            let (tcx, tcy) = self.live.grid.cell_xy(px, py);
            if self.live.grid.cell(tcx, tcy).len() >= crush_th {
                self.live.riot_crush_events += 1;
                self.damage_agent(j, 1, full);
            }
            pushed += 1;
        }
        // Baton / shield strike on closest hostile.
        if let Some((tj, d2)) = first_target {
            if d2 <= 5.5 * 5.5 && self.a.cool[i] == 0 {
                self.a.cool[i] = 18;
                self.a.heading[i] = (self.a.y[tj] - y).atan2(self.a.x[tj] - x);
                self.damage_agent(tj, 1, full);
            }
        }
        if pushed > 0 {
            self.a.flash[i] = 2;
        }
        if self.tick_timer(i, step) || pushed == 0 {
            self.a.behavior[i] = state::RP_HOLD;
        }
    }

    fn rp_reform(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let (gx, gy) = (self.a.goal_x[i], self.a.goal_y[i]);
        let (dx, dy) = (gx - self.a.x[i], gy - self.a.y[i]);
        if dx * dx + dy * dy <= 4.0 * 4.0 || self.tick_timer(i, step) {
            self.a.behavior[i] = state::RP_HOLD;
            return;
        }
        self.a.heading[i] = dy.atan2(dx);
        self.mv(i, self.p.riot_speed, step, false, Some((gx, gy)));
    }

    // -------------------------------------------------------- Wild Dogs / Rats (FSM + boids + scent)

    /// Cheap zero-alloc boids steering over up to 12 nearby packmates.
    fn wildlife_boids(&self, i: usize) -> (f32, f32) {
        let (x, y) = (self.a.x[i], self.a.y[i]);
        let (mut sep_x, mut sep_y) = (0.0f32, 0.0f32);
        let (mut ali_x, mut ali_y) = (0.0f32, 0.0f32);
        let (mut coh_x, mut coh_y) = (0.0f32, 0.0f32);
        let mut cnt = 0u32;
        self.live.grid.for_within(x, y, 10.0, |j| {
            let j = j as usize;
            if j != i && j < self.a.len() && self.a.kind[j] == WILDLIFE && self.a.flags[j] & (flag::DEAD | flag::EXITED) == 0 {
                let dx = self.a.x[j] - x;
                let dy = self.a.y[j] - y;
                let d2 = dx * dx + dy * dy;
                if d2 > 0.001 && d2 < 20.0 {
                    let inv = 1.0 / d2;
                    sep_x -= dx * inv;
                    sep_y -= dy * inv;
                }
                ali_x += self.a.heading[j].cos();
                ali_y += self.a.heading[j].sin();
                coh_x += self.a.x[j];
                coh_y += self.a.y[j];
                cnt += 1;
            }
            cnt < 12
        });
        if cnt == 0 { return (0.0, 0.0); }
        let inv = 1.0 / cnt as f32;
        let sx = sep_x * 1.4 + ali_x * inv * 0.4 + (coh_x * inv - x) * 0.08;
        let sy = sep_y * 1.4 + ali_y * inv * 0.4 + (coh_y * inv - y) * 0.08;
        (sx, sy)
    }

    /// O(1) 4-neighbor scent gradient on the coarse scent grid.
    #[inline]
    fn sample_scent_grad(&self, x: f32, y: f32) -> (f32, f32, f32) {
        let w = self.live.dw;
        let (ox, oy) = (self.live.ox as f32 * TILE, self.live.oy as f32 * TILE);
        let cx = (((x - ox) / DANGER_CELL) as i32).clamp(1, w as i32 - 2) as usize;
        let cy = (((y - oy) / DANGER_CELL) as i32).clamp(1, w as i32 - 2) as usize;
        let c = cy * w + cx;
        let val = self.live.scent[c];
        let gx = self.live.scent[c + 1] - self.live.scent[c - 1];
        let gy = self.live.scent[c + w] - self.live.scent[c - w];
        (val, gx, gy)
    }

    fn wl_roam(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let (x, y) = (self.a.x[i], self.a.y[i]);
        // Drawn to corpses within 24 units.
        for corpse in &self.live.corpses {
            let d2 = (corpse.x - x).powi(2) + (corpse.y - y).powi(2);
            if d2 <= 24.0 * 24.0 {
                self.a.goal_x[i] = corpse.x;
                self.a.goal_y[i] = corpse.y;
                self.a.behavior[i] = state::WL_SCAVENGE;
                self.a.state_t[i] = 90;
                return;
            }
        }
        if let Some((hj, _)) = self.nearest_hostile(i) {
            self.a.partner[i] = hj as u32;
            self.a.behavior[i] = state::WL_FLANK;
            self.a.state_t[i] = 60;
            return;
        }
        let (bx, by) = self.wildlife_boids(i);
        let (sval, sgx, sgy) = self.sample_scent_grad(x, y);
        let mut vx = self.a.heading[i].cos() * 0.4 + bx;
        let mut vy = self.a.heading[i].sin() * 0.4 + by;
        if sval >= self.p.wildlife_scent_thresh && (sgx.abs() + sgy.abs()) > 0.01 {
            vx += sgx * 2.5;
            vy += sgy * 2.5;
        } else {
            let j = (self.rng.f32() - 0.5) * 0.5;
            let h = self.a.heading[i] + j;
            vx += h.cos() * 0.5;
            vy += h.sin() * 0.5;
        }
        self.a.heading[i] = vy.atan2(vx);
        self.mv(i, self.p.wildlife_speed, step, false, None);
    }

    fn wl_scavenge(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        if self.a.hit[i] > 0 {
            self.a.behavior[i] = state::WL_FLEE;
            self.a.state_t[i] = 30;
            return;
        }
        let (x, y) = (self.a.x[i], self.a.y[i]);
        let (gx, gy) = (self.a.goal_x[i], self.a.goal_y[i]);
        let (dx, dy) = (gx - x, gy - y);
        let d2 = dx * dx + dy * dy;
        if d2 <= 4.5 * 4.5 {
            // Feed on nearest corpse if present.
            if let Some(pos) = self.live.corpses.iter().position(|c| (c.x - x).powi(2) + (c.y - y).powi(2) <= 6.0 * 6.0) {
                if self.live.corpses[pos].ttl > 120 {
                    self.live.corpses[pos].ttl -= 120;
                } else {
                    self.live.corpses.swap_remove(pos);
                }
                self.a.flash[i] = 2;
            }
            self.a.behavior[i] = state::WL_ROAM;
            return;
        }
        if self.tick_timer(i, step) {
            self.a.behavior[i] = state::WL_ROAM;
            return;
        }
        let (bx, by) = self.wildlife_boids(i);
        self.a.heading[i] = (dy + by * 2.0).atan2(dx + bx * 2.0);
        self.mv(i, self.p.wildlife_speed, step, false, Some((gx, gy)));
    }

    fn wl_flank(&mut self, w: u32) {
        let (i, step, full) = unpack(w);
        if self.a.hit[i] > 0 && self.a.ammo[i] <= 1 {
            self.a.partner[i] = NO_AGENT;
            self.a.behavior[i] = state::WL_FLEE;
            self.a.state_t[i] = 36;
            return;
        }
        let p = self.a.partner[i] as usize;
        if self.a.partner[i] == NO_AGENT || p >= self.a.len() || self.a.flags[p] & (flag::DEAD | flag::EXITED) != 0 {
            self.a.partner[i] = NO_AGENT;
            self.a.behavior[i] = state::WL_ROAM;
            return;
        }
        let (x, y) = (self.a.x[i], self.a.y[i]);
        let (tx, ty) = (self.a.x[p], self.a.y[p]);
        let (dx, dy) = (tx - x, ty - y);
        let d2 = dx * dx + dy * dy;
        if d2 <= 3.5 * 3.5 && self.a.cool[i] == 0 {
            self.a.cool[i] = 16;
            self.damage_agent(p, 1, full);
            self.a.flash[i] = 2;
        }
        if d2 > 22.0 * 22.0 || self.tick_timer(i, step) {
            self.a.partner[i] = NO_AGENT;
            self.a.behavior[i] = state::WL_ROAM;
            return;
        }
        // Tangential flank offset: phase bit picks left or right flank arc.
        let side = if self.a.phase[i] & 1 == 0 { 1.0 } else { -1.0 };
        let flank_w = if d2 > 5.0 * 5.0 { 0.45 * side } else { 0.0 };
        let (bx, by) = self.wildlife_boids(i);
        let vx = dx - dy * flank_w + bx * 2.0;
        let vy = dy + dx * flank_w + by * 2.0;
        self.a.heading[i] = vy.atan2(vx);
        self.mv(i, self.p.wildlife_flank_speed, step, true, Some((tx, ty)));
    }

    fn wl_flee(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        if let Some((hj, _)) = self.nearest_hostile(i) {
            self.a.heading[i] = (self.a.y[i] - self.a.y[hj]).atan2(self.a.x[i] - self.a.x[hj]);
        }
        self.mv(i, self.p.wildlife_flee_speed, step, true, None);
        if self.tick_timer(i, step) {
            self.a.behavior[i] = state::WL_ROAM;
        }
    }

    // -------------------------------------------------------- Rogue Traffic (FSM)

    fn steer_road_lane(&self, i: usize, cur_h: f32) -> f32 {
        let (x, y) = (self.a.x[i], self.a.y[i]);
        let ci = self.a.chassis[i] as usize;
        let he = self.live.chassis.get(ci).map(|c| c.half_extent).unwrap_or(2.2);
        let mut best_h = cur_h;
        let mut best_score = f32::NEG_INFINITY;
        for ang in [0.0f32, 0.5, -0.5, std::f32::consts::FRAC_PI_2, -std::f32::consts::FRAC_PI_2] {
            let h = cur_h + ang;
            let (px, py) = (x + h.cos() * 8.0, y + h.sin() * 8.0);
            if !self.live.chassis_free(px, py, he) { continue; }
            let li = self.live.local_tile(px, py);
            let road_bonus = if (self.live.tile_flags[li] & tile_flag::ROAD) != 0 { 2.0 } else { 0.0 };
            let cardinal_bonus = (h.cos().abs().max(h.sin().abs())) * 0.4;
            let score = road_bonus + cardinal_bonus - ang.abs() * 0.6;
            if score > best_score {
                best_score = score;
                best_h = h;
            }
        }
        best_h
    }

    fn rt_cruise(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let ci = self.a.chassis[i] as usize;
        let Some(ch) = self.live.chassis.get(ci).copied() else {
            self.a.flags[i] |= flag::DEAD;
            return;
        };
        if !ch.alive {
            self.a.flags[i] |= flag::DEAD;
            return;
        }
        if ch.hp * 3 <= ch.max_hp {
            self.a.behavior[i] = state::RT_ABANDONED;
            return self.rt_abandoned(w);
        }
        let (x, y) = (self.a.x[i], self.a.y[i]);
        let panicked = (self.live.danger_near(x, y) && self.live.danger_at(x, y) >= self.p.rogue_panic_danger)
            || self.nearest_hostile(i).is_some();
        if panicked {
            self.a.behavior[i] = state::RT_PANIC_RAM;
            self.a.state_t[i] = 90;
            return self.rt_panic_ram(w);
        }
        let h = self.steer_road_lane(i, self.a.heading[i]);
        self.mv_chassis(i, h, self.p.rogue_cruise_speed, step);
    }

    fn rt_panic_ram(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let ci = self.a.chassis[i] as usize;
        let Some(ch) = self.live.chassis.get(ci).copied() else {
            self.a.flags[i] |= flag::DEAD;
            return;
        };
        if !ch.alive {
            self.a.flags[i] |= flag::DEAD;
            return;
        }
        if ch.hp * 3 <= ch.max_hp {
            self.a.behavior[i] = state::RT_ABANDONED;
            return self.rt_abandoned(w);
        }
        self.a.flags[i] |= flag::FAST;
        let h = if let Some((hj, _)) = self.nearest_hostile(i) {
            (self.a.y[hj] - self.a.y[i]).atan2(self.a.x[hj] - self.a.x[i])
        } else {
            self.steer_road_lane(i, self.a.heading[i])
        };
        self.mv_chassis(i, h, self.p.rogue_panic_speed, step);
        if self.tick_timer(i, step) {
            let (x, y) = (self.a.x[i], self.a.y[i]);
            let still_hot = self.live.danger_near(x, y) && self.live.danger_at(x, y) >= self.p.rogue_panic_danger;
            if still_hot {
                self.a.state_t[i] = 45;
            } else {
                self.a.behavior[i] = state::RT_CRUISE;
            }
        }
    }

    fn rt_abandoned(&mut self, _w: u32) {
        let (i, _, _) = unpack(_w);
        let ci = self.a.chassis[i] as usize;
        if let Some(ch) = self.live.chassis.get_mut(ci) {
            ch.speed *= 0.8;
            if ch.speed < 0.01 { ch.speed = 0.0; }
        }
    }

    // -------------------------------------------------------- Pigeons (FSM)

    #[inline]
    fn mv_sky(&mut self, i: usize, speed: f32, step: f32) {
        let (x0, y0) = (self.live.ox as f32 * TILE + 12.0, self.live.oy as f32 * TILE + 12.0);
        let (x1, y1) = ((self.live.ox + self.live.s as i32) as f32 * TILE - 12.0, (self.live.oy + self.live.s as i32) as f32 * TILE - 12.0);
        let h = self.a.heading[i];
        let mut nx = self.a.x[i] + h.cos() * speed * step;
        let mut ny = self.a.y[i] + h.sin() * speed * step;
        if nx < x0 || nx > x1 {
            nx = nx.clamp(x0, x1);
            self.a.heading[i] = std::f32::consts::PI - h;
        }
        if ny < y0 || ny > y1 {
            ny = ny.clamp(y0, y1);
            self.a.heading[i] = -self.a.heading[i];
        }
        self.a.x[i] = nx;
        self.a.y[i] = ny;
        self.a.flags[i] |= flag::MOVING;
        self.a.facing[i] = facing_from(self.a.facing[i], h.cos(), h.sin());
    }

    fn pg_roost(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let (x, y) = (self.a.x[i], self.a.y[i]);
        if self.live.danger_near(x, y) && self.live.danger_at(x, y) >= self.p.danger_alert {
            self.a.behavior[i] = state::PG_STARTLED;
            self.a.state_t[i] = self.p.pigeon_startle_ticks;
            let (gx, gy) = self.live.danger_grad(x, y);
            self.a.heading[i] = if gx * gx + gy * gy > 1e-4 { (-gy).atan2(-gx) } else { self.rng.angle() };
            return self.pg_startled(w);
        }
        if self.tick_timer(i, step) {
            if self.rng.f32() < 0.25 {
                self.a.behavior[i] = state::PG_FLOCK;
                self.a.state_t[i] = 90 + self.rng.below(90) as u8;
            } else {
                self.a.state_t[i] = 45 + self.rng.below(60) as u8;
            }
        }
    }

    fn pg_flock(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let (x, y) = (self.a.x[i], self.a.y[i]);
        if self.live.danger_near(x, y) && self.live.danger_at(x, y) >= self.p.danger_alert {
            self.a.behavior[i] = state::PG_STARTLED;
            self.a.state_t[i] = self.p.pigeon_startle_ticks;
            let (gx, gy) = self.live.danger_grad(x, y);
            self.a.heading[i] = if gx * gx + gy * gy > 1e-4 { (-gy).atan2(-gx) } else { self.rng.angle() };
            return self.pg_startled(w);
        }
        // Lightweight sky boids: align + cohere with nearby pigeons.
        let (mut sx, mut sy, mut ax, mut ay, mut cnt) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0u32);
        let a = &*self.a;
        self.live.grid.for_within(x, y, SENSE, |j| {
            let j = j as usize;
            if j != i && j < a.len() && a.kind[j] == PIGEONS && a.flags[j] & (flag::DEAD | flag::EXITED) == 0 {
                sx += a.x[j];
                sy += a.y[j];
                ax += a.heading[j].cos();
                ay += a.heading[j].sin();
                cnt += 1;
            }
            cnt < 6
        });
        if cnt > 0 {
            let inv = 1.0 / cnt as f32;
            let cx = sx * inv - x;
            let cy = sy * inv - y;
            let vx = self.a.heading[i].cos() * 2.0 + ax * inv + cx * 0.1;
            let vy = self.a.heading[i].sin() * 2.0 + ay * inv + cy * 0.1;
            if vx * vx + vy * vy > 1e-4 {
                self.a.heading[i] = vy.atan2(vx);
            }
        } else {
            self.a.heading[i] += (self.rng.f32() - 0.5) * 0.3;
        }
        self.mv_sky(i, self.p.pigeon_speed, step);
        if self.tick_timer(i, step) {
            if self.rng.f32() < 0.25 {
                self.a.behavior[i] = state::PG_ROOST;
                self.a.state_t[i] = 60 + self.rng.below(60) as u8;
            } else {
                self.a.state_t[i] = 90;
            }
        }
    }

    fn pg_startled(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        self.a.flags[i] |= flag::FAST;
        self.a.heading[i] += (self.rng.f32() - 0.5) * 0.25;
        self.mv_sky(i, self.p.pigeon_startle_speed, step);
        // Trigger secondary panic alerts in calm ground civilians directly below (capped O(1)).
        let (x, y) = (self.a.x[i], self.a.y[i]);
        let mut startled_civs: [usize; 4] = [usize::MAX; 4];
        let mut sc = 0usize;
        let a = &*self.a;
        self.live.grid.for_within(x, y, 8.0, |j| {
            let j = j as usize;
            if j < a.len()
                && a.kind[j] == HUMAN
                && a.flags[j] & (flag::DEAD | flag::EXITED) == 0
                && matches!(a.behavior[j], state::H_IDLE | state::H_WANDER)
            {
                startled_civs[sc] = j;
                sc += 1;
            }
            sc < 4
        });
        for &j in &startled_civs[..sc] {
            self.a.behavior[j] = state::H_ALERT;
            self.a.state_t[j] = 60;
        }
        if self.tick_timer(i, step) {
            self.a.behavior[i] = state::PG_FLOCK;
            self.a.state_t[i] = 90;
        }
    }

    // -------------------------------------------------------- Time-Loop Tourist Bus (GOAP + FSM)

    fn tb_route(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let ci = self.a.chassis[i] as usize;
        let Some(ch) = self.live.chassis.get(ci).copied() else {
            self.a.flags[i] |= flag::DEAD;
            return;
        };
        if !ch.alive {
            self.a.flags[i] |= flag::DEAD;
            return;
        }
        if ch.hp * 4 <= ch.max_hp {
            self.a.behavior[i] = state::TB_LOOP_RESET;
            return self.tb_loop_reset(w);
        }
        let (gx, gy) = (self.a.goal_x[i], self.a.goal_y[i]);
        let (dx, dy) = (gx - self.a.x[i], gy - self.a.y[i]);
        if dx * dx + dy * dy <= 10.0 * 10.0 {
            self.a.behavior[i] = state::TB_DROPOFF;
            self.a.state_t[i] = self.p.bus_dropoff_ticks;
            return self.tb_dropoff(w);
        }
        if self.a.ability[i] == 0 {
            // Failsafe timeout advances stop so the bus never deadlocks on a ruined street.
            self.tb_advance_stop(i);
            return;
        }
        self.mv_chassis(i, dy.atan2(dx), self.p.bus_speed, step);
    }

    fn tb_advance_stop(&mut self, i: usize) {
        let n = self.live.landmarks.len().max(1);
        let next = (self.a.cargo[i] as usize + 1) % n;
        self.a.cargo[i] = next as u8;
        if next == 0 {
            self.a.behavior[i] = state::TB_LOOP_RESET;
        } else {
            let (gx, gy) = self.live.landmarks[next];
            self.a.goal_x[i] = gx;
            self.a.goal_y[i] = gy;
            self.a.ability[i] = 600;
            self.a.behavior[i] = state::TB_ROUTE;
        }
    }

    fn tb_dropoff(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let ci = self.a.chassis[i] as usize;
        if let Some(ch) = self.live.chassis.get_mut(ci) {
            ch.speed *= 0.7;
        }
        if self.tick_timer(i, step) {
            let (bx, by) = (self.a.x[i], self.a.y[i]);
            for k in 0..self.p.bus_tourists_per_stop {
                let ang = k as f32 * 1.57 + self.a.heading[i] + std::f32::consts::FRAC_PI_2;
                self.tourists_out.push((bx + ang.cos() * 4.5, by + ang.sin() * 4.5));
            }
            self.live.tourist_dropoffs += self.p.bus_tourists_per_stop as u64;
            self.a.flash[i] = 4;
            self.tb_advance_stop(i);
        }
    }

    fn tb_loop_reset(&mut self, _w: u32) {
        let (i, _, _) = unpack(_w);
        let ci = self.a.chassis[i] as usize;
        if let Some(ch) = self.live.chassis.get_mut(ci) {
            ch.hp = ch.max_hp;
            ch.alive = true;
            ch.speed = 0.0;
        }
        self.a.flash[i] = 8;
        self.a.cargo[i] = 0;
        if let Some(&(gx, gy)) = self.live.landmarks.first() {
            self.a.goal_x[i] = gx;
            self.a.goal_y[i] = gy;
        }
        self.a.ability[i] = 600;
        self.a.behavior[i] = state::TB_ROUTE;
    }

    // -------------------------------------------------------- Clowns / Mime Syndicate (GOAP + FSM)

    fn find_hijackable_vehicle(&self, i: usize, range: f32) -> Option<usize> {
        let (x, y) = (self.a.x[i], self.a.y[i]);
        let r2 = range * range;
        let mut best: Option<(usize, f32, bool)> = None; // (idx, d2, is_abandoned)
        let a = &*self.a;
        self.live.grid.for_within(x, y, range, |j| {
            let j = j as usize;
            if j == i || j >= a.len() || a.flags[j] & (flag::DEAD | flag::EXITED) != 0 { return true; }
            if a.kind[j] == MIMES { return true; }
            let ci = a.chassis[j];
            if ci == u16::MAX { return true; }
            let Some(ch) = self.live.chassis.get(ci as usize) else { return true; };
            if !ch.alive { return true; }
            let is_abandoned = a.kind[j] == ROGUE_TRAFFIC && a.behavior[j] == state::RT_ABANDONED;
            if !is_abandoned && ch.speed >= 0.08 { return true; }
            let d2 = (a.x[j] - x).powi(2) + (a.y[j] - y).powi(2);
            if d2 <= r2 {
                let better = match best {
                    None => true,
                    Some((_, bd, ba)) => (is_abandoned && !ba) || (is_abandoned == ba && d2 < bd),
                };
                if better { best = Some((j, d2, is_abandoned)); }
            }
            true
        });
        best.map(|b| b.0)
    }

    fn mime_replan(&mut self, i: usize) {
        self.a.ability[i] = self.p.mime_replan_ticks;
        if self.a.chassis[i] != u16::MAX {
            self.a.behavior[i] = state::MM_DRIVE;
            return;
        }
        let (x, y) = (self.a.x[i], self.a.y[i]);
        if let Some((_, d2)) = self.nearest_hostile(i) {
            if d2 <= 5.5 * 5.5 && self.count_hostiles_near(i, 10.0) >= 2 {
                self.a.behavior[i] = state::MM_FLEE;
                self.a.state_t[i] = 45;
                return;
            }
        }
        if let Some(v) = self.find_hijackable_vehicle(i, self.p.mime_hijack_range * 4.0) {
            self.a.partner[i] = v as u32;
            self.a.behavior[i] = state::MM_HIJACK;
            self.a.state_t[i] = 120;
            return;
        }
        let in_panic = (self.live.danger_near(x, y) && self.live.danger_at(x, y) >= self.p.danger_min)
            || self.nearest_hostile(i).is_some();
        if in_panic && self.a.cool[i] == 0 && self.live.mime_boxes.len() < MAX_MIME_BOXES {
            self.a.behavior[i] = state::MM_BOX;
            self.a.state_t[i] = 24;
            return;
        }
        self.a.behavior[i] = state::MM_SNEAK;
        if self.live.danger_near(x, y) {
            let (gx, gy) = self.live.danger_grad(x, y);
            if gx * gx + gy * gy > 1e-4 {
                self.a.goal_x[i] = x + gx * 24.0;
                self.a.goal_y[i] = y + gy * 24.0;
                return;
            }
        }
        let ang = self.rng.angle();
        self.a.goal_x[i] = x + ang.cos() * 20.0;
        self.a.goal_y[i] = y + ang.sin() * 20.0;
    }

    fn mm_sneak(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        if self.a.ability[i] == 0 {
            self.mime_replan(i);
            if self.a.behavior[i] != state::MM_SNEAK { return; }
        }
        let (dx, dy) = (self.a.goal_x[i] - self.a.x[i], self.a.goal_y[i] - self.a.y[i]);
        if dx * dx + dy * dy <= 16.0 {
            self.a.ability[i] = 0;
        }
        self.a.heading[i] = dy.atan2(dx);
        self.mv(i, self.p.mime_speed, step, false, None);
    }

    fn mm_box(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let (x, y) = (self.a.x[i], self.a.y[i]);
        let (tx, ty) = ((x * 0.25).floor() as i32, (y * 0.25).floor() as i32);
        let mut placed = false;
        if self.live.mime_boxes.len() < MAX_MIME_BOXES {
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let Some(li) = self.live.local_index(tx + dx, ty + dy) else { continue; };
                let t = self.live.tiles[li];
                if self.live.walk[li] == 0 || t == tile::MIME_BOX || t == tile::QUARANTINE || t == tile::FIRE || t == tile::GATE || t == tile::SEWER {
                    continue;
                }
                if self.live.tile_flags[li] & tile_flag::PROTECTED != 0 { continue; }
                let is_street = matches!(t, tile::ROAD | tile::DASH_H | tile::DASH_V | tile::SIDEWALK);
                if !is_street { continue; }
                let prev = t;
                self.live.set_tile(li, tile::MIME_BOX);
                self.live.mime_boxes.push(MimeBoxCell {
                    li: li as u32,
                    ttl: self.p.mime_box_ttl,
                    prev_tile: prev,
                });
                self.a.cool[i] = 90;
                self.a.flash[i] = 5;
                placed = true;
                break;
            }
        }
        if placed || self.tick_timer(i, step) {
            self.a.behavior[i] = state::MM_SNEAK;
            self.a.ability[i] = self.p.mime_replan_ticks;
        }
    }

    fn mm_hijack(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let v = self.a.partner[i] as usize;
        if self.a.partner[i] == NO_AGENT
            || v >= self.a.len()
            || self.a.flags[v] & (flag::DEAD | flag::EXITED) != 0
            || self.a.chassis[v] == u16::MAX
        {
            self.a.partner[i] = NO_AGENT;
            self.a.behavior[i] = state::MM_SNEAK;
            self.a.ability[i] = 10;
            return;
        }
        let (vx, vy) = (self.a.x[v], self.a.y[v]);
        let (dx, dy) = (vx - self.a.x[i], vy - self.a.y[i]);
        let r = self.p.mime_hijack_range;
        if dx * dx + dy * dy <= r * r {
            let ci = self.a.chassis[v];
            if let Some(ch) = self.live.chassis.get_mut(ci as usize) {
                ch.hp = ch.hp.max(ch.max_hp / 2).max(1);
                ch.alive = true;
            }
            self.a.chassis[i] = ci;
            self.a.chassis[v] = u16::MAX;
            self.a.flags[v] |= flag::DEAD;
            self.a.x[i] = vx;
            self.a.y[i] = vy;
            self.a.partner[i] = NO_AGENT;
            self.a.flash[i] = 8;
            self.live.mime_hijacks += 1;
            self.a.behavior[i] = state::MM_DRIVE;
            return;
        }
        if self.tick_timer(i, step) {
            self.a.partner[i] = NO_AGENT;
            self.a.behavior[i] = state::MM_SNEAK;
            return;
        }
        self.a.heading[i] = dy.atan2(dx);
        self.mv(i, self.p.mime_speed * 1.15, step, true, Some((vx, vy)));
    }

    fn mm_drive(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let ci = self.a.chassis[i] as usize;
        if ci >= self.live.chassis.len() || !self.live.chassis[ci].alive {
            self.a.chassis[i] = u16::MAX;
            self.a.behavior[i] = state::MM_FLEE;
            self.a.state_t[i] = 45;
            return;
        }
        let road_speed = self.live.chassis[ci].road_speed;
        let h = if let Some((hj, _)) = self.nearest_hostile(i) {
            (self.a.y[hj] - self.a.y[i]).atan2(self.a.x[hj] - self.a.x[i])
        } else {
            self.steer_road_lane(i, self.a.heading[i])
        };
        self.a.flags[i] |= flag::FAST;
        self.mv_chassis(i, h, road_speed, step);
    }

    fn mm_flee(&mut self, w: u32) {
        let (i, step, _) = unpack(w);
        let h = self.steer_cult_cover(i, Some((self.a.goal_x[i], self.a.goal_y[i])));
        self.a.heading[i] = h;
        self.mv(i, self.p.mime_speed * 1.25, step, true, None);
        if self.tick_timer(i, step) {
            self.a.behavior[i] = state::MM_SNEAK;
            self.a.ability[i] = 15;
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
        // Checkpoint guards are tracked apart from the district buckets.
        let guards = sim.agents.behavior.iter().filter(|&&b| b == state::H_GUARD).count() as f32;
        let before: f32 = { let t = sim.city_totals()[0]; t.0 + t.1 + t.2 - guards };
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
        sim.live.outposts.clear();
        sim.live.chassis.clear();
        sim.live.hives.clear();
        sim.live.factories.clear();
        sim.live.shrines.clear();
        sim.live.tentacles.clear();
        sim.live.corpses.clear();
        sim.live.mycelium_coarse.fill(0.0);
        sim.live.mycelium_coarse_b.fill(0.0);
        sim.live.mycelium_tiles = 0;
        sim.pending_blob_splits.clear();
        sim.pending_corpses.clear();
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
        let hold_check = (sim.params.feed_min as usize).saturating_sub(2);
        for _ in 0..hold_check { sim.step(); }
        assert_eq!(sim.agents.x[h], hx, "victim is held");
        assert_eq!(sim.agents.x[z], zx, "feeding zombie stays put");
        for _ in 0..90 { sim.step(); }
        assert_ne!(sim.agents.behavior[h], state::H_GRABBED, "released after feeding");
        assert_ne!(sim.agents.behavior[z], state::Z_FEED);
    }

    #[test]
    fn brute_smashes_a_barricade() {
        let (mut sim, x, y) = lab();
        // Wall the whole road off two tiles east of the brute.
        let tx = ((x + 8.0) / TILE) as i32;
        let ty = (y / TILE) as i32;
        let mut wall = Vec::new();
        for dy in -1..=1 {
            let li = sim.live.local_index(tx, ty + dy).unwrap();
            sim.live.set_tile(li, tile::BARRICADE);
            wall.push(li);
        }
        let b = sim.agents.push(x, y, ZOMBIE, 0, 0, 0.0, 0) as usize;
        sim.agents.variant[b] = variant::BRUTE;
        sim.agents.behavior[b] = state::Z_INVESTIGATE;
        sim.agents.state_t[b] = 250;
        sim.agents.goal_x[b] = x + 60.0;
        sim.agents.goal_y[b] = y;
        let mut bashed = false;
        for _ in 0..200 {
            sim.step();
            bashed |= sim.agents.behavior[b] == state::Z_BASH;
        }
        assert!(bashed, "brute switched to BASH");
        assert!(wall.iter().any(|&li| sim.live.walk[li] != 0), "a barricade tile was smashed");
    }

    #[test]
    fn holders_barricade_a_police_hq() {
        let (mut sim, _, _) = lab();
        let h = sim.live.holdouts.iter().position(|h| h.kind == Kind::Police).unwrap();
        let b = sim.world.buildings[sim.live.holdouts[h].bld as usize - 1].clone();
        let mut placed = 0;
        for ty in b.y + 1..b.y + b.h - 1 {
            for tx in b.x + 1..b.x + b.w - 1 {
                let li = sim.live.local_index(tx, ty).unwrap();
                if placed < 24 && sim.live.walk[li] != 0 && (tx + ty) % 5 == 0 {
                    let k = sim.agents.push((tx as f32 + 0.5) * TILE, (ty as f32 + 0.5) * TILE, HUMAN, 0, 0, 0.0, placed as u8) as usize;
                    sim.agents.behavior[k] = state::H_RALLY;
                    placed += 1;
                }
            }
        }
        for _ in 0..900 { sim.step(); }
        let ho = &sim.live.holdouts[h];
        assert!(ho.holders >= 20, "holders {}", ho.holders);
        assert!(ho.fortified.iter().any(|f| *f), "at least one door barricaded");
        let fort = ho.doors.iter().flat_map(|d| d.tiles.iter()).filter(|&&(tx, ty)| sim.tile_at(tx, ty) == tile::FORT).count();
        assert!(fort >= 2);
        assert!(sim.events.iter().any(|e| e.text.contains("BARRICADED")));
        // Holders stay inside.
        let inside = (0..sim.agents.len()).filter(|&k| sim.live.bld[sim.live.local_tile(sim.agents.x[k], sim.agents.y[k])] == ho.bld).count();
        assert_eq!(inside, sim.agents.len());
    }

    #[test]
    fn squads_survive_compaction() {
        let (mut sim, x, y) = lab();
        sim.params.rally_reach = 0; // keep the squad on the street
        let victim = sim.agents.push(x - 40.0, y, HUMAN, 0, 0, 0.0, 9) as usize;
        let lead = sim.agents.push(x, y, HUMAN, flag::ARMED, 0, 0.0, 0) as usize;
        sim.agents.behavior[lead] = state::H_LEAD;
        for k in 0..4 {
            sim.agents.push(x + 4.0 + k as f32 * 2.0, y + 1.0, HUMAN, 0, 0, 0.0, 10 + k);
        }
        for _ in 0..40 { sim.step(); }
        let followers: Vec<usize> = (0..sim.agents.len()).filter(|&k| sim.agents.behavior[k] == state::H_FOLLOW).collect();
        assert!(followers.len() >= 3, "recruited {}", followers.len());
        // Removing an agent before the leader shifts indices; links must follow.
        sim.agents.flags[victim] |= flag::DEAD;
        sim.step();
        let lead_now = (0..sim.agents.len()).find(|&k| sim.agents.behavior[k] == state::H_LEAD).unwrap();
        for k in 0..sim.agents.len() {
            if sim.agents.behavior[k] == state::H_FOLLOW { assert_eq!(sim.agents.leader[k] as usize, lead_now); }
        }
    }

    #[test]
    fn checkpoint_catches_hidden_bite_and_clears_healthy() {
        let (mut sim, _, _) = lab();
        sim.params.detect_concealed = 1.0;
        let k = 0;
        sim.spawn_guards(k, 3);
        let cp = &sim.live.checkpoints[k];
        let (px, py) = cp.post;
        let (gx, gy) = cp.gate;
        // Two evacuees a little further inside than the post, on the same avenue.
        let n = ((px - gx).powi(2) + (py - gy).powi(2)).sqrt();
        let (ix, iy) = ((px - gx) / n * 24.0, (py - gy) / n * 24.0);
        let sick = sim.agents.push(px + ix, py + iy, INFECTED, flag::CONCEALED, 900, 0.0, 1) as usize;
        sim.agents.behavior[sick] = state::H_EVAC;
        let well = sim.agents.push(px + ix * 0.7, py + iy * 0.7, HUMAN, 0, 0, 0.0, 2) as usize;
        sim.agents.behavior[well] = state::H_EVAC;
        let mut queued = false;
        for _ in 0..600 {
            sim.step();
            queued |= sim.agents.behavior.iter().any(|&b| b == state::H_QUEUE);
        }
        let cp = &sim.live.checkpoints[k];
        assert!(queued, "evacuees queued at the checkpoint");
        assert_eq!(cp.caught, 1, "the hidden bite was caught");
        assert_eq!(cp.inspected, 2);
        assert!(!sim.agents.kind.iter().any(|&k| k == INFECTED), "infected evacuee removed");
        assert_eq!(sim.agents.len(), 3, "healthy evacuee left town; guards remain");
    }

    #[test]
    fn people_head_indoors_at_night() {
        let (mut sim, x, y) = lab();
        sim.params.armed_frac = 0.0;
        for k in 0..40 {
            let i = sim.agents.push(x + (k % 10) as f32 * 6.0, y + (k / 10) as f32 * 2.0 - 3.0, HUMAN, 0, 0, 0.0, k as u8) as usize;
            sim.agents.behavior[i] = state::H_WANDER;
        }
        let indoor = |s: &Sim| (0..s.agents.len()).filter(|&i| s.live.indoor(s.live.local_tile(s.agents.x[i], s.agents.y[i]))).count();
        assert_eq!(indoor(&sim), 0);
        sim.tick = (sim.params.day_ticks as f64 * 0.7) as u64; // 01:00
        assert!(sim.night() > 0.99);
        for _ in 0..1200 { sim.step(); }
        assert!(indoor(&sim) >= 30, "{} of 40 indoors", indoor(&sim));
    }

    fn min_pair_distance(sim: &Sim, ks: &[usize]) -> f32 {
        let mut m = f32::MAX;
        for (n, &i) in ks.iter().enumerate() {
            for &j in &ks[n + 1..] {
                m = m.min(((sim.agents.x[i] - sim.agents.x[j]).powi(2) + (sim.agents.y[i] - sim.agents.y[j]).powi(2)).sqrt());
            }
        }
        m
    }

    #[test]
    fn separation_resolves_an_on_screen_pileup() {
        let (mut sim, x, y) = lab();
        let ks: Vec<usize> = (0..24)
            .map(|k| {
                let i = sim.agents.push(x, y, HUMAN, 0, 0, 0.0, k as u8) as usize;
                sim.agents.behavior[i] = state::H_IDLE;
                sim.agents.state_t[i] = 255;
                i
            })
            .collect();
        assert_eq!(min_pair_distance(&sim, &ks), 0.0);
        for _ in 0..40 { sim.step(); }
        let m = min_pair_distance(&sim, &ks);
        assert!(m > 1.5, "closest pair still {m:.2} apart");
        for &i in &ks { assert!(sim.live.free(sim.agents.x[i], sim.agents.y[i]), "pushed into a wall"); }
    }

    #[test]
    fn crush_slows_movement_into_a_crowd() {
        assert_eq!(crush_factor(COMFORT), 1.0);
        assert!((crush_factor((COMFORT + CRUSH) / 2) - 0.5).abs() < 0.01);
        assert_eq!(crush_factor(CRUSH + 50), CRUSH_MIN_SPEED);
        // A zombie walking east, once on an open road and once into a packed crowd.
        let walk = |crowd: bool| {
            let (mut sim, x, y) = lab();
            // Clear any street barricade off the road ahead.
            let (tx, ty) = ((x / TILE) as i32, (y / TILE) as i32);
            for dx in 0..30 {
                for dy in -1..=1 {
                    let li = sim.live.local_index(tx + dx, ty + dy).unwrap();
                    if sim.live.tiles[li] == tile::BARRICADE { sim.live.set_tile(li, tile::ROAD); }
                }
            }
            let z = sim.agents.push(x, y, ZOMBIE, 0, 0, 0.0, 0) as usize;
            sim.agents.behavior[z] = state::Z_INVESTIGATE;
            sim.agents.state_t[z] = 250;
            sim.agents.goal_x[z] = x + 200.0;
            sim.agents.goal_y[z] = y;
            if crowd {
                // 40 pinned (feeding) zombies packed into the cells just ahead.
                for k in 0..40 {
                    let i = sim.agents.push(x + 10.0 + (k % 8) as f32 * 1.5, y - 3.0 + (k / 8) as f32 * 1.5, ZOMBIE, 0, 0, 0.0, k as u8) as usize;
                    sim.agents.behavior[i] = state::Z_FEED;
                    sim.agents.state_t[i] = 255;
                }
            }
            for _ in 0..60 { sim.step(); }
            sim.agents.x[z] - x
        };
        let (open, packed) = (walk(false), walk(true));
        assert!(packed < open * 0.6, "crowded progress {packed:.1} vs open {open:.1}");
    }

    #[test]
    fn civilians_steer_around_danger() {
        // Two identical labs; only the danger weight differs.
        let run = |weight: f32| {
            let (mut sim, x, y) = lab();
            sim.params.danger_weight = weight;
            let (zx, zy) = (x + 40.0, y);
            let zs: Vec<usize> = (0..12).map(|k| sim.agents.push(zx + (k % 4) as f32 * 3.0, zy + (k / 4) as f32 * 3.0 - 3.0, ZOMBIE, 0, 0, 0.0, k as u8) as usize).collect();
            let hs: Vec<usize> = (0..30)
                .map(|k| {
                    let i = sim.agents.push(x - 40.0 + (k % 10) as f32 * 3.0, y + (k / 10) as f32 * 3.0 - 3.0, HUMAN, 0, 0, 0.0, 40 + k as u8) as usize;
                    sim.agents.heading[i] = 0.0; // walking toward the horde
                    i
                })
                .collect();
            let mut alerted = 0;
            for _ in 0..240 {
                for &z in &zs { sim.agents.behavior[z] = state::Z_FEED; sim.agents.state_t[z] = 255; } // a static horde
                sim.step();
                alerted += hs.iter().filter(|&&h| sim.agents.behavior[h] == state::H_ALERT).count();
            }
            let mean = hs.iter().map(|&h| ((sim.agents.x[h] - zx).powi(2) + (sim.agents.y[h] - zy).powi(2)).sqrt()).sum::<f32>() / hs.len() as f32;
            (mean, alerted, sim.live.danger_at(zx, zy))
        };
        let (with, alert_with, d) = run(1.0);
        let (without, alert_without, _) = run(0.0);
        assert!(d > 1.0, "the horde deposits danger ({d})");
        assert!(with > without + 5.0, "mean distance from the horde: {with:.1} with danger vs {without:.1} without");
        // Steering keeps them out of sight of the horde, so far fewer of them end up panicking.
        assert!(alert_with < alert_without, "alert-ticks {alert_with} with danger vs {alert_without} without");
    }

    #[test]
    fn calm_civilians_catch_fear_from_the_danger_grid() {
        let (mut sim, x, y) = lab();
        let h = sim.agents.push(x, y, HUMAN, 0, 0, 0.0, 1) as usize;
        sim.agents.behavior[h] = state::H_WANDER;
        sim.agents.state_t[h] = 200;
        sim.step();
        assert_eq!(sim.agents.behavior[h], state::H_WANDER, "no danger, no fear");
        let dw = sim.live.dw;
        let (cx, cy) = (((x - sim.live.ox as f32 * TILE) / DANGER_CELL) as usize, ((y - sim.live.oy as f32 * TILE) / DANGER_CELL) as usize);
        for dy in 0..3 {
            for dx in 0..3 {
                sim.live.danger[(cy + dy - 1) * dw + cx + dx - 1] = 20.0;
                sim.live.danger_mask[(cy + dy - 1) * dw + cx + dx - 1] = 1;
            }
        }
        while (sim.tick + 1) % DANGER_EVERY == 0 { sim.tick += 1; } // next step won't rebuild the grid
        sim.step();
        assert_eq!(sim.agents.behavior[h], state::H_ALERT, "fear spread through the danger grid");
    }

    #[test]
    fn evac_field_follows_tile_changes() {
        let (mut sim, _, _) = lab();
        // Block the avenue leading to the first gate, a few tiles inside the city.
        let (gx, gy) = sim.live.checkpoints[0].gate;
        let (px, py) = sim.live.checkpoints[0].post;
        let n = ((px - gx).powi(2) + (py - gy).powi(2)).sqrt();
        let (ux, uy) = ((px - gx) / n, (py - gy) / n);
        let wall = |k: f32| (((gx + ux * k * TILE) / TILE) as i32, ((gy + uy * k * TILE) / TILE) as i32);
        let behind = sim.live.local_tile(gx + ux * 12.0 * TILE, gy + uy * 12.0 * TILE);
        let before = sim.live.evac.dist[behind];
        let (wx, wy) = wall(8.0);
        for d in -2..=2 {
            let (tx, ty) = if ux.abs() > 0.5 { (wx, wy + d) } else { (wx + d, wy) };
            let li = sim.live.local_index(tx, ty).unwrap();
            sim.live.set_tile(li, tile::WALL);
        }
        let gen = sim.live.evac.generation;
        for _ in 0..EVAC_REBUILD_EVERY + 60 { sim.step(); }
        assert!(sim.live.evac.generation > gen, "evac field rebuilt");
        assert!(sim.live.evac.dist[behind] > before + 4, "detour: {} -> {}", before, sim.live.evac.dist[behind]);
    }

    #[test]
    fn deterministic() {
        let mut a = Sim::new(9);
        let mut b = Sim::new(9);
        for _ in 0..90 { a.step(); b.step(); }
        assert_eq!(a.agents.len(), b.agents.len());
        assert_eq!(a.agents.x, b.agents.x);
    }

    #[test]
    fn weather_transitions_lock_and_multipliers() {
        let (mut sim, _, _) = lab();
        assert_eq!(sim.weather, Weather::Clear);
        assert_eq!(sim.noise_mult(), 1.0);
        assert_eq!(sim.sense_mult(), 1.0);

        sim.set_weather(Weather::Rain, false);
        assert_eq!(sim.weather, Weather::Rain);
        assert!(sim.noise_mult() < 1.0, "rain dampens noise");
        assert!(sim.outdoor_speed_mult() < 1.0, "rain slightly slows outdoor movement");

        sim.set_weather(Weather::Fog, true);
        assert!(sim.sense_mult() < 1.0, "fog reduces sight range");
        sim.weather_timer = 0;
        sim.step();
        assert_eq!(sim.weather, Weather::Fog, "locked weather must not auto-cycle");

        sim.weather_locked = false;
        sim.weather_timer = 0;
        sim.step();
        assert_eq!(sim.weather, Weather::Clear, "unlocked weather cycles FOG -> CLEAR");
    }

    #[test]
    fn sprinter_variant_moves_faster_than_normal() {
        let p = Params::default();
        assert_eq!(
            pick_variant(p.screamer_frac + p.brute_frac + 0.001, &p),
            variant::SPRINTER
        );
        let (mut sim, x, y) = lab();
        sim.params.danger_weight = 0.0;
        sim.params.crush = false;
        sim.set_weather(Weather::Clear, true);
        let n_idx = sim.agents.push(x, y, ZOMBIE, 0, 0, 0.0, 0) as usize;
        let s_idx = sim.agents.push(x, y + 8.0, ZOMBIE, flag::FAST, 0, 0.0, 0) as usize;
        sim.agents.variant[n_idx] = variant::NORMAL;
        sim.agents.variant[s_idx] = variant::SPRINTER;
        sim.agents.behavior[n_idx] = state::Z_HUNT;
        sim.agents.behavior[s_idx] = state::Z_HUNT;
        let target = sim.agents.push(x + 80.0, y + 4.0, HUMAN, 0, 0, 0.0, 0) as usize;
        sim.agents.behavior[target] = state::H_IDLE;
        sim.agents.state_t[target] = 255;
        let n_start = sim.agents.x[n_idx];
        let s_start = sim.agents.x[s_idx];
        for _ in 0..10 {
            sim.agents.heading[n_idx] = 0.0;
            sim.agents.heading[s_idx] = 0.0;
            sim.agents.behavior[n_idx] = state::Z_INVESTIGATE;
            sim.agents.behavior[s_idx] = state::Z_INVESTIGATE;
            sim.agents.state_t[n_idx] = 100;
            sim.agents.state_t[s_idx] = 100;
            sim.agents.goal_x[n_idx] = x + 120.0;
            sim.agents.goal_y[n_idx] = y;
            sim.agents.goal_x[s_idx] = x + 120.0;
            sim.agents.goal_y[s_idx] = y + 8.0;
            sim.step();
        }
        let n_dist = sim.agents.x[n_idx] - n_start;
        let s_dist = sim.agents.x[s_idx] - s_start;
        assert!(s_dist > n_dist * 1.15, "sprinter ({s_dist:.2}) should outrun normal ({n_dist:.2})");
    }

    #[test]
    fn supply_drop_arms_humans_and_expires() {
        let (mut sim, x, y) = lab();
        let h = sim.agents.push(x, y, HUMAN, 0, 0, 0.0, 0) as usize;
        sim.params.supply_charges = 3;
        sim.params.supply_ttl = 5;
        assert!(sim.drop_supply(x, y));
        assert_eq!(sim.supply_drops.len(), 1);
        assert!(!sim.pending_noise.is_empty(), "supply drop emits landing noise");
        sim.step();
        assert_ne!(sim.agents.flags[h] & flag::ARMED, 0, "human should be armed by supply drop");
        assert_eq!(sim.agents.ammo[h], 20);
        assert_eq!(sim.supply_pickups, 1);
        assert_eq!(sim.supply_drops[0].charges, 2);
        for _ in 0..6 { sim.step(); }
        assert!(sim.supply_drops.is_empty(), "expired supply drop should be removed");
    }

    #[test]
    fn spawn_outbreak_and_airstrike_work() {
        let (mut sim, x, y) = lab();
        let spawned = sim.spawn_outbreak(x, y, 5);
        assert_eq!(spawned, 5);
        assert_eq!(sim.agents.len(), 5);
        for i in 0..sim.agents.len() {
            assert_eq!(sim.agents.kind[i], ZOMBIE);
            assert!(sim.live.walk[sim.live.local_tile(sim.agents.x[i], sim.agents.y[i])] != 0);
        }
        let killed = sim.airstrike(x, y);
        assert_eq!(killed, 5, "airstrike should kill all nearby spawned zombies");
        assert!(!sim.pending_noise.is_empty(), "airstrike emits noise");
        sim.step();
        assert_eq!(sim.agents.len(), 0, "killed agents are compacted out");
    }

    #[test]
    fn robot_harvests_scenery_updates_walkability_builds_factory_and_manufactures() {
        let (mut sim, x, y) = lab();
        sim.params.robot_harvest_ticks = 6;
        sim.params.robot_harvest_yield = 4;
        sim.params.robot_factory_cost = 8;
        sim.params.robot_build_cost = 8;
        sim.params.robot_build_ticks = 10;
        // Place two solid wall tiles just east of the robot.
        let (tx, ty) = ((x / TILE) as i32, (y / TILE) as i32);
        let w1 = sim.live.local_index(tx + 1, ty).unwrap();
        let w2 = sim.live.local_index(tx + 2, ty).unwrap();
        sim.live.set_tile(w1, tile::BARRICADE);
        sim.live.set_tile(w2, tile::BARRICADE);
        sim.agents.push(x, y, ROBOT, 0, 0, 0.0, 0);
        for _ in 0..80 { sim.step(); }
        assert_eq!(sim.live.tiles[w1], tile::HARVESTED, "first tile harvested");
        assert_eq!(sim.live.walk[w1], 1, "harvested tile is walkable");
        assert_eq!(sim.live.factories.len(), 1, "robot built a factory after harvesting");
        // Seed materials and verify factory manufactures a new robot.
        sim.live.factories[0].materials = 8;
        let before = sim.agents.len();
        for _ in 0..15 { sim.step(); }
        assert!(sim.agents.len() > before, "factory manufactured a new robot");
        assert_eq!(sim.faction_counts()[faction::ROBOT as usize], sim.agents.len());
    }

    #[test]
    fn alien_captures_drags_delivers_victim_and_incubates_new_alien() {
        let (mut sim, x, y) = lab();
        sim.params.alien_gestation_ticks = 10;
        let victim_before = sim.agents.push(x - 30.0, y, HUMAN, 0, 0, 0.0, 99) as usize;
        let alien = sim.agents.push(x, y, ALIEN, 0, 0, 0.0, 1) as usize;
        let h = sim.agents.push(x + 2.0, y, HUMAN, 0, 0, 0.0, 2) as usize;
        sim.agents.behavior[h] = state::H_IDLE;
        sim.agents.state_t[h] = 255;
        // Pre-seed a Hive nearby so the alien captures and delivers to it.
        let (htx, hty) = ((x / TILE) as i32 - 3, (y / TILE) as i32);
        let hli = sim.live.local_index(htx, hty).unwrap();
        sim.live.set_tile(hli, tile::HIVE);
        sim.live.hives.push(Hive {
            tx: htx, ty: hty,
            x: (htx as f32 + 0.5) * TILE,
            y: (hty as f32 + 0.5) * TILE,
            hosts: 0, gestation: 0,
        });
        // Run a couple ticks so capture happens, then compact an earlier agent to test partner remap.
        sim.step();
        assert_eq!(sim.agents.behavior[h], state::H_CAPTURED, "alien captured victim");
        assert_eq!(sim.agents.partner[alien] as usize, h);
        sim.agents.flags[victim_before] |= flag::DEAD;
        sim.step();
        // Run until delivery & gestation complete.
        for _ in 0..80 { sim.step(); }
        let aliens_now = sim.faction_counts()[faction::ALIEN as usize];
        assert!(aliens_now >= 2, "hive incubated a new alien (count={aliens_now})");

        // Verify carrier death releases a captured victim.
        let a2 = sim.agents.push(x + 12.0, y, ALIEN, 0, 0, 0.0, 3) as usize;
        let h2 = sim.agents.push(x + 13.0, y, HUMAN, 0, 0, 0.0, 4) as usize;
        sim.agents.behavior[h2] = state::H_CAPTURED;
        sim.agents.partner[h2] = a2 as u32;
        sim.agents.behavior[a2] = state::A_CARRY;
        sim.agents.partner[a2] = h2 as u32;
        sim.agents.flags[a2] |= flag::DEAD;
        sim.step();
        let released = (0..sim.agents.len()).any(|k| sim.agents.kind[k] == HUMAN && sim.agents.behavior[k] != state::H_CAPTURED);
        assert!(released, "dead carrier releases victim");
    }

    #[test]
    fn cultist_goap_converts_civilian_and_can_be_interrupted() {
        let (mut sim, x, y) = lab();
        sim.params.cult_convert_ticks = 8;
        sim.params.cult_replan_ticks = 2;
        sim.params.cult_shrine_threshold = 3;
        let c = sim.agents.push(x, y, CULTIST, 0, 0, 0.0, 1) as usize;
        sim.agents.ability[c] = 0;
        let h = sim.agents.push(x + 3.0, y, HUMAN, 0, 0, 0.0, 2) as usize;
        sim.agents.behavior[h] = state::H_IDLE;
        sim.agents.state_t[h] = 255;
        for _ in 0..20 { sim.step(); }
        assert_eq!(sim.faction_counts()[faction::CULT as usize], 2, "cultist converted civilian");

        // Interruption test: a zombie close by cancels conversion and triggers retreat/fight.
        let c2 = sim.agents.push(x + 20.0, y, CULTIST, 0, 0, 0.0, 3) as usize;
        let h2 = sim.agents.push(x + 23.0, y, HUMAN, 0, 0, 0.0, 4) as usize;
        sim.agents.behavior[h2] = state::H_IDLE;
        sim.agents.state_t[h2] = 255;
        sim.agents.behavior[c2] = state::C_CONVERT;
        sim.agents.partner[c2] = h2 as u32;
        sim.agents.timer[c2] = 50;
        sim.agents.push(x + 21.0, y + 1.0, ZOMBIE, 0, 0, 0.0, 5);
        sim.step();
        assert_ne!(sim.agents.behavior[c2], state::C_CONVERT, "threat interrupts conversion");

        // Shrine establishment test with congregation >= threshold.
        let (sx, sy) = (x + 60.0, y);
        for k in 0..4 {
            let idx = sim.agents.push(sx + k as f32 * 1.5, sy, CULTIST, 0, 0, 0.0, 10 + k as u8) as usize;
            sim.agents.ability[idx] = 0;
        }
        for _ in 0..10 { sim.step(); }
        assert!(!sim.live.shrines.is_empty(), "congregation established a shrine");
    }

    #[test]
    fn all_factions_engage_hostiles_without_panics() {
        let (mut sim, x, y) = lab();
        sim.spawn_cultists(x - 10.0, y, 5);
        sim.spawn_aliens(x + 10.0, y, 5);
        sim.spawn_robots(x, y + 10.0, 5);
        sim.spawn_outbreak(x, y - 10.0, 5);
        for k in 0..5 { sim.agents.push(x + k as f32 * 2.0, y, HUMAN, 0, 0, 0.0, k as u8); }
        for _ in 0..120 { sim.step(); }
        // Verify no invalid state indices or out-of-bounds partners remain.
        for i in 0..sim.agents.len() {
            assert!((sim.agents.behavior[i] as usize) < state::COUNT);
            let p = sim.agents.partner[i];
            if p != NO_AGENT {
                assert!((p as usize) < sim.agents.len());
            }
        }
    }

    /// Decals within `r` world units of (x, y): (blood, oil + scrap, acid).
    fn decals_near(sim: &Sim, x: f32, y: f32, r: i32) -> (usize, usize, usize) {
        let w = sim.live.s * 4;
        let (ux0, uy0) = (sim.live.ox as f32 * TILE, sim.live.oy as f32 * TILE);
        let (cx, cy) = ((x - ux0) as i32, (y - uy0) as i32);
        let (mut blood, mut metal, mut acid) = (0, 0, 0);
        for dy in -r..=r {
            for dx in -r..=r {
                let (lx, ly) = ((cx + dx) as usize, (cy + dy) as usize);
                match sim.live.decals[ly * w + lx] {
                    decal::BLOOD => blood += 1,
                    decal::OIL | decal::SCRAP => metal += 1,
                    decal::ACID => acid += 1,
                    _ => {}
                }
            }
        }
        (blood, metal, acid)
    }

    #[test]
    fn robots_leak_oil_and_aliens_bleed_acid() {
        for (kind, want) in [(ROBOT, "metal"), (CULTIST, "blood"), (ALIEN, "acid")] {
            let (mut sim, x, y) = lab();
            sim.params.danger_weight = 0.0;
            let z = sim.agents.push(x, y, ZOMBIE, 0, 0, 0.0, 0) as usize;
            sim.agents.behavior[z] = state::Z_CHASE;
            let v = sim.agents.push(x + 1.0, y, kind, 0, 0, 0.0, 0) as usize;
            sim.agents.behavior[v] = match kind { ROBOT => state::R_SCOUT, ALIEN => state::A_LURK, _ => state::C_PATROL };
            sim.agents.cool[v] = 200; // can't strike back, so the only death is the victim's
            sim.agents.ammo[v] = 1; // aliens and robots have HP now; one swipe should finish it
            for _ in 0..3 { sim.step(); }
            assert!(sim.agents.kind.contains(&ZOMBIE), "the zombie should survive");
            assert!(sim.agents.kind.iter().all(|&k| k != kind), "the zombie should have killed it");
            let (blood, metal, acid) = decals_near(&sim, x, y, 6);
            let got = [("blood", blood), ("metal", metal), ("acid", acid)];
            for (name, n) in got {
                assert_eq!(n > 0, name == want, "{want} victim left blood {blood}, oil/scrap {metal}, acid {acid}");
            }
        }
    }


    #[test]
    fn same_city_bases_spawn_separated_in_metro() {
        let sim = Sim::new(1);
        assert_eq!(sim.live.outposts.len(), 1, "Army outpost should seed in Metro");
        assert_eq!(sim.live.hives.len(), 1, "Alien hive should seed in Metro");
        assert_eq!(sim.live.factories.len(), 1, "Robot factory should seed in Metro");
        assert_eq!(sim.live.shrines.len(), 1, "Cult shrine should seed in Metro");
        assert!(sim.live.chassis.len() >= 2, "Army starter vehicles should have chassis");

        let fc = sim.faction_counts();
        assert!(fc[faction::ARMY as usize] >= 10);
        assert!(fc[faction::CULT as usize] >= 10);
        assert!(fc[faction::ALIEN as usize] >= 8);
        assert!(fc[faction::ROBOT as usize] >= 8);

        let bases = [
            (sim.live.outposts[0].x, sim.live.outposts[0].y),
            (sim.live.hives[0].x, sim.live.hives[0].y),
            (sim.live.factories[0].x, sim.live.factories[0].y),
            (sim.live.shrines[0].x, sim.live.shrines[0].y),
        ];
        for i in 0..bases.len() {
            for j in (i + 1)..bases.len() {
                let d2 = (bases[i].0 - bases[j].0).powi(2) + (bases[i].1 - bases[j].1).powi(2);
                assert!(d2 >= 96.0 * 96.0, "bases {i} and {j} too close: d={}", d2.sqrt());
            }
        }
    }

    #[test]
    fn army_fsm_infantry_and_vehicle_chassis() {
        let (mut sim, x, y) = lab();
        sim.live.outposts.push(Outpost {
            tx: (x / TILE) as i32,
            ty: (y / TILE) as i32,
            x,
            y,
            vehicles: 0,
        });
        let n = sim.spawn_army(x, y, 0, 1);
        assert_eq!(n, 1);
        let veh = 0;
        let ci = sim.agents.chassis[veh] as usize;
        assert!(ci < sim.live.chassis.len());
        assert_eq!(sim.agents.behavior[veh], state::M_PATROL);

        // Place a zombie within vehicle shooting & sense range relative to the vehicle.
        let (vx, vy) = (sim.agents.x[veh], sim.agents.y[veh]);
        let (zx, zy) = if sim.live.free(vx + 6.0, vy) {
            (vx + 6.0, vy)
        } else {
            (vx - 6.0, vy)
        };
        let z = sim.agents.push(zx, zy, ZOMBIE, 0, 0, 0.0, 1) as usize;
        sim.agents.behavior[z] = state::Z_WANDER;
        sim.step();
        let veh = (0..sim.agents.len()).find(|&i| sim.agents.variant[i] == variant::ARMY_VEHICLE).expect("vehicle alive");
        assert!(
            matches!(sim.agents.behavior[veh], state::M_ADVANCE | state::M_DEPLOY | state::M_ENGAGE | state::M_SUPPRESS),
            "vehicle should advance/deploy/engage/suppress hostile zombie (got {})",
            state::NAMES[sim.agents.behavior[veh] as usize]
        );
        // Let the vehicle finish deploying its embarked infantry.
        let init_cargo = sim.live.chassis[ci].cargo;
        for _ in 0..24 { sim.step(); }
        let veh = (0..sim.agents.len()).find(|&i| sim.agents.variant[i] == variant::ARMY_VEHICLE).expect("vehicle alive");
        assert!(sim.live.chassis[ci].cargo < init_cargo, "vehicle should deploy embarked infantry");
        let inf_count = (0..sim.agents.len()).filter(|&i| sim.agents.kind[i] == ARMY && sim.agents.variant[i] == variant::ARMY_INFANTRY).count();
        assert!(inf_count >= 1, "deployed infantry should spawn");

        // Test M_ENGAGE and M_SUPPRESS with 1 vs 2+ zombies in range and cargo depleted.
        sim.live.chassis[ci].cargo = 0;
        let (vx, vy) = (sim.agents.x[veh], sim.agents.y[veh]);
        for k in 0..sim.agents.len() {
            if sim.agents.kind[k] == ZOMBIE { sim.agents.flags[k] |= flag::DEAD; }
            if sim.agents.kind[k] == ARMY { sim.agents.cool[k] = 20; }
        }
        let (zx1, zy1) = if sim.live.free(vx + 6.0, vy) { (vx + 6.0, vy) } else { (vx - 6.0, vy) };
        let z1 = sim.agents.push(zx1, zy1, ZOMBIE, 0, 0, 0.0, 2) as usize;
        sim.agents.behavior[z1] = state::Z_WANDER;
        sim.agents.behavior[veh] = state::M_ENGAGE;
        sim.step();
        let veh = (0..sim.agents.len()).find(|&i| sim.agents.variant[i] == variant::ARMY_VEHICLE).expect("vehicle alive");
        assert_eq!(sim.agents.behavior[veh], state::M_ENGAGE, "single hostile keeps vehicle in M_ENGAGE");

        let (vx, vy) = (sim.agents.x[veh], sim.agents.y[veh]);
        let (zx2, zy2) = if sim.live.free(vx + 7.0, vy + 1.0) { (vx + 7.0, vy + 1.0) } else { (vx - 7.0, vy - 1.0) };
        let z2 = sim.agents.push(zx2, zy2, ZOMBIE, 0, 0, 0.0, 3) as usize;
        sim.agents.behavior[z2] = state::Z_WANDER;
        sim.agents.behavior[veh] = state::M_ENGAGE;
        sim.agents.cool[veh] = 20;
        sim.step();
        let veh = (0..sim.agents.len()).find(|&i| sim.agents.variant[i] == variant::ARMY_VEHICLE).expect("vehicle alive");
        assert_eq!(sim.agents.behavior[veh], state::M_SUPPRESS, "multiple hostiles transition vehicle to M_SUPPRESS");

        // Clear hostiles so the RTB test isolates outpost repair and resupply.
        for k in 0..sim.agents.len() {
            if sim.agents.kind[k] == ZOMBIE { sim.agents.flags[k] |= flag::DEAD; }
        }
        // Drain ammo and move away from outpost to trigger RTB, then verify repair/resupply.
        // Clear the zombie first: zombie melee now chips the chassis, so it would keep the
        // vehicle from reaching full HP and this phase is about the repair itself.
        for k in 0..sim.agents.len() {
            if sim.agents.kind[k] == ZOMBIE { sim.agents.flags[k] |= flag::DEAD; }
        }
        sim.step();
        sim.agents.x[veh] = x + 28.0;
        sim.agents.y[veh] = y;
        sim.agents.ammo[veh] = 0;
        sim.live.chassis[ci].hp = 5;
        sim.step();
        let veh = (0..sim.agents.len()).find(|&i| sim.agents.variant[i] == variant::ARMY_VEHICLE).expect("vehicle alive");
        assert_eq!(sim.agents.behavior[veh], state::M_RTB);
        for _ in 0..160 { sim.step(); }
        let veh = (0..sim.agents.len()).find(|&i| sim.agents.variant[i] == variant::ARMY_VEHICLE).expect("vehicle alive");
        assert!(sim.agents.ammo[veh] > 0, "vehicle should resupply ammo at outpost");
        assert_eq!(sim.live.chassis[ci].hp, sim.live.chassis[ci].max_hp, "vehicle should repair at outpost");
    }

    #[test]
    fn cultist_los_occlusion_steering_and_early_survival() {
        let (mut sim, x, y) = lab();
        // Place a wall slightly behind-left of the cultist to offer LoS occlusion from a threat to the right.
        let cult = sim.agents.push(x, y, CULTIST, 0, 0, std::f32::consts::PI, 1) as usize;
        let wall_tx = ((x - 4.0) * 0.25).floor() as i32;
        let wall_ty = ((y - 4.0) * 0.25).floor() as i32;
        if let Some(li) = sim.live.local_index(wall_tx, wall_ty) {
            sim.live.set_tile(li, tile::WALL);
        }
        let ctx = Ctx {
                cult_room: true,
            a: &mut sim.agents,
            live: &mut sim.live,
            rng: &mut sim.rng,
            p: &sim.params,
            tracers: &mut sim.tracers,
            flares: &sim.flares,
            noise: &mut sim.pending_noise,
            events: &mut sim.pending_events,
            deploys: &mut sim.pending_deploys,
            blob_splits: &mut sim.pending_blob_splits,
            corpses_out: &mut sim.pending_corpses,
            tourists_out: &mut sim.pending_tourists,
            faction_pop: [0; faction::COUNT],
            tick: 0,
            night: 0.0,
            weather: Weather::Clear,
        };
        let chosen = ctx.steer_cult_cover(cult, Some((x + 12.0, y)));
        let (nx, ny) = (ctx.a.x[cult] + chosen.cos() * 6.0, ctx.a.y[cult] + chosen.sin() * 6.0);
        assert!(
            ctx.live.free(nx, ny),
            "cultist cover steering must choose a walkable tile"
        );
        // Either it ducked behind LoS occlusion or angled away from the threat.
        assert!(chosen.cos() <= 0.2, "cultist should steer away from threat (heading={chosen})");

        // Early-match Metro survival: Cultists must not be spawn-wiped in the first 300 ticks (10s).
        let mut metro = Sim::new(1);
        let init_cult = metro.faction_counts()[faction::CULT as usize];
        assert!(init_cult >= 10, "Metro should seed cultists");
        for _ in 0..300 { metro.step(); }
        let end_cult = metro.faction_counts()[faction::CULT as usize];
        assert!(end_cult >= 10, "cultists should survive early match without being spawn-wiped (init={init_cult}, end={end_cult})");
    }

    #[test]
    fn cultist_disguise_blend_grace_and_crowd_shielding() {
        let (mut sim, x, y) = lab();
        let army = sim.agents.push(x, y, ARMY, flag::ARMED, 0, 0.0, 0) as usize;
        sim.agents.ammo[army] = 16;
        let cult = sim.agents.push(x + 8.0, y, CULTIST, 0, 0, 0.0, 1) as usize;
        assert_eq!(sim.agents.disguise[cult], 1, "cultists start disguised as civilians");

        // While disguised at range > detect_range, Army does not lock on.
        for _ in 0..5 { sim.step(); }
        assert_eq!(sim.agents.behavior[army], state::M_PATROL, "army must ignore disguised cultist at range");

        // Crowd-shielding: expose cultist surrounded by 3 civilians at range > 5.
        sim.agents.disguise[cult] = 0;
        sim.agents.exposure[cult] = 60;
        for k in 0..3 {
            sim.agents.push(x + 8.5 + k as f32 * 0.5, y + 1.0, HUMAN, 0, 0, 0.0, 10 + k as u8);
        }
        sim.live.grid.rebuild(&sim.agents.x, &sim.agents.y);
        for _ in 0..5 { sim.step(); }
        assert_eq!(sim.agents.behavior[army], state::M_PATROL, "crowd shield should block ranged lock-on");

        // Blend-in grace window blocks even close-range detection while active.
        sim.agents.x[cult] = x + 2.5;
        sim.agents.y[cult] = y;
        sim.agents.disguise[cult] = 1 + 60;
        sim.live.grid.rebuild(&sim.agents.x, &sim.agents.y);
        sim.step();
        assert_eq!(sim.agents.behavior[army], state::M_PATROL, "blend-in grace must block close lock-on");
    }

    #[test]
    fn zombie_melee_dents_vehicle_armour_instead_of_one_shotting() {
        let (mut sim, x, y) = lab();
        sim.params.danger_weight = 0.0;
        sim.live.outposts.push(Outpost { tx: (x / TILE) as i32, ty: (y / TILE) as i32, x, y, vehicles: 0 });
        assert_eq!(sim.spawn_army(x, y, 0, 1), 1);
        let ci = sim.agents.chassis[0] as usize;
        let max = sim.live.chassis[ci].max_hp;
        sim.agents.ammo[0] = 0; // can't shoot back
        let z = sim.agents.push(x + 2.0, y, ZOMBIE, 0, 0, 0.0, 0) as usize;
        sim.agents.behavior[z] = state::Z_CHASE;
        for _ in 0..3 { sim.step(); }
        let veh = (0..sim.agents.len()).find(|&i| sim.agents.variant[i] == variant::ARMY_VEHICLE && sim.agents.kind[i] == ARMY);
        assert!(veh.is_some(), "one zombie swipe must not destroy an armoured vehicle");
        let hp = sim.live.chassis[ci].hp;
        assert!(hp < max && hp > 0, "the swipe should dent the chassis: {hp}/{max}");
    }


    #[test]
    fn cult_stops_converting_at_its_congregation_cap() {
        // Same scene twice: 2 cultists among 30 idle people. Uncapped they convert; with the
        // cap equal to their own number they must not convert anyone.
        let peak_with_cap = |cap: usize| {
            let (mut sim, x, y) = lab();
            sim.params.danger_weight = 0.0;
            sim.params.cult_base_cap = cap;
            sim.params.cult_cap_per_shrine = 0;
            sim.live.shrines.clear();
            for k in 0..30 {
                let h = sim.agents.push(x + (k % 10) as f32 * 3.0, y + (k / 10) as f32 * 3.0 - 3.0, HUMAN, 0, 0, 0.0, 0) as usize;
                sim.agents.behavior[h] = state::H_IDLE;
                sim.agents.state_t[h] = 255;
            }
            for k in 0..2 {
                let c = sim.agents.push(x + k as f32 * 12.0, y + 1.0, CULTIST, 0, 0, 0.0, 0) as usize;
                sim.agents.behavior[c] = state::C_PATROL;
            }
            let mut peak = 0;
            for _ in 0..900 {
                sim.step();
                peak = peak.max(sim.agents.kind.iter().filter(|&&k| k == CULTIST).count());
            }
            peak
        };
        assert!(peak_with_cap(1000) > 2, "uncapped, the cult should convert someone");
        assert_eq!(peak_with_cap(2), 2, "at its cap the cult must not convert anyone");
    }


    #[test]
    fn tile_flags_protect_and_mark_dirty_hooks() {
        let (mut sim, x, y) = lab();
        let li = sim.live.local_tile(x, y);
        sim.live.tile_flags[li] = 0;
        sim.live.set_tile(li, tile::BARRICADE);
        assert!(sim.live.is_destructible(li));
        assert!(sim.live.is_harvestable(li));
        sim.live.rally_dirty = false;
        sim.live.evac_stale = false;
        sim.live.shelter_stale = false;
        assert!(sim.live.harvest_tile(li));
        assert_eq!(sim.live.tiles[li], tile::HARVESTED);
        assert!(sim.live.rally_dirty && sim.live.evac_stale && sim.live.shelter_stale);

        // Protected tiles cannot be destroyed or harvested, and PROTECTED survives set_tile.
        sim.live.set_tile(li, tile::WALL);
        sim.live.tile_flags[li] |= tile_flag::PROTECTED;
        assert!(!sim.live.is_destructible(li));
        assert!(!sim.live.is_harvestable(li));
        assert!(!sim.live.harvest_tile(li));
        assert!(!sim.live.destroy_tile(li, tile::HARVESTED));
        sim.live.set_tile(li, tile::ROAD);
        assert_ne!(sim.live.tile_flags[li] & tile_flag::PROTECTED, 0);
        assert_ne!(sim.live.tile_flags[li] & tile_flag::ROAD, 0);
    }

    #[test]
    fn chassis_momentum_surface_speed_passengers_and_render() {
        let (mut sim, x, y) = lab();
        let n = sim.spawn_army(x, y, 2, 1);
        assert_eq!(n, 3);
        let veh = (0..sim.agents.len()).find(|&i| sim.agents.variant[i] == variant::ARMY_VEHICLE).unwrap();
        let ci = sim.agents.chassis[veh] as usize;

        // Board & disembark passenger index slots + compaction remap.
        let p0 = sim.agents.push(x + 2.0, y, HUMAN, 0, 0, 0.0, 1);
        let p1 = sim.agents.push(x + 3.0, y, HUMAN, 0, 0, 0.0, 2);
        assert!(sim.live.chassis[ci].board(p1));
        assert_eq!(sim.live.chassis[ci].passenger_count(), 1);
        // Kill p0 so p1 is swap-removed / compacted.
        sim.agents.flags[p0 as usize] |= flag::DEAD;
        let chassis = &mut sim.live.chassis;
        sim.agents.compact(
            &mut sim.compact_scratch,
            &mut sim.compact_remap,
            |_, _| {},
            |remap| {
                for ch in chassis.iter_mut() { ch.remap_passengers(remap); }
            },
        );
        assert_eq!(sim.live.chassis[ci].passenger_count(), 1);
        let remapped = sim.live.chassis[ci].disembark().unwrap();
        assert_eq!(remapped, p0); // p1 moved into p0's slot after swap_remove

        // Road vs. off-road speed cap & momentum accumulation (driven via sim.step()).
        let road_li = sim.live.local_tile(sim.agents.x[veh], sim.agents.y[veh]);
        sim.live.set_tile(road_li, tile::ROAD);
        sim.live.chassis[ci].speed = 0.0;
        sim.agents.behavior[veh] = state::M_PATROL;
        for _ in 0..8 {
            let li = sim.live.local_tile(sim.agents.x[veh], sim.agents.y[veh]);
            sim.live.set_tile(li, tile::ROAD);
            sim.step();
        }
        let veh = (0..sim.agents.len()).find(|&i| sim.agents.variant[i] == variant::ARMY_VEHICLE).unwrap();
        let ci = sim.agents.chassis[veh] as usize;
        let road_v = sim.live.chassis[ci].speed;
        assert!(road_v > 0.0, "vehicle should accelerate with momentum");

        let off_li = sim.live.local_tile(sim.agents.x[veh], sim.agents.y[veh]);
        sim.live.set_tile(off_li, tile::PARK);
        sim.live.chassis[ci].speed = sim.live.chassis[ci].road_speed;
        sim.step();
        let veh = (0..sim.agents.len()).find(|&i| sim.agents.variant[i] == variant::ARMY_VEHICLE).unwrap();
        let ci = sim.agents.chassis[veh] as usize;
        let offroad_v = sim.live.chassis[ci].speed;
        assert!(offroad_v <= sim.live.chassis[ci].offroad_speed + 1e-4, "offroad speed ({offroad_v}) must respect offroad cap");
        assert!(offroad_v < sim.live.chassis[ci].road_speed, "offroad speed must be slower than road speed");

        // Smoke test rotated/scaled 4x4 chassis sprite rendering.
        let mut renderer = crate::render::Renderer::new(&sim.world, crate::sprites::SpriteBank::default_bank());
        let cam = crate::render::Camera { cx: sim.agents.x[veh], cy: sim.agents.y[veh], zoom: 4.0 };
        let mut fb = vec![0u32; 64 * 64];
        sim.live.grid.rebuild(&sim.agents.x, &sim.agents.y);
        renderer.render(&sim, &cam, &mut fb, 64, 64);
        assert!(fb.iter().any(|&px| px != 0), "rendered chassis frame must be non-empty");
    }

    #[test]
    fn tentacle_fsm_senses_vibration_erupts_grapples_drags_and_retracts() {
        let (mut sim, x, y) = lab();
        sim.params.tentacle_sense_ticks = 3;
        sim.params.tentacle_erupt_ticks = 3;
        sim.params.tentacle_sweep_ticks = 60;
        sim.params.tentacle_cooldown = 10;
        let t = sim.spawn_tentacle(x, y).expect("spawn tentacle");
        assert_eq!(sim.agents.behavior[t], state::T_DORMANT);
        assert_eq!(sim.tile_at((x / TILE).floor() as i32, (y / TILE).floor() as i32), tile::SEWER);

        // Place a moving human within sense range so vibration wakes the tentacle.
        let (tx, ty) = (sim.agents.x[t], sim.agents.y[t]);
        let h = sim.agents.push(tx + 12.0, ty, HUMAN, flag::MOVING, 0, 0.0, 1) as usize;
        sim.agents.behavior[h] = state::H_IDLE;
        sim.agents.state_t[h] = 255;

        let mut saw_sense = false;
        let mut saw_erupt = false;
        let mut saw_sweep = false;
        let mut saw_drag = false;
        let mut saw_retract = false;
        // Inject vibration noise to wake it cleanly, then step through the full FSM cycle.
        sim.pending_noise.push(Noise { x: tx + 10.0, y: ty, r: 24.0, kind: NoiseKind::Gunshot });
        for _ in 0..140 {
            sim.step();
            if let Some(ti) = (0..sim.agents.len()).find(|&i| sim.agents.kind[i] == TENTACLE) {
                match sim.agents.behavior[ti] {
                    state::T_SENSE => saw_sense = true,
                    state::T_ERUPT => saw_erupt = true,
                    state::T_SWEEP => {
                        saw_sweep = true;
                        // Position a victim right at the tip so grapple triggers deterministically.
                        let ci = sim.agents.home[ti] as usize - 1;
                        let (tip_x, tip_y) = sim.live.tentacles[ci].tip();
                        if let Some(hi) = (0..sim.agents.len()).find(|&i| sim.agents.kind[i] == HUMAN && sim.agents.behavior[i] != state::H_CAPTURED) {
                            sim.agents.x[hi] = tip_x;
                            sim.agents.y[hi] = tip_y;
                        }
                    }
                    state::T_DRAG => saw_drag = true,
                    state::T_RETRACT => saw_retract = true,
                    _ => {}
                }
            }
        }
        assert!(saw_sense, "tentacle must transition to T_SENSE");
        assert!(saw_erupt, "tentacle must transition to T_ERUPT");
        assert!(saw_sweep, "tentacle must transition to T_SWEEP");
        assert!(saw_drag, "tentacle must grapple victim and enter T_DRAG");
        assert!(saw_retract, "tentacle must retract after dragging victim to hole");
    }

    #[test]
    fn blob_oozes_toward_dense_cell_engulfs_digests_and_splits() {
        let (mut sim, x, y) = lab();
        sim.params.blob_init_mass = 8.0;
        sim.params.blob_mass_per_kill = 3.0;
        sim.params.blob_split_mass = 10.0;
        sim.params.blob_engulf_ticks = 4;
        sim.params.blob_digest_ticks = 4;
        let b = sim.spawn_blob(x, y, sim.params.blob_init_mass).expect("spawn blob");
        let (bx, by) = (sim.agents.x[b], sim.agents.y[b]);
        // Cluster prey immediately east so the Blob detects the dense cell, engulfs, digests, and splits.
        for k in 0..4 {
            let h = sim.agents.push(bx + 3.0 + (k % 2) as f32 * 0.5, by + (k / 2) as f32 * 0.5, HUMAN, 0, 0, 0.0, k as u8) as usize;
            sim.agents.behavior[h] = state::H_IDLE;
            sim.agents.state_t[h] = 255;
        }
        let mut saw_digest = false;
        let mut engulfed_prey = false;
        for _ in 0..80 {
            sim.step();
            let humans_alive = (0..sim.agents.len()).filter(|&i| sim.agents.kind[i] == HUMAN).count();
            if humans_alive < 4 { engulfed_prey = true; }
            for i in 0..sim.agents.len() {
                if sim.agents.kind[i] == BLOB && sim.agents.behavior[i] == state::B_DIGEST {
                    saw_digest = true;
                }
            }
        }
        let blob_count = (0..sim.agents.len()).filter(|&i| sim.agents.kind[i] == BLOB).count();
        assert!(engulfed_prey, "blob must engulf nearby prey");
        assert!(saw_digest, "blob must digest engulfed prey");
        assert!(blob_count >= 2, "blob must split above mass threshold (count={blob_count})");
    }

    #[test]
    fn mycelium_spreads_slows_adds_panic_and_reanimates_corpses() {
        let (mut sim, x, y) = lab();
        let seeded = sim.seed_mycelium(x, y, 1);
        assert!(seeded >= 1, "seed_mycelium should stamp fungal tiles");
        let init_tiles = sim.live.mycelium_tiles;

        // Place a fresh human on mycelium and check slowdown under Ctx::mv.
        let h = sim.agents.push(x, y, HUMAN, 0, 0, 0.0, 1) as usize;
        sim.agents.behavior[h] = state::H_IDLE;
        sim.agents.state_t[h] = 255;
        let (hx0, hy0) = (sim.agents.x[h], sim.agents.y[h]);
        let mut sim_clean = lab().0;
        let hc = sim_clean.agents.push(x, y, HUMAN, 0, 0, 0.0, 1) as usize;
        sim_clean.agents.behavior[hc] = state::H_IDLE;
        sim_clean.agents.state_t[hc] = 255;
        // Move both via Ctx::mv with identical heading.
        {
            let mut c_myc = Ctx {
                cult_room: true,
                a: &mut sim.agents, live: &mut sim.live, rng: &mut sim.rng, p: &sim.params,
                tracers: &mut sim.tracers, flares: &sim.flares, noise: &mut sim.pending_noise,
                events: &mut sim.pending_events, deploys: &mut sim.pending_deploys,
                blob_splits: &mut sim.pending_blob_splits, corpses_out: &mut sim.pending_corpses,
                tourists_out: &mut sim.pending_tourists,
                faction_pop: [0; faction::COUNT],
                tick: 0, night: 0.0, weather: Weather::Clear,
            };
            c_myc.mv(h, 0.5, 1.0, false, None);
        }
        {
            let mut c_ok = Ctx {
                cult_room: true,
                a: &mut sim_clean.agents, live: &mut sim_clean.live, rng: &mut sim_clean.rng, p: &sim_clean.params,
                tracers: &mut sim_clean.tracers, flares: &sim_clean.flares, noise: &mut sim_clean.pending_noise,
                events: &mut sim_clean.pending_events, deploys: &mut sim_clean.pending_deploys,
                blob_splits: &mut sim_clean.pending_blob_splits, corpses_out: &mut sim_clean.pending_corpses,
                tourists_out: &mut sim_clean.pending_tourists,
                faction_pop: [0; faction::COUNT],
                tick: 0, night: 0.0, weather: Weather::Clear,
            };
            c_ok.mv(hc, 0.5, 1.0, false, None);
        }
        let d_myc = ((sim.agents.x[h] - hx0).powi(2) + (sim.agents.y[h] - hy0).powi(2)).sqrt();
        let d_ok = ((sim_clean.agents.x[hc] - x).powi(2) + (sim_clean.agents.y[hc] - y).powi(2)).sqrt();
        assert!(d_myc < d_ok, "mycelium must slow movement ({d_myc} vs {d_ok})");

        // Place a corpse on the mycelium patch and run past MYCELIUM_EVERY ticks.
        sim.live.corpses.push(Corpse { x, y, ttl: sim.params.corpse_ttl });
        let init_spores = (0..sim.agents.len()).filter(|&i| sim.agents.kind[i] == MYCELIUM).count();
        for _ in 0..(MYCELIUM_EVERY * 2 + 2) {
            sim.step();
        }
        let end_spores = (0..sim.agents.len()).filter(|&i| sim.agents.kind[i] == MYCELIUM).count();
        assert!(sim.live.mycelium_tiles > init_tiles, "mycelium should spread over walkable tiles");
        assert!(sim.live.danger_at(x, y) > 0.0, "mycelium should deposit panic/danger pressure");
        assert!(end_spores > init_spores, "mycelium should reanimate corpse into a spore-walker ({init_spores} -> {end_spores})");
    }

    #[test]
    fn configurable_hostility_matrix_toggles_chaos() {
        let (mut sim, _, _) = lab();
        assert!(!sim.params.is_hostile(faction::ARMY, faction::RIOT_POLICE));
        assert!(!sim.params.is_hostile(faction::CIVILIAN, faction::HAZMAT));
        assert!(!sim.params.is_hostile(faction::HAZMAT, faction::RIOT_POLICE));
        sim.set_all_vs_all_chaos(true);
        for a in 0..faction::COUNT as u8 {
            assert!(!sim.params.is_hostile(a, a));
            for b in 0..faction::COUNT as u8 {
                if a != b {
                    assert!(sim.params.is_hostile(a, b), "chaos mode should make {a} hostile to {b}");
                }
            }
        }
        sim.set_all_vs_all_chaos(false);
        assert!(!sim.params.is_hostile(faction::ARMY, faction::RIOT_POLICE));
        sim.params.set_hostile(faction::ARMY, faction::RIOT_POLICE, true);
        assert!(sim.params.is_hostile(faction::ARMY, faction::RIOT_POLICE));
        assert!(sim.params.is_hostile(faction::RIOT_POLICE, faction::ARMY));
    }

    #[test]
    fn hazmat_extinguishes_fire_and_erects_quarantine_updating_flow_fields() {
        let (mut sim, x, y) = lab();
        assert!(sim.ignite_fire(x + 8.0, y, 0) > 0);
        assert_eq!(sim.live.fires.len(), 1);
        let h_cnt = sim.spawn_hazmat(x, y, 2);
        assert_eq!(h_cnt, 2);
        // Set first Hazmat directly to extinguish the nearby fire, second to quarantine.
        sim.agents.goal_x[0] = x + 8.0;
        sim.agents.goal_y[0] = y;
        sim.agents.behavior[0] = state::HZ_EXTINGUISH;
        sim.agents.state_t[0] = 60;
        sim.agents.cool[1] = 0;
        sim.agents.behavior[1] = state::HZ_QUARANTINE;
        sim.agents.state_t[1] = 30;
        sim.live.rally_dirty = false;
        for _ in 0..45 {
            sim.step();
        }
        assert!(sim.live.fires.is_empty(), "hazmat should extinguish the nearby fire");
        assert!(sim.live.quarantines.len() >= 1 || sim.live.rally_dirty || sim.live.evac_stale,
            "quarantine placement should record a barrier or mark flow fields dirty");
    }

    #[test]
    fn scavenger_loots_hoards_and_flees_combat() {
        let (mut sim, x, y) = lab();
        assert_eq!(sim.spawn_scavengers(x, y, 1), 1);
        let si = 0usize;
        // Simulate looting completion to fill cargo and hoard at a safehouse.
        sim.agents.cargo[si] = sim.params.scav_carry_cap;
        sim.agents.behavior[si] = state::SC_HOARD;
        for _ in 0..5 {
            sim.step();
        }
        assert!(!sim.live.safehouses.is_empty(), "scavenger should establish a safehouse when hoarding");
        assert!(sim.live.safehouses[0].stash >= sim.params.scav_carry_cap as u16, "safehouse stash should receive cargo");

        // Introduce a nearby hostile zombie and verify scavenger flees combat.
        let _z = sim.agents.push(sim.agents.x[si] + 5.0, sim.agents.y[si], ZOMBIE, 0, 0, 0.0, 1);
        sim.agents.ability[si] = 0;
        sim.step();
        assert_eq!(sim.agents.behavior[si], state::SC_FLEE, "scavenger must flee active combat");
    }

    #[test]
    fn riot_police_holds_chokepoint_pushes_crowd_and_risks_crush() {
        let (mut sim, x, y) = lab();
        sim.params.riot_crush_density = 4;
        assert_eq!(sim.spawn_riot_police(x, y, 1), 1);
        let mut init_dists = Vec::new();
        for k in 0..8 {
            let ang = (k as f32) * std::f32::consts::TAU / 8.0;
            let cx = x + ang.cos() * 3.0;
            let cy = y + ang.sin() * 3.0;
            let h = sim.agents.push(cx, cy, HUMAN, 0, 0, ang, k as u8) as usize;
            sim.agents.behavior[h] = state::H_FLEE;
            sim.agents.state_t[h] = 60;
            init_dists.push(((cx - x).powi(2) + (cy - y).powi(2)).sqrt());
        }
        for _ in 0..10 {
            sim.step();
        }
        let max_d = (1..sim.agents.len())
            .filter(|&k| sim.agents.kind[k] == HUMAN)
            .map(|k| ((sim.agents.x[k] - x).powi(2) + (sim.agents.y[k] - y).powi(2)).sqrt())
            .fold(0.0f32, f32::max);
        assert!(max_d > 3.5, "riot police should push panicking crowd back (max_d={max_d:.2})");
        assert!(sim.live.riot_crush_events > 0, "dense push should risk crowd crush events");
    }

    #[test]
    fn wildlife_follows_scent_to_corpse_and_flanks_in_pack() {
        let (mut sim, x, y) = lab();
        // A big carcass: the pack may reach it and start feeding before the first scent tick,
        // and 600 ticks of meat is only five bites.
        sim.live.corpses.push(Corpse { x: x + 12.0, y, ttl: 6000 });
        assert_eq!(sim.spawn_wildlife(x, y, 4), 4);
        for _ in 0..SCENT_EVERY + 2 {
            sim.step();
        }
        let max_scent = sim.live.scent.iter().copied().fold(0.0f32, f32::max);
        assert!(max_scent > 0.0, "corpse should emit scent on coarse scent grid");
        let scav_or_moved = (0..sim.agents.len()).any(|i| {
            sim.agents.kind[i] == WILDLIFE && (sim.agents.behavior[i] == state::WL_SCAVENGE || sim.agents.x[i] > x + 1.0)
        });
        assert!(scav_or_moved, "wildlife pack should react to corpse/scent");
    }

    #[test]
    fn rogue_traffic_cruises_road_panics_rams_and_abandons() {
        let (mut sim, x, y) = lab();
        assert_eq!(sim.spawn_rogue_traffic(x, y, 1), 1);
        let car = 0;
        assert_eq!(sim.agents.kind[car], ROGUE_TRAFFIC);
        assert_eq!(sim.agents.behavior[car], state::RT_CRUISE);
        assert!(sim.agents.chassis[car] != u16::MAX);
        // Spawn a nearby zombie -> rogue car should panic and accelerate/ram.
        let z = sim.agents.push(x + 8.0, y, ZOMBIE, 0, 0, 0.0, 1) as usize;
        sim.agents.behavior[z] = state::Z_WANDER;
        for _ in 0..8 { sim.step(); }
        let saw_panic = sim.agents.behavior[car] == state::RT_PANIC_RAM;
        let moved = (sim.agents.x[car] - x).abs() + (sim.agents.y[car] - y).abs() > 0.2;
        assert!(saw_panic || moved, "rogue car should panic or accelerate near hostile");
        // Drop HP below abandon threshold -> transitions to RT_ABANDONED.
        let ci = sim.agents.chassis[car] as usize;
        sim.live.chassis[ci].hp = 1;
        sim.live.chassis[ci].max_hp = 12;
        sim.step();
        assert_eq!(sim.agents.behavior[car], state::RT_ABANDONED);
    }

    #[test]
    fn pigeons_startle_on_gunfire_and_spike_panic_below() {
        let (mut sim, x, y) = lab();
        let civ = sim.agents.push(x, y, HUMAN, 0, 0, 0.0, 1) as usize;
        sim.agents.behavior[civ] = state::H_WANDER;
        sim.agents.state_t[civ] = 120;
        assert_eq!(sim.spawn_pigeons(x, y, 6), 6);
        sim.pending_noise.push(Noise { x, y, r: 40.0, kind: NoiseKind::Gunshot });
        for _ in 0..DANGER_EVERY + 2 { sim.step(); }
        let startled = (0..sim.agents.len()).any(|i| sim.agents.kind[i] == PIGEONS && sim.agents.behavior[i] == state::PG_STARTLED);
        assert!(startled, "gunfire should startle pigeons into PG_STARTLED");
        let max_danger = sim.live.danger.iter().copied().fold(0.0f32, f32::max);
        assert!(max_danger > 0.0, "startled pigeons should deposit panic spike into danger grid");
    }

    #[test]
    fn tourist_bus_routes_landmarks_drops_oblivious_tourists_and_loops() {
        let (mut sim, x, y) = lab();
        sim.live.landmarks = vec![(x + 4.0, y), (x + 40.0, y)];
        assert_eq!(sim.spawn_tourist_bus(x, y, 1), 1);
        let bus = 0;
        assert_eq!(sim.agents.kind[bus], TOURIST_BUS);
        assert_eq!(sim.agents.behavior[bus], state::TB_ROUTE);
        // Step enough ticks for bus to reach first landmark and finish drop-off (accounts for LOD stride).
        for _ in 0..(sim.params.bus_dropoff_ticks as usize + 64) {
            sim.step();
        }
        assert!(sim.live.tourist_dropoffs >= sim.params.bus_tourists_per_stop as u64, "bus should drop off oblivious tourists at landmark");
        let humans = (0..sim.agents.len()).filter(|&i| sim.agents.kind[i] == HUMAN).count();
        assert!(humans >= sim.params.bus_tourists_per_stop, "dropped-off tourists should spawn as HUMAN agents");
        assert_eq!(sim.agents.cargo[bus], 1, "bus should advance to next landmark stop");
        // Low HP triggers time-loop reset back to stop 0 with full HP.
        let ci = sim.agents.chassis[bus] as usize;
        sim.live.chassis[ci].hp = 1;
        sim.live.chassis[ci].max_hp = 26;
        sim.step();
        assert_eq!(sim.agents.cargo[bus], 0, "time-loop reset should return bus to stop 0");
        assert_eq!(sim.live.chassis[ci].hp, sim.live.chassis[ci].max_hp, "time-loop reset should restore bus HP");
    }

    #[test]
    fn mimes_place_invisible_box_updating_flow_fields_and_hijack_abandoned_vehicle() {
        let (mut sim, x, y) = lab();
        // Place a mime near a zombie & panic zone (no vehicle) -> places a MIME_BOX tile.
        assert_eq!(sim.spawn_mimes(x, y, 1), 1);
        let m = 0;
        let _z = sim.agents.push(x + 8.0, y, ZOMBIE, 0, 0, 0.0, 2);
        sim.live.danger.fill(10.0);
        sim.live.danger_mask.fill(1);
        sim.agents.ability[m] = 0;
        for _ in 0..4 { sim.step(); }
        assert!(!sim.live.mime_boxes.is_empty(), "mime should place a temporary MIME_BOX in a panic zone");
        let box_li = sim.live.mime_boxes[0].li as usize;
        assert_eq!(sim.live.tiles[box_li], tile::MIME_BOX);
        assert_eq!(sim.live.walk[box_li], 0, "MIME_BOX must block walkability / flow fields");
        assert!(sim.live.evac_stale || sim.live.rally_dirty, "MIME_BOX placement must mark flow fields dirty");

        // Now place an abandoned rogue car next to a fresh mime -> mime hijacks it.
        let (mut sim2, x2, y2) = lab();
        assert_eq!(sim2.spawn_rogue_traffic(x2 + 2.0, y2, 1), 1);
        sim2.agents.behavior[0] = state::RT_ABANDONED;
        let ci = sim2.agents.chassis[0];
        assert_eq!(sim2.spawn_mimes(x2, y2, 1), 1);
        let m2 = 1;
        sim2.agents.ability[m2] = 0;
        sim2.agents.phase[m2] = 0;
        for _ in 0..48 { sim2.step(); }
        assert!(sim2.live.mime_hijacks >= 1, "mime should hijack nearby abandoned vehicle");
        let found_driver = (0..sim2.agents.len()).any(|i| sim2.agents.kind[i] == MIMES && sim2.agents.chassis[i] == ci);
        assert!(found_driver, "hijacking mime should now own the vehicle chassis");
    }

    #[test]
    fn faction_config_presets_pure_outbreak_5way_and_17faction_chaos() {
        let outbreak = FactionConfig::pure_outbreak();
        assert_eq!(outbreak.preset_label(), "OUTBREAK");
        assert!(outbreak.is_enabled(faction::CIVILIAN));
        assert!(outbreak.is_enabled(faction::ZOMBIE));
        assert!(!outbreak.any_extra_enabled());
        assert_eq!(outbreak.scaled_count(faction::MIMES, 10), 0);

        let five = FactionConfig::five_way_war();
        assert_eq!(five.preset_label(), "5-WAY");
        assert!(five.is_enabled(faction::ARMY));
        assert!(!five.is_enabled(faction::PIGEONS));

        let mut chaos = FactionConfig::full_chaos();
        assert_eq!(chaos.preset_label(), "17-CHAOS");
        for f in 0..faction::COUNT as u8 {
            assert!(chaos.is_enabled(f));
        }
        chaos.set_weight(faction::PIGEONS, 2.5);
        assert_eq!(chaos.scaled_count(faction::PIGEONS, 4), 10);
        assert_eq!(FactionConfig::from_preset_name("outbreak").unwrap().preset_label(), "OUTBREAK");
        assert_eq!(FactionConfig::from_preset_name("5way").unwrap().preset_label(), "5-WAY");
        assert_eq!(FactionConfig::from_preset_name("chaos").unwrap().preset_label(), "17-CHAOS");
        assert_eq!(FactionConfig::faction_id_by_name("mimes"), Some(faction::MIMES));
        assert_eq!(FactionConfig::faction_id_by_name("rogue"), Some(faction::ROGUE_TRAFFIC));
    }

    #[test]
    fn faction_spawn_caps_bound_blob_mycelium_hive_and_factory() {
        let mut sim = Sim::new(42);
        sim.agents.clear();
        sim.live.chassis.clear();
        sim.live.hives.clear();
        sim.live.factories.clear();
        sim.live.corpses.clear();
        sim.live.mycelium_tiles = 0;
        sim.live.mycelium_coarse.fill(0.0);

        let (cx, cy) = sim.world.cities[sim.live.city].center_units();
        let (x, y) = sim.nearest_walkable(cx, cy).expect("walkable center");

        // 1. Blob splits stop at caps[BLOB] without shrinking the parent Blob when capped.
        sim.params.factions.set_cap(faction::BLOB, 2);
        sim.params.max_blobs = 10;
        let b0 = sim.spawn_blob(x, y, 12.0).expect("first blob");
        assert!(sim.spawn_blob(x + 6.0, y, 6.0).is_some());
        assert!(sim.spawn_blob(x + 12.0, y, 6.0).is_none(), "spawn_blob respects cap");
        let ch0 = sim.agents.chassis[b0] as usize;
        let mass_before = sim.live.chassis[ch0].mass;
        sim.agents.behavior[b0] = state::B_SPLIT;
        sim.pending_blob_splits.clear();
        {
            let mut ctx = Ctx {
                cult_room: true,
                a: &mut sim.agents, live: &mut sim.live, rng: &mut sim.rng, p: &sim.params,
                tracers: &mut sim.tracers, flares: &sim.flares, noise: &mut sim.pending_noise,
                events: &mut sim.pending_events, deploys: &mut sim.pending_deploys,
                blob_splits: &mut sim.pending_blob_splits, corpses_out: &mut sim.pending_corpses,
                tourists_out: &mut sim.pending_tourists,
                faction_pop: {
                    let mut fp = [0; faction::COUNT];
                    fp[faction::BLOB as usize] = 2;
                    fp
                },
                tick: 0, night: 0.0, weather: Weather::Clear,
            };
            ctx.b_split(b0 as u32);
        }
        assert!(sim.pending_blob_splits.is_empty(), "capped blob must not queue split");
        assert_eq!(sim.live.chassis[ch0].mass, mass_before, "capped blob must not halve mass");
        assert_eq!(sim.agents.behavior[b0], state::B_OOZE, "capped blob returns to B_OOZE");

        // 2. Mycelium corpse reanimation stops at caps[MYCELIUM].
        sim.params.factions.set_cap(faction::MYCELIUM, 2);
        let _ = sim.seed_mycelium(x, y, 2);
        assert_eq!(sim.faction_count(faction::MYCELIUM), 2);
        sim.live.corpses.push(Corpse { x, y, ttl: sim.params.corpse_ttl });
        sim.tick = MYCELIUM_EVERY;
        sim.update_mycelium();
        assert_eq!(sim.faction_count(faction::MYCELIUM), 2, "mycelium reanimation respects cap");
        assert_eq!(sim.live.corpses.len(), 1, "corpse remains un-reanimated when capped");

        // 3. Alien Hive incubation stops at caps[ALIEN], preserves hosts, and resumes when one dies.
        sim.params.factions.set_cap(faction::ALIEN, 1);
        sim.params.alien_gestation_ticks = 2;
        sim.live.hives.push(Hive { tx: 0, ty: 0, x, y, hosts: 2, gestation: 0 });
        assert_eq!(sim.spawn_aliens(x, y, 3), 1, "spawn_aliens respects cap");
        sim.update_structures();
        sim.update_structures();
        assert_eq!(sim.faction_count(faction::ALIEN), 1);
        assert_eq!(sim.live.hives[0].hosts, 2, "hive preserves hosts when capped");
        assert_eq!(sim.live.hives[0].gestation, 2, "hive clamps gestation at ready when capped");
        // Kill the existing alien; next update should incubate immediately.
        let a_idx = (0..sim.agents.len()).find(|&i| sim.agents.kind[i] == ALIEN).unwrap();
        sim.agents.flags[a_idx] |= flag::DEAD;
        sim.update_structures();
        assert_eq!(sim.faction_count(faction::ALIEN), 1, "hive resumes once slot opens");
        assert_eq!(sim.live.hives[0].hosts, 1);

        // 4. Robot Factory production stops at caps[ROBOT], preserves materials, and resumes when one dies.
        sim.params.factions.set_cap(faction::ROBOT, 1);
        sim.params.robot_build_cost = 2;
        sim.params.robot_build_ticks = 2;
        sim.live.factories.push(Factory { tx: 0, ty: 0, x, y, materials: 4, progress: 0 });
        assert_eq!(sim.spawn_robots(x, y, 3), 1, "spawn_robots respects cap");
        sim.update_structures();
        sim.update_structures();
        assert_eq!(sim.faction_count(faction::ROBOT), 1);
        assert_eq!(sim.live.factories[0].materials, 4, "factory preserves materials when capped");
        assert_eq!(sim.live.factories[0].progress, 2, "factory clamps progress at ready when capped");
        let r_idx = (0..sim.agents.len()).find(|&i| sim.agents.kind[i] == ROBOT).unwrap();
        sim.agents.flags[r_idx] |= flag::DEAD;
        sim.update_structures();
        assert_eq!(sim.faction_count(faction::ROBOT), 1, "factory resumes once slot opens");
        assert_eq!(sim.live.factories[0].materials, 2);

        // 5. Setting cap to 0 means uncapped (bounded only by POOL).
        sim.params.factions.set_cap(faction::ROBOT, 0);
        assert_eq!(sim.params.effective_faction_cap(faction::ROBOT), POOL);
        assert_eq!(sim.spawn_robots(x, y, 3), 3, "cap=0 allows spawning freely");
    }
}
