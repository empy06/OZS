//! Tile world: several walled-grid cities joined by highways.
//!
//! 1 world unit = 1 sprite pixel. 1 tile = 4×4 units (one sprite). Districts are 64×64 tiles.
//! All city road lines sit on a shared global lattice (48 + 16k) so highways meet roads cleanly.

use crate::buildings::Building;
pub use crate::citygen::SprawlConfig;
use crate::rng::Rng;

pub const TILE: f32 = 4.0;
pub const BLOCK: i32 = 16;
pub const DISTRICT: i32 = 64;

pub mod tile {
    pub const LAND: u8 = 0;
    pub const ROAD: u8 = 1;
    pub const DASH_H: u8 = 2;
    pub const DASH_V: u8 = 3;
    pub const SIDEWALK: u8 = 4;
    pub const FLOOR: u8 = 5;
    pub const WALL: u8 = 6;
    pub const BARRICADE: u8 = 7;
    pub const HIGHWAY_H: u8 = 8;
    pub const HIGHWAY_V: u8 = 9;
    pub const GATE: u8 = 10;
    /// Tiled floor of civic / commercial buildings (police, hospital, offices, mall).
    pub const FLOOR_CIVIC: u8 = 11;
    pub const PARK: u8 = 12;
    pub const TREE: u8 = 13;
    /// Shelves, beds, desks, pews, crates, cars: solid clutter.
    pub const FURNITURE: u8 = 14;
    pub const PARKING: u8 = 15;
    /// A door barricaded by holdout survivors. Solid until broken.
    pub const FORT: u8 = 16;
    /// Scenery/building tile stripped by Robots (walkable rubble).
    pub const HARVESTED: u8 = 17;
    /// Alien Hive / egg site (walkable).
    pub const HIVE: u8 = 18;
    /// Robot Factory (walkable).
    pub const FACTORY: u8 = 19;
    /// Cult Shrine (walkable).
    pub const SHRINE: u8 = 20;
    /// Army Outpost / motor-pool pad (walkable).
    pub const OUTPOST: u8 = 21;
    /// Sewer manhole / crack anchor for Tentacles (walkable, protected).
    pub const SEWER: u8 = 22;
    /// Mycelium fungal carpet (walkable, destructible; slows & panics visitors).
    pub const MYCELIUM: u8 = 23;
    /// Active fire hazard (walkable; damages non-Hazmat agents, extinguishable).
    pub const FIRE: u8 = 24;
    /// Temporary Hazmat quarantine barrier (solid, destructible; triggers flow-field updates).
    pub const QUARANTINE: u8 = 25;
    /// Scavenger safehouse stash (walkable, destructible).
    pub const SAFEHOUSE: u8 = 26;
    /// Temporary invisible-wall flow-field blocker placed by Mimes (solid, destructible).
    pub const MIME_BOX: u8 = 27;
}

/// Per-tile property bitflags for destructibility, harvesting, road surface,
/// protection (highways/gates), and faction structures.
pub mod tile_flag {
    pub const DESTRUCTIBLE: u8 = 1 << 0;
    pub const HARVESTABLE: u8 = 1 << 1;
    pub const ROAD: u8 = 1 << 2;
    pub const PROTECTED: u8 = 1 << 3;
    pub const STRUCTURE: u8 = 1 << 4;
}

#[inline]
pub const fn default_tile_flags(t: u8) -> u8 {
    match t {
        tile::WALL | tile::TREE | tile::FURNITURE | tile::BARRICADE | tile::FORT => {
            tile_flag::DESTRUCTIBLE | tile_flag::HARVESTABLE
        }
        tile::ROAD | tile::DASH_H | tile::DASH_V | tile::HIGHWAY_H | tile::HIGHWAY_V | tile::PARKING => {
            tile_flag::ROAD
        }
        tile::OUTPOST => tile_flag::ROAD | tile_flag::DESTRUCTIBLE | tile_flag::STRUCTURE,
        tile::HIVE | tile::FACTORY | tile::SHRINE => tile_flag::DESTRUCTIBLE | tile_flag::STRUCTURE,
        tile::GATE => tile_flag::ROAD | tile_flag::PROTECTED,
        tile::SEWER => tile_flag::ROAD | tile_flag::PROTECTED,
        tile::MYCELIUM => tile_flag::DESTRUCTIBLE,
        tile::FIRE => tile_flag::DESTRUCTIBLE,
        tile::QUARANTINE => tile_flag::DESTRUCTIBLE | tile_flag::STRUCTURE,
        tile::SAFEHOUSE => tile_flag::DESTRUCTIBLE | tile_flag::STRUCTURE,
        tile::MIME_BOX => tile_flag::DESTRUCTIBLE | tile_flag::STRUCTURE,
        _ => 0,
    }
}

/// Walkable for an agent *inside* a city (land and highways are outside every city rect).
#[inline]
pub fn walkable(t: u8) -> bool {
    !matches!(
        t,
        tile::LAND | tile::WALL | tile::BARRICADE | tile::HIGHWAY_H | tile::HIGHWAY_V | tile::TREE | tile::FURNITURE | tile::FORT | tile::QUARANTINE | tile::MIME_BOX
    )
}

#[derive(Clone, Debug)]
pub struct Gate {
    pub edge: usize,
    /// The three in-city tiles where the highway meets the perimeter road (world tile coords).
    pub tiles: [(i32, i32); 3],
    pub center: (f32, f32), // world units
    pub district: usize,
}

#[derive(Clone, Debug)]
pub struct City {
    pub name: &'static str,
    pub x: i32,
    pub y: i32,
    pub s: i32,
    pub pop: u32,
    pub gates: Vec<Gate>,
}

impl City {
    pub fn dn(&self) -> usize { (self.s / DISTRICT) as usize }
    pub fn districts(&self) -> usize { self.dn() * self.dn() }
    pub fn contains_tile(&self, tx: i32, ty: i32) -> bool {
        tx >= self.x && ty >= self.y && tx < self.x + self.s && ty < self.y + self.s
    }
    pub fn contains_unit(&self, ux: f32, uy: f32) -> bool {
        self.contains_tile((ux / TILE).floor() as i32, (uy / TILE).floor() as i32)
    }
    pub fn district_of_tile(&self, tx: i32, ty: i32) -> usize {
        let dn = self.dn() as i32;
        let dx = ((tx - self.x) / DISTRICT).clamp(0, dn - 1);
        let dy = ((ty - self.y) / DISTRICT).clamp(0, dn - 1);
        (dy * dn + dx) as usize
    }
    pub fn center_units(&self) -> (f32, f32) {
        ((self.x as f32 + self.s as f32 * 0.5) * TILE, (self.y as f32 + self.s as f32 * 0.5) * TILE)
    }
}

/// Highway edge of the macro graph.
#[derive(Clone, Debug)]
pub struct Edge {
    pub a: usize,
    pub b: usize,
    pub from: (f32, f32), // gate centre in a (units)
    pub to: (f32, f32),   // gate centre in b (units)
    pub length_units: f32,
}

pub struct World {
    pub w: i32,
    pub h: i32,
    pub tiles: Vec<u8>,
    pub tile_flags: Vec<u8>,
    pub cities: Vec<City>,
    pub edges: Vec<Edge>,
    pub buildings: Vec<Building>,
    /// Building index + 1 per tile (0 = street / none).
    pub bld: Vec<u16>,
}

impl World {
    #[inline]
    pub fn tile(&self, tx: i32, ty: i32) -> u8 {
        if tx < 0 || ty < 0 || tx >= self.w || ty >= self.h { tile::LAND } else { self.tiles[(ty * self.w + tx) as usize] }
    }
    #[inline]
    pub fn tile_flag(&self, tx: i32, ty: i32) -> u8 {
        if tx < 0 || ty < 0 || tx >= self.w || ty >= self.h { 0 } else { self.tile_flags[(ty * self.w + tx) as usize] }
    }
    pub(crate) fn set(&mut self, tx: i32, ty: i32, t: u8) {
        if tx >= 0 && ty >= 0 && tx < self.w && ty < self.h {
            let idx = (ty * self.w + tx) as usize;
            self.tiles[idx] = t;
            self.tile_flags[idx] = (self.tile_flags[idx] & tile_flag::PROTECTED) | default_tile_flags(t);
        }
    }
    pub(crate) fn set_flag(&mut self, tx: i32, ty: i32, flag: u8) {
        if tx >= 0 && ty >= 0 && tx < self.w && ty < self.h {
            let idx = (ty * self.w + tx) as usize;
            self.tile_flags[idx] |= flag;
        }
    }
    pub(crate) fn rect(&mut self, x: i32, y: i32, w: i32, h: i32, t: u8) {
        for ty in y..y + h { for tx in x..x + w { self.set(tx, ty, t); } }
    }
    /// Building at a tile, if any.
    pub fn building_at(&self, tx: i32, ty: i32) -> Option<&Building> {
        if tx < 0 || ty < 0 || tx >= self.w || ty >= self.h { return None; }
        match self.bld[(ty * self.w + tx) as usize] { 0 => None, b => Some(&self.buildings[b as usize - 1]) }
    }

    pub fn city_at_unit(&self, ux: f32, uy: f32) -> Option<usize> {
        self.cities.iter().position(|c| c.contains_unit(ux, uy))
    }
    pub fn units(&self) -> (f32, f32) { (self.w as f32 * TILE, self.h as f32 * TILE) }

    /// Four cities in a ring. Metro is big enough to hold 60k+ live agents.
    pub fn generate(seed: u64) -> World {
        let specs: [(&'static str, i32, i32, i32, u32); 4] = [
            ("METRO", 48, 48, 512, 62_000),
            ("HARBOR", 704, 112, 384, 30_000),
            ("RIDGE", 112, 704, 384, 28_000),
            ("PINE", 768, 768, 320, 20_000),
        ];
        let mut w = World {
            w: 1136,
            h: 1136,
            tiles: vec![tile::LAND; 1136 * 1136],
            tile_flags: vec![0; 1136 * 1136],
            cities: Vec::new(),
            edges: Vec::new(),
            buildings: Vec::new(),
            bld: vec![0; 1136 * 1136],
        };
        let mut rng = Rng::new(seed);
        // (a, b, horizontal?, global road line)
        let links = [(0usize, 1usize, true, 304), (0, 2, false, 304), (1, 3, false, 944), (2, 3, true, 944)];
        for (ci, (name, x, y, s, pop)) in specs.into_iter().enumerate() {
            w.cities.push(City { name, x, y, s, pop, gates: Vec::new() });
            // Keep the avenues that carry a highway intact: (horizontal line?, block line k).
            let protect: Vec<(bool, i32)> = links
                .iter()
                .filter(|l| l.0 == ci || l.1 == ci)
                .map(|&(_, _, h, l)| (h, (l - if h { y } else { x }) / BLOCK))
                .collect();
            w.build_city(ci, &protect, &mut rng);
        }
        for (a, b, horiz, l) in links {
            w.build_highway(a, b, horiz, l);
        }
        w
    }

    fn build_highway(&mut self, a: usize, b: usize, horiz: bool, l: i32) {
        let (ca, cb) = (self.cities[a].clone(), self.cities[b].clone());
        let edge = self.edges.len();
        let (ga, gb);
        if horiz {
            let (x0, x1) = (ca.x + ca.s, cb.x); // a is west of b
            for d in -1..=1 {
                for x in x0..x1 { self.set(x, l + d, tile::HIGHWAY_H); }
            }
            ga = [(x0 - 1, l - 1), (x0 - 1, l), (x0 - 1, l + 1)];
            gb = [(x1, l - 1), (x1, l), (x1, l + 1)];
        } else {
            let (y0, y1) = (ca.y + ca.s, cb.y); // a is north of b
            for d in -1..=1 {
                for y in y0..y1 { self.set(l + d, y, tile::HIGHWAY_V); }
            }
            ga = [(l - 1, y0 - 1), (l, y0 - 1), (l + 1, y0 - 1)];
            gb = [(l - 1, y1), (l, y1), (l + 1, y1)];
        }
        for &(tx, ty) in ga.iter().chain(gb.iter()) { self.set(tx, ty, tile::GATE); }
        let c = |g: &[(i32, i32); 3]| ((g[1].0 as f32 + 0.5) * TILE, (g[1].1 as f32 + 0.5) * TILE);
        let (fa, fb) = (c(&ga), c(&gb));
        self.cities[a].gates.push(Gate { edge, tiles: ga, center: fa, district: ca.district_of_tile(ga[1].0, ga[1].1) });
        self.cities[b].gates.push(Gate { edge, tiles: gb, center: fb, district: cb.district_of_tile(gb[1].0, gb[1].1) });
        let length_units = ((fb.0 - fa.0).powi(2) + (fb.1 - fa.1).powi(2)).sqrt();
        self.edges.push(Edge { a, b, from: fa, to: fb, length_units });
    }

    /// Walkable tile count per district of a city (used as bucket capacity / heat weights).
    pub fn district_walk(&self, ci: usize) -> Vec<f32> {
        let c = &self.cities[ci];
        let mut v = vec![0.0f32; c.districts()];
        for ty in c.y..c.y + c.s {
            for tx in c.x..c.x + c.s {
                if walkable(self.tile(tx, ty)) { v[c.district_of_tile(tx, ty)] += 1.0; }
            }
        }
        v
    }
}
