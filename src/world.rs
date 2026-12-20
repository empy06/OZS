//! Tile world: several walled-grid cities joined by highways.
//!
//! 1 world unit = 1 sprite pixel. 1 tile = 4×4 units (one sprite). Districts are 64×64 tiles.
//! All city road lines sit on a shared global lattice (48 + 16k) so highways meet roads cleanly.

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
}

/// Walkable for an agent *inside* a city (land and highways are outside every city rect).
#[inline]
pub fn walkable(t: u8) -> bool {
    !matches!(t, tile::LAND | tile::WALL | tile::BARRICADE | tile::HIGHWAY_H | tile::HIGHWAY_V)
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
    pub cities: Vec<City>,
    pub edges: Vec<Edge>,
}

impl World {
    #[inline]
    pub fn tile(&self, tx: i32, ty: i32) -> u8 {
        if tx < 0 || ty < 0 || tx >= self.w || ty >= self.h { tile::LAND } else { self.tiles[(ty * self.w + tx) as usize] }
    }
    fn set(&mut self, tx: i32, ty: i32, t: u8) {
        if tx >= 0 && ty >= 0 && tx < self.w && ty < self.h { self.tiles[(ty * self.w + tx) as usize] = t; }
    }
    fn rect(&mut self, x: i32, y: i32, w: i32, h: i32, t: u8) {
        for ty in y..y + h { for tx in x..x + w { self.set(tx, ty, t); } }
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
        let mut w = World { w: 1136, h: 1136, tiles: vec![tile::LAND; 1136 * 1136], cities: Vec::new(), edges: Vec::new() };
        let mut rng = Rng::new(seed);
        for (name, x, y, s, pop) in specs {
            w.cities.push(City { name, x, y, s, pop, gates: Vec::new() });
            w.build_city(x, y, s, &mut rng);
        }
        // (a, b, horizontal?, global road line)
        let links = [(0usize, 1usize, true, 304), (0, 2, false, 304), (1, 3, false, 944), (2, 3, true, 944)];
        for (a, b, horiz, l) in links {
            w.build_highway(a, b, horiz, l);
        }
        w
    }

    fn build_city(&mut self, ox: i32, oy: i32, s: i32, rng: &mut Rng) {
        self.rect(ox, oy, s, s, tile::SIDEWALK);
        let lines = s / BLOCK;
        // Roads: 3 tiles wide centred on each lattice line, clipped to the city.
        for k in 0..=lines {
            let l = k * BLOCK;
            for d in -1..=1 {
                let r = l + d;
                if r < 0 || r >= s { continue; }
                for t in 0..s {
                    self.set(ox + t, oy + r, tile::ROAD);
                    self.set(ox + r, oy + t, tile::ROAD);
                }
            }
        }
        // Centre dashes on interior roads, skipping intersections.
        for k in 1..lines {
            let l = k * BLOCK;
            for t in 0..s {
                let m = t.rem_euclid(BLOCK);
                if m <= 1 || m >= BLOCK - 1 { continue; }
                self.set(ox + t, oy + l, tile::DASH_H);
                self.set(ox + l, oy + t, tile::DASH_V);
            }
        }
        // Lots: 11×11 inside each block (sidewalk ring already in place).
        for by in 0..lines {
            for bx in 0..lines {
                let lx = ox + bx * BLOCK + 3;
                let ly = oy + by * BLOCK + 3;
                if rng.f32() < 0.18 {
                    for _ in 0..3 {
                        let px = lx + 1 + rng.below(9) as i32;
                        let py = ly + 1 + rng.below(9) as i32;
                        self.set(px, py, tile::BARRICADE);
                    }
                } else {
                    self.build_house(lx, ly, rng);
                }
            }
        }
        // Barricades across lanes.
        let count = (lines * lines / 5).max(4);
        for _ in 0..count {
            let k = 1 + rng.below((lines - 1) as u32) as i32;
            let j = rng.below(lines as u32) as i32;
            let along = j * BLOCK + 4 + rng.below(8) as i32;
            let off = if rng.f32() < 0.5 { -1 } else { 0 };
            let l = k * BLOCK;
            if rng.f32() < 0.5 {
                self.set(ox + along, oy + l + off, tile::BARRICADE);
                self.set(ox + along, oy + l + off + 1, tile::BARRICADE);
            } else {
                self.set(ox + l + off, oy + along, tile::BARRICADE);
                self.set(ox + l + off + 1, oy + along, tile::BARRICADE);
            }
        }
    }

    fn build_house(&mut self, x: i32, y: i32, rng: &mut Rng) {
        let s = 11;
        self.rect(x, y, s, s, tile::WALL);
        self.rect(x + 1, y + 1, s - 2, s - 2, tile::FLOOR);
        let doors = 1 + rng.below(2);
        let mut side = rng.below(4);
        for _ in 0..doors {
            let o = 3 + rng.below(5) as i32;
            match side {
                0 => self.rect(x + o, y, 2, 1, tile::FLOOR),
                1 => self.rect(x + s - 1, y + o, 1, 2, tile::FLOOR),
                2 => self.rect(x + o, y + s - 1, 2, 1, tile::FLOOR),
                _ => self.rect(x, y + o, 1, 2, tile::FLOOR),
            }
            side = (side + 2) % 4;
        }
        if rng.f32() < 0.5 {
            let py = y + 5;
            if rng.f32() < 0.5 { self.rect(x + 1, py, 5, 1, tile::WALL); } else { self.rect(x + 5, py, 5, 1, tile::WALL); }
        }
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
