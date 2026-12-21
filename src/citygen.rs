//! Procedural city generator.
//!
//! 1. Lay the road lattice (every 16 tiles, shared globally so highways line up).
//! 2. Plan lots: landmarks first (2×2 / 2×1 superblocks merge away the roads between
//!    them, never across a highway avenue), then fill the rest by zone: downtown core,
//!    mixed mid-ring, residential outskirts, and one industrial side.
//! 3. Generate each building: shell, doors, BSP-partitioned rooms with doorways, and
//!    furniture patterns kept clear of every doorway so interiors stay connected.

use crate::buildings::{Door, Kind};
use crate::rng::Rng;
use crate::world::{tile, World, BLOCK};

#[derive(Clone, Copy, Debug)]
struct Rect {
    x: i32,
    y: i32,
    w: i32,
    h: i32,
}

impl Rect {
    fn inner(self) -> Rect { Rect { x: self.x + 1, y: self.y + 1, w: self.w - 2, h: self.h - 2 } }
    fn contains(self, x: i32, y: i32) -> bool { x >= self.x && y >= self.y && x < self.x + self.w && y < self.y + self.h }
}

/// Per-building scratch: its floor tile, doorway tiles to keep clear, exterior doors.
struct B {
    floor: u8,
    gaps: Vec<(i32, i32)>,
    doors: Vec<Door>,
}

type Lot = (i32, i32, i32, i32, Kind);

fn pick(r: f32, table: &[(Kind, f32)]) -> Kind {
    let mut acc = 0.0;
    for &(k, w) in table {
        acc += w;
        if r < acc { return k; }
    }
    table[table.len() - 1].0
}

fn plan_lots(nb: i32, protect: &[(bool, i32)], metro: bool, rng: &mut Rng) -> Vec<Lot> {
    let mut used = vec![false; (nb * nb) as usize];
    let mut lots = Vec::new();
    let c = nb as f32 * 0.5;
    let zone = |bx: i32, by: i32, bw: i32, bh: i32| {
        (bx as f32 + bw as f32 * 0.5 - c).abs().max((by as f32 + bh as f32 * 0.5 - c).abs()) / c
    };
    let scale = (nb as f32 / 24.0).powi(2);
    // (kind, blocks w, blocks h, zone min, zone max, count at a 24-block city)
    let landmarks: [(Kind, i32, i32, f32, f32, f32); 10] = [
        (Kind::Police, 2, 2, 0.0, 0.45, if metro { 1.2 } else { 1.0 }),
        (Kind::Hospital, 2, 2, 0.05, 0.55, 1.0),
        (Kind::Mall, 2, 2, 0.0, 0.4, 0.8),
        (Kind::School, 2, 1, 0.25, 0.85, 1.6),
        (Kind::Supermarket, 2, 1, 0.25, 0.9, 1.6),
        (Kind::Park, 2, 2, 0.3, 0.9, 1.6),
        (Kind::Warehouse, 2, 2, 0.7, 1.0, 1.4),
        (Kind::FireStation, 1, 1, 0.15, 0.8, 1.6),
        (Kind::Church, 1, 1, 0.15, 0.9, 2.2),
        (Kind::GasStation, 1, 1, 0.4, 1.0, 2.6),
    ];
    for (kind, bw0, bh0, rmin, rmax, base) in landmarks {
        let n = ((base * scale).round() as i32).max(1);
        for _ in 0..n {
            let (bw, bh) = if bw0 != bh0 && rng.f32() < 0.5 { (bh0, bw0) } else { (bw0, bh0) };
            for _try in 0..300 {
                let bx = rng.below((nb - bw + 1) as u32) as i32;
                let by = rng.below((nb - bh + 1) as u32) as i32;
                let z = zone(bx, by, bw, bh);
                if z < rmin || z > rmax { continue; }
                if bw == 2 && protect.contains(&(false, bx + 1)) { continue; }
                if bh == 2 && protect.contains(&(true, by + 1)) { continue; }
                if (0..bw).any(|dx| (0..bh).any(|dy| used[((by + dy) * nb + bx + dx) as usize])) { continue; }
                for dy in 0..bh {
                    for dx in 0..bw { used[((by + dy) * nb + bx + dx) as usize] = true; }
                }
                lots.push((bx, by, bw, bh, kind));
                break;
            }
        }
    }
    let side = rng.below(4);
    for by in 0..nb {
        for bx in 0..nb {
            if used[(by * nb + bx) as usize] { continue; }
            let z = zone(bx, by, 1, 1);
            let industrial = z > 0.55
                && match side { 0 => by < nb / 4, 1 => bx >= nb * 3 / 4, 2 => by >= nb * 3 / 4, _ => bx < nb / 4 };
            let r = rng.f32();
            let kind = if industrial {
                pick(r, &[(Kind::Warehouse, 0.55), (Kind::Parking, 0.2), (Kind::House, 0.15), (Kind::GasStation, 0.1)])
            } else if z < 0.3 {
                pick(r, &[(Kind::Office, 0.42), (Kind::Apartment, 0.25), (Kind::Shop, 0.2), (Kind::Plaza, 0.06), (Kind::Parking, 0.07)])
            } else if z < 0.65 {
                pick(r, &[(Kind::Apartment, 0.3), (Kind::Shop, 0.22), (Kind::House, 0.28), (Kind::Parking, 0.07), (Kind::Park, 0.08), (Kind::Plaza, 0.05)])
            } else {
                pick(r, &[(Kind::House, 0.78), (Kind::Park, 0.1), (Kind::Shop, 0.06), (Kind::Parking, 0.06)])
            };
            lots.push((bx, by, 1, 1, kind));
        }
    }
    lots
}

impl World {
    pub(crate) fn build_city(&mut self, ci: usize, protect: &[(bool, i32)], rng: &mut Rng) {
        let (ox, oy, s) = { let c = &self.cities[ci]; (c.x, c.y, c.s) };
        let nb = s / BLOCK;
        self.rect(ox, oy, s, s, tile::SIDEWALK);
        for k in 0..=nb {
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
        for (bx, by, bw, bh, kind) in plan_lots(nb, protect, ci == 0, rng) {
            let r = Rect { x: ox + bx * BLOCK + 3, y: oy + by * BLOCK + 3, w: bw * BLOCK - 5, h: bh * BLOCK - 5 };
            if bw > 1 || bh > 1 { self.rect(r.x - 1, r.y - 1, r.w + 2, r.h + 2, tile::SIDEWALK); }
            let doors = self.generate_building(kind, r, rng);
            let id = self.buildings.len() as u16 + 1;
            for ty in r.y..r.y + r.h {
                for tx in r.x..r.x + r.w { self.bld[(ty * self.w + tx) as usize] = id; }
            }
            self.buildings.push(crate::buildings::Building { kind, city: ci, x: r.x, y: r.y, w: r.w, h: r.h, doors });
        }
        // Centre dashes on road segments that survived the merges.
        for k in 1..nb {
            let l = k * BLOCK;
            for t in 0..s {
                let m = t.rem_euclid(BLOCK);
                if m <= 1 || m >= BLOCK - 1 { continue; }
                let road = |w: &World, x: i32, y: i32| w.tile(x, y) == tile::ROAD;
                if road(self, ox + t, oy + l - 1) && road(self, ox + t, oy + l) && road(self, ox + t, oy + l + 1) {
                    self.set(ox + t, oy + l, tile::DASH_H);
                }
                if road(self, ox + l - 1, oy + t) && road(self, ox + l, oy + t) && road(self, ox + l + 1, oy + t) {
                    self.set(ox + l, oy + t, tile::DASH_V);
                }
            }
        }
        // Street barricades across two of three lanes.
        let is_road = |t: u8| matches!(t, tile::ROAD | tile::DASH_H | tile::DASH_V);
        for _ in 0..(nb * nb / 5).max(4) {
            let k = 1 + rng.below((nb - 1) as u32) as i32;
            let j = rng.below(nb as u32) as i32;
            let along = j * BLOCK + 4 + rng.below(8) as i32;
            let off = if rng.f32() < 0.5 { -1 } else { 0 };
            let l = k * BLOCK;
            let (a, b) = if rng.f32() < 0.5 {
                ((ox + along, oy + l + off), (ox + along, oy + l + off + 1))
            } else {
                ((ox + l + off, oy + along), (ox + l + off + 1, oy + along))
            };
            if is_road(self.tile(a.0, a.1)) && is_road(self.tile(b.0, b.1)) {
                self.set(a.0, a.1, tile::BARRICADE);
                self.set(b.0, b.1, tile::BARRICADE);
            }
        }
    }

    fn generate_building(&mut self, kind: Kind, r: Rect, rng: &mut Rng) -> Vec<Door> {
        let mut b = B { floor: tile::FLOOR, gaps: Vec::new(), doors: Vec::new() };
        match kind {
            Kind::House => self.house(r, &mut b, rng),
            Kind::Apartment => self.apartment(r, &mut b, rng),
            Kind::Shop => self.shops(r, &mut b, rng),
            Kind::Office => self.office(r, &mut b, rng),
            Kind::Supermarket => self.supermarket(r, &mut b, rng),
            Kind::Mall => self.mall(r, &mut b, rng),
            Kind::Police => self.police(r, &mut b, rng),
            Kind::Hospital => self.hospital(r, &mut b, rng),
            Kind::School => self.school(r, &mut b, rng),
            Kind::Church => self.church(r, &mut b, rng),
            Kind::FireStation => self.fire_station(r, &mut b, rng),
            Kind::GasStation => self.gas_station(r, &mut b, rng),
            Kind::Warehouse => self.warehouse(r, &mut b, rng),
            Kind::Parking => self.parking(r, rng),
            Kind::Park => self.park(r, rng),
            Kind::Plaza => self.plaza(r, rng),
        }
        b.doors
    }

    // ------------------------------------------------------------------ primitives

    fn shell(&mut self, r: Rect, floor: u8) {
        self.rect(r.x, r.y, r.w, r.h, tile::WALL);
        self.rect(r.x + 1, r.y + 1, r.w - 2, r.h - 2, floor);
    }

    /// Doorway(s) `width` tiles wide (even) on `side` (0 N, 1 E, 2 S, 3 W) of shell `r`,
    /// at fraction `f` along the wall.
    fn door(&mut self, b: &mut B, r: Rect, side: u32, f: f32, width: i32) {
        let along = if side % 2 == 0 { r.w } else { r.h };
        let span = (along - 2 - width).max(0);
        let o = 1 + (span as f32 * f.clamp(0.0, 1.0)).round() as i32;
        let inward = match side { 0 => (0, 1), 1 => (-1, 0), 2 => (0, -1), _ => (1, 0) };
        for k in (0..width).step_by(2) {
            let mut tiles = [(0, 0); 2];
            for (j, t) in tiles.iter_mut().enumerate() {
                let a = o + k + j as i32;
                let (tx, ty) = match side { 0 => (r.x + a, r.y), 1 => (r.x + r.w - 1, r.y + a), 2 => (r.x + a, r.y + r.h - 1), _ => (r.x, r.y + a) };
                self.set(tx, ty, b.floor);
                b.gaps.push((tx, ty));
                *t = (tx, ty);
            }
            b.doors.push(Door { tiles, inward });
        }
    }

    /// `n` doors of width 2 on distinct random sides.
    fn doors(&mut self, b: &mut B, r: Rect, n: u32, rng: &mut Rng) {
        let start = rng.below(4);
        for k in 0..n.min(4) {
            let f = 0.2 + rng.f32() * 0.6;
            self.door(b, r, (start + k * 2 + k / 2) % 4, f, 2);
        }
    }

    /// Recursive binary space partition of a walkable interior rect into rooms. Each split
    /// wall gets a two-tile doorway, so the rooms always stay connected.
    fn bsp(&mut self, r: Rect, min: i32, b: &mut B, rng: &mut Rng, depth: u32, out: &mut Vec<Rect>) {
        let can_v = r.w >= 2 * min + 1;
        let can_h = r.h >= 2 * min + 1;
        if depth > 6 || (!can_v && !can_h) || (depth > 1 && rng.f32() < 0.15) {
            out.push(r);
            return;
        }
        let vertical = if can_v && can_h { r.w >= r.h } else { can_v };
        if vertical {
            let sx = r.x + min + rng.below((r.w - 2 * min) as u32) as i32;
            for y in r.y..r.y + r.h { self.set(sx, y, tile::WALL); }
            let gy = r.y + rng.below((r.h - 1) as u32) as i32;
            for y in gy..gy + 2 { self.set(sx, y, b.floor); b.gaps.push((sx, y)); }
            self.bsp(Rect { x: r.x, y: r.y, w: sx - r.x, h: r.h }, min, b, rng, depth + 1, out);
            self.bsp(Rect { x: sx + 1, y: r.y, w: r.x + r.w - sx - 1, h: r.h }, min, b, rng, depth + 1, out);
        } else {
            let sy = r.y + min + rng.below((r.h - 2 * min) as u32) as i32;
            for x in r.x..r.x + r.w { self.set(x, sy, tile::WALL); }
            let gx = r.x + rng.below((r.w - 1) as u32) as i32;
            for x in gx..gx + 2 { self.set(x, sy, b.floor); b.gaps.push((x, sy)); }
            self.bsp(Rect { x: r.x, y: r.y, w: r.w, h: sy - r.y }, min, b, rng, depth + 1, out);
            self.bsp(Rect { x: r.x, y: sy + 1, w: r.w, h: r.y + r.h - sy - 1 }, min, b, rng, depth + 1, out);
        }
    }

    /// Place furniture on a floor tile unless it is within one tile of a doorway.
    fn clutter(&mut self, b: &B, x: i32, y: i32) {
        if self.tile(x, y) != b.floor { return; }
        if b.gaps.iter().any(|&(gx, gy)| (gx - x).abs() <= 1 && (gy - y).abs() <= 1) { return; }
        self.set(x, y, tile::FURNITURE);
    }

    /// Spaced single pieces (desks, tables, displays): never blocks movement.
    fn desks(&mut self, b: &B, r: Rect, p: f32, rng: &mut Rng) {
        for y in (r.y + 1..r.y + r.h - 1).step_by(2) {
            for x in (r.x + 1..r.x + r.w - 1).step_by(2) {
                if rng.f32() < p { self.clutter(b, x, y); }
            }
        }
    }

    /// Beds (1×2) along the top wall, every third column.
    fn beds(&mut self, b: &B, r: Rect, rng: &mut Rng) {
        if r.h < 4 { return; }
        for x in (r.x + 1..r.x + r.w - 1).step_by(3) {
            if rng.f32() < 0.8 {
                self.clutter(b, x, r.y);
                self.clutter(b, x, r.y + 1);
            }
        }
    }

    /// Shelf rows every third line, with aisles at both ends.
    fn shelves(&mut self, b: &B, r: Rect, horizontal: bool) {
        if horizontal {
            for y in (r.y + 1..r.y + r.h - 1).step_by(3) {
                for x in r.x + 1..r.x + r.w - 1 { self.clutter(b, x, y); }
            }
        } else {
            for x in (r.x + 1..r.x + r.w - 1).step_by(3) {
                for y in r.y + 1..r.y + r.h - 1 { self.clutter(b, x, y); }
            }
        }
    }

    // ------------------------------------------------------------------ building kinds

    fn house(&mut self, r: Rect, b: &mut B, rng: &mut Rng) {
        self.rect(r.x, r.y, r.w, r.h, tile::PARK); // yard
        let homes = if rng.f32() < 0.45 {
            vec![(Rect { x: r.x, y: r.y, w: r.w, h: 5 }, 0), (Rect { x: r.x, y: r.y + 6, w: r.w, h: 5 }, 2)]
        } else {
            vec![(Rect { x: r.x + 1, y: r.y + 1, w: r.w - 2, h: r.h - 2 }, rng.below(4))]
        };
        for (h, side) in homes {
            self.shell(h, tile::FLOOR);
            self.door(b, h, side, rng.f32(), 2);
            let mut rooms = Vec::new();
            self.bsp(h.inner(), 3, b, rng, 0, &mut rooms);
            for room in rooms {
                if rng.f32() < 0.5 { self.beds(b, room, rng); } else { self.desks(b, room, 0.4, rng); }
            }
        }
    }

    fn apartment(&mut self, r: Rect, b: &mut B, rng: &mut Rng) {
        self.shell(r, tile::FLOOR);
        self.doors(b, r, 2, rng);
        let mut rooms = Vec::new();
        self.bsp(r.inner(), 3, b, rng, 0, &mut rooms);
        for room in rooms {
            if rng.f32() < 0.6 { self.beds(b, room, rng); } else { self.desks(b, room, 0.3, rng); }
        }
    }

    fn shops(&mut self, r: Rect, b: &mut B, rng: &mut Rng) {
        let half = r.w / 2 + 1;
        for s in [Rect { x: r.x, y: r.y, w: half, h: r.h }, Rect { x: r.x + half - 1, y: r.y, w: r.w - half + 1, h: r.h }] {
            self.shell(s, tile::FLOOR);
            self.door(b, s, if rng.f32() < 0.5 { 0 } else { 2 }, 0.5, 2);
            self.shelves(b, s.inner(), true);
        }
    }

    fn office(&mut self, r: Rect, b: &mut B, rng: &mut Rng) {
        b.floor = tile::FLOOR_CIVIC;
        self.shell(r, b.floor);
        self.doors(b, r, 2, rng);
        let mut rooms = Vec::new();
        self.bsp(r.inner(), 4, b, rng, 0, &mut rooms);
        for room in rooms { self.desks(b, room, 0.75, rng); }
    }

    fn supermarket(&mut self, r: Rect, b: &mut B, rng: &mut Rng) {
        self.shell(r, tile::FLOOR);
        let long_side = if r.w >= r.h { 2 } else { 1 };
        self.door(b, r, long_side, 0.25, 2);
        self.door(b, r, long_side, 0.75, 2);
        self.door(b, r, (long_side + 2) % 4, rng.f32(), 2);
        let i = r.inner();
        if r.w >= r.h {
            self.shelves(b, Rect { x: i.x + 2, y: i.y, w: i.w - 4, h: i.h - 2 }, true);
        } else {
            self.shelves(b, Rect { x: i.x, y: i.y + 2, w: i.w - 2, h: i.h - 4 }, false);
        }
    }

    fn mall(&mut self, r: Rect, b: &mut B, rng: &mut Rng) {
        b.floor = tile::FLOOR_CIVIC;
        self.shell(r, b.floor);
        for side in 0..4 { self.door(b, r, side, 0.5, 2); }
        self.door(b, r, rng.below(4), 0.15, 2);
        let mut rooms = Vec::new();
        self.bsp(r.inner(), 5, b, rng, 0, &mut rooms);
        let atrium = Rect { x: r.x + 8, y: r.y + 8, w: r.w - 16, h: r.h - 16 };
        self.rect(atrium.x, atrium.y, atrium.w, atrium.h, b.floor);
        for room in rooms {
            if atrium.contains(room.x + room.w / 2, room.y + room.h / 2) { continue; }
            self.desks(b, room, 0.6, rng);
        }
        for (dx, dy) in [(2, 2), (atrium.w - 3, 2), (2, atrium.h - 3), (atrium.w - 3, atrium.h - 3)] {
            self.clutter(b, atrium.x + dx, atrium.y + dy);
        }
    }

    fn police(&mut self, r: Rect, b: &mut B, rng: &mut Rng) {
        b.floor = tile::FLOOR_CIVIC;
        self.shell(r, b.floor);
        let front = rng.below(4);
        self.door(b, r, front, 0.5, 4);
        self.door(b, r, (front + 2) % 4, rng.f32(), 2);
        let mut rooms = Vec::new();
        self.bsp(r.inner(), 4, b, rng, 0, &mut rooms);
        for room in rooms { self.desks(b, room, 0.6, rng); }
    }

    fn hospital(&mut self, r: Rect, b: &mut B, rng: &mut Rng) {
        b.floor = tile::FLOOR_CIVIC;
        self.shell(r, b.floor);
        let front = rng.below(4);
        self.door(b, r, front, 0.5, 2);
        self.door(b, r, (front + 1) % 4, 0.5, 2);
        self.door(b, r, (front + 2) % 4, 0.5, 2);
        self.door(b, r, (front + 3) % 4, 0.5, 2);
        // Corridor cross, three tiles wide, walled on both sides.
        let (cx, cy) = (r.x + r.w / 2, r.y + r.h / 2);
        for x in r.x + 1..r.x + r.w - 1 {
            self.set(x, cy - 2, tile::WALL);
            self.set(x, cy + 2, tile::WALL);
        }
        for y in r.y + 1..r.y + r.h - 1 {
            self.set(cx - 2, y, tile::WALL);
            self.set(cx + 2, y, tile::WALL);
        }
        self.rect(r.x + 1, cy - 1, r.w - 2, 3, b.floor);
        self.rect(cx - 1, r.y + 1, 3, r.h - 2, b.floor);
        for x in r.x + 1..r.x + r.w - 1 { b.gaps.push((x, cy - 1)); b.gaps.push((x, cy + 1)); }
        for y in r.y + 1..r.y + r.h - 1 { b.gaps.push((cx - 1, y)); b.gaps.push((cx + 1, y)); }
        // Ward doorways off the corridors, every five tiles.
        for x in (r.x + 4..r.x + r.w - 3).step_by(7) {
            if (x - cx).abs() <= 3 { continue; }
            for (y, d) in [(cy - 2, -1), (cy + 2, 1)] {
                for k in 0..2 { self.set(x + k, y, b.floor); b.gaps.push((x + k, y)); b.gaps.push((x + k, y + d)); }
            }
        }
        for y in (r.y + 4..r.y + r.h - 3).step_by(7) {
            if (y - cy).abs() <= 3 { continue; }
            for (x, d) in [(cx - 2, -1), (cx + 2, 1)] {
                for k in 0..2 { self.set(x, y + k, b.floor); b.gaps.push((x, y + k)); b.gaps.push((x + d, y + k)); }
            }
        }
        // Wards: BSP each quadrant, beds against the walls.
        let quads = [
            Rect { x: r.x + 1, y: r.y + 1, w: cx - 2 - r.x - 1, h: cy - 2 - r.y - 1 },
            Rect { x: cx + 3, y: r.y + 1, w: r.x + r.w - 1 - cx - 3, h: cy - 2 - r.y - 1 },
            Rect { x: r.x + 1, y: cy + 3, w: cx - 2 - r.x - 1, h: r.y + r.h - 1 - cy - 3 },
            Rect { x: cx + 3, y: cy + 3, w: r.x + r.w - 1 - cx - 3, h: r.y + r.h - 1 - cy - 3 },
        ];
        for q in quads {
            if q.w < 3 || q.h < 3 { continue; }
            let mut rooms = Vec::new();
            self.bsp(q, 5, b, rng, 2, &mut rooms);
            for room in rooms {
                self.beds(b, room, rng);
                if room.h >= 7 { self.beds(b, Rect { x: room.x, y: room.y + room.h - 2, w: room.w, h: 4 }, rng); }
            }
        }
    }

    fn school(&mut self, r: Rect, b: &mut B, rng: &mut Rng) {
        self.shell(r, tile::FLOOR);
        self.doors(b, r, 3, rng);
        let i = r.inner();
        // Gym: the first third along the long axis, open floor behind a wall with two doorways.
        let (gym_wall, rest) = if r.w >= r.h {
            let gx = i.x + i.w / 3;
            for y in i.y..i.y + i.h { self.set(gx, y, tile::WALL); }
            for y in [i.y + 1, i.y + i.h - 3] { for d in 0..2 { self.set(gx, y + d, b.floor); b.gaps.push((gx, y + d)); } }
            (gx, Rect { x: gx + 1, y: i.y, w: i.x + i.w - gx - 1, h: i.h })
        } else {
            let gy = i.y + i.h / 3;
            for x in i.x..i.x + i.w { self.set(x, gy, tile::WALL); }
            for x in [i.x + 1, i.x + i.w - 3] { for d in 0..2 { self.set(x + d, gy, b.floor); b.gaps.push((x + d, gy)); } }
            (gy, Rect { x: i.x, y: gy + 1, w: i.w, h: i.y + i.h - gy - 1 })
        };
        let _ = gym_wall;
        let mut rooms = Vec::new();
        self.bsp(rest, 4, b, rng, 0, &mut rooms);
        for room in rooms { self.desks(b, room, 0.9, rng); }
    }

    fn church(&mut self, r: Rect, b: &mut B, rng: &mut Rng) {
        self.shell(r, tile::FLOOR);
        let _ = rng;
        self.door(b, r, 2, 0.5, 2);
        self.door(b, r, 1, 0.2, 2);
        let i = r.inner();
        let mid = i.x + i.w / 2;
        for y in (i.y + 3..i.y + i.h - 2).step_by(2) {
            for x in i.x + 1..i.x + i.w - 1 {
                if (x - mid).abs() > 0 { self.clutter(b, x, y); }
            }
        }
        for x in mid - 1..=mid + 1 { self.clutter(b, x, i.y); } // altar
    }

    fn fire_station(&mut self, r: Rect, b: &mut B, rng: &mut Rng) {
        b.floor = tile::FLOOR_CIVIC;
        self.shell(r, b.floor);
        let garage = rng.below(4);
        self.door(b, r, garage, 0.3, 4);
        self.door(b, r, (garage + 2) % 4, 0.5, 2);
        // A truck parked behind the first half of the garage doorway.
        let d = b.doors[0].clone();
        let (ix, iy) = d.inward;
        for depth in 2..6 {
            for &(tx, ty) in &d.tiles {
                self.clutter(b, tx + ix * depth, ty + iy * depth);
            }
        }
        let mut rooms = Vec::new();
        let back = match garage {
            0 => Rect { x: r.x + 1, y: r.y + 7, w: r.w - 2, h: r.h - 8 },
            2 => Rect { x: r.x + 1, y: r.y + 1, w: r.w - 2, h: r.h - 8 },
            1 => Rect { x: r.x + 1, y: r.y + 1, w: r.w - 8, h: r.h - 2 },
            _ => Rect { x: r.x + 7, y: r.y + 1, w: r.w - 8, h: r.h - 2 },
        };
        if back.w >= 3 && back.h >= 3 {
            self.bsp(back, 3, b, rng, 2, &mut rooms);
            for room in rooms { self.desks(b, room, 0.4, rng); }
        }
    }

    fn gas_station(&mut self, r: Rect, b: &mut B, rng: &mut Rng) {
        self.rect(r.x, r.y, r.w, r.h, tile::PARKING);
        let corner = rng.below(4);
        let store = Rect {
            x: if corner % 2 == 0 { r.x } else { r.x + r.w - 6 },
            y: if corner < 2 { r.y } else { r.y + r.h - 6 },
            w: 6,
            h: 6,
        };
        self.shell(store, tile::FLOOR);
        self.door(b, store, if corner < 2 { 2 } else { 0 }, 0.5, 2);
        self.shelves(b, store.inner(), true);
        let keep_clear = Rect { x: store.x - 1, y: store.y - 1, w: 8, h: 8 };
        for y in (r.y + 2..r.y + r.h - 1).step_by(3) {
            for x in (r.x + 2..r.x + r.w - 1).step_by(3) {
                if !keep_clear.contains(x, y) {
                    self.set(x, y, tile::FURNITURE); // pumps
                }
            }
        }
    }

    fn warehouse(&mut self, r: Rect, b: &mut B, rng: &mut Rng) {
        self.shell(r, tile::FLOOR);
        let s = rng.below(4);
        self.door(b, r, s, 0.3, 4);
        self.door(b, r, (s + 2) % 4, 0.6, 2);
        let i = r.inner();
        for y in (i.y + 2..i.y + i.h - 2).step_by(4) {
            for x in (i.x + 2..i.x + i.w - 2).step_by(4) {
                if rng.f32() < 0.75 {
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] { self.clutter(b, x + dx, y + dy); }
                }
            }
        }
    }

    fn parking(&mut self, r: Rect, rng: &mut Rng) {
        self.rect(r.x, r.y, r.w, r.h, tile::PARKING);
        for x in (r.x..r.x + r.w).step_by(2) {
            for y0 in [r.y + 1, r.y + r.h - 3] {
                if rng.f32() < 0.6 {
                    self.set(x, y0, tile::FURNITURE);
                    self.set(x, y0 + 1, tile::FURNITURE);
                }
            }
        }
    }

    fn park(&mut self, r: Rect, rng: &mut Rng) {
        self.rect(r.x, r.y, r.w, r.h, tile::PARK);
        let (py, px) = (r.y + r.h / 2, r.x + r.w / 2);
        for x in r.x..r.x + r.w { self.set(x, py, tile::SIDEWALK); }
        for y in r.y..r.y + r.h { self.set(px, y, tile::SIDEWALK); }
        for y in r.y..r.y + r.h {
            for x in r.x..r.x + r.w {
                if self.tile(x, y) != tile::PARK || rng.f32() > 0.16 { continue; }
                let crowded = (-1..=1).any(|dy| (-1..=1).any(|dx| self.tile(x + dx, y + dy) == tile::TREE));
                if !crowded { self.set(x, y, tile::TREE); }
            }
        }
    }

    fn plaza(&mut self, r: Rect, rng: &mut Rng) {
        self.rect(r.x, r.y, r.w, r.h, tile::SIDEWALK);
        let (cx, cy) = (r.x + r.w / 2 - 1, r.y + r.h / 2 - 1);
        self.rect(cx, cy, 3, 3, tile::WALL); // fountain
        for (dx, dy) in [(1, 1), (r.w - 2, 1), (1, r.h - 2), (r.w - 2, r.h - 2)] {
            if rng.f32() < 0.8 { self.set(r.x + dx, r.y + dy, tile::FURNITURE); } // benches
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::buildings::Kind;
    use crate::flow::{FlowField, UNREACHED};
    use crate::world::{walkable, World};

    #[test]
    fn every_city_has_landmarks_and_stays_connected() {
        let w = World::generate(1);
        for (ci, c) in w.cities.iter().enumerate() {
            let count = |k: Kind| w.buildings.iter().filter(|b| b.city == ci && b.kind == k).count();
            for k in [Kind::Police, Kind::Hospital, Kind::School, Kind::Church, Kind::FireStation] {
                assert!(count(k) >= 1, "{} has no {}", c.name, k.name());
            }
            for b in w.buildings.iter().filter(|b| b.city == ci && !matches!(b.kind, Kind::Park | Kind::Parking | Kind::Plaza)) {
                assert!(!b.doors.is_empty(), "{} {:?} has no door", c.name, b.kind);
            }
            // Flood fill from the first gate: nearly every walkable tile must be reachable.
            let s = c.s as usize;
            let mut walk = vec![0u8; s * s];
            for ly in 0..s {
                for lx in 0..s { walk[ly * s + lx] = walkable(w.tile(c.x + lx as i32, c.y + ly as i32)) as u8; }
            }
            let g = c.gates[0].tiles[1];
            let mut f = FlowField::new(s, s);
            f.build(&walk, [((g.1 - c.y) as usize * s + (g.0 - c.x) as usize) as u32], UNREACHED - 1, false);
            let total = walk.iter().filter(|&&v| v != 0).count();
            let share = f.reached as f32 / total as f32;
            assert!(share > 0.985, "{}: only {:.1}% of walkable tiles reachable", c.name, share * 100.0);
        }
    }
}
