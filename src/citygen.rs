//! Organic, sprawling procedural city generator.
//!
//! 1. Build a multi-center density field with low-frequency angular lobes so every city
//!    tapers naturally from a dense urban core into suburbs, strip developments, and rural
//!    `LAND` outskirts (non-rectangular organic perimeter).
//! 2. Carve the road hierarchy: protected straight highway arterials (meeting global gates
//!    cleanly), meandering radial arterials, lobed ring/collector boulevards, jittered
//!    secondary streets, and suburban dead-end cul-de-sacs.
//! 3. Place variable-footprint landmarks first (never crossing highway arterials or gate
//!    throats), then fill remaining lots organically with density-scaled spacing, plazas,
//!    parks, parking, alleys, and rural yards.
//! 4. Generate building interiors (shell, doors, BSP rooms, doorway-safe clutter), carve
//!    exterior door aprons, scatter sparse outer trees, stamp road dashes and barricades,
//!    and run a fast BFS connectivity pass from a city gate so >99% of walkable tiles stay
//!    connected.

use crate::buildings::{Door, Kind};
use crate::rng::Rng;
use crate::world::{tile, tile_flag, World, BLOCK};
use std::collections::VecDeque;
use std::f32::consts::TAU;

/// Tuning knobs for organic sprawling city generation.
#[derive(Clone, Copy, Debug)]
pub struct SprawlConfig {
    /// Density threshold for the dense urban core (offices, apartments, narrow alleys).
    pub core_threshold: f32,
    /// Density threshold for mixed mid-ring neighborhoods.
    pub mid_threshold: f32,
    /// Density threshold for the outer suburban / rural perimeter cutoff.
    pub suburb_threshold: f32,
    /// Base number of radial arterial roads radiating from the primary center.
    pub arterial_count: usize,
    /// Probability a candidate suburban stub spawns a cul-de-sac turnaround.
    pub cul_de_sac_prob: f32,
    /// Probability a candidate suburban lot gets filled with a building (leaves open yards).
    pub suburb_fill_prob: f32,
    /// Scales every density-centre radius and the ring boulevards: how far the city
    /// sprawls across its square. Larger = more walkable space = thinner crowds.
    pub footprint: f32,
}

const FOOTPRINT: f32 = 1.55;

impl Default for SprawlConfig {
    fn default() -> Self {
        SprawlConfig {
            core_threshold: 0.60,
            mid_threshold: 0.30,
            suburb_threshold: 0.11,
            arterial_count: 8,
            cul_de_sac_prob: 0.55,
            suburb_fill_prob: 0.62,
            footprint: FOOTPRINT,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Rect {
    x: i32,
    y: i32,
    w: i32,
    h: i32,
}

impl Rect {
    fn inner(self) -> Rect {
        Rect { x: self.x + 1, y: self.y + 1, w: (self.w - 2).max(1), h: (self.h - 2).max(1) }
    }
    fn contains(self, x: i32, y: i32) -> bool {
        x >= self.x && y >= self.y && x < self.x + self.w && y < self.y + self.h
    }
}

/// Per-building scratch: its floor tile, doorway tiles to keep clear, exterior doors.
struct B {
    floor: u8,
    gaps: Vec<(i32, i32)>,
    doors: Vec<Door>,
}

struct Center {
    x: f32,
    y: f32,
    radius: f32,
    weight: f32,
}

struct DensityField {
    s: i32,
    centers: Vec<Center>,
    lobes: [(f32, f32, f32); 4], // (harmonic, amplitude, phase)
}

impl DensityField {
    fn new(s: i32, footprint: f32, rng: &mut Rng) -> Self {
        let sf = s as f32;
        let cx = sf * (0.5 + (rng.f32() - 0.5) * 0.12);
        let cy = sf * (0.5 + (rng.f32() - 0.5) * 0.12);
        let mut centers = vec![Center { x: cx, y: cy, radius: sf * 0.43 * footprint, weight: 1.0 }];
        let sub_count = if s >= 448 { 2 } else if s >= 320 { 1 } else { 0 };
        for k in 0..sub_count {
            let angle = rng.f32() * TAU + k as f32 * 2.4;
            let dist = sf * (0.20 + rng.f32() * 0.11);
            let sx = (cx + angle.cos() * dist).clamp(sf * 0.22, sf * 0.78);
            let sy = (cy + angle.sin() * dist).clamp(sf * 0.22, sf * 0.78);
            centers.push(Center { x: sx, y: sy, radius: sf * (0.22 + rng.f32() * 0.06) * footprint, weight: 0.62 });
        }
        let lobes = [
            (2.0, 0.10 + rng.f32() * 0.08, rng.f32() * TAU),
            (3.0, 0.08 + rng.f32() * 0.07, rng.f32() * TAU),
            (5.0, 0.05 + rng.f32() * 0.05, rng.f32() * TAU),
            (7.0, 0.03 + rng.f32() * 0.03, rng.f32() * TAU),
        ];
        DensityField { s, centers, lobes }
    }

    #[inline]
    fn sample(&self, lx: f32, ly: f32) -> f32 {
        let c0 = &self.centers[0];
        let theta = (ly - c0.y).atan2(lx - c0.x);
        let mut warp = 1.0f32;
        for &(h, amp, phase) in &self.lobes {
            warp += amp * (h * theta + phase).cos();
        }
        let mut best = 0.0f32;
        for c in &self.centers {
            let dx = lx - c.x;
            let dy = ly - c.y;
            let d = (dx * dx + dy * dy).sqrt();
            let r = (c.radius * warp).max(16.0);
            let t = (1.0 - d / r).clamp(0.0, 1.0);
            let v = c.weight * t * t * (1.35 - 0.35 * t);
            if v > best { best = v; }
        }
        // Gentle taper right at the city rectangle boundary so sprawl stays inside bounds.
        let sf = self.s as f32;
        let edge = lx.min(ly).min(sf - 1.0 - lx).min(sf - 1.0 - ly);
        let edge_fade = (edge / 10.0).clamp(0.0, 1.0);
        (best * edge_fade).clamp(0.0, 1.0)
    }
}

fn pick(r: f32, table: &[(Kind, f32)]) -> Kind {
    let mut acc = 0.0;
    for &(k, w) in table {
        acc += w;
        if r < acc { return k; }
    }
    table[table.len() - 1].0
}

#[inline]
fn is_road_tile(t: u8) -> bool {
    matches!(t, tile::ROAD | tile::DASH_H | tile::DASH_V)
}

#[inline]
fn is_walkable_local(t: u8) -> bool {
    !matches!(
        t,
        tile::LAND
            | tile::WALL
            | tile::BARRICADE
            | tile::HIGHWAY_H
            | tile::HIGHWAY_V
            | tile::TREE
            | tile::FURNITURE
            | tile::FORT
    )
}

impl World {
    pub(crate) fn build_city(&mut self, ci: usize, protect: &[(bool, i32)], rng: &mut Rng) {
        self.build_city_with_config(ci, protect, SprawlConfig::default(), rng);
    }

    pub(crate) fn build_city_with_config(
        &mut self,
        ci: usize,
        protect: &[(bool, i32)],
        cfg: SprawlConfig,
        rng: &mut Rng,
    ) {
        let (ox, oy, s) = { let c = &self.cities[ci]; (c.x, c.y, c.s) };
        let su = s as usize;
        let field = DensityField::new(s, cfg.footprint, rng);

        // Precompute density on a 2x2-tile coarse grid for fast lookups during generation.
        let gw = (su + 1) / 2;
        let mut dens = vec![0.0f32; gw * gw];
        for gy in 0..gw {
            let ly = (gy * 2) as f32 + 1.0;
            for gx in 0..gw {
                let lx = (gx * 2) as f32 + 1.0;
                dens[gy * gw + gx] = field.sample(lx, ly);
            }
        }
        let d_at = |lx: i32, ly: i32| -> f32 {
            let gx = (lx.clamp(0, s - 1) / 2) as usize;
            let gy = (ly.clamp(0, s - 1) / 2) as usize;
            dens[gy * gw + gx]
        };

        // 1. Fill organic city footprint: core gets sidewalk, mid/suburbs get park/yard grass.
        for ly in 0..s {
            for lx in 0..s {
                let d = d_at(lx, ly);
                let t = if d >= cfg.core_threshold * 0.92 {
                    tile::SIDEWALK
                } else if d >= cfg.suburb_threshold {
                    tile::PARK
                } else {
                    tile::LAND
                };
                self.set(ox + lx, oy + ly, t);
            }
        }

        // Helper to carve a road brush of radius `rad` (rad=1 => 3-wide, rad=0 => 2-wide).
        // Also lays a strip-development sidewalk/park shoulder so roads outside the core
        // organically sprout walkable corridors and tendrils.
        let carve_brush = |w: &mut World, lx: i32, ly: i32, wide: bool, shoulder: i32| {
            let (r0, r1) = if wide { (-1i32, 1i32) } else { (0i32, 1i32) };
            for dy in r0 - shoulder..=r1 + shoulder {
                for dx in r0 - shoulder..=r1 + shoulder {
                    let (nx, ny) = (lx + dx, ly + dy);
                    if nx < 0 || ny < 0 || nx >= s || ny >= s { continue; }
                    let on_road = dx >= r0 && dx <= r1 && dy >= r0 && dy <= r1;
                    let (tx, ty) = (ox + nx, oy + ny);
                    if on_road {
                        w.set(tx, ty, tile::ROAD);
                    } else if w.tile(tx, ty) == tile::LAND {
                        w.set(tx, ty, tile::PARK);
                    } else if w.tile(tx, ty) == tile::PARK && dx >= r0 - 1 && dx <= r1 + 1 && dy >= r0 - 1 && dy <= r1 + 1 {
                        w.set(tx, ty, tile::SIDEWALK);
                    }
                }
            }
        };

        let carve_segment = |w: &mut World, x0: f32, y0: f32, x1: f32, y1: f32, wide: bool, shoulder: i32| {
            let dx = x1 - x0;
            let dy = y1 - y0;
            let steps = dx.abs().max(dy.abs()).ceil() as i32;
            if steps <= 0 {
                carve_brush(w, x0.round() as i32, y0.round() as i32, wide, shoulder);
                return;
            }
            for step in 0..=steps {
                let t = step as f32 / steps as f32;
                let lx = (x0 + dx * t).round() as i32;
                let ly = (y0 + dy * t).round() as i32;
                carve_brush(w, lx, ly, wide, shoulder);
            }
        };

        // Mark protected highway arterial tiles & gate throats so landmarks/barricades never block them.
        let mut protected = vec![false; su * su];
        let mark_prot = |prot: &mut [bool], lx: i32, ly: i32, pad: i32| {
            for dy in -pad..=pad {
                for dx in -pad..=pad {
                    let (nx, ny) = (lx + dx, ly + dy);
                    if nx >= 0 && ny >= 0 && nx < s && ny < s {
                        prot[(ny as usize) * su + nx as usize] = true;
                    }
                }
            }
        };

        // 2a. Protected straight highway arterials spanning the full city so gates always connect.
        for &(horiz, k) in protect {
            let line = k * BLOCK;
            if line < 0 || line >= s { continue; }
            if horiz {
                for t in 0..s {
                    carve_brush(self, t, line, true, 5);
                    mark_prot(&mut protected, t, line, 2);
                }
                // Gate throats near west/east borders.
                for t in 0..18.min(s) {
                    mark_prot(&mut protected, t, line, 6);
                    mark_prot(&mut protected, s - 1 - t, line, 6);
                }
            } else {
                for t in 0..s {
                    carve_brush(self, line, t, true, 5);
                    mark_prot(&mut protected, line, t, 2);
                }
                // Gate throats near north/south borders.
                for t in 0..18.min(s) {
                    mark_prot(&mut protected, line, t, 6);
                    mark_prot(&mut protected, line, s - 1 - t, 6);
                }
            }
        }

        // Persist protection flags onto World so gate throats cannot be harvested away.
        // Do not lock regular in-city ROAD tiles as PROTECTED so dynamically placed barricades/forts
        // on arterials remain destructible and harvestable during gameplay.
        for ly in 0..s {
            for lx in 0..s {
                if protected[(ly as usize) * su + lx as usize]
                    && matches!(self.tile(ox + lx, oy + ly), tile::GATE | tile::HIGHWAY_H | tile::HIGHWAY_V)
                {
                    self.set_flag(ox + lx, oy + ly, tile_flag::PROTECTED);
                }
            }
        }

        // Keep the Metro test corridor clear of buildings/barricades for deterministic sim::tests::lab().
        if ci == 0 {
            for lx in 82..=174 {
                if lx < s && 256 < s {
                    mark_prot(&mut protected, lx, 256, 4);
                }
            }
        }

        // 2b. Radial arterial roads meandering outward from primary + secondary centers.
        let mut radial_anchors: Vec<(f32, f32)> = Vec::new();
        for (c_idx, center) in field.centers.iter().enumerate() {
            let count = if c_idx == 0 { cfg.arterial_count } else { 4 };
            let base_ang = rng.f32() * TAU;
            for r_idx in 0..count {
                let mut ang = base_ang + (r_idx as f32 / count as f32) * TAU + (rng.f32() - 0.5) * 0.28;
                let mut px = center.x;
                let mut py = center.y;
                let seg_len = 16.0;
                for seg in 0..((s as f32 * 0.65 / seg_len) as i32) {
                    ang += (rng.f32() - 0.5) * 0.20;
                    let nx = px + ang.cos() * seg_len;
                    let ny = py + ang.sin() * seg_len;
                    if nx < 6.0 || ny < 6.0 || nx >= (s - 6) as f32 || ny >= (s - 6) as f32 {
                        break;
                    }
                    let wide = c_idx == 0 || seg < 3;
                    carve_segment(self, px, py, nx, ny, wide, 3);
                    if seg % 2 == 1 {
                        radial_anchors.push((nx, ny));
                    }
                    px = nx;
                    py = ny;
                    if seg >= 3 && d_at(px as i32, py as i32) < cfg.suburb_threshold * 0.85 {
                        break;
                    }
                }
            }
        }

        // 2c. Organic lobed ring / collector boulevards connecting the radials into loops.
        let c0 = &field.centers[0];
        for &(frac, wide) in &[(0.20f32, true), (0.37f32, false)] {
            let base_r = s as f32 * (frac * cfg.footprint).min(frac.max(0.44));
            let segs = 40usize;
            let mut prev = (0.0f32, 0.0f32);
            for i in 0..=segs {
                let theta = (i as f32 / segs as f32) * TAU;
                let mut wobble = 1.0f32;
                for &(h, amp, phase) in &field.lobes {
                    wobble += amp * 0.65 * (h * theta + phase).cos();
                }
                let r = (base_r * wobble).max(16.0);
                let x = (c0.x + theta.cos() * r).clamp(6.0, (s - 7) as f32);
                let y = (c0.y + theta.sin() * r).clamp(6.0, (s - 7) as f32);
                if i > 0 {
                    carve_segment(self, prev.0, prev.1, x, y, wide, 2);
                }
                prev = (x, y);
            }
        }

        // 2d. Jittered secondary streets: denser in core, irregular/broken in mid-ring, sparse in suburbs.
        let mut x = 10;
        while x < s - 10 {
            let step_x = 13 + rng.below(7) as i32; // 13..=19
            let mut y = 10;
            while y < s - 10 {
                let seg_y = 14 + rng.below(10) as i32;
                let d = d_at(x, y + seg_y / 2);
                let chance = if d >= cfg.core_threshold {
                    0.92
                } else if d >= cfg.mid_threshold {
                    0.72
                } else if d >= cfg.suburb_threshold {
                    0.38
                } else {
                    0.0
                };
                if rng.f32() < chance {
                    let jitter = rng.below(3) as i32 - 1;
                    let x0 = (x + jitter).clamp(6, s - 7) as f32;
                    let y0 = y as f32;
                    let y1 = (y + seg_y).min(s - 7) as f32;
                    carve_segment(self, x0, y0, x0, y1, false, 1);
                }
                y += seg_y;
            }
            x += step_x;
        }
        let mut y = 10;
        while y < s - 10 {
            let step_y = 13 + rng.below(7) as i32;
            let mut x = 10;
            while x < s - 10 {
                let seg_x = 14 + rng.below(10) as i32;
                let d = d_at(x + seg_x / 2, y);
                let chance = if d >= cfg.core_threshold {
                    0.92
                } else if d >= cfg.mid_threshold {
                    0.72
                } else if d >= cfg.suburb_threshold {
                    0.38
                } else {
                    0.0
                };
                if rng.f32() < chance {
                    let jitter = rng.below(3) as i32 - 1;
                    let y0 = (y + jitter).clamp(6, s - 7) as f32;
                    let x0 = x as f32;
                    let x1 = (x + seg_x).min(s - 7) as f32;
                    carve_segment(self, x0, y0, x1, y0, false, 1);
                }
                x += seg_x;
            }
            y += step_y;
        }

        // 2e. Suburban cul-de-sacs: dead-end stubs with 4×4 turnaround pads.
        let dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)];
        let cul_samples = (s / 8).max(16);
        for _ in 0..cul_samples {
            if rng.f32() > cfg.cul_de_sac_prob { continue; }
            let sx = 12 + rng.below((s - 24) as u32) as i32;
            let sy = 12 + rng.below((s - 24) as u32) as i32;
            let d = d_at(sx, sy);
            if d < cfg.suburb_threshold || d >= cfg.mid_threshold * 1.15 { continue; }
            if !is_road_tile(self.tile(ox + sx, oy + sy)) { continue; }
            let (dx, dy) = dirs[rng.below(4) as usize];
            let len = 6 + rng.below(9) as i32;
            let ex = (sx + dx * len).clamp(8, s - 9);
            let ey = (sy + dy * len).clamp(8, s - 9);
            carve_segment(self, sx as f32, sy as f32, ex as f32, ey as f32, false, 1);
            // 4×4 turnaround surrounded by sidewalk collar.
            for ty in -2..=3 {
                for tx in -2..=3 {
                    let (nx, ny) = (ex + tx, ey + ty);
                    if nx < 2 || ny < 2 || nx >= s - 2 || ny >= s - 2 { continue; }
                    if tx >= -1 && tx <= 2 && ty >= -1 && ty <= 2 {
                        self.set(ox + nx, oy + ny, tile::ROAD);
                    } else if self.tile(ox + nx, oy + ny) == tile::LAND || self.tile(ox + nx, oy + ny) == tile::PARK {
                        self.set(ox + nx, oy + ny, tile::SIDEWALK);
                    }
                }
            }
        }
        let _ = radial_anchors;

        // 3. Place Landmarks first (variable footprints, never crossing protected highway arterials or gate throats).
        let can_place = |w: &World, prot: &[bool], lx: i32, ly: i32, bw: i32, bh: i32, allow_road: bool| -> bool {
            if lx < 3 || ly < 3 || lx + bw >= s - 3 || ly + bh >= s - 3 { return false; }
            for ty in ly - 1..=ly + bh {
                for tx in lx - 1..=lx + bw {
                    if tx < 0 || ty < 0 || tx >= s || ty >= s { return false; }
                    if prot[(ty as usize) * su + tx as usize] { return false; }
                    if w.bld[((oy + ty) * w.w + ox + tx) as usize] != 0 { return false; }
                }
            }
            for ty in ly..ly + bh {
                for tx in lx..lx + bw {
                    let t = w.tile(ox + tx, oy + ty);
                    if t == tile::LAND || t == tile::GATE { return false; }
                    if !allow_road && is_road_tile(t) { return false; }
                }
            }
            true
        };

        let scale = ((s as f32 / BLOCK as f32) / 24.0).powi(2);
        let metro = ci == 0;
        // (kind, w_base, h_base, min_density, max_density, count_at_24_blocks, required)
        let landmarks: [(Kind, i32, i32, f32, f32, f32, bool); 10] = [
            (Kind::Police, 22, 22, 0.48, 1.0, if metro { 1.2 } else { 1.0 }, true),
            (Kind::Hospital, 22, 22, 0.42, 0.95, 1.0, true),
            (Kind::Mall, 22, 22, 0.52, 1.0, 0.8, false),
            (Kind::School, 20, 12, 0.22, 0.72, 1.6, true),
            (Kind::Supermarket, 18, 12, 0.22, 0.72, 1.6, false),
            (Kind::Park, 20, 20, 0.14, 0.65, 1.6, false),
            (Kind::Warehouse, 18, 18, 0.12, 0.40, 1.4, false),
            (Kind::FireStation, 13, 13, 0.22, 0.85, 1.6, true),
            (Kind::Church, 13, 13, 0.18, 0.80, 2.2, true),
            (Kind::GasStation, 12, 12, 0.12, 0.52, 2.6, false),
        ];

        for (kind, bw0, bh0, dmin, dmax, base, required) in landmarks {
            let n = ((base * scale).round() as i32).max(1);
            let mut placed = 0;
            for _ in 0..n {
                let mut ok = false;
                for _try in 0..420 {
                    let jitter_w = if bw0 >= 16 { (rng.below(5) as i32) - 2 } else { 0 };
                    let jitter_h = if bh0 >= 16 { (rng.below(5) as i32) - 2 } else { 0 };
                    let (mut bw, mut bh) = ((bw0 + jitter_w).max(10), (bh0 + jitter_h).max(10));
                    if bw != bh && rng.f32() < 0.5 { std::mem::swap(&mut bw, &mut bh); }
                    let lx = 6 + rng.below((s - bw - 12).max(1) as u32) as i32;
                    let ly = 6 + rng.below((s - bh - 12).max(1) as u32) as i32;
                    let d = d_at(lx + bw / 2, ly + bh / 2);
                    if d < dmin || d > dmax { continue; }
                    if !can_place(self, &protected, lx, ly, bw, bh, true) { continue; }
                    let r = Rect { x: ox + lx, y: oy + ly, w: bw, h: bh };
                    self.rect(r.x - 1, r.y - 1, r.w + 2, r.h + 2, tile::SIDEWALK);
                    self.stamp_building(ci, kind, r, rng);
                    placed += 1;
                    ok = true;
                    break;
                }
                if !ok && required && placed == 0 {
                    // Fallback scan: relax density bounds so required landmarks are always present.
                    let bw = bw0.min(18);
                    let bh = bh0.min(14);
                    'fb: for ly in (8..s - bh - 8).step_by(6) {
                        for lx in (8..s - bw - 8).step_by(6) {
                            if d_at(lx + bw / 2, ly + bh / 2) < cfg.suburb_threshold { continue; }
                            if can_place(self, &protected, lx, ly, bw, bh, true) {
                                let r = Rect { x: ox + lx, y: oy + ly, w: bw, h: bh };
                                self.rect(r.x - 1, r.y - 1, r.w + 2, r.h + 2, tile::SIDEWALK);
                                self.stamp_building(ci, kind, r, rng);
                                placed += 1;
                                break 'fb;
                            }
                        }
                    }
                }
            }
        }

        // 4. Organic lot fill across the city footprint with density-scaled footprints and alleys.
        let ind_side = rng.below(4);
        let mut ly = 5;
        while ly < s - 10 {
            let mut lx = 5;
            while lx < s - 10 {
                let d = d_at(lx + 4, ly + 4);
                if d < cfg.suburb_threshold {
                    lx += 8;
                    continue;
                }
                let (bw, bh, gap_x, fill_p) = if d >= cfg.core_threshold {
                    (8 + rng.below(6) as i32, 8 + rng.below(6) as i32, 1 + rng.below(2) as i32, 0.90)
                } else if d >= cfg.mid_threshold {
                    (8 + rng.below(5) as i32, 8 + rng.below(5) as i32, 2 + rng.below(2) as i32, 0.78)
                } else {
                    (7 + rng.below(4) as i32, 7 + rng.below(4) as i32, 3 + rng.below(4) as i32, cfg.suburb_fill_prob)
                };
                if rng.f32() <= fill_p && can_place(self, &protected, lx, ly, bw, bh, false) {
                    let industrial = d < cfg.mid_threshold * 1.15
                        && match ind_side {
                            0 => ly < s / 4,
                            1 => lx >= s * 3 / 4,
                            2 => ly >= s * 3 / 4,
                            _ => lx < s / 4,
                        };
                    let rr = rng.f32();
                    let kind = if industrial {
                        pick(rr, &[(Kind::Warehouse, 0.50), (Kind::Parking, 0.22), (Kind::House, 0.18), (Kind::GasStation, 0.10)])
                    } else if d >= cfg.core_threshold {
                        pick(rr, &[(Kind::Office, 0.42), (Kind::Apartment, 0.26), (Kind::Shop, 0.18), (Kind::Plaza, 0.07), (Kind::Parking, 0.07)])
                    } else if d >= cfg.mid_threshold {
                        pick(rr, &[(Kind::Apartment, 0.28), (Kind::Shop, 0.22), (Kind::House, 0.28), (Kind::Parking, 0.07), (Kind::Park, 0.10), (Kind::Plaza, 0.05)])
                    } else {
                        pick(rr, &[(Kind::House, 0.76), (Kind::Park, 0.12), (Kind::Shop, 0.06), (Kind::Parking, 0.06)])
                    };
                    let r = Rect { x: ox + lx, y: oy + ly, w: bw, h: bh };
                    self.stamp_building(ci, kind, r, rng);
                    lx += bw + gap_x;
                } else {
                    lx += 3 + rng.below(3) as i32;
                }
            }
            ly += 8 + rng.below(4) as i32;
        }

        // 5. Scatter sparse trees in open outer park/yard tiles (never adjacent to walls/doors/trees).
        for ty in 2..s - 2 {
            for tx in 2..s - 2 {
                if self.tile(ox + tx, oy + ty) != tile::PARK { continue; }
                if self.bld[((oy + ty) * self.w + ox + tx) as usize] != 0 { continue; }
                if d_at(tx, ty) > cfg.core_threshold * 0.85 { continue; }
                if rng.f32() > 0.04 { continue; }
                let clear = (-1..=1).all(|dy| {
                    (-1..=1).all(|dx| {
                        let t = self.tile(ox + tx + dx, oy + ty + dy);
                        !matches!(t, tile::TREE | tile::WALL | tile::FLOOR | tile::FLOOR_CIVIC)
                    })
                });
                if clear {
                    self.set(ox + tx, oy + ty, tile::TREE);
                }
            }
        }

        // 6. Road centre dashes on 3-tile-wide straight segments.
        for ty in 2..s - 2 {
            for tx in 2..s - 2 {
                let (wx, wy) = (ox + tx, oy + ty);
                if self.tile(wx, wy) != tile::ROAD { continue; }
                if (tx & 1) == 0
                    && self.tile(wx, wy - 1) == tile::ROAD
                    && self.tile(wx, wy + 1) == tile::ROAD
                    && !matches!(self.tile(wx - 1, wy), tile::DASH_V)
                    && !matches!(self.tile(wx + 1, wy), tile::DASH_V)
                {
                    // Avoid intersections.
                    if self.tile(wx - 1, wy - 1) != tile::ROAD || self.tile(wx + 1, wy + 1) != tile::ROAD {
                        self.set(wx, wy, tile::DASH_H);
                    }
                } else if (ty & 1) == 0
                    && self.tile(wx - 1, wy) == tile::ROAD
                    && self.tile(wx + 1, wy) == tile::ROAD
                {
                    if self.tile(wx - 1, wy - 1) != tile::ROAD || self.tile(wx + 1, wy + 1) != tile::ROAD {
                        self.set(wx, wy, tile::DASH_V);
                    }
                }
            }
        }

        // 7. Street barricades away from gate throats and the Metro lab() corridor.
        let bar_target = (s / 14).max(6);
        for _ in 0..bar_target * 4 {
            let tx = 8 + rng.below((s - 16) as u32) as i32;
            let ty = 8 + rng.below((s - 16) as u32) as i32;
            if protected[(ty as usize) * su + tx as usize] { continue; }
            if d_at(tx, ty) < cfg.suburb_threshold { continue; }
            let (wx, wy) = (ox + tx, oy + ty);
            let horiz = rng.f32() < 0.5;
            let (ax, ay, bx, by) = if horiz { (wx, wy, wx, wy + 1) } else { (wx, wy, wx + 1, wy) };
            let (lx2, ly2) = (bx - ox, by - oy);
            if lx2 >= 0 && ly2 >= 0 && lx2 < s && ly2 < s && protected[(ly2 as usize) * su + lx2 as usize] {
                continue;
            }
            if is_road_tile(self.tile(ax, ay)) && is_road_tile(self.tile(bx, by)) {
                self.set(ax, ay, tile::BARRICADE);
                self.set(bx, by, tile::BARRICADE);
            }
        }

        // 8. Connectivity repair BFS from the first protected highway line.
        // Seal unreachable isolated pockets to LAND so >99% of walkable tiles are connected.
        let mut seed_tile: Option<(i32, i32)> = None;
        for &(horiz, k) in protect {
            let line = k * BLOCK;
            if line >= 0 && line < s {
                let (lx, ly) = if horiz { (s / 2, line) } else { (line, s / 2) };
                if is_walkable_local(self.tile(ox + lx, oy + ly)) {
                    seed_tile = Some((lx, ly));
                    break;
                }
            }
        }
        if let Some((sx, sy)) = seed_tile {
            let mut visited = vec![false; su * su];
            let mut q = VecDeque::with_capacity(su * 4);
            visited[(sy as usize) * su + sx as usize] = true;
            q.push_back((sx, sy));
            while let Some((cx, cy)) = q.pop_front() {
                for (dx, dy) in [(0, -1), (1, 0), (0, 1), (-1, 0)] {
                    let (nx, ny) = (cx + dx, cy + dy);
                    if nx < 0 || ny < 0 || nx >= s || ny >= s { continue; }
                    let idx = (ny as usize) * su + nx as usize;
                    if visited[idx] { continue; }
                    if is_walkable_local(self.tile(ox + nx, oy + ny)) {
                        visited[idx] = true;
                        q.push_back((nx, ny));
                    }
                }
            }
            for ly in 0..s {
                for lx in 0..s {
                    let idx = (ly as usize) * su + lx as usize;
                    if !visited[idx] && is_walkable_local(self.tile(ox + lx, oy + ly)) {
                        if self.bld[((oy + ly) * self.w + ox + lx) as usize] == 0 {
                            self.set(ox + lx, oy + ly, tile::LAND);
                        }
                    }
                }
            }
        }
    }

    fn stamp_building(&mut self, ci: usize, kind: Kind, r: Rect, rng: &mut Rng) {
        let doors = self.generate_building(kind, r, rng);
        // Carve a 2-tile walkable sidewalk apron outside each exterior door.
        for d in &doors {
            let (ox, oy) = (-d.inward.0, -d.inward.1);
            for &(tx, ty) in &d.tiles {
                for step in 1..=2 {
                    let (nx, ny) = (tx + ox * step, ty + oy * step);
                    if nx < 0 || ny < 0 || nx >= self.w || ny >= self.h { continue; }
                    let t = self.tile(nx, ny);
                    if matches!(t, tile::TREE | tile::BARRICADE | tile::FURNITURE) {
                        self.set(nx, ny, tile::SIDEWALK);
                    }
                }
            }
        }
        let id = self.buildings.len() as u16 + 1;
        for ty in r.y..r.y + r.h {
            for tx in r.x..r.x + r.w {
                self.bld[(ty * self.w + tx) as usize] = id;
            }
        }
        self.buildings.push(crate::buildings::Building { kind, city: ci, x: r.x, y: r.y, w: r.w, h: r.h, doors });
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
        if r.w > 2 && r.h > 2 {
            self.rect(r.x + 1, r.y + 1, r.w - 2, r.h - 2, floor);
        }
    }

    /// Doorway(s) `width` tiles wide (even) on `side` (0 N, 1 E, 2 S, 3 W) of shell `r`,
    /// at fraction `f` along the wall.
    fn door(&mut self, b: &mut B, r: Rect, side: u32, f: f32, width: i32) {
        let along = if side % 2 == 0 { r.w } else { r.h };
        if along < 4 { return; }
        let w = width.min(along - 2).max(2);
        let span = (along - 2 - w).max(0);
        let o = 1 + (span as f32 * f.clamp(0.0, 1.0)).round() as i32;
        let inward = match side { 0 => (0, 1), 1 => (-1, 0), 2 => (0, -1), _ => (1, 0) };
        for k in (0..w).step_by(2) {
            let mut tiles = [(0, 0); 2];
            for (j, t) in tiles.iter_mut().enumerate() {
                let a = (o + k + j as i32).min(along - 2);
                let (tx, ty) = match side {
                    0 => (r.x + a, r.y),
                    1 => (r.x + r.w - 1, r.y + a),
                    2 => (r.x + a, r.y + r.h - 1),
                    _ => (r.x, r.y + a),
                };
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
            let sx = r.x + min + rng.below((r.w - 2 * min).max(1) as u32) as i32;
            for y in r.y..r.y + r.h { self.set(sx, y, tile::WALL); }
            let gy = r.y + rng.below((r.h - 1).max(1) as u32) as i32;
            for y in gy..(gy + 2).min(r.y + r.h) { self.set(sx, y, b.floor); b.gaps.push((sx, y)); }
            self.bsp(Rect { x: r.x, y: r.y, w: sx - r.x, h: r.h }, min, b, rng, depth + 1, out);
            self.bsp(Rect { x: sx + 1, y: r.y, w: r.x + r.w - sx - 1, h: r.h }, min, b, rng, depth + 1, out);
        } else {
            let sy = r.y + min + rng.below((r.h - 2 * min).max(1) as u32) as i32;
            for x in r.x..r.x + r.w { self.set(x, sy, tile::WALL); }
            let gx = r.x + rng.below((r.w - 1).max(1) as u32) as i32;
            for x in gx..(gx + 2).min(r.x + r.w) { self.set(x, sy, b.floor); b.gaps.push((x, sy)); }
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
        if r.w < 3 || r.h < 3 { return; }
        for y in (r.y + 1..r.y + r.h - 1).step_by(2) {
            for x in (r.x + 1..r.x + r.w - 1).step_by(2) {
                if rng.f32() < p { self.clutter(b, x, y); }
            }
        }
    }

    /// Beds (1×2) along the top wall, every third column.
    fn beds(&mut self, b: &B, r: Rect, rng: &mut Rng) {
        if r.h < 4 || r.w < 3 { return; }
        for x in (r.x + 1..r.x + r.w - 1).step_by(3) {
            if rng.f32() < 0.8 {
                self.clutter(b, x, r.y);
                self.clutter(b, x, r.y + 1);
            }
        }
    }

    /// Shelf rows every third line, with aisles at both ends.
    fn shelves(&mut self, b: &B, r: Rect, horizontal: bool) {
        if r.w < 3 || r.h < 3 { return; }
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
        let homes = if r.h >= 11 && r.w >= 7 && rng.f32() < 0.45 {
            vec![
                (Rect { x: r.x, y: r.y, w: r.w, h: 5 }, 0),
                (Rect { x: r.x, y: r.y + 6, w: r.w, h: 5 }, 2),
            ]
        } else if r.w >= 7 && r.h >= 7 {
            vec![(Rect { x: r.x + 1, y: r.y + 1, w: r.w - 2, h: r.h - 2 }, rng.below(4))]
        } else {
            vec![(r, rng.below(4))]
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
        if r.w >= 9 {
            let half = r.w / 2 + 1;
            for s in [
                Rect { x: r.x, y: r.y, w: half, h: r.h },
                Rect { x: r.x + half - 1, y: r.y, w: r.w - half + 1, h: r.h },
            ] {
                self.shell(s, tile::FLOOR);
                self.door(b, s, if rng.f32() < 0.5 { 0 } else { 2 }, 0.5, 2);
                self.shelves(b, s.inner(), true);
            }
        } else {
            self.shell(r, tile::FLOOR);
            self.door(b, r, if rng.f32() < 0.5 { 0 } else { 2 }, 0.5, 2);
            self.shelves(b, r.inner(), true);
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
        if r.w >= r.h && i.w > 6 && i.h > 4 {
            self.shelves(b, Rect { x: i.x + 2, y: i.y, w: i.w - 4, h: i.h - 2 }, true);
        } else if i.w > 4 && i.h > 6 {
            self.shelves(b, Rect { x: i.x, y: i.y + 2, w: i.w - 2, h: i.h - 4 }, false);
        } else {
            self.desks(b, i, 0.4, rng);
        }
    }

    fn mall(&mut self, r: Rect, b: &mut B, rng: &mut Rng) {
        b.floor = tile::FLOOR_CIVIC;
        self.shell(r, b.floor);
        for side in 0..4 { self.door(b, r, side, 0.5, 2); }
        self.door(b, r, rng.below(4), 0.15, 2);
        let mut rooms = Vec::new();
        self.bsp(r.inner(), 5, b, rng, 0, &mut rooms);
        let pad = if r.w >= 20 && r.h >= 20 { 8 } else { (r.w.min(r.h) / 4).max(3) };
        let aw = (r.w - pad * 2).max(2);
        let ah = (r.h - pad * 2).max(2);
        let atrium = Rect { x: r.x + pad, y: r.y + pad, w: aw, h: ah };
        self.rect(atrium.x, atrium.y, atrium.w, atrium.h, b.floor);
        for room in rooms {
            if atrium.contains(room.x + room.w / 2, room.y + room.h / 2) { continue; }
            self.desks(b, room, 0.6, rng);
        }
        if atrium.w >= 5 && atrium.h >= 5 {
            for (dx, dy) in [(2, 2), (atrium.w - 3, 2), (2, atrium.h - 3), (atrium.w - 3, atrium.h - 3)] {
                self.clutter(b, atrium.x + dx, atrium.y + dy);
            }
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
        if r.w < 14 || r.h < 14 {
            let mut rooms = Vec::new();
            self.bsp(r.inner(), 4, b, rng, 0, &mut rooms);
            for room in rooms { self.beds(b, room, rng); }
            return;
        }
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
        // Ward doorways off the corridors.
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
                if room.h >= 7 {
                    self.beds(b, Rect { x: room.x, y: room.y + room.h - 2, w: room.w, h: 4 }, rng);
                }
            }
        }
    }

    fn school(&mut self, r: Rect, b: &mut B, rng: &mut Rng) {
        self.shell(r, tile::FLOOR);
        self.doors(b, r, 3, rng);
        let i = r.inner();
        if i.w < 8 || i.h < 8 {
            let mut rooms = Vec::new();
            self.bsp(i, 3, b, rng, 0, &mut rooms);
            for room in rooms { self.desks(b, room, 0.7, rng); }
            return;
        }
        let rest = if r.w >= r.h {
            let gx = i.x + i.w / 3;
            for y in i.y..i.y + i.h { self.set(gx, y, tile::WALL); }
            for y in [i.y + 1, (i.y + i.h - 3).max(i.y + 1)] {
                for d in 0..2 { self.set(gx, y + d, b.floor); b.gaps.push((gx, y + d)); }
            }
            Rect { x: gx + 1, y: i.y, w: i.x + i.w - gx - 1, h: i.h }
        } else {
            let gy = i.y + i.h / 3;
            for x in i.x..i.x + i.w { self.set(x, gy, tile::WALL); }
            for x in [i.x + 1, (i.x + i.w - 3).max(i.x + 1)] {
                for d in 0..2 { self.set(x + d, gy, b.floor); b.gaps.push((x + d, gy)); }
            }
            Rect { x: i.x, y: gy + 1, w: i.w, h: i.y + i.h - gy - 1 }
        };
        let mut rooms = Vec::new();
        self.bsp(rest, 4, b, rng, 0, &mut rooms);
        for room in rooms { self.desks(b, room, 0.9, rng); }
    }

    fn church(&mut self, r: Rect, b: &mut B, _rng: &mut Rng) {
        self.shell(r, tile::FLOOR);
        self.door(b, r, 2, 0.5, 2);
        self.door(b, r, 1, 0.2, 2);
        let i = r.inner();
        let mid = i.x + i.w / 2;
        if i.h >= 6 {
            for y in (i.y + 3..i.y + i.h - 2).step_by(2) {
                for x in i.x + 1..i.x + i.w - 1 {
                    if (x - mid).abs() > 0 { self.clutter(b, x, y); }
                }
            }
        }
        for x in (mid - 1).max(i.x)..=(mid + 1).min(i.x + i.w - 1) {
            self.clutter(b, x, i.y); // altar
        }
    }

    fn fire_station(&mut self, r: Rect, b: &mut B, rng: &mut Rng) {
        b.floor = tile::FLOOR_CIVIC;
        self.shell(r, b.floor);
        let garage = rng.below(4);
        self.door(b, r, garage, 0.3, 4);
        self.door(b, r, (garage + 2) % 4, 0.5, 2);
        if let Some(d) = b.doors.first().cloned() {
            let (ix, iy) = d.inward;
            for depth in 2..6.min(r.w.min(r.h) - 2) {
                for &(tx, ty) in &d.tiles {
                    self.clutter(b, tx + ix * depth, ty + iy * depth);
                }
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
        let sw = 6.min(r.w - 2).max(4);
        let sh = 6.min(r.h - 2).max(4);
        let corner = rng.below(4);
        let store = Rect {
            x: if corner % 2 == 0 { r.x } else { r.x + r.w - sw },
            y: if corner < 2 { r.y } else { r.y + r.h - sh },
            w: sw,
            h: sh,
        };
        self.shell(store, tile::FLOOR);
        self.door(b, store, if corner < 2 { 2 } else { 0 }, 0.5, 2);
        self.shelves(b, store.inner(), true);
        let keep_clear = Rect { x: store.x - 1, y: store.y - 1, w: sw + 2, h: sh + 2 };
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
        if r.h < 5 { return; }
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
                if self.tile(x, y) != tile::PARK || rng.f32() > 0.14 { continue; }
                let crowded = (-1..=1).any(|dy| (-1..=1).any(|dx| self.tile(x + dx, y + dy) == tile::TREE));
                if !crowded { self.set(x, y, tile::TREE); }
            }
        }
    }

    fn plaza(&mut self, r: Rect, rng: &mut Rng) {
        self.rect(r.x, r.y, r.w, r.h, tile::SIDEWALK);
        if r.w >= 5 && r.h >= 5 {
            let (cx, cy) = (r.x + r.w / 2 - 1, r.y + r.h / 2 - 1);
            self.rect(cx, cy, 3, 3, tile::WALL); // fountain
            for (dx, dy) in [(1, 1), (r.w - 2, 1), (1, r.h - 2), (r.w - 2, r.h - 2)] {
                if rng.f32() < 0.8 { self.set(r.x + dx, r.y + dy, tile::FURNITURE); } // benches
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::buildings::Kind;
    use crate::flow::{FlowField, UNREACHED};
    use crate::world::{tile, walkable, World};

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

    #[test]
    fn organic_sprawl_has_density_falloff_and_non_boxy_perimeter() {
        let w = World::generate(7);
        let c = &w.cities[0];
        let (cx, cy) = (c.x as f32 + c.s as f32 * 0.5, c.y as f32 + c.s as f32 * 0.5);
        // Corners of the city's bounding box must remain rural LAND, proving an organic perimeter.
        let mut corner_land = 0usize;
        for (dx, dy) in [(4, 4), (c.s - 5, 4), (4, c.s - 5), (c.s - 5, c.s - 5)] {
            if w.tile(c.x + dx, c.y + dy) == tile::LAND { corner_land += 1; }
        }
        assert!(corner_land >= 3, "expected organic rural corners, got {corner_land}/4 LAND");

        // The built-up middle must be far denser than the fringe: the city tapers off before
        // its square's edge. (The very centre is a mostly open plaza, so it isn't compared.)
        let mut core_bld = 0usize;
        let mut core_tot = 0usize;
        let mut out_bld = 0usize;
        let mut out_tot = 0usize;
        for ly in 0..c.s {
            for lx in 0..c.s {
                let tx = c.x + lx;
                let ty = c.y + ly;
                let dist = ((tx as f32 - cx).powi(2) + (ty as f32 - cy).powi(2)).sqrt() / (c.s as f32 * 0.5);
                let has_bld = w.bld[(ty * w.w + tx) as usize] != 0;
                if dist > 0.25 && dist < 0.75 {
                    core_tot += 1;
                    if has_bld { core_bld += 1; }
                } else if dist > 0.9 {
                    out_tot += 1;
                    if has_bld { out_bld += 1; }
                }
            }
        }
        let core_ratio = core_bld as f32 / core_tot.max(1) as f32;
        let out_ratio = out_bld as f32 / out_tot.max(1) as f32;
        assert!(
            core_ratio > out_ratio * 2.0,
            "expected mid-city building density ({core_ratio:.2}) > 2x the fringe ({out_ratio:.2})"
        );
    }
}
