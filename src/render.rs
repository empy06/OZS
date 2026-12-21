//! Semantic-zoom renderer. Every mode writes palette slot indices into a low-res buffer
//! (1 px = 1 unit, 1 tile, or 4×4 tiles), then one pass upscales it and maps slots to colour.
//!
//! - Sprites  (zoom ≥ 1.5 px/unit): terrain → decals → zombies → humans → alerts, 4×4 sprites.
//! - Tiles    (zoom ≥ 0.2): one pixel per tile, occupants painted by priority; dormant
//!   cities shown as a dithered density of their district buckets.
//! - Regional (zoom < 0.2): 4×4-tile cells, ordered-dither heatmap from the same slots.

use crate::agents::{flag, state, variant, ALIEN, ARMY, BLOB, CULTIST, HAZMAT, HUMAN, INFECTED, MIMES, MYCELIUM, PIGEONS, RIOT_POLICE, ROBOT, ROGUE_TRAFFIC, SCAVENGER, TENTACLE, TOURIST_BUS, WILDLIFE, ZOMBIE};
use crate::font::{draw_text, fill_rect, text_width};
use crate::macro_graph::MacroGraph;
use crate::palette::{slot, PALETTES};
use crate::rng::hash01;
use crate::sim::{decal, NoiseKind, Sim, Weather, RIPPLE_TICKS, SLOW_EVERY};
use crate::sprites::{
    SpriteBank, KIND_ALIEN, KIND_ARMY, KIND_BLOB, KIND_BRUTE, KIND_BUS, KIND_CULTIST, KIND_HAZMAT, KIND_HUMAN, KIND_MIME, KIND_PIGEON,
    KIND_RIOT, KIND_ROBOT, KIND_ROGUE_CAR, KIND_SCAVENGER, KIND_SCREAMER, KIND_SPORE, KIND_WILDLIFE, KIND_ZOMBIE,
};
use crate::world::{tile, World, TILE};

pub const SPRITE_ZOOM: f32 = 1.5;
pub const TILE_ZOOM: f32 = 0.2;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode { Sprites, Tiles, Regional }

impl Mode {
    pub fn name(self) -> &'static str {
        match self { Mode::Sprites => "SPRITES", Mode::Tiles => "TILES", Mode::Regional => "REGIONAL" }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub cx: f32,
    pub cy: f32,
    /// Screen pixels per world unit.
    pub zoom: f32,
}

impl Camera {
    pub fn mode(&self) -> Mode {
        if self.zoom >= SPRITE_ZOOM { Mode::Sprites } else if self.zoom >= TILE_ZOOM { Mode::Tiles } else { Mode::Regional }
    }
    pub fn view_rect(&self, fw: usize, fh: usize) -> (f32, f32, f32, f32) {
        let (hw, hh) = (fw as f32 * 0.5 / self.zoom, fh as f32 * 0.5 / self.zoom);
        (self.cx - hw, self.cy - hh, self.cx + hw, self.cy + hh)
    }
    pub fn to_world(&self, sx: f32, sy: f32, fw: usize, fh: usize) -> (f32, f32) {
        (self.cx + (sx - fw as f32 * 0.5) / self.zoom, self.cy + (sy - fh as f32 * 0.5) / self.zoom)
    }
    pub fn to_screen(&self, x: f32, y: f32, fw: usize, fh: usize) -> (f32, f32) {
        ((x - self.cx) * self.zoom + fw as f32 * 0.5, (y - self.cy) * self.zoom + fh as f32 * 0.5)
    }
    /// Zoom about a screen point, keeping the world point under it fixed.
    pub fn zoom_at(&mut self, factor: f32, sx: f32, sy: f32, fw: usize, fh: usize) {
        let (wx, wy) = self.to_world(sx, sy, fw, fh);
        self.zoom = (self.zoom * factor).clamp(0.06, 8.0);
        let (nx, ny) = self.to_world(sx, sy, fw, fh);
        self.cx += wx - nx;
        self.cy += wy - ny;
    }
}

pub struct Renderer {
    pub palette: usize,
    /// Draw agents (off = bare city plan).
    pub show_agents: bool,
    /// Label landmark buildings.
    pub labels: bool,
    /// Overlay Bayer-dithered danger heatmap from the coarse danger grid.
    pub show_danger: bool,
    pub sprite_n: usize,
    pub sprites: SpriteBank,
    low: Vec<u8>,
    colmap: Vec<u32>,
    /// Regional terrain: one slot per 4×4-tile cell.
    region: Vec<u8>,
    rw: i32,
    rh: i32,
    counts: Vec<[u16; 3]>,
}

const BAYER: [f32; 16] = [0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0, 3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0];

#[inline]
fn tile_slot(t: u8) -> u8 {
    match t {
        tile::LAND => slot::LAND,
        tile::SIDEWALK => slot::SIDEWALK,
        tile::FLOOR => slot::FLOOR,
        tile::FLOOR_CIVIC => slot::CIVIC,
        tile::PARK => slot::PARK,
        tile::WALL | tile::TREE => slot::WALL,
        tile::BARRICADE | tile::FURNITURE | tile::FORT => slot::BARRICADE,
        tile::HARVESTED => slot::HARVESTED,
        tile::HIVE => slot::HIVE_TILE,
        tile::FACTORY => slot::FACTORY_TILE,
        tile::SHRINE => slot::SHRINE_TILE,
        tile::OUTPOST => slot::OUTPOST_TILE,
        tile::SEWER => slot::SEWER_TILE,
        tile::MYCELIUM => slot::MYCELIUM_TILE,
        tile::FIRE => slot::FIRE_TILE,
        tile::QUARANTINE => slot::QUARANTINE_TILE,
        tile::SAFEHOUSE => slot::SAFEHOUSE_TILE,
        tile::MIME_BOX => slot::MIME_BOX_TILE,
        _ => slot::ASPHALT,
    }
}

/// Unit-resolution pattern inside a tile for sprite mode. (sx, sy) is the unit within the tile.
#[inline]
fn tile_pattern(t: u8, sx: i32, sy: i32, tx: i32, ty: i32) -> u8 {
    match t {
        // Round canopy: corners show grass.
        tile::TREE if (sx == 0 || sx == 3) && (sy == 0 || sy == 3) => slot::PARK,
        // Furniture is inset so rows of shelves read as separate pieces.
        tile::FURNITURE if sx == 3 || sy == 3 => slot::FLOOR,
        // Parking stall lines.
        tile::PARKING if sx == 0 && tx & 1 == 0 && sy < 3 => slot::SIDEWALK,
        // Barricaded door: hazard stripes.
        tile::FORT if (sx + sy + tx + ty) & 2 == 0 => slot::WALL,
        // Harvested tile: scattered rubble dots on dirt/asphalt.
        tile::HARVESTED if ((sx + tx) & 1 == 0) && ((sy + ty) & 1 == 0) => slot::BARRICADE,
        // Alien Hive: organic resin ring with glowing core.
        tile::HIVE if (sx == 1 || sx == 2) && (sy == 1 || sy == 2) => slot::ALIEN_CLAW,
        // Robot Factory: industrial pad with orange center indicator.
        tile::FACTORY if (sx == 1 || sx == 2) && (sy == 1 || sy == 2) => slot::ROBOT_EYE,
        tile::FACTORY if sx == 0 || sy == 0 => slot::WALL,
        // Cult Shrine: ritual diamond with bright gold centerpiece.
        tile::SHRINE if (sx == 1 || sx == 2) && (sy == 1 || sy == 2) => slot::CULT_ACCENT,
        // Army Outpost: motor-pool pad with corner stripes.
        tile::OUTPOST if (sx == 0 && sy == 0) || (sx == 3 && sy == 3) => slot::ARMY_ACCENT,
        tile::OUTPOST if sx == 0 || sy == 0 => slot::ARMY_VEH,
        // Sewer manhole: dark iron grate with slotted bars.
        tile::SEWER if (sx == 1 || sx == 2) && (sy == 1 || sy == 2) => slot::EMPTY,
        tile::SEWER if sy == 1 && (sx == 0 || sx == 3) => slot::WALL,
        // Mycelium carpet: mottled dark violet with glowing spore specks.
        tile::MYCELIUM if ((sx + tx * 3) & 3 == 1) && ((sy + ty * 5) & 3 == 2) => slot::SPORE_CAP,
        // Fire hazard: flickering orange/yellow flame flecks.
        tile::FIRE if ((sx + sy + tx) & 1 == 0) && sy < 3 => slot::FLARE,
        tile::FIRE if (sx == 1 || sx == 2) && (sy == 1 || sy == 2) => slot::BLOOD,
        // Quarantine barrier: caution-yellow & dark-wall diagonal hazard stripes.
        tile::QUARANTINE if (sx + sy + tx + ty) & 1 == 0 => slot::WALL,
        // Safehouse stash: crate/box corner border.
        tile::SAFEHOUSE if (sx == 1 || sx == 2) && (sy == 1 || sy == 2) => slot::SCAV_HOOD,
        // Mime box: faint shimmering invisible-wall dotted outline.
        tile::MIME_BOX if (sx == 0 || sx == 3 || sy == 0 || sy == 3) && ((sx + sy) & 1 == 0) => slot::MIME_BOX_TILE,
        tile::MIME_BOX => slot::ASPHALT,
        _ => tile_slot(t),
    }
}

#[inline]
fn rank(s: u8) -> u8 {
    match s {
        slot::HUMAN_BODY | slot::COP_BODY => 1,
        slot::BLOOD => 2,
        slot::CULT_BODY | slot::ROBOT_BODY | slot::ALIEN_BODY | slot::ARMY_BODY | slot::ARMY_VEH | slot::SPORE_BODY | slot::BLOB_BODY | slot::TENTACLE_BODY | slot::HAZMAT_BODY | slot::SCAV_BODY | slot::RIOT_BODY | slot::WILDLIFE_BODY | slot::ROGUE_CAR | slot::PIGEON_BODY | slot::BUS_BODY | slot::MIME_BODY => 3,
        slot::ZOMBIE_BODY => 4,
        _ => 0,
    }
}

impl Renderer {
    pub fn new(world: &World, sprites: SpriteBank) -> Renderer {
        let (rw, rh) = (world.w / 4, world.h / 4);
        let mut region = vec![slot::LAND; (rw * rh) as usize];
        for cy in 0..rh {
            for cx in 0..rw {
                let mut n = [0u8; slot::COUNT];
                for ty in 0..4 { for tx in 0..4 { n[tile_slot(world.tile(cx * 4 + tx, cy * 4 + ty)) as usize] += 1; } }
                let best = (0..slot::COUNT).max_by_key(|&s| n[s]).unwrap() as u8;
                // Keep structure visible: a cell with a lot of wall reads as wall.
                region[(cy * rw + cx) as usize] = if n[slot::WALL as usize] >= 6 { slot::WALL } else { best };
            }
        }
        Renderer { palette: 0, show_agents: true, labels: true, show_danger: false, sprite_n: 4, sprites, low: Vec::new(), colmap: Vec::new(), region, rw, rh, counts: Vec::new() }
    }

    pub fn render(&mut self, sim: &Sim, cam: &Camera, fb: &mut [u32], fw: usize, fh: usize) {
        let unit = match cam.mode() { Mode::Sprites => 1.0, Mode::Tiles => TILE, Mode::Regional => TILE * 4.0 };
        let scale = cam.zoom * unit; // screen px per low px
        let ox = (cam.cx - fw as f32 * 0.5 / cam.zoom) / unit;
        let oy = (cam.cy - fh as f32 * 0.5 / cam.zoom) / unit;
        let (lx0, ly0) = (ox.floor() as i32, oy.floor() as i32);
        let lw = (fw as f32 / scale).ceil() as usize + 2;
        let lh = (fh as f32 / scale).ceil() as usize + 2;
        self.low.clear();
        self.low.resize(lw * lh, slot::LAND);
        match cam.mode() {
            Mode::Sprites => self.fill_sprites(sim, lx0, ly0, lw, lh),
            Mode::Tiles => self.fill_tiles(sim, lx0, ly0, lw, lh),
            Mode::Regional => self.fill_regional(sim, lx0, ly0, lw, lh),
        }
        if self.show_danger {
            self.apply_danger_overlay(sim, lx0, ly0, lw, lh, unit);
        }
        if cam.mode() != Mode::Regional {
            self.apply_weather_fx(sim, lw, lh);
        }
        // Upscale + palette lookup (night is a palette change).
        let pal = &crate::palette::with_night(self.palette, sim.night());
        let inv = 1.0 / scale;
        self.colmap.resize(fw, 0);
        for sx in 0..fw {
            self.colmap[sx] = (((ox + (sx as f32 + 0.5) * inv).floor() as i32 - lx0).clamp(0, lw as i32 - 1)) as u32;
        }
        for sy in 0..fh {
            let row = ((oy + (sy as f32 + 0.5) * inv).floor() as i32 - ly0).clamp(0, lh as i32 - 1) as usize;
            let src = &self.low[row * lw..row * lw + lw];
            let dst = &mut fb[sy * fw..sy * fw + fw];
            for (d, &c) in dst.iter_mut().zip(self.colmap.iter()) {
                *d = pal[src[c as usize] as usize];
            }
        }
        if self.labels && cam.zoom >= 0.3 { self.building_labels(sim, cam, fb, fw, fh); }
        if self.labels && cam.zoom >= 1.0 { self.checkpoint_labels(sim, cam, fb, fw, fh); }
        if cam.mode() != Mode::Sprites { self.city_labels(sim, cam, fb, fw, fh); }
    }

    fn checkpoint_labels(&self, sim: &Sim, cam: &Camera, fb: &mut [u32], fw: usize, fh: usize) {
        for cp in &sim.live.checkpoints {
            let (sx, sy) = cam.to_screen(cp.post.0, cp.post.1, fw, fh);
            if sx < -200.0 || sy < -40.0 || sx > fw as f32 + 200.0 || sy > fh as f32 + 40.0 { continue; }
            let text = format!("CHECKPOINT {} GUARDS  {}/{} CAUGHT", cp.guards, cp.caught, cp.inspected);
            let tw = text_width(&text, 2) as i32;
            let (x, y) = (sx as i32 - tw / 2, sy as i32 - 40);
            fill_rect(fb, fw, fh, x - 4, y - 4, tw + 6, 18, 0x1c1b19);
            draw_text(fb, fw, fh, x, y, &text, 2, if cp.guards > 0 { 0xfacc15 } else { 0xdc2626 });
        }
    }

    /// Names of landmark buildings in view, centred on the building.
    fn building_labels(&self, sim: &Sim, cam: &Camera, fb: &mut [u32], fw: usize, fh: usize) {
        let scale = if cam.zoom >= 1.0 { 2 } else { 1 };
        let (x0, y0, x1, y1) = cam.view_rect(fw, fh);
        for b in &sim.world.buildings {
            if !b.kind.landmark() { continue; }
            // Zoomed out, only holdouts and superblock landmarks; small lots only up close.
            if cam.zoom < 1.0 && !b.kind.holdout() && b.w < 20 && b.h < 20 { continue; }
            let (bx, by) = ((b.x as f32) * TILE, (b.y as f32) * TILE);
            if bx > x1 || by > y1 || bx + b.w as f32 * TILE < x0 || by + b.h as f32 * TILE < y0 { continue; }
            if (b.w as f32 * TILE * cam.zoom) < 40.0 { continue; }
            let (cx, cy) = b.center_tile();
            let (sx, sy) = cam.to_screen(cx * TILE, cy * TILE, fw, fh);
            let name = b.kind.name();
            let tw = text_width(name, scale) as i32;
            let (x, y) = (sx as i32 - tw / 2, sy as i32 - 3 * scale as i32);
            fill_rect(fb, fw, fh, x - 2 * scale as i32, y - 2 * scale as i32, tw + 3 * scale as i32, 9 * scale as i32, 0x1c1b19);
            draw_text(fb, fw, fh, x, y, name, scale, if b.kind.holdout() { 0xfacc15 } else { 0xf2efe6 });
        }
    }

    // ------------------------------------------------------------ sprites

    fn fill_sprites(&mut self, sim: &Sim, lx0: i32, ly0: i32, lw: usize, lh: usize) {
        let w = &sim.world;
        let live = &sim.live;
        let (lux, luy, lsz) = (live.ox * 4, live.oy * 4, live.s as i32 * 4);
        let seed = (sim.tick / SLOW_EVERY) as u32;
        for ly in 0..lh {
            let uy = ly0 + ly as i32;
            let (ty, sy) = (uy.div_euclid(4), uy.rem_euclid(4));
            let row = &mut self.low[ly * lw..ly * lw + lw];
            for (lx, px) in row.iter_mut().enumerate() {
                let ux = lx0 + lx as i32;
                let (tx, sx) = (ux.div_euclid(4), ux.rem_euclid(4));
                let t = sim.tile_at(tx, ty);
                let mut s = match t {
                    tile::DASH_H if sy == 2 && sx < 3 && tx & 1 == 0 => slot::SIDEWALK,
                    tile::DASH_V if sx == 2 && sy < 3 && ty & 1 == 0 => slot::SIDEWALK,
                    tile::HIGHWAY_H if sy == 2 && sx < 3 && tx & 1 == 0 && w.tile(tx, ty - 1) == tile::HIGHWAY_H && w.tile(tx, ty + 1) == tile::HIGHWAY_H => slot::SIDEWALK,
                    tile::HIGHWAY_V if sx == 2 && sy < 3 && ty & 1 == 0 && w.tile(tx - 1, ty) == tile::HIGHWAY_V && w.tile(tx + 1, ty) == tile::HIGHWAY_V => slot::SIDEWALK,
                    _ => tile_pattern(t, sx, sy, tx, ty),
                };
                let (dx, dy) = (ux - lux, uy - luy);
                if dx >= 0 && dy >= 0 && dx < lsz && dy < lsz {
                    match live.decals[(dy * lsz + dx) as usize] {
                        0 => {}
                        decal::OIL => s = slot::FACTORY_TILE,
                        decal::SCRAP => s = slot::ROBOT_BODY,
                        decal::ACID => s = slot::ALIEN_BLOOD,
                        _ => s = slot::BLOOD,
                    }
                } else if (1..=2).contains(&sx) && (1..=2).contains(&sy) {
                    // Dormant city: dithered crowd from district buckets.
                    if let Some(ci) = w.cities.iter().position(|c| c.contains_tile(tx, ty)) {
                        if crate::world::walkable(t) {
                            let c = &w.cities[ci];
                            s = dormant_slot(sim, ci, c.district_of_tile(tx, ty), hash01(tx, ty, seed), 1.0).unwrap_or(s);
                        }
                    }
                }
                *px = s;
            }
        }
        // Agents via the spatial grid: only cells overlapping the view.
        let g = &live.grid;
        let passes = if self.show_agents { 0..2 } else { 0..0 };
        let (x0, y0) = (lx0 as f32 - 4.0, ly0 as f32 - 4.0);
        let (x1, y1) = (lx0 as f32 + lw as f32 + 4.0, ly0 as f32 + lh as f32 + 4.0);
        let (cx0, cy0) = g.cell_xy(x0, y0);
        let (cx1, cy1) = g.cell_xy(x1, y1);
        let a = &sim.agents;
        let set = self.sprites.set(self.sprite_n);
        let n = set.n as i32;
        let tick = sim.tick as u32;
        for pass in passes {
            for gy in cy0..=cy1 {
                for gx in cx0..=cx1 {
                    for &j in g.cell(gx, gy) {
                        let j = j as usize;
                        if j >= a.len() { continue; }
                        let akind = a.kind[j];
                        let zombie = akind == ZOMBIE;
                        if (akind >= ZOMBIE) != (pass == 0) { continue; }
                        let (mut x, mut y) = (a.x[j], a.y[j]);
                        let (px, py) = (a.px[j], a.py[j]);
                        if (x - px).abs() < 8.0 && (y - py).abs() < 8.0 {
                            x = px + (x - px) * sim.alpha;
                            y = py + (y - py) * sim.alpha;
                        }
                        let f = a.flags[j];
                        let ph = a.phase[j] as u32;
                        let cycle = [0usize, 1, 0, 2];
                        let b = a.behavior[j];
                        let frame = if matches!(b, state::Z_FEED | state::Z_BASH | state::Z_SIEGE | state::R_HARVEST | state::C_CONVERT) {
                            1 + (((tick / 3) + ph) as usize & 1) // gnawing / pounding / harvesting / chanting
                        } else if b == state::Z_SCREAM {
                            0
                        } else if akind >= ZOMBIE {
                            cycle[((tick / if f & flag::FAST != 0 { 2 } else { 5 }) + ph) as usize & 3]
                        } else if f & flag::MOVING != 0 {
                            cycle[((tick / if f & flag::FAST != 0 { 2 } else { 4 }) + ph) as usize & 3]
                        } else {
                            0
                        };
                        let akind = a.kind[j];
                        let ch_idx = a.chassis[j];
                        if ch_idx != u16::MAX {
                            if let Some(ch) = sim.live.chassis.get(ch_idx as usize) {
                                if ch.alive {
                                    let scale = ch.sprite_scale.max(0.5);
                                    let half_n = n as f32 * 0.5;
                                    let r = (half_n * scale * std::f32::consts::SQRT_2).ceil() as i32;
                                    let (sin_h, cos_h) = a.heading[j].sin_cos();
                                    let ox = x.round() as i32 - lx0;
                                    let oy = y.round() as i32 - ly0;
                                    let grid = set.get(ch.sprite_kind.min(crate::sprites::KINDS.len() - 1), frame, 0);
                                    let map = match akind {
                                        ARMY => [0, slot::ARMY_VEH, slot::ARMY_ACCENT, slot::FLARE],
                                        CULTIST => [0, slot::CULT_BODY, slot::CULT_ACCENT, slot::FLARE],
                                        ALIEN => [0, slot::ALIEN_BODY, slot::ALIEN_CLAW, slot::FLASH],
                                        ROBOT => [0, slot::ROBOT_BODY, slot::ROBOT_EYE, slot::FLARE],
                                        BLOB => [0, slot::BLOB_BODY, slot::BLOB_CORE, slot::BLOB_CORE],
                                        ROGUE_TRAFFIC => [0, slot::ROGUE_CAR, slot::ROGUE_TRIM, slot::FLARE],
                                        TOURIST_BUS => [0, slot::BUS_BODY, slot::BUS_WINDOW, slot::FLARE],
                                        MIMES => [0, slot::MIME_BODY, slot::MIME_STRIPE, slot::FLARE],
                                        ZOMBIE => [0, slot::ZOMBIE_BODY, slot::ZOMBIE_CLAW, slot::BLOOD],
                                        _ => [0, slot::COP_BODY, slot::HUMAN_HEAD, slot::FLARE],
                                    };
                                    for dy in -r..=r {
                                        let py = oy + dy;
                                        if py < 0 || py >= lh as i32 { continue; }
                                        let dyf = dy as f32;
                                        for dx in -r..=r {
                                            let px = ox + dx;
                                            if px < 0 || px >= lw as i32 { continue; }
                                            let dxf = dx as f32;
                                            // Inverse rotate world offset into sprite-local space (facing North = heading 0?
                                            // Wait: sprite top row is forward, so forward = (cos_h, sin_h), right = (-sin_h, cos_h).
                                            let proj_right = dxf * (-sin_h) + dyf * cos_h;
                                            let proj_fwd = dxf * cos_h + dyf * sin_h;
                                            let sx = (proj_right / scale + half_n).floor() as i32;
                                            let sy = (-proj_fwd / scale + half_n).floor() as i32;
                                            if sx < 0 || sy < 0 || sx >= n || sy >= n { continue; }
                                            let v = grid[(sy * n + sx) as usize];
                                            if v == 0 { continue; }
                                            self.low[py as usize * lw + px as usize] = map[v as usize];
                                        }
                                    }
                                    continue;
                                }
                            }
                        }
                        if akind == TENTACLE { continue; }
                        let kind = match akind {
                            ZOMBIE => match a.variant[j] {
                                variant::SCREAMER => KIND_SCREAMER,
                                variant::BRUTE => KIND_BRUTE,
                                _ => KIND_ZOMBIE,
                            },
                            CULTIST => KIND_CULTIST,
                            ALIEN => KIND_ALIEN,
                            ROBOT => KIND_ROBOT,
                            ARMY => KIND_ARMY,
                            BLOB => KIND_BLOB,
                            MYCELIUM => KIND_SPORE,
                            HAZMAT => KIND_HAZMAT,
                            SCAVENGER => KIND_SCAVENGER,
                            RIOT_POLICE => KIND_RIOT,
                            WILDLIFE => KIND_WILDLIFE,
                            ROGUE_TRAFFIC => KIND_ROGUE_CAR,
                            PIGEONS => KIND_PIGEON,
                            TOURIST_BUS => KIND_BUS,
                            MIMES => KIND_MIME,
                            _ => KIND_HUMAN,
                        };
                        let grid = set.get(kind, frame, a.facing[j] as usize & 3);
                        let mut map = match akind {
                            ZOMBIE => [0, slot::ZOMBIE_BODY, slot::ZOMBIE_BODY, slot::ZOMBIE_CLAW],
                            CULTIST => [0, slot::CULT_BODY, slot::CULT_ACCENT, slot::CULT_BODY],
                            ALIEN => [0, slot::ALIEN_BODY, slot::ALIEN_BODY, slot::ALIEN_CLAW],
                            ROBOT => [0, slot::ROBOT_BODY, slot::ROBOT_BODY, slot::ROBOT_EYE],
                            ARMY => [0, slot::ARMY_BODY, slot::ARMY_ACCENT, slot::ARMY_BODY],
                            BLOB => [0, slot::BLOB_BODY, slot::BLOB_CORE, slot::BLOB_CORE],
                            MYCELIUM => [0, slot::SPORE_BODY, slot::SPORE_BODY, slot::SPORE_CAP],
                            HAZMAT => [0, slot::HAZMAT_BODY, slot::HAZMAT_VISOR, slot::HAZMAT_BODY],
                            SCAVENGER => [0, slot::SCAV_BODY, slot::SCAV_HOOD, slot::SCAV_BODY],
                            RIOT_POLICE => [0, slot::RIOT_BODY, slot::HUMAN_HEAD, slot::RIOT_SHIELD],
                            WILDLIFE => [0, slot::WILDLIFE_BODY, slot::WILDLIFE_BODY, slot::WILDLIFE_EYE],
                            ROGUE_TRAFFIC => [0, slot::ROGUE_CAR, slot::ROGUE_TRIM, slot::FLARE],
                            PIGEONS => [0, slot::PIGEON_BODY, slot::PIGEON_BODY, slot::PIGEON_WING],
                            TOURIST_BUS => [0, slot::BUS_BODY, slot::BUS_WINDOW, slot::FLARE],
                            MIMES => [0, slot::MIME_BODY, slot::MIME_STRIPE, slot::MIME_STRIPE],
                            _ => {
                                let body = if f & flag::ARMED != 0 { slot::COP_BODY } else { slot::HUMAN_BODY };
                                [0, body, slot::HUMAN_HEAD, body]
                            }
                        };
                        // Visible bites pulse red; hidden ones show nothing.
                        if akind == INFECTED && a.flags[j] & flag::CONCEALED == 0 && (tick + ph * 7) % 20 < 3 { map[1] = slot::BLOOD; map[3] = slot::BLOOD; }
                        if akind != ZOMBIE && akind != ROBOT && a.hit[j] > 0 && tick & 2 != 0 {
                            let b = if akind == ALIEN { slot::ALIEN_BLOOD } else { slot::BLOOD };
                            map[1] = b; map[3] = b;
                        }
                        if matches!(b, state::H_GRABBED | state::H_CAPTURED) && tick & 4 != 0 { map[1] = slot::BLOOD; map[3] = slot::BLOOD; }
                        if b == state::C_CONVERT && tick & 2 != 0 { map[2] = slot::FLASH; }
                        if b == state::C_SCATTER && tick & 2 != 0 { map[1] = slot::CIVIC; }
                        if matches!(b, state::A_CARRY | state::A_DELIVER) && tick & 4 != 0 { map[3] = slot::FLASH; }
                        if b == state::R_HARVEST && tick & 2 != 0 { map[3] = slot::FLARE; }
                        if b == state::HZ_EXTINGUISH && tick & 2 != 0 { map[2] = slot::FLASH; }
                        if b == state::RP_PUSH && tick & 2 != 0 { map[3] = slot::FLASH; }
                        if b == state::SC_LOOT && tick & 2 != 0 { map[2] = slot::FLARE; }
                        if b == state::PG_STARTLED && tick & 2 != 0 { map[3] = slot::FLASH; }
                        if b == state::MM_BOX && tick & 2 != 0 { map[2] = slot::FLASH; map[3] = slot::FLASH; }
                        if b == state::Z_SCREAM && tick & 4 != 0 { map[3] = slot::FLASH; }
                        if zombie && a.hit[j] > 0 && tick & 2 != 0 { map[1] = slot::FLASH; } // brute soaking a hit
                        if zombie && a.variant[j] == variant::SPRINTER && (tick + ph) & 4 == 0 { map[3] = slot::FLARE; } // sprinter accent
                        if a.flash[j] > 0 { map = [0, slot::FLASH, slot::FLASH, slot::FLASH]; }
                        let ox = (x - n as f32 * 0.5).round() as i32 - lx0;
                        let oy = (y - n as f32 * 0.5).round() as i32 - ly0;
                        for sy in 0..n {
                            let py = oy + sy;
                            if py < 0 || py >= lh as i32 { continue; }
                            for sx in 0..n {
                                let v = grid[(sy * n + sx) as usize];
                                if v == 0 { continue; }
                                let px = ox + sx;
                                if px < 0 || px >= lw as i32 { continue; }
                                self.low[py as usize * lw + px as usize] = map[v as usize];
                            }
                        }
                    }
                }
            }
        }
        // Fixed-size multi-segment Tentacle chains.
        if self.show_agents {
            for ch in &sim.live.tentacles {
                if !ch.alive || ch.extend <= 0.02 { continue; }
                let (mut px, mut py) = (ch.anchor_x - lx0 as f32, ch.anchor_y - ly0 as f32);
                for k in 0..crate::sim::TENTACLE_SEGS {
                    let (sx, sy) = (ch.seg_x[k] - lx0 as f32, ch.seg_y[k] - ly0 as f32);
                    let col = if k == crate::sim::TENTACLE_SEGS - 1 { slot::TENTACLE_TIP } else { slot::TENTACLE_BODY };
                    self.line(px, py, sx, sy, lw, lh, col);
                    self.put(sx, sy, lw, lh, col);
                    px = sx;
                    py = sy;
                }
            }
        }
        // Alerts.
        for t in &sim.tracers {
            self.line(t.x0 - lx0 as f32, t.y0 - ly0 as f32, t.x1 - lx0 as f32, t.y1 - ly0 as f32, lw, lh, slot::FLARE);
            self.put(t.x0 - lx0 as f32, t.y0 - ly0 as f32, lw, lh, slot::FLASH);
        }
        for f in &sim.flares {
            let on = (sim.tick >> 3) & 1 == 1;
            self.ring(f.x - lx0 as f32, f.y - ly0 as f32, if on { 4.0 } else { 3.0 }, lw, lh, slot::FLARE);
            self.put(f.x - lx0 as f32, f.y - ly0 as f32, lw, lh, if on { slot::FLASH } else { slot::FLARE });
        }
        for m in &sim.markers {
            let r = 4.0 + ((90 - m.t.min(90)) % 30) as f32 * 0.6;
            self.ring(m.x - lx0 as f32, m.y - ly0 as f32, r, lw, lh, slot::FLARE);
        }
        for d in &sim.supply_drops {
            let (sx, sy) = (d.x - lx0 as f32, d.y - ly0 as f32);
            let on = (sim.tick >> 4) & 1 == 1;
            self.ring(sx, sy, if on { 5.0 } else { 4.0 }, lw, lh, slot::FLARE);
            for k in -2i32..=2 {
                self.put(sx + k as f32, sy, lw, lh, slot::FLASH);
                self.put(sx, sy + k as f32, lw, lh, slot::FLASH);
            }
        }
        self.ripples(sim, lx0 as f32, ly0 as f32, 1.0, lw, lh);
    }

    /// Expanding amber rings: a double ring out to the full radius for screams, a small
    /// ring for bashing and hammering.
    #[allow(clippy::too_many_arguments)]
    fn ripples(&mut self, sim: &Sim, lx0: f32, ly0: f32, unit: f32, lw: usize, lh: usize) {
        for r in &sim.ripples {
            let k = 1.0 - r.t as f32 / RIPPLE_TICKS as f32;
            let (x, y) = (r.x / unit - lx0, r.y / unit - ly0);
            match r.kind {
                NoiseKind::Scream => {
                    let rad = (r.r * k / unit).max(1.0);
                    self.ring(x, y, rad, lw, lh, slot::FLARE);
                    if rad > 4.0 / unit { self.ring(x, y, rad - 3.0 / unit, lw, lh, slot::FLARE); }
                }
                // Gunshots already draw tracers; only bashing gets a small ring.
                NoiseKind::Bash => self.ring(x, y, (r.r * 0.15 * k / unit).max(1.0), lw, lh, slot::FLARE),
                _ => {}
            }
        }
    }

    // ------------------------------------------------------------ tiles

    fn fill_tiles(&mut self, sim: &Sim, lx0: i32, ly0: i32, lw: usize, lh: usize) {
        let w = &sim.world;
        let seed = (sim.tick / SLOW_EVERY) as u32;
        let live_c = sim.live.city;
        for ly in 0..lh {
            let ty = ly0 + ly as i32;
            for lx in 0..lw {
                let tx = lx0 + lx as i32;
                let t = sim.tile_at(tx, ty);
                let mut s = tile_slot(t);
                if self.show_agents && crate::world::walkable(t) {
                    if let Some(ci) = w.cities.iter().position(|c| c.contains_tile(tx, ty)) {
                        if ci != live_c {
                            let d = w.cities[ci].district_of_tile(tx, ty);
                            s = dormant_slot(sim, ci, d, hash01(tx, ty, seed), 1.0).unwrap_or(s);
                        }
                    }
                }
                self.low[ly * lw + lx] = s;
            }
        }
        let a = &sim.agents;
        let n = if self.show_agents { a.len() } else { 0 };
        for j in 0..n {
            let lx = (a.x[j] * 0.25) as i32 - lx0;
            let ly = (a.y[j] * 0.25) as i32 - ly0;
            if lx < 0 || ly < 0 || lx >= lw as i32 || ly >= lh as i32 { continue; }
            let s = match a.kind[j] {
                HUMAN if a.flags[j] & flag::ARMED != 0 => slot::COP_BODY,
                HUMAN => slot::HUMAN_BODY,
                INFECTED => slot::BLOOD,
                CULTIST => slot::CULT_BODY,
                ALIEN => slot::ALIEN_BODY,
                ROBOT => slot::ROBOT_BODY,
                ARMY if a.variant[j] == variant::ARMY_VEHICLE => slot::ARMY_VEH,
                ARMY => slot::ARMY_BODY,
                TENTACLE => slot::TENTACLE_TIP,
                BLOB => slot::BLOB_BODY,
                MYCELIUM => slot::SPORE_CAP,
                HAZMAT => slot::HAZMAT_BODY,
                SCAVENGER => slot::SCAV_BODY,
                RIOT_POLICE => slot::RIOT_BODY,
                WILDLIFE => slot::WILDLIFE_BODY,
                ROGUE_TRAFFIC => slot::ROGUE_CAR,
                PIGEONS => slot::PIGEON_BODY,
                TOURIST_BUS => slot::BUS_BODY,
                MIMES => slot::MIME_BODY,
                _ => slot::ZOMBIE_BODY,
            };
            let p = &mut self.low[ly as usize * lw + lx as usize];
            if rank(s) > rank(*p) { *p = s; }
        }
        self.overlays(sim, lx0 as f32, ly0 as f32, TILE, lw, lh, 1.0);
    }

    // ------------------------------------------------------------ regional

    fn fill_regional(&mut self, sim: &Sim, lx0: i32, ly0: i32, lw: usize, lh: usize) {
        let w = &sim.world;
        let live = &sim.live;
        // Live city: count agents per 4×4-tile cell.
        let lc = live.s as i32 / 4;
        self.counts.clear();
        self.counts.resize((lc * lc) as usize, [0; 3]);
        let a = &sim.agents;
        for j in 0..a.len() {
            let cx = ((a.x[j] * 0.0625) as i32 - live.ox / 4).clamp(0, lc - 1);
            let cy = ((a.y[j] * 0.0625) as i32 - live.oy / 4).clamp(0, lc - 1);
            let k = a.kind[j].min(2) as usize;
            let c = &mut self.counts[(cy * lc + cx) as usize][k];
            *c = c.saturating_add(1);
        }
        for ly in 0..lh {
            let cy = ly0 + ly as i32;
            for lx in 0..lw {
                let cx = lx0 + lx as i32;
                let mut s = if cx >= 0 && cy >= 0 && cx < self.rw && cy < self.rh { self.region[(cy * self.rw + cx) as usize] } else { slot::LAND };
                let (tx, ty) = (cx * 4, cy * 4);
                let th = (BAYER[((cy & 3) * 4 + (cx & 3)) as usize] + 0.5) / 16.0;
                if let Some(ci) = w.cities.iter().position(|c| c.contains_tile(tx, ty)) {
                    let gain = 1.6;
                    if ci == live.city {
                        let k = self.counts[(((ty - live.oy) / 4) * lc + (tx - live.ox) / 4) as usize];
                        let (h, i, z) = (k[0] as f32 / 16.0, k[1] as f32 / 16.0, k[2] as f32 / 16.0);
                        s = dither3(h, i, z, th, gain).unwrap_or(s);
                    } else {
                        let d = w.cities[ci].district_of_tile(tx, ty);
                        s = dormant_slot(sim, ci, d, th, gain).unwrap_or(s);
                    }
                }
                self.low[ly * lw + lx] = s;
            }
        }
        self.overlays(sim, lx0 as f32, ly0 as f32, TILE * 4.0, lw, lh, 0.5);
    }

    /// Transit packets, breach markers and flares for the zoomed-out modes.
    #[allow(clippy::too_many_arguments)]
    fn overlays(&mut self, sim: &Sim, lx0: f32, ly0: f32, unit: f32, lw: usize, lh: usize, ring_scale: f32) {
        let tick = sim.tick as f32 + sim.alpha;
        for p in &sim.graph.packets {
            let (x, y) = MacroGraph::position(p, &sim.world.edges, tick);
            let s = if p.z > 0 { slot::ZOMBIE_BODY } else if p.i > 0 { slot::BLOOD } else { slot::HUMAN_BODY };
            let (px, py) = (x / unit - lx0, y / unit - ly0);
            for (dx, dy) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] { self.put(px + dx - 0.5, py + dy - 0.5, lw, lh, s); }
        }
        for m in &sim.markers {
            let r = (3.0 + ((90 - m.t.min(90)) % 30) as f32 * 0.3) * ring_scale.max(0.6);
            self.ring(m.x / unit - lx0, m.y / unit - ly0, r, lw, lh, slot::FLARE);
        }
        for f in &sim.flares {
            self.ring(f.x / unit - lx0, f.y / unit - ly0, 2.0, lw, lh, slot::FLARE);
        }
        for d in &sim.supply_drops {
            let (px, py) = (d.x / unit - lx0, d.y / unit - ly0);
            self.ring(px, py, 2.5 * ring_scale.max(0.6), lw, lh, slot::FLARE);
            self.put(px, py, lw, lh, slot::FLASH);
        }
        self.ripples(sim, lx0, ly0, unit, lw, lh);
    }

    /// Overlay Bayer-dithered danger heatmap from the live city's coarse danger grid.
    fn apply_danger_overlay(&mut self, sim: &Sim, lx0: i32, ly0: i32, lw: usize, lh: usize, unit: f32) {
        let ref_v = sim.params.danger_ref.max(0.1);
        for ly in 0..lh {
            let wy = (ly0 + ly as i32) as f32 * unit;
            for lx in 0..lw {
                let wx = (lx0 + lx as i32) as f32 * unit;
                if !sim.live.danger_near(wx, wy) { continue; }
                let d = sim.live.danger_at(wx, wy);
                if d <= sim.params.danger_min { continue; }
                let norm = (d / (ref_v * 6.0)).clamp(0.0, 1.0);
                let th = (BAYER[(ly & 3) * 4 + (lx & 3)] + 0.5) / 16.0;
                if norm > th {
                    let s = if norm > 0.65 { slot::BLOOD } else { slot::FLARE };
                    self.low[ly * lw + lx] = s;
                }
            }
        }
    }

    /// Subtle deterministic weather cues in the low-res palette buffer.
    fn apply_weather_fx(&mut self, sim: &Sim, lw: usize, lh: usize) {
        let tick = sim.tick as i32;
        match sim.weather {
            Weather::Clear => {}
            Weather::Rain => {
                for ly in (0..lh).step_by(2) {
                    for lx in (0..lw).step_by(3) {
                        let h = hash01(lx as i32 + tick, ly as i32 - tick * 2, 77);
                        if h < 0.035 {
                            self.low[ly * lw + lx] = slot::CIVIC;
                            if ly + 1 < lh && lx > 0 {
                                self.low[(ly + 1) * lw + (lx - 1)] = slot::CIVIC;
                            }
                        }
                    }
                }
            }
            Weather::Fog => {
                for ly in 0..lh {
                    for lx in 0..lw {
                        let th = (BAYER[(ly & 3) * 4 + (lx & 3)] + 0.5) / 16.0;
                        if th < 0.14 {
                            let s = self.low[ly * lw + lx];
                            if !matches!(s, slot::FLARE | slot::FLASH | slot::BLOOD | slot::ZOMBIE_CLAW) {
                                self.low[ly * lw + lx] = slot::CIVIC;
                            }
                        }
                    }
                }
            }
        }
    }

    fn city_labels(&self, sim: &Sim, cam: &Camera, fb: &mut [u32], fw: usize, fh: usize) {
        let totals = sim.city_totals();
        for (ci, c) in sim.world.cities.iter().enumerate() {
            let (sx, sy) = cam.to_screen(c.x as f32 * TILE, c.y as f32 * TILE, fw, fh);
            let (h, i, z) = totals[ci];
            let tag = if ci == sim.live.city { "LIVE" } else { "AGGREGATED" };
            let l1 = format!("{} - {}", c.name, tag);
            let l2 = format!("{} OK  {} BITTEN  {} Z", h.round() as i64, i.round() as i64, z.round() as i64);
            let wpx = text_width(&l1, 2).max(text_width(&l2, 2)) as i32 + 10;
            let (x, y) = (sx as i32 + 8, sy as i32 + 8); // inside the city's top-left corner
            fill_rect(fb, fw, fh, x - 4, y - 4, wpx, 32, 0x1c1b19);
            draw_text(fb, fw, fh, x, y, &l1, 2, if ci == sim.live.city { 0xfacc15 } else { 0xf2efe6 });
            draw_text(fb, fw, fh, x, y + 14, &l2, 2, 0xd6d3ca);
        }
    }

    // ------------------------------------------------------------ primitives

    #[inline]
    fn put(&mut self, x: f32, y: f32, lw: usize, lh: usize, s: u8) {
        let (x, y) = (x.floor() as i32, y.floor() as i32);
        if x >= 0 && y >= 0 && (x as usize) < lw && (y as usize) < lh { self.low[y as usize * lw + x as usize] = s; }
    }
    #[allow(clippy::too_many_arguments)]
    fn line(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, lw: usize, lh: usize, s: u8) {
        let n = (x1 - x0).abs().max((y1 - y0).abs()).ceil().max(1.0) as i32;
        for k in 0..=n {
            let t = k as f32 / n as f32;
            self.put(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, lw, lh, s);
        }
    }
    fn ring(&mut self, x: f32, y: f32, r: f32, lw: usize, lh: usize, s: u8) {
        let n = (r * 6.0).max(8.0) as i32;
        for k in 0..n {
            let a = k as f32 / n as f32 * std::f32::consts::TAU;
            self.put(x + a.cos() * r, y + a.sin() * r, lw, lh, s);
        }
    }
}

/// Pick an occupant slot for a dormant district at dither threshold `th`.
#[inline]
fn dormant_slot(sim: &Sim, ci: usize, d: usize, th: f32, gain: f32) -> Option<u8> {
    let b = &sim.buckets[ci];
    let wk = b.walk[d].max(1.0);
    dither3(b.h[d] / wk, b.i[d] / wk, b.z[d] / wk, th, gain)
}

#[inline]
fn dither3(h: f32, i: f32, z: f32, th: f32, gain: f32) -> Option<u8> {
    let (z, i, h) = (z * gain, i * gain, h * gain);
    if th < z { Some(slot::ZOMBIE_BODY) } else if th < z + i { Some(slot::BLOOD) } else if th < z + i + h { Some(slot::HUMAN_BODY) } else { None }
}

/// HUD lines shared by the viewer and the headless renderer.
pub fn hud_lines(sim: &Sim, cam: &Camera, fps: f32, speed: f32, paused: bool, palette: usize, sprite_n: usize) -> Vec<String> {
    let totals = sim.city_totals();
    let (h, i, z) = totals.iter().fold((0.0, 0.0, 0.0), |a, t| (a.0 + t.0, a.1 + t.1, a.2 + t.2));
    let (th, ti, tz) = sim.graph.in_transit();
    let t = &sim.timing;
    let hist = sim.agents.state_histogram();
    let states: Vec<String> = crate::agents::state::NAMES.iter().zip(hist).filter(|(_, n)| *n > 0).map(|(n, c)| format!("{n} {c}")).collect();
    let mut extras = format!("{} {} {}", sim.clock(), sim.weather.name(), if sim.night() > 0.5 { "NIGHT" } else { "DAY" });
    if !sim.supply_drops.is_empty() {
        extras.push_str(&format!("  {} DROPS", sim.supply_drops.len()));
    }
    let fc = sim.faction_counts();
    let (cult_n, alien_n, robot_n, army_n) = (fc[2], fc[3], fc[4], fc[5]);
    let (tent_n, blob_n, myc_n) = (fc[6], fc[7], fc[16]);
    let (car_n, pig_n, bus_n, mime_n) = (fc[12], fc[13], fc[14], fc[15]);
    let mut lines = vec![
        format!("WORLD {:.0} OK  {:.0} BITTEN  {:.0} ZOMBIES  {} IN TRANSIT", h, i, z, th + ti + tz),
        format!("{} LIVE: {} AGENTS  {} UPDATED THIS TICK", sim.world.cities[sim.live.city].name, sim.agents.len(), t.processed),
        format!("TICK {:.2} MS (GRID {:.2} FIELDS {:.2} AGENTS {:.2} SEP {:.2})", t.total, t.grid, t.fields, t.agents, t.separation),
        format!("{} VIEW  {}X{} SPRITES  {}  SPEED {}X{}  {:.0} FPS  {}", cam.mode().name(), sprite_n, sprite_n, PALETTES[palette].name,
            speed, if paused { " PAUSED" } else { "" }, fps, extras),
        format!("FSM: {}", states.join("  ")),
    ];
    if cult_n + alien_n + robot_n + army_n + tent_n + blob_n + myc_n + car_n + pig_n + bus_n + mime_n + sim.live.shrines.len() + sim.live.hives.len() + sim.live.factories.len() + sim.live.outposts.len() > 0 {
        lines.push(format!(
            "FACTIONS: ARMY {army_n} (OP {})  CULT {cult_n} (SH {})  ALIEN {alien_n} (HV {})  ROBOT {robot_n} (FA {})  TENT {tent_n}  BLOB {blob_n}  MYC {myc_n} ({})",
            sim.live.outposts.len(), sim.live.shrines.len(), sim.live.hives.len(), sim.live.factories.len(), sim.live.mycelium_tiles
        ));
    }
    if car_n + pig_n + bus_n + mime_n + sim.live.mime_boxes.len() > 0 {
        lines.push(format!(
            "WACKY: CAR {car_n}  PIG {pig_n}  BUS {bus_n} (DR {})  MIME {mime_n} (BX {} HJ {})",
            sim.live.tourist_dropoffs, sim.live.mime_boxes.len(), sim.live.mime_hijacks
        ));
    }
    lines
}

pub fn draw_hud(fb: &mut [u32], fw: usize, fh: usize, lines: &[String], events: &[String]) {
    let w = lines.iter().map(|l| text_width(l, 2)).max().unwrap_or(0) as i32 + 16;
    fill_rect(fb, fw, fh, 0, 0, w, lines.len() as i32 * 14 + 10, 0x1c1b19);
    for (k, l) in lines.iter().enumerate() {
        draw_text(fb, fw, fh, 8, 6 + k as i32 * 14, l, 2, if k == 0 { 0xf2efe6 } else { 0xc9c5b9 });
    }
    let n = events.len() as i32;
    if n > 0 {
        let ew = events.iter().map(|l| text_width(l, 2)).max().unwrap_or(0) as i32 + 16;
        let y0 = fh as i32 - n * 14 - 10;
        fill_rect(fb, fw, fh, 0, y0, ew, n * 14 + 10, 0x1c1b19);
        for (k, l) in events.iter().enumerate() {
            let c = if l.starts_with("BREACH") { 0xfacc15 } else { 0xc9c5b9 };
            draw_text(fb, fw, fh, 8, y0 + 6 + k as i32 * 14, l, 2, c);
        }
    }
}
