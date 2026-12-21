//! ASCII sprite tables → validated `Slot` grids → baked N/E/S/W rotations.
//!
//! Sprites only carry `Slot` values (Empty/Body/Head/Claw). The actor type decides which
//! palette slot each one maps to, so sprite data never references colours.

use std::collections::HashMap;

#[repr(u8)]
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum Slot {
    Empty = 0,
    Body = 1,
    Head = 2,
    Claw = 3,
}

pub const KIND_HUMAN: usize = 0;
pub const KIND_ZOMBIE: usize = 1;
pub const KIND_SCREAMER: usize = 2;
pub const KIND_BRUTE: usize = 3;
pub const KIND_CULTIST: usize = 4;
pub const KIND_ALIEN: usize = 5;
pub const KIND_ROBOT: usize = 6;
pub const KIND_ARMY: usize = 7;
pub const KIND_VEHICLE: usize = 8;
pub const KIND_BLOB: usize = 9;
pub const KIND_SPORE: usize = 10;
pub const KIND_HAZMAT: usize = 11;
pub const KIND_SCAVENGER: usize = 12;
pub const KIND_RIOT: usize = 13;
pub const KIND_WILDLIFE: usize = 14;
pub const KIND_ROGUE_CAR: usize = 15;
pub const KIND_PIGEON: usize = 16;
pub const KIND_BUS: usize = 17;
pub const KIND_MIME: usize = 18;
pub const KINDS: [&str; 19] = [
    "human", "zombie", "screamer", "brute", "cultist", "alien", "robot", "army", "vehicle", "blob", "spore",
    "hazmat", "scavenger", "riot", "wildlife", "rogue_car", "pigeon", "bus", "mime",
];
pub const FRAMES: [[&str; 3]; 19] = [
    ["idle", "stepA", "stepB"],
    ["idle", "reachA", "reachB"],
    ["idle", "reachA", "reachB"],
    ["idle", "reachA", "reachB"],
    ["idle", "stepA", "stepB"],
    ["idle", "reachA", "reachB"],
    ["idle", "reachA", "reachB"],
    ["idle", "stepA", "stepB"],
    ["idle", "stepA", "stepB"],
    ["idle", "reachA", "reachB"],
    ["idle", "reachA", "reachB"],
    ["idle", "stepA", "stepB"],
    ["idle", "stepA", "stepB"],
    ["idle", "stepA", "stepB"],
    ["idle", "reachA", "reachB"],
    ["idle", "stepA", "stepB"],
    ["idle", "reachA", "reachB"],
    ["idle", "stepA", "stepB"],
    ["idle", "stepA", "stepB"],
];
pub const FACINGS: usize = 4; // N, E, S, W

pub const DEFAULT_TABLE: &str = include_str!("../assets/sprites.txt");

/// All frames × facings for one grid size, flat: `((kind*3 + frame)*4 + facing) * n*n`.
pub struct SpriteSet {
    pub n: usize,
    data: Vec<u8>,
}

impl SpriteSet {
    #[inline]
    pub fn get(&self, kind: usize, frame: usize, facing: usize) -> &[u8] {
        let s = self.n * self.n;
        let i = ((kind * 3 + frame) * FACINGS + facing) * s;
        &self.data[i..i + s]
    }
}

pub struct SpriteBank {
    pub s4: SpriteSet,
    pub s3: SpriteSet,
}

impl SpriteBank {
    pub fn set(&self, n: usize) -> &SpriteSet {
        if n == 3 { &self.s3 } else { &self.s4 }
    }
    pub fn default_bank() -> Self {
        parse(DEFAULT_TABLE).expect("built-in sprite table is valid")
    }
}

fn symbol(kind: usize, ch: char) -> Option<u8> {
    match (kind, ch) {
        (_, '.') => Some(Slot::Empty as u8),
        (KIND_HUMAN | KIND_CULTIST | KIND_ARMY | KIND_VEHICLE | KIND_HAZMAT | KIND_SCAVENGER | KIND_RIOT | KIND_ROGUE_CAR | KIND_BUS | KIND_MIME, 'H') => Some(Slot::Body as u8),
        (KIND_HUMAN | KIND_CULTIST | KIND_ARMY | KIND_VEHICLE | KIND_HAZMAT | KIND_SCAVENGER | KIND_RIOT | KIND_ROGUE_CAR | KIND_BUS | KIND_MIME, 'o') => Some(Slot::Head as u8),
        (KIND_ZOMBIE | KIND_SCREAMER | KIND_BRUTE | KIND_ALIEN | KIND_ROBOT | KIND_BLOB | KIND_SPORE | KIND_WILDLIFE | KIND_PIGEON, 'z') => Some(Slot::Body as u8),
        (KIND_ZOMBIE | KIND_SCREAMER | KIND_BRUTE | KIND_ALIEN | KIND_ROBOT | KIND_VEHICLE | KIND_BLOB | KIND_SPORE | KIND_RIOT | KIND_WILDLIFE | KIND_ROGUE_CAR | KIND_PIGEON | KIND_BUS | KIND_MIME, 'c') => Some(Slot::Claw as u8),
        _ => None,
    }
}

/// Clockwise 90° about the grid centre: new[y][x] = old[n-1-x][y].
pub fn rotate_cw(g: &[u8], n: usize) -> Vec<u8> {
    let mut r = vec![0u8; n * n];
    for y in 0..n {
        for x in 0..n {
            r[y * n + x] = g[(n - 1 - x) * n + y];
        }
    }
    r
}

/// Parse and validate a sprite table. Every error is reported with its line number.
pub fn parse(text: &str) -> Result<SpriteBank, Vec<String>> {
    struct Cur { n: usize, kind: usize, frame: usize, line: usize, rows: Vec<Vec<u8>>, bad: bool }
    let mut errs = Vec::new();
    let mut out: HashMap<(usize, usize, usize), Vec<u8>> = HashMap::new();
    let mut cur: Option<Cur> = None;
    let mut skip = false;

    let close = |cur: &mut Option<Cur>, errs: &mut Vec<String>, out: &mut HashMap<_, _>| {
        if let Some(c) = cur.take() {
            if c.bad { return; }
            if c.rows.len() != c.n {
                errs.push(format!("line {}: {}x{} {}.{} has {} rows, needs {}", c.line, c.n, c.n, KINDS[c.kind], FRAMES[c.kind][c.frame], c.rows.len(), c.n));
            } else {
                out.insert((c.n, c.kind, c.frame), c.rows.concat());
            }
        }
    };

    for (i, raw) in text.lines().enumerate() {
        let ln = i + 1;
        let s = raw.split('#').next().unwrap_or("").trim();
        if s.is_empty() { continue; }
        if s.starts_with('[') {
            close(&mut cur, &mut errs, &mut out);
            skip = true;
            let inner = s.trim_start_matches('[').trim_end_matches(']');
            let mut parts = inner.split_whitespace();
            let (Some(size), Some(name), None) = (parts.next(), parts.next(), parts.next()) else {
                errs.push(format!("line {ln}: header should look like [4x4 human.idle]"));
                continue;
            };
            let dims: Vec<&str> = size.split('x').collect();
            let n = match dims.as_slice() {
                [a, b] if a == b && (*a == "3" || *a == "4") => a.parse::<usize>().unwrap(),
                _ => { errs.push(format!("line {ln}: size must be 3x3 or 4x4")); continue; }
            };
            let Some((k, f)) = name.split_once('.') else {
                errs.push(format!("line {ln}: name should be kind.frame, e.g. human.idle"));
                continue;
            };
            let Some(kind) = KINDS.iter().position(|x| *x == k) else {
                errs.push(format!("line {ln}: kind must be human or zombie"));
                continue;
            };
            let Some(frame) = FRAMES[kind].iter().position(|x| *x == f) else {
                errs.push(format!("line {ln}: {} frames are {}", k, FRAMES[kind].join(", ")));
                continue;
            };
            if out.contains_key(&(n, kind, frame)) {
                errs.push(format!("line {ln}: {n}x{n} {k}.{f} is defined twice"));
                continue;
            }
            skip = false;
            cur = Some(Cur { n, kind, frame, line: ln, rows: Vec::new(), bad: false });
            continue;
        }
        if skip { continue; }
        let Some(c) = cur.as_mut() else {
            errs.push(format!("line {ln}: row outside any [NxN kind.frame] header"));
            skip = true;
            continue;
        };
        if c.bad { continue; }
        let cells: Vec<char> = s.chars().filter(|ch| !ch.is_whitespace()).collect();
        if c.rows.len() >= c.n {
            errs.push(format!("line {ln}: extra row (needs {})", c.n));
            c.bad = true;
            continue;
        }
        if cells.len() != c.n {
            errs.push(format!("line {ln}: row is {} wide, needs {}", cells.len(), c.n));
            c.bad = true;
            continue;
        }
        let mut row = Vec::with_capacity(c.n);
        for ch in cells {
            match symbol(c.kind, ch) {
                Some(v) => row.push(v),
                None => {
                    errs.push(format!("line {ln}: '{ch}' isn't valid in a {} sprite", KINDS[c.kind]));
                    c.bad = true;
                    break;
                }
            }
        }
        if !c.bad { c.rows.push(row); }
    }
    close(&mut cur, &mut errs, &mut out);

    for n in [4usize, 3] {
        for kind in 0..KINDS.len() {
            for frame in 0..3 {
                if !out.contains_key(&(n, kind, frame)) {
                    errs.push(format!("missing {n}x{n} {}.{}", KINDS[kind], FRAMES[kind][frame]));
                }
            }
        }
    }
    if !errs.is_empty() { return Err(errs); }

    let bake = |n: usize| {
        let mut data = Vec::with_capacity(KINDS.len() * 3 * FACINGS * n * n);
        for kind in 0..KINDS.len() {
            for frame in 0..3 {
                let mut g = out[&(n, kind, frame)].clone();
                for _ in 0..FACINGS {
                    data.extend_from_slice(&g);
                    g = rotate_cw(&g, n);
                }
            }
        }
        SpriteSet { n, data }
    };
    Ok(SpriteBank { s4: bake(4), s3: bake(3) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_table_parses_and_rotates() {
        let b = SpriteBank::default_bank();
        let n = b.s4.get(KIND_ZOMBIE, 0, 0);
        assert_eq!(n[0], Slot::Claw as u8);
        // East facing: the head sits to the right of the shoulder column.
        let e = b.s4.get(KIND_HUMAN, 0, 1);
        assert_eq!(e[1 * 4 + 2], Slot::Head as u8);
        assert_eq!(e[0 * 4 + 1], Slot::Body as u8);
        // Four rotations return to north.
        let n4 = b.s4.get(KIND_HUMAN, 1, 0).to_vec();
        let mut g = n4.clone();
        for _ in 0..4 { g = rotate_cw(&g, 4); }
        assert_eq!(g, n4);
    }

    #[test]
    fn screamer_frames_exist() {
        let b = SpriteBank::default_bank();
        assert_eq!(b.s4.get(KIND_SCREAMER, 0, 0)[0], Slot::Claw as u8);
        assert_eq!(b.s3.get(KIND_SCREAMER, 2, 0).len(), 9);
    }

    #[test]
    fn rejects_bad_tables() {
        let bad = "[4x4 human.idle]\n. . .\n";
        let e = parse(bad).err().unwrap();
        assert!(e.iter().any(|m| m.contains("3 wide")));
        let bad2 = "[4x4 zombie.idle]\nH . . .\n. . . .\n. . . .\n. . . .\n";
        assert!(parse(bad2).err().unwrap().iter().any(|m| m.contains("isn't valid")));
    }

    #[test]
    fn phase2_faction_sprites_parse_and_rotate() {
        let b = SpriteBank::default_bank();
        for kind in [KIND_CULTIST, KIND_ALIEN, KIND_ROBOT, KIND_ARMY, KIND_BLOB, KIND_SPORE] {
            for frame in 0..3 {
                let g4 = b.s4.get(kind, frame, 0);
                assert_eq!(g4.len(), 16);
                let mut rot = g4.to_vec();
                for _ in 0..4 { rot = rotate_cw(&rot, 4); }
                assert_eq!(rot, g4);
                assert_eq!(b.s3.get(kind, frame, 0).len(), 9);
            }
        }
    }

    #[test]
    fn phase3_faction_sprites_parse_and_rotate() {
        let b = SpriteBank::default_bank();
        for kind in [KIND_HAZMAT, KIND_SCAVENGER, KIND_RIOT, KIND_WILDLIFE] {
            for frame in 0..3 {
                let g4 = b.s4.get(kind, frame, 0);
                assert_eq!(g4.len(), 16);
                let mut rot = g4.to_vec();
                for _ in 0..4 { rot = rotate_cw(&rot, 4); }
                assert_eq!(rot, g4);
                assert_eq!(b.s3.get(kind, frame, 0).len(), 9);
            }
        }
    }

    #[test]
    fn phase4_faction_sprites_parse_and_rotate() {
        let b = SpriteBank::default_bank();
        for kind in [KIND_ROGUE_CAR, KIND_PIGEON, KIND_BUS, KIND_MIME] {
            for frame in 0..3 {
                let g4 = b.s4.get(kind, frame, 0);
                assert_eq!(g4.len(), 16);
                let mut rot = g4.to_vec();
                for _ in 0..4 { rot = rotate_cw(&rot, 4); }
                assert_eq!(rot, g4);
                assert_eq!(b.s3.get(kind, frame, 0).len(), 9);
            }
        }
    }
}
