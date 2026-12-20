//! Semantic palette slots. Everything the renderer draws is a slot index; a palette maps
//! slots to 0RGB colours. Swapping 4-bit ⇄ 2-bit is one table swap.

pub mod slot {
    pub const EMPTY: u8 = 0;
    pub const LAND: u8 = 1;
    pub const ASPHALT: u8 = 2;
    pub const SIDEWALK: u8 = 3;
    pub const FLOOR: u8 = 4;
    pub const WALL: u8 = 5;
    pub const BARRICADE: u8 = 6;
    pub const HUMAN_BODY: u8 = 7;
    pub const HUMAN_HEAD: u8 = 8;
    pub const ZOMBIE_BODY: u8 = 9;
    pub const ZOMBIE_CLAW: u8 = 10;
    pub const BLOOD: u8 = 11;
    pub const FLARE: u8 = 12;
    pub const FLASH: u8 = 13;
    /// Tiled civic floor (police, hospital, offices, mall).
    pub const CIVIC: u8 = 14;
    /// Grass: parks and yards.
    pub const PARK: u8 = 15;
    pub const COUNT: usize = 16;
}

pub struct Palette {
    pub name: &'static str,
    pub rgb: [u32; slot::COUNT],
}

/// 4-bit reference "Urban Triage".
pub const URBAN_TRIAGE: Palette = Palette {
    name: "4-BIT",
    rgb: [
        0x000000, // empty
        0xa9a492, // land
        0xc9c5b9, // asphalt
        0xdedad0, // sidewalk
        0xd3cfc4, // floor
        0x46484d, // wall
        0x6b6a66, // barricade
        0x3b82f6, // human body
        0xffffff, // human head
        0x4d7c0f, // zombie body
        0xa3e635, // zombie claw
        0xdc2626, // blood / bite
        0xfacc15, // flare / gunfire
        0xffffff, // flash
        0xc4cad0, // civic floor
        0xb3b08c, // park / yard
    ],
};

const T: [u32; 4] = [0xf2efe6, 0xa8a395, 0x5a5750, 0x1c1b19]; // lightest → darkest

/// 2-bit: ground light, structure dark, humans lightest, zombies darkest.
pub const TWO_BIT: Palette = Palette {
    name: "2-BIT",
    rgb: [T[1], T[1], T[1], T[1], T[1], T[2], T[2], T[0], T[0], T[3], T[3], T[3], T[0], T[0], T[1], T[1]],
};

pub const PALETTES: [&Palette; 2] = [&URBAN_TRIAGE, &TWO_BIT];
