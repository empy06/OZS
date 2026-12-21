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
    /// Armed humans (police, checkpoint guards, armed survivors). Civilians use HUMAN_BODY.
    pub const COP_BODY: u8 = 16;
    pub const CULT_BODY: u8 = 17;
    pub const CULT_ACCENT: u8 = 18;
    pub const ALIEN_BODY: u8 = 19;
    pub const ALIEN_CLAW: u8 = 20;
    pub const ROBOT_BODY: u8 = 21;
    pub const ROBOT_EYE: u8 = 22;
    pub const HARVESTED: u8 = 23;
    pub const HIVE_TILE: u8 = 24;
    pub const FACTORY_TILE: u8 = 25;
    pub const SHRINE_TILE: u8 = 26;
    pub const ARMY_BODY: u8 = 27;
    pub const ARMY_ACCENT: u8 = 28;
    pub const ARMY_VEH: u8 = 29;
    pub const OUTPOST_TILE: u8 = 30;
    pub const TENTACLE_BODY: u8 = 31;
    pub const TENTACLE_TIP: u8 = 32;
    pub const BLOB_BODY: u8 = 33;
    pub const BLOB_CORE: u8 = 34;
    pub const MYCELIUM_TILE: u8 = 35;
    pub const SPORE_BODY: u8 = 36;
    pub const SPORE_CAP: u8 = 37;
    pub const SEWER_TILE: u8 = 38;
    pub const HAZMAT_BODY: u8 = 39;
    pub const HAZMAT_VISOR: u8 = 40;
    pub const SCAV_BODY: u8 = 41;
    pub const SCAV_HOOD: u8 = 42;
    pub const RIOT_BODY: u8 = 43;
    pub const RIOT_SHIELD: u8 = 44;
    pub const WILDLIFE_BODY: u8 = 45;
    pub const WILDLIFE_EYE: u8 = 46;
    pub const FIRE_TILE: u8 = 47;
    pub const QUARANTINE_TILE: u8 = 48;
    pub const SAFEHOUSE_TILE: u8 = 49;
    pub const ROGUE_CAR: u8 = 50;
    pub const ROGUE_TRIM: u8 = 51;
    pub const PIGEON_BODY: u8 = 52;
    pub const PIGEON_WING: u8 = 53;
    pub const BUS_BODY: u8 = 54;
    pub const BUS_WINDOW: u8 = 55;
    pub const MIME_BODY: u8 = 56;
    pub const MIME_STRIPE: u8 = 57;
    pub const MIME_BOX_TILE: u8 = 58;
    /// Alien blood: acid green.
    pub const ALIEN_BLOOD: u8 = 59;
    pub const COUNT: usize = 60;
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
        0xdedad0, // floor (shares the sidewalk colour, freeing one for armed humans)
        0x46484d, // wall
        0x6b6a66, // barricade
        0xa21caf, // civilian body (plum)
        0xffffff, // human head
        0x4d7c0f, // zombie body
        0xa3e635, // zombie claw
        0xdc2626, // blood / bite
        0xfacc15, // flare / gunfire
        0xffffff, // flash
        0xc4cad0, // civic floor
        0xb3b08c, // park / yard
        0x3b82f6, // armed human body (police blue)
        0xd97706, // cultist body (amber robe)
        0xfde047, // cultist accent (bright gold)
        0x0f766e, // alien body (deep teal)
        0x2dd4bf, // alien claw (cyan-teal)
        0x64748b, // robot body (slate steel)
        0xf97316, // robot eye (orange visor)
        0x8c8475, // harvested tile (rubble)
        0x115e59, // hive tile (organic resin)
        0x334155, // factory tile (industrial pad)
        0x78350f, // shrine tile (ritual stone)
        0x4d6b3c, // army body (olive drab)
        0xd6c79c, // army accent (khaki/helmet)
        0x365314, // army vehicle hull (dark olive)
        0x475569, // outpost tile (motor-pool pad)
        0x7f1d1d, // tentacle body (deep crimson-brown)
        0xf43f5e, // tentacle tip (bright rose-red)
        0x84cc16, // blob body (acid slime)
        0xfef08a, // blob core (sickly glow)
        0x581c87, // mycelium tile (dark fungal violet)
        0x7e22ce, // spore-walker body (purple husk)
        0xe879f9, // spore-walker cap (bright magenta)
        0x1e293b, // sewer tile (dark manhole iron)
        0xeab308, // hazmat body (safety yellow)
        0x0ea5e9, // hazmat visor (bright cyan)
        0x78716c, // scavenger body (dusty stone)
        0xf59e0b, // scavenger hood (warm ochre)
        0x1e3a8a, // riot police body (deep navy)
        0x93c5fd, // riot shield (pale steel blue)
        0x92400e, // wildlife body (rust brown)
        0xfef08a, // wildlife eye (pale amber)
        0xf97316, // fire tile (vivid orange)
        0xfacc15, // quarantine barrier (caution yellow)
        0x57534e, // safehouse tile (crates / concrete)
        0xdc2626, // rogue car hull (vivid red)
        0xfef08a, // rogue car headlight/stripe
        0x94a3b8, // pigeon body (slate blue-grey)
        0xe2e8f0, // pigeon wingtip (pale grey-white)
        0xe11d48, // tourist bus hull (crimson-rose)
        0x38bdf8, // tourist bus window (bright sky)
        0x18181b, // mime body (crisp black)
        0xf8fafc, // mime stripe (bright white)
        0xbae6fd, // mime box tile (faint shimmering invisible wall)
        0x22c55e, // alien blood (acid green)
    ],
};

const T: [u32; 4] = [0xf2efe6, 0xa8a395, 0x5a5750, 0x1c1b19]; // lightest → darkest

/// 2-bit: ground light, structure dark, humans lightest, zombies darkest.
pub const TWO_BIT: Palette = Palette {
    name: "2-BIT",
    rgb: [
        T[1], T[1], T[1], T[1], T[1], T[2], T[2], T[0], T[0], T[3], T[3], T[3], T[0], T[0], T[1], T[1], T[0],
        T[2], T[0], T[3], T[0], T[2], T[0], T[1], T[3], T[2], T[2], T[2], T[0], T[3], T[2],
        T[3], T[0], T[2], T[0], T[3], T[2], T[0], T[3],
        T[0], T[3], T[2], T[1], T[3], T[0], T[3], T[0], T[0], T[2], T[2],
        T[3], T[0], T[1], T[0], T[2], T[0], T[3], T[0], T[1],
        T[3], // alien blood
    ],
};

pub const PALETTES: [&Palette; 2] = [&URBAN_TRIAGE, &TWO_BIT];

fn mix(c: u32, to: u32, t: f32) -> u32 {
    let ch = |v: u32, s: u32| ((v >> s) & 255) as f32;
    let m = |s: u32| ((ch(c, s) + (ch(to, s) - ch(c, s)) * t).round() as u32) << s;
    m(16) | m(8) | m(0)
}

/// The palette for a given amount of night (0 day … 1 night). Because everything is drawn
/// as slots, night is just another slot → colour table:
/// - 4-bit: terrain sinks into blue-black, actors dim a little, and claws, flares, flashes
///   and blood stay at full strength, so they pop in the dark.
/// - 2-bit: a straight remap of the four tones (ground goes dark, zombies go light).
pub fn with_night(p: usize, night: f32) -> [u32; slot::COUNT] {
    let base = PALETTES[p].rgb;
    if night <= 0.0 { return base; }
    if p == 1 {
        if night < 0.5 { return base; }
        //            empty land  asph  side  floor wall  barr  hbody hhead zbody zclaw blood flare flash civic park  cop   cbody cacc  abody aclaw rbody reye  harv  hive  fact  shrn  army  aacc  aveh  opst  tbody ttip  bbody bcore myc   sbody scap  sewer hzbd  hzvs  scbd  schd  rpbd  rpsh  wlbd  wley  fire  quar  safe  rcar  rtrm  pgbd  pgwg  busb  busw  mmbd  mmst  mmbx  ablood
        let map = [2usize, 2, 2, 2, 2, 3, 3, 0, 0, 1, 1, 3, 0, 0, 2, 2, 0, 1, 0, 1, 0, 1, 0, 2, 3, 3, 3, 1, 0, 1, 3, 3, 0, 1, 0, 3, 1, 0, 3, 0, 0, 1, 0, 2, 0, 2, 0, 0, 1, 2, 1, 0, 1, 0, 1, 0, 3, 0, 1, 3];
        let mut out = base;
        for (k, m) in map.iter().enumerate() { out[k] = T[*m]; }
        return out;
    }
    let dark = 0x161b2a;
    let mut out = base;
    for (k, c) in out.iter_mut().enumerate() {
        let t = match k as u8 {
            slot::LAND | slot::ASPHALT | slot::SIDEWALK | slot::FLOOR | slot::CIVIC | slot::PARK | slot::HARVESTED => 0.7,
            slot::WALL | slot::BARRICADE | slot::HIVE_TILE | slot::FACTORY_TILE | slot::SHRINE_TILE | slot::OUTPOST_TILE | slot::SEWER_TILE | slot::MYCELIUM_TILE | slot::QUARANTINE_TILE | slot::SAFEHOUSE_TILE | slot::MIME_BOX_TILE => 0.6,
            slot::HUMAN_BODY | slot::COP_BODY | slot::ZOMBIE_BODY | slot::CULT_BODY | slot::ALIEN_BODY | slot::ROBOT_BODY | slot::ARMY_BODY | slot::ARMY_VEH | slot::TENTACLE_BODY | slot::BLOB_BODY | slot::SPORE_BODY | slot::HAZMAT_BODY | slot::SCAV_BODY | slot::RIOT_BODY | slot::WILDLIFE_BODY | slot::ROGUE_CAR | slot::PIGEON_BODY | slot::BUS_BODY | slot::MIME_BODY => 0.3,
            slot::HUMAN_HEAD | slot::ARMY_ACCENT | slot::SCAV_HOOD | slot::RIOT_SHIELD | slot::PIGEON_WING | slot::MIME_STRIPE => 0.15,
            _ => 0.0,
        };
        *c = mix(*c, dark, t * night);
    }
    out
}
