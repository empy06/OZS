//! Building catalogue. Every lot in a city becomes one [`Building`] with a kind, a rect
//! and its exterior doors. Some kinds are landmarks (labelled on the map) and some are
//! holdouts (survivors rally there and barricade the doors).

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Kind {
    House,
    Apartment,
    Shop,
    Office,
    Supermarket,
    Mall,
    Police,
    Hospital,
    School,
    Church,
    FireStation,
    GasStation,
    Warehouse,
    Parking,
    Park,
    Plaza,
}

impl Kind {
    pub const ALL: [Kind; 16] = [
        Kind::House, Kind::Apartment, Kind::Shop, Kind::Office, Kind::Supermarket, Kind::Mall, Kind::Police, Kind::Hospital,
        Kind::School, Kind::Church, Kind::FireStation, Kind::GasStation, Kind::Warehouse, Kind::Parking, Kind::Park, Kind::Plaza,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Kind::House => "HOUSE",
            Kind::Apartment => "APARTMENTS",
            Kind::Shop => "SHOPS",
            Kind::Office => "OFFICES",
            Kind::Supermarket => "SUPERMARKET",
            Kind::Mall => "MALL",
            Kind::Police => "POLICE HQ",
            Kind::Hospital => "HOSPITAL",
            Kind::School => "SCHOOL",
            Kind::Church => "CHURCH",
            Kind::FireStation => "FIRE STATION",
            Kind::GasStation => "GAS",
            Kind::Warehouse => "WAREHOUSE",
            Kind::Parking => "PARKING",
            Kind::Park => "PARK",
            Kind::Plaza => "PLAZA",
        }
    }

    /// Survivors rally to these and barricade them.
    pub fn holdout(self) -> bool {
        matches!(self, Kind::Police | Kind::Hospital | Kind::Mall | Kind::School | Kind::Church | Kind::FireStation | Kind::Supermarket)
    }

    /// Labelled on the map.
    pub fn landmark(self) -> bool {
        self.holdout() || matches!(self, Kind::GasStation | Kind::Warehouse | Kind::Park)
    }
}

#[derive(Clone, Debug)]
pub struct Door {
    /// The two tiles of the doorway (world tile coords).
    pub tiles: [(i32, i32); 2],
    /// Unit step pointing into the building.
    pub inward: (i32, i32),
}

impl Door {
    /// World-unit point a couple of tiles inside the doorway (where a fortifier stands).
    pub fn inside_point(&self, tile: f32) -> (f32, f32) {
        let cx = (self.tiles[0].0 + self.tiles[1].0) as f32 * 0.5 + 0.5;
        let cy = (self.tiles[0].1 + self.tiles[1].1) as f32 * 0.5 + 0.5;
        ((cx + self.inward.0 as f32 * 2.0) * tile, (cy + self.inward.1 as f32 * 2.0) * tile)
    }
}

#[derive(Clone, Debug)]
pub struct Building {
    pub kind: Kind,
    pub city: usize,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    pub doors: Vec<Door>,
}

impl Building {
    pub fn center_tile(&self) -> (f32, f32) { (self.x as f32 + self.w as f32 * 0.5, self.y as f32 + self.h as f32 * 0.5) }
}
