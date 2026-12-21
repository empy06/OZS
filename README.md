# Open Zombie Sandbox (OZS)

![Police HQ up close, a breached holdout under siege, the Metro city plan, and the regional view](docs/zoom-levels.png)

A top-down zombie outbreak sim in Rust: four cities with about 140,000 people, 62,000 of them simulated as live agents, plus 4×4 indexed sprites, semantic zoom and highway migration between cities.

```
cargo run --release --bin viewer          # window (minifb)
cargo run --release --bin bench           # headless benchmark, 1,800 ticks
cargo run --release --bin bench -- --ticks 10800 --states
cargo run --release --bin bench -- --shots out/      # PNG at every zoom level
cargo run --release --bin bench -- --video ozs.mp4   # scripted fly-through (needs ffmpeg)
cargo run --release --bin bench -- --clip front.mp4   # 20 s street-level clip of the outbreak front
cargo run --release --bin bench -- --clip siege.mp4 --siege   # ...or of the busiest holdout siege
cargo run --release --bin bench -- --fps [--res 1920x1080]   # frame-time benchmark
cargo run --release --example tune                    # A/B outbreak pace across seeds
cargo test --release
```

**Viewer controls.** Drag to pan, scroll to zoom, right-click to drop a flare. Other keys:

| Key | Action |
|---|---|
| WASD / arrows | pan |
| Q E / − = | zoom |
| 1 2 3 4 | jump to Metro, Harbor, Ridge, Pine |
| Space | pause |
| [ ] | speed (0.5× to 16×) |
| P | 4-bit / 2-bit palette |
| G | 4×4 / 3×3 sprites |
| L | LOD on / off |
| C | drop a supply crate at the cursor |
| Z | spawn an outbreak (5 zombies) at the cursor |
| X | airstrike at the cursor |
| R | cycle weather (clear → rain → fog) |
| H | danger heatmap on / off |
| K | spawn 5 cultists at the cursor |
| V | spawn 5 aliens at the cursor |
| B | spawn 5 robots at the cursor |
| M | spawn an Army squad (4 infantry, 1 vehicle) at the cursor |
| T / O / N | spawn a tentacle / a blob / a mycelium patch at the cursor |
| F | start a fire at the cursor |
| Y / U / I / J | spawn Hazmat (4) / Scavengers (5) / Riot Police (5) / wildlife (6) at the cursor |
| 6 / 7 / 8 / 9 | spawn rogue traffic (2) / pigeons (10) / a tourist bus / mimes (4) at the cursor |
| 0 | spawn every enabled faction at its base |
| 5 | cycle faction presets (outbreak → 5-way → chaos) and restart |
| Tab | all-vs-all chaos hostility on / off |

If a `sprites.txt` exists in the working directory, the viewer loads it in place of the built-in table (`assets/sprites.txt`). Invalid tables are reported line by line, and the viewer falls back to the defaults.

## Procedural cities

`citygen.rs` lays the shared road lattice, then plans lots by zone. Landmarks come first, as 2×2 or 2×1 superblocks that merge away the roads between them (never the avenues that carry a highway). The rest fills in by distance from the centre: a downtown core of offices, apartments and shops; a mixed middle ring; residential outskirts with houses and parks; and one industrial side of warehouses.

There are 16 building kinds: house, apartments, shops, offices, supermarket, mall, police HQ, hospital, school, church, fire station, gas station, warehouse, parking, park and plaza. Each has its own generator:

- **Interiors** are partitioned into rooms (BSP) with two-tile doorways. Hospitals get a corridor cross with wards; schools get a gym and classrooms; fire stations get garage bays with a truck.
- **Furniture** (beds, desks, shelves, pews, crates, cars, pumps) always stays one tile clear of a doorway. A test flood-fills every city from its highway gate and requires over 98.5% of walkable tiles to be reachable.
- **Civic buildings** have their own tiled floor colour. Landmarks are labelled on the map.
- **Police HQs** spawn mostly armed officers with double ammo; fire stations have a few armed crew.

## Architecture (spec steps → modules)

| Step | Module | What it does |
|---|---|---|
| 1. SoA + fixed timestep | `agents.rs`, `Sim::advance` | One `Vec` per field, a 131k preallocated pool, dense `u32` indices and swap-remove compaction. The 30 Hz accumulator clamps `dt` and caps steps per frame, and the renderer interpolates with `alpha`. |
| 2. Uniform grid | `grid.rs` | Rebuilt every tick with a counting sort. Cells are 12 units, the sense radius, so every query reads its own cell plus the 8 around it. |
| 3. Flow fields + instanced sprites | `flow.rs`, `render.rs` | Three fields per live city. Hunt leads zombies to humans; threat leads humans away from zombies; evac leads to the gates. Each field is an integration pass (BFS) plus a vector pass, rebuilt into a back buffer in 32k-node slices per tick, so it never causes a spike. |
| 4. LOD + density buckets | `lod.rs`, `Sim::set_view` | Visible districts run at full rate with separation and walk cycles; off-screen districts run every 4th tick with a 4× step. Dormant cities are `f32` buckets per district (H/I/Z) with a mean-field bite/turn/diffusion model. |
| 5. Macro graph + hydration | `macro_graph.rs`, `Sim::set_focus` | Highways are edges. People leave through gates as convoys, travel, and arrive either into buckets or as new agents (a breach event). Panning to another city dehydrates the old one into buckets and hydrates the new one from buckets (about 15–35 ms). |

**Rendering.** Every mode writes palette slot indices into a low-res buffer, then one upscale pass maps slots to colours. That's why the palette swap is a single table change.

| Mode | Zoom (px per unit) | Resolution | What it draws |
|---|---|---|---|
| Sprites | ≥ 1.5 | 1 px per unit | Terrain → decals → zombies → humans → alerts, read from the grid cells in view |
| Tiles | ≥ 0.2 | 1 px per tile | Occupants by priority; dormant cities as a hashed density dither |
| Regional | < 0.2 | 1 px per 4×4 tiles | Bayer-dithered heatmap in the same palette slots |

## Behaviour FSM

The life cycle (`kind`) is its own FSM:

```
HUMAN ──bite──► INFECTED ──timer──► ZOMBIE        (DEAD / EXITED are terminal flags)
```

Behaviour (`behavior: Vec<u8>`):

```
humans:   IDLE ⇄ WANDER        ALERT ──chance──► EVAC ──gate tile──► EXITED
          any human state ──zombie in sight──► FLEE ──lost──► AVOID / ALERT ──timer──► WANDER
                          ──threat field ≤ 4─► AVOID
zombies:  WANDER ⇄ HUNT (hunt field has a direction)     LURED (flare within 240 units)
          any zombie state ──human in sight──► CHASE ──lost──► HUNT / WANDER
          CHASE ──bite──► FEED (victim → GRABBED, both pinned) ──timer──► HUNT
          WANDER / HUNT / LURED ──hears a noise──► INVESTIGATE ──arrived / timer──► WANDER
          Screamer variant: sees a human ──► SCREAM (rooted, 140-unit noise, 20 s cooldown) ──► CHASE
```

**Noise** is event-driven. Gunshots (70 units), screams (140) and a bitten human's cry (36) are queued during a tick. At the start of the next tick, one grid sweep per noise sends every idle zombie in range to INVESTIGATE. Zombies don't poll for sounds, and every state change still goes through the dispatch pass. Shooting is now a trade-off: each shot also summons the zombies around it.

**Feeding** pins a zombie and its victim for 1–2 s. It gives other survivors a window, and hordes jam up on victims.

**Screamers** are 4% of new zombies. They have their own sprite (taller body, arms thrown wide) and flash while screaming.

**Holdouts** are police HQs, hospitals, malls, schools, churches, fire stations and supermarkets. Panicked survivors follow a rally flow field to the nearest one:

```
humans:   ALERT ──► RALLY (rally field) ──inside──► HOLD (stay in, shoot through the door)
                                         └─35%──► FORTIFY (path to a door, hammer, seal it: FORT tile)
          ALERT ──armed──► LEAD (recruits up to 6) ──► holdout or highway gate
          civilians near a leader ──► FOLLOW (formation; scatter if a zombie gets within 8 units)
zombies:  INVESTIGATE ──blocked at a holdout wall──► SIEGE (pound, damage fortified doors)
          Brute (3%, 3 hits, slower): blocked by a barricade / fortified door ──► BASH (smash it)
```

- **Capacity.** Each holdout takes up to a quarter of its floor tiles in holders, then drops out of the rally field ("FIRE STATION IS FULL").
- **Doors and barricades.** Fortified doors have 400 HP and street barricades 240. Zombies pounding a door do 1 damage per tick and Brutes do 6. When a door breaks, the log reads "BREACH: POLICE HQ DOOR SMASHED". Barricading is loud: hammering makes noise that draws the sieges.
- **Tile changes persist.** They're written back to the world when a city goes dormant.
- **Squad links survive compaction.** Removing agents compacts the arrays and shifts indices, so the compaction pass remaps every `leader` index.

**How a tick runs:**
1. A dispatch pass applies the LOD stride and timers and steps the life cycle.
2. It sorts the agents due this tick into one list per state.
3. Each state runs as its own loop.

Transitions are Mealy-style: the new state acts in the same tick, so nobody is processed twice. Each state's guard reads one byte of a flow field before running a grid query. A human queries only if the threat field puts a zombie within 8 tiles; a zombie queries only if the hunt field puts a healthy human within 10 tiles.

## Hidden bites, checkpoints, day and night

```
bite ──50%──► infected hides it (no visible tell) ──► CONCEAL: sneak into a holdout, else make for a gate
gate zone (8 tiles) with guards ──► QUEUE (inspection, 1.5 s) ──► caught (shot) / CLEARED ──► out
arrivals by highway ──► QUEUE inbound (anyone bitten on the road is hiding it)
GUARD: armed (20 rounds, slow resupply), holds the post, shoots zombies
night ──► WANDER / IDLE outdoors ──► SHELTER (shelter field to the nearest indoor floor) ──► IDLE until dawn
```

- **Checkpoints.** Every gate starts with 4 guards. They catch 60% of hidden bites and 95% of visible ones. A caught carrier is shot on the spot: "METRO EAST GATE: CHECKPOINT CAUGHT A BITTEN EVACUEE (8)". A gate with no guards left is open.
- **Dormant cities** run their checkpoints in aggregate: they spot hidden bites, shoot 75% of arriving zombies, and occasionally lose a guard. Whether a convoy's carriers start the next city's outbreak now depends on how many guards that city has left.
- **A concealed infected who slips into a holdout** turns inside it.
- **Day and night.** A full day lasts 4 minutes at 1× and starts at 08:00; night runs about 21:00–05:30. At night zombies move 25% faster, noise carries 50% further, and people notice zombies later.
- **The night palette** is a slot transform. In 4-bit, terrain sinks into blue-black while claws, blood, flares and flashes stay full strength. In 2-bit it's a straight remap of the four tones (ground goes dark, zombies go light).

## Crowd physics

Each tick runs: spatial grid → flow fields → **danger grid** (perception) → state handlers (steering) → **separation** → compaction.

- **Positional separation, on-screen.** Jacobi position-based push-out: each agent gathers up to 8 overlapping neighbours (contact at 3 units) and moves its share of each overlap along the pair normal, plus a 25% right-hand tangential slide so head-on crowds pass instead of deadlocking. Corrections are collected first and applied after, through wall-sliding moves, so it's deterministic and can't tunnel (at most 1 unit per pass). A second pass runs only for agents still overlapping by more than 0.6 units. Feeding pairs are pinned; Brutes count triple.
- **Crush slowdown (everyone, on- and off-screen).** Walking pace falls linearly from full at 8 agents in a 12×12-unit grid cell (`COMFORT`) to 15% at 28 (`CRUSH`). The denser of the current cell and the destination cell sets the pace, so crowds compress and creep instead of passing through each other into one room. It's one cell-count lookup per move, using the grid index from this tick. Switch it off with `Params::crush` or `bench --no-crush`.
- **Dirty-region flow fields.** Each field keeps per-chunk (32×32 tiles) source signatures and wall-change flags.
  - On each refresh, the hunt and threat fields skip unchanged rebuilds. A small change (≤10% of chunks) gets a synchronous regional rebuild: the dirty chunks plus a halo as wide as the field's cap, seeded from the unchanged distances at the halo's edge, using a bucket queue (Dial's algorithm). Bigger changes fall back to the time-sliced full rebuild. A test checks that regional rebuilds match full rebuilds exactly, distances and directions.
  - The shelter field rebuilds only the chunks where tiles changed.
  - The uncapped evacuation field rebuilds fully when tiles change, batched to once every 5 s.
  - Before this, evacuation and shelter never noticed barricaded doors or smashed barricades.
- **Danger grid.** 16-unit cells, updated every 4 ticks. Zombies deposit (screamers 4, Brutes 2, others 1, wanderers 0.5), and so do civilians who are actually fleeing or grabbed. It decays and diffuses (5-point blur). Calm and wandering civilians bend their heading down the gradient at full strength; evacuating, rallying and following ones at half; fleeing and stationary ones not at all. Caution gives way at panic level (25), where the flee logic takes over, or in a crowd denser than 24 per grid cell. Calm civilians who wander into danger above 6 turn ALERT, so fear spreads ahead of the horde. A dilated per-cell mask lets calm areas skip the lookups entirely.

| Late game (6 min, seed 1) | Before crowd physics | Jam cap + dispersal (#5) | Crush slowdown (now) |
|---|---|---|---|
| Busiest grid cell | 5,014 agents | 286 | 513 |
| 99th-percentile cell | 271 | 118 | 98 |

`examples/piles.rs` reports the densest cells and what they're doing; `examples/danger_stats.rs` gives the danger levels civilians and zombies experience.

**Colours.** Civilians are plum; armed humans (police, guards, armed survivors) are blue. Building floors now share the sidewalk colour, which freed a palette entry and keeps the 4-bit palette at 16 colours.

## Benchmarks

**Crowd physics** (interleaved runs, same machine):

| | Before | After |
|---|---|---|
| Mean tick, first 2 min | 4.77–4.81 ms | 4.72–4.73 ms |
| Mean tick, full 6-min outbreak | 5.13 ms | 5.52 ms (+7.5%) |
| fps at 1× (slowest 1% of frames) | 101–135 | 91–122 |
| fps at 4× | 57–74 | 52–69 |

The early game breaks even because a new per-cell on-screen table removed a per-agent district calculation from the dispatch pass, which pays for the new work. The late-game cost is the off-screen dispersal, which grows with horde size.

**Crush slowdown + dirty-region fields** versus the jam cap + dispersal (three interleaved runs each):

| | Jam + dispersal | Crush + dirty regions |
|---|---|---|
| Mean tick, first 2 min | 4.69–4.77 ms | 4.91–4.96 ms (+4%) |
| Slowest 1%, first 2 min | 6.7–6.8 ms | 7.5–7.6 ms |
| Mean tick, full 6 min | 5.50 ms | 5.41 ms (−1.6%) |
| Slowest 1%, full 6 min | 8.6 ms | 8.0 ms |
| fps at 1× / 4× | 89–124 / 51–66 | 89–115 / 54–62 |

Ablation over the first 2 minutes: the crush slowdown costs about 0.17 ms per tick, and regional rebuilds are about neutral. Civilians, the hunt field's sources, are everywhere and always moving, so hunt always needs a full rebuild, and threat qualifies for a regional one in about 7% of refreshes. The rest (tile-aware evacuation and shelter, no dispersal) is 1% cheaper than #5 on average.

**Frame rate** (`bench --fps`). This mimics the viewer's 60 Hz loop: simulation steps that fall due, plus a full render and HUD, 150 s into the outbreak with about 60k live agents. Measured on the 2-core 2.1 GHz test machine (fps from the slowest 1% of frames):

| View | 1× | 2× | 4× (720p) | 1× / 4× at 1080p |
|---|---|---|---|---|
| Street (sprites) | 128 fps | 119 | 62 | 93 / 53 |
| City (tiles) | 87 | 86 | 57 | 69 / 48 |
| Regional | 104 | 107 | 67 | 85 / 62 |

The target is 60 fps, with 30 as the floor. 1× and 2× hold 60 everywhere; 4× stays above 48.

**Phase 3** (concealment, checkpoints, day/night) brings the mean tick back down to 5.1 ms over a full outbreak (worst 1%: 7.1 ms), because people sheltering indoors at night barely cost anything.

**Phase 2** (cities, holdouts, squads, Brutes) costs about 15% more per tick (5.9 ms vs 5.1), mostly from the third flow field (rally). Separation now reads only the cells within its radius and stops after 6 contacts, and sense queries stop after 96 agents. Without those caps, one packed holdout pushed a single tick to about 19 ms.

**Phase 1** (noise, Screamers, Feeding) costs about 13% more per tick over a full outbreak (5.1 ms vs 4.5). That's because far more zombies are on the move: 12–25k are investigating noises at any time. The worst 1% of ticks stays around 7 ms. Survivors' hit chance dropped from 0.55 to 0.35 to keep the old outbreak pace, because noise pulls zombies straight into their range. `examples/tune.rs` is the A/B harness for tuning these.

### FSM conversion

Measured on a 2-core 2.1 GHz Xeon container, single-threaded, with 62k agents in Metro, a 1280×720 view, seed 1 and 12 starting zombies. Runs repeat within about 2%.

| Run | Before (if/else priority chain) | After (explicit FSM) |
|---|---|---|
| Full 6-minute outbreak, mean tick | 5.79 ms | **4.86 ms** (−16%) |
| p99 tick | 9.0 ms | **7.1 ms** |
| Early game (0–60 s, mostly wandering) | 4.42 ms | 4.50–4.59 ms (about the same) |
| Late game (45k zombies, no humans left) | 7.16–7.23 ms | **4.20 ms** (−42%) |
| LOD off, first 60 s | 18.1 ms | 17.8 ms |

**LOD itself** gives 4.5 ms per tick (on) versus 17.6 ms (off), almost all of it from separation running only where sprites are visible.

**Where the FSM gain comes from.** It comes from the zombie-state guard, not from grouping states into lists. With the guard switched off (`--no-zombie-gate`), the late game cost 10.5–12 ms. That run also formed hordes twice as dense (650 vs 311 agents per grid query), so dense zombie piles are the real cost driver. The FSM makes the guard natural, because each state knows which query it needs.

## Known limits / next steps

- **Off-screen hordes stack up**, since separation runs only on visible districts. Capping query work per cell, or adding cheap separation on the LOD stride, would bound the worst case.
- **The dormant mean-field model is only roughly calibrated against the live sim.** An outbreak runs somewhat faster in buckets than in agents.
- **Facings are 4-way**, baked by rotation. 8-way would need hand-drawn diagonal frames.
- **No threading yet.** The per-state lists are the natural unit to split across cores: read the grid, write the agent's own slots, and queue cross-agent effects such as bites and kills.

## Windows build

Every push builds `OpenZombieSandbox.exe` on GitHub Actions (`.github/workflows/build.yml`) and runs the tests on Windows. The zip is under **Artifacts** on the run's page. The exe isn't code-signed, so SmartScreen will ask for confirmation.

## Weather, Sprinters and god tools

- **Dynamic weather (`CLEAR` / `RAIN` / `FOG`)** cycles on its own every 90–180 s, or locks from the API or bench CLI. Rain dampens noise (`0.65×`) and slightly slows outdoor movement (`0.92×`); fog cuts sight range (`0.65×`). Both draw subtle visual cues in the sprite and tile views.
- **Sprinter zombies** (`variant::SPRINTER`, 5% of new zombies) move at `1.35×` speed with a faster walk cycle and a flashing accent pixel.
- **Supply drops and god tools:** `Sim::drop_supply(x, y)` drops a crate that arms and resupplies nearby humans, and its landing noise attracts zombies. `Sim::spawn_outbreak(x, y, count)` spawns a zombie cluster on walkable tiles. `Sim::airstrike(x, y)` kills everything in its blast radius and blows open barricades and fortified doors.
- **Danger heatmap:** a Bayer-dithered overlay of the live danger grid (H in the viewer).
- **Bench telemetry:** `--weather <clear|rain|fog|auto>`, `--supply-every <secs>`, `--no-sprinters`, `--danger-overlay`, `--csv <path>` and `--json <path>`.

These came from a fork (PlayG); merged in with no change to tick cost (5.4–5.8 ms mean over 3 min, same as before) or frame rate.

## Factions and organic cities

Seventeen factions share one hostility table (`agents::faction`): civilians, zombies, cults, aliens, robots, the Army, Tentacles, the Blob, Hazmat teams, Scavengers, Riot Police, wildlife, rogue traffic, pigeons, a tourist bus, mimes and mycelium. Civilians, the Army, Riot Police, Hazmat, pigeons and the tourist bus are on one side; every other pair is hostile. Tab in the viewer (or `--chaos`) switches to all-vs-all. Survivors flee from and shoot at any hostile. Zombies damage non-human hostiles through `damage_agent` instead of infecting them, so vehicles (chassis HP) and the factions with HP survive several hits.

`FactionConfig` turns factions on and off and sets spawn weights and population caps. Presets: `outbreak` (civilians and zombies only), `5way`, and `chaos` (all 17). The viewer takes `--preset`, `--enable`, `--disable`, `--weight FACTION=W` and `--cap FACTION=N`; key 5 cycles the presets. The default is the 5-way war plus Tentacles, the Blob and mycelium.

- **Cults** (hybrid bounded GOAP + FSM): patrol, approach and convert humans, gather into congregations that raise Shrines, and retreat or fight when outnumbered. Cultists blend into crowds while disguised, and chanting breaks the disguise. The congregation is capped at `cult_base_cap + cult_cap_per_shrine × shrines` (50 + 40 each, up to 8 shrines). Uncapped, the starter cult converted about 55k of Metro's 62k people in 3 minutes and wiped out the outbreak. With the cap it peaks around 370 and then fades as the zombies take over. The cap is the lower of this and the cult's faction population budget. Conversions bypass spawn budgets, so the budget alone doesn't stop the snowball: without the shrine cap the cult reached 17–23k.
- **Aliens:** lurk and ambush, capture humans and carry them to Hives, which incubate the hosts into new Aliens.
- **Robots:** scout, harvest scenery for materials, return them to Factories that build more Robots, and shoot hostiles in range.
- **Army:** infantry and armoured vehicles. Vehicles have chassis HP (`Live::chassis`) and return to their Outpost to repair and resupply.

**Starter bases.** Every game seeds an Army outpost (12 infantry, 2 vehicles), an alien hive, a robot factory and a hidden cult shrine in separate quadrants of Metro (`Params::seed_same_city_bases`). More can be spawned with K, V, B and M in the viewer, or with `Sim::spawn_cultists` / `spawn_aliens` / `spawn_robots` / `spawn_army`.

Cities are now organic rather than a grid: an irregular outline with a ring road, radial avenues meeting at a central plaza, and side streets in between. `SprawlConfig::footprint` (default 1.55) sets how far each city sprawls across its square. At 1.0 only 38% of a square was walkable (the grid used 84%), so the same populations were packed 2.2× tighter and a tick cost 8.0 ms. At 1.55 cities are 66% walkable with countryside corners, and a tick is back to 4.7–4.9 ms (grid: 4.6–4.8). At 4× speed every view runs at 58–63 fps.

These came from the PlayG fork (TICKET-1628). Robots, rogue traffic and other vehicles leave oil and scrap rather than blood, and aliens and the Blob bleed acid green.

## Licence

MIT, see [LICENSE](LICENSE).
