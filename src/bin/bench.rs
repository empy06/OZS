//! Headless runner: benchmark the tick, write PNG snapshots at each zoom level, or record
//! a scripted fly-through video (needs `ffmpeg` on PATH).
//!
//!   cargo run --release --bin bench -- --ticks 1800
//!   cargo run --release --bin bench -- --ticks 900 --no-lod
//!   cargo run --release --bin bench -- --shots out/
//!   cargo run --release --bin bench -- --video ozs.mp4

use ozs::agents::{flag, HUMAN, INFECTED, ZOMBIE};
use ozs::render::{draw_hud, hud_lines, Camera, Mode, Renderer, TILE_ZOOM};
use ozs::sim::{FactionConfig, Sim, Weather};
use ozs::sprites::SpriteBank;
use std::io::Write;
use std::time::Instant;

const FW: usize = 1280;
const FH: usize = 720;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn parse_faction_config(args: &[String]) -> Option<FactionConfig> {
    let preset = arg(args, "--preset");
    let enable = arg(args, "--enable");
    let disable = arg(args, "--disable");
    let weight = arg(args, "--weight");
    let cap = arg(args, "--cap");
    if preset.is_none() && enable.is_none() && disable.is_none() && weight.is_none() && cap.is_none() {
        return None;
    }
    let mut cfg = if let Some(name) = preset {
        FactionConfig::from_preset_name(&name)
            .unwrap_or_else(|| panic!("unknown --preset '{name}' (expected outbreak|5way|chaos)"))
    } else {
        FactionConfig::default()
    };
    if let Some(list) = enable {
        for part in list.split(',') {
            let f = FactionConfig::faction_id_by_name(part)
                .unwrap_or_else(|| panic!("unknown faction '{part}' in --enable"));
            cfg.set_enabled(f, true);
        }
    }
    if let Some(list) = disable {
        for part in list.split(',') {
            let f = FactionConfig::faction_id_by_name(part)
                .unwrap_or_else(|| panic!("unknown faction '{part}' in --disable"));
            cfg.set_enabled(f, false);
        }
    }
    if let Some(list) = weight {
        for pair in list.split(',') {
            let (name, val) = pair.split_once('=')
                .unwrap_or_else(|| panic!("invalid --weight '{pair}' (expected FACTION=FLOAT)"));
            let f = FactionConfig::faction_id_by_name(name)
                .unwrap_or_else(|| panic!("unknown faction '{name}' in --weight"));
            let w: f32 = val.parse()
                .unwrap_or_else(|_| panic!("invalid weight '{val}' for faction '{name}'"));
            cfg.set_weight(f, w);
        }
    }
    if let Some(list) = cap {
        for pair in list.split(',') {
            let (name, val) = pair.split_once('=')
                .unwrap_or_else(|| panic!("invalid --cap '{pair}' (expected FACTION=N)"));
            let f = FactionConfig::faction_id_by_name(name)
                .unwrap_or_else(|| panic!("unknown faction '{name}' in --cap"));
            let n: usize = val.parse()
                .unwrap_or_else(|_| panic!("invalid cap '{val}' for faction '{name}'"));
            cfg.set_cap(f, n);
        }
    }
    Some(cfg)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let seed: u64 = arg(&args, "--seed").and_then(|s| s.parse().ok()).unwrap_or(1);
    let chaos_hostility = args.iter().any(|a| a == "--chaos");
    let faction_cfg = parse_faction_config(&args);
    let t = Instant::now();
    let mut sim = if let Some(cfg) = faction_cfg {
        Sim::new_with_config(seed, cfg, chaos_hostility)
    } else {
        let mut s = Sim::new(seed);
        if chaos_hostility { s.set_all_vs_all_chaos(true); }
        s
    };
    println!(
        "world + hydrate METRO ({}): {} agents in {:.0} ms",
        sim.params.factions.preset_label(),
        sim.agents.len(),
        t.elapsed().as_secs_f64() * 1000.0
    );

    if let Some(path) = arg(&args, "--video") {
        video(&mut sim, &path);
        return;
    }
    if args.iter().any(|a| a == "--fps") {
        fps(&mut sim, &args);
        return;
    }
    if let Some(path) = arg(&args, "--clip") {
        let siege = args.iter().any(|a| a == "--siege");
        clip(&mut sim, &path, siege);
        return;
    }

    let ticks: usize = arg(&args, "--ticks").and_then(|s| s.parse().ok()).unwrap_or(1800);
    sim.lod_enabled = !args.iter().any(|a| a == "--no-lod");
    sim.params.zombie_gate = !args.iter().any(|a| a == "--no-zombie-gate");
    if args.iter().any(|a| a == "--no-danger") { sim.params.danger_weight = 0.0; }
    if args.iter().any(|a| a == "--no-crush") { sim.params.crush = false; }
    if args.iter().any(|a| a == "--no-regions") { sim.params.regional_fields = false; }
    if args.iter().any(|a| a == "--no-sprinters") { sim.params.sprinter_frac = 0.0; }
    if let Some(secs) = arg(&args, "--supply-every").and_then(|s| s.parse::<u64>().ok()) {
        sim.params.supply_drop_interval = secs * 30;
    }
    let weather_mode = arg(&args, "--weather").unwrap_or_else(|| "auto".into());
    match weather_mode.to_ascii_lowercase().as_str() {
        "auto" => {}
        "clear" => sim.set_weather(Weather::Clear, true),
        "rain" => sim.set_weather(Weather::Rain, true),
        "fog" => sim.set_weather(Weather::Fog, true),
        other => panic!("unknown --weather value '{other}' (expected clear|rain|fog|auto)"),
    }
    let mut csv_file = arg(&args, "--csv").map(|p| {
        let mut f = std::io::BufWriter::new(std::fs::File::create(&p).expect("create csv"));
        writeln!(f, "tick,sim_sec,weather,live,humans,infected,zombies,armed,screamers,brutes,sprinters,supply_drops,supply_pickups,in_transit,tick_ms").unwrap();
        f
    });
    let json_path = arg(&args, "--json");
    let danger_overlay = args.iter().any(|a| a == "--danger-overlay");

    let (cx, cy) = sim.world.cities[0].center_units();
    if chaos_hostility {
        println!("hostility: ALL-VS-ALL CHAOS enabled");
    }
    if args.iter().any(|a| a == "--factions") {
        let (sx, sy) = sim.live.shrines.first().map(|b| (b.x, b.y)).unwrap_or((cx - 24.0, cy - 16.0));
        let (hx, hy) = sim.live.hives.first().map(|b| (b.x, b.y)).unwrap_or((cx + 24.0, cy - 16.0));
        let (fx, fy) = sim.live.factories.first().map(|b| (b.x, b.y)).unwrap_or((cx - 24.0, cy + 24.0));
        let (ox, oy) = sim.live.outposts.first().map(|b| (b.x, b.y)).unwrap_or((cx + 24.0, cy + 24.0));
        let sc = sim.spawn_cultists(sx, sy, 12);
        let sa = sim.spawn_aliens(hx, hy, 8);
        let sr = sim.spawn_robots(fx, fy, 8);
        let sm = sim.spawn_army(ox, oy, 6, 1);
        let st = sim.spawn_tentacle(cx + 36.0, cy).is_some() as usize;
        let sb = sim.spawn_blob(cx - 36.0, cy, sim.params.blob_init_mass).is_some() as usize;
        let smy = sim.seed_mycelium(cx, cy + 36.0, 2);
        let shz = sim.spawn_hazmat(cx - 20.0, cy - 36.0, 6);
        let ssc = sim.spawn_scavengers(cx + 20.0, cy - 36.0, 8);
        let srp = sim.spawn_riot_police(cx, cy - 20.0, 6);
        let swl = sim.spawn_wildlife(cx + 40.0, cy + 28.0, 8);
        let sfi = sim.ignite_fire(cx - 12.0, cy - 36.0, 1);
        let srt = sim.spawn_rogue_traffic(cx - 32.0, cy + 16.0, 4);
        let spg = sim.spawn_pigeons(cx + 10.0, cy - 10.0, 16);
        let stb = sim.spawn_tourist_bus(cx + 24.0, cy + 8.0, 1);
        let smm = sim.spawn_mimes(cx - 16.0, cy + 24.0, 6);
        println!("spawned extra factions near bases: {sc} cultists, {sa} aliens, {sr} robots, {sm} army, {st} tentacle, {sb} blob, {smy} myc tiles, {shz} hazmat, {ssc} scav, {srp} riot, {swl} wildlife, {sfi} fires, {srt} rogue, {spg} pigeons, {stb} bus, {smm} mimes");
    }
    let cam = Camera { cx, cy, zoom: 3.0 };
    sim.set_view(Some(cam.view_rect(FW, FH)));

    let init_fc = sim.faction_counts();
    let mut min_cult = init_fc[2];
    let mut totals = Vec::with_capacity(ticks);
    let mut sums = [0.0f64; 6];
    let mut processed = 0usize;
    let mut window = 0.0f64;
    let mut peak_zombies = 0usize;
    let wall = Instant::now();
    for k in 0..ticks {
        sim.step();
        let tm = sim.timing;
        totals.push(tm.total);
        sums[0] += tm.grid;
        sums[1] += tm.fields;
        sums[2] += tm.agents;
        sums[3] += tm.separation;
        sums[4] += tm.slow;
        sums[5] += tm.danger;
        processed += tm.processed;
        window += tm.total;
        if (k + 1) % 30 == 0 {
            let (mut h_cnt, mut i_cnt, mut z_cnt, mut armed_cnt) = (0usize, 0usize, 0usize, 0usize);
            for idx in 0..sim.agents.len() {
                match sim.agents.kind[idx] {
                    HUMAN => {
                        h_cnt += 1;
                        if sim.agents.flags[idx] & flag::ARMED != 0 { armed_cnt += 1; }
                    }
                    INFECTED => i_cnt += 1,
                    ZOMBIE => z_cnt += 1,
                    _ => {}
                }
            }
            if z_cnt > peak_zombies { peak_zombies = z_cnt; }
            let cur_cult = sim.agents.kind.iter().filter(|&&kd| kd == ozs::agents::CULTIST).count();
            if cur_cult < min_cult { min_cult = cur_cult; }
            if let Some(f) = csv_file.as_mut() {
                let vc = sim.agents.variant_counts();
                let (th, ti, tz) = sim.graph.in_transit();
                writeln!(
                    f,
                    "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.3}",
                    sim.tick,
                    sim.tick / 30,
                    sim.weather.name(),
                    sim.agents.len(),
                    h_cnt,
                    i_cnt,
                    z_cnt,
                    armed_cnt,
                    vc[1],
                    vc[2],
                    vc[3],
                    sim.supply_drops.len(),
                    sim.supply_pickups,
                    th + ti + tz,
                    tm.total,
                ).unwrap();
            }
        }
        if (k + 1) % 1800 == 0 {
            println!("window t+{:>3}s..{:>3}s  mean tick {:.3} ms  zombies live {}", (k + 1 - 1800) / 30, (k + 1) / 30, window / 1800.0,
                sim.agents.kind.iter().filter(|&&k| k == 2).count());
            window = 0.0;
        }
        if (k + 1) % 600 == 0 {
            let c = sim.city_totals();
            let line: Vec<String> = sim.world.cities.iter().zip(&c).map(|(ct, t)| format!("{} {:.0}/{:.0}/{:.0}", ct.name, t.0, t.1, t.2)).collect();
            let fc = sim.faction_counts();
            println!(
                "t+{:>3}s  live {:>6}  {}  factions(C/A/R/M)={}/{}/{}/{}  transit {:?}",
                (k + 1) / 30, sim.agents.len(), line.join("  "), fc[2], fc[3], fc[4], fc[5], sim.graph.in_transit()
            );
            if args.iter().any(|a| a == "--states") {
                let h = sim.agents.state_histogram();
                let s: Vec<String> = ozs::agents::state::NAMES.iter().zip(h).filter(|(_, n)| *n > 0).map(|(n, c)| format!("{n} {c}")).collect();
                println!("         states: {}", s.join(", "));
            }
        }
    }
    if let Some(mut f) = csv_file { f.flush().unwrap(); }
    let secs = wall.elapsed().as_secs_f64();
    totals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = ticks as f64;
    let pct = |p: f64| totals[((totals.len() as f64 - 1.0) * p) as usize];
    let mean_ms = totals.iter().sum::<f64>() / n;
    println!("\nLOD {}  ·  {} ticks in {:.2} s  ({:.0} ticks/s, {:.1}x real time at 30 Hz)", if sim.lod_enabled { "on" } else { "off" }, ticks, secs, n / secs, n / secs / 30.0);
    println!("tick ms: mean {:.3}  p50 {:.3}  p99 {:.3}  max {:.3}", mean_ms, pct(0.5), pct(0.99), pct(1.0));
    println!("per system (mean ms): grid {:.3}  fields {:.3}  danger {:.3}  agents {:.3}  separation {:.3}  slow {:.3}", sums[0] / n, sums[1] / n, sums[5] / n, sums[2] / n, sums[3] / n, sums[4] / n);
    let vc = sim.agents.variant_counts();
    println!("weather: {}  ·  variants (normal/screamer/brute/sprinter): {}/{}/{}/{}  ·  supply pickups: {}", sim.weather.name(), vc[0], vc[1], vc[2], vc[3], sim.supply_pickups);
    let fc = sim.faction_counts();
    let veh_alive = sim.live.chassis.iter().filter(|c| c.alive).count();
    let extra_sum: usize = fc[2..].iter().sum();
    if extra_sum + sim.live.shrines.len() + sim.live.hives.len() + sim.live.factories.len() + sim.live.outposts.len() > 0 {
        println!(
            "factions: civ {}  zombie {}  cult {} (shrines {})  alien {} (hives {})  robot {} (factories {})  army {} (outposts {}, vehicles {})  tent {}  blob {}  myc {} (tiles {})  hazmat {} (fires {}, quar {})  scav {} (safe {})  riot {} (crush {})  wildlife {}  rogue {}  pigeons {}  bus {} (drops {})  mimes {} (boxes {}, hijacks {})",
            fc[0], fc[1], fc[2], sim.live.shrines.len(), fc[3], sim.live.hives.len(), fc[4], sim.live.factories.len(), fc[5], sim.live.outposts.len(), veh_alive, fc[6], fc[7], fc[16], sim.live.mycelium_tiles,
            fc[8], sim.live.fires.len(), sim.live.quarantines.len(), fc[9], sim.live.safehouses.len(), fc[10], sim.live.riot_crush_events, fc[11],
            fc[12], fc[13], fc[14], sim.live.tourist_dropoffs, fc[15], sim.live.mime_boxes.len(), sim.live.mime_hijacks
        );
        println!(
            "early-match survival: cult {}->{} (min {})  alien {}->{}  robot {}->{}  army {}->{}",
            init_fc[2], fc[2], min_cult, init_fc[3], fc[3], init_fc[4], fc[4], init_fc[5], fc[5]
        );
    }
    if let Some(p) = json_path {
        let cities = sim.city_totals();
        let cities_json: Vec<String> = sim.world.cities.iter().zip(&cities).map(|(ct, t)| {
            format!("{{\"name\":\"{}\",\"humans\":{:.0},\"infected\":{:.0},\"zombies\":{:.0}}}", ct.name, t.0, t.1, t.2)
        }).collect();
        let json = format!(
            "{{\n  \"seed\": {seed},\n  \"ticks\": {ticks},\n  \"weather\": \"{}\",\n  \"timing_ms\": {{\"mean\": {mean_ms:.3}, \"p50\": {:.3}, \"p99\": {:.3}, \"max\": {:.3}}},\n  \"peak_zombies\": {peak_zombies},\n  \"supply_pickups\": {},\n  \"variant_counts\": {{\"normal\": {}, \"screamer\": {}, \"brute\": {}, \"sprinter\": {}}},\n  \"cities\": [{}]\n}}\n",
            sim.weather.name(),
            pct(0.5),
            pct(0.99),
            pct(1.0),
            sim.supply_pickups,
            vc[0], vc[1], vc[2], vc[3],
            cities_json.join(", ")
        );
        std::fs::write(&p, json).expect("write json");
    }
    if args.iter().any(|a| a == "--crowd") {
        let g = &sim.live.grid;
        let (mut tot, mut n) = (0usize, 0usize);
        for k in 0..sim.agents.len() {
            if sim.agents.kind[k] != 2 { continue; }
            let mut c = 0;
            g.for_neighbors(sim.agents.x[k], sim.agents.y[k], |_| c += 1);
            tot += c;
            n += 1;
        }
        println!("crowding: zombies see {:.1} agents per 3x3 grid query on average", tot as f64 / n.max(1) as f64);
    }
    println!("agents updated per tick: {:.0} of {} live", processed as f64 / n, sim.agents.len());
    let (h, t) = (sim.live.hunt_dirty.counts, sim.live.threat_dirty.counts);
    println!("field rebuilds (skipped/regional/full): hunt {}/{}/{}  threat {}/{}/{}", h[0], h[1], h[2], t[0], t[1], t[2]);
    if args.iter().any(|a| a == "--events") {
        for e in &sim.events { println!("  [{:>3}s] {}", e.tick / 30, e.text); }
    }

    if let Some(dir) = arg(&args, "--shots") {
        std::fs::create_dir_all(&dir).unwrap();
        let mut r = Renderer::new(&sim.world, SpriteBank::default_bank());
        r.show_danger = danger_overlay;
        let mut fb = vec![0u32; FW * FH];
        let (wx, wy) = sim.world.units();
        r.show_agents = false;
        let at = |k: ozs::buildings::Kind| {
            let b = sim.world.buildings.iter().find(|b| b.city == 0 && b.kind == k).unwrap();
            let (x, y) = b.center_tile();
            (x * 4.0, y * 4.0)
        };
        let (px, py) = at(ozs::buildings::Kind::Police);
        let (hx, hy) = at(ozs::buildings::Kind::Hospital);
        for (name, cam) in [
            ("0-plan-metro.png", Camera { cx, cy, zoom: 0.33 }),
            ("0-plan-close.png", Camera { cx: cx - 700.0, cy: cy + 500.0, zoom: 1.2 }),
            ("0-police.png", Camera { cx: px, cy: py, zoom: 3.0 }),
            ("0-hospital.png", Camera { cx: hx, cy: hy, zoom: 3.0 }),
        ] {
            r.render(&sim, &cam, &mut fb, FW, FH);
            write_png(&format!("{dir}/{name}"), &fb);
        }
        r.show_agents = true;
        // Night versions of the street and city views.
        let tick = sim.tick;
        sim.tick = (sim.params.day_ticks as f64 * 0.7) as u64;
        for (name, cam, pal) in [("6-night.png", Camera { cx, cy, zoom: 4.0 }, 0), ("7-night-2bit.png", Camera { cx, cy, zoom: 4.0 }, 1), ("8-night-tiles.png", Camera { cx, cy, zoom: 0.42 }, 0)] {
            r.palette = pal;
            r.render(&sim, &cam, &mut fb, FW, FH);
            draw_hud(&mut fb, FW, FH, &hud_lines(&sim, &cam, 60.0, 1.0, false, pal, 4), &[]);
            write_png(&format!("{dir}/{name}"), &fb);
        }
        sim.tick = tick;
        let shots = [
            ("1-sprites.png", Camera { cx, cy, zoom: 4.0 }, 0, 4),
            ("2-sprites-2bit.png", Camera { cx, cy, zoom: 4.0 }, 1, 4),
            ("3-sprites-3x3.png", Camera { cx, cy, zoom: 4.0 }, 0, 3),
            ("4-tiles.png", Camera { cx, cy, zoom: 0.42 }, 0, 4),
            ("5-regional.png", Camera { cx: wx * 0.5, cy: wy * 0.5, zoom: 0.155 }, 0, 4),
        ];
        for (name, cam, pal, n) in shots {
            r.palette = pal;
            r.sprite_n = n;
            let t = Instant::now();
            r.render(&sim, &cam, &mut fb, FW, FH);
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            let ev: Vec<String> = sim.events.iter().rev().take(3).rev().map(|e| e.text.clone()).collect();
            draw_hud(&mut fb, FW, FH, &hud_lines(&sim, &cam, 60.0, 1.0, false, pal, n), &ev);
            write_png(&format!("{dir}/{name}"), &fb);
            println!("{name}: {} render {:.2} ms", cam.mode().name(), ms);
        }
    }
}

fn write_png(path: &str, fb: &[u32]) {
    let f = std::fs::File::create(path).unwrap();
    let mut enc = png::Encoder::new(std::io::BufWriter::new(f), FW as u32, FH as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut w = enc.write_header().unwrap();
    w.write_image_data(&rgb(fb)).unwrap();
}

fn rgb(fb: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(fb.len() * 3);
    for &p in fb { out.extend_from_slice(&[(p >> 16) as u8, (p >> 8) as u8, p as u8]); }
    out
}

fn lerp(a: f32, b: f32, t: f32) -> f32 { a + (b - a) * t }
fn ease(t: f32) -> f32 { let t = t.clamp(0.0, 1.0); t * t * (3.0 - 2.0 * t) }

/// Scripted fly-through: street level in Metro → whole city → all four cities on fast
/// forward → dive into Harbor (which hydrates on arrival) → street level there.
fn video(sim: &mut Sim, path: &str) {
    let mut ff = std::process::Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{FW}x{FH}"), "-r", "30", "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-tune", "animation", "-crf", "31", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path])
        .stdin(std::process::Stdio::piped())
        .spawn()
        .expect("ffmpeg on PATH");
    let mut stdin = ff.stdin.take().unwrap();
    let mut r = Renderer::new(&sim.world, SpriteBank::default_bank());
    let mut fb = vec![0u32; FW * FH];
    let metro = sim.world.cities[0].center_units();
    let (wx, wy) = sim.world.units();
    let world_c = (wx * 0.5, wy * 0.5);
    let harbor_c = sim.world.cities[1].center_units();
    let hgate = sim.world.cities[1].gates[0].center; // Harbor's west gate (from Metro)
    let harbor_street = (hgate.0 + 120.0, hgate.1);
    // (seconds, ticks per frame)
    // Pre-roll 90 s so the outbreak front is on screen from the first frame.
    sim.set_view(Some(Camera { cx: metro.0, cy: metro.1, zoom: 4.0 }.view_rect(FW, FH)));
    for _ in 0..2700 { sim.step(); }
    let segs: [(f32, u32); 6] = [(9.0, 1), (7.0, 2), (12.0, 14), (6.0, 2), (8.0, 1), (5.0, 1)];
    let total: f32 = segs.iter().map(|s| s.0).sum();
    let frames = (total * 30.0) as usize;
    let mut t_render = 0.0;
    for f in 0..frames {
        let t = f as f32 / 30.0;
        let (mut acc, mut seg, mut u) = (0.0, 0, 0.0);
        for (k, s) in segs.iter().enumerate() {
            if t < acc + s.0 || k == segs.len() - 1 { seg = k; u = ((t - acc) / s.0).min(1.0); break; }
            acc += s.0;
        }
        let cam = match seg {
            0 => Camera { cx: metro.0 + u * 30.0, cy: metro.1, zoom: 4.0 },
            1 => { let e = ease(u); Camera { cx: metro.0 + 30.0, cy: metro.1, zoom: (4.0f32.ln() + (0.38f32.ln() - 4.0f32.ln()) * e).exp() } }
            2 => { let e = ease(u.min(0.25) * 4.0); Camera { cx: lerp(metro.0 + 30.0, world_c.0, e), cy: lerp(metro.1, world_c.1, e), zoom: (0.38f32.ln() + (0.155f32.ln() - 0.38f32.ln()) * e).exp() } }
            3 => { let e = ease(u); Camera { cx: lerp(world_c.0, harbor_c.0, e), cy: lerp(world_c.1, harbor_c.1, e), zoom: (0.155f32.ln() + (0.5f32.ln() - 0.155f32.ln()) * e).exp() } }
            4 => { let e = ease(u); Camera { cx: lerp(harbor_c.0, harbor_street.0, e), cy: lerp(harbor_c.1, harbor_street.1, e), zoom: (0.5f32.ln() + (3.5f32.ln() - 0.5f32.ln()) * e).exp() } }
            _ => Camera { cx: harbor_street.0, cy: harbor_street.1, zoom: 3.5 },
        };
        if seg == 0 && f == 120 {
            sim.drop_flare(metro.0 + 70.0, metro.1 - 40.0);
        }
        if cam.zoom >= TILE_ZOOM {
            if let Some(ci) = sim.world.city_at_unit(cam.cx, cam.cy) { sim.set_focus(ci); }
        }
        sim.set_view(if cam.mode() == Mode::Sprites { Some(cam.view_rect(FW, FH)) } else { None });
        for _ in 0..segs[seg].1 { sim.step(); }
        sim.alpha = 0.0;
        let tr = Instant::now();
        r.render(sim, &cam, &mut fb, FW, FH);
        t_render += tr.elapsed().as_secs_f64();
        let ev: Vec<String> = sim.events.iter().rev().take(4).rev().map(|e| e.text.clone()).collect();
        draw_hud(&mut fb, FW, FH, &hud_lines(sim, &cam, 30.0, segs[seg].1 as f32, false, 0, 4), &ev);
        stdin.write_all(&rgb(&fb)).unwrap();
    }
    drop(stdin);
    ff.wait().unwrap();
    println!("video: {frames} frames, mean render {:.2} ms/frame, sim ended at t+{}s, {}", t_render * 1000.0 / frames as f64, sim.tick / 30, path);
}

/// Street-level clip of the outbreak front: pre-roll, then follow the busiest spot
/// (most zombies chasing, feeding or screaming nearby) at 1x for 20 s.
fn clip(sim: &mut Sim, path: &str, siege: bool) {
    use ozs::agents::state;
    let (mx, my) = sim.world.cities[0].center_units();
    sim.set_view(Some(Camera { cx: mx, cy: my, zoom: 4.0 }.view_rect(FW, FH)));
    let (preroll, seeds, busy): (usize, &[u8], &[u8]) = if siege {
        (3900, &[state::Z_SIEGE, state::Z_BASH], &[state::Z_SIEGE, state::Z_BASH, state::H_HOLD, state::H_FORTIFY])
    } else {
        (3300, &[state::Z_SCREAM, state::Z_FEED, state::Z_CHASE], &[state::Z_SCREAM, state::Z_FEED, state::Z_CHASE, state::H_GRABBED, state::H_FLEE])
    };
    for _ in 0..preroll { sim.step(); }
    let a = &sim.agents;
    let mut best = (0usize, mx, my);
    for i in (0..a.len()).step_by(3) {
        if !seeds.contains(&a.behavior[i]) { continue; }
        let n = (0..a.len()).filter(|&j| (a.x[j] - a.x[i]).abs() < 110.0 && (a.y[j] - a.y[i]).abs() < 60.0
            && busy.contains(&a.behavior[j])).count();
        if n > best.0 { best = (n, a.x[i], a.y[i]); }
    }
    let cam = Camera { cx: best.1, cy: best.2, zoom: 5.0 };
    sim.set_view(Some(cam.view_rect(FW, FH)));
    let mut ff = std::process::Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{FW}x{FH}"), "-r", "30", "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-tune", "animation", "-crf", "28", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path])
        .stdin(std::process::Stdio::piped()).spawn().expect("ffmpeg on PATH");
    let mut stdin = ff.stdin.take().unwrap();
    let mut r = Renderer::new(&sim.world, SpriteBank::default_bank());
    let mut fb = vec![0u32; FW * FH];
    for _ in 0..600 {
        sim.step();
        sim.alpha = 0.0;
        r.render(sim, &cam, &mut fb, FW, FH);
        let ev: Vec<String> = sim.events.iter().rev().take(3).rev().map(|e| e.text.clone()).collect();
        draw_hud(&mut fb, FW, FH, &hud_lines(sim, &cam, 30.0, 1.0, false, 0, 4), &ev);
        stdin.write_all(&rgb(&fb)).unwrap();
    }
    drop(stdin);
    ff.wait().unwrap();
    println!("clip: 600 frames around ({:.0}, {:.0}), {} busy agents nearby, screams so far {}", cam.cx, cam.cy, best.0, sim.noise_count[1]);
}

/// Frame-time benchmark: what the viewer does each 60 Hz frame (simulation steps that fall
/// due + a full render + HUD), mid-outbreak, per zoom mode and speed. Excludes presenting
/// the window. `--res 1920x1080` to change resolution.
fn fps(sim: &mut Sim, args: &[String]) {
    let (fw, fh) = arg(args, "--res")
        .and_then(|r| r.split_once('x').map(|(a, b)| (a.parse().unwrap_or(FW), b.parse().unwrap_or(FH))))
        .unwrap_or((FW, FH));
    let (mx, my) = sim.world.cities[0].center_units();
    sim.set_view(Some(Camera { cx: mx, cy: my, zoom: 3.0 }.view_rect(fw, fh)));
    for _ in 0..4500 { sim.step(); } // 150 s in: the outbreak front is in the middle of Metro
    let mut r = Renderer::new(&sim.world, SpriteBank::default_bank());
    let mut fb = vec![0u32; fw * fh];
    let (wx, wy) = sim.world.units();
    println!("frame times at {fw}x{fh}, mid-outbreak ({} live agents), 600 frames each:", sim.agents.len());
    println!("{:<28} {:>8} {:>8} {:>8} {:>10}", "view / speed", "p50 ms", "p99 ms", "max ms", "fps @p99");
    let cams = [
        ("street (sprites)", Camera { cx: mx, cy: my, zoom: 3.0 }),
        ("city (tiles)", Camera { cx: mx, cy: my, zoom: 0.4 }),
        ("regional", Camera { cx: wx * 0.5, cy: wy * 0.5, zoom: 0.15 }),
    ];
    for (name, cam) in cams {
        for speed in [1.0f64, 2.0, 4.0] {
            let mut t = Vec::with_capacity(600);
            for _ in 0..600 {
                let t0 = Instant::now();
                sim.set_view(if cam.mode() == Mode::Sprites { Some(cam.view_rect(fw, fh)) } else { None });
                sim.advance(1.0 / 60.0, speed);
                r.render(sim, &cam, &mut fb, fw, fh);
                let ev: Vec<String> = sim.events.iter().rev().take(4).rev().map(|e| e.text.clone()).collect();
                draw_hud(&mut fb, fw, fh, &hud_lines(sim, &cam, 60.0, speed as f32, false, 0, 4), &ev);
                t.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            t.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let p = |q: f64| t[((t.len() - 1) as f64 * q) as usize];
            println!("{:<28} {:>8.2} {:>8.2} {:>8.2} {:>10.0}", format!("{name} {speed}x"), p(0.5), p(0.99), p(1.0), (1000.0 / p(0.99)).min(999.0));
        }
    }
}
