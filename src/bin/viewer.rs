//! Interactive window (minifb).
//!
//! Mouse: drag to pan · wheel to zoom · right-click drops a flare
//! Keys:  WASD/arrows pan · Q/E or -/= zoom · 1-4 jump to a city · Space pause
//!        [ ] speed · P palette (4-bit/2-bit) · G sprite grid (4x4/3x3) · L toggle LOD
//!        Esc quit

use minifb::{Key, KeyRepeat, MouseButton, MouseMode, Window, WindowOptions};
use ozs::render::{draw_hud, hud_lines, Camera, Mode, Renderer, TILE_ZOOM};
use ozs::sim::{FactionConfig, Sim};
use ozs::sprites::{parse, SpriteBank};
use std::time::Instant;

const SPEEDS: [f64; 6] = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0];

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
    let seed = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(1u64);
    let mut chaos_mode = args.iter().any(|a| a == "--chaos");
    let mut preset_idx = 1usize; // 0=outbreak, 1=5way, 2=chaos
    let mut sim = if let Some(cfg) = parse_faction_config(&args) {
        preset_idx = match cfg.preset_label() { "OUTBREAK" => 0, "17-CHAOS" => 2, _ => 1 };
        Sim::new_with_config(seed, cfg, chaos_mode)
    } else {
        let mut s = Sim::new(seed);
        if chaos_mode { s.set_all_vs_all_chaos(true); }
        s
    };
    // Optional custom sprite table next to the binary's working dir.
    let bank = match std::fs::read_to_string("sprites.txt") {
        Ok(text) => match parse(&text) {
            Ok(b) => { println!("loaded sprites.txt"); b }
            Err(errs) => { for e in errs { eprintln!("sprites.txt: {e}"); } SpriteBank::default_bank() }
        },
        Err(_) => SpriteBank::default_bank(),
    };
    let mut r = Renderer::new(&sim.world, bank);
    let (mut fw, mut fh) = (1280usize, 800usize);
    let mut win = Window::new("Open Zombie Sandbox", fw, fh, WindowOptions { resize: true, ..WindowOptions::default() }).expect("window");
    win.set_target_fps(60);
    let mut fb = vec![0u32; fw * fh];
    let (cx, cy) = sim.world.cities[0].center_units();
    let mut cam = Camera { cx, cy, zoom: 3.0 };
    let (mut paused, mut speed_i) = (false, 1usize);
    let mut last = Instant::now();
    let mut drag: Option<(f32, f32)> = None;
    let (mut fps, mut fps_acc, mut fps_n) = (60.0f32, 0.0f32, 0u32);

    while win.is_open() && !win.is_key_down(Key::Escape) {
        let (w, h) = win.get_size();
        if (w, h) != (fw, fh) && w > 0 && h > 0 {
            fw = w;
            fh = h;
            fb = vec![0; fw * fh];
        }
        let now = Instant::now();
        let dt = now.duration_since(last).as_secs_f64();
        last = now;
        fps_acc += dt as f32;
        fps_n += 1;
        if fps_acc > 0.5 { fps = fps_n as f32 / fps_acc; fps_acc = 0.0; fps_n = 0; }

        // --- input
        let pan = 600.0 / cam.zoom * dt as f32;
        if win.is_key_down(Key::A) || win.is_key_down(Key::Left) { cam.cx -= pan; }
        if win.is_key_down(Key::D) || win.is_key_down(Key::Right) { cam.cx += pan; }
        if win.is_key_down(Key::W) || win.is_key_down(Key::Up) { cam.cy -= pan; }
        if win.is_key_down(Key::S) || win.is_key_down(Key::Down) { cam.cy += pan; }
        let (mx, my) = win.get_mouse_pos(MouseMode::Pass).unwrap_or((fw as f32 * 0.5, fh as f32 * 0.5));
        if win.is_key_down(Key::Q) || win.is_key_down(Key::Minus) { cam.zoom_at((-1.5 * dt as f32).exp(), fw as f32 * 0.5, fh as f32 * 0.5, fw, fh); }
        if win.is_key_down(Key::E) || win.is_key_down(Key::Equal) { cam.zoom_at((1.5 * dt as f32).exp(), fw as f32 * 0.5, fh as f32 * 0.5, fw, fh); }
        if let Some((_, wy)) = win.get_scroll_wheel() { cam.zoom_at((wy * 0.12).exp(), mx, my, fw, fh); }
        if win.get_mouse_down(MouseButton::Left) {
            if let Some((px, py)) = drag { cam.cx -= (mx - px) / cam.zoom; cam.cy -= (my - py) / cam.zoom; }
            drag = Some((mx, my));
        } else {
            drag = None;
        }
        if win.get_mouse_down(MouseButton::Right) {
            let (x, y) = cam.to_world(mx, my, fw, fh);
            if sim.flares.last().map_or(true, |f| (f.x - x).abs() + (f.y - y).abs() > 20.0) { sim.drop_flare(x, y); }
        }
        for (k, ci) in [(Key::Key1, 0), (Key::Key2, 1), (Key::Key3, 2), (Key::Key4, 3)] {
            if win.is_key_pressed(k, KeyRepeat::No) {
                let (x, y) = sim.world.cities[ci].center_units();
                cam = Camera { cx: x, cy: y, zoom: 3.0 };
            }
        }
        if win.is_key_pressed(Key::Space, KeyRepeat::No) { paused = !paused; }
        if win.is_key_pressed(Key::LeftBracket, KeyRepeat::No) { speed_i = speed_i.saturating_sub(1); }
        if win.is_key_pressed(Key::RightBracket, KeyRepeat::No) { speed_i = (speed_i + 1).min(SPEEDS.len() - 1); }
        if win.is_key_pressed(Key::P, KeyRepeat::No) { r.palette ^= 1; }
        if win.is_key_pressed(Key::G, KeyRepeat::No) { r.sprite_n = if r.sprite_n == 4 { 3 } else { 4 }; }
        if win.is_key_pressed(Key::L, KeyRepeat::No) { sim.lod_enabled = !sim.lod_enabled; }
        if win.is_key_pressed(Key::C, KeyRepeat::No) {
            let (wx, wy) = cam.to_world(mx, my, fw, fh);
            sim.drop_supply(wx, wy);
        }
        if win.is_key_pressed(Key::Z, KeyRepeat::No) {
            let (wx, wy) = cam.to_world(mx, my, fw, fh);
            sim.spawn_outbreak(wx, wy, 5);
        }
        if win.is_key_pressed(Key::X, KeyRepeat::No) {
            let (wx, wy) = cam.to_world(mx, my, fw, fh);
            sim.airstrike(wx, wy);
        }
        if win.is_key_pressed(Key::K, KeyRepeat::No) {
            let (wx, wy) = cam.to_world(mx, my, fw, fh);
            sim.spawn_cultists(wx, wy, 5);
        }
        if win.is_key_pressed(Key::V, KeyRepeat::No) {
            let (wx, wy) = cam.to_world(mx, my, fw, fh);
            sim.spawn_aliens(wx, wy, 5);
        }
        if win.is_key_pressed(Key::B, KeyRepeat::No) {
            let (wx, wy) = cam.to_world(mx, my, fw, fh);
            sim.spawn_robots(wx, wy, 5);
        }
        if win.is_key_pressed(Key::M, KeyRepeat::No) {
            let (wx, wy) = cam.to_world(mx, my, fw, fh);
            sim.spawn_army(wx, wy, 4, 1);
        }
        if win.is_key_pressed(Key::T, KeyRepeat::No) {
            let (wx, wy) = cam.to_world(mx, my, fw, fh);
            sim.spawn_tentacle(wx, wy);
        }
        if win.is_key_pressed(Key::O, KeyRepeat::No) {
            let (wx, wy) = cam.to_world(mx, my, fw, fh);
            let mass = sim.params.blob_init_mass;
            sim.spawn_blob(wx, wy, mass);
        }
        if win.is_key_pressed(Key::N, KeyRepeat::No) {
            let (wx, wy) = cam.to_world(mx, my, fw, fh);
            sim.seed_mycelium(wx, wy, 2);
        }
        if win.is_key_pressed(Key::F, KeyRepeat::No) {
            let (wx, wy) = cam.to_world(mx, my, fw, fh);
            sim.ignite_fire(wx, wy, 1);
        }
        if win.is_key_pressed(Key::Y, KeyRepeat::No) {
            let (wx, wy) = cam.to_world(mx, my, fw, fh);
            sim.spawn_hazmat(wx, wy, 4);
        }
        if win.is_key_pressed(Key::U, KeyRepeat::No) {
            let (wx, wy) = cam.to_world(mx, my, fw, fh);
            sim.spawn_scavengers(wx, wy, 5);
        }
        if win.is_key_pressed(Key::I, KeyRepeat::No) {
            let (wx, wy) = cam.to_world(mx, my, fw, fh);
            sim.spawn_riot_police(wx, wy, 5);
        }
        if win.is_key_pressed(Key::J, KeyRepeat::No) {
            let (wx, wy) = cam.to_world(mx, my, fw, fh);
            sim.spawn_wildlife(wx, wy, 6);
        }
        if win.is_key_pressed(Key::Tab, KeyRepeat::No) {
            chaos_mode = !chaos_mode;
            sim.set_all_vs_all_chaos(chaos_mode);
        }
        if win.is_key_pressed(Key::Key5, KeyRepeat::No) {
            preset_idx = (preset_idx + 1) % 3;
            let cfg = match preset_idx {
                0 => FactionConfig::pure_outbreak(),
                1 => FactionConfig::five_way_war(),
                _ => FactionConfig::full_chaos(),
            };
            sim = Sim::new_with_config(seed, cfg, chaos_mode);
        }
        if win.is_key_pressed(Key::Key6, KeyRepeat::No) {
            let (wx, wy) = cam.to_world(mx, my, fw, fh);
            sim.spawn_rogue_traffic(wx, wy, 2);
        }
        if win.is_key_pressed(Key::Key7, KeyRepeat::No) {
            let (wx, wy) = cam.to_world(mx, my, fw, fh);
            sim.spawn_pigeons(wx, wy, 10);
        }
        if win.is_key_pressed(Key::Key8, KeyRepeat::No) {
            let (wx, wy) = cam.to_world(mx, my, fw, fh);
            sim.spawn_tourist_bus(wx, wy, 1);
        }
        if win.is_key_pressed(Key::Key9, KeyRepeat::No) {
            let (wx, wy) = cam.to_world(mx, my, fw, fh);
            sim.spawn_mimes(wx, wy, 4);
        }
        if win.is_key_pressed(Key::Key0, KeyRepeat::No) {
            sim.spawn_enabled_factions();
        }
        if win.is_key_pressed(Key::R, KeyRepeat::No) { sim.cycle_weather(); }
        if win.is_key_pressed(Key::H, KeyRepeat::No) { r.show_danger = !r.show_danger; }

        // --- LOD focus: hydrate the city under the camera once we're at city scale.
        if cam.zoom >= TILE_ZOOM {
            if let Some(ci) = sim.world.city_at_unit(cam.cx, cam.cy) { sim.set_focus(ci); }
        }
        sim.set_view(if cam.mode() == Mode::Sprites { Some(cam.view_rect(fw, fh)) } else { None });
        if !paused { sim.advance(dt, SPEEDS[speed_i]); }

        r.render(&sim, &cam, &mut fb, fw, fh);
        let ev: Vec<String> = sim.events.iter().rev().take(4).rev().map(|e| e.text.clone()).collect();
        let mut lines = hud_lines(&sim, &cam, fps, SPEEDS[speed_i] as f32, paused, r.palette, r.sprite_n);
        if !sim.lod_enabled { lines.push("LOD OFF: EVERY DISTRICT AT FULL RATE".into()); }
        if r.show_danger { lines.push("DANGER OVERLAY ON (H TO TOGGLE)".into()); }
        draw_hud(&mut fb, fw, fh, &lines, &ev);
        win.update_with_buffer(&fb, fw, fh).expect("present");
    }
}
