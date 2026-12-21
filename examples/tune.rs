//! Quick A/B of Phase 1 mechanics: zombies alive after N seconds, per config.
use ozs::sim::Sim;
fn main() {
    let configs: [(&str, fn(&mut Sim)); 3] = [
        ("hit 0.55", |_| {}),
        ("hit 0.40", |s| s.params.hit_chance = 0.40),
        ("hit 0.30", |s| s.params.hit_chance = 0.30),
    ];
    for (name, f) in configs {
        let mut z = Vec::new();
        for seed in 1..=4 {
            let mut sim = Sim::new(seed);
            f(&mut sim);
            let (cx, cy) = sim.world.cities[0].center_units();
            sim.set_view(Some((cx - 213.0, cy - 120.0, cx + 213.0, cy + 120.0)));
            for _ in 0..3600 { sim.step(); }
            z.push(sim.agents.kind.iter().filter(|&&k| k == 2).count());
        }
        println!("{name:<14} zombies at 120 s (seeds 1-4): {z:?}");
    }
}
