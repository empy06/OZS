//! Calibration: danger-grid levels at civilians' and zombies' positions mid-outbreak.
use ozs::agents::{HUMAN, ZOMBIE};
use ozs::sim::Sim;
fn main() {
    let mut sim = Sim::new(1);
    let (cx, cy) = sim.world.cities[0].center_units();
    sim.set_view(Some((cx - 213.0, cy - 120.0, cx + 213.0, cy + 120.0)));
    for t in [1800u64, 3600, 5400] {
        while sim.tick < t { sim.step(); }
        let mut h: Vec<f32> = (0..sim.agents.len()).filter(|&k| sim.agents.kind[k] == HUMAN).map(|k| sim.live.danger_at(sim.agents.x[k], sim.agents.y[k])).collect();
        let mut z: Vec<f32> = (0..sim.agents.len()).filter(|&k| sim.agents.kind[k] == ZOMBIE).map(|k| sim.live.danger_at(sim.agents.x[k], sim.agents.y[k])).collect();
        h.sort_by(|a, b| a.partial_cmp(b).unwrap());
        z.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p = |v: &[f32], q: f32| if v.is_empty() { 0.0 } else { v[((v.len() - 1) as f32 * q) as usize] };
        let share = |v: &[f32], th: f32| v.iter().filter(|&&d| d > th).count() as f32 / v.len().max(1) as f32 * 100.0;
        println!("t+{}s humans: p50 {:.2} p90 {:.2} p99 {:.2} | >min {:.1}% >alert {:.1}% >panic {:.2}%  || zombies p50 {:.1} p90 {:.1}",
            t / 30, p(&h, 0.5), p(&h, 0.9), p(&h, 0.99), share(&h, sim.params.danger_min), share(&h, sim.params.danger_alert), share(&h, sim.params.danger_panic), p(&z, 0.5), p(&z, 0.9));
    }
}
