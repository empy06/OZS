//! Where do dense piles form? Top cells by occupancy with their dominant states.
use ozs::agents::state::NAMES;
use ozs::sim::Sim;
fn main() {
    let mut sim = Sim::new(1);
    let (cx, cy) = sim.world.cities[0].center_units();
    sim.set_view(Some((cx - 213.0, cy - 120.0, cx + 213.0, cy + 120.0)));
    for t in [5400u64, 9000, 10800] {
        while sim.tick < t { sim.step(); }
        let g = &sim.live.grid;
        let mut cells: Vec<(usize, usize, usize)> = (0..g.ch).flat_map(|y| (0..g.cw).map(move |x| (x, y))).map(|(x, y)| (g.cell(x, y).len(), x, y)).collect();
        cells.sort_by(|a, b| b.0.cmp(&a.0));
        let occ: Vec<usize> = cells.iter().map(|c| c.0).filter(|&c| c > 0).collect();
        println!("t+{}s: non-empty cells {}, p50 {}, p99 {}, max {}", t / 30, occ.len(), occ[occ.len() / 2], occ[occ.len() / 100], occ[0]);
        for &(n, x, y) in cells.iter().take(4) {
            let mut h = [0usize; 32];
            for &j in g.cell(x, y) { h[sim.agents.behavior[j as usize] as usize] += 1; }
            let mut top: Vec<(usize, &str)> = h.iter().enumerate().filter(|(_, c)| **c > 0).map(|(s, c)| (*c, NAMES[s])).collect();
            top.sort_by(|a, b| b.0.cmp(&a.0));
            let (wx, wy) = (g.ox + x as f32 * g.cell, g.oy + y as f32 * g.cell);
            let li = sim.live.local_tile(wx + 6.0, wy + 6.0);
            println!("   cell ({x},{y}) {n} agents, tile walk {} bld {}: {:?}", sim.live.walk[li], sim.live.bld[li], &top[..top.len().min(3)]);
        }
    }
}
