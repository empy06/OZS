//! District density buckets: the aggregated state of a city that isn't hydrated.
//!
//! Each district stores humans / infected / zombies as `f32` (fractional so slow rates
//! don't round to zero). A cheap mean-field model advances them on the slow tick; zombies
//! diffuse to neighbour districts and humans flee down the zombie-fraction gradient.

pub struct DormantParams {
    /// Bites per zombie-second when surrounded by healthy humans.
    pub bite: f32,
    /// Kills per armed-human-second when surrounded by zombies.
    pub kill: f32,
    pub armed: f32,
    /// Mean seconds from bite to turn.
    pub turn_secs: f32,
    /// Fraction of a district's zombies that drift to neighbours per second.
    pub zombie_spread: f32,
    /// Fraction of humans that flee per second, scaled by local zombie fraction.
    pub human_flee: f32,
}

impl Default for DormantParams {
    fn default() -> Self {
        DormantParams { bite: 0.22, kill: 0.6, armed: 0.1, turn_secs: 8.0, zombie_spread: 0.03, human_flee: 0.08 }
    }
}

pub struct Buckets {
    pub dn: usize,
    pub h: Vec<f32>,
    pub i: Vec<f32>,
    pub z: Vec<f32>,
    /// Walkable tiles per district (capacity and heat weight).
    pub walk: Vec<f32>,
    th: Vec<f32>,
    tz: Vec<f32>,
}

impl Buckets {
    pub fn new(walk: Vec<f32>, dn: usize) -> Self {
        let n = walk.len();
        Buckets { dn, h: vec![0.0; n], i: vec![0.0; n], z: vec![0.0; n], walk, th: vec![0.0; n], tz: vec![0.0; n] }
    }

    pub fn len(&self) -> usize { self.walk.len() }
    pub fn is_empty(&self) -> bool { self.walk.is_empty() }

    /// Spread a population across districts in proportion to walkable area.
    pub fn seed_population(&mut self, pop: f32) {
        let total: f32 = self.walk.iter().sum();
        for d in 0..self.len() { self.h[d] = pop * self.walk[d] / total; }
    }

    pub fn clear(&mut self) {
        self.h.fill(0.0);
        self.i.fill(0.0);
        self.z.fill(0.0);
    }

    pub fn totals(&self) -> (f32, f32, f32) {
        (self.h.iter().sum(), self.i.iter().sum(), self.z.iter().sum())
    }

    /// Zombie pressure per district: zombies per healthy human.
    pub fn pressure(&self, d: usize) -> f32 { self.z[d] / (self.h[d] + 1.0) }

    fn neighbors(&self, d: usize) -> impl Iterator<Item = usize> + '_ {
        let (x, y, dn) = ((d % self.dn) as i32, (d / self.dn) as i32, self.dn as i32);
        [(0, -1), (1, 0), (0, 1), (-1, 0)].into_iter().filter_map(move |(dx, dy)| {
            let (nx, ny) = (x + dx, y + dy);
            (nx >= 0 && ny >= 0 && nx < dn && ny < dn).then_some((ny * dn + nx) as usize)
        })
    }

    pub fn step(&mut self, dt: f32, p: &DormantParams) {
        let n = self.len();
        for d in 0..n {
            let (mut h, mut i, mut z) = (self.h[d], self.i[d], self.z[d]);
            let tot = h + i + z;
            if tot < 0.01 { continue; }
            let crowd = (tot / self.walk[d].max(1.0) * 4.0).min(1.0);
            if z > 0.0 && h > 0.0 {
                let bites = (p.bite * z * (h / tot) * crowd * dt).min(h);
                let kills = (p.kill * p.armed * h * (z / tot) * crowd * dt).min(z);
                h -= bites;
                i += bites;
                z -= kills;
            }
            let turns = (i * dt / p.turn_secs).min(i);
            i -= turns;
            z += turns;
            self.h[d] = h;
            self.i[d] = i;
            self.z[d] = z;
        }
        // Diffusion: zombies spread, humans flee toward lower zombie fraction.
        self.th.copy_from_slice(&self.h);
        self.tz.copy_from_slice(&self.z);
        for d in 0..n {
            let nb: Vec<usize> = self.neighbors(d).collect();
            if nb.is_empty() { continue; }
            let zout = self.z[d] * p.zombie_spread * dt;
            if zout > 0.0 {
                self.tz[d] -= zout;
                for &m in &nb { self.tz[m] += zout / nb.len() as f32; }
            }
            let tot = self.h[d] + self.i[d] + self.z[d] + 1.0;
            let frac = self.z[d] / tot;
            if frac > 0.001 {
                let weights: Vec<f32> = nb.iter().map(|&m| (frac - self.z[m] / (self.h[m] + self.i[m] + self.z[m] + 1.0)).max(0.0)).collect();
                let wsum: f32 = weights.iter().sum();
                if wsum > 0.0 {
                    let hout = self.h[d] * p.human_flee * frac * dt;
                    self.th[d] -= hout;
                    for (k, &m) in nb.iter().enumerate() { self.th[m] += hout * weights[k] / wsum; }
                }
            }
        }
        std::mem::swap(&mut self.h, &mut self.th);
        std::mem::swap(&mut self.z, &mut self.tz);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn outbreak_grows_and_conserves_people() {
        let mut b = Buckets::new(vec![3000.0; 16], 4);
        b.seed_population(16_000.0);
        b.z[5] = 5.0;
        let p = DormantParams::default();
        let start = {
            let (h, i, z) = b.totals();
            h + i + z
        };
        for _ in 0..120 { b.step(0.5, &p); }
        let (h, i, z) = b.totals();
        assert!(z > 50.0, "outbreak should grow, z = {z}");
        // Only kills remove people.
        assert!(h + i + z <= start + 0.5);
        assert!(h + i + z > start * 0.8);
    }
}
