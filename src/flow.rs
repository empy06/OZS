//! Flow fields: an integration pass (multi-source BFS distance, optionally capped) and a
//! vector pass (best neighbour per tile). Agents read one byte per tick instead of pathfinding.
//! Full rebuilds are time-sliced into a back buffer and swapped in when complete. Capped
//! fields can instead be rebuilt *regionally*: a [`DirtyTracker`] compares per-chunk source
//! signatures and wall changes between rebuilds, and [`FlowField::rebuild_region`] redoes
//! only the dirty chunks plus a halo as wide as the cap, seeded from the unchanged
//! distances on the halo's edge.

pub const DIRS: [(i32, i32); 8] = [(0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1)];
pub const NONE: u8 = 255;
pub const UNREACHED: u16 = u16::MAX;

/// Unit vectors for DIRS.
const R: f32 = std::f32::consts::FRAC_1_SQRT_2;
pub const DIR_VEC: [(f32, f32); 8] = [(0.0, -1.0), (R, -R), (1.0, 0.0), (R, R), (0.0, 1.0), (-R, R), (-1.0, 0.0), (-R, -R)];

/// A flow field with a front buffer (read by agents) and a back buffer that is rebuilt
/// incrementally, a node budget per tick, so a 260k-tile city never causes a frame spike.
#[derive(Clone)]
pub struct FlowField {
    pub w: usize,
    pub h: usize,
    pub dist: Vec<u16>,
    pub dir: Vec<u8>,
    bdist: Vec<u16>,
    bdir: Vec<u8>,
    queue: Vec<u32>,
    head: usize,
    qi: usize,
    phase: Phase,
    cap: u16,
    ascend: bool,
    /// Tiles reached by the last completed rebuild.
    pub reached: usize,
    /// Completed rebuilds.
    pub generation: u64,
    /// Bucket queue for regional rebuilds (one bucket per distance up to the cap).
    buckets: Vec<Vec<u32>>,
}

/// Pick the best neighbour of tile (x, y) in `dist`: the lowest (descend) or highest
/// (ascend) distance, unreached counting as highest. No diagonal corner cutting.
#[inline]
fn best_dir(dist: &[u16], walk: &[u8], w: i32, h: i32, x: i32, y: i32, ascend: bool) -> u8 {
    let mut best = dist[(y * w + x) as usize];
    let mut bd = NONE;
    for (k, &(dx, dy)) in DIRS.iter().enumerate() {
        let (nx, ny) = (x + dx, y + dy);
        if nx < 0 || ny < 0 || nx >= w || ny >= h { continue; }
        let n = (ny * w + nx) as usize;
        if walk[n] == 0 { continue; }
        if dx != 0 && dy != 0 && (walk[(y * w + nx) as usize] == 0 || walk[(ny * w + x) as usize] == 0) { continue; }
        let nd = dist[n];
        if (ascend && nd > best) || (!ascend && nd < best) {
            best = nd;
            bd = k as u8;
        }
    }
    bd
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase { Idle, Integrate, Vectors }

impl FlowField {
    pub fn new(w: usize, h: usize) -> Self {
        FlowField {
            w, h,
            dist: vec![UNREACHED; w * h], dir: vec![NONE; w * h],
            bdist: vec![UNREACHED; w * h], bdir: vec![NONE; w * h],
            queue: Vec::with_capacity(w * h), head: 0, qi: 0, phase: Phase::Idle,
            cap: UNREACHED - 1, ascend: false, reached: 0, generation: 0, buckets: Vec::new(),
        }
    }

    pub fn idle(&self) -> bool { self.phase == Phase::Idle }

    /// Start a rebuild: multi-source BFS from `sources` (walkable tiles only), expanding
    /// to at most `cap`. `ascend` = flee field (move to larger distance; unreached = safest).
    pub fn begin(&mut self, walk: &[u8], sources: impl IntoIterator<Item = u32>, cap: u16, ascend: bool) {
        self.bdist.fill(UNREACHED);
        self.queue.clear();
        for s in sources {
            let s = s as usize;
            if walk[s] != 0 && self.bdist[s] == UNREACHED {
                self.bdist[s] = 0;
                self.queue.push(s as u32);
            }
        }
        self.head = 0;
        self.qi = 0;
        self.cap = cap;
        self.ascend = ascend;
        self.phase = Phase::Integrate;
    }

    /// Do up to `budget` node visits. Returns true when a rebuild completed (buffers swapped).
    pub fn work(&mut self, walk: &[u8], mut budget: usize) -> bool {
        let (w, h) = (self.w as i32, self.h as i32);
        if self.phase == Phase::Integrate {
            while self.head < self.queue.len() {
                if budget == 0 { return false; }
                budget -= 1;
                let i = self.queue[self.head] as usize;
                self.head += 1;
                let d = self.bdist[i];
                if d >= self.cap { continue; }
                let x = (i % self.w) as i32;
                let y = (i / self.w) as i32;
                for (dx, dy) in [(0, -1), (1, 0), (0, 1), (-1, 0)] {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx < 0 || ny < 0 || nx >= w || ny >= h { continue; }
                    let n = (ny * w + nx) as usize;
                    if walk[n] != 0 && self.bdist[n] == UNREACHED {
                        self.bdist[n] = d + 1;
                        self.queue.push(n as u32);
                    }
                }
            }
            self.bdir.fill(NONE);
            self.phase = Phase::Vectors;
        }
        if self.phase == Phase::Vectors {
            while self.qi < self.queue.len() {
                if budget == 0 { return false; }
                budget -= 1;
                let i = self.queue[self.qi] as usize;
                self.qi += 1;
                let (x, y) = ((i % self.w) as i32, (i / self.w) as i32);
                self.bdir[i] = best_dir(&self.bdist, walk, w, h, x, y, self.ascend);
            }
            std::mem::swap(&mut self.dist, &mut self.bdist);
            std::mem::swap(&mut self.dir, &mut self.bdir);
            self.reached = self.queue.len();
            self.generation += 1;
            self.phase = Phase::Idle;
            return true;
        }
        false
    }

    /// Synchronous rebuild (used for the static evacuation field and in tests).
    pub fn build(&mut self, walk: &[u8], sources: impl IntoIterator<Item = u32>, cap: u16, ascend: bool) {
        self.begin(walk, sources, cap, ascend);
        self.work(walk, usize::MAX);
    }

    /// Rebuild only the chunks set in `t.mask()` (dirty chunks already dilated by a halo of
    /// at least `cap` tiles), in place on the front buffer. Must be idle.
    ///
    /// Tiles outside the region are more than `cap` steps from any change, so their
    /// distances are still right; they seed the region's edge, together with the sources
    /// inside it, into a bucket queue (Dial's algorithm), which handles the mixed starting
    /// distances. Directions are then redone for the region plus a one-tile rim. The result
    /// matches a full rebuild exactly.
    pub fn rebuild_region(&mut self, walk: &[u8], t: &DirtyTracker, sources: &[u32], cap: u16, ascend: bool) {
        debug_assert!(self.idle());
        let (w, h) = (self.w, self.h);
        let (wi, hi) = (w as i32, h as i32);
        let mask = t.mask();
        let in_r = |x: usize, y: usize| mask[(y / t.chunk) * t.cw + x / t.chunk];
        let nb = cap as usize + 2;
        if self.buckets.len() < nb { self.buckets.resize_with(nb, Vec::new); }
        for b in self.buckets.iter_mut() { b.clear(); }
        let chunks = || (0..t.ch).flat_map(move |cy| (0..t.cw).map(move |cx| (cx, cy))).filter(|&(cx, cy)| mask[cy * t.cw + cx]);
        // 1. Clear the region.
        for (cx, cy) in chunks() {
            for y in cy * t.chunk..((cy + 1) * t.chunk).min(h) {
                self.dist[y * w + cx * t.chunk..y * w + ((cx + 1) * t.chunk).min(w)].fill(UNREACHED);
            }
        }
        // 2. Seeds: sources inside, then the edge, from the unchanged distances outside.
        for &s in sources {
            let s = s as usize;
            if walk[s] != 0 && in_r(s % w, s / w) && self.dist[s] != 0 {
                self.dist[s] = 0;
                self.buckets[0].push(s as u32);
            }
        }
        for (cx, cy) in chunks() {
            for y in cy * t.chunk..((cy + 1) * t.chunk).min(h) {
                for x in cx * t.chunk..((cx + 1) * t.chunk).min(w) {
                    let on_edge = x % t.chunk == 0 || y % t.chunk == 0 || x % t.chunk == t.chunk - 1 || y % t.chunk == t.chunk - 1;
                    if !on_edge || walk[y * w + x] == 0 { continue; }
                    for (dx, dy) in [(0i32, -1i32), (1, 0), (0, 1), (-1, 0)] {
                        let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                        if nx < 0 || ny < 0 || nx >= wi || ny >= hi || in_r(nx as usize, ny as usize) { continue; }
                        let du = self.dist[ny as usize * w + nx as usize];
                        if du < cap {
                            let d = du + 1;
                            let i = y * w + x;
                            if d < self.dist[i] {
                                self.dist[i] = d;
                                self.buckets[d as usize].push(i as u32);
                            }
                        }
                    }
                }
            }
        }
        // 3. Dial's algorithm inside the region.
        for d in 0..=cap {
            let bucket = std::mem::take(&mut self.buckets[d as usize]);
            for &i in &bucket {
                let i = i as usize;
                if self.dist[i] != d || d >= cap { continue; }
                let (x, y) = ((i % w) as i32, (i / w) as i32);
                for (dx, dy) in [(0i32, -1i32), (1, 0), (0, 1), (-1, 0)] {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx < 0 || ny < 0 || nx >= wi || ny >= hi || !in_r(nx as usize, ny as usize) { continue; }
                    let n = ny as usize * w + nx as usize;
                    if walk[n] != 0 && self.dist[n] > d + 1 {
                        self.dist[n] = d + 1;
                        self.buckets[d as usize + 1].push(n as u32);
                    }
                }
            }
            self.buckets[d as usize] = bucket;
        }
        // 4. Directions for the region plus a one-tile rim.
        for (cx, cy) in chunks() {
            let (x0, x1) = ((cx * t.chunk).saturating_sub(1), ((cx + 1) * t.chunk + 1).min(w));
            let (y0, y1) = ((cy * t.chunk).saturating_sub(1), ((cy + 1) * t.chunk + 1).min(h));
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = y * w + x;
                    self.dir[i] = if walk[i] == 0 || self.dist[i] == UNREACHED { NONE } else { best_dir(&self.dist, walk, wi, hi, x as i32, y as i32, ascend) };
                }
            }
        }
    }
}

/// Dirty-region bookkeeping for one flow field over a grid of `chunk`×`chunk` tile chunks.
/// Between rebuilds it compares an order-independent signature of each chunk's sources,
/// and remembers chunks whose walls changed.
pub struct DirtyTracker {
    pub chunk: usize,
    pub cw: usize,
    pub ch: usize,
    sig: Vec<u64>,
    next: Vec<u64>,
    walls: Vec<bool>,
    dirty: Vec<bool>,
    mask: Vec<bool>,
    /// Rebuilds so far: skipped (nothing changed), regional, full.
    pub counts: [u64; 3],
}

impl DirtyTracker {
    pub fn new(w: usize, h: usize, chunk: usize) -> Self {
        let (cw, ch) = (w.div_ceil(chunk), h.div_ceil(chunk));
        let n = cw * ch;
        DirtyTracker { chunk, cw, ch, sig: vec![0; n], next: vec![0; n], walls: vec![false; n], dirty: vec![false; n], mask: vec![false; n], counts: [0; 3] }
    }

    /// A wall / tile changed at tile index `i` of a `w`-wide grid.
    pub fn mark_wall(&mut self, i: usize, w: usize) {
        self.walls[(i / w / self.chunk) * self.cw + (i % w) / self.chunk] = true;
    }

    pub fn mask(&self) -> &[bool] { &self.mask }

    /// For fields whose sources only change with the tiles themselves: the dirty chunks are
    /// exactly the chunks with wall changes. Builds the dilated mask like [`Self::diff`]
    /// and returns its share, without needing the full source list.
    pub fn diff_walls(&mut self, cap: u16) -> f32 {
        std::mem::swap(&mut self.dirty, &mut self.walls);
        self.walls.fill(false);
        self.mask.fill(false);
        let halo = (cap as usize).div_ceil(self.chunk) as i32;
        let mut n = 0;
        for cy in 0..self.ch as i32 {
            for cx in 0..self.cw as i32 {
                if !self.dirty[cy as usize * self.cw + cx as usize] { continue; }
                for y in (cy - halo).max(0)..=(cy + halo).min(self.ch as i32 - 1) {
                    for x in (cx - halo).max(0)..=(cx + halo).min(self.cw as i32 - 1) {
                        let m = &mut self.mask[y as usize * self.cw + x as usize];
                        if !*m { *m = true; n += 1; }
                    }
                }
            }
        }
        n as f32 / self.mask.len() as f32
    }

    /// Tile indices covered by the current mask (row-major within each chunk).
    pub fn masked_tiles(&self, w: usize, h: usize) -> impl Iterator<Item = usize> + '_ {
        (0..self.ch).flat_map(move |cy| (0..self.cw).map(move |cx| (cx, cy))).filter(move |&(cx, cy)| self.mask[cy * self.cw + cx]).flat_map(
            move |(cx, cy)| {
                (cy * self.chunk..((cy + 1) * self.chunk).min(h)).flat_map(move |y| (cx * self.chunk..((cx + 1) * self.chunk).min(w)).map(move |x| y * w + x))
            },
        )
    }

    /// Feed this rebuild's sources. Computes the dirty chunks (changed signature or walls),
    /// dilates them by enough chunks to cover `cap` tiles into the mask, stores the new
    /// signatures, and returns the share of chunks in the mask (0 = nothing changed).
    pub fn diff(&mut self, w: usize, sources: &[u32], cap: u16) -> f32 {
        self.next.fill(0);
        for &s in sources {
            let s = s as usize;
            let c = (s / w / self.chunk) * self.cw + (s % w) / self.chunk;
            let mut z = (s as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            z ^= z >> 29;
            self.next[c] = self.next[c].wrapping_add(z);
        }
        let mut any = false;
        for c in 0..self.dirty.len() {
            self.dirty[c] = self.next[c] != self.sig[c] || self.walls[c];
            any |= self.dirty[c];
        }
        std::mem::swap(&mut self.sig, &mut self.next);
        self.walls.fill(false);
        self.mask.fill(false);
        if !any { return 0.0; }
        let halo = (cap as usize).div_ceil(self.chunk) as i32;
        let mut n = 0;
        for cy in 0..self.ch as i32 {
            for cx in 0..self.cw as i32 {
                if !self.dirty[cy as usize * self.cw + cx as usize] { continue; }
                for y in (cy - halo).max(0)..=(cy + halo).min(self.ch as i32 - 1) {
                    for x in (cx - halo).max(0)..=(cx + halo).min(self.cw as i32 - 1) {
                        let m = &mut self.mask[y as usize * self.cw + x as usize];
                        if !*m { *m = true; n += 1; }
                    }
                }
            }
        }
        n as f32 / self.mask.len() as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn regional_rebuild_matches_full_rebuild() {
        let (w, h) = (160usize, 128usize);
        let mut rng = Rng::new(7);
        let mut walk: Vec<u8> = (0..w * h).map(|_| (rng.f32() > 0.22) as u8).collect();
        let mut sources: Vec<u32> = (0..40).map(|_| rng.below((w * h) as u32)).collect();
        for (cap, ascend) in [(12u16, true), (40, false)] {
            let mut live = FlowField::new(w, h);
            let mut t = DirtyTracker::new(w, h, 32);
            t.diff(w, &sources, cap);
            live.build(&walk, sources.iter().copied(), cap, ascend);
            for round in 0..6 {
                // Move a few sources in one corner, and change a wall elsewhere sometimes.
                for s in sources.iter_mut().take(3) {
                    *s = (rng.below(40) as usize * w + rng.below(40) as usize) as u32;
                }
                if round % 2 == 1 {
                    let i = (100 * w + 120 + round) as usize;
                    walk[i] ^= 1;
                    t.mark_wall(i, w);
                }
                let share = t.diff(w, &sources, cap);
                assert!(share > 0.0 && share < 1.0, "a partial region ({share})");
                live.rebuild_region(&walk, &t, &sources, cap, ascend);
                let mut fresh = FlowField::new(w, h);
                fresh.build(&walk, sources.iter().copied(), cap, ascend);
                assert!(live.dist == fresh.dist, "cap {cap} round {round}: distances differ");
                assert!(live.dir == fresh.dir, "cap {cap} round {round}: directions differ");
            }
            assert_eq!(t.diff(w, &sources, cap), 0.0, "unchanged sources: nothing to do");
        }
    }
    #[test]
    fn descends_around_a_wall() {
        // 5x3, wall in the middle column except bottom row.
        let walk = [1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1u8];
        let mut f = FlowField::new(5, 3);
        f.build(&walk, [4u32], u16::MAX - 1, false);
        assert_eq!(f.dist[0], 8);
        // From (0,0) the best first move is the diagonal toward the gap.
        assert_eq!(DIRS[f.dir[0] as usize], (1, 1));
        // Flee field points away from the source.
        f.build(&walk, [4u32], u16::MAX - 1, true);
        assert_eq!(DIRS[f.dir[3] as usize], (0, 1));
    }
}
