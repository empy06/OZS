//! Flow fields: an integration pass (multi-source BFS distance, optionally capped) and a
//! vector pass (best neighbour per tile). Agents read one byte per tick instead of pathfinding.
//! Rebuilds are time-sliced into a back buffer and swapped in when complete.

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
            cap: UNREACHED - 1, ascend: false, reached: 0, generation: 0,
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
                let x = (i % self.w) as i32;
                let y = (i / self.w) as i32;
                let mut best = self.bdist[i];
                let mut bd = NONE;
                for (k, &(dx, dy)) in DIRS.iter().enumerate() {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx < 0 || ny < 0 || nx >= w || ny >= h { continue; }
                    let n = (ny * w + nx) as usize;
                    if walk[n] == 0 { continue; }
                    if dx != 0 && dy != 0 && (walk[(y * w + nx) as usize] == 0 || walk[(ny * w + x) as usize] == 0) { continue; }
                    let nd = self.bdist[n];
                    if (self.ascend && nd > best) || (!self.ascend && nd < best) {
                        best = nd;
                        bd = k as u8;
                    }
                }
                self.bdir[i] = bd;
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
}

#[cfg(test)]
mod tests {
    use super::*;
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
