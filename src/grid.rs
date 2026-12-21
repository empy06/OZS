//! Uniform spatial grid built by counting sort every tick.
//! Cell size ≥ the largest query radius, so a query reads its own cell + 8 neighbours.

pub struct Grid {
    pub cell: f32,
    inv: f32,
    pub cw: usize,
    pub ch: usize,
    pub ox: f32,
    pub oy: f32,
    /// `start[c]..start[c+1]` indexes `items` for cell `c`.
    pub start: Vec<u32>,
    pub items: Vec<u32>,
    cell_of: Vec<u32>,
    cursor: Vec<u32>,
}

impl Grid {
    pub fn new(ox: f32, oy: f32, w: f32, h: f32, cell: f32) -> Self {
        let cw = (w / cell).ceil().max(1.0) as usize;
        let ch = (h / cell).ceil().max(1.0) as usize;
        Grid { cell, inv: 1.0 / cell, cw, ch, ox, oy, start: vec![0; cw * ch + 1], items: Vec::new(), cell_of: Vec::new(), cursor: vec![0; cw * ch] }
    }

    #[inline]
    pub fn cell_xy(&self, x: f32, y: f32) -> (usize, usize) {
        let cx = ((x - self.ox) * self.inv) as i32;
        let cy = ((y - self.oy) * self.inv) as i32;
        (cx.clamp(0, self.cw as i32 - 1) as usize, cy.clamp(0, self.ch as i32 - 1) as usize)
    }

    pub fn rebuild(&mut self, xs: &[f32], ys: &[f32]) {
        let n = xs.len();
        self.cell_of.resize(n, 0);
        self.items.resize(n, 0);
        self.start.fill(0);
        for i in 0..n {
            let (cx, cy) = self.cell_xy(xs[i], ys[i]);
            let c = cy * self.cw + cx;
            self.cell_of[i] = c as u32;
            self.start[c + 1] += 1;
        }
        for c in 0..self.cw * self.ch {
            self.start[c + 1] += self.start[c];
        }
        self.cursor.copy_from_slice(&self.start[..self.cw * self.ch]);
        for i in 0..n {
            let c = self.cell_of[i] as usize;
            self.items[self.cursor[c] as usize] = i as u32;
            self.cursor[c] += 1;
        }
    }

    /// Agents in cell `c` (flat index) as of the last rebuild.
    #[inline]
    pub fn count(&self, c: usize) -> usize { (self.start[c + 1] - self.start[c]) as usize }

    /// Flat cell index of a point.
    #[inline]
    pub fn cell_at(&self, x: f32, y: f32) -> usize {
        let (cx, cy) = self.cell_xy(x, y);
        cy * self.cw + cx
    }

    /// Cell index of agent `i` as of the last rebuild.
    #[inline]
    pub fn cell_index(&self, i: usize) -> usize { self.cell_of[i] as usize }

    #[inline]
    pub fn cell(&self, cx: usize, cy: usize) -> &[u32] {
        let c = cy * self.cw + cx;
        &self.items[self.start[c] as usize..self.start[c + 1] as usize]
    }

    /// Visit every index in the 3×3 block around (x, y).
    #[inline]
    pub fn for_neighbors(&self, x: f32, y: f32, mut f: impl FnMut(u32)) {
        let (cx, cy) = self.cell_xy(x, y);
        let x0 = cx.saturating_sub(1);
        let y0 = cy.saturating_sub(1);
        let x1 = (cx + 1).min(self.cw - 1);
        let y1 = (cy + 1).min(self.ch - 1);
        for gy in y0..=y1 {
            for gx in x0..=x1 {
                for &j in self.cell(gx, gy) { f(j); }
            }
        }
    }

    /// Visit indices in the cells overlapping the circle (x, y, r) until `f` returns
    /// false. For short-range work (separation) this reads 1–4 cells instead of 9, and
    /// the early exit bounds the cost inside dense crowds.
    #[inline]
    pub fn for_within(&self, x: f32, y: f32, r: f32, mut f: impl FnMut(u32) -> bool) {
        let (x0, y0) = self.cell_xy(x - r, y - r);
        let (x1, y1) = self.cell_xy(x + r, y + r);
        for gy in y0..=y1 {
            for gx in x0..=x1 {
                for &j in self.cell(gx, gy) {
                    if !f(j) { return; }
                }
            }
        }
    }
}
