//! Sculpt edits: inflate, smooth, stroke, grab, warp, deform, symmetrize.
//!
//! Every shape-changing edit works on a region of interest (ROI), modifies
//! lattice values there, reclassifies the ROI blocks and finishes with a
//! redistance pass so that `|∇φ| = 1` holds in the band again.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use glam::{IVec3, Quat, Vec3};
use rayon::prelude::*;

use crate::SdfError;
use crate::block::{BS, BS3, BlockKey, local_index};
use crate::grid::{Grid, block_range_for_aabb, keys_in_range};
use crate::region::{region_in_subtree, region_locked};

/// Area selector for edits and measurements.
#[derive(Clone, Debug, PartialEq)]
pub enum Selector {
    All,
    Aabb {
        min: Vec3,
        max: Vec3,
    },
    Sphere {
        center: Vec3,
        radius: f32,
    },
    Region {
        id: u16,
    },
    /// Union of spheres along a painted brush stroke: sphere centres in mm
    /// and the brush radius in mm (the studio's brush selection).
    Brush {
        points: Vec<Vec3>,
        radius: f32,
    },
}

impl Selector {
    /// Signed distance from `p` to the brush core: ≤ 0 inside any brush sphere.
    fn brush_dist(p: Vec3, points: &[Vec3], radius: f32) -> f32 {
        let mut best = f32::INFINITY;
        for c in points {
            let d = (p - *c).length() - radius;
            if d < best {
                best = d;
            }
        }
        best
    }

    /// Bounding box of a brush stroke (points expanded by the radius).
    fn brush_aabb(points: &[Vec3], radius: f32) -> Option<crate::Aabb> {
        let first = *points.first()?;
        let mut min = first;
        let mut max = first;
        for c in points {
            min = min.min(*c);
            max = max.max(*c);
        }
        Some(crate::Aabb::new(min, max).expand(radius))
    }
}

/// Stroke kinds for [`Grid::stroke`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrokeKind {
    Inflate,
    Crease,
    Pinch,
    Flatten,
}

/// Deformation kinds for [`Grid::deform`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeformKind {
    Bend,
    Twist,
    Taper,
}

/// What an edit changed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EditStats {
    pub cells_changed: u64,
    pub locked_skipped: u64,
    pub roi_blocks: usize,
    pub changed_blocks: usize,
}

/// Per-block values computed in parallel before they are committed to the grid.
///
/// The big arrays live on the heap on purpose: parallel iterator plumbing moves
/// result values through small stack frames, and passing 16–24 KB values by
/// value overflows the default worker stacks.
pub(crate) struct BlockOut {
    pub key: BlockKey,
    pub vals: Box<[f32; BS3]>,
    pub labels: Option<Box<[u16; BS3]>>,
    pub region: u16,
}

impl BlockOut {
    pub(crate) fn new(key: BlockKey, region: u16) -> Self {
        Self {
            key,
            vals: Box::new([0.0f32; BS3]),
            labels: None,
            region,
        }
    }
}

#[inline]
fn smoothstep(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Distance (mm) to the nearest point of a polyline.
fn dist_to_polyline(p: Vec3, path: &[Vec3]) -> (f32, Vec3) {
    let mut best_d = f32::INFINITY;
    let mut best_q = path[0];
    if path.len() == 1 {
        let d = (p - path[0]).length();
        return (d, path[0]);
    }
    for seg in path.windows(2) {
        let a = seg[0];
        let b = seg[1];
        let ab = b - a;
        let t = ((p - a).dot(ab) / ab.length_squared().max(1e-12)).clamp(0.0, 1.0);
        let q = a + ab * t;
        let d = (p - q).length();
        if d < best_d {
            best_d = d;
            best_q = q;
        }
    }
    (best_d, best_q)
}

/// Dense chamfer distance (mm) to the nearest cell of a region; used for falloff.
pub(crate) struct DenseDist {
    origin: IVec3,
    dims: [usize; 3],
    dist: Vec<f32>,
}

impl DenseDist {
    fn build(grid: &Grid, region: u16, blocks: &[BlockKey], cap_mm: f32) -> Self {
        let mut bmin = [i32::MAX; 3];
        let mut bmax = [i32::MIN; 3];
        for k in blocks {
            bmin[0] = bmin[0].min(k.x);
            bmin[1] = bmin[1].min(k.y);
            bmin[2] = bmin[2].min(k.z);
            bmax[0] = bmax[0].max(k.x);
            bmax[1] = bmax[1].max(k.y);
            bmax[2] = bmax[2].max(k.z);
        }
        let bs = BS as i32;
        let origin = IVec3::new(bmin[0] * bs, bmin[1] * bs, bmin[2] * bs);
        let dims = [
            ((bmax[0] - bmin[0] + 1) * bs) as usize,
            ((bmax[1] - bmin[1] + 1) * bs) as usize,
            ((bmax[2] - bmin[2] + 1) * bs) as usize,
        ];
        let total = dims[0] * dims[1] * dims[2];
        let mut dist = vec![f32::INFINITY; total];
        let idx = |i: usize, j: usize, k: usize| i + dims[0] * (j + dims[1] * k);
        let mut heap: BinaryHeap<(Reverse<u64>, usize)> = BinaryHeap::new();
        let regions = &grid.regions;
        for k in 0..dims[2] {
            for j in 0..dims[1] {
                for i in 0..dims[0] {
                    let c = origin + IVec3::new(i as i32, j as i32, k as i32);
                    let lab = grid.label_at(c);
                    if region_in_subtree(regions, lab, region) {
                        let id = idx(i, j, k);
                        dist[id] = 0.0;
                        heap.push((Reverse(0), id));
                    }
                }
            }
        }
        let h = grid.h;
        let cap = cap_mm + h;
        let offs: [(i32, i32, i32, f32); 26] = {
            let mut o = [(0i32, 0i32, 0i32, 0f32); 26];
            let mut n = 0;
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if dx == 0 && dy == 0 && dz == 0 {
                            continue;
                        }
                        let w = ((dx * dx + dy * dy + dz * dz) as f32).sqrt() * h;
                        o[n] = (dx, dy, dz, w);
                        n += 1;
                    }
                }
            }
            o
        };
        while let Some((Reverse(dq), id)) = heap.pop() {
            let cur = dist[id];
            if (dq as f32) * 1e-4 > cur + 1e-6 {
                continue;
            }
            let i = id % dims[0];
            let j = (id / dims[0]) % dims[1];
            let k = id / (dims[0] * dims[1]);
            for &(dx, dy, dz, w) in offs.iter() {
                let ni = i as i32 + dx;
                let nj = j as i32 + dy;
                let nk = k as i32 + dz;
                if ni < 0
                    || nj < 0
                    || nk < 0
                    || ni >= dims[0] as i32
                    || nj >= dims[1] as i32
                    || nk >= dims[2] as i32
                {
                    continue;
                }
                let nid = idx(ni as usize, nj as usize, nk as usize);
                let nd = cur + w;
                if nd < dist[nid] && nd <= cap {
                    dist[nid] = nd;
                    heap.push((Reverse((nd as f64 * 1e4) as u64), nid));
                }
            }
        }
        Self { origin, dims, dist }
    }

    fn get(&self, c: IVec3) -> f32 {
        let d = c - self.origin;
        if d.x < 0
            || d.y < 0
            || d.z < 0
            || d.x as usize >= self.dims[0]
            || d.y as usize >= self.dims[1]
            || d.z as usize >= self.dims[2]
        {
            return f32::INFINITY;
        }
        self.dist[d.x as usize + self.dims[0] * (d.y as usize + self.dims[1] * d.z as usize)]
    }
}

/// Internal selector evaluation context.
pub(crate) struct SelCtx {
    pub(crate) sel: Selector,
    pub(crate) falloff_mm: f32,
    pub(crate) region_dist: Option<DenseDist>,
}

impl SelCtx {
    pub(crate) fn new(grid: &Grid, sel: &Selector, falloff_mm: f32, margin_mm: f32) -> Self {
        let region_dist = match sel {
            Selector::Region { id } if falloff_mm > 0.0 => {
                let blocks = grid.region_blocks(*id, falloff_mm + margin_mm);
                Some(DenseDist::build(grid, *id, &blocks, falloff_mm))
            }
            _ => None,
        };
        Self {
            sel: sel.clone(),
            falloff_mm,
            region_dist,
        }
    }

    /// Selector weight at a lattice point: 1 inside the core, smooth falloff outside.
    pub(crate) fn weight(&self, grid: &Grid, c: IVec3) -> f32 {
        let p = c.as_vec3() * grid.h;
        let f = self.falloff_mm;
        match &self.sel {
            Selector::All => 1.0,
            Selector::Aabb { min, max } => {
                let q = (p - (*min + *max) * 0.5).abs() - (*max - *min) * 0.5;
                let d = q.max(Vec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0);
                if d <= 0.0 {
                    1.0
                } else if f > 0.0 {
                    smoothstep(1.0 - d / f)
                } else {
                    0.0
                }
            }
            Selector::Sphere { center, radius } => {
                let d = (p - *center).length() - *radius;
                if d <= 0.0 {
                    1.0
                } else if f > 0.0 {
                    smoothstep(1.0 - d / f)
                } else {
                    0.0
                }
            }
            Selector::Region { id } => {
                if f <= 0.0 {
                    let lab = grid.label_at(c);
                    if region_in_subtree(&grid.regions, lab, *id) {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    let d = self
                        .region_dist
                        .as_ref()
                        .map(|r| r.get(c))
                        .unwrap_or(f32::INFINITY);
                    if d <= 0.0 {
                        1.0
                    } else {
                        smoothstep(1.0 - d / f)
                    }
                }
            }
            Selector::Brush { points, radius } => {
                let d = Selector::brush_dist(p, points, *radius);
                if d <= 0.0 {
                    1.0
                } else if f > 0.0 {
                    smoothstep(1.0 - d / f)
                } else {
                    0.0
                }
            }
        }
    }

    /// Core membership (no falloff): used for labelling and lock checks.
    pub(crate) fn contains(&self, grid: &Grid, c: IVec3) -> bool {
        match &self.sel {
            Selector::All => true,
            Selector::Aabb { min, max } => {
                let p = c.as_vec3() * grid.h;
                p.x >= min.x
                    && p.y >= min.y
                    && p.z >= min.z
                    && p.x <= max.x
                    && p.y <= max.y
                    && p.z <= max.z
            }
            Selector::Sphere { center, radius } => {
                let p = c.as_vec3() * grid.h;
                (p - *center).length() <= *radius
            }
            Selector::Region { id } => {
                let lab = grid.label_at(c);
                region_in_subtree(&grid.regions, lab, *id)
            }
            Selector::Brush { points, radius } => {
                let p = c.as_vec3() * grid.h;
                points.iter().any(|c| (p - *c).length() <= *radius)
            }
        }
    }
}

impl Grid {
    fn expand_blocks(&self, mut keys: Vec<BlockKey>, margin_mm: f32) -> Vec<BlockKey> {
        if keys.is_empty() {
            return keys;
        }
        let n = (margin_mm / (BS as f32 * self.h)).ceil() as i32;
        if n <= 0 {
            keys.sort_unstable();
            keys.dedup();
            return keys;
        }
        let mut set = std::collections::BTreeSet::new();
        for k in keys {
            for dz in -n..=n {
                for dy in -n..=n {
                    for dx in -n..=n {
                        set.insert(BlockKey::new(k.x + dx, k.y + dy, k.z + dz));
                    }
                }
            }
        }
        set.into_iter().collect()
    }

    /// Blocks that contain cells of a region (or its descendants).
    pub fn region_blocks(&self, region: u16, margin_mm: f32) -> Vec<BlockKey> {
        let regions = &self.regions;
        let mut keys: Vec<BlockKey> = Vec::new();
        for (&key, block) in self.blocks.iter() {
            if region == 0 {
                keys.push(key);
                continue;
            }
            let hit = match &block.labels {
                Some(l) => l.iter().any(|&id| region_in_subtree(regions, id, region)),
                None => region_in_subtree(regions, 0, region),
            };
            if hit {
                keys.push(key);
            }
        }
        for key in self.solid.iter_set() {
            if self.blocks.contains_key(&key) {
                continue;
            }
            let lab = self.solid_region.get(&key).copied().unwrap_or(0);
            if region == 0 || region_in_subtree(regions, lab, region) {
                keys.push(key);
            }
        }
        self.expand_blocks(keys, margin_mm)
    }

    /// ROI block list for a selector, expanded by `margin_mm`.
    pub fn selector_blocks(&self, sel: &Selector, margin_mm: f32) -> Vec<BlockKey> {
        match sel {
            Selector::All => {
                let keys = self.occupied_keys();
                self.expand_blocks(keys, margin_mm)
            }
            Selector::Aabb { min, max } => {
                let aabb = crate::Aabb::new(*min, *max).expand(margin_mm + self.h);
                let (kmin, kmax) = block_range_for_aabb(aabb, self.h);
                keys_in_range(kmin, kmax)
            }
            Selector::Sphere { center, radius } => {
                let aabb = crate::Aabb::from_center_half(*center, Vec3::splat(*radius))
                    .expand(margin_mm + self.h);
                let (kmin, kmax) = block_range_for_aabb(aabb, self.h);
                keys_in_range(kmin, kmax)
            }
            Selector::Region { id } => self.region_blocks(*id, margin_mm),
            Selector::Brush { points, radius } => match Selector::brush_aabb(points, *radius) {
                Some(aabb) => {
                    let (kmin, kmax) =
                        block_range_for_aabb(aabb.expand(margin_mm + self.h), self.h);
                    keys_in_range(kmin, kmax)
                }
                None => Vec::new(),
            },
        }
    }

    /// Returns the first locked region label that an edit with weight > 0
    /// would touch near the surface.
    fn locked_hit(&self, keys: &[BlockKey], ctx: &SelCtx) -> Option<u16> {
        let bm = self.band_mm();
        for &key in keys {
            let origin = key.origin_cell();
            for lz in 0..BS {
                for ly in 0..BS {
                    for lx in 0..BS {
                        let c = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                        let phi = self.sample_cell(c);
                        if phi.abs() <= bm + 1e-4 && ctx.weight(self, c) > 0.0 {
                            let lab = self.label_at(c);
                            if region_locked(&self.regions, lab) {
                                return Some(lab);
                            }
                        }
                    }
                }
            }
        }
        None
    }

    pub(crate) fn locked_err(&self, op: &'static str, region: u16) -> SdfError {
        let name = self
            .regions
            .get(region as usize)
            .map(|r| r.name.clone())
            .unwrap_or_else(|| format!("region #{region}"));
        SdfError::Locked { op, region: name }
    }

    /// Applies per-block scalar values `vals` (lattice, mm) and reclassifies blocks.
    /// Returns `(cells_changed, blocks_changed, changed_keys)`.
    fn commit_values(&mut self, results: Vec<BlockOut>) -> (u64, usize, Vec<BlockKey>) {
        let h = self.h;
        let band = self.band_cells;
        let tol = (band / 32767.0) * h * 0.75;
        let mut cells_changed = 0u64;
        let mut blocks_changed = 0usize;
        let mut changed_keys: Vec<BlockKey> = Vec::new();
        for r in results {
            let key = r.key;
            let origin = key.origin_cell();
            let mut changed = 0u64;
            for i in 0..BS3 {
                let c =
                    origin + IVec3::new((i % 16) as i32, ((i / 16) % 16) as i32, (i / 256) as i32);
                let old = self.sample_cell(c);
                if (old - r.vals[i]).abs() > tol {
                    changed += 1;
                }
            }
            if changed == 0 {
                continue;
            }
            self.classify_block(key, &r.vals, r.labels.as_deref(), r.region);
            cells_changed += changed;
            blocks_changed += 1;
            changed_keys.push(key);
        }
        (cells_changed, blocks_changed, changed_keys)
    }

    /// Copies the existing labels of every ROI block into the parallel results so
    /// that reclassification does not drop region annotations.
    fn carry_labels(&self, results: &mut [BlockOut]) {
        for r in results.iter_mut() {
            if let Some(b) = self.blocks.get(&r.key) {
                r.labels = b.labels.clone();
            } else if r.region != 0 && self.solid.get(r.key) {
                // A solid block has no per-cell labels, only one region.
                // Seed the map so cells that turn into band cells (shrink,
                // grab, warp) keep that region instead of falling back to 0.
                let mut labels = Box::new([0u16; BS3]);
                for (i, v) in r.vals.iter().enumerate() {
                    if *v < 0.0 {
                        labels[i] = r.region;
                    }
                }
                r.labels = Some(labels);
            }
        }
    }

    /// Counts locked cells inside the weighted selector area (soft-lock edits).
    fn count_locked(&self, keys: &[BlockKey], ctx: &SelCtx) -> u64 {
        let mut n = 0u64;
        for &key in keys {
            let origin = key.origin_cell();
            for lz in 0..BS {
                for ly in 0..BS {
                    for lx in 0..BS {
                        let c = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                        if ctx.weight(self, c) > 0.0 && self.is_locked_at(c) {
                            n += 1;
                        }
                    }
                }
            }
        }
        n
    }

    /// True when the lattice cell `c` lies inside the selector's core (the
    /// region with full weight, ignoring any falloff).
    pub fn selector_contains(&self, sel: &Selector, c: IVec3) -> bool {
        SelCtx::new(self, sel, 0.0, 0.0).contains(self, c)
    }

    /// Redistances the changed blocks plus one layer of neighbours.
    fn redistance_changed(&mut self, changed: &[BlockKey]) {
        if !changed.is_empty() {
            let roi = crate::grid::expand_keys(changed, 1);
            self.redistance_blocks(&roi);
        }
    }

    /// Inflates (amount > 0) or deflates (amount < 0) the surface inside the
    /// selector: `phi' = phi - amount * w(p)`. Hard lock: returns `LOCKED`.
    pub fn inflate(
        &mut self,
        sel: &Selector,
        amount_mm: f32,
        falloff_mm: f32,
    ) -> Result<EditStats, SdfError> {
        let margin = amount_mm.abs() + falloff_mm + self.band_mm() + 2.0 * self.h;
        let keys = self.selector_blocks(sel, margin);
        if keys.is_empty() {
            return Ok(EditStats::default());
        }
        let ctx = SelCtx::new(self, sel, falloff_mm, margin);
        if let Some(reg) = self.locked_hit(&keys, &ctx) {
            return Err(self.locked_err("inflate", reg));
        }
        let this: &Grid = self;
        let mut results: Vec<BlockOut> = keys
            .par_iter()
            .map(|&key| {
                let origin = key.origin_cell();
                let old_region = this.solid_region.get(&key).copied().unwrap_or(0);
                let mut out = BlockOut::new(key, old_region);
                for lz in 0..BS {
                    for ly in 0..BS {
                        for lx in 0..BS {
                            let c = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                            let idx = local_index(lx, ly, lz);
                            let phi = this.sample_cell(c);
                            let w = ctx.weight(this, c);
                            out.vals[idx] = if w > 0.0 { phi - amount_mm * w } else { phi };
                        }
                    }
                }
                out
            })
            .collect();
        self.carry_labels(&mut results);
        let (cells, blocks, changed) = self.commit_values(results);
        self.redistance_changed(&changed);
        Ok(EditStats {
            cells_changed: cells,
            locked_skipped: 0,
            roi_blocks: keys.len(),
            changed_blocks: blocks,
        })
    }

    /// Laplacian smoothing of the field inside the selector, then redistance.
    /// Locked cells are skipped and counted in `locked_skipped`.
    pub fn smooth(
        &mut self,
        sel: &Selector,
        falloff_mm: f32,
        strength: f32,
        iterations: usize,
    ) -> Result<EditStats, SdfError> {
        let margin = falloff_mm + self.band_mm() + (iterations as f32 + 2.0) * self.h;
        let keys = self.selector_blocks(sel, margin);
        if keys.is_empty() {
            return Ok(EditStats::default());
        }
        let ctx = SelCtx::new(self, sel, falloff_mm, margin);
        let h = self.h;
        let bm = self.band_mm();
        let lam = strength.clamp(0.0, 0.49);
        let mut cells_changed = 0u64;
        let mut changed_blocks = 0usize;
        let mut changed_all: std::collections::BTreeSet<BlockKey> =
            std::collections::BTreeSet::new();
        let steps = iterations.max(1);
        for _ in 0..steps {
            let this: &Grid = self;
            let mut results: Vec<BlockOut> = keys
                .par_iter()
                .map(|&key| {
                    let origin = key.origin_cell();
                    let old_region = this.solid_region.get(&key).copied().unwrap_or(0);
                    let mut out = BlockOut::new(key, old_region);
                    for lz in 0..BS {
                        for ly in 0..BS {
                            for lx in 0..BS {
                                let c = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                                let idx = local_index(lx, ly, lz);
                                let phi = this.sample_cell(c);
                                let w = ctx.weight(this, c);
                                if w <= 0.0 || phi.abs() > bm + h || this.is_locked_at(c) {
                                    out.vals[idx] = phi;
                                    continue;
                                }
                                let mut sum = 0.0f32;
                                for d in [
                                    IVec3::X,
                                    IVec3::NEG_X,
                                    IVec3::Y,
                                    IVec3::NEG_Y,
                                    IVec3::Z,
                                    IVec3::NEG_Z,
                                ] {
                                    sum += this.sample_cell(c + d);
                                }
                                let lap = sum / 6.0 - phi;
                                out.vals[idx] = phi + lam * w * lap;
                            }
                        }
                    }
                    out
                })
                .collect();
            self.carry_labels(&mut results);
            let (c, b, ch) = self.commit_values(results);
            cells_changed += c;
            changed_blocks = changed_blocks.max(b);
            changed_all.extend(ch);
        }
        // Locked cells skipped in the weighted area, counted once on the final ROI.
        let this: &Grid = self;
        let locked_skipped: u64 = keys
            .par_iter()
            .map(|&key| {
                let origin = key.origin_cell();
                let mut s = 0u64;
                for lz in 0..BS {
                    for ly in 0..BS {
                        for lx in 0..BS {
                            let c = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                            if ctx.weight(this, c) > 0.0
                                && this.sample_cell(c).abs() <= bm + h
                                && this.is_locked_at(c)
                            {
                                s += 1;
                            }
                        }
                    }
                }
                s
            })
            .sum();
        let changed_vec: Vec<BlockKey> = changed_all.into_iter().collect();
        self.redistance_changed(&changed_vec);
        Ok(EditStats {
            cells_changed,
            locked_skipped,
            roi_blocks: keys.len(),
            changed_blocks,
        })
    }

    /// Applies a stroke along a polyline path. Hard lock: returns `LOCKED`.
    pub fn stroke(
        &mut self,
        kind: StrokeKind,
        path: &[Vec3],
        radius_mm: f32,
        amount_mm: f32,
    ) -> Result<EditStats, SdfError> {
        if path.is_empty() || radius_mm <= 0.0 {
            return Ok(EditStats::default());
        }
        let mut lo = path[0];
        let mut hi = path[0];
        for &p in path {
            lo = lo.min(p);
            hi = hi.max(p);
        }
        let margin = radius_mm + amount_mm.abs() + self.band_mm() + 2.0 * self.h;
        let sel = Selector::Aabb {
            min: lo - Vec3::splat(margin),
            max: hi + Vec3::splat(margin),
        };
        let keys = self.selector_blocks(&sel, margin);
        // Hard lock check on the stroke core (weight > 0 near the surface).
        {
            let h = self.h;
            let bm = self.band_mm();
            for &key in &keys {
                let origin = key.origin_cell();
                for lz in 0..BS {
                    for ly in 0..BS {
                        for lx in 0..BS {
                            let c = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                            let p = c.as_vec3() * h;
                            let (d, _) = dist_to_polyline(p, path);
                            if d < radius_mm && self.sample_cell(c).abs() <= bm + 1e-4 {
                                let lab = self.label_at(c);
                                if region_locked(&self.regions, lab) {
                                    return Err(self.locked_err("stroke", lab));
                                }
                            }
                        }
                    }
                }
            }
        }
        let this: &Grid = self;
        let h = self.h;
        let mut results: Vec<BlockOut> = keys
            .par_iter()
            .map(|&key| {
                let origin = key.origin_cell();
                let old_region = this.solid_region.get(&key).copied().unwrap_or(0);
                let mut out = BlockOut::new(key, old_region);
                for lz in 0..BS {
                    for ly in 0..BS {
                        for lx in 0..BS {
                            let c = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                            let idx = local_index(lx, ly, lz);
                            let p = c.as_vec3() * h;
                            let phi = this.sample_cell(c);
                            let (d, q) = dist_to_polyline(p, path);
                            let w = if d < radius_mm {
                                smoothstep(1.0 - d / radius_mm)
                            } else {
                                0.0
                            };
                            if w <= 0.0 {
                                out.vals[idx] = phi;
                                continue;
                            }
                            out.vals[idx] = match kind {
                                StrokeKind::Inflate => phi - amount_mm * w,
                                StrokeKind::Crease => phi + amount_mm * w * w,
                                StrokeKind::Pinch => {
                                    let a = (amount_mm / radius_mm).clamp(0.0, 1.0) * w;
                                    let src = p + (p - q) * a;
                                    this.sample(src)
                                }
                                StrokeKind::Flatten => {
                                    let n = this.normal_at(q).unwrap_or(Vec3::Y);
                                    let plane = (p - q).dot(n);
                                    let t = (amount_mm / radius_mm).clamp(0.0, 1.0) * w;
                                    phi + (plane - phi) * t
                                }
                            };
                        }
                    }
                }
                out
            })
            .collect();
        self.carry_labels(&mut results);
        let (cells, blocks, changed) = self.commit_values(results);
        self.redistance_changed(&changed);
        Ok(EditStats {
            cells_changed: cells,
            locked_skipped: 0,
            roi_blocks: keys.len(),
            changed_blocks: blocks,
        })
    }

    /// Pulls geometry near `from` towards `to`: `phi'(p) = phi(p - delta(p))`.
    /// Soft lock: locked cells are kept unchanged and counted in `locked_skipped`.
    pub fn grab(
        &mut self,
        sel: &Selector,
        from: Vec3,
        to: Vec3,
        falloff_mm: f32,
    ) -> Result<EditStats, SdfError> {
        let delta = to - from;
        let margin = delta.length() + falloff_mm.max(0.0) + self.band_mm() + 2.0 * self.h;
        let mut keys = self.selector_blocks(sel, margin);
        // Include the sphere of influence of the grab as well.
        let grab_sel = Selector::Sphere {
            center: from,
            radius: falloff_mm.max(0.0),
        };
        let grab_keys =
            self.selector_blocks(&grab_sel, delta.length() + self.band_mm() + 2.0 * self.h);
        let mut set: std::collections::BTreeSet<BlockKey> = keys.into_iter().collect();
        for k in grab_keys {
            set.insert(k);
        }
        keys = set.into_iter().collect();
        let ctx = SelCtx::new(self, sel, 0.0, margin);
        let this: &Grid = self;
        let h = self.h;
        let f = falloff_mm.max(1e-6);
        let mut results: Vec<BlockOut> = keys
            .par_iter()
            .map(|&key| {
                let origin = key.origin_cell();
                let old_region = this.solid_region.get(&key).copied().unwrap_or(0);
                let mut out = BlockOut::new(key, old_region);
                for lz in 0..BS {
                    for ly in 0..BS {
                        for lx in 0..BS {
                            let c = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                            let idx = local_index(lx, ly, lz);
                            let p = c.as_vec3() * h;
                            let phi = this.sample_cell(c);
                            let w_sel = ctx.weight(this, c);
                            let d = (p - from).length();
                            let w_grab = if d < f { smoothstep(1.0 - d / f) } else { 0.0 };
                            let w = w_sel * w_grab;
                            if w <= 0.0 || this.is_locked_at(c) {
                                out.vals[idx] = phi;
                                continue;
                            }
                            let src = p - delta * w;
                            out.vals[idx] = this.sample(src);
                        }
                    }
                }
                out
            })
            .collect();
        self.carry_labels(&mut results);
        // Locked cells skipped in the weighted area (deterministic count).
        let locked_skipped: u64 = keys
            .par_iter()
            .map(|&key| {
                let origin = key.origin_cell();
                let mut n = 0u64;
                for lz in 0..BS {
                    for ly in 0..BS {
                        for lx in 0..BS {
                            let c = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                            let p = c.as_vec3() * h;
                            let d = (p - from).length();
                            if d < f && ctx.weight(this, c) > 0.0 && this.is_locked_at(c) {
                                n += 1;
                            }
                        }
                    }
                }
                n
            })
            .sum();
        let (cells, blocks, changed) = self.commit_values(results);
        self.redistance_changed(&changed);
        Ok(EditStats {
            cells_changed: cells,
            locked_skipped,
            roi_blocks: keys.len(),
            changed_blocks: blocks,
        })
    }

    /// Shared body of the domain-warp edits: `phi'(p) = phi(inv_map(p))`
    /// blended by the selector weight. Soft lock.
    fn warp_field(
        &mut self,
        sel: &Selector,
        falloff_mm: f32,
        margin: f32,
        keys: Vec<BlockKey>,
        inv_map: impl Fn(Vec3) -> Vec3 + Sync,
    ) -> Result<EditStats, SdfError> {
        if keys.is_empty() {
            return Ok(EditStats::default());
        }
        let ctx = SelCtx::new(self, sel, falloff_mm, margin);
        let this: &Grid = self;
        let h = self.h;
        let mut results: Vec<BlockOut> = keys
            .par_iter()
            .map(|&key| {
                let origin = key.origin_cell();
                let old_region = this.solid_region.get(&key).copied().unwrap_or(0);
                let mut out = BlockOut::new(key, old_region);
                for lz in 0..BS {
                    for ly in 0..BS {
                        for lx in 0..BS {
                            let c = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                            let idx = local_index(lx, ly, lz);
                            let p = c.as_vec3() * h;
                            let phi = this.sample_cell(c);
                            let w = ctx.weight(this, c);
                            if w <= 0.0 || this.is_locked_at(c) {
                                out.vals[idx] = phi;
                                continue;
                            }
                            let src = inv_map(p);
                            let src2 = p + (src - p) * w;
                            out.vals[idx] = this.sample(src2);
                        }
                    }
                }
                out
            })
            .collect();
        self.carry_labels(&mut results);
        let locked_skipped = self.count_locked(&keys, &ctx);
        let (cells, blocks, changed) = self.commit_values(results);
        self.redistance_changed(&changed);
        Ok(EditStats {
            cells_changed: cells,
            locked_skipped,
            roi_blocks: keys.len(),
            changed_blocks: blocks,
        })
    }

    /// Output blocks of an affine warp. The geometry inside the selector
    /// moves to its forward image and the geometry outside stays put, so only
    /// three groups of blocks can change:
    /// - old band blocks touched by the selector (the old surface is cleared
    ///   or moved),
    /// - blocks around the warped images of those band blocks (the new
    ///   surface can only appear there),
    /// - old solid blocks within the maximum surface displacement of the old
    ///   surface (cells that were buried deeper than the displacement stay
    ///   saturated `-band`).
    ///
    /// With a falloff the two fields blend over the falloff zone, so the
    /// conservative bounding box of the selector and its forward image is
    /// used instead. `None` for `Selector::Region`, whose block set is not a
    /// box: the caller keeps the source-expanded ROI.
    fn warp_roi_blocks(
        &self,
        sel: &Selector,
        falloff_mm: f32,
        fwd: &(impl Fn(Vec3) -> Vec3 + Sync),
    ) -> Option<Vec<BlockKey>> {
        let sel_box = match sel {
            Selector::All => self.bounds_mm()?,
            Selector::Aabb { min, max } => crate::Aabb::new(*min, *max),
            Selector::Sphere { center, radius } => {
                crate::Aabb::from_center_half(*center, Vec3::splat(*radius))
            }
            Selector::Region { .. } => return None,
            Selector::Brush { points, radius } => match Selector::brush_aabb(points, *radius) {
                Some(aabb) => aabb,
                None => return Some(Vec::new()),
            },
        };
        let mut lo = sel_box.min;
        let mut hi = sel_box.max;
        for i in 0..8 {
            let corner = Vec3::new(
                if i & 1 == 0 {
                    sel_box.min.x
                } else {
                    sel_box.max.x
                },
                if i & 2 == 0 {
                    sel_box.min.y
                } else {
                    sel_box.max.y
                },
                if i & 4 == 0 {
                    sel_box.min.z
                } else {
                    sel_box.max.z
                },
            );
            let q = fwd(corner);
            lo = lo.min(q);
            hi = hi.max(q);
        }
        let pad = self.band_mm() + falloff_mm + 3.0 * self.h;
        if falloff_mm > 0.0 {
            let (kmin, kmax) = block_range_for_aabb(crate::Aabb::new(lo, hi).expand(pad), self.h);
            return Some(keys_in_range(kmin, kmax));
        }
        let bs = BS as f32 * self.h;
        let aabb = crate::Aabb::new(lo, hi).expand(pad + self.h);
        let inside = |key: BlockKey| -> bool {
            let o = key.origin_cell().as_vec3() * self.h;
            let f = o + Vec3::splat(bs);
            o.x <= aabb.max.x
                && f.x >= aabb.min.x
                && o.y <= aabb.max.y
                && f.y >= aabb.min.y
                && o.z <= aabb.max.z
                && f.z >= aabb.min.z
        };
        let band_keys: Vec<BlockKey> = self.blocks.keys().copied().filter(|k| inside(*k)).collect();
        if band_keys.is_empty() {
            return Some(Vec::new());
        }
        let mut warp_set = std::collections::BTreeSet::new();
        let mut disp = 0.0f32;
        for &key in &band_keys {
            warp_set.insert(key);
            let o = key.origin_cell().as_vec3() * self.h;
            let (mut flo, mut fhi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
            for i in 0..8 {
                let c = o + Vec3::new(
                    ((i & 1) as f32) * bs,
                    (((i >> 1) & 1) as f32) * bs,
                    (((i >> 2) & 1) as f32) * bs,
                );
                let q = fwd(c);
                disp = disp.max((q - c).length());
                flo = flo.min(q);
                fhi = fhi.max(q);
            }
            let (a, b) = block_range_for_aabb(crate::Aabb::new(flo, fhi).expand(pad), self.h);
            for z in a.z..=b.z {
                for y in a.y..=b.y {
                    for x in a.x..=b.x {
                        warp_set.insert(BlockKey::new(x, y, z));
                    }
                }
            }
        }
        let n = (disp / bs).ceil() as i32 + (pad / bs).ceil() as i32 + 1;
        let mut near = std::collections::BTreeSet::new();
        for &key in &band_keys {
            for dz in -n..=n {
                for dy in -n..=n {
                    for dx in -n..=n {
                        near.insert(BlockKey::new(key.x + dx, key.y + dy, key.z + dz));
                    }
                }
            }
        }
        for key in self.solid.iter_set() {
            if near.contains(&key) && inside(key) {
                warp_set.insert(key);
            }
        }
        Some(warp_set.into_iter().collect())
    }

    /// Axis-wise extents of the selector blocks around `pivot`.
    fn selector_extent(&self, sel: &Selector, pivot: Vec3) -> Vec3 {
        let sel_blocks = self.selector_blocks(sel, 0.0);
        let mut r = Vec3::ZERO;
        let bs = BS as f32 * self.h;
        for &k in &sel_blocks {
            let o = k.origin_cell().as_vec3() * self.h;
            let far = o + Vec3::splat(bs);
            for cx in [o.x, far.x] {
                for cy in [o.y, far.y] {
                    for cz in [o.z, far.z] {
                        let q = (Vec3::new(cx, cy, cz) - pivot).abs();
                        r = r.max(q);
                    }
                }
            }
        }
        r
    }

    /// Affine warp of the geometry inside the selector around `pivot`:
    /// rotate (degrees), uniform scale, then translate. Soft lock.
    pub fn warp(
        &mut self,
        sel: &Selector,
        pivot: Vec3,
        translate_mm: Vec3,
        rotate_deg: Vec3,
        scale: f32,
        falloff_mm: f32,
    ) -> Result<EditStats, SdfError> {
        let rot = Quat::from_euler(
            glam::EulerRot::XYZ,
            rotate_deg.x.to_radians(),
            rotate_deg.y.to_radians(),
            rotate_deg.z.to_radians(),
        );
        let scale = if scale.abs() < 1e-3 { 1.0 } else { scale };
        let ext = self.selector_extent(sel, pivot);
        let max_r = ext.length();
        // The inverse transform moves a point at distance `r` from the pivot by
        // at most `r * |1/s - 1| + (r/s) * chord(angle) + |t|/s`, where `chord`
        // is the chord length for a unit radius. The weight only shrinks it.
        let inv_scale = 1.0 / scale;
        let m = glam::Mat3::from_quat(rot);
        let cos_angle = (((m.x_axis.x + m.y_axis.y + m.z_axis.z) - 1.0) * 0.5).clamp(-1.0, 1.0);
        let chord: f32 = (2.0 - 2.0 * cos_angle).max(0.0).sqrt();
        let margin = translate_mm.length() * inv_scale
            + max_r * ((inv_scale - 1.0).abs() + chord * inv_scale)
            + falloff_mm
            + self.band_mm()
            + 2.0 * self.h;
        let rot_inv = rot.inverse();
        let fwd = move |p: Vec3| rot * ((p - pivot) * scale) + pivot + translate_mm;
        let keys = match self.warp_roi_blocks(sel, falloff_mm, &fwd) {
            Some(keys) => keys,
            None => self.selector_blocks(sel, margin),
        };
        self.warp_field(sel, falloff_mm, margin, keys, move |p| {
            rot_inv * ((p - translate_mm) - pivot) / scale + pivot
        })
    }

    /// Anisotropic scale about `pivot` followed by a translation, applied to
    /// the geometry inside the selector. `scale` is per-axis and positive.
    /// Soft lock. Used by the reference fit (global morphs).
    pub fn warp_aniso(
        &mut self,
        sel: &Selector,
        pivot: Vec3,
        translate_mm: Vec3,
        scale: Vec3,
        falloff_mm: f32,
    ) -> Result<EditStats, SdfError> {
        let s = Vec3::new(
            if scale.x.abs() < 1e-3 { 1.0 } else { scale.x },
            if scale.y.abs() < 1e-3 { 1.0 } else { scale.y },
            if scale.z.abs() < 1e-3 { 1.0 } else { scale.z },
        );
        let inv = Vec3::new(1.0 / s.x, 1.0 / s.y, 1.0 / s.z);
        let ext = self.selector_extent(sel, pivot);
        let margin = (ext.x * (inv.x - 1.0).abs()
            + ext.y * (inv.y - 1.0).abs()
            + ext.z * (inv.z - 1.0).abs())
            + translate_mm.x.abs() * inv.x
            + translate_mm.y.abs() * inv.y
            + translate_mm.z.abs() * inv.z
            + falloff_mm
            + self.band_mm()
            + 2.0 * self.h;
        let fwd = move |p: Vec3| pivot + (p - pivot) * s + translate_mm;
        let keys = match self.warp_roi_blocks(sel, falloff_mm, &fwd) {
            Some(keys) => keys,
            None => self.selector_blocks(sel, margin),
        };
        self.warp_field(sel, falloff_mm, margin, keys, move |p| {
            pivot + (p - translate_mm - pivot) * inv
        })
    }

    /// Bend / twist / taper deformation around `axis` (unit vector or any vector).
    /// `amount` meanings: twist — radians per mm; taper — relative scale per mm;
    /// bend — radians per mm. Soft lock.
    pub fn deform(
        &mut self,
        kind: DeformKind,
        sel: &Selector,
        axis: Vec3,
        amount: f32,
        falloff_mm: f32,
    ) -> Result<EditStats, SdfError> {
        let a = axis.normalize_or_zero();
        if a == Vec3::ZERO {
            return Ok(EditStats::default());
        }
        let margin = self.band_mm() + falloff_mm + 40.0 * self.h;
        let keys = self.selector_blocks(sel, margin);
        if keys.is_empty() {
            return Ok(EditStats::default());
        }
        let ctx = SelCtx::new(self, sel, falloff_mm, margin);
        let this: &Grid = self;
        let h = self.h;
        // Orthonormal frame around the axis.
        let e1 = if a.x.abs() < 0.9 {
            a.cross(Vec3::X).normalize()
        } else {
            a.cross(Vec3::Y).normalize()
        };
        let e2 = a.cross(e1);
        let mut results: Vec<BlockOut> = keys
            .par_iter()
            .map(|&key| {
                let origin = key.origin_cell();
                let old_region = this.solid_region.get(&key).copied().unwrap_or(0);
                let mut out = BlockOut::new(key, old_region);
                for lz in 0..BS {
                    for ly in 0..BS {
                        for lx in 0..BS {
                            let c = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                            let idx = local_index(lx, ly, lz);
                            let p = c.as_vec3() * h;
                            let phi = this.sample_cell(c);
                            let w = ctx.weight(this, c);
                            if w <= 0.0 || this.is_locked_at(c) {
                                out.vals[idx] = phi;
                                continue;
                            }
                            let u = p.dot(a);
                            let v = p.dot(e1);
                            let ww = p.dot(e2);
                            let src = match kind {
                                DeformKind::Twist => {
                                    let ang = -amount * u;
                                    let (s, co) = ang.sin_cos();
                                    let v2 = v * co - ww * s;
                                    let w2 = v * s + ww * co;
                                    a * u + e1 * v2 + e2 * w2
                                }
                                DeformKind::Taper => {
                                    let f = (1.0 + amount * u).max(0.05);
                                    a * u + (e1 * v + e2 * ww) / f
                                }
                                DeformKind::Bend => {
                                    let k = amount;
                                    if k.abs() < 1e-7 {
                                        p
                                    } else {
                                        // Inverse of the bend (u, v) -> ((cc - v) sin(k u), cc - (cc - v) cos(k u)).
                                        let cc = 1.0 / k;
                                        let theta = u.atan2(cc - v);
                                        let us = theta / k;
                                        let vs = cc - (u * u + (cc - v) * (cc - v)).sqrt();
                                        a * us + e1 * vs + e2 * ww
                                    }
                                }
                            };
                            let src2 = p + (src - p) * w;
                            out.vals[idx] = this.sample(src2);
                        }
                    }
                }
                out
            })
            .collect();
        self.carry_labels(&mut results);
        let locked_skipped = self.count_locked(&keys, &ctx);
        let (cells, blocks, changed) = self.commit_values(results);
        self.redistance_changed(&changed);
        Ok(EditStats {
            cells_changed: cells,
            locked_skipped,
            roi_blocks: keys.len(),
            changed_blocks: blocks,
        })
    }
}
