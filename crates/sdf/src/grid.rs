//! The sparse narrow-band SDF grid.

use std::sync::Arc;

use glam::{IVec3, Vec3};

use crate::block::{
    BS, BS3, BandBlock, BitGrid, BlockKey, CODE_MAX, cell_to_block, decode_code, encode_phi,
    local_coords, local_index,
};
use crate::primitive::{Aabb, Primitive};
use crate::region::{Region, RegionStyle, default_regions};

/// Result of adding a primitive to the grid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RasterStats {
    pub band_blocks: usize,
    pub solid_blocks: usize,
    pub changed_blocks: usize,
    pub cells_evaluated: u64,
    /// Tiny detached inside islands removed after subtract / intersect.
    pub cells_pruned: u64,
}

/// Memory / occupancy summary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GridStats {
    pub band_blocks: usize,
    pub solid_blocks: usize,
    /// Bytes for band blocks (4096 × i16 each, without labels).
    pub band_bytes: usize,
    /// Bytes for the solid bitset.
    pub solid_bytes: usize,
}

/// Sparse narrow-band signed distance field.
///
/// * `phi(p) < 0` inside, `phi(p) > 0` outside, zero on the surface.
/// * Only blocks intersecting the band `|phi| <= band_cells * h` store data.
/// * Everything beyond the band is represented by the `solid` bitset (inside)
///   or by absence (outside); sampling there returns `±band_mm`.
///
/// Cloning a `Grid` is cheap: all heavy fields are behind `Arc` (copy-on-write).
#[derive(Clone)]
pub struct Grid {
    /// Cell size in millimetres.
    pub h: f32,
    /// Band half-width in cells: values are stored for `|phi| <= band_cells * h`.
    pub band_cells: f32,
    /// Band blocks, keyed by block coordinates.
    pub blocks: Arc<im::HashMap<BlockKey, Arc<BandBlock>>>,
    /// Blocks completely inside and farther than the band from the surface.
    pub solid: Arc<BitGrid>,
    /// Region id for each solid block (default 0 = body).
    pub solid_region: Arc<im::HashMap<BlockKey, u16>>,
    /// Region table; index == region id. Region 0 is `body`.
    pub regions: Arc<Vec<Region>>,
    /// Explicit per-region styles (region id → look). Missing entries fall
    /// back to [`RegionStyle::default_for`] on the region name.
    pub styles: Arc<im::HashMap<u16, RegionStyle>>,
}

impl Grid {
    pub fn new(h: f32, band_cells: f32) -> Self {
        assert!(h > 0.0, "h must be positive");
        assert!(band_cells >= 1.0, "band must be at least one cell");
        Self {
            h,
            band_cells,
            blocks: Arc::new(im::HashMap::new()),
            solid: Arc::new(BitGrid::empty()),
            solid_region: Arc::new(im::HashMap::new()),
            regions: Arc::new(default_regions()),
            styles: Arc::new(im::HashMap::new()),
        }
    }

    /// Band half-width in millimetres.
    pub fn band_mm(&self) -> f32 {
        self.band_cells * self.h
    }

    pub fn stats(&self) -> GridStats {
        let band_bytes = self.blocks.len() * BS3 * size_of::<i16>();
        let total = if self.solid.is_empty() {
            0
        } else {
            self.solid.dims()[0] as usize
                * self.solid.dims()[1] as usize
                * self.solid.dims()[2] as usize
        };
        GridStats {
            band_blocks: self.blocks.len(),
            solid_blocks: self.solid.count_ones(),
            band_bytes,
            solid_bytes: total.div_ceil(8),
        }
    }

    /// Signed distance at a lattice point (in cells), in millimetres.
    /// Outside the band it returns a conservative `±band_mm` with the correct sign.
    #[inline]
    pub fn sample_cell(&self, c: IVec3) -> f32 {
        let key = cell_to_block(c);
        if let Some(block) = self.blocks.get(&key) {
            let [lx, ly, lz] = local_coords(c);
            let code = block.phi[local_index(lx, ly, lz)];
            return decode_code(code, self.band_cells) * self.h;
        }
        if self.solid.get(key) {
            -self.band_mm()
        } else {
            self.band_mm()
        }
    }

    /// Region label of a lattice point. 0 = body, 0 for empty space.
    pub fn label_at(&self, c: IVec3) -> u16 {
        let key = cell_to_block(c);
        if let Some(block) = self.blocks.get(&key) {
            if let Some(labels) = &block.labels {
                let [lx, ly, lz] = local_coords(c);
                return labels[local_index(lx, ly, lz)];
            }
            return 0;
        }
        if self.solid.get(key) {
            return self.solid_region.get(&key).copied().unwrap_or(0);
        }
        0
    }

    /// Region id just below a surface point `p` (on the zero level set, with
    /// outward unit normal `n`). Looks at the eight lattice cells around
    /// `p - n * depth_mm` and returns the region of the deepest one: the cell
    /// holding the rounded point itself can lie just outside the surface
    /// (label 0 = body) where the surface crosses the grid diagonally.
    pub fn surface_region(&self, p: Vec3, n: Vec3, depth_mm: f32) -> u16 {
        let q = (p - n * depth_mm) / self.h;
        let base = q.floor().as_ivec3();
        let mut best = base;
        let mut best_phi = f32::INFINITY;
        for dz in 0..=1 {
            for dy in 0..=1 {
                for dx in 0..=1 {
                    let cell = base + IVec3::new(dx, dy, dz);
                    let phi = self.sample_cell(cell);
                    if phi < best_phi {
                        best_phi = phi;
                        best = cell;
                    }
                }
            }
        }
        self.label_at(best)
    }

    /// True if the region `id` or any of its ancestors is locked.
    pub fn region_is_locked(&self, id: u16) -> bool {
        crate::region::region_locked(&self.regions, id)
    }

    /// True if a lattice point belongs to a locked region.
    pub fn is_locked_at(&self, c: IVec3) -> bool {
        self.region_is_locked(self.label_at(c))
    }

    pub fn region_by_name(&self, name: &str) -> Option<&Region> {
        self.regions.iter().find(|r| r.name == name)
    }

    /// Finds a region by name or creates it under `parent`. Returns its id.
    pub fn ensure_region(&mut self, name: &str, parent: Option<u16>) -> u16 {
        if let Some(r) = self.region_by_name(name) {
            return r.id;
        }
        let regions = Arc::make_mut(&mut self.regions);
        let id = regions.len() as u16;
        regions.push(Region {
            id,
            name: name.to_string(),
            parent,
            locked: false,
        });
        id
    }

    /// Explicit style of region `id`, if one was set.
    pub fn style_raw(&self, id: u16) -> Option<RegionStyle> {
        self.styles.get(&id).copied()
    }

    /// Effective style of region `id`: the explicit one or the default for its name.
    pub fn style(&self, id: u16) -> RegionStyle {
        self.style_raw(id).unwrap_or_else(|| {
            let name = self
                .regions
                .get(id as usize)
                .map(|r| r.name.as_str())
                .unwrap_or("");
            RegionStyle::default_for(name)
        })
    }

    /// Sets (`Some`) or resets (`None`) the explicit style of region `id`.
    pub fn set_style(&mut self, id: u16, style: Option<RegionStyle>) {
        let styles = Arc::make_mut(&mut self.styles);
        match style {
            Some(s) => {
                styles.insert(id, s);
            }
            None => {
                styles.remove(&id);
            }
        }
    }

    /// Trilinearly interpolated signed distance at a world point (mm).
    pub fn sample(&self, p: Vec3) -> f32 {
        let q = p / self.h;
        let i = q.floor();
        let f = q - i;
        let x0 = i.x as i32;
        let y0 = i.y as i32;
        let z0 = i.z as i32;
        let c = |dx: i32, dy: i32, dz: i32| self.sample_cell(IVec3::new(x0 + dx, y0 + dy, z0 + dz));
        let c00 = c(0, 0, 0) * (1.0 - f.x) + c(1, 0, 0) * f.x;
        let c10 = c(0, 1, 0) * (1.0 - f.x) + c(1, 1, 0) * f.x;
        let c01 = c(0, 0, 1) * (1.0 - f.x) + c(1, 0, 1) * f.x;
        let c11 = c(0, 1, 1) * (1.0 - f.x) + c(1, 1, 1) * f.x;
        let c0 = c00 * (1.0 - f.y) + c10 * f.y;
        let c1 = c01 * (1.0 - f.y) + c11 * f.y;
        c0 * (1.0 - f.z) + c1 * f.z
    }

    /// Central-difference gradient of the sampled field (dimensionless: mm/mm).
    pub fn gradient(&self, p: Vec3) -> Vec3 {
        let e = self.h;
        let inv = 0.5 / e;
        let gx = self.sample(p + Vec3::X * e) - self.sample(p - Vec3::X * e);
        let gy = self.sample(p + Vec3::Y * e) - self.sample(p - Vec3::Y * e);
        let gz = self.sample(p + Vec3::Z * e) - self.sample(p - Vec3::Z * e);
        Vec3::new(gx, gy, gz) * inv
    }

    /// Unit outward normal at `p`, if the gradient is non-degenerate.
    pub fn normal_at(&self, p: Vec3) -> Option<Vec3> {
        let g = self.gradient(p);
        let len = g.length();
        if len > 1e-8 { Some(g / len) } else { None }
    }

    // ---- low-level mutation helpers (used by CSG / edits / redistance) ----

    pub fn blocks_mut(&mut self) -> &mut im::HashMap<BlockKey, Arc<BandBlock>> {
        Arc::make_mut(&mut self.blocks)
    }

    pub fn solid_mut(&mut self) -> &mut BitGrid {
        Arc::make_mut(&mut self.solid)
    }

    pub fn solid_region_mut(&mut self) -> &mut im::HashMap<BlockKey, u16> {
        Arc::make_mut(&mut self.solid_region)
    }

    /// Replaces a block with a band block.
    pub fn set_band(&mut self, key: BlockKey, block: BandBlock) {
        self.blocks_mut().insert(key, Arc::new(block));
        self.solid_mut().clear(key);
        self.solid_region_mut().remove(&key);
    }

    /// Marks a block as completely solid (inside, beyond the band).
    pub fn set_solid(&mut self, key: BlockKey, region: u16) {
        self.blocks_mut().remove(&key);
        self.solid_mut().set(key);
        if region != 0 {
            self.solid_region_mut().insert(key, region);
        } else {
            self.solid_region_mut().remove(&key);
        }
    }

    /// Marks a block as empty (outside, beyond the band).
    pub fn set_empty(&mut self, key: BlockKey) {
        self.blocks_mut().remove(&key);
        self.solid_mut().clear(key);
        self.solid_region_mut().remove(&key);
    }

    /// All occupied blocks (band ∪ solid), sorted deterministically.
    pub fn occupied_keys(&self) -> Vec<BlockKey> {
        let mut keys: Vec<BlockKey> = self.blocks.keys().copied().collect();
        for k in self.solid.iter_set() {
            if !self.blocks.contains_key(&k) {
                keys.push(k);
            }
        }
        keys.sort_unstable();
        keys
    }

    /// Conservative bounding box of all occupied blocks (mm, block-aligned).
    pub fn bounds_mm(&self) -> Option<Aabb> {
        let keys: Vec<BlockKey> = self.occupied_keys();
        if keys.is_empty() {
            return None;
        }
        let mut min = [i32::MAX; 3];
        let mut max = [i32::MIN; 3];
        for k in keys {
            min[0] = min[0].min(k.x);
            min[1] = min[1].min(k.y);
            min[2] = min[2].min(k.z);
            max[0] = max[0].max(k.x);
            max[1] = max[1].max(k.y);
            max[2] = max[2].max(k.z);
        }
        let bs = BS as f32 * self.h;
        let lo = Vec3::new(min[0] as f32 * bs, min[1] as f32 * bs, min[2] as f32 * bs);
        let hi = Vec3::new(
            (max[0] + 1) as f32 * bs,
            (max[1] + 1) as f32 * bs,
            (max[2] + 1) as f32 * bs,
        );
        Some(Aabb::new(lo, hi))
    }

    /// Grows the solid bitset so that it covers the inclusive block range.
    pub fn ensure_bounds(&mut self, kmin: BlockKey, kmax: BlockKey) {
        self.solid_mut()
            .ensure_block_range([kmin.x, kmin.y, kmin.z], [kmax.x, kmax.y, kmax.z]);
    }

    /// Builds a band / solid / empty block from raw lattice values (mm).
    /// `labels`, if given, is applied for band blocks and for solid blocks the
    /// majority label is used.
    pub fn classify_block(
        &mut self,
        key: BlockKey,
        vals_mm: &[f32; BS3],
        labels: Option<&[u16; BS3]>,
        region_hint: u16,
    ) {
        let band = self.band_cells;
        let h = self.h;
        let mut out: Box<[i16; BS3]> = Box::new([0; BS3]);
        let mut all_pos = true;
        let mut all_neg = true;
        for i in 0..BS3 {
            let code = encode_phi(vals_mm[i] / h, band);
            out[i] = code;
            if code != CODE_MAX {
                all_pos = false;
            }
            if code != -CODE_MAX {
                all_neg = false;
            }
        }
        if all_pos {
            self.set_empty(key);
        } else if all_neg {
            let region = labels
                .map(|l| {
                    let mut counts = std::collections::HashMap::new();
                    for &x in l.iter() {
                        *counts.entry(x).or_insert(0usize) += 1;
                    }
                    counts
                        .into_iter()
                        .max_by_key(|&(id, c)| (c, std::cmp::Reverse(id)))
                        .map(|(id, _)| id)
                        .unwrap_or(region_hint)
                })
                .unwrap_or(region_hint);
            self.set_solid(key, region);
        } else {
            let labels = labels.map(|l| Box::new(*l));
            self.set_band(key, BandBlock { phi: out, labels });
        }
    }

    /// Union with an analytic primitive. Returns statistics about touched blocks.
    pub fn add_primitive(&mut self, prim: &Primitive) -> RasterStats {
        self.combine_primitive(prim, crate::csg::Combine::Union, 0.0, 0)
    }
}

/// Expands a block set by `n` blocks in every direction (deduplicated, sorted).
pub fn expand_keys(keys: &[BlockKey], n: i32) -> Vec<BlockKey> {
    if n <= 0 || keys.is_empty() {
        let mut v = keys.to_vec();
        v.sort_unstable();
        v.dedup();
        return v;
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

/// Inclusive block range covering a world-space AABB.
pub(crate) fn block_range_for_aabb(aabb: Aabb, h: f32) -> (BlockKey, BlockKey) {
    let lo = (aabb.min / h).floor().as_ivec3();
    let hi = (aabb.max / h).ceil().as_ivec3();
    let a = cell_to_block(lo);
    let b = cell_to_block(hi);
    (a, b)
}

/// Deterministic sorted list of all block keys in an inclusive range.
pub(crate) fn keys_in_range(kmin: BlockKey, kmax: BlockKey) -> Vec<BlockKey> {
    let mut keys: Vec<BlockKey> = Vec::new();
    for z in kmin.z..=kmax.z {
        for y in kmin.y..=kmax.y {
            for x in kmin.x..=kmax.x {
                keys.push(BlockKey::new(x, y, z));
            }
        }
    }
    keys.sort_unstable();
    keys
}
