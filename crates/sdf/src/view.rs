//! Fast read-only sampling view over a [`Grid`].
//!
//! [`Grid`] stores its blocks in a persistent hash map (`im::HashMap`) so that
//! revisions share blocks cheaply. Algorithms that read the field millions of
//! times (meshing, mass properties, symmetry) pay a high price per lookup
//! there. [`GridView`] copies the block pointers once into a plain hash table
//! with a small integer hasher; every sample after that is a few nanoseconds.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use glam::{IVec3, Vec3};

use crate::block::{
    BS, BandBlock, BitGrid, BlockKey, cell_to_block, decode_code, local_coords, local_index,
};
use crate::grid::Grid;

/// Small non-cryptographic hasher for integer keys (FxHash-style).
#[derive(Default, Clone, Copy)]
pub struct KeyHasher(u64);

const K: u64 = 0x51_7c_c1_b7_27_22_0a_95;

impl KeyHasher {
    #[inline]
    fn mix(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(K);
    }
}

impl Hasher for KeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        // Final avalanche so the low bits (bucket index) mix the high bits.
        let mut x = self.0;
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^ (x >> 33)
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.mix(b as u64);
        }
    }
    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.mix(i as u64);
    }
    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.mix(i as u64);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(i as u64);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }
    #[inline]
    fn write_i32(&mut self, i: i32) {
        self.mix(i as u32 as u64);
    }
    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.mix(i as u64);
    }
}

/// [`HashMap`] with [`KeyHasher`] for integer / block keys.
pub type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<KeyHasher>>;

/// Read-only view of a grid tuned for repeated sampling.
///
/// Semantics are identical to [`Grid::sample_cell`], [`Grid::sample`] and
/// [`Grid::gradient`]: values outside the stored band decode to `±band_mm`.
pub struct GridView<'a> {
    h: f32,
    band_cells: f32,
    band_mm: f32,
    blocks: FastMap<BlockKey, &'a BandBlock>,
    solid: &'a BitGrid,
    grid: &'a Grid,
}

impl<'a> GridView<'a> {
    /// Builds the view. Cost: O(number of band blocks).
    pub fn new(grid: &'a Grid) -> Self {
        let mut blocks: FastMap<BlockKey, &'a BandBlock> =
            FastMap::with_capacity_and_hasher(grid.blocks.len(), Default::default());
        for (k, v) in grid.blocks.iter() {
            blocks.insert(*k, v.as_ref());
        }
        Self {
            h: grid.h,
            band_cells: grid.band_cells,
            band_mm: grid.band_mm(),
            blocks,
            solid: &grid.solid,
            grid,
        }
    }

    #[inline]
    pub fn h(&self) -> f32 {
        self.h
    }

    #[inline]
    pub fn band_mm(&self) -> f32 {
        self.band_mm
    }

    /// Signed distance at a lattice point (in cells), in millimetres.
    #[inline]
    pub fn sample_cell(&self, c: IVec3) -> f32 {
        let key = cell_to_block(c);
        if let Some(block) = self.blocks.get(&key) {
            let [lx, ly, lz] = local_coords(c);
            let code = block.phi[local_index(lx, ly, lz)];
            return decode_code(code, self.band_cells) * self.h;
        }
        if self.solid.get(key) {
            -self.band_mm
        } else {
            self.band_mm
        }
    }

    /// Trilinearly interpolated signed distance at a world point (mm).
    #[inline]
    pub fn sample(&self, p: Vec3) -> f32 {
        let q = p / self.h;
        let i = q.floor();
        let f = q - i;
        let (x0, y0, z0) = (i.x as i32, i.y as i32, i.z as i32);
        let c = |dx: i32, dy: i32, dz: i32| self.sample_cell(IVec3::new(x0 + dx, y0 + dy, z0 + dz));
        let c00 = c(0, 0, 0) * (1.0 - f.x) + c(1, 0, 0) * f.x;
        let c10 = c(0, 1, 0) * (1.0 - f.x) + c(1, 1, 0) * f.x;
        let c01 = c(0, 0, 1) * (1.0 - f.x) + c(1, 0, 1) * f.x;
        let c11 = c(0, 1, 1) * (1.0 - f.x) + c(1, 1, 1) * f.x;
        let c0 = c00 * (1.0 - f.y) + c10 * f.y;
        let c1 = c01 * (1.0 - f.y) + c11 * f.y;
        c0 * (1.0 - f.z) + c1 * f.z
    }

    /// Central-difference gradient of the sampled field (dimensionless).
    #[inline]
    pub fn gradient(&self, p: Vec3) -> Vec3 {
        let e = self.h;
        let inv = 0.5 / e;
        let gx = self.sample(p + Vec3::X * e) - self.sample(p - Vec3::X * e);
        let gy = self.sample(p + Vec3::Y * e) - self.sample(p - Vec3::Y * e);
        let gz = self.sample(p + Vec3::Z * e) - self.sample(p - Vec3::Z * e);
        Vec3::new(gx, gy, gz) * inv
    }

    /// Fraction of the cell occupied by the solid (`0..=1`), evaluated at the
    /// cell centre: `clamp(0.5 - phi(center) / h, 0, 1)`.
    #[inline]
    pub fn cell_occupancy(&self, c: IVec3) -> f32 {
        let center = (c.as_vec3() + Vec3::splat(0.5)) * self.h;
        (0.5 - self.sample(center) / self.h).clamp(0.0, 1.0)
    }

    /// True if the block `key` is a solid block (inside, beyond the band).
    #[inline]
    pub fn is_solid_block(&self, key: BlockKey) -> bool {
        self.solid.get(key)
    }

    /// True if the block `key` is a stored band block.
    #[inline]
    pub fn is_band_block(&self, key: BlockKey) -> bool {
        self.blocks.contains_key(&key)
    }

    /// Region label of a lattice point (0 for empty space / unlabelled).
    #[inline]
    pub fn label_at(&self, grid: &Grid, c: IVec3) -> u16 {
        let key = cell_to_block(c);
        if let Some(block) = self.blocks.get(&key) {
            if let Some(labels) = &block.labels {
                let [lx, ly, lz] = local_coords(c);
                return labels[local_index(lx, ly, lz)];
            }
            return 0;
        }
        if self.solid.get(key) {
            return grid.solid_region.get(&key).copied().unwrap_or(0);
        }
        0
    }
}

/// Number of cells along a block edge (re-exported for callers iterating blocks).
pub const BLOCK_EDGE: usize = BS;

/// A 3×3×3 neighbourhood of blocks around a centre block, for tight loops
/// that only touch cells within one block of their own block (cube sampling
/// and vertex placement in Dual Contouring).
///
/// Sampling needs no hashing and no division: the block offset is found with
/// two comparisons per axis.
pub struct LocalChunk<'a> {
    origin: IVec3,
    blocks: [[[Option<&'a BandBlock>; 3]; 3]; 3],
    solid: [[[bool; 3]; 3]; 3],
    solid_labels: [[[u16; 3]; 3]; 3],
    h: f32,
    factor: f32,
    band_mm: f32,
}

impl<'a> LocalChunk<'a> {
    #[inline]
    fn split(d: i32) -> (usize, usize) {
        let bs = BS as i32;
        if d < 0 {
            (0, (d + bs) as usize)
        } else if d < bs {
            (1, d as usize)
        } else {
            (2, (d - bs) as usize)
        }
    }

    #[inline]
    pub fn origin(&self) -> IVec3 {
        self.origin
    }

    #[inline]
    pub fn h(&self) -> f32 {
        self.h
    }

    /// Signed distance at a lattice point in or next to the centre block
    /// (cells `origin - 16 ..= origin + 31`). Outside that range the result is
    /// unspecified (it clamps into the outer shell of the 3×3×3 window).
    #[inline]
    pub fn sample_cell(&self, c: IVec3) -> f32 {
        let d = c - self.origin;
        let (ix, lx) = Self::split(d.x);
        let (iy, ly) = Self::split(d.y);
        let (iz, lz) = Self::split(d.z);
        match self.blocks[ix][iy][iz] {
            Some(block) => {
                let code = block.phi[local_index(lx, ly, lz)];
                code as f32 * self.factor
            }
            None => {
                if self.solid[ix][iy][iz] {
                    -self.band_mm
                } else {
                    self.band_mm
                }
            }
        }
    }

    /// Trilinearly interpolated signed distance at a world point (mm).
    #[inline]
    pub fn sample(&self, p: Vec3) -> f32 {
        let q = p / self.h;
        let i = q.floor();
        let f = q - i;
        let (x0, y0, z0) = (i.x as i32, i.y as i32, i.z as i32);
        let c = |dx: i32, dy: i32, dz: i32| self.sample_cell(IVec3::new(x0 + dx, y0 + dy, z0 + dz));
        let c00 = c(0, 0, 0) * (1.0 - f.x) + c(1, 0, 0) * f.x;
        let c10 = c(0, 1, 0) * (1.0 - f.x) + c(1, 1, 0) * f.x;
        let c01 = c(0, 0, 1) * (1.0 - f.x) + c(1, 0, 1) * f.x;
        let c11 = c(0, 1, 1) * (1.0 - f.x) + c(1, 1, 1) * f.x;
        let c0 = c00 * (1.0 - f.y) + c10 * f.y;
        let c1 = c01 * (1.0 - f.y) + c11 * f.y;
        c0 * (1.0 - f.z) + c1 * f.z
    }

    /// Central-difference gradient of the sampled field (dimensionless).
    #[inline]
    pub fn gradient(&self, p: Vec3) -> Vec3 {
        let e = self.h;
        let inv = 0.5 / e;
        let gx = self.sample(p + Vec3::X * e) - self.sample(p - Vec3::X * e);
        let gy = self.sample(p + Vec3::Y * e) - self.sample(p - Vec3::Y * e);
        let gz = self.sample(p + Vec3::Z * e) - self.sample(p - Vec3::Z * e);
        Vec3::new(gx, gy, gz) * inv
    }

    /// Volume fraction of a cell of the centre block, evaluated at the cell
    /// centre (which sits at the midpoint of the 8 corners `c + {0,1}³`):
    /// `clamp(0.5 - phi(center) / h, 0, 1)`.
    ///
    /// Matches [`GridView::cell_occupancy`] cell for cell, without hashing.
    #[inline]
    pub fn cell_occupancy(&self, c: IVec3) -> f32 {
        let q = |dx: i32, dy: i32, dz: i32| self.sample_cell(c + IVec3::new(dx, dy, dz));
        let s = q(0, 0, 0)
            + q(1, 0, 0)
            + q(0, 1, 0)
            + q(1, 1, 0)
            + q(0, 0, 1)
            + q(1, 0, 1)
            + q(0, 1, 1)
            + q(1, 1, 1);
        (0.5 - 0.125 * s / self.h).clamp(0.0, 1.0)
    }

    /// Region label of a lattice point (0 for empty space / unlabelled).
    #[inline]
    pub fn label_at(&self, c: IVec3) -> u16 {
        let d = c - self.origin;
        let (ix, lx) = Self::split(d.x);
        let (iy, ly) = Self::split(d.y);
        let (iz, lz) = Self::split(d.z);
        match self.blocks[ix][iy][iz] {
            Some(block) => match &block.labels {
                Some(labels) => labels[local_index(lx, ly, lz)],
                None => 0,
            },
            None => self.solid_labels[ix][iy][iz],
        }
    }
}

impl<'a> GridView<'a> {
    /// Builds the 3×3×3 neighbourhood around the block `center`.
    pub fn chunk(&self, center: BlockKey) -> LocalChunk<'a> {
        let mut blocks: [[[Option<&'a BandBlock>; 3]; 3]; 3] = [[[None; 3]; 3]; 3];
        let mut solid = [[[false; 3]; 3]; 3];
        let mut solid_labels = [[[0u16; 3]; 3]; 3];
        for (ix, dx) in [-1i32, 0, 1].into_iter().enumerate() {
            for (iy, dy) in [-1i32, 0, 1].into_iter().enumerate() {
                for (iz, dz) in [-1i32, 0, 1].into_iter().enumerate() {
                    let key = BlockKey::new(center.x + dx, center.y + dy, center.z + dz);
                    blocks[ix][iy][iz] = self.blocks.get(&key).copied();
                    solid[ix][iy][iz] = self.solid.get(key);
                    solid_labels[ix][iy][iz] =
                        self.grid.solid_region.get(&key).copied().unwrap_or(0);
                }
            }
        }
        LocalChunk {
            origin: center.origin_cell(),
            blocks,
            solid,
            solid_labels,
            h: self.h,
            factor: self.band_cells * self.h / crate::block::CODE_MAX as f32,
            band_mm: self.band_mm,
        }
    }
}
