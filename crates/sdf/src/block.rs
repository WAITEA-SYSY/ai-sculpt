//! Blocks, encoding and the solid bitset.

use glam::IVec3;

/// Block edge length in cells (16×16×16 = 4096 cells).
pub const BS: usize = 16;
/// Number of cells in a block.
pub const BS3: usize = BS * BS * BS;
/// Maximum absolute value of an encoded i16 distance.
pub const CODE_MAX: i16 = 32767;

/// Coordinates of a block in block units (one unit = 16 cells).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct BlockKey {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

impl BlockKey {
    pub const fn new(x: i32, y: i32, z: i32) -> Self {
        Self { x, y, z }
    }

    /// Lattice coordinate of the block's minimum corner.
    pub const fn origin_cell(self) -> IVec3 {
        let bs = BS as i32;
        IVec3::new(self.x * bs, self.y * bs, self.z * bs)
    }
}

#[inline]
pub fn cell_to_block(c: IVec3) -> BlockKey {
    let bs = BS as i32;
    BlockKey::new(c.x.div_euclid(bs), c.y.div_euclid(bs), c.z.div_euclid(bs))
}

#[inline]
pub fn local_coords(c: IVec3) -> [usize; 3] {
    let bs = BS as i32;
    [
        c.x.rem_euclid(bs) as usize,
        c.y.rem_euclid(bs) as usize,
        c.z.rem_euclid(bs) as usize,
    ]
}

/// x-major, then y, then z.
#[inline]
pub fn local_index(lx: usize, ly: usize, lz: usize) -> usize {
    lx + ly * BS + lz * BS * BS
}

/// Encode `phi / h` (dimensionless, already in cell units) into an i16.
/// Values outside `[-band, band]` are clamped: +CODE_MAX means "at least band outside",
/// -CODE_MAX means "at least band inside".
#[inline]
pub fn encode_phi(phi_cells: f32, band: f32) -> i16 {
    let t = (phi_cells / band).clamp(-1.0, 1.0);
    (t * CODE_MAX as f32).round() as i16
}

/// Decode an i16 back into cell units (multiply by `h` to get millimetres).
#[inline]
pub fn decode_code(code: i16, band: f32) -> f32 {
    code as f32 / CODE_MAX as f32 * band
}

/// A band block: 4096 quantized signed distances, optionally 4096 region labels.
#[derive(Clone, PartialEq, Eq)]
pub struct BandBlock {
    /// Encoded `clamp(phi / h, -band, band)` scaled to the full i16 range.
    pub phi: Box<[i16; BS3]>,
    /// Optional region id per cell. `None` means region 0.
    pub labels: Option<Box<[u16; BS3]>>,
}

impl BandBlock {
    pub fn filled(code: i16) -> Self {
        Self {
            phi: Box::new([code; BS3]),
            labels: None,
        }
    }
}

/// A bitset over the block grid. A set bit means the block is completely inside
/// and farther than the band from the surface (Solid block, no cell data stored).
#[derive(Clone, Debug)]
pub struct BitGrid {
    lo: [i32; 3],
    dims: [u32; 3],
    bits: Vec<u64>,
}

impl BitGrid {
    pub fn empty() -> Self {
        Self {
            lo: [0; 3],
            dims: [0; 3],
            bits: Vec::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.dims.contains(&0)
    }

    pub fn lo(&self) -> [i32; 3] {
        self.lo
    }

    pub fn dims(&self) -> [u32; 3] {
        self.dims
    }

    fn total(&self) -> usize {
        if self.is_empty() {
            0
        } else {
            self.dims[0] as usize * self.dims[1] as usize * self.dims[2] as usize
        }
    }

    fn offset(&self, key: BlockKey) -> Option<usize> {
        if self.is_empty() {
            return None;
        }
        let x = key.x.checked_sub(self.lo[0])?;
        let y = key.y.checked_sub(self.lo[1])?;
        let z = key.z.checked_sub(self.lo[2])?;
        if x < 0 || y < 0 || z < 0 {
            return None;
        }
        let (x, y, z) = (x as usize, y as usize, z as usize);
        if x >= self.dims[0] as usize || y >= self.dims[1] as usize || z >= self.dims[2] as usize {
            return None;
        }
        Some(x + y * self.dims[0] as usize + z * self.dims[0] as usize * self.dims[1] as usize)
    }

    pub fn get(&self, key: BlockKey) -> bool {
        match self.offset(key) {
            Some(idx) => (self.bits[idx >> 6] >> (idx & 63)) & 1 == 1,
            None => false,
        }
    }

    /// Sets the bit; returns `false` if the key is outside the allocated grid.
    pub fn set(&mut self, key: BlockKey) -> bool {
        match self.offset(key) {
            Some(idx) => {
                self.bits[idx >> 6] |= 1u64 << (idx & 63);
                true
            }
            None => false,
        }
    }

    pub fn clear(&mut self, key: BlockKey) {
        if let Some(idx) = self.offset(key) {
            self.bits[idx >> 6] &= !(1u64 << (idx & 63));
        }
    }

    pub fn count_ones(&self) -> usize {
        self.bits.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// Grows (or creates) the grid so that it covers blocks in
    /// `lo_cell..=hi_cell` (inclusive block coordinates). Existing bits are preserved.
    pub fn ensure_block_range(&mut self, lo_cell: [i32; 3], hi_cell: [i32; 3]) {
        let (new_lo, new_hi) = if self.is_empty() {
            (lo_cell, hi_cell)
        } else {
            let old_hi = [
                self.lo[0] + self.dims[0] as i32 - 1,
                self.lo[1] + self.dims[1] as i32 - 1,
                self.lo[2] + self.dims[2] as i32 - 1,
            ];
            (
                [
                    self.lo[0].min(lo_cell[0]),
                    self.lo[1].min(lo_cell[1]),
                    self.lo[2].min(lo_cell[2]),
                ],
                [
                    old_hi[0].max(hi_cell[0]),
                    old_hi[1].max(hi_cell[1]),
                    old_hi[2].max(hi_cell[2]),
                ],
            )
        };
        if !self.is_empty() && new_lo == self.lo && new_hi == self._hi() {
            return;
        }
        let dims = [
            (new_hi[0] - new_lo[0] + 1) as u32,
            (new_hi[1] - new_lo[1] + 1) as u32,
            (new_hi[2] - new_lo[2] + 1) as u32,
        ];
        let mut next = BitGrid {
            lo: new_lo,
            dims,
            bits: vec![0u64; (dims[0] as usize * dims[1] as usize * dims[2] as usize).div_ceil(64)],
        };
        if !self.is_empty() {
            for key in self.iter_set() {
                next.set(key);
            }
        }
        *self = next;
    }

    fn _hi(&self) -> [i32; 3] {
        [
            self.lo[0] + self.dims[0] as i32 - 1,
            self.lo[1] + self.dims[1] as i32 - 1,
            self.lo[2] + self.dims[2] as i32 - 1,
        ]
    }

    /// Iterates over all set blocks. Order is deterministic (index order).
    pub fn iter_set(&self) -> impl Iterator<Item = BlockKey> + '_ {
        let total = self.total();
        let dx = self.dims[0] as usize;
        let dy = self.dims[1] as usize;
        let lo = self.lo;
        self.bits.iter().enumerate().flat_map(move |(wi, &word)| {
            let mut w = word;
            let mut out: Vec<BlockKey> = Vec::new();
            while w != 0 {
                let bit = w.trailing_zeros() as usize;
                let idx = (wi << 6) + bit;
                if idx < total {
                    let x = idx % dx;
                    let y = (idx / dx) % dy;
                    let z = idx / (dx * dy);
                    out.push(BlockKey::new(
                        lo[0] + x as i32,
                        lo[1] + y as i32,
                        lo[2] + z as i32,
                    ));
                }
                w &= w - 1;
            }
            out.into_iter()
        })
    }

    /// Bounding box of set bits in block coordinates: `(min, max)` inclusive.
    pub fn bounds(&self) -> Option<([i32; 3], [i32; 3])> {
        let mut min = [i32::MAX; 3];
        let mut max = [i32::MIN; 3];
        let mut any = false;
        for k in self.iter_set() {
            any = true;
            min[0] = min[0].min(k.x);
            min[1] = min[1].min(k.y);
            min[2] = min[2].min(k.z);
            max[0] = max[0].max(k.x);
            max[1] = max[1].max(k.y);
            max[2] = max[2].max(k.z);
        }
        if any { Some((min, max)) } else { None }
    }
}
