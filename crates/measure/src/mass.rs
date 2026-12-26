//! Mass properties (cell-integral volume, centroid, inertia) and connected
//! components.

use std::collections::{HashMap, VecDeque};

use glam::{IVec3, Vec3};
use sculpt_sdf::block::{BS, cell_to_block, local_coords, local_index};
use sculpt_sdf::{Aabb, BlockKey, FastMap, Grid, GridView, LocalChunk, Mesh};

/// Volume fraction of one cell, evaluated at the cell centre:
/// `clamp(0.5 - phi(center) / h, 0, 1)`.
///
/// Sampling at the cell centre (not at the lower lattice corner) keeps the
/// cell integral unbiased: a plane through the cell centre gets exactly half
/// the cell volume, and symmetric bodies get a zero centroid offset.
#[inline]
pub fn cell_occupancy(grid: &Grid, c: IVec3) -> f32 {
    let center = (c.as_vec3() + Vec3::splat(0.5)) * grid.h;
    (0.5 - grid.sample(center) / grid.h).clamp(0.0, 1.0)
}

/// Mass properties of the whole model.
///
/// Volume, centroid and the inertia tensor are integrated over the cells with
/// the volume fraction [`cell_occupancy`] (1 inside solid blocks, 0 in empty
/// ones); each cell's mass sits at its centre. Surface area and bounds come
/// from the Dual Contouring mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MassProps {
    pub volume_mm3: f32,
    pub surface_area_mm2: f32,
    /// Centre of mass, mm.
    pub centroid: Vec3,
    /// Tight bounds of the mesh, `None` for an empty model.
    pub bounds: Option<Aabb>,
    /// Inertia tensor about the centroid: `[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]`, mm⁵
    /// (off-diagonals are the products of inertia, i.e. `-∫ x y dV`).
    pub inertia: [f32; 6],
    pub triangles: usize,
}

/// Computes mass properties of the whole grid.
pub fn mass_props(grid: &Grid) -> MassProps {
    let mesh = grid.extract_mesh();
    mass_props_with_mesh(grid, &mesh)
}

/// Same as [`mass_props`], reusing an already extracted mesh for surface
/// area, bounds and triangle count. Cell integrals still come from `grid`.
pub fn mass_props_with_mesh(grid: &Grid, mesh: &Mesh) -> MassProps {
    let h = grid.h;
    let h3 = (h as f64).powi(3);
    let gv = GridView::new(grid);

    let mut vol = 0.0f64;
    let mut sx = 0.0f64;
    let mut sy = 0.0f64;
    let mut sz = 0.0f64;

    let keys = grid.occupied_keys();
    for key in &keys {
        if grid.blocks.contains_key(key) {
            let origin = key.origin_cell();
            let chunk = gv.chunk(*key);
            for lz in 0..BS {
                for ly in 0..BS {
                    for lx in 0..BS {
                        let c = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                        let w = chunk.cell_occupancy(c) as f64;
                        if w <= 0.0 {
                            continue;
                        }
                        let p = (c.as_vec3() + Vec3::splat(0.5)) * h;
                        let m = w * h3;
                        vol += m;
                        sx += m * p.x as f64;
                        sy += m * p.y as f64;
                        sz += m * p.z as f64;
                    }
                }
            }
        } else if grid.solid.get(*key) {
            // Whole block is inside: every cell has weight 1.
            let origin = key.origin_cell();
            for lz in 0..BS {
                for ly in 0..BS {
                    for lx in 0..BS {
                        let p = (origin.as_vec3()
                            + Vec3::new(lx as f32, ly as f32, lz as f32)
                            + Vec3::splat(0.5))
                            * h;
                        let m = h3;
                        vol += m;
                        sx += m * p.x as f64;
                        sy += m * p.y as f64;
                        sz += m * p.z as f64;
                    }
                }
            }
        }
    }

    let centroid = if vol > 0.0 {
        Vec3::new((sx / vol) as f32, (sy / vol) as f32, (sz / vol) as f32)
    } else {
        Vec3::ZERO
    };

    // Second moments about the centroid.
    let (cx, cy, cz) = (centroid.x as f64, centroid.y as f64, centroid.z as f64);
    let mut ixx = 0.0f64;
    let mut iyy = 0.0f64;
    let mut izz = 0.0f64;
    let mut ixy = 0.0f64;
    let mut ixz = 0.0f64;
    let mut iyz = 0.0f64;
    for key in &keys {
        if grid.blocks.contains_key(key) {
            let origin = key.origin_cell();
            let chunk = gv.chunk(*key);
            for lz in 0..BS {
                for ly in 0..BS {
                    for lx in 0..BS {
                        let c = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                        let w = chunk.cell_occupancy(c) as f64;
                        if w <= 0.0 {
                            continue;
                        }
                        let p = (c.as_vec3() + Vec3::splat(0.5)) * h;
                        let (x, y, z) = (p.x as f64 - cx, p.y as f64 - cy, p.z as f64 - cz);
                        let m = w * h3;
                        ixx += m * (y * y + z * z);
                        iyy += m * (x * x + z * z);
                        izz += m * (x * x + y * y);
                        ixy -= m * x * y;
                        ixz -= m * x * z;
                        iyz -= m * y * z;
                    }
                }
            }
        } else if grid.solid.get(*key) {
            let origin = key.origin_cell();
            for lz in 0..BS {
                for ly in 0..BS {
                    for lx in 0..BS {
                        let p = (origin.as_vec3()
                            + Vec3::new(lx as f32, ly as f32, lz as f32)
                            + Vec3::splat(0.5))
                            * h;
                        let (x, y, z) = (p.x as f64 - cx, p.y as f64 - cy, p.z as f64 - cz);
                        let m = h3;
                        ixx += m * (y * y + z * z);
                        iyy += m * (x * x + z * z);
                        izz += m * (x * x + y * y);
                        ixy -= m * x * y;
                        ixz -= m * x * z;
                        iyz -= m * y * z;
                    }
                }
            }
        }
    }

    let surface_area_mm2 = mesh.surface_area();
    let bounds = mesh.bounds();
    MassProps {
        volume_mm3: vol as f32,
        surface_area_mm2,
        centroid,
        bounds,
        inertia: [
            ixx as f32, iyy as f32, izz as f32, ixy as f32, ixz as f32, iyz as f32,
        ],
        triangles: mesh.triangles.len(),
    }
}

/// One 6-connected solid component.
#[derive(Clone, Debug, PartialEq)]
pub struct Component {
    pub id: usize,
    pub volume_mm3: f32,
    pub centroid: Vec3,
    /// Bounding box of the inside cells belonging to the component.
    pub bounds: Aabb,
    /// Most frequent region label among the component's cells.
    pub region: u16,
    /// Number of inside cells (band + solid) in the component.
    pub cells: u64,
}

type BlockBits = [u64; 64]; // 4096 bits = one block

#[inline]
fn bit_get(map: &FastMap<BlockKey, BlockBits>, c: IVec3) -> bool {
    let key = cell_to_block(c);
    let Some(bits) = map.get(&key) else {
        return false;
    };
    let [lx, ly, lz] = local_coords(c);
    let idx = local_index(lx, ly, lz);
    (bits[idx / 64] >> (idx % 64)) & 1 != 0
}

#[inline]
fn bit_set(map: &mut FastMap<BlockKey, BlockBits>, c: IVec3) {
    let key = cell_to_block(c);
    let bits = map.entry(key).or_insert([0u64; 64]);
    let [lx, ly, lz] = local_coords(c);
    let idx = local_index(lx, ly, lz);
    bits[idx / 64] |= 1u64 << (idx % 64);
}

const DIRS: [IVec3; 6] = [
    IVec3::new(1, 0, 0),
    IVec3::new(-1, 0, 0),
    IVec3::new(0, 1, 0),
    IVec3::new(0, -1, 0),
    IVec3::new(0, 0, 1),
    IVec3::new(0, 0, -1),
];

/// Which component owns the inside cells of one block.
enum BlockComp {
    /// The whole block is one solid block of this component.
    Whole(u32),
    /// Band block: per-cell component id (`u32::MAX` = not an inside cell).
    Cells(Box<[u32; sculpt_sdf::BS3]>),
}

#[inline]
fn comp_at(map: &FastMap<BlockKey, BlockComp>, c: IVec3) -> Option<u32> {
    let key = cell_to_block(c);
    match map.get(&key)? {
        BlockComp::Whole(id) => Some(*id),
        BlockComp::Cells(cells) => {
            let [lx, ly, lz] = local_coords(c);
            let id = cells[local_index(lx, ly, lz)];
            if id == u32::MAX { None } else { Some(id) }
        }
    }
}

fn set_comp(map: &mut FastMap<BlockKey, BlockComp>, gv: &GridView, c: IVec3, comp: u32) {
    let key = cell_to_block(c);
    if !gv.is_band_block(key) {
        map.insert(key, BlockComp::Whole(comp));
        return;
    }
    let entry = map
        .entry(key)
        .or_insert_with(|| BlockComp::Cells(Box::new([u32::MAX; sculpt_sdf::BS3])));
    if let BlockComp::Cells(cells) = entry {
        let [lx, ly, lz] = local_coords(c);
        cells[local_index(lx, ly, lz)] = comp;
    }
}

/// Finds the 6-connected components of the inside cells (`phi < 0`).
/// Deterministic: components are discovered in sorted block/lattice order.
///
/// Volume uses the same cell integral as [`mass_props`]: an inside cell counts
/// with all its weight, and the partial weight of an outside cell that the
/// surface cuts (occupancy > 0) is attributed to the component of its deepest
/// inside neighbour, so component volumes sum to the total volume.
pub fn components(grid: &Grid) -> Vec<Component> {
    let h = grid.h;
    let h3 = (h as f64).powi(3);
    let keys = grid.occupied_keys(); // sorted
    let gv = GridView::new(grid);
    let mut visited: FastMap<BlockKey, BlockBits> = FastMap::default();
    let mut assigned: FastMap<BlockKey, BlockComp> = FastMap::default();
    let mut chunks: FastMap<BlockKey, LocalChunk> = FastMap::default();

    struct Acc {
        vol: f64,
        mx: f64,
        my: f64,
        mz: f64,
        labels: HashMap<u16, u64>,
        lo: Vec3,
        hi: Vec3,
        cells: u64,
    }
    let mut accs: Vec<Acc> = Vec::new();

    for key in &keys {
        let origin = key.origin_cell();
        let outer = gv.chunk(*key);
        for lz in 0..BS {
            for ly in 0..BS {
                for lx in 0..BS {
                    let c = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                    if outer.sample_cell(c) >= 0.0 || bit_get(&visited, c) {
                        continue;
                    }
                    // Flood fill.
                    let comp = accs.len() as u32;
                    let mut queue: VecDeque<IVec3> = VecDeque::new();
                    queue.push_back(c);
                    bit_set(&mut visited, c);
                    let mut acc = Acc {
                        vol: 0.0,
                        mx: 0.0,
                        my: 0.0,
                        mz: 0.0,
                        labels: HashMap::new(),
                        lo: Vec3::splat(f32::INFINITY),
                        hi: Vec3::splat(f32::NEG_INFINITY),
                        cells: 0,
                    };

                    while let Some(cc) = queue.pop_front() {
                        let ck = cell_to_block(cc);
                        let chunk = chunks.entry(ck).or_insert_with(|| gv.chunk(ck));
                        set_comp(&mut assigned, &gv, cc, comp);
                        acc.cells += 1;
                        let w = chunk.cell_occupancy(cc) as f64;
                        let p = (cc.as_vec3() + Vec3::splat(0.5)) * h;
                        let m = w * h3;
                        acc.vol += m;
                        acc.mx += m * p.x as f64;
                        acc.my += m * p.y as f64;
                        acc.mz += m * p.z as f64;
                        *acc.labels.entry(chunk.label_at(cc)).or_insert(0) += 1;
                        let cmin = cc.as_vec3() * h;
                        acc.lo = acc.lo.min(cmin);
                        acc.hi = acc.hi.max(cmin + Vec3::splat(h));

                        for d in DIRS {
                            let n = cc + d;
                            if chunk.sample_cell(n) < 0.0 && !bit_get(&visited, n) {
                                bit_set(&mut visited, n);
                                queue.push_back(n);
                            }
                        }
                    }
                    accs.push(acc);
                }
            }
        }
    }

    // Attribute the partial weight of outside cells cut by the surface to the
    // component of their deepest inside neighbour. Offsets are ordered so the
    // 6-neighbours come first, then diagonals.
    let mut ring: Vec<IVec3> = DIRS.to_vec();
    for z in -1..=1 {
        for y in -1..=1 {
            for x in -1..=1 {
                let d = IVec3::new(x, y, z);
                if d != IVec3::ZERO && d.x.abs() + d.y.abs() + d.z.abs() > 1 {
                    ring.push(d);
                }
            }
        }
    }
    let mut block_keys: Vec<BlockKey> = grid.blocks.keys().copied().collect();
    block_keys.sort_unstable();
    for key in block_keys {
        let origin = key.origin_cell();
        let chunk = gv.chunk(key);
        for lz in 0..BS {
            for ly in 0..BS {
                for lx in 0..BS {
                    let c = origin + IVec3::new(lx as i32, ly as i32, lz as i32);
                    if chunk.sample_cell(c) < 0.0 {
                        continue; // inside cells were handled by the flood fill
                    }
                    let w = chunk.cell_occupancy(c) as f64;
                    if w <= 0.0 {
                        continue;
                    }
                    // Deepest inside neighbour: the most negative phi.
                    let mut best: Option<(f32, u32)> = None;
                    for d in &ring {
                        let n = c + *d;
                        let nphi = chunk.sample_cell(n);
                        if nphi >= 0.0 {
                            continue;
                        }
                        let Some(ncomp) = comp_at(&assigned, n) else {
                            continue;
                        };
                        if best.is_none_or(|(bp, _)| nphi < bp) {
                            best = Some((nphi, ncomp));
                        }
                    }
                    let Some((_, ncomp)) = best else {
                        continue;
                    };
                    let acc = &mut accs[ncomp as usize];
                    let p = (c.as_vec3() + Vec3::splat(0.5)) * h;
                    let m = w * h3;
                    acc.vol += m;
                    acc.mx += m * p.x as f64;
                    acc.my += m * p.y as f64;
                    acc.mz += m * p.z as f64;
                }
            }
        }
    }

    let mut out: Vec<Component> = accs
        .into_iter()
        .enumerate()
        .map(|(i, acc)| {
            let centroid = if acc.vol > 0.0 {
                Vec3::new(
                    (acc.mx / acc.vol) as f32,
                    (acc.my / acc.vol) as f32,
                    (acc.mz / acc.vol) as f32,
                )
            } else {
                Vec3::ZERO
            };
            // Majority label; ties go to the smaller id.
            let region = acc
                .labels
                .iter()
                .max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0)))
                .map(|(&r, _)| r)
                .unwrap_or(0);
            Component {
                id: i,
                volume_mm3: acc.vol as f32,
                centroid,
                bounds: Aabb::new(acc.lo, acc.hi),
                region,
                cells: acc.cells,
            }
        })
        .collect();
    // Largest first, then renumber so ids are stable and meaningful.
    out.sort_by(|a, b| b.volume_mm3.total_cmp(&a.volume_mm3));
    for (i, c) in out.iter_mut().enumerate() {
        c.id = i;
    }
    out
}
