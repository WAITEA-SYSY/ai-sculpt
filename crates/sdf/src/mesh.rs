//! Dual-contouring meshing and mesh metrics.

use std::collections::{BTreeMap, HashMap};

use glam::{IVec3, Vec3};

use crate::block::{BS, BlockKey};
use crate::grid::Grid;
use crate::primitive::Aabb;

/// Indexed triangle mesh in millimetres.
#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub positions: Vec<Vec3>,
    pub triangles: Vec<[u32; 3]>,
}

impl Mesh {
    /// Signed volume (positive for outward-facing closed surfaces), mm³.
    pub fn volume(&self) -> f32 {
        let mut v = 0.0f64;
        for t in &self.triangles {
            let a = self.positions[t[0] as usize].as_dvec3();
            let b = self.positions[t[1] as usize].as_dvec3();
            let c = self.positions[t[2] as usize].as_dvec3();
            v += a.dot(b.cross(c));
        }
        (v / 6.0) as f32
    }

    /// Total surface area, mm².
    pub fn surface_area(&self) -> f32 {
        let mut s = 0.0f64;
        for t in &self.triangles {
            let a = self.positions[t[0] as usize].as_dvec3();
            let b = self.positions[t[1] as usize].as_dvec3();
            let c = self.positions[t[2] as usize].as_dvec3();
            s += (b - a).cross(c - a).length();
        }
        (0.5 * s) as f32
    }

    pub fn bounds(&self) -> Option<Aabb> {
        let mut it = self.positions.iter();
        let first = *it.next()?;
        let mut min = first;
        let mut max = first;
        for &p in it {
            min = min.min(p);
            max = max.max(p);
        }
        Some(Aabb::new(min, max))
    }

    /// True if the mesh is closed, manifold and consistently oriented:
    /// every undirected edge appears exactly twice, in opposite directions.
    pub fn is_watertight(&self) -> bool {
        if self.triangles.is_empty() {
            return false;
        }
        let mut directed: HashMap<(u32, u32), u32> =
            HashMap::with_capacity(self.triangles.len() * 3);
        for t in &self.triangles {
            if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
                return false;
            }
            for e in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                *directed.entry(e).or_insert(0) += 1;
            }
        }
        directed.values().all(|&c| c == 1)
            && directed
                .keys()
                .all(|&(a, b)| directed.contains_key(&(b, a)))
    }
}

#[inline]
const fn corner_offset(k: usize) -> IVec3 {
    IVec3::new((k & 1) as i32, ((k >> 1) & 1) as i32, ((k >> 2) & 1) as i32)
}

#[inline]
fn arr(p: IVec3) -> [i32; 3] {
    [p.x, p.y, p.z]
}

/// The 12 edges of a cube, as pairs of corner indices (bit 0 = x, bit 1 = y, bit 2 = z).
const EDGES: [(usize, usize); 12] = [
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
];

impl Grid {
    /// Extracts the zero level set with Dual Contouring (QEF vertex placement).
    ///
    /// Deterministic: vertices are ordered by cube coordinates, no hash iteration
    /// order leaks into the output.
    pub fn extract_mesh(&self) -> Mesh {
        let mut keys: Vec<BlockKey> = self.blocks.keys().copied().collect();
        keys.sort_unstable();

        let lo = -1..BS as i32;
        let mut verts: BTreeMap<[i32; 3], Vec3> = BTreeMap::new();
        let mut seen: std::collections::HashSet<[i32; 3]> = std::collections::HashSet::new();

        for key in keys {
            let origin = key.origin_cell();
            for lz in lo.clone() {
                for ly in lo.clone() {
                    for lx in lo.clone() {
                        let p = origin + IVec3::new(lx, ly, lz);
                        if !seen.insert(arr(p)) {
                            continue;
                        }
                        let mut vals = [0.0f32; 8];
                        let mut neg = 0u32;
                        for (k, v) in vals.iter_mut().enumerate() {
                            let phi = self.sample_cell(p + corner_offset(k));
                            *v = phi;
                            if phi < 0.0 {
                                neg += 1;
                            }
                        }
                        if neg == 0 || neg == 8 {
                            continue;
                        }
                        let v = self.place_vertex(p, &vals);
                        verts.insert(arr(p), v);
                    }
                }
            }
        }

        let mut positions = Vec::with_capacity(verts.len());
        let mut index: HashMap<[i32; 3], u32> = HashMap::with_capacity(verts.len());
        for (i, (&p, &v)) in verts.iter().enumerate() {
            positions.push(v);
            index.insert(p, i as u32);
        }

        let mut triangles: Vec<[u32; 3]> = Vec::with_capacity(verts.len() * 2);
        let emit = |cubes: [[i32; 3]; 4], inside_a: bool, tris: &mut Vec<[u32; 3]>| {
            let mut ids = [0u32; 4];
            for (i, c) in cubes.iter().enumerate() {
                match index.get(c) {
                    Some(&id) => ids[i] = id,
                    None => return,
                }
            }
            if inside_a {
                tris.push([ids[0], ids[1], ids[2]]);
                tris.push([ids[0], ids[2], ids[3]]);
            } else {
                tris.push([ids[0], ids[3], ids[2]]);
                tris.push([ids[0], ids[2], ids[1]]);
            }
        };

        for &p_arr in verts.keys() {
            let p = IVec3::from_array(p_arr);
            let phi0 = self.sample_cell(p);
            let inside_a = phi0 < 0.0;

            // Edge along +X from p.
            let px = self.sample_cell(p + IVec3::X);
            if inside_a != (px < 0.0) {
                emit(
                    [
                        arr(IVec3::new(p.x, p.y - 1, p.z - 1)),
                        arr(IVec3::new(p.x, p.y, p.z - 1)),
                        arr(IVec3::new(p.x, p.y, p.z)),
                        arr(IVec3::new(p.x, p.y - 1, p.z)),
                    ],
                    inside_a,
                    &mut triangles,
                );
            }

            // Edge along +Y from p.
            let py = self.sample_cell(p + IVec3::Y);
            if inside_a != (py < 0.0) {
                emit(
                    [
                        arr(IVec3::new(p.x - 1, p.y, p.z - 1)),
                        arr(IVec3::new(p.x - 1, p.y, p.z)),
                        arr(IVec3::new(p.x, p.y, p.z)),
                        arr(IVec3::new(p.x, p.y, p.z - 1)),
                    ],
                    inside_a,
                    &mut triangles,
                );
            }

            // Edge along +Z from p.
            let pz = self.sample_cell(p + IVec3::Z);
            if inside_a != (pz < 0.0) {
                emit(
                    [
                        arr(IVec3::new(p.x - 1, p.y - 1, p.z)),
                        arr(IVec3::new(p.x, p.y - 1, p.z)),
                        arr(IVec3::new(p.x, p.y, p.z)),
                        arr(IVec3::new(p.x - 1, p.y, p.z)),
                    ],
                    inside_a,
                    &mut triangles,
                );
            }
        }

        Mesh {
            positions,
            triangles,
        }
    }

    /// QEF vertex placement inside the cube whose minimum corner is `p` (cell coords).
    fn place_vertex(&self, p: IVec3, vals: &[f32; 8]) -> Vec3 {
        let h = self.h;
        let min_w = p.as_vec3() * h;
        let max_w = min_w + Vec3::splat(h);

        let mut centroid = Vec3::ZERO;
        let mut planes: Vec<(Vec3, Vec3)> = Vec::with_capacity(12);

        for &(a, b) in EDGES.iter() {
            let pa = vals[a];
            let pb = vals[b];
            if (pa < 0.0) == (pb < 0.0) {
                continue;
            }
            let ca = (p + corner_offset(a)).as_vec3() * h;
            let cb = (p + corner_offset(b)).as_vec3() * h;
            let denom = pa - pb;
            let t = if denom.abs() > 1e-12 {
                (pa / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let e = ca + (cb - ca) * t;
            let mut n = self.gradient(e);
            if n.length_squared() < 1e-16 {
                let d = (cb - ca).normalize_or_zero();
                n = if pa < 0.0 { d } else { -d };
            }
            let n = n.normalize_or_zero();
            centroid += e;
            planes.push((e, n));
        }

        if planes.is_empty() {
            return (min_w + max_w) * 0.5;
        }
        centroid /= planes.len() as f32;

        // Minimise sum (n_i · (x - e_i))² around the centroid with Tikhonov regularisation.
        let mut a = [[0.0f64; 3]; 3];
        let mut rhs = [0.0f64; 3];
        for &(e, n) in &planes {
            let n = n.as_dvec3();
            let d = (e - centroid).as_dvec3();
            let nd = n.dot(d);
            for i in 0..3 {
                rhs[i] += n[i] * nd;
                for j in 0..3 {
                    a[i][j] += n[i] * n[j];
                }
            }
        }
        let trace = (a[0][0] + a[1][1] + a[2][2]) / 3.0;
        let lambda = 1e-2 * trace.max(1.0);
        a[0][0] += lambda;
        a[1][1] += lambda;
        a[2][2] += lambda;

        let x = solve3(a, rhs)
            .map(|d| centroid + Vec3::new(d[0] as f32, d[1] as f32, d[2] as f32))
            .unwrap_or(centroid);

        Vec3::new(
            x.x.clamp(min_w.x, max_w.x),
            x.y.clamp(min_w.y, max_w.y),
            x.z.clamp(min_w.z, max_w.z),
        )
    }
}

fn det3(m: [[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// Solves a 3×3 linear system with Cramer's rule.
fn solve3(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let det = det3(a);
    if det.abs() < 1e-14 {
        return None;
    }
    let mut x = [0.0f64; 3];
    for col in 0..3 {
        let mut m = a;
        for r in 0..3 {
            m[r][col] = b[r];
        }
        x[col] = det3(m) / det;
    }
    Some(x)
}
