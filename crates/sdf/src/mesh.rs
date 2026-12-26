//! Dual-contouring meshing and mesh metrics.

use std::collections::{BTreeMap, HashMap};

use glam::{IVec3, Vec3};

use crate::block::{BS, BlockKey};
use crate::grid::Grid;
use crate::primitive::Aabb;
use crate::view::{GridView, LocalChunk};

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
        let view = GridView::new(self);
        let mut keys: Vec<BlockKey> = self.blocks.keys().copied().collect();
        keys.sort_unstable();

        let lo = -1..BS as i32;
        let mut verts: BTreeMap<[i32; 3], Vec3> = BTreeMap::new();
        let mut seen: std::collections::HashSet<[i32; 3]> = std::collections::HashSet::new();

        for key in keys {
            let origin = key.origin_cell();
            let chunk = view.chunk(key);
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
                            let phi = chunk.sample_cell(p + corner_offset(k));
                            *v = phi;
                            if phi < 0.0 {
                                neg += 1;
                            }
                        }
                        if neg == 0 || neg == 8 {
                            continue;
                        }
                        let v = place_vertex(&chunk, p, &vals);
                        verts.insert(arr(p), v);
                    }
                }
            }
        }

        let cube_count = verts.len();
        let mut positions = Vec::with_capacity(cube_count);
        let mut index: HashMap<[i32; 3], u32> = HashMap::with_capacity(cube_count);
        for (i, (&p, &v)) in verts.iter().enumerate() {
            positions.push(v);
            index.insert(p, i as u32);
        }

        // A cube face whose four corner signs alternate (+ - / - +) has two
        // zero-contour arcs. A single dual vertex per cube would make the edge
        // between the two cubes sharing such a face non-manifold, so each arc
        // gets its own vertex on the face, inserted between the two cubes in
        // every quad that crosses the arc.
        #[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        struct FaceArc {
            axis: u8,
            level: i32,
            cu: i32,
            cv: i32,
            corner: u8,
        }

        let h = view.h();
        let mut arc_ids: HashMap<FaceArc, u32> = HashMap::new();
        let mut triangles: Vec<[u32; 3]> = Vec::with_capacity(cube_count * 2);

        let emit_edge = |chunk: &LocalChunk,
                         p: IVec3,
                         dir: usize,
                         inside_a: bool,
                         positions: &mut Vec<Vec3>,
                         arc_ids: &mut HashMap<FaceArc, u32>,
                         triangles: &mut Vec<[u32; 3]>| {
            let (px, py, pz) = (p.x, p.y, p.z);
            // The four cubes around the edge (p, p + e_dir), in cyclic order.
            let cubes: [IVec3; 4] = match dir {
                0 => [
                    IVec3::new(px, py - 1, pz - 1),
                    IVec3::new(px, py, pz - 1),
                    IVec3::new(px, py, pz),
                    IVec3::new(px, py - 1, pz),
                ],
                1 => [
                    IVec3::new(px - 1, py, pz - 1),
                    IVec3::new(px - 1, py, pz),
                    IVec3::new(px, py, pz),
                    IVec3::new(px, py, pz - 1),
                ],
                _ => [
                    IVec3::new(px - 1, py - 1, pz),
                    IVec3::new(px, py - 1, pz),
                    IVec3::new(px, py, pz),
                    IVec3::new(px - 1, py, pz),
                ],
            };
            let mut cube_ids = [0u32; 4];
            for (i, c) in cubes.iter().enumerate() {
                match index.get(&c.to_array()) {
                    Some(&id) => cube_ids[i] = id,
                    None => return,
                }
            }

            let mut ids = [0u32; 8];
            let mut arc_slot = [false; 8];
            let mut n = 0usize;
            for i in 0..4 {
                let ci = cubes[i];
                let cj = cubes[(i + 1) % 4];
                ids[n] = cube_ids[i];
                n += 1;

                // The shared face of ci and cj: they differ in one axis `b`,
                // and coincide in the other two (`u`, `v`), so the face sits at
                // coordinate ci[b].max(cj[b]) and spans [cu, cu+1] × [cv, cv+1].
                let diff = cj - ci;
                let b = if diff.x != 0 {
                    0
                } else if diff.y != 0 {
                    1
                } else {
                    2
                };
                let (u, v) = match b {
                    0 => (1, 2),
                    1 => (0, 2),
                    _ => (0, 1),
                };
                // `ci` and `cj` are neighbours in either order, so the face is
                // always the plane at the larger of the two `b` coordinates.
                let mut base = ci;
                base[b] = ci[b].max(cj[b]);
                let corner = |du: i32, dv: i32| {
                    let mut o = IVec3::ZERO;
                    o[u] = du;
                    o[v] = dv;
                    base + o
                };
                let (f00, f10, f01, f11) = (
                    chunk.sample_cell(corner(0, 0)),
                    chunk.sample_cell(corner(1, 0)),
                    chunk.sample_cell(corner(0, 1)),
                    chunk.sample_cell(corner(1, 1)),
                );
                let (s00, s10, s01, s11) = (f00 < 0.0, f10 < 0.0, f01 < 0.0, f11 < 0.0);
                let checker = s00 == s11 && s10 == s01 && s00 != s10;
                if !checker {
                    continue;
                }
                // Asymptotic decider: the corner pair whose sign agrees with the
                // bilinear centre value merges there, the other pair is split by
                // the two contour arcs. The arc crossing edge e isolates the face
                // corner that shares e and has that isolated sign.
                let centre = (f00 + f10 + f01 + f11) * 0.25;
                let isolated_negative = centre > 0.0;
                let ou = p[u] - ci[u];
                let ov = p[v] - ci[v];
                let du = i32::from(u == dir);
                let dv = i32::from(v == dir);
                let sign_at = |cu: i32, cv: i32| match (cu, cv) {
                    (0, 0) => s00,
                    (1, 0) => s10,
                    (0, 1) => s01,
                    _ => s11,
                };
                let (iu, iv) = if sign_at(ou, ov) == isolated_negative {
                    (ou, ov)
                } else {
                    (ou + du, ov + dv)
                };
                let key = FaceArc {
                    axis: b as u8,
                    level: ci[b].min(cj[b]),
                    cu: ci[u],
                    cv: ci[v],
                    corner: (iu * 2 + iv) as u8,
                };
                let vid = *arc_ids.entry(key).or_insert_with(|| {
                    // Midpoint between the two zero crossings on the face edges
                    // incident to the isolated corner.
                    let mut g = base;
                    g[u] += iu;
                    g[v] += iv;
                    let mut nu = g;
                    nu[u] += if iu == 0 { 1 } else { -1 };
                    let mut nv = g;
                    nv[v] += if iv == 0 { 1 } else { -1 };
                    let phi_g = chunk.sample_cell(g);
                    let phi_u = chunk.sample_cell(nu);
                    let phi_v = chunk.sample_cell(nv);
                    let tu = (phi_g / (phi_g - phi_u)).clamp(0.0, 1.0);
                    let tv = (phi_g / (phi_g - phi_v)).clamp(0.0, 1.0);
                    let a = g.as_vec3() * h;
                    let pu = nu.as_vec3() * h;
                    let pv = nv.as_vec3() * h;
                    let xu = a + (pu - a) * tu;
                    let xv = a + (pv - a) * tv;
                    let id = positions.len() as u32;
                    positions.push((xu + xv) * 0.5);
                    id
                });
                ids[n] = vid;
                arc_slot[n] = true;
                n += 1;
            }

            // Fan triangulation of the (possibly enlarged) quad polygon. When
            // face arcs are present, the fan starts at the first arc vertex:
            // every diagonal then runs from that arc to the cubes on its own
            // side of the face, so neighbouring quads never share a diagonal
            // between two cube vertices across an arc.
            let start = arc_slot[..n].iter().position(|&a| a).unwrap_or(0);
            let poly: Vec<u32> = (0..n).map(|i| ids[(start + i) % n]).collect();
            for i in 1..n - 1 {
                if inside_a {
                    triangles.push([poly[0], poly[i], poly[i + 1]]);
                } else {
                    triangles.push([poly[0], poly[i + 1], poly[i]]);
                }
            }
        };

        let mut chunks: crate::view::FastMap<BlockKey, LocalChunk> =
            crate::view::FastMap::default();
        for &p_arr in verts.keys() {
            let p = IVec3::from_array(p_arr);
            let ck = crate::block::cell_to_block(p);
            let chunk = chunks.entry(ck).or_insert_with(|| view.chunk(ck));
            let phi0 = chunk.sample_cell(p);
            let inside_a = phi0 < 0.0;

            for (dir, step) in [(0usize, IVec3::X), (1, IVec3::Y), (2, IVec3::Z)] {
                let pn = chunk.sample_cell(p + step);
                if inside_a != (pn < 0.0) {
                    emit_edge(
                        chunk,
                        p,
                        dir,
                        inside_a,
                        &mut positions,
                        &mut arc_ids,
                        &mut triangles,
                    );
                }
            }
        }

        Mesh {
            positions,
            triangles,
        }
    }
}

/// QEF vertex placement inside the cube whose minimum corner is `p` (cell coords).
fn place_vertex(chunk: &LocalChunk, p: IVec3, vals: &[f32; 8]) -> Vec3 {
    let h = chunk.h();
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
        let mut n = chunk.gradient(e);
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
