//! Uniform-grid spatial index for exact closest-point queries on a mesh.

use std::collections::HashMap;

use glam::Vec3;
use sculpt_sdf::Mesh;

/// Closest-point query result on a triangle mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClosestHit {
    /// Distance in millimetres.
    pub distance: f32,
    /// Closest point on the surface.
    pub point: Vec3,
    /// Index of the triangle that owns `point`.
    pub triangle: usize,
}

/// Spatial hash over the triangles of a [`Mesh`] answering "closest point on
/// the surface" queries by expanding rings of hash cells around the query.
///
/// Unlike sampling the narrow-band field, this works at any distance: points
/// far outside the band still get the exact distance to the mesh.
pub struct SurfaceIndex {
    cell: f32,
    inv_cell: f32,
    tris: Vec<[Vec3; 3]>,
    cells: HashMap<[i32; 3], Vec<u32>>,
}

impl SurfaceIndex {
    /// Indexes all triangles of `mesh`. `cell` is the hash cell size in mm;
    /// about two to four lattice steps is a good choice.
    pub fn new(mesh: &Mesh, cell: f32) -> Self {
        let cell = cell.max(1e-3);
        let inv_cell = 1.0 / cell;
        let tris: Vec<[Vec3; 3]> = mesh
            .triangles
            .iter()
            .map(|t| {
                [
                    mesh.positions[t[0] as usize],
                    mesh.positions[t[1] as usize],
                    mesh.positions[t[2] as usize],
                ]
            })
            .collect();
        let mut cells: HashMap<[i32; 3], Vec<u32>> = HashMap::new();
        for (ti, t) in tris.iter().enumerate() {
            let lo = t[0].min(t[1]).min(t[2]);
            let hi = t[0].max(t[1]).max(t[2]);
            let a = (lo * inv_cell).floor().as_ivec3();
            let b = (hi * inv_cell).floor().as_ivec3();
            for z in a.z..=b.z {
                for y in a.y..=b.y {
                    for x in a.x..=b.x {
                        cells.entry([x, y, z]).or_default().push(ti as u32);
                    }
                }
            }
        }
        Self {
            cell,
            inv_cell,
            tris,
            cells,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.tris.is_empty()
    }

    pub fn triangle_count(&self) -> usize {
        self.tris.len()
    }

    /// Closest point on the surface to `p`, its distance and owning triangle.
    pub fn closest_hit(&self, p: Vec3) -> Option<ClosestHit> {
        if self.tris.is_empty() {
            return None;
        }
        let c = (p * self.inv_cell).floor().as_ivec3();
        let mut best_d2 = f32::INFINITY;
        let mut best_q = p;
        let mut best_tri = 0usize;
        let mut r = 0i32;
        loop {
            for dz in -r..=r {
                for dy in -r..=r {
                    for dx in -r..=r {
                        if dx.abs().max(dy.abs()).max(dz.abs()) != r {
                            continue;
                        }
                        let key = [c.x + dx, c.y + dy, c.z + dz];
                        if let Some(list) = self.cells.get(&key) {
                            for &ti in list {
                                let t = &self.tris[ti as usize];
                                let q = closest_on_triangle(p, t[0], t[1], t[2]);
                                let d2 = (q - p).length_squared();
                                if d2 < best_d2 {
                                    best_d2 = d2;
                                    best_q = q;
                                    best_tri = ti as usize;
                                }
                            }
                        }
                    }
                }
            }
            // `p` lies inside cell `c`, so any cell at Chebyshev ring `r + 1`
            // is at least `r * cell` away from `p` (Euclidean): if the best hit
            // so far is closer than that, no later ring can improve it.
            let lb = r as f32 * self.cell;
            if best_d2 <= lb * lb {
                break;
            }
            r += 1;
        }
        Some(ClosestHit {
            distance: best_d2.sqrt(),
            point: best_q,
            triangle: best_tri,
        })
    }

    /// Closest point on the surface to `p` and its distance in mm.
    pub fn closest(&self, p: Vec3) -> Option<(f32, Vec3)> {
        self.closest_hit(p).map(|h| (h.distance, h.point))
    }

    /// Distance in mm from `p` to the closest point on the surface.
    pub fn nearest_distance(&self, p: Vec3) -> f32 {
        self.closest(p).map(|(d, _)| d).unwrap_or(0.0)
    }

    /// Unit normal of the triangle with index `triangle`, oriented by the mesh
    /// winding (outward for a positively-oriented mesh). `None` if degenerate.
    pub fn triangle_normal(&self, triangle: usize) -> Option<Vec3> {
        let t = self.tris.get(triangle)?;
        (t[1] - t[0]).cross(t[2] - t[0]).try_normalize()
    }
}

/// Closest point to `p` on triangle `(a, b, c)` (Ericson, Real-Time Collision
/// Detection, §5.1.5).
pub fn closest_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }

    let sum = va + vb + vc;
    if sum.abs() < 1e-30 || !sum.is_finite() {
        // Degenerate triangle: fall back to the nearest vertex/edge point.
        let mut best = a;
        let mut best_d2 = (p - a).length_squared();
        for q in [
            b,
            c,
            closest_on_segment(p, a, b),
            closest_on_segment(p, b, c),
            closest_on_segment(p, c, a),
        ] {
            let d2 = (p - q).length_squared();
            if d2 < best_d2 {
                best_d2 = d2;
                best = q;
            }
        }
        return best;
    }
    let denom = 1.0 / sum;
    let v = vb * denom;
    let w = vc * denom;
    let q = a + ab * v + ac * w;
    if q.is_finite() { q } else { a }
}

fn closest_on_segment(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let ab = b - a;
    let denom = ab.length_squared();
    if denom < 1e-30 {
        return a;
    }
    let t = ((p - a).dot(ab) / denom).clamp(0.0, 1.0);
    a + ab * t
}
