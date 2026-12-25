//! Analytic primitives and their AABBs.

use glam::Vec3;

/// Axis-aligned bounding box in millimetres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }

    pub fn from_center_half(center: Vec3, half: Vec3) -> Self {
        Self {
            min: center - half,
            max: center + half,
        }
    }

    pub fn expand(self, margin: f32) -> Self {
        Self {
            min: self.min - Vec3::splat(margin),
            max: self.max + Vec3::splat(margin),
        }
    }

    pub fn union(self, other: Aabb) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    pub fn size(&self) -> Vec3 {
        self.max - self.min
    }
}

/// Analytic signed distance primitives. Negative inside, millimetres.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Primitive {
    Sphere {
        center: [f32; 3],
        radius: f32,
    },
    Ellipsoid {
        center: [f32; 3],
        radii: [f32; 3],
        /// Euler rotation in degrees around X, Y, Z (applied X, then Y, then Z).
        #[serde(default)]
        rot_deg: [f32; 3],
    },
    Box {
        center: [f32; 3],
        half_extents: [f32; 3],
        /// Euler rotation in degrees around X, Y, Z (applied X, then Y, then Z).
        #[serde(default)]
        rot_deg: [f32; 3],
    },
    Capsule {
        a: [f32; 3],
        b: [f32; 3],
        radius: f32,
    },
    Torus {
        center: [f32; 3],
        /// Radius of the generating circle (centre to tube axis).
        big_r: f32,
        /// Tube radius.
        small_r: f32,
        /// Axis of revolution (hole direction), normalized internally.
        #[serde(default)]
        axis: [f32; 3],
    },
}

/// Rotation matrix of the Euler rotation (degrees, X then Y then Z).
fn rot_matrix(rot_deg: [f32; 3]) -> glam::Mat3 {
    let q = glam::Quat::from_euler(
        glam::EulerRot::XYZ,
        rot_deg[0].to_radians(),
        rot_deg[1].to_radians(),
        rot_deg[2].to_radians(),
    );
    glam::Mat3::from_quat(q)
}

impl Primitive {
    pub fn sphere(center: Vec3, radius: f32) -> Self {
        Self::Sphere {
            center: center.to_array(),
            radius,
        }
    }

    pub fn ellipsoid(center: Vec3, radii: Vec3) -> Self {
        Self::Ellipsoid {
            center: center.to_array(),
            radii: radii.to_array(),
            rot_deg: [0.0; 3],
        }
    }

    /// Ellipsoid rotated by Euler angles in degrees (X, then Y, then Z).
    pub fn ellipsoid_rotated(center: Vec3, radii: Vec3, rot_deg: Vec3) -> Self {
        Self::Ellipsoid {
            center: center.to_array(),
            radii: radii.to_array(),
            rot_deg: rot_deg.to_array(),
        }
    }

    pub fn boxy(center: Vec3, half_extents: Vec3) -> Self {
        Self::Box {
            center: center.to_array(),
            half_extents: half_extents.to_array(),
            rot_deg: [0.0; 3],
        }
    }

    /// Box rotated by Euler angles in degrees (X, then Y, then Z).
    pub fn box_rotated(center: Vec3, half_extents: Vec3, rot_deg: Vec3) -> Self {
        Self::Box {
            center: center.to_array(),
            half_extents: half_extents.to_array(),
            rot_deg: rot_deg.to_array(),
        }
    }

    pub fn capsule(a: Vec3, b: Vec3, radius: f32) -> Self {
        Self::Capsule {
            a: a.to_array(),
            b: b.to_array(),
            radius,
        }
    }

    pub fn torus(center: Vec3, big_r: f32, small_r: f32, axis: Vec3) -> Self {
        let axis = axis.try_normalize().unwrap_or(Vec3::Z);
        Self::Torus {
            center: center.to_array(),
            big_r,
            small_r,
            axis: axis.to_array(),
        }
    }

    /// Signed distance in millimetres (negative inside).
    pub fn sdf(&self, p: Vec3) -> f32 {
        match *self {
            Primitive::Sphere { center, radius } => {
                (p - Vec3::from_array(center)).length() - radius
            }
            Primitive::Ellipsoid {
                center,
                radii,
                rot_deg,
            } => {
                // iq's approximate ellipsoid SDF: exact zero set, good distance near surface.
                let r = Vec3::from_array(radii);
                let mut d = p - Vec3::from_array(center);
                if rot_deg != [0.0; 3] {
                    d = rot_matrix(rot_deg).transpose() * d;
                }
                let q = d / r;
                let k0 = q.length();
                let k1 = (q / r).length();
                if k1 < 1e-8 {
                    -r.min_element()
                } else {
                    k0 * (k0 - 1.0) / k1
                }
            }
            Primitive::Box {
                center,
                half_extents,
                rot_deg,
            } => {
                let mut d = p - Vec3::from_array(center);
                if rot_deg != [0.0; 3] {
                    d = rot_matrix(rot_deg).transpose() * d;
                }
                let q = d.abs() - Vec3::from_array(half_extents);
                q.max(Vec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0)
            }
            Primitive::Capsule { a, b, radius } => {
                let a = Vec3::from_array(a);
                let b = Vec3::from_array(b);
                let pa = p - a;
                let ba = b - a;
                let h = (pa.dot(ba) / ba.length_squared().max(1e-12)).clamp(0.0, 1.0);
                (pa - ba * h).length() - radius
            }
            Primitive::Torus {
                center,
                big_r,
                small_r,
                axis,
            } => {
                let q = p - Vec3::from_array(center);
                let a = Vec3::from_array(axis).try_normalize().unwrap_or(Vec3::Z);
                let z = q.dot(a);
                let radial = q - a * z;
                let rho = radial.length();
                let dr = rho - big_r;
                (dr * dr + z * z).sqrt() - small_r
            }
        }
    }

    pub fn aabb(&self) -> Aabb {
        match *self {
            Primitive::Sphere { center, radius } => {
                Aabb::from_center_half(Vec3::from_array(center), Vec3::splat(radius))
            }
            Primitive::Ellipsoid {
                center,
                radii,
                rot_deg,
            } => {
                let r = Vec3::from_array(radii);
                let half = if rot_deg == [0.0; 3] {
                    r
                } else {
                    // Support of the rotated ellipsoid along each world axis.
                    let m = rot_matrix(rot_deg);
                    let mut h = Vec3::ZERO;
                    for i in 0..3 {
                        let row = Vec3::new(m.x_axis[i], m.y_axis[i], m.z_axis[i]);
                        h[i] =
                            ((row.x * r.x).powi(2) + (row.y * r.y).powi(2) + (row.z * r.z).powi(2))
                                .sqrt();
                    }
                    h
                };
                Aabb::from_center_half(Vec3::from_array(center), half)
            }
            Primitive::Box {
                center,
                half_extents,
                rot_deg,
            } => {
                let he = Vec3::from_array(half_extents);
                let half = if rot_deg == [0.0; 3] {
                    he
                } else {
                    let m = rot_matrix(rot_deg);
                    let mut h = Vec3::ZERO;
                    for i in 0..3 {
                        let row = Vec3::new(m.x_axis[i], m.y_axis[i], m.z_axis[i]);
                        h[i] = row.x.abs() * he.x + row.y.abs() * he.y + row.z.abs() * he.z;
                    }
                    h
                };
                Aabb::from_center_half(Vec3::from_array(center), half)
            }
            Primitive::Capsule { a, b, radius } => {
                let a = Vec3::from_array(a);
                let b = Vec3::from_array(b);
                let r = Vec3::splat(radius);
                Aabb {
                    min: a.min(b) - r,
                    max: a.max(b) + r,
                }
            }
            Primitive::Torus {
                center,
                big_r,
                small_r,
                axis,
            } => {
                let a = Vec3::from_array(axis).try_normalize().unwrap_or(Vec3::Z);
                // Extent of the ring plane along axis i is big_r * sqrt(1 - a_i^2);
                // the tube adds small_r in every direction.
                let half = Vec3::new(
                    big_r * (1.0 - a.x * a.x).max(0.0).sqrt() + small_r,
                    big_r * (1.0 - a.y * a.y).max(0.0).sqrt() + small_r,
                    big_r * (1.0 - a.z * a.z).max(0.0).sqrt() + small_r,
                );
                Aabb::from_center_half(Vec3::from_array(center), half)
            }
        }
    }

    /// Conservative Lipschitz factor used to classify whole blocks from their centre.
    pub fn lipschitz(&self) -> f32 {
        match self {
            Primitive::Ellipsoid { .. } => 1.5,
            _ => 1.0,
        }
    }
}
