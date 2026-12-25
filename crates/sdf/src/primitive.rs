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
    },
    Box {
        center: [f32; 3],
        half_extents: [f32; 3],
    },
    Capsule {
        a: [f32; 3],
        b: [f32; 3],
        radius: f32,
    },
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
        }
    }

    pub fn boxy(center: Vec3, half_extents: Vec3) -> Self {
        Self::Box {
            center: center.to_array(),
            half_extents: half_extents.to_array(),
        }
    }

    pub fn capsule(a: Vec3, b: Vec3, radius: f32) -> Self {
        Self::Capsule {
            a: a.to_array(),
            b: b.to_array(),
            radius,
        }
    }

    /// Signed distance in millimetres (negative inside).
    pub fn sdf(&self, p: Vec3) -> f32 {
        match *self {
            Primitive::Sphere { center, radius } => {
                (p - Vec3::from_array(center)).length() - radius
            }
            Primitive::Ellipsoid { center, radii } => {
                // iq's approximate ellipsoid SDF: exact zero set, good distance near surface.
                let r = Vec3::from_array(radii);
                let q = (p - Vec3::from_array(center)) / r;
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
            } => {
                let q = (p - Vec3::from_array(center)).abs() - Vec3::from_array(half_extents);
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
        }
    }

    pub fn aabb(&self) -> Aabb {
        match *self {
            Primitive::Sphere { center, radius } => {
                Aabb::from_center_half(Vec3::from_array(center), Vec3::splat(radius))
            }
            Primitive::Ellipsoid { center, radii } => {
                Aabb::from_center_half(Vec3::from_array(center), Vec3::from_array(radii))
            }
            Primitive::Box {
                center,
                half_extents,
            } => Aabb::from_center_half(Vec3::from_array(center), Vec3::from_array(half_extents)),
            Primitive::Capsule { a, b, radius } => {
                let a = Vec3::from_array(a);
                let b = Vec3::from_array(b);
                let r = Vec3::splat(radius);
                Aabb {
                    min: a.min(b) - r,
                    max: a.max(b) + r,
                }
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
