//! Reference images with their world rectangles and landmarks.

use glam::Vec3;

use crate::mask::{Mask, MaskStats};

/// Placement of the reference image in world space (mm).
///
/// `origin` is the world point of the image's top-left corner; `u_mm` is the
/// world vector from the left edge to the right edge; `v_mm` is the world
/// vector from the top edge to the bottom edge. Pixel `(px, py)` covers the
/// world point `origin + u_mm * (px / width) + v_mm * (py / height)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldRect {
    pub origin: Vec3,
    pub u_mm: Vec3,
    pub v_mm: Vec3,
}

/// A named 2D landmark in reference pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct Landmark {
    pub name: String,
    pub pixel: [f32; 2],
}

/// One reference view: silhouette mask + world mapping + landmarks.
#[derive(Clone, Debug)]
pub struct RefImage {
    pub id: u32,
    /// View name: `"front"`, `"side"`, `"top"` or a custom label.
    pub view: String,
    pub rect: WorldRect,
    pub width: usize,
    pub height: usize,
    pub mask: Mask,
    pub source_path: String,
    pub landmarks: Vec<Landmark>,
}

impl RefImage {
    /// Viewing direction: the plane normal `u_mm × v_mm`, normalized.
    /// The camera sits on the `+normal` side looking along `-normal`.
    pub fn normal(&self) -> Vec3 {
        self.rect
            .u_mm
            .cross(self.rect.v_mm)
            .try_normalize()
            .unwrap_or(Vec3::Z)
    }

    /// World size of one pixel in mm along u and v.
    pub fn pixel_mm(&self) -> (f32, f32) {
        (
            self.rect.u_mm.length() / self.width as f32,
            self.rect.v_mm.length() / self.height as f32,
        )
    }

    /// World point of pixel coordinates `(px, py)` on the reference plane.
    pub fn pixel_to_world(&self, px: f32, py: f32) -> Vec3 {
        self.rect.origin
            + self.rect.u_mm * (px / self.width as f32)
            + self.rect.v_mm * (py / self.height as f32)
    }

    /// Projects a world point onto the reference image; returns pixel
    /// coordinates (may be outside the image) or `None` for degenerate rects.
    pub fn world_to_pixel(&self, p: Vec3) -> Option<[f32; 2]> {
        let d = p - self.rect.origin;
        let uu = self.rect.u_mm.length_squared();
        let vv = self.rect.v_mm.length_squared();
        if uu < 1e-12 || vv < 1e-12 {
            return None;
        }
        let a = d.dot(self.rect.u_mm) / uu;
        let b = d.dot(self.rect.v_mm) / vv;
        Some([a * self.width as f32, b * self.height as f32])
    }

    pub fn stats(&self) -> MaskStats {
        MaskStats::of(&self.mask)
    }
}

/// All reference views of a document (ids start at 1).
#[derive(Default, Clone)]
pub struct RefStore {
    refs: Vec<RefImage>,
    next_id: u32,
}

impl RefStore {
    pub fn new() -> Self {
        Self {
            refs: Vec::new(),
            next_id: 1,
        }
    }

    /// Adds a reference image and returns its id.
    pub fn add(&mut self, view: &str, rect: WorldRect, source_path: &str, mask: Mask) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        self.refs.push(RefImage {
            id,
            view: view.to_string(),
            rect,
            width: mask.width,
            height: mask.height,
            mask,
            source_path: source_path.to_string(),
            landmarks: Vec::new(),
        });
        id
    }

    pub fn get(&self, id: u32) -> Option<&RefImage> {
        self.refs.iter().find(|r| r.id == id)
    }

    pub fn get_mut(&mut self, id: u32) -> Option<&mut RefImage> {
        self.refs.iter_mut().find(|r| r.id == id)
    }

    pub fn all(&self) -> &[RefImage] {
        &self.refs
    }

    pub fn by_view(&self, view: &str) -> Option<&RefImage> {
        self.refs.iter().find(|r| r.view == view)
    }

    pub fn len(&self) -> usize {
        self.refs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.refs.is_empty()
    }

    /// Replaces (or adds) a landmark on a reference. Returns the new count.
    pub fn set_landmark(&mut self, id: u32, name: &str, pixel: [f32; 2]) -> Option<usize> {
        let r = self.get_mut(id)?;
        if let Some(l) = r.landmarks.iter_mut().find(|l| l.name == name) {
            l.pixel = pixel;
        } else {
            if r.landmarks.len() >= 100 {
                return None;
            }
            r.landmarks.push(Landmark {
                name: name.to_string(),
                pixel,
            });
        }
        Some(r.landmarks.len())
    }
}
