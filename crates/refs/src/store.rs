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

/// How a region-tied landmark picks its anchor point on the model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LandmarkAnchor {
    /// Volume centroid of the region's solid.
    #[default]
    Centroid,
    /// Centre of the region cells farthest along `dir` (world mm).
    Extreme,
}

impl LandmarkAnchor {
    /// Stable name used in tool arguments and reports.
    pub fn name(self) -> &'static str {
        match self {
            LandmarkAnchor::Centroid => "centroid",
            LandmarkAnchor::Extreme => "extreme",
        }
    }

    /// Parses the tool-level anchor name; `None` means the default `centroid`.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "centroid" => Some(LandmarkAnchor::Centroid),
            "extreme" => Some(LandmarkAnchor::Extreme),
            _ => None,
        }
    }
}

/// A named 2D landmark in reference pixels.
///
/// A plain landmark (`region == None`) is matched against the model surface
/// on its viewing line(s). A region-tied landmark names a document region:
/// its error is the distance between the region's anchor point (centroid or
/// extreme along `dir`) and the landmark's viewing line (single view) or the
/// triangulated target (two non-parallel views), so it measures where a named
/// feature actually sits instead of whether the ray hits the surface.
#[derive(Clone, Debug, PartialEq)]
pub struct Landmark {
    pub name: String,
    pub pixel: [f32; 2],
    /// Optional document region name.
    pub region: Option<String>,
    /// Anchor rule for a region-tied landmark.
    pub anchor: LandmarkAnchor,
    /// Direction for an `Extreme` anchor (world mm, need not be unit).
    pub dir: Option<Vec3>,
}

impl Landmark {
    /// Plain pixel landmark (no region).
    pub fn new(name: &str, pixel: [f32; 2]) -> Self {
        Self {
            name: name.to_string(),
            pixel,
            region: None,
            anchor: LandmarkAnchor::Centroid,
            dir: None,
        }
    }

    /// Region-tied landmark: error from the region anchor to the viewing line.
    pub fn on_region(
        name: &str,
        pixel: [f32; 2],
        region: &str,
        anchor: LandmarkAnchor,
        dir: Option<Vec3>,
    ) -> Self {
        Self {
            name: name.to_string(),
            pixel,
            region: Some(region.to_string()),
            anchor,
            dir,
        }
    }
}

/// A named feature mask (ROI) on a reference image. The name matches a
/// document region (e.g. `"mouth"`, `"eye_l"`): the model's projection of that
/// region is compared with this mask.
#[derive(Clone, Debug, PartialEq)]
pub struct FeatureMask {
    pub name: String,
    pub mask: Mask,
}

/// One reference view: silhouette mask + world mapping + landmarks + feature masks.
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
    /// Named feature masks (same pixel grid as `mask`).
    pub feature_masks: Vec<FeatureMask>,
    /// RGB8 pixels of the source image (`width * height * 3`), used by the
    /// textured render (projected colours). `None` for synthetic references.
    pub rgb: Option<Vec<u8>>,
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

    /// Feature mask with the given name, if attached.
    pub fn feature_mask(&self, name: &str) -> Option<&Mask> {
        self.feature_masks
            .iter()
            .find(|f| f.name == name)
            .map(|f| &f.mask)
    }

    /// Reference colour at pixel coordinates `(px, py)`: bilinear sample of
    /// the stored RGB pixels. `None` outside the image, outside the reference
    /// silhouette, or when no RGB pixels were stored.
    pub fn colour_at(&self, px: f32, py: f32) -> Option<[u8; 3]> {
        let rgb = self.rgb.as_ref()?;
        let (w, h) = (self.width, self.height);
        if w == 0 || h == 0 || rgb.len() != w * h * 3 || !px.is_finite() || !py.is_finite() {
            return None;
        }
        let ix = px.floor() as i32;
        let iy = py.floor() as i32;
        if ix < 0 || iy < 0 || ix >= w as i32 || iy >= h as i32 {
            return None;
        }
        if !self.mask.get(ix as usize, iy as usize) {
            return None;
        }
        let x = (px - 0.5).clamp(0.0, (w - 1) as f32);
        let y = (py - 0.5).clamp(0.0, (h - 1) as f32);
        let x0 = x.floor() as usize;
        let y0 = y.floor() as usize;
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let (fx, fy) = (x - x0 as f32, y - y0 as f32);
        let at = |xx: usize, yy: usize, c: usize| rgb[(yy * w + xx) * 3 + c] as f32;
        let mut out = [0u8; 3];
        for (c, slot) in out.iter_mut().enumerate() {
            let top = at(x0, y0, c) * (1.0 - fx) + at(x1, y0, c) * fx;
            let bot = at(x0, y1, c) * (1.0 - fx) + at(x1, y1, c) * fx;
            *slot = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
        }
        Some(out)
    }
}

/// Colour of the reference image at the orthographic projection of world
/// point `p` (see [`RefImage::colour_at`]).
pub fn projected_colour(r: &RefImage, p: Vec3) -> Option<[u8; 3]> {
    let [px, py] = r.world_to_pixel(p)?;
    r.colour_at(px, py)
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
            feature_masks: Vec::new(),
            rgb: None,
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

    /// Removes a reference by id; returns `true` when it existed.
    pub fn remove(&mut self, id: u32) -> bool {
        let before = self.refs.len();
        self.refs.retain(|r| r.id != id);
        self.refs.len() != before
    }

    /// Replaces (or adds) a landmark on a reference (matched by name).
    /// Returns the new count, or `None` for an unknown reference or a full
    /// landmark list (100 entries, which is never reached for a replace).
    pub fn set_landmark(&mut self, id: u32, landmark: Landmark) -> Option<usize> {
        let r = self.get_mut(id)?;
        if let Some(l) = r.landmarks.iter_mut().find(|l| l.name == landmark.name) {
            *l = landmark;
        } else {
            if r.landmarks.len() >= 100 {
                return None;
            }
            r.landmarks.push(landmark);
        }
        Some(r.landmarks.len())
    }

    /// Stores RGB8 pixels (`width * height * 3`) for the reference's textured
    /// render. Returns `false` for an unknown reference.
    pub fn set_rgb(&mut self, id: u32, rgb: Vec<u8>) -> bool {
        match self.get_mut(id) {
            Some(r) => {
                r.rgb = Some(rgb);
                true
            }
            None => false,
        }
    }

    /// Replaces (or adds) a named feature mask on a reference. Returns the
    /// number of feature masks, or `None` for an unknown reference or a full
    /// list (16 masks, which is never reached for a replace).
    pub fn set_feature_mask(&mut self, id: u32, name: &str, mask: Mask) -> Option<usize> {
        let r = self.get_mut(id)?;
        if let Some(f) = r.feature_masks.iter_mut().find(|f| f.name == name) {
            f.mask = mask;
        } else {
            if r.feature_masks.len() >= 16 {
                return None;
            }
            r.feature_masks.push(FeatureMask {
                name: name.to_string(),
                mask,
            });
        }
        Some(r.feature_masks.len())
    }
}
