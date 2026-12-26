//! Regions, labels and locks.

use serde::{Deserialize, Serialize};

/// A named, possibly locked region of the sculpt. Region 0 is always `body`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Region {
    pub id: u16,
    pub name: String,
    pub parent: Option<u16>,
    pub locked: bool,
}

impl Region {
    pub fn body() -> Self {
        Self {
            id: 0,
            name: "body".to_string(),
            parent: None,
            locked: false,
        }
    }
}

/// Surface look of a region: sRGB colour plus PBR factors. Stored in the grid
/// (`Grid::styles`) and persisted in `.field` files.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RegionStyle {
    /// sRGB colour, 0..=255 per channel.
    pub color: [u8; 3],
    /// Roughness 0..=1 (0 = glossy, 1 = matte).
    pub roughness: f32,
    /// Metalness 0..=1.
    pub metalness: f32,
}

impl RegionStyle {
    /// A style with roughness and metalness clamped to 0..=1.
    pub fn new(color: [u8; 3], roughness: f32, metalness: f32) -> Self {
        Self {
            color,
            roughness: roughness.clamp(0.0, 1.0),
            metalness: metalness.clamp(0.0, 1.0),
        }
    }

    /// `#rrggbb` (lowercase) of the colour.
    pub fn hex(&self) -> String {
        format!(
            "#{:02x}{:02x}{:02x}",
            self.color[0], self.color[1], self.color[2]
        )
    }

    /// Parses `#rrggbb` / `rrggbb`. Returns `None` on a malformed string.
    pub fn parse_hex(s: &str) -> Option<[u8; 3]> {
        let h = s.trim().trim_start_matches('#');
        if h.len() != 6 || !h.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let c = |i: usize| u8::from_str_radix(&h[i..i + 2], 16).ok();
        Some([c(0)?, c(2)?, c(4)?])
    }

    /// Default look by region name, so un-styled models still read well:
    /// teeth ivory, eyes white, tongue red, mouth dark, rays/horn golden,
    /// body orange, anything else picks a colour from a fixed palette.
    pub fn default_for(name: &str) -> Self {
        let n = name.to_ascii_lowercase();
        let has = |keys: &[&str]| keys.iter().any(|k| n.contains(k));
        if has(&["tooth", "teeth"]) {
            return Self::new([244, 240, 228], 0.35, 0.0);
        }
        if has(&["tongue"]) {
            return Self::new([214, 74, 82], 0.45, 0.0);
        }
        if has(&["eye", "pupil"]) {
            return Self::new([250, 250, 252], 0.22, 0.0);
        }
        if has(&["mouth", "cavity"]) {
            return Self::new([64, 30, 32], 0.75, 0.0);
        }
        if has(&["horn", "spike", "ray", "cone"]) {
            return Self::new([244, 170, 62], 0.42, 0.08);
        }
        if n.is_empty() || has(&["body", "base"]) {
            return Self::new([240, 138, 46], 0.58, 0.0);
        }
        // Stable pseudo-random pick from a small palette by name hash.
        const PALETTE: [[u8; 3]; 8] = [
            [110, 170, 220],
            [130, 200, 140],
            [225, 120, 170],
            [170, 140, 220],
            [235, 205, 95],
            [95, 195, 200],
            [235, 130, 90],
            [180, 180, 190],
        ];
        let mut h: u32 = 2166136261;
        for b in name.bytes() {
            h ^= b as u32;
            h = h.wrapping_mul(16777619);
        }
        Self::new(PALETTE[(h as usize) % PALETTE.len()], 0.55, 0.0)
    }
}

/// Default region table: only `body`.
pub fn default_regions() -> Vec<Region> {
    vec![Region::body()]
}

/// True if `id` is `root` or a descendant of `root` in the region hierarchy.
pub fn region_in_subtree(regions: &[Region], id: u16, root: u16) -> bool {
    let mut cur = Some(id);
    let mut guard = 0;
    while let Some(c) = cur {
        if c == root {
            return true;
        }
        if c == 0 || guard > regions.len() {
            return false;
        }
        cur = regions.get(c as usize).and_then(|r| r.parent);
        guard += 1;
    }
    false
}

/// True if `id` or any of its ancestors is locked.
pub fn region_locked(regions: &[Region], id: u16) -> bool {
    let mut cur = Some(id);
    let mut guard = 0;
    while let Some(c) = cur {
        match regions.get(c as usize) {
            Some(r) if r.locked => return true,
            Some(r) => cur = r.parent,
            None => return false,
        }
        guard += 1;
        if guard > regions.len() + 1 {
            return false;
        }
    }
    false
}
