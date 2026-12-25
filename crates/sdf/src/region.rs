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
