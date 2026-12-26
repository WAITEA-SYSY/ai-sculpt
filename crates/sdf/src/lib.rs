//! `sculpt-sdf` — sparse narrow-band signed distance field geometry kernel.
//!
//! * [`Grid`] stores band blocks (16³ cells, i16 distances) and a solid bitset.
//! * [`Primitive`] provides analytic SDFs (sphere, ellipsoid, box, capsule).
//! * [`Grid::extract_mesh`] builds a watertight Dual Contouring mesh.
//! * CSG (`combine_primitive`), fast-sweeping redistance and sculpt edits
//!   (`inflate`, `smooth`, `stroke`, `grab`, `warp`, `deform`, `symmetrize`)
//!   work on a region of interest and keep untouched blocks shared via `Arc`.
//!
//! Sign convention: `phi < 0` inside, `phi > 0` outside, millimetres.

pub mod block;
pub mod csg;
pub mod edit;
pub mod export;
pub mod field_io;
pub mod grid;
pub mod mesh;
pub mod primitive;
pub mod redistance;
pub mod region;
pub mod regions_ops;
pub mod view;

pub use block::{BS, BS3, BandBlock, BitGrid, BlockKey};
pub use csg::Combine;
pub use edit::{DeformKind, EditStats, Selector, StrokeKind};
pub use grid::{Grid, GridStats, RasterStats};
pub use mesh::Mesh;
pub use primitive::{Aabb, Primitive};
pub use region::{Region, RegionStyle, default_regions, region_in_subtree, region_locked};
pub use view::{FastMap, GridView, KeyHasher, LocalChunk};

/// Errors returned by hard-locked or invalid operations.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SdfError {
    #[error("region '{region}' is locked: {op} cannot modify it")]
    Locked { op: &'static str, region: String },
    #[error("region '{0}' not found")]
    RegionNotFound(String),
}
