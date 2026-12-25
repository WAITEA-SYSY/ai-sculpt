//! `sculpt-sdf` — sparse narrow-band signed distance field geometry kernel.
//!
//! * [`Grid`] stores band blocks (16³ cells, i16 distances) and a solid bitset.
//! * [`Primitive`] provides analytic SDFs (sphere, ellipsoid, box, capsule).
//! * [`Grid::extract_mesh`] builds a watertight Dual Contouring mesh.
//!
//! Sign convention: `phi < 0` inside, `phi > 0` outside, millimetres.

pub mod block;
pub mod export;
pub mod grid;
pub mod mesh;
pub mod primitive;

pub use block::{BS, BS3, BandBlock, BitGrid, BlockKey};
pub use grid::{Grid, GridStats, RasterStats};
pub use mesh::Mesh;
pub use primitive::{Aabb, Primitive};
