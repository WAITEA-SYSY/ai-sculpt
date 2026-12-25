//! Single-point probe of the field.

use glam::Vec3;
use sculpt_sdf::Grid;

/// Result of probing the field at a point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProbeResult {
    pub inside: bool,
    /// Signed distance in mm; clamped to `±band_mm` beyond the narrow band.
    pub phi_mm: f32,
    /// True when the point lies beyond the narrow band, so `phi_mm` is the
    /// conservative clamp value (`±band_mm`) rather than an exact distance.
    pub far: bool,
    /// Region id of the material at the point (0 for empty space or body).
    pub region: u16,
    /// True when the point is inside a locked region.
    pub locked: bool,
}

/// Probes the field at `point` (mm, object space).
pub fn probe(grid: &Grid, point: Vec3) -> ProbeResult {
    let phi = grid.sample(point);
    let band = grid.band_mm();
    let far = phi.abs() >= band * (1.0 - 1e-4);
    let c = (point / grid.h).floor().as_ivec3();
    let region = grid.label_at(c);
    let inside = phi < 0.0;
    ProbeResult {
        inside,
        phi_mm: phi,
        far,
        region,
        locked: inside && grid.region_is_locked(region),
    }
}
