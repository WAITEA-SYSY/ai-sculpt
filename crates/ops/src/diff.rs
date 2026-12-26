//! Revision-level diffing: the grid metrics live in `sculpt_measure::diff`,
//! this module adds the revision lookup.

pub use sculpt_measure::diff::{
    DeltaSummary, DiffSummary, changed_region, delta_summary, diff_grids,
};

use crate::{Document, OpsError, RevId};

/// Compares revision `a` with revision `b` of the same document.
pub fn diff_revs(doc: &Document, a: RevId, b: RevId) -> Result<DiffSummary, OpsError> {
    doc.diff_revs(a, b)
}
