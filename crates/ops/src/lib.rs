//! `sculpt-ops` вЂ” document layer for ai-sculpt.
//!
//! * [`Document`] keeps the revision DAG: every commit appends a child of the
//!   current revision, [`Document::rollback`] and [`Document::checkout`] never
//!   rewrite history, they only add or move the head.
//! * Revisions share storage: a [`Grid`](sculpt_sdf::Grid) clone is O(1)
//!   (`Arc` + `im` maps) and edits only replace the blocks they touched, so old
//!   revisions stay cheap.
//! * [`diff`] compares grids and revisions: IoU, volume delta, surface
//!   distances and the changed bounds (metrics live in `sculpt-measure`).
//! * [`criteria`] is the acceptance-criteria engine: the only source of PASS.

pub mod cache;
pub mod criteria;
pub mod diff;
pub mod doc;
pub mod library;
pub mod pipeline_state;
pub mod registry;
pub mod ui_bridge;

pub use cache::{CacheStats, MAX_CACHED_REVS};
pub use criteria::{CheckResult, CmpOp, Criterion, criteria_check, criteria_set};
pub use diff::{DeltaSummary, DiffSummary, changed_region, delta_summary, diff_grids, diff_revs};
pub use doc::{Document, HistoryEntry, OpRecord, RevId, Revision, now_ms};
pub use pipeline_state as pipeline;
pub use registry::{Response, Session, ToolError, ToolInfo, ToolKind, dispatch, list_tools};
pub use sculpt_measure::SurfaceIndex;
pub use ui_bridge as ui;

/// Errors returned by document-level operations.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum OpsError {
    #[error("unknown revision {0}")]
    UnknownRevision(RevId),
}
