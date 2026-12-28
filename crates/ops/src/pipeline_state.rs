//! Shared pipeline manager for the command registry and the studio UI server.
//!
//! The manager is process-global and bound to the first `<out>` directory it is asked for, so the
//! MCP commands and the studio's `/api/pipeline/*` endpoints share one job queue and one GPU slot.

use std::path::Path;
use std::sync::{Arc, OnceLock};

use sculpt_pipeline::PipelineManager;

static MANAGER: OnceLock<Arc<PipelineManager>> = OnceLock::new();

/// Returns the process-wide pipeline manager bound to `out_dir`.
pub fn manager(out_dir: &Path) -> Arc<PipelineManager> {
    MANAGER
        .get_or_init(|| PipelineManager::new(out_dir))
        .clone()
}
