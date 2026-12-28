//! Pipeline orchestrator for ai-sculpt: photo -> 3D jobs.
//!
//! * [`models`] — manifest of the neural weights the pipeline needs, where they live and whether
//!   they are present;
//! * [`neuro`] — client of the Python worker process (one job per process, JSON lines over stdio);
//! * [`job`] — job queue with a single GPU slot, progress, cancellation and persistence;
//! * [`refine`] — smooth silhouette refinement of the worker's raw field (coarse + fine cage passes);
//! * [`paint`] — photo colour projection (albedo, region styles, palette, accuracy) and the
//!   evidence map (confirmed / disputed / synthetic / hidden per surface cell + view bitmasks);
//! * [`photo`] — the `photo_to_3d` job: prepare the worker request, relay progress, publish the
//!   resulting model (`.field` in the library, GLB, previews, evidence sidecar, report).
//!
//! The Rust side owns the pipeline state and the deterministic post-processing; heavy neural
//! inference runs in the worker process (see `tools/worker/sculpt_worker.py`).

pub mod job;
pub mod models;
pub mod neuro;
pub mod paint;
pub mod photo;
pub mod refine;

pub use job::{Job, JobArtifact, JobStatus, PipelineManager, StageEvent, now_ms};
pub use models::{Manifest, ModelEntry, ModelFile, ModelStatus};
pub use neuro::{WorkerConfig, WorkerHello, WorkerLine};

/// Errors of the pipeline layer.
#[derive(Debug, thiserror::Error)]
pub enum PipelineError {
    #[error("cancelled")]
    Cancelled,
    #[error("worker: {0}")]
    Worker(String),
    #[error("config: {0}")]
    Config(String),
    #[error("worker is not available: {0}")]
    Unavailable(String),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, PipelineError>;
