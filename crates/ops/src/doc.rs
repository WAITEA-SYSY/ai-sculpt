//! Document and copy-on-write revision history.

use std::time::{SystemTime, UNIX_EPOCH};

use sculpt_refs::RefStore;
use sculpt_sdf::Grid;

use crate::OpsError;
use crate::cache::{RevCache, SharedCache};
use crate::criteria::Criterion;
use crate::diff::{DeltaSummary, delta_summary};

pub type RevId = u32;
pub type Mm = f32;

/// Milliseconds since the Unix epoch (0 if the clock is before the epoch).
pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// What produced a revision: tool name, a short human summary and the delta
/// against the parent revision.
#[derive(Clone, Debug)]
pub struct OpRecord {
    /// Tool name (`"init"`, `"add_primitive"`, `"inflate"`, `"rollback"`, ...).
    pub tool: String,
    /// Human-readable description (Russian in user-facing summaries).
    pub summary: String,
    /// Metrics change relative to the parent revision, when there is one.
    pub delta: Option<DeltaSummary>,
}

impl OpRecord {
    pub fn new(tool: impl Into<String>, summary: impl Into<String>) -> Self {
        Self {
            tool: tool.into(),
            summary: summary.into(),
            delta: None,
        }
    }
}

/// One node of the revision DAG. The grid is a cheap COW snapshot.
pub struct Revision {
    pub id: RevId,
    pub parent: Option<RevId>,
    pub op: OpRecord,
    pub grid: Grid,
    pub created_ms: u64,
}

/// A history entry as returned by [`Document::history`].
#[derive(Clone, Debug)]
pub struct HistoryEntry {
    pub rev: RevId,
    pub parent: Option<RevId>,
    pub tool: String,
    pub summary: String,
    pub delta: Option<DeltaSummary>,
}

/// The sculpting document: an append-only DAG of revisions plus the current
/// head (which may point at any node, e.g. after a checkout).
pub struct Document {
    revs: Vec<Revision>,
    current: RevId,
    /// Acceptance criteria, checked by [`crate::criteria::criteria_check`].
    pub criteria: Vec<Criterion>,
    /// Reference views (silhouettes, landmarks) for fitting and criteria.
    pub refs: RefStore,
    /// Per-revision cache of derived geometry (mesh, index, metrics).
    pub(crate) cache: SharedCache,
}

impl Document {
    /// Creates a document with revision 0: an empty grid at cell size `h` mm
    /// and band half-width `band_cells` cells.
    pub fn new(h: f32, band_cells: f32) -> Self {
        let grid = Grid::new(h, band_cells);
        Self {
            revs: vec![Revision {
                id: 0,
                parent: None,
                op: OpRecord::new("init", "пустой документ"),
                grid,
                created_ms: now_ms(),
            }],
            current: 0,
            criteria: Vec::new(),
            refs: RefStore::new(),
            cache: std::cell::RefCell::new(RevCache::default()),
        }
    }

    /// Creates a document whose revision 0 already holds `grid`.
    pub fn from_grid(grid: Grid) -> Self {
        Self {
            revs: vec![Revision {
                id: 0,
                parent: None,
                op: OpRecord::new("init", "загруженное состояние"),
                grid,
                created_ms: now_ms(),
            }],
            current: 0,
            criteria: Vec::new(),
            refs: RefStore::new(),
            cache: std::cell::RefCell::new(RevCache::default()),
        }
    }

    /// Id of the current revision.
    pub fn current_id(&self) -> RevId {
        self.current
    }

    pub fn current(&self) -> &Revision {
        &self.revs[self.current as usize]
    }

    /// Grid of the current revision.
    pub fn grid(&self) -> &Grid {
        &self.current().grid
    }

    pub fn revision(&self, rev: RevId) -> Result<&Revision, OpsError> {
        self.revs
            .get(rev as usize)
            .ok_or(OpsError::UnknownRevision(rev))
    }

    /// Grid of an arbitrary revision.
    pub fn grid_of(&self, rev: RevId) -> Result<&Grid, OpsError> {
        Ok(&self.revision(rev)?.grid)
    }

    /// All revisions in creation order (index == [`RevId`]).
    pub fn revisions(&self) -> &[Revision] {
        &self.revs
    }

    /// Number of revisions (including the initial one).
    pub fn len(&self) -> usize {
        self.revs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.revs.is_empty()
    }

    /// Appends `grid` as a child of the current revision and makes it current.
    ///
    /// The delta against the parent (volume, volume change and IoU) is
    /// computed here and stored in the revision's [`OpRecord`]. The parent's
    /// `Arc`s are only shared, never mutated: blocks not touched by the edit
    /// remain the same allocations in both revisions.
    pub fn commit(
        &mut self,
        tool: impl Into<String>,
        summary: impl Into<String>,
        grid: Grid,
    ) -> RevId {
        let parent_id = self.current;
        let delta = delta_summary(&self.revs[parent_id as usize].grid, &grid);
        let mut op = OpRecord::new(tool, summary);
        op.delta = Some(delta);
        let id = self.revs.len() as RevId;
        self.revs.push(Revision {
            id,
            parent: Some(parent_id),
            op,
            grid,
            created_ms: now_ms(),
        });
        self.current = id;
        id
    }

    /// Rolls the document back to the state of `target` by appending a new
    /// child of the current revision with `target`'s grid. History is kept:
    /// nothing is deleted, and the new head shares all of `target`'s blocks.
    pub fn rollback(&mut self, target: RevId) -> Result<RevId, OpsError> {
        let (grid, target_tool) = {
            let t = self.revision(target)?;
            (t.grid.clone(), t.op.tool.clone())
        };
        let summary = format!("откат к ревизии {target} (состояние после «{target_tool}»)");
        Ok(self.commit("rollback", summary, grid))
    }

    /// Moves the head to an existing revision without creating a new one.
    /// The next [`commit`](Self::commit) will start a new branch from there.
    pub fn checkout(&mut self, rev: RevId) -> Result<(), OpsError> {
        self.revision(rev)?;
        self.current = rev;
        Ok(())
    }

    /// Direct children of `rev` in creation order.
    pub fn children(&self, rev: RevId) -> Vec<RevId> {
        self.revs
            .iter()
            .filter(|r| r.parent == Some(rev))
            .map(|r| r.id)
            .collect()
    }

    /// Revision ids from `rev` up to the root, newest first.
    pub fn lineage(&self, rev: RevId) -> Result<Vec<RevId>, OpsError> {
        let mut out = Vec::new();
        let mut cur = Some(rev);
        while let Some(id) = cur {
            let r = self.revision(id)?;
            out.push(id);
            cur = r.parent;
        }
        Ok(out)
    }

    /// True if `ancestor` is `rev` itself or one of its parents.
    pub fn is_ancestor(&self, ancestor: RevId, rev: RevId) -> bool {
        let mut cur = Some(rev);
        while let Some(id) = cur {
            if id == ancestor {
                return true;
            }
            cur = self.revs.get(id as usize).and_then(|r| r.parent);
        }
        false
    }

    /// Lineage of the current revision, newest first, optionally limited.
    pub fn history(&self, limit: Option<usize>) -> Vec<HistoryEntry> {
        let mut out = Vec::new();
        let mut cur = Some(self.current);
        while let Some(id) = cur {
            if let Some(limit) = limit
                && out.len() >= limit
            {
                break;
            }
            let Some(r) = self.revs.get(id as usize) else {
                break;
            };
            out.push(HistoryEntry {
                rev: r.id,
                parent: r.parent,
                tool: r.op.tool.clone(),
                summary: r.op.summary.clone(),
                delta: r.op.delta,
            });
            cur = r.parent;
        }
        out
    }
}
