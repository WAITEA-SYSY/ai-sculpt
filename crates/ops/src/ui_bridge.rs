//! Shared chat inbox between the visual UI (browser) and the MCP agent.
//!
//! The inbox lives in `<out>/ui_inbox.json` so that several processes can use
//! it: the UI HTTP server (bound by one MCP worker or by `sculpt ui` /
//! `ai-sculpt-gui`) and every MCP worker that handles agent tool calls all
//! point at the same `--out` directory. Writes take a small lock file and are
//! committed by atomic rename, so readers never see a partial file.
//!
//! The UI posts user comments (with an optional selection of a region or a
//! sphere around a surface point). The agent reads them through the
//! `ui_messages` MCP tool and answers with `ui_reply`; the browser polls the
//! same inbox to show the dialogue.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// One chat message of the UI bridge.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UiMessage {
    pub id: u32,
    /// `"user"` (from the browser) or `"assistant"` (from `ui_reply`).
    pub role: String,
    pub text: String,
    pub ts_ms: u64,
    /// Document revision the message refers to.
    pub rev: u32,
    /// Selection attached by the user: `{kind:"region", region, region_id}` or
    /// `{kind:"sphere", point_mm:[x,y,z], radius_mm}` (plus the surface point).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection: Option<Value>,
    /// Name of the agent that wrote an assistant reply (e.g. the built-in
    /// studio agent's model label); `None` for external MCP replies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    /// True once an assistant reply has answered this user message.
    #[serde(default)]
    pub answered: bool,
}

impl UiMessage {
    pub fn to_json(&self) -> Value {
        let mut v = json!({
            "id": self.id,
            "role": self.role,
            "text": self.text,
            "ts_ms": self.ts_ms,
            "rev": self.rev,
            "answered": self.answered,
        });
        if let Some(sel) = &self.selection {
            v["selection"] = sel.clone();
        }
        if let Some(agent) = &self.agent {
            v["agent"] = json!(agent);
        }
        v
    }
}

#[derive(Default, Serialize, Deserialize)]
struct Inbox {
    next_id: u32,
    messages: Vec<UiMessage>,
}

/// Path of the shared inbox JSON inside an output directory.
pub fn inbox_file(out_dir: &Path) -> PathBuf {
    out_dir.join("ui_inbox.json")
}

fn lock_file(out_dir: &Path) -> PathBuf {
    out_dir.join("ui_inbox.lock")
}

/// Runs `f` on the inbox under a small file lock, then atomically rewrites the
/// JSON. Missing or unreadable files are treated as an empty inbox.
fn with_inbox<T>(out_dir: &Path, f: impl FnOnce(&mut Inbox) -> T) -> T {
    let _ = fs::create_dir_all(out_dir);
    // Acquire the lock (create_new); steal stale locks older than 5 s.
    let lock = lock_file(out_dir);
    let start = Instant::now();
    loop {
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock)
        {
            Ok(_) => break,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                let stale = fs::metadata(&lock)
                    .and_then(|m| m.modified())
                    .ok()
                    .and_then(|t| t.elapsed().ok())
                    .is_some_and(|d| d > Duration::from_secs(5));
                if stale || start.elapsed() > Duration::from_secs(2) {
                    let _ = fs::remove_file(&lock);
                    if start.elapsed() > Duration::from_secs(3) {
                        break;
                    }
                } else {
                    std::thread::sleep(Duration::from_millis(4));
                }
            }
            Err(_) => break,
        }
    }
    let file = inbox_file(out_dir);
    let mut inbox: Inbox = fs::read_to_string(&file)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    if inbox.next_id == 0 {
        inbox.next_id = inbox.messages.iter().map(|m| m.id).max().unwrap_or(0) + 1;
    }
    let out = f(&mut inbox);
    let tmp = out_dir.join(format!("ui_inbox.tmp.{}", std::process::id()));
    if let Ok(text) = serde_json::to_string(&inbox)
        && fs::write(&tmp, text).is_ok()
    {
        let _ = fs::rename(&tmp, &file);
    }
    let _ = fs::remove_file(&lock);
    out
}

fn read_only(out_dir: &Path) -> Inbox {
    let file = inbox_file(out_dir);
    let mut inbox: Inbox = fs::read_to_string(&file)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    if inbox.next_id == 0 {
        inbox.next_id = inbox.messages.iter().map(|m| m.id).max().unwrap_or(0) + 1;
    }
    inbox
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Posts a user message from the UI. Returns the stored message.
pub fn post_user(out_dir: &Path, text: &str, selection: Option<Value>, rev: u32) -> UiMessage {
    with_inbox(out_dir, |inbox| {
        let id = inbox.next_id;
        inbox.next_id += 1;
        let msg = UiMessage {
            id,
            role: "user".to_string(),
            text: text.to_string(),
            ts_ms: now_ms(),
            rev,
            selection,
            agent: None,
            answered: false,
        };
        inbox.messages.push(msg.clone());
        msg
    })
}

/// Posts an assistant reply. Marks pending user messages (up to `to`, or all
/// unanswered ones when `to` is `None`) as answered. Returns the stored reply
/// and how many user messages it answered.
pub fn post_reply(out_dir: &Path, text: &str, to: Option<u32>, rev: u32) -> (UiMessage, u32) {
    post_reply_by(out_dir, text, to, rev, None)
}

/// [`post_reply`] with the name of the agent that produced the reply (shown
/// in the chat next to the reply; `None` = external MCP agent).
pub fn post_reply_by(
    out_dir: &Path,
    text: &str,
    to: Option<u32>,
    rev: u32,
    agent: Option<&str>,
) -> (UiMessage, u32) {
    with_inbox(out_dir, |inbox| {
        let mut answered = 0u32;
        for m in inbox.messages.iter_mut() {
            if m.role == "user" && !m.answered && to.is_none_or(|limit| m.id <= limit) {
                m.answered = true;
                answered += 1;
            }
        }
        let id = inbox.next_id;
        inbox.next_id += 1;
        let msg = UiMessage {
            id,
            role: "assistant".to_string(),
            text: text.to_string(),
            ts_ms: now_ms(),
            rev,
            selection: None,
            agent: agent.map(str::to_string),
            answered: false,
        };
        inbox.messages.push(msg.clone());
        (msg, answered)
    })
}

/// Messages with `id > after` (all messages when `after == 0`).
pub fn messages_after(out_dir: &Path, after: u32) -> Vec<UiMessage> {
    read_only(out_dir)
        .messages
        .into_iter()
        .filter(|m| m.id > after)
        .collect()
}

/// Unanswered user messages.
pub fn pending(out_dir: &Path) -> Vec<UiMessage> {
    read_only(out_dir)
        .messages
        .into_iter()
        .filter(|m| m.role == "user" && !m.answered)
        .collect()
}

/// Id of the last message (0 when empty).
pub fn last_id(out_dir: &Path) -> u32 {
    read_only(out_dir)
        .messages
        .last()
        .map(|m| m.id)
        .unwrap_or(0)
}

/// Total number of messages.
pub fn total(out_dir: &Path) -> usize {
    read_only(out_dir).messages.len()
}

/// Clears the inbox (tests).
pub fn reset(out_dir: &Path) {
    let _ = fs::remove_file(inbox_file(out_dir));
}
