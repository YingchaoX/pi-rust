use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize, Serializer};
use serde_json::Value;
use tokio::io::AsyncWriteExt;
use tokio::sync::Mutex;
use uuid::Uuid;

use crate::model::ThinkingLevel;
use crate::protocol::{Message, Usage, now_ms};

pub const CURRENT_SESSION_VERSION: u32 = 3;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionHeader {
    #[serde(rename = "type")]
    pub kind: String,
    pub version: u32,
    pub id: String,
    pub timestamp: String,
    pub cwd: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_session: Option<String>,
}

impl SessionHeader {
    fn new(cwd: &Path, parent_session: Option<String>) -> Self {
        Self {
            kind: "session".into(),
            version: CURRENT_SESSION_VERSION,
            id: uuid_v7().to_string(),
            timestamp: now_iso(),
            cwd: cwd.to_string_lossy().into_owned(),
            parent_session,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionEntry {
    pub id: String,
    pub parent_id: Option<String>,
    pub timestamp: String,
    #[serde(flatten)]
    pub payload: SessionPayload,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "type",
    rename_all = "snake_case",
    rename_all_fields = "camelCase"
)]
pub enum SessionPayload {
    Message {
        message: Message,
    },
    ThinkingLevelChange {
        thinking_level: ThinkingLevel,
    },
    ModelChange {
        provider: String,
        model_id: String,
    },
    Compaction {
        summary: String,
        tokens_before: u64,
        first_kept_entry_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        details: Option<Value>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        usage: Option<Usage>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        from_hook: bool,
    },
    BranchSummary {
        from_id: String,
        summary: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        details: Option<Value>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        usage: Option<Usage>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        from_hook: bool,
    },
    Custom {
        custom_type: String,
        #[serde(default)]
        data: Value,
    },
    CustomMessage {
        custom_type: String,
        content: Value,
        #[serde(default)]
        details: Value,
        display: bool,
    },
    Label {
        target_id: String,
        label: Option<String>,
    },
    SessionInfo {
        name: Option<String>,
    },
    Unknown {
        raw: Value,
    },
}

impl Serialize for SessionEntry {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut value = match &self.payload {
            SessionPayload::Unknown { raw } => raw.clone(),
            SessionPayload::Message { message } => serde_json::json!({
                "type": "message",
                "message": crate::protocol::wire_message(message, None)
                    .map_err(serde::ser::Error::custom)?,
            }),
            payload => serde_json::to_value(payload).map_err(serde::ser::Error::custom)?,
        };
        let object = value
            .as_object_mut()
            .ok_or_else(|| serde::ser::Error::custom("session entry payload must be an object"))?;
        object.insert("id".into(), Value::String(self.id.clone()));
        object.insert(
            "parentId".into(),
            self.parent_id.clone().map_or(Value::Null, Value::String),
        );
        object.insert("timestamp".into(), Value::String(self.timestamp.clone()));
        value.serialize(serializer)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SessionError {
    #[error("session I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid session JSONL: {0}")]
    Invalid(String),
    #[error("Session cwd does not exist: {0}")]
    MissingCwd(String),
}

#[async_trait]
pub trait SessionStore: Send + Sync {
    async fn entries(&self) -> Result<Vec<SessionEntry>, SessionError>;
    async fn append(&self, payload: SessionPayload) -> Result<SessionEntry, SessionError>;
    async fn set_leaf(&self, id: Option<String>) -> Result<(), SessionError>;
    async fn leaf(&self) -> Result<Option<String>, SessionError>;
    fn header(&self) -> Option<SessionHeader> {
        None
    }
    fn path(&self) -> Option<&Path> {
        None
    }

    async fn branch(&self) -> Result<Vec<SessionEntry>, SessionError> {
        let entries = self.entries().await?;
        let leaf = self
            .leaf()
            .await?
            .or_else(|| entries.last().map(|entry| entry.id.clone()));
        branch_at(&entries, leaf.as_deref())
    }

    async fn build_context(&self) -> Result<Vec<Message>, SessionError> {
        let branch = self.branch().await?;
        let latest = branch
            .iter()
            .rposition(|entry| matches!(entry.payload, SessionPayload::Compaction { .. }));
        let mut messages = Vec::new();
        if let Some(index) = latest {
            let SessionPayload::Compaction {
                ref summary,
                tokens_before,
                ref first_kept_entry_id,
                ..
            } = branch[index].payload
            else {
                unreachable!()
            };
            messages.push(Message::CompactionSummary {
                summary: summary.clone(),
                tokens_before,
                timestamp: iso_to_ms(&branch[index].timestamp),
            });
            let keep = branch
                .iter()
                .position(|entry| entry.id == first_kept_entry_id.as_str())
                .unwrap_or(index + 1);
            for entry in &branch[keep..index] {
                if let SessionPayload::Message { message } = &entry.payload
                    && let Some(message) = context_message(message.clone())
                {
                    messages.push(message);
                }
            }
            for entry in &branch[index + 1..] {
                match &entry.payload {
                    SessionPayload::Message { message } => {
                        if let Some(message) = context_message(message.clone()) {
                            messages.push(message);
                        }
                    }
                    SessionPayload::CustomMessage { content, .. } => {
                        if let Some(message) = custom_context_message(content, &entry.timestamp) {
                            messages.push(message);
                        }
                    }
                    SessionPayload::BranchSummary { summary, .. } => {
                        messages.push(Message::CompactionSummary {
                            summary: summary.clone(),
                            tokens_before: 0,
                            timestamp: iso_to_ms(&entry.timestamp),
                        })
                    }
                    _ => {}
                }
            }
        } else {
            for entry in branch {
                match entry.payload {
                    SessionPayload::Message { message } => {
                        if let Some(message) = context_message(message) {
                            messages.push(message);
                        }
                    }
                    SessionPayload::CustomMessage { content, .. } => {
                        if let Some(message) = custom_context_message(&content, &entry.timestamp) {
                            messages.push(message);
                        }
                    }
                    SessionPayload::BranchSummary { summary, .. } => {
                        messages.push(Message::CompactionSummary {
                            summary,
                            tokens_before: 0,
                            timestamp: iso_to_ms(&entry.timestamp),
                        })
                    }
                    _ => {}
                }
            }
        }
        Ok(messages)
    }
}

fn context_message(message: Message) -> Option<Message> {
    match message {
        Message::BashExecution {
            command,
            output,
            exit_code,
            cancelled,
            truncated,
            full_output_path,
            timestamp,
            exclude_from_context,
        } => {
            if exclude_from_context {
                return None;
            }
            let mut text = format!("Ran `{command}`\n");
            if output.is_empty() {
                text.push_str("(no output)");
            } else {
                text.push_str(&format!("```\n{output}\n```"));
            }
            if cancelled {
                text.push_str("\n\n(command cancelled)");
            } else if exit_code.is_some_and(|code| code != 0) {
                text.push_str(&format!(
                    "\n\nCommand exited with code {}",
                    exit_code.unwrap_or_default()
                ));
            }
            if truncated && let Some(path) = full_output_path {
                text.push_str(&format!("\n\n[Output truncated. Full output: {path}]"));
            }
            Some(Message::User {
                content: vec![crate::protocol::UserContent::Text { text }],
                timestamp,
            })
        }
        message => Some(message),
    }
}

fn custom_context_message(content: &Value, timestamp: &str) -> Option<Message> {
    let text = if let Some(text) = content.as_str() {
        text.to_owned()
    } else {
        content
            .as_array()?
            .iter()
            .filter(|block| block.get("type").and_then(Value::as_str) == Some("text"))
            .filter_map(|block| block.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n")
    };
    (!text.is_empty()).then(|| Message::User {
        content: vec![crate::protocol::UserContent::Text { text }],
        timestamp: iso_to_ms(timestamp),
    })
}

#[derive(Debug)]
pub struct MemorySession {
    header: SessionHeader,
    entries: Mutex<Vec<SessionEntry>>,
    leaf: Mutex<Option<String>>,
}

impl Default for MemorySession {
    fn default() -> Self {
        Self {
            header: SessionHeader::new(Path::new("."), None),
            entries: Mutex::new(Vec::new()),
            leaf: Mutex::new(None),
        }
    }
}

#[async_trait]
impl SessionStore for MemorySession {
    async fn entries(&self) -> Result<Vec<SessionEntry>, SessionError> {
        Ok(self.entries.lock().await.clone())
    }
    async fn append(&self, payload: SessionPayload) -> Result<SessionEntry, SessionError> {
        let mut leaf = self.leaf.lock().await;
        let id = unique_entry_id(&self.entries.lock().await);
        let entry = SessionEntry {
            id,
            parent_id: leaf.clone(),
            timestamp: now_iso(),
            payload,
        };
        self.entries.lock().await.push(entry.clone());
        *leaf = Some(entry.id.clone());
        Ok(entry)
    }
    async fn set_leaf(&self, id: Option<String>) -> Result<(), SessionError> {
        validate_leaf(&self.entries.lock().await, id.as_deref())?;
        *self.leaf.lock().await = id;
        Ok(())
    }
    async fn leaf(&self) -> Result<Option<String>, SessionError> {
        Ok(self.leaf.lock().await.clone())
    }
    fn header(&self) -> Option<SessionHeader> {
        Some(self.header.clone())
    }
}

#[derive(Debug)]
pub struct SavedSession {
    pub path: PathBuf,
    pub header: SessionHeader,
    pub modified: std::time::SystemTime,
}

pub async fn saved_sessions(root: &Path) -> Result<Vec<SavedSession>, SessionError> {
    use tokio::io::{AsyncBufReadExt, BufReader};
    let mut directories = vec![root.to_path_buf()];
    let mut sessions = Vec::new();
    while let Some(directory) = directories.pop() {
        let mut entries = match tokio::fs::read_dir(directory).await {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        };
        while let Some(entry) = entries.next_entry().await? {
            let kind = entry.file_type().await?;
            let path = entry.path();
            if kind.is_dir() {
                directories.push(path);
            } else if kind.is_file() && path.extension().is_some_and(|ext| ext == "jsonl") {
                let file = tokio::fs::File::open(&path).await?;
                let modified = file.metadata().await?.modified()?;
                let Some(line) = BufReader::new(file).lines().next_line().await? else {
                    continue;
                };
                if let Ok(header) = serde_json::from_str::<SessionHeader>(&line)
                    && header.kind == "session"
                {
                    sessions.push(SavedSession {
                        path,
                        header,
                        modified,
                    });
                }
            }
        }
    }
    sessions.sort_by(|a, b| {
        b.modified
            .cmp(&a.modified)
            .then_with(|| a.path.cmp(&b.path))
    });
    Ok(sessions)
}

pub async fn resolve_session(
    selector: &Path,
    sessions: &[SavedSession],
) -> Result<PathBuf, SessionError> {
    if tokio::fs::try_exists(selector).await? {
        return Ok(tokio::fs::canonicalize(selector).await?);
    }
    let id = selector.to_string_lossy();
    if let Some(session) = sessions.iter().find(|session| session.header.id == id) {
        return Ok(session.path.clone());
    }
    let mut matches = sessions
        .iter()
        .filter(|session| session.header.id.starts_with(id.as_ref()));
    match (matches.next(), matches.next()) {
        (Some(session), None) => Ok(session.path.clone()),
        (Some(_), Some(_)) => Err(SessionError::Invalid(format!("ambiguous session ID: {id}"))),
        _ => Err(SessionError::Invalid(format!("session not found: {id}"))),
    }
}

#[derive(Debug)]
pub struct JsonlSession {
    path: PathBuf,
    header: SessionHeader,
    entries: Mutex<Vec<SessionEntry>>,
    leaf: Mutex<Option<String>>,
    legacy_read_only: bool,
}

impl JsonlSession {
    pub async fn open(path: impl AsRef<Path>) -> Result<Self, SessionError> {
        let cwd = std::env::current_dir()?;
        Self::open_with_cwd(path, cwd, None).await
    }

    pub async fn open_with_cwd(
        path: impl AsRef<Path>,
        cwd: impl AsRef<Path>,
        parent_session: Option<String>,
    ) -> Result<Self, SessionError> {
        let path = path.as_ref().to_path_buf();
        let mut header = None;
        let mut entries = Vec::new();
        let mut legacy_read_only = false;
        match tokio::fs::read_to_string(&path).await {
            Ok(text) => {
                for (index, line) in text.lines().enumerate() {
                    let value: Value = serde_json::from_str(line).map_err(|error| {
                        SessionError::Invalid(format!("line {}: {error}", index + 1))
                    })?;
                    if index == 0 && value.get("type").and_then(Value::as_str) == Some("session") {
                        header =
                            Some(serde_json::from_value(value).map_err(|error| {
                                SessionError::Invalid(format!("line 1: {error}"))
                            })?);
                    } else {
                        if index == 0 {
                            legacy_read_only = true;
                        }
                        entries.push(parse_entry(value, index + 1)?);
                    }
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
        let leaf = entries.last().map(|entry: &SessionEntry| entry.id.clone());
        Ok(Self {
            path,
            header: header.unwrap_or_else(|| SessionHeader::new(cwd.as_ref(), parent_session)),
            entries: Mutex::new(entries),
            leaf: Mutex::new(leaf),
            legacy_read_only,
        })
    }

    pub async fn check_cwd(&self) -> Result<(), SessionError> {
        if !self.header.cwd.is_empty() && !tokio::fs::try_exists(&self.header.cwd).await? {
            return Err(SessionError::MissingCwd(self.header.cwd.clone()));
        }
        Ok(())
    }

    /// Fork the active path into a new Pi v3 session with its own identity.
    pub async fn fork_to(&self, destination: &Path, cwd: &Path) -> Result<(), SessionError> {
        Self::write_fork(destination, cwd, Some(&self.path), &self.branch().await?).await
    }

    pub(crate) async fn write_fork(
        destination: &Path,
        cwd: &Path,
        source: Option<&Path>,
        branch: &[SessionEntry],
    ) -> Result<(), SessionError> {
        let header =
            SessionHeader::new(cwd, source.map(|path| path.to_string_lossy().into_owned()));
        let mut jsonl = serde_json::to_string(&header)
            .map_err(|error| SessionError::Invalid(error.to_string()))?;
        jsonl.push('\n');
        for entry in branch {
            jsonl.push_str(
                &serde_json::to_string(entry)
                    .map_err(|error| SessionError::Invalid(error.to_string()))?,
            );
            jsonl.push('\n');
        }
        if let Some(parent) = destination.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let mut file = tokio::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(destination)
            .await?;
        file.write_all(jsonl.as_bytes()).await?;
        file.flush().await?;
        Ok(())
    }

    async fn ensure_header(&self) -> Result<(), SessionError> {
        if tokio::fs::metadata(&self.path)
            .await
            .is_ok_and(|metadata| metadata.len() > 0)
        {
            return Ok(());
        }
        if let Some(parent) = self.path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let mut file = tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .await?;
        file.write_all(
            &serde_json::to_vec(&self.header)
                .map_err(|error| SessionError::Invalid(error.to_string()))?,
        )
        .await?;
        file.write_all(b"\n").await?;
        file.flush().await?;
        Ok(())
    }
}

#[async_trait]
impl SessionStore for JsonlSession {
    async fn entries(&self) -> Result<Vec<SessionEntry>, SessionError> {
        Ok(self.entries.lock().await.clone())
    }
    async fn append(&self, payload: SessionPayload) -> Result<SessionEntry, SessionError> {
        if self.legacy_read_only {
            return Err(SessionError::Invalid(
                "legacy pi-rust sessions are read-only; clone or fork before continuing".into(),
            ));
        }
        self.ensure_header().await?;
        let mut leaf = self.leaf.lock().await;
        let id = unique_entry_id(&self.entries.lock().await);
        let entry = SessionEntry {
            id,
            parent_id: leaf.clone(),
            timestamp: now_iso(),
            payload,
        };
        let mut file = tokio::fs::OpenOptions::new()
            .append(true)
            .open(&self.path)
            .await?;
        file.write_all(
            &serde_json::to_vec(&entry)
                .map_err(|error| SessionError::Invalid(error.to_string()))?,
        )
        .await?;
        file.write_all(b"\n").await?;
        file.flush().await?;
        self.entries.lock().await.push(entry.clone());
        *leaf = Some(entry.id.clone());
        Ok(entry)
    }
    async fn set_leaf(&self, id: Option<String>) -> Result<(), SessionError> {
        validate_leaf(&self.entries.lock().await, id.as_deref())?;
        *self.leaf.lock().await = id;
        Ok(())
    }
    async fn leaf(&self) -> Result<Option<String>, SessionError> {
        Ok(self.leaf.lock().await.clone())
    }
    fn header(&self) -> Option<SessionHeader> {
        Some(self.header.clone())
    }
    fn path(&self) -> Option<&Path> {
        Some(&self.path)
    }
}

pub(crate) fn branch_at(
    entries: &[SessionEntry],
    leaf: Option<&str>,
) -> Result<Vec<SessionEntry>, SessionError> {
    let map: HashMap<_, _> = entries
        .iter()
        .map(|entry| (entry.id.as_str(), entry))
        .collect();
    let mut cursor = leaf;
    let mut branch = Vec::new();
    let mut visited = HashSet::new();
    while let Some(id) = cursor {
        if !visited.insert(id) {
            return Err(SessionError::Invalid(format!("parent cycle at entry {id}")));
        }
        let entry = map
            .get(id)
            .ok_or_else(|| SessionError::Invalid(format!("missing entry {id}")))?;
        branch.push((*entry).clone());
        cursor = entry.parent_id.as_deref();
    }
    branch.reverse();
    Ok(branch)
}

fn validate_leaf(entries: &[SessionEntry], id: Option<&str>) -> Result<(), SessionError> {
    if let Some(id) = id
        && !entries.iter().any(|entry| entry.id == id)
    {
        return Err(SessionError::Invalid(format!("unknown leaf {id}")));
    }
    Ok(())
}

fn parse_entry(mut value: Value, line: usize) -> Result<SessionEntry, SessionError> {
    if value.get("parent_id").is_some()
        && let Some(object) = value.as_object_mut()
    {
        if let Some(parent) = object.remove("parent_id") {
            object.insert("parentId".into(), parent);
        }
        if let Some(timestamp) = object.get_mut("timestamp")
            && let Some(ms) = timestamp.as_u64()
        {
            *timestamp = Value::String(
                DateTime::<Utc>::from_timestamp_millis(i64::try_from(ms).unwrap_or(i64::MAX))
                    .unwrap_or_default()
                    .to_rfc3339(),
            );
        }
        for (old, new) in [
            ("tokens_before", "tokensBefore"),
            ("first_kept_entry_id", "firstKeptEntryId"),
            ("target_id", "targetId"),
            ("model", "modelId"),
        ] {
            if let Some(found) = object.remove(old) {
                object.insert(new.into(), found);
            }
        }
    }
    const KNOWN: &[&str] = &[
        "message",
        "thinking_level_change",
        "model_change",
        "compaction",
        "branch_summary",
        "custom",
        "custom_message",
        "label",
        "session_info",
    ];
    let kind = value
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let unsupported_message = kind == "message"
        && match value.pointer("/message/role").and_then(Value::as_str) {
            Some("assistant" | "toolResult" | "bashExecution" | "compactionSummary") => false,
            Some("user") => value
                .pointer("/message/content")
                .and_then(Value::as_array)
                .is_some_and(|blocks| blocks.iter().any(|block| block["type"] != "text")),
            _ => true,
        };
    if unsupported_message || !KNOWN.contains(&kind) {
        let id = value
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .unwrap_or_else(entry_id);
        let parent_id = value
            .get("parentId")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let timestamp = value
            .get("timestamp")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .unwrap_or_else(now_iso);
        return Ok(SessionEntry {
            id,
            parent_id,
            timestamp,
            payload: SessionPayload::Unknown { raw: value },
        });
    }
    serde_json::from_value(value)
        .map_err(|error| SessionError::Invalid(format!("line {line}: {error}")))
}

fn uuid_v7() -> Uuid {
    Uuid::now_v7()
}
fn entry_id() -> String {
    uuid::Uuid::new_v4().simple().to_string()[..8].to_owned()
}
fn unique_entry_id(entries: &[SessionEntry]) -> String {
    for _ in 0..100 {
        let candidate = entry_id();
        if !entries.iter().any(|entry| entry.id == candidate) {
            return candidate;
        }
    }
    uuid::Uuid::new_v4().to_string()
}
fn now_iso() -> String {
    Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}
fn iso_to_ms(value: &str) -> u64 {
    DateTime::parse_from_rfc3339(value)
        .ok()
        .and_then(|date| u64::try_from(date.timestamp_millis()).ok())
        .unwrap_or_else(now_ms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn writes_pi_v3_header_and_preserves_branching() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("session.jsonl");
        let session = JsonlSession::open_with_cwd(&path, dir.path(), None)
            .await
            .unwrap();
        let first = session
            .append(SessionPayload::Message {
                message: Message::user("one"),
            })
            .await
            .unwrap();
        session
            .append(SessionPayload::Message {
                message: Message::user("two"),
            })
            .await
            .unwrap();
        session.set_leaf(Some(first.id)).await.unwrap();
        session
            .append(SessionPayload::Message {
                message: Message::user("branch"),
            })
            .await
            .unwrap();
        assert_eq!(session.build_context().await.unwrap().len(), 2);
        let text = tokio::fs::read_to_string(&path).await.unwrap();
        let header: Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
        assert_eq!(header["type"], "session");
        assert_eq!(header["version"], 3);
        assert_eq!(
            JsonlSession::open(path)
                .await
                .unwrap()
                .build_context()
                .await
                .unwrap()
                .len(),
            2
        );
    }

    #[tokio::test]
    async fn preserves_unknown_pi_entries_when_cloned() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("source.jsonl");
        let id = entry_id();
        let header = SessionHeader::new(dir.path(), None);
        let unknown = serde_json::json!({"type":"future_entry","id":id,"parentId":null,"timestamp":now_iso(),"nested":{"keep":true}});
        tokio::fs::write(
            &source,
            format!("{}\n{}\n", serde_json::to_string(&header).unwrap(), unknown),
        )
        .await
        .unwrap();
        let opened = JsonlSession::open(&source).await.unwrap();
        let payload = opened.entries().await.unwrap()[0].payload.clone();
        let target = dir.path().join("target.jsonl");
        let cloned = JsonlSession::open(&target).await.unwrap();
        cloned.append(payload).await.unwrap();
        let line: Value = serde_json::from_str(
            tokio::fs::read_to_string(target)
                .await
                .unwrap()
                .lines()
                .nth(1)
                .unwrap(),
        )
        .unwrap();
        assert_eq!(line["type"], "future_entry");
        assert_eq!(line["nested"]["keep"], true);
    }

    #[tokio::test]
    async fn legacy_files_are_never_modified_in_place() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("legacy.jsonl");
        let entry = SessionEntry {
            id: entry_id(),
            parent_id: None,
            timestamp: now_iso(),
            payload: SessionPayload::Message {
                message: Message::user("old"),
            },
        };
        tokio::fs::write(
            &path,
            format!("{}\n", serde_json::to_string(&entry).unwrap()),
        )
        .await
        .unwrap();
        let before = tokio::fs::read(&path).await.unwrap();
        let opened = JsonlSession::open(&path).await.unwrap();
        assert!(
            opened
                .append(SessionPayload::Message {
                    message: Message::user("new")
                })
                .await
                .is_err()
        );
        assert_eq!(tokio::fs::read(path).await.unwrap(), before);
    }

    #[tokio::test]
    async fn reads_real_pi_v3_short_entry_ids() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pi-v3.jsonl");
        tokio::fs::write(&path, include_str!("../tests/fixtures/pi-v3.jsonl"))
            .await
            .unwrap();
        let session = JsonlSession::open(path).await.unwrap();
        let entries = session.entries().await.unwrap();
        assert_eq!(entries[0].id, "a1b2c3d4");
        assert_eq!(entries[1].parent_id.as_deref(), Some("a1b2c3d4"));
        assert_eq!(session.build_context().await.unwrap().len(), 2);
    }
}
