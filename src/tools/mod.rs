use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

#[cfg(unix)]
use std::os::unix::process::CommandExt as _;

const MAX_LINES: usize = 2_000;
const MAX_BYTES: usize = 50 * 1024;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolOutput {
    pub content: String,
    pub is_error: bool,
    pub terminate: bool,
}

impl ToolOutput {
    #[must_use]
    pub fn success(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: false,
            terminate: false,
        }
    }

    #[must_use]
    pub fn error(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: true,
            terminate: false,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ToolError {
    #[error("invalid arguments: {0}")]
    InvalidArguments(String),
    #[error("tool execution failed: {0}")]
    Execution(String),
    #[error("tool execution aborted")]
    Aborted,
}

#[async_trait]
pub trait Tool: Send + Sync {
    fn spec(&self) -> ToolSpec;

    async fn execute(
        &self,
        args: Value,
        updates: mpsc::UnboundedSender<String>,
        cancel: CancellationToken,
    ) -> Result<ToolOutput, ToolError>;
}

#[derive(Clone, Default)]
pub struct ToolRegistry {
    tools: HashMap<String, Arc<dyn Tool>>,
}

impl ToolRegistry {
    #[must_use]
    pub fn new(tools: impl IntoIterator<Item = Arc<dyn Tool>>) -> Self {
        let tools = tools
            .into_iter()
            .map(|tool| (tool.spec().name, tool))
            .collect();
        Self { tools }
    }

    #[must_use]
    pub fn coding_tools(cwd: impl Into<PathBuf>) -> Self {
        let cwd = cwd.into();
        let mutations = Arc::new(tokio::sync::Mutex::new(()));
        Self::new([
            Arc::new(ReadTool { cwd: cwd.clone() }) as Arc<dyn Tool>,
            Arc::new(BashTool { cwd: cwd.clone() }),
            Arc::new(EditTool {
                cwd: cwd.clone(),
                mutations: mutations.clone(),
            }),
            Arc::new(WriteTool { cwd, mutations }),
        ])
    }

    #[must_use]
    pub fn coding_tools_with_optional(cwd: impl Into<PathBuf>) -> Self {
        let cwd = cwd.into();
        let mutations = Arc::new(tokio::sync::Mutex::new(()));
        Self::new([
            Arc::new(ReadTool { cwd: cwd.clone() }) as Arc<dyn Tool>,
            Arc::new(BashTool { cwd: cwd.clone() }),
            Arc::new(EditTool {
                cwd: cwd.clone(),
                mutations: mutations.clone(),
            }),
            Arc::new(WriteTool {
                cwd: cwd.clone(),
                mutations,
            }),
            Arc::new(GrepTool { cwd: cwd.clone() }),
            Arc::new(FindTool { cwd: cwd.clone() }),
            Arc::new(LsTool { cwd }),
        ])
    }

    #[must_use]
    pub fn filtered(mut self, allow: &[String], exclude: &[String]) -> Self {
        if !allow.is_empty() {
            self.tools
                .retain(|name, _| allow.iter().any(|item| item == name));
        }
        self.tools
            .retain(|name, _| !exclude.iter().any(|item| item == name));
        self
    }

    #[must_use]
    pub fn specs(&self) -> Vec<ToolSpec> {
        let mut specs: Vec<_> = self.tools.values().map(|tool| tool.spec()).collect();
        specs.sort_by(|a, b| {
            let order = |name: &str| match name {
                "read" => 0,
                "bash" => 1,
                "edit" => 2,
                "write" => 3,
                _ => 4,
            };
            order(&a.name)
                .cmp(&order(&b.name))
                .then_with(|| a.name.cmp(&b.name))
        });
        specs
    }

    #[must_use]
    pub fn get(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tools.get(name).cloned()
    }
}

fn resolve(cwd: &Path, path: &str) -> PathBuf {
    let path = Path::new(path);
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        cwd.join(path)
    }
}

fn string_arg<'a>(args: &'a Value, name: &str) -> Result<&'a str, ToolError> {
    args.get(name)
        .and_then(Value::as_str)
        .ok_or_else(|| ToolError::InvalidArguments(format!("{name} must be a string")))
}

fn truncate_head(text: &str) -> String {
    let mut output = String::new();
    let mut count = 0;
    for line in text.split_inclusive('\n') {
        if count >= MAX_LINES || output.len() + line.len() > MAX_BYTES {
            break;
        }
        output.push_str(line);
        count += 1;
    }
    if output.len() < text.len() {
        format!("{output}\n[Truncated: showing first {count} lines / {MAX_BYTES} byte limit]")
    } else {
        output
    }
}

fn truncate_tail(text: &str) -> String {
    if text.len() <= MAX_BYTES && text.lines().count() <= MAX_LINES {
        return text.to_owned();
    }
    let lines: Vec<_> = text.lines().collect();
    let start = lines.len().saturating_sub(MAX_LINES);
    let mut output = lines[start..].join("\n");
    while output.len() > MAX_BYTES {
        let Some(index) = output.find('\n') else {
            let mut start = output.len() - MAX_BYTES;
            while !output.is_char_boundary(start) {
                start += 1;
            }
            return output[start..].to_owned();
        };
        output.drain(..=index);
    }
    format!(
        "[Truncated: showing last {} lines / {MAX_BYTES} byte limit]\n{output}",
        lines.len() - start
    )
}

struct ReadTool {
    cwd: PathBuf,
}

#[async_trait]
impl Tool for ReadTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "read".into(),
            description: "Read a file. Supports optional 1-indexed line offset and line limit."
                .into(),
            parameters: json!({"type":"object","properties":{"path":{"type":"string"},"offset":{"type":"number"},"limit":{"type":"number"}},"required":["path"],"additionalProperties":false}),
        }
    }

    async fn execute(
        &self,
        args: Value,
        _updates: mpsc::UnboundedSender<String>,
        cancel: CancellationToken,
    ) -> Result<ToolOutput, ToolError> {
        if cancel.is_cancelled() {
            return Err(ToolError::Aborted);
        }
        let path = string_arg(&args, "path")?;
        let data = tokio::fs::read(resolve(&self.cwd, path))
            .await
            .map_err(|error| ToolError::Execution(format!("Failed to read {path}: {error}")))?;
        let text = String::from_utf8(data)
            .map_err(|_| ToolError::Execution(format!("Cannot display binary file: {path}")))?;
        let offset = args.get("offset").and_then(Value::as_u64).unwrap_or(1);
        if offset == 0 {
            return Err(ToolError::InvalidArguments(
                "offset must be 1 or greater".into(),
            ));
        }
        let limit = args.get("limit").and_then(Value::as_u64);
        let start = usize::try_from(offset - 1).unwrap_or(usize::MAX);
        let limit = limit
            .and_then(|value| usize::try_from(value).ok())
            .unwrap_or(usize::MAX);
        let selected = text
            .lines()
            .skip(start)
            .take(limit)
            .collect::<Vec<_>>()
            .join("\n");
        Ok(ToolOutput::success(truncate_head(&selected)))
    }
}

struct WriteTool {
    cwd: PathBuf,
    mutations: Arc<tokio::sync::Mutex<()>>,
}

#[async_trait]
impl Tool for WriteTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "write".into(),
            description: "Write content to a file, creating parent directories when needed.".into(),
            parameters: json!({"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"],"additionalProperties":false}),
        }
    }

    async fn execute(
        &self,
        args: Value,
        _updates: mpsc::UnboundedSender<String>,
        cancel: CancellationToken,
    ) -> Result<ToolOutput, ToolError> {
        if cancel.is_cancelled() {
            return Err(ToolError::Aborted);
        }
        let path = string_arg(&args, "path")?;
        let content = string_arg(&args, "content")?;
        let _mutation = self.mutations.lock().await;
        let absolute = resolve(&self.cwd, path);
        if let Some(parent) = absolute.parent() {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|error| ToolError::Execution(error.to_string()))?;
        }
        tokio::fs::write(&absolute, content)
            .await
            .map_err(|error| ToolError::Execution(format!("Failed to write {path}: {error}")))?;
        Ok(ToolOutput::success(format!(
            "Successfully wrote {} bytes to {path}",
            content.len()
        )))
    }
}

struct EditTool {
    cwd: PathBuf,
    mutations: Arc<tokio::sync::Mutex<()>>,
}

#[async_trait]
impl Tool for EditTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "edit".into(),
            description: "Edit one file using unique, non-overlapping exact text replacements against the original file.".into(),
            parameters: json!({"type":"object","properties":{"path":{"type":"string"},"edits":{"type":"array","minItems":1,"items":{"type":"object","properties":{"oldText":{"type":"string"},"newText":{"type":"string"}},"required":["oldText","newText"],"additionalProperties":false}}},"required":["path","edits"],"additionalProperties":false}),
        }
    }

    async fn execute(
        &self,
        args: Value,
        _updates: mpsc::UnboundedSender<String>,
        cancel: CancellationToken,
    ) -> Result<ToolOutput, ToolError> {
        if cancel.is_cancelled() {
            return Err(ToolError::Aborted);
        }
        let path = string_arg(&args, "path")?;
        let _mutation = self.mutations.lock().await;
        let edits = args
            .get("edits")
            .and_then(Value::as_array)
            .ok_or_else(|| ToolError::InvalidArguments("edits must be a non-empty array".into()))?;
        if edits.is_empty() {
            return Err(ToolError::InvalidArguments(
                "edits must be a non-empty array".into(),
            ));
        }
        let absolute = resolve(&self.cwd, path);
        let original = tokio::fs::read_to_string(&absolute)
            .await
            .map_err(|error| {
                ToolError::Execution(format!("Could not edit file: {path}. {error}"))
            })?;
        let mut replacements = Vec::with_capacity(edits.len());
        for edit in edits {
            let old = string_arg(edit, "oldText")?;
            let new = string_arg(edit, "newText")?;
            let matches: Vec<_> = original
                .match_indices(old)
                .map(|(index, _)| index)
                .collect();
            if matches.len() != 1 {
                return Err(ToolError::Execution(format!(
                    "oldText must match exactly once in {path}; found {} matches",
                    matches.len()
                )));
            }
            replacements.push((matches[0], matches[0] + old.len(), new));
        }
        replacements.sort_by_key(|replacement| replacement.0);
        if replacements.windows(2).any(|pair| pair[0].1 > pair[1].0) {
            return Err(ToolError::Execution("edits must not overlap".into()));
        }
        let mut updated = original.clone();
        for (start, end, new) in replacements.iter().rev() {
            updated.replace_range(*start..*end, new);
        }
        tokio::fs::write(&absolute, updated)
            .await
            .map_err(|error| ToolError::Execution(error.to_string()))?;
        Ok(ToolOutput::success(format!(
            "Successfully replaced {} block(s) in {path}.",
            edits.len()
        )))
    }
}

struct BashTool {
    cwd: PathBuf,
}

#[async_trait]
impl Tool for BashTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "bash".into(),
            description: "Execute a shell command in the current working directory. Returns combined stdout and stderr, truncated from the tail.".into(),
            parameters: json!({"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"number","exclusiveMinimum":0}},"required":["command"],"additionalProperties":false}),
        }
    }

    async fn execute(
        &self,
        args: Value,
        updates: mpsc::UnboundedSender<String>,
        cancel: CancellationToken,
    ) -> Result<ToolOutput, ToolError> {
        let command = string_arg(&args, "command")?;
        let timeout = args
            .get("timeout")
            .and_then(Value::as_f64)
            .map(std::time::Duration::from_secs_f64);
        let shell = std::env::var("SHELL").unwrap_or_else(|_| "/bin/sh".into());
        let mut process = Command::new(shell);
        process
            .arg("-lc")
            .arg(command)
            .current_dir(&self.cwd)
            .kill_on_drop(true)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        #[cfg(unix)]
        process.as_std_mut().process_group(0);
        let mut child = process
            .spawn()
            .map_err(|error| ToolError::Execution(error.to_string()))?;
        let mut stdout = child
            .stdout
            .take()
            .ok_or_else(|| ToolError::Execution("missing stdout".into()))?;
        let mut stderr = child
            .stderr
            .take()
            .ok_or_else(|| ToolError::Execution("missing stderr".into()))?;
        let reader = async {
            let mut all = Vec::new();
            let mut out_buf = [0_u8; 4096];
            let mut err_buf = [0_u8; 4096];
            let mut stdout_done = false;
            let mut stderr_done = false;
            while !stdout_done || !stderr_done {
                tokio::select! {
                    read = stdout.read(&mut out_buf), if !stdout_done => {
                        let count = read.map_err(|error| ToolError::Execution(error.to_string()))?;
                        if count == 0 { stdout_done = true; } else {
                            let chunk = String::from_utf8_lossy(&out_buf[..count]).into_owned();
                            let _ = updates.send(chunk);
                            all.extend_from_slice(&out_buf[..count]);
                        }
                    }
                    read = stderr.read(&mut err_buf), if !stderr_done => {
                        let count = read.map_err(|error| ToolError::Execution(error.to_string()))?;
                        if count == 0 { stderr_done = true; } else {
                            let chunk = String::from_utf8_lossy(&err_buf[..count]).into_owned();
                            let _ = updates.send(chunk);
                            all.extend_from_slice(&err_buf[..count]);
                        }
                    }
                }
            }
            Ok::<_, ToolError>(all)
        };
        let bytes = if let Some(duration) = timeout {
            tokio::select! {
                () = cancel.cancelled() => { terminate_process_tree(&mut child).await; return Err(ToolError::Aborted); }
                result = tokio::time::timeout(duration, reader) => match result { Ok(value) => value?, Err(_) => { terminate_process_tree(&mut child).await; return Err(ToolError::Execution(format!("timeout:{}", duration.as_secs_f64()))); } }
            }
        } else {
            tokio::select! {
                () = cancel.cancelled() => { terminate_process_tree(&mut child).await; return Err(ToolError::Aborted); }
                result = reader => result?
            }
        };
        let status = child
            .wait()
            .await
            .map_err(|error| ToolError::Execution(error.to_string()))?;
        let full = String::from_utf8_lossy(&bytes).into_owned();
        let output = truncate_tail(&full);
        let full_output_path = if output != full {
            let directory = std::env::temp_dir().join("pi-rust").join("bash");
            tokio::fs::create_dir_all(&directory)
                .await
                .map_err(|error| ToolError::Execution(error.to_string()))?;
            let path = directory.join(format!("{}.log", uuid::Uuid::now_v7()));
            tokio::fs::write(&path, full.as_bytes())
                .await
                .map_err(|error| ToolError::Execution(error.to_string()))?;
            Some(path)
        } else {
            None
        };
        let suffix = status.code().map_or_else(
            || "Process exited without a status code".into(),
            |code| format!("Process exited with code {code}"),
        );
        let mut result = if output.is_empty() {
            suffix
        } else {
            format!("{output}\n\n{suffix}")
        };
        if let Some(path) = full_output_path {
            result.push_str(&format!("\nFull output: {}", path.display()));
        }
        Ok(ToolOutput::success(result))
    }
}

async fn terminate_process_tree(child: &mut tokio::process::Child) {
    #[cfg(unix)]
    if let Some(pid) = child.id() {
        let _ = Command::new("kill")
            .arg("-TERM")
            .arg("--")
            .arg(format!("-{pid}"))
            .status()
            .await;
    }
    let _ = child.kill().await;
}

struct GrepTool {
    cwd: PathBuf,
}

#[async_trait]
impl Tool for GrepTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "grep".into(),
            description: "Search file contents with ripgrep.".into(),
            parameters: json!({"type":"object","properties":{"pattern":{"type":"string"},"path":{"type":"string"},"glob":{"type":"string"},"limit":{"type":"number"}},"required":["pattern"],"additionalProperties":false}),
        }
    }
    async fn execute(
        &self,
        args: Value,
        _updates: mpsc::UnboundedSender<String>,
        cancel: CancellationToken,
    ) -> Result<ToolOutput, ToolError> {
        if cancel.is_cancelled() {
            return Err(ToolError::Aborted);
        }
        let pattern = string_arg(&args, "pattern")?;
        let mut command = Command::new("rg");
        command.arg("--line-number").arg("--color=never");
        if let Some(glob) = args.get("glob").and_then(Value::as_str) {
            command.arg("--glob").arg(glob);
        }
        command
            .arg(pattern)
            .arg(args.get("path").and_then(Value::as_str).unwrap_or("."))
            .current_dir(&self.cwd);
        let output = command
            .output()
            .await
            .map_err(|error| ToolError::Execution(error.to_string()))?;
        if !matches!(output.status.code(), Some(0 | 1)) {
            return Err(ToolError::Execution(
                String::from_utf8_lossy(&output.stderr).into_owned(),
            ));
        }
        let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(100) as usize;
        let text = String::from_utf8_lossy(&output.stdout)
            .lines()
            .take(limit)
            .collect::<Vec<_>>()
            .join("\n");
        Ok(ToolOutput::success(truncate_head(&text)))
    }
}

struct FindTool {
    cwd: PathBuf,
}

#[async_trait]
impl Tool for FindTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "find".into(),
            description: "List files using ripgrep's ignore-aware file discovery.".into(),
            parameters: json!({"type":"object","properties":{"pattern":{"type":"string"},"path":{"type":"string"},"limit":{"type":"number"}},"additionalProperties":false}),
        }
    }
    async fn execute(
        &self,
        args: Value,
        _updates: mpsc::UnboundedSender<String>,
        cancel: CancellationToken,
    ) -> Result<ToolOutput, ToolError> {
        if cancel.is_cancelled() {
            return Err(ToolError::Aborted);
        }
        let root = args.get("path").and_then(Value::as_str).unwrap_or(".");
        let pattern = args.get("pattern").and_then(Value::as_str).unwrap_or("");
        let output = Command::new("rg")
            .arg("--files")
            .arg(root)
            .current_dir(&self.cwd)
            .output()
            .await
            .map_err(|error| ToolError::Execution(error.to_string()))?;
        if !output.status.success() {
            return Err(ToolError::Execution(
                String::from_utf8_lossy(&output.stderr).into_owned(),
            ));
        }
        let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(1_000) as usize;
        let text = String::from_utf8_lossy(&output.stdout)
            .lines()
            .filter(|line| pattern.is_empty() || line.contains(pattern))
            .take(limit)
            .collect::<Vec<_>>()
            .join("\n");
        Ok(ToolOutput::success(truncate_head(&text)))
    }
}

struct LsTool {
    cwd: PathBuf,
}

#[async_trait]
impl Tool for LsTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "ls".into(),
            description: "List a directory.".into(),
            parameters: json!({"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"number"}},"additionalProperties":false}),
        }
    }
    async fn execute(
        &self,
        args: Value,
        _updates: mpsc::UnboundedSender<String>,
        cancel: CancellationToken,
    ) -> Result<ToolOutput, ToolError> {
        if cancel.is_cancelled() {
            return Err(ToolError::Aborted);
        }
        let path = args.get("path").and_then(Value::as_str).unwrap_or(".");
        let mut reader = tokio::fs::read_dir(resolve(&self.cwd, path))
            .await
            .map_err(|error| ToolError::Execution(error.to_string()))?;
        let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(500) as usize;
        let mut names = Vec::new();
        while names.len() < limit {
            let Some(entry) = reader
                .next_entry()
                .await
                .map_err(|error| ToolError::Execution(error.to_string()))?
            else {
                break;
            };
            let suffix = if entry
                .file_type()
                .await
                .map_err(|error| ToolError::Execution(error.to_string()))?
                .is_dir()
            {
                "/"
            } else {
                ""
            };
            names.push(format!("{}{suffix}", entry.file_name().to_string_lossy()));
        }
        names.sort();
        Ok(ToolOutput::success(names.join("\n")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn edit_requires_unique_original_matches() {
        let dir = tempfile::tempdir().unwrap();
        tokio::fs::write(dir.path().join("a.txt"), "same\nsame\n")
            .await
            .unwrap();
        let tool = EditTool {
            cwd: dir.path().to_path_buf(),
            mutations: Arc::new(tokio::sync::Mutex::new(())),
        };
        let (tx, _) = mpsc::unbounded_channel();
        let result = tool
            .execute(
                json!({"path":"a.txt","edits":[{"oldText":"same","newText":"new"}]}),
                tx,
                CancellationToken::new(),
            )
            .await;
        assert!(
            matches!(result, Err(ToolError::Execution(message)) if message.contains("found 2"))
        );
    }

    #[tokio::test]
    async fn coding_tools_match_pi_order() {
        let registry = ToolRegistry::coding_tools(".");
        assert_eq!(
            registry
                .specs()
                .iter()
                .map(|spec| spec.name.as_str())
                .collect::<Vec<_>>(),
            ["read", "bash", "edit", "write"]
        );
    }
}
