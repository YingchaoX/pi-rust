use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Serialize;
use tokio::sync::{Mutex, RwLock, broadcast};
use tokio_util::sync::CancellationToken;

use crate::agent::{HarnessConfig, QueueMode};
use crate::context::CompactionSettings;
use crate::model::{Model, ModelCost, ThinkingLevel};
use crate::model_registry::ModelRegistry;
use crate::permission::AllowAllPolicy;
use crate::protocol::{AgentEvent, Message};
use crate::provider::{OPENAI_COMPATIBLE, ProviderConfigError, create_provider, provider_info};
use crate::session::{JsonlSession, MemorySession, SessionError, SessionPayload, SessionStore};
use crate::settings::Settings;
use crate::tools::ToolError;
use crate::tools::ToolRegistry;
use crate::{Harness, RunError};
use tokio::io::AsyncWriteExt;

#[derive(Clone)]
pub struct RuntimeConfig {
    pub cwd: PathBuf,
    pub agent_dir: PathBuf,
    pub system_prompt: String,
    pub provider: String,
    pub model: Option<String>,
    pub registry: ModelRegistry,
    pub thinking: Option<ThinkingLevel>,
    pub model_explicit: bool,
    pub base_url: Option<String>,
    pub max_turns: Option<usize>,
    pub session: Option<PathBuf>,
    pub ephemeral: bool,
    pub allow_missing_session_cwd: bool,
    pub settings: Settings,
    pub tools: ToolRegistry,
}

impl RuntimeConfig {
    fn base_url_for(&self, provider: &str) -> Option<&str> {
        (self.provider == provider)
            .then_some(self.base_url.as_deref())
            .flatten()
            .or_else(|| {
                if self.settings.default_provider.as_deref() == Some(provider) {
                    self.settings.default_base_url.as_deref()
                } else {
                    None
                }
            })
    }

    fn session_model(&self, provider: &str, model: &str) -> Option<Model> {
        self.registry.get(provider, model).cloned().or_else(|| {
            (self.provider == OPENAI_COMPATIBLE
                && provider == OPENAI_COMPATIBLE
                && !model.trim().is_empty())
            .then(|| compatible_model(model, self.base_url_for(provider)))
        })
    }
}

#[derive(Debug, thiserror::Error)]
pub enum RuntimeError {
    #[error(transparent)]
    Provider(#[from] ProviderConfigError),
    #[error(transparent)]
    Session(#[from] SessionError),
    #[error(transparent)]
    Run(#[from] RunError),
    #[error("agent is not currently streaming")]
    NotStreaming,
    #[error("agent is currently streaming")]
    Busy,
    #[error("model not found: {0}/{1}")]
    ModelNotFound(String, String),
    #[error("unsupported operation: {0}")]
    Unsupported(String),
    #[error(transparent)]
    Tool(#[from] ToolError),
}

struct RuntimeState {
    model: Model,
    thinking_level: ThinkingLevel,
    session: Arc<dyn SessionStore>,
    harness: Arc<Harness>,
    session_name: Option<String>,
    auto_compaction: bool,
    auto_retry: bool,
    steering_mode: String,
    follow_up_mode: String,
}

pub struct AgentSessionRuntime {
    config: RuntimeConfig,
    state: RwLock<RuntimeState>,
    events: broadcast::Sender<AgentEvent>,
    bash_cancel: Mutex<Option<CancellationToken>>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeSnapshot {
    pub model: Model,
    pub thinking_level: ThinkingLevel,
    pub is_streaming: bool,
    pub is_compacting: bool,
    pub steering_mode: String,
    pub follow_up_mode: String,
    pub session_file: Option<String>,
    pub session_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_name: Option<String>,
    pub auto_compaction_enabled: bool,
    pub message_count: usize,
    pub pending_message_count: usize,
}

impl AgentSessionRuntime {
    pub async fn new(config: RuntimeConfig) -> Result<Arc<Self>, RuntimeError> {
        let mut model = resolve_model(&config)?;
        let mut thinking_level = clamp_thinking(&model, config.settings.default_thinking_level);
        let session = create_session(&config).await?;
        let mut session_name = None;
        for entry in session.branch().await? {
            match entry.payload {
                SessionPayload::ModelChange { provider, model_id } => {
                    if !config.model_explicit
                        && let Some(restored) = config.session_model(&provider, &model_id)
                    {
                        model = restored;
                    }
                }
                SessionPayload::ThinkingLevelChange {
                    thinking_level: restored,
                } => thinking_level = restored,
                SessionPayload::SessionInfo { name } => session_name = name,
                _ => {}
            }
        }
        thinking_level = clamp_thinking(&model, config.thinking.unwrap_or(thinking_level));
        let steering_mode = config.settings.steering_mode.clone();
        let follow_up_mode = config.settings.follow_up_mode.clone();
        let auto_compaction = config.settings.compaction.enabled;
        let auto_retry = config.settings.retry.enabled;
        let harness = build_harness(
            &config,
            &model,
            thinking_level,
            session.clone(),
            &steering_mode,
            &follow_up_mode,
        )?;
        let (events, _) = broadcast::channel(2_048);
        let runtime = Arc::new(Self {
            config,
            state: RwLock::new(RuntimeState {
                model,
                thinking_level,
                session,
                harness: harness.clone(),
                session_name,
                auto_compaction,
                auto_retry,
                steering_mode,
                follow_up_mode,
            }),
            events,
            bash_cancel: Mutex::new(None),
        });
        runtime.forward_events(harness);
        Ok(runtime)
    }

    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<AgentEvent> {
        self.events.subscribe()
    }

    fn forward_events(self: &Arc<Self>, harness: Arc<Harness>) {
        let mut receiver = harness.subscribe();
        let output = self.events.clone();
        tokio::spawn(async move {
            while let Ok(event) = receiver.recv().await {
                let _ = output.send(event);
            }
        });
    }

    pub async fn prompt(&self, message: impl Into<String>) -> Result<Vec<Message>, RuntimeError> {
        let harness = self.state.read().await.harness.clone();
        Ok(harness.prompt(message).await?)
    }

    pub async fn prompt_with_admission(
        &self,
        message: String,
        admitted: impl Future<Output = ()>,
    ) -> Result<Vec<Message>, RuntimeError> {
        let harness = self.state.read().await.harness.clone();
        Ok(harness.prompt_with_admission(message, admitted).await?)
    }

    pub async fn steer(&self, message: impl Into<String>) -> Result<(), RuntimeError> {
        self.state.read().await.harness.steer(message).await;
        Ok(())
    }

    pub async fn follow_up(&self, message: impl Into<String>) -> Result<(), RuntimeError> {
        self.state.read().await.harness.follow_up(message).await;
        Ok(())
    }

    pub async fn clear_queue(&self) -> (Vec<String>, Vec<String>) {
        self.state.read().await.harness.clear_queue().await
    }

    pub async fn abort(&self) {
        let harness = self.state.read().await.harness.clone();
        harness.abort().await;
    }
    pub async fn wait_for_idle(&self) {
        self.state
            .read()
            .await
            .harness
            .clone()
            .wait_for_idle()
            .await;
    }

    pub async fn snapshot(&self) -> Result<RuntimeSnapshot, RuntimeError> {
        let state = self.state.read().await;
        let entries = state.session.entries().await?;
        Ok(RuntimeSnapshot {
            model: state.model.clone(),
            thinking_level: state.thinking_level,
            is_streaming: state.harness.is_running(),
            is_compacting: false,
            steering_mode: state.steering_mode.clone(),
            follow_up_mode: state.follow_up_mode.clone(),
            session_file: state
                .session
                .path()
                .map(|path| path.to_string_lossy().into_owned()),
            session_id: state
                .session
                .header()
                .map_or_else(|| "memory".into(), |header| header.id),
            session_name: state.session_name.clone(),
            auto_compaction_enabled: state.auto_compaction,
            message_count: entries
                .iter()
                .filter(|entry| matches!(entry.payload, SessionPayload::Message { .. }))
                .count(),
            pending_message_count: state.harness.pending_message_count().await,
        })
    }

    pub async fn model_api(&self) -> String {
        self.state.read().await.model.api.clone()
    }

    pub async fn messages(&self) -> Result<Vec<Message>, RuntimeError> {
        Ok(self.state.read().await.session.build_context().await?)
    }

    pub async fn transcript(&self) -> Result<Vec<Message>, RuntimeError> {
        Ok(self
            .state
            .read()
            .await
            .session
            .branch()
            .await?
            .into_iter()
            .filter_map(|entry| match entry.payload {
                SessionPayload::Message { message } => Some(message),
                _ => None,
            })
            .collect())
    }
    pub async fn entries(
        &self,
    ) -> Result<(Vec<crate::session::SessionEntry>, Option<String>), RuntimeError> {
        let state = self.state.read().await;
        Ok((state.session.entries().await?, state.session.leaf().await?))
    }

    pub async fn set_model(
        self: &Arc<Self>,
        provider: &str,
        model_id: &str,
    ) -> Result<Model, RuntimeError> {
        let model = self
            .config
            .session_model(provider, model_id)
            .ok_or_else(|| RuntimeError::ModelNotFound(provider.into(), model_id.into()))?;
        self.reconfigure(Some(model.clone()), None).await?;
        Ok(model)
    }

    pub async fn set_thinking_level(
        self: &Arc<Self>,
        level: ThinkingLevel,
    ) -> Result<(), RuntimeError> {
        let model = self.state.read().await.model.clone();
        let level = clamp_thinking(&model, level);
        self.reconfigure(None, Some(level)).await
    }

    async fn reconfigure(
        self: &Arc<Self>,
        model: Option<Model>,
        thinking: Option<ThinkingLevel>,
    ) -> Result<(), RuntimeError> {
        let mut state = self.state.write().await;
        if state.harness.is_running() {
            return Err(RuntimeError::Busy);
        }
        let next_model = model.as_ref().unwrap_or(&state.model);
        let next_thinking = clamp_thinking(next_model, thinking.unwrap_or(state.thinking_level));
        let harness = build_harness(
            &self.config,
            next_model,
            next_thinking,
            state.session.clone(),
            &state.steering_mode,
            &state.follow_up_mode,
        )?;
        if let Some(model) = model {
            let entry = state
                .session
                .append(SessionPayload::ModelChange {
                    provider: model.provider.clone(),
                    model_id: model.id.clone(),
                })
                .await?;
            let _ = self.events.send(AgentEvent::EntryAppended { entry });
            state.model = model;
        }
        if thinking.is_some() || next_thinking != state.thinking_level {
            let entry = state
                .session
                .append(SessionPayload::ThinkingLevelChange {
                    thinking_level: next_thinking,
                })
                .await?;
            let _ = self.events.send(AgentEvent::EntryAppended { entry });
            state.thinking_level = next_thinking;
            let _ = self.events.send(AgentEvent::ThinkingLevelChanged {
                level: next_thinking,
            });
        }
        harness.set_auto_compaction(state.auto_compaction);
        harness.set_auto_retry(state.auto_retry);
        state.harness = harness.clone();
        drop(state);
        self.forward_events(harness);
        Ok(())
    }

    #[must_use]
    pub fn available_models(&self) -> Vec<Model> {
        self.config.registry.models().cloned().collect()
    }

    pub async fn selectable_models(&self) -> Vec<Model> {
        let current = self.state.read().await.model.clone();
        let mut models: Vec<_> = self
            .config
            .registry
            .models()
            .filter(|model| {
                model.provider == current.provider
                    || self.config.registry.overrides(&model.provider).is_some()
                    || provider_info(&model.provider).is_some_and(|info| {
                        info.env_vars
                            .iter()
                            .any(|name| std::env::var_os(name).is_some())
                    })
            })
            .cloned()
            .collect();
        if !models
            .iter()
            .any(|model| model.provider == current.provider && model.id == current.id)
        {
            models.insert(0, current);
        }
        models
    }

    pub async fn select_model(self: &Arc<Self>, pattern: &str) -> Result<Model, RuntimeError> {
        if let Some((provider, id)) = pattern.split_once('/')
            && let Some(model) = self.config.session_model(provider, id)
        {
            self.reconfigure(Some(model.clone()), None).await?;
            return Ok(model);
        }
        let (model, thinking) = self
            .config
            .registry
            .select(pattern, None)
            .map_err(|error| RuntimeError::Unsupported(error.to_string()))?;
        let model = model.clone();
        self.reconfigure(Some(model.clone()), thinking).await?;
        Ok(model)
    }

    pub async fn set_session_name(&self, name: String) -> Result<(), RuntimeError> {
        let name = name.trim().to_owned();
        if name.is_empty() {
            return Err(RuntimeError::Unsupported(
                "session name cannot be empty".into(),
            ));
        }
        let mut state = self.state.write().await;
        let entry = state
            .session
            .append(SessionPayload::SessionInfo {
                name: Some(name.clone()),
            })
            .await?;
        let _ = self.events.send(AgentEvent::EntryAppended { entry });
        state.session_name = Some(name);
        let _ = self.events.send(AgentEvent::SessionInfoChanged {
            name: state.session_name.clone(),
        });
        Ok(())
    }

    pub async fn new_session(
        self: &Arc<Self>,
        parent_session: Option<String>,
    ) -> Result<(), RuntimeError> {
        let path = default_session_path(
            &self.config.agent_dir,
            &self.config.cwd,
            self.config.settings.session_dir.as_deref(),
        );
        let session: Arc<dyn SessionStore> =
            Arc::new(JsonlSession::open_with_cwd(path, &self.config.cwd, parent_session).await?);
        self.replace_session(session).await
    }

    pub async fn export_html(&self, output: Option<&str>) -> Result<PathBuf, RuntimeError> {
        let state = self.state.read().await;
        let source = state.session.path().ok_or_else(|| {
            RuntimeError::Unsupported("Cannot export in-memory session to HTML".into())
        })?;
        if !tokio::fs::try_exists(source)
            .await
            .map_err(SessionError::from)?
        {
            return Err(RuntimeError::Unsupported(
                "Nothing to export yet - start a conversation first".into(),
            ));
        }
        let name = source.file_stem().unwrap_or_default().to_string_lossy();
        let path = output.map_or_else(
            || PathBuf::from(format!("pi-session-{name}.html")),
            PathBuf::from,
        );
        let entries = state.session.entries().await?;
        let data = serde_json::json!({
            "header":state.session.header(),
            "entries":entries,
            "leafId":state.session.leaf().await?,
        });
        let title = state.session_name.as_deref().unwrap_or("Pi session");
        let title = escape_html(title);
        let mut html = format!(
            "<!doctype html><meta charset=utf-8><meta name=viewport content=\"width=device-width\">\
             <title>{title}</title><style>body{{font:16px system-ui;max-width:52rem;margin:2rem auto;padding:0 1rem}}\
             pre{{white-space:pre-wrap;overflow-wrap:anywhere}}article{{border-bottom:1px solid #888;padding:.5rem 0}}\
             h2{{font-size:1rem}}</style><h1>{title}</h1>",
        );
        for entry in state.session.branch().await? {
            let (role, body) = match entry.payload {
                SessionPayload::Message {
                    message: Message::User { content, .. },
                } => (
                    "User".to_owned(),
                    content
                        .into_iter()
                        .map(|block| match block {
                            crate::protocol::UserContent::Text { text } => text,
                        })
                        .collect::<Vec<_>>()
                        .join("\n"),
                ),
                SessionPayload::Message {
                    message:
                        Message::Assistant {
                            content,
                            error_message,
                            ..
                        },
                } => (
                    "Assistant".to_owned(),
                    content
                        .into_iter()
                        .map(|block| match block {
                            crate::protocol::AssistantContent::Text { text } => text,
                            crate::protocol::AssistantContent::Thinking { thinking, .. } => {
                                format!("Thinking: {thinking}")
                            }
                            crate::protocol::AssistantContent::ToolCall {
                                name, arguments, ..
                            } => format!("{name} {arguments}"),
                        })
                        .chain(error_message)
                        .collect::<Vec<_>>()
                        .join("\n"),
                ),
                SessionPayload::Message {
                    message:
                        Message::ToolResult {
                            tool_name, content, ..
                        },
                } => (tool_name, content),
                SessionPayload::Message {
                    message:
                        Message::BashExecution {
                            command, output, ..
                        },
                } => ("Shell".to_owned(), format!("$ {command}\n{output}")),
                SessionPayload::Compaction { summary, .. }
                | SessionPayload::BranchSummary { summary, .. } => ("Summary".to_owned(), summary),
                _ => continue,
            };
            use std::fmt::Write as _;
            write!(
                html,
                "<article><h2>{}</h2><pre>{}</pre></article>",
                escape_html(&role),
                escape_html(&body)
            )
            .expect("writing to String cannot fail");
        }
        let branch_data =
            escape_html(&serde_json::to_string_pretty(&data).expect("session serialization"));
        html.push_str(&format!(
            "<details><summary>Session entries</summary><pre>{branch_data}</pre></details>\n"
        ));

        if tokio::fs::try_exists(&path)
            .await
            .map_err(SessionError::from)?
            && tokio::fs::canonicalize(&path)
                .await
                .map_err(SessionError::from)?
                == tokio::fs::canonicalize(source)
                    .await
                    .map_err(SessionError::from)?
        {
            return Err(RuntimeError::Unsupported(
                "cannot overwrite the session file".into(),
            ));
        }
        let temporary = path.with_file_name(format!(".pi-export-{}.tmp", uuid::Uuid::new_v4()));
        let result = async {
            let mut file = tokio::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temporary)
                .await?;
            file.write_all(html.as_bytes()).await?;
            file.flush().await?;
            drop(file);
            tokio::fs::rename(&temporary, &path).await
        }
        .await;
        if let Err(error) = result {
            let _ = tokio::fs::remove_file(&temporary).await;
            return Err(SessionError::from(error).into());
        }
        Ok(path)
    }

    pub async fn switch_session(
        self: &Arc<Self>,
        path: impl AsRef<Path>,
    ) -> Result<(), RuntimeError> {
        self.open_session(path.as_ref(), false, false).await
    }

    pub async fn open_session(
        self: &Arc<Self>,
        path: &Path,
        continue_in_current_directory: bool,
        fork: bool,
    ) -> Result<(), RuntimeError> {
        let path = tokio::fs::canonicalize(path)
            .await
            .map_err(SessionError::from)?;
        let session = JsonlSession::open_with_cwd(path, &self.config.cwd, None).await?;
        if fork {
            let destination = default_session_path(
                &self.config.agent_dir,
                &self.config.cwd,
                self.config.settings.session_dir.as_deref(),
            );
            session.fork_to(&destination, &self.config.cwd).await?;
            let fork = JsonlSession::open(&destination).await?;
            return self.replace_session(Arc::new(fork)).await;
        }
        if !continue_in_current_directory {
            session.check_cwd().await?;
        }
        self.replace_session(Arc::new(session)).await
    }

    pub async fn fork(
        self: &Arc<Self>,
        entry_id: String,
        include_target: bool,
    ) -> Result<String, RuntimeError> {
        let state = self.state.read().await;
        if state.harness.is_running() {
            return Err(RuntimeError::Busy);
        }
        let source_path = state.session.path().map(Path::to_path_buf);
        let entries = state.session.entries().await?;
        drop(state);
        let branch = crate::session::branch_at(&entries, Some(&entry_id))?;
        let target = branch.len() - 1;
        let selected_text = match &branch[target].payload {
            SessionPayload::Message {
                message: Message::User { content, .. },
            } => content
                .iter()
                .map(|block| match block {
                    crate::protocol::UserContent::Text { text } => text.as_str(),
                })
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        };
        let path = default_session_path(
            &self.config.agent_dir,
            &self.config.cwd,
            self.config.settings.session_dir.as_deref(),
        );
        let end = if include_target { target + 1 } else { target };
        JsonlSession::write_fork(
            &path,
            &self.config.cwd,
            source_path.as_deref(),
            &branch[..end],
        )
        .await?;
        self.replace_session(Arc::new(JsonlSession::open(&path).await?))
            .await?;
        Ok(selected_text)
    }

    pub async fn navigate_tree(
        self: &Arc<Self>,
        id: &str,
        summarize: Option<&str>,
    ) -> Result<(), RuntimeError> {
        let state = self.state.read().await;
        if state.harness.is_running() {
            return Err(RuntimeError::Busy);
        }
        let session = state.session.clone();
        let entries = session.entries().await?;
        if !entries.iter().any(|entry| entry.id == id) {
            return Err(RuntimeError::Unsupported(format!("entry not found: {id}")));
        }
        let previous = session.branch().await?;
        let previous_leaf = previous.last().map(|entry| entry.id.clone());
        let summary =
            if let (Some(instructions), Some(from_id)) = (summarize, previous_leaf.as_ref()) {
                let by_id = entries
                    .iter()
                    .map(|entry| (entry.id.as_str(), entry))
                    .collect::<std::collections::HashMap<_, _>>();
                let mut retained = std::collections::HashSet::new();
                let mut target = Some(id);
                while let Some(id) = target {
                    if !retained.insert(id) {
                        break;
                    }
                    target = by_id.get(id).and_then(|entry| entry.parent_id.as_deref());
                }
                let messages = previous
                    .into_iter()
                    .filter(|entry| !retained.contains(entry.id.as_str()))
                    .filter_map(|entry| match entry.payload {
                        SessionPayload::Message { message } => Some(message),
                        _ => None,
                    })
                    .collect::<Vec<_>>();
                if messages.is_empty() {
                    None
                } else {
                    let (summary, usage) = state
                        .harness
                        .summarize_branch(&messages, instructions)
                        .await?;
                    Some(SessionPayload::BranchSummary {
                        from_id: from_id.clone(),
                        summary,
                        details: None,
                        usage: Some(usage),
                        from_hook: false,
                    })
                }
            } else {
                None
            };
        session.set_leaf(Some(id.to_owned())).await?;
        if let Some(summary) = summary
            && let Err(error) = session.append(summary).await
        {
            session.set_leaf(previous_leaf).await?;
            return Err(error.into());
        }
        drop(state);
        self.replace_session(session).await
    }

    pub async fn clone_session(self: &Arc<Self>) -> Result<(), RuntimeError> {
        let leaf = self
            .state
            .read()
            .await
            .session
            .leaf()
            .await?
            .ok_or_else(|| RuntimeError::Unsupported("cannot clone an empty session".into()))?;
        self.fork(leaf, true).await.map(|_| ())
    }

    async fn replace_session(
        self: &Arc<Self>,
        session: Arc<dyn SessionStore>,
    ) -> Result<(), RuntimeError> {
        let branch = session.branch().await?;
        let mut state = self.state.write().await;
        if state.harness.is_running() {
            return Err(RuntimeError::Busy);
        }
        let mut restored_name = None;
        let mut restored_model = state.model.clone();
        let mut restored_thinking = state.thinking_level;
        for entry in &branch {
            match &entry.payload {
                SessionPayload::ModelChange { provider, model_id } => {
                    if let Some(model) = self.config.session_model(provider, model_id) {
                        restored_model = model;
                    }
                }
                SessionPayload::ThinkingLevelChange { thinking_level } => {
                    restored_thinking = *thinking_level;
                }
                SessionPayload::SessionInfo { name } => restored_name = name.clone(),
                _ => {}
            }
        }
        restored_thinking = clamp_thinking(&restored_model, restored_thinking);
        let harness = build_harness(
            &self.config,
            &restored_model,
            restored_thinking,
            session.clone(),
            &state.steering_mode,
            &state.follow_up_mode,
        )?;
        harness.set_auto_compaction(state.auto_compaction);
        harness.set_auto_retry(state.auto_retry);
        state.session = session;
        state.harness = harness.clone();
        state.model = restored_model;
        state.thinking_level = restored_thinking;
        state.session_name = restored_name;
        drop(state);
        self.forward_events(harness);
        Ok(())
    }

    pub async fn set_auto_compaction(&self, enabled: bool) {
        let mut state = self.state.write().await;
        state.auto_compaction = enabled;
        state.harness.set_auto_compaction(enabled);
    }
    pub async fn set_auto_retry(&self, enabled: bool) {
        let mut state = self.state.write().await;
        state.auto_retry = enabled;
        state.harness.set_auto_retry(enabled);
    }

    pub async fn execute_bash(
        &self,
        command: &str,
        exclude_from_context: bool,
    ) -> Result<ValueBashResult, RuntimeError> {
        if self.state.read().await.harness.is_running() {
            return Err(RuntimeError::Busy);
        }
        let tool = self
            .config
            .tools
            .get("bash")
            .ok_or_else(|| RuntimeError::Unsupported("bash tool is disabled".into()))?;
        let cancel = CancellationToken::new();
        {
            let mut active = self.bash_cancel.lock().await;
            if active.is_some() {
                return Err(RuntimeError::Busy);
            }
            *active = Some(cancel.clone());
        }
        let (updates, _receiver) = tokio::sync::mpsc::unbounded_channel();
        let result = tool
            .execute(serde_json::json!({"command":command}), updates, cancel)
            .await;
        *self.bash_cancel.lock().await = None;
        let output = result?;
        let exit_code = output
            .content
            .lines()
            .find_map(|line| line.strip_prefix("Process exited with code "))
            .and_then(|value| value.parse().ok());
        let full_output_path = output
            .content
            .lines()
            .find_map(|line| line.strip_prefix("Full output: "))
            .map(str::to_owned);
        let result = ValueBashResult {
            output: output.content,
            exit_code,
            cancelled: false,
            truncated: full_output_path.is_some(),
            full_output_path,
        };
        let entry = self
            .state
            .read()
            .await
            .session
            .append(SessionPayload::Message {
                message: Message::BashExecution {
                    command: command.to_owned(),
                    output: result.output.clone(),
                    exit_code: result.exit_code,
                    cancelled: result.cancelled,
                    truncated: result.truncated,
                    full_output_path: result.full_output_path.clone(),
                    timestamp: crate::protocol::now_ms(),
                    exclude_from_context,
                },
            })
            .await?;
        let _ = self.events.send(AgentEvent::EntryAppended { entry });
        Ok(result)
    }

    pub async fn abort_bash(&self) {
        if let Some(cancel) = self.bash_cancel.lock().await.as_ref() {
            cancel.cancel();
        }
    }

    pub async fn compact(
        &self,
        instructions: Option<&str>,
    ) -> Result<Option<crate::agent::CompactionResult>, RuntimeError> {
        let harness = self.state.read().await.harness.clone();
        Ok(harness.compact(instructions).await?)
    }

    pub async fn set_queue_mode(
        self: &Arc<Self>,
        steering: bool,
        mode: &str,
    ) -> Result<(), RuntimeError> {
        if !matches!(mode, "all" | "one-at-a-time") {
            return Err(RuntimeError::Unsupported(format!(
                "invalid queue mode: {mode}"
            )));
        }
        let mut state = self.state.write().await;
        if state.harness.is_running() {
            return Err(RuntimeError::Busy);
        }
        if steering {
            state.steering_mode = mode.into();
        } else {
            state.follow_up_mode = mode.into();
        }
        let harness = build_harness(
            &self.config,
            &state.model,
            state.thinking_level,
            state.session.clone(),
            &state.steering_mode,
            &state.follow_up_mode,
        )?;
        harness.set_auto_compaction(state.auto_compaction);
        harness.set_auto_retry(state.auto_retry);
        state.harness = harness.clone();
        drop(state);
        self.forward_events(harness);
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ValueBashResult {
    pub output: String,
    pub exit_code: Option<i32>,
    pub cancelled: bool,
    pub truncated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub full_output_path: Option<String>,
}

fn escape_html(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn resolve_model(config: &RuntimeConfig) -> Result<Model, RuntimeError> {
    let provider = config.provider.as_str();
    let requested = config.model.as_deref();
    if provider == OPENAI_COMPATIBLE {
        return requested
            .and_then(|model| config.session_model(provider, model))
            .ok_or_else(|| {
                ProviderConfigError::MissingOption {
                    provider: provider.into(),
                    option: "--model",
                }
                .into()
            });
    }
    let default = provider_info(provider);
    let id = requested
        .or_else(|| default.map(|info| info.default_model))
        .or_else(|| {
            config
                .registry
                .models()
                .find(|model| model.provider == provider)
                .map(|model| model.id.as_str())
        })
        .ok_or_else(|| ProviderConfigError::Unknown(provider.into()))?;
    if let Some(model) = config.session_model(provider, id) {
        return Ok(model);
    }
    if provider == "radius" {
        return Ok(Model {
            id: id.into(),
            name: id.into(),
            api: "pi-messages".into(),
            provider: provider.into(),
            base_url: default
                .expect("radius is a built-in provider")
                .default_base_url
                .into(),
            reasoning: true,
            input: vec!["text".into()],
            cost: ModelCost::default(),
            context_window: 1_048_576,
            max_tokens: 131_072,
            headers: Default::default(),
            compat: None,
            thinking_level_map: Default::default(),
        });
    }
    Err(RuntimeError::ModelNotFound(provider.into(), id.into()))
}

fn compatible_model(id: &str, base_url: Option<&str>) -> Model {
    Model {
        id: id.into(),
        name: id.into(),
        api: "openai-completions".into(),
        provider: OPENAI_COMPATIBLE.into(),
        base_url: base_url.unwrap_or_default().into(),
        reasoning: false,
        input: vec!["text".into()],
        cost: ModelCost::default(),
        context_window: 32_768,
        max_tokens: 0, // Use the server's output limit.
        headers: Default::default(),
        compat: None,
        thinking_level_map: Default::default(),
    }
}

fn clamp_thinking(model: &Model, requested: ThinkingLevel) -> ThinkingLevel {
    let available = model.available_thinking_levels();
    if available.contains(&requested) {
        return requested;
    }
    let requested_index = ThinkingLevel::ALL
        .iter()
        .position(|level| *level == requested)
        .unwrap_or(0);
    ThinkingLevel::ALL[requested_index..]
        .iter()
        .chain(ThinkingLevel::ALL[..requested_index].iter().rev())
        .copied()
        .find(|level| available.contains(level))
        .unwrap_or(ThinkingLevel::Off)
}

async fn create_session(config: &RuntimeConfig) -> Result<Arc<dyn SessionStore>, SessionError> {
    if config.ephemeral {
        return Ok(Arc::new(MemorySession::default()));
    }
    let path = config.session.clone().unwrap_or_else(|| {
        default_session_path(
            &config.agent_dir,
            &config.cwd,
            config.settings.session_dir.as_deref(),
        )
    });
    let session = JsonlSession::open_with_cwd(path, &config.cwd, None).await?;
    if !config.allow_missing_session_cwd {
        session.check_cwd().await?;
    }
    Ok(Arc::new(session))
}

fn build_harness(
    config: &RuntimeConfig,
    model: &Model,
    thinking: ThinkingLevel,
    session: Arc<dyn SessionStore>,
    steering_mode: &str,
    follow_up_mode: &str,
) -> Result<Arc<Harness>, RuntimeError> {
    let base_url = config
        .base_url_for(&model.provider)
        .unwrap_or(&model.base_url);
    let provider: Arc<dyn crate::provider::Provider> = if model.api == "openai-codex-responses" {
        crate::model_registry::validate_endpoint(base_url).map_err(|_| {
            ProviderConfigError::InvalidBaseUrl {
                provider: model.provider.clone(),
            }
        })?;
        Arc::new(
            crate::provider::OpenAiProvider::new("", &model.id)
                .with_provider_name(&model.provider)
                .with_base_url(base_url)
                .with_endpoint("codex/responses")
                .with_codex_compat()
                .with_codex_auth_dir(&config.agent_dir)
                .with_header("originator", "pi")
                .with_header("openai-beta", "responses=experimental")
                .with_context_window(model.context_window),
        )
    } else if let Some(overrides) = config.registry.overrides(&model.provider) {
        crate::provider::create_configured_provider(model, overrides, base_url)?
    } else {
        create_provider(&model.provider, Some(&model.id), Some(base_url))?
    };
    let mut harness = HarnessConfig::new(&config.system_prompt);
    harness.steering_mode = queue_mode(steering_mode);
    harness.follow_up_mode = queue_mode(follow_up_mode);
    harness.thinking_level = thinking;
    harness.thinking_budget = config.settings.thinking_budgets.get(&thinking).copied();
    harness.http_idle_timeout_ms = config.settings.http_idle_timeout_ms;
    harness.model = Some(model.clone());
    harness.session_id = session.header().map(|header| header.id);
    harness.max_turns = config.max_turns;
    harness.compaction = CompactionSettings {
        enabled: config.settings.compaction.enabled,
        reserve_tokens: config.settings.compaction.reserve_tokens,
        keep_recent_tokens: config.settings.compaction.keep_recent_tokens,
    };
    harness.retry_enabled = config.settings.retry.enabled;
    harness.max_retries = config
        .settings
        .retry
        .provider
        .max_retries
        .unwrap_or(config.settings.retry.max_retries);
    harness.retry_base_delay_ms = config.settings.retry.base_delay_ms;
    harness.max_retry_delay_ms = config.settings.retry.provider.max_retry_delay_ms;
    Ok(Arc::new(Harness::new(
        provider,
        session,
        config.tools.clone(),
        Arc::new(AllowAllPolicy),
        harness,
    )))
}

fn queue_mode(value: &str) -> QueueMode {
    if value == "all" {
        QueueMode::All
    } else {
        QueueMode::OneAtATime
    }
}

pub fn default_session_path(agent_dir: &Path, cwd: &Path, custom_dir: Option<&Path>) -> PathBuf {
    if let Some(directory) = custom_dir {
        return directory.join(format!("{}.jsonl", uuid::Uuid::now_v7()));
    }
    let resolved = cwd.to_string_lossy();
    let stripped = resolved.trim_start_matches(['/', '\\']);
    let safe = stripped.replace(['/', '\\', ':'], "-");
    agent_dir
        .join("sessions")
        .join(format!("--{safe}--"))
        .join(format!("{}.jsonl", uuid::Uuid::now_v7()))
}
