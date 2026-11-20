use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Serialize;
use tokio::sync::{Mutex, RwLock, broadcast};
use tokio_util::sync::CancellationToken;

use crate::agent::{HarnessConfig, QueueMode};
use crate::context::CompactionSettings;
use crate::model::{Model, ModelCost, ThinkingLevel, all_models, find_model};
use crate::permission::AllowAllPolicy;
use crate::protocol::{AgentEvent, Message};
use crate::provider::{OPENAI_COMPATIBLE, ProviderConfigError, create_provider, provider_info};
use crate::session::{JsonlSession, MemorySession, SessionError, SessionPayload, SessionStore};
use crate::settings::Settings;
use crate::tools::ToolError;
use crate::tools::ToolRegistry;
use crate::{Harness, RunError};

#[derive(Clone)]
pub struct RuntimeConfig {
    pub cwd: PathBuf,
    pub agent_dir: PathBuf,
    pub system_prompt: String,
    pub provider: String,
    pub model: Option<String>,
    pub base_url: Option<String>,
    pub max_turns: Option<usize>,
    pub session: Option<PathBuf>,
    pub ephemeral: bool,
    pub settings: Settings,
    pub tools: ToolRegistry,
}

impl RuntimeConfig {
    fn base_url_for(&self, provider: &str) -> Option<&str> {
        self.base_url.as_deref().or_else(|| {
            if self.settings.default_provider.as_deref() == Some(provider) {
                self.settings.default_base_url.as_deref()
            } else {
                None
            }
        })
    }

    fn session_model(&self, provider: &str, model: &str) -> Option<Model> {
        if self.provider == OPENAI_COMPATIBLE {
            return (provider == OPENAI_COMPATIBLE && !model.trim().is_empty())
                .then(|| compatible_model(model, self.base_url_for(provider)));
        }
        find_model(provider, model).cloned()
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
                    if let Some(restored) = config.session_model(&provider, &model_id) {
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
        thinking_level = clamp_thinking(&model, thinking_level);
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

    pub async fn steer(&self, message: impl Into<String>) -> Result<(), RuntimeError> {
        let harness = self.state.read().await.harness.clone();
        if !harness.is_running() {
            return Err(RuntimeError::NotStreaming);
        }
        harness.steer(message).await;
        Ok(())
    }

    pub async fn follow_up(&self, message: impl Into<String>) -> Result<(), RuntimeError> {
        let harness = self.state.read().await.harness.clone();
        if !harness.is_running() {
            return Err(RuntimeError::NotStreaming);
        }
        harness.follow_up(message).await;
        Ok(())
    }

    pub async fn abort(&self) {
        self.state.read().await.harness.abort().await;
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

    pub async fn messages(&self) -> Result<Vec<Message>, RuntimeError> {
        Ok(self.state.read().await.session.build_context().await?)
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
        if let Some(thinking) = thinking {
            let entry = state
                .session
                .append(SessionPayload::ThinkingLevelChange {
                    thinking_level: thinking,
                })
                .await?;
            let _ = self.events.send(AgentEvent::EntryAppended { entry });
            state.thinking_level = thinking;
            let _ = self
                .events
                .send(AgentEvent::ThinkingLevelChanged { level: thinking });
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

    #[must_use]
    pub fn available_models(&self) -> Vec<Model> {
        all_models().cloned().collect()
    }

    pub(crate) async fn rpc_available_models(&self) -> Vec<Model> {
        if self.config.provider == OPENAI_COMPATIBLE {
            return vec![self.state.read().await.model.clone()];
        }
        self.available_models()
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

    pub async fn switch_session(
        self: &Arc<Self>,
        path: impl AsRef<Path>,
    ) -> Result<(), RuntimeError> {
        let session: Arc<dyn SessionStore> =
            Arc::new(JsonlSession::open_with_cwd(path, &self.config.cwd, None).await?);
        self.replace_session(session).await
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
        let source_path = state
            .session
            .path()
            .map(|path| path.to_string_lossy().into_owned());
        let branch = state.session.branch().await?;
        drop(state);
        let target = branch
            .iter()
            .position(|entry| entry.id == entry_id)
            .ok_or_else(|| RuntimeError::Unsupported(format!("entry not found: {entry_id}")))?;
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
        let session: Arc<dyn SessionStore> =
            Arc::new(JsonlSession::open_with_cwd(path, &self.config.cwd, source_path).await?);
        let end = if include_target { target + 1 } else { target };
        for entry in &branch[..end] {
            session.append(entry.payload.clone()).await?;
        }
        self.replace_session(session).await?;
        Ok(selected_text)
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
        for entry in &branch {
            match &entry.payload {
                SessionPayload::ModelChange { provider, model_id } => {
                    if let Some(model) = self.config.session_model(provider, model_id) {
                        state.model = model;
                    }
                }
                SessionPayload::ThinkingLevelChange { thinking_level } => {
                    state.thinking_level = *thinking_level;
                }
                SessionPayload::SessionInfo { name } => restored_name = name.clone(),
                _ => {}
            }
        }
        state.thinking_level = clamp_thinking(&state.model, state.thinking_level);
        let harness = build_harness(
            &self.config,
            &state.model,
            state.thinking_level,
            session.clone(),
            &state.steering_mode,
            &state.follow_up_mode,
        )?;
        harness.set_auto_compaction(state.auto_compaction);
        harness.set_auto_retry(state.auto_retry);
        state.session = session;
        state.harness = harness.clone();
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
    let default =
        provider_info(provider).ok_or_else(|| ProviderConfigError::Unknown(provider.into()))?;
    let id = requested.unwrap_or(default.default_model);
    if let Some(model) = find_model(provider, id) {
        return Ok(model.clone());
    }
    if provider == "radius" {
        return Ok(Model {
            id: id.into(),
            name: id.into(),
            api: "pi-messages".into(),
            provider: provider.into(),
            base_url: default.default_base_url.into(),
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
    Ok(Arc::new(
        JsonlSession::open_with_cwd(path, &config.cwd, None).await?,
    ))
}

fn build_harness(
    config: &RuntimeConfig,
    model: &Model,
    thinking: ThinkingLevel,
    session: Arc<dyn SessionStore>,
    steering_mode: &str,
    follow_up_mode: &str,
) -> Result<Arc<Harness>, RuntimeError> {
    let provider = create_provider(
        &model.provider,
        Some(&model.id),
        config
            .base_url_for(&model.provider)
            .or(Some(&model.base_url)),
    )?;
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

fn default_session_path(agent_dir: &Path, cwd: &Path, custom_dir: Option<&Path>) -> PathBuf {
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
