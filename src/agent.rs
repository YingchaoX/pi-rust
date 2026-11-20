use std::collections::{BTreeSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use futures_util::stream::{FuturesUnordered, StreamExt};
use serde_json::Value;
use tokio::sync::Notify;
use tokio::sync::{Mutex, broadcast, mpsc};
use tokio_util::sync::CancellationToken;

use crate::context::{
    CompactionSettings, estimate_tokens, select_cut_point, should_compact, summarization_prompt,
    total_context_tokens,
};
use crate::model::Model;
use crate::model::ThinkingLevel;
use crate::permission::{PolicyDecision, ToolPolicy};
use crate::protocol::{
    AgentEvent, AssistantContent, Message, ProviderEvent, StopReason, Usage, now_ms,
};
use crate::provider::{Provider, ProviderError, ProviderRequest};
use crate::session::{SessionError, SessionPayload, SessionStore};
use crate::tools::{ToolOutput, ToolRegistry};

#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CompactionResult {
    pub summary: String,
    pub first_kept_entry_id: String,
    pub tokens_before: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimated_tokens_after: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub details: Option<Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueMode {
    OneAtATime,
    All,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolExecutionMode {
    Sequential,
    Parallel,
}

#[derive(Debug, Clone)]
pub struct HarnessConfig {
    pub system_prompt: String,
    pub steering_mode: QueueMode,
    pub follow_up_mode: QueueMode,
    pub tool_execution: ToolExecutionMode,
    pub max_turns: Option<usize>,
    pub compaction: CompactionSettings,
    pub thinking_level: ThinkingLevel,
    pub thinking_budget: Option<u64>,
    pub http_idle_timeout_ms: Option<u64>,
    pub session_id: Option<String>,
    pub model: Option<Model>,
    pub retry_enabled: bool,
    pub max_retries: usize,
    pub retry_base_delay_ms: u64,
    pub max_retry_delay_ms: u64,
}

impl HarnessConfig {
    #[must_use]
    pub fn new(system_prompt: impl Into<String>) -> Self {
        Self {
            system_prompt: system_prompt.into(),
            steering_mode: QueueMode::OneAtATime,
            follow_up_mode: QueueMode::OneAtATime,
            tool_execution: ToolExecutionMode::Parallel,
            max_turns: None,
            compaction: CompactionSettings::default(),
            thinking_level: ThinkingLevel::Off,
            thinking_budget: None,
            http_idle_timeout_ms: None,
            session_id: None,
            model: None,
            retry_enabled: true,
            max_retries: 3,
            retry_base_delay_ms: 2_000,
            max_retry_delay_ms: 60_000,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum RunError {
    #[error("agent is already running")]
    Busy,
    #[error(transparent)]
    Provider(#[from] ProviderError),
    #[error(transparent)]
    Session(#[from] SessionError),
    #[error("maximum turn count reached")]
    MaxTurns,
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
enum StreamBlock {
    Text(Option<usize>),
    Thinking(Option<usize>),
    Tool(usize),
}

pub struct Harness {
    provider: Arc<dyn Provider>,
    session: Arc<dyn SessionStore>,
    tools: ToolRegistry,
    policy: Arc<dyn ToolPolicy>,
    config: HarnessConfig,
    events: broadcast::Sender<AgentEvent>,
    steer_queue: Mutex<VecDeque<Message>>,
    follow_up_queue: Mutex<VecDeque<Message>>,
    running: AtomicBool,
    cancel: Mutex<Option<CancellationToken>>,
    idle: Notify,
    auto_compaction: AtomicBool,
    auto_retry: AtomicBool,
}

impl Harness {
    #[must_use]
    pub fn new(
        provider: Arc<dyn Provider>,
        session: Arc<dyn SessionStore>,
        tools: ToolRegistry,
        policy: Arc<dyn ToolPolicy>,
        config: HarnessConfig,
    ) -> Self {
        let (events, _) = broadcast::channel(1_024);
        let auto_compaction = config.compaction.enabled;
        let auto_retry = config.retry_enabled;
        Self {
            provider,
            session,
            tools,
            policy,
            config,
            events,
            steer_queue: Mutex::new(VecDeque::new()),
            follow_up_queue: Mutex::new(VecDeque::new()),
            running: AtomicBool::new(false),
            cancel: Mutex::new(None),
            idle: Notify::new(),
            auto_compaction: AtomicBool::new(auto_compaction),
            auto_retry: AtomicBool::new(auto_retry),
        }
    }

    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<AgentEvent> {
        self.events.subscribe()
    }

    pub async fn steer(&self, text: impl Into<String>) {
        self.steer_queue.lock().await.push_back(Message::user(text));
        self.emit_queue_update().await;
    }

    pub async fn follow_up(&self, text: impl Into<String>) {
        self.follow_up_queue
            .lock()
            .await
            .push_back(Message::user(text));
        self.emit_queue_update().await;
    }

    pub async fn abort(&self) {
        if let Some(cancel) = self.cancel.lock().await.as_ref() {
            cancel.cancel();
        }
    }

    pub async fn clear_queue(&self) -> (Vec<String>, Vec<String>) {
        let mut steering = self.steer_queue.lock().await;
        let mut follow_up = self.follow_up_queue.lock().await;
        let removed = (
            steering
                .drain(..)
                .map(|message| Self::queued_text(&message))
                .collect(),
            follow_up
                .drain(..)
                .map(|message| Self::queued_text(&message))
                .collect(),
        );
        drop(follow_up);
        drop(steering);
        self.emit_queue_update().await;
        removed
    }

    pub async fn prompt(&self, text: impl Into<String>) -> Result<Vec<Message>, RunError> {
        self.prompt_with_admission(text, std::future::ready(()))
            .await
    }

    pub async fn prompt_with_admission(
        &self,
        text: impl Into<String>,
        admitted: impl Future<Output = ()>,
    ) -> Result<Vec<Message>, RunError> {
        let mut active = self.cancel.lock().await;
        if self.running.swap(true, Ordering::AcqRel) {
            return Err(RunError::Busy);
        }
        let cancel = CancellationToken::new();
        *active = Some(cancel.clone());
        drop(active);
        admitted.await;
        let result = self.run(Message::user(text), cancel.clone()).await;
        *self.cancel.lock().await = None;
        self.running.store(false, Ordering::Release);
        self.emit(AgentEvent::AgentSettled {
            aborted: cancel.is_cancelled(),
        });
        self.idle.notify_waiters();
        result
    }

    #[must_use]
    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire)
    }

    pub async fn wait_for_idle(&self) {
        loop {
            let idle = self.idle.notified();
            if !self.is_running() {
                break;
            }
            idle.await;
        }
    }

    pub async fn pending_message_count(&self) -> usize {
        self.steer_queue.lock().await.len() + self.follow_up_queue.lock().await.len()
    }

    pub fn set_auto_compaction(&self, enabled: bool) {
        self.auto_compaction.store(enabled, Ordering::Release);
    }
    pub fn set_auto_retry(&self, enabled: bool) {
        self.auto_retry.store(enabled, Ordering::Release);
    }

    async fn run(
        &self,
        prompt: Message,
        cancel: CancellationToken,
    ) -> Result<Vec<Message>, RunError> {
        let mut new_messages = vec![prompt.clone()];
        self.emit(AgentEvent::AgentStart);
        if let Some(model) = &self.config.model {
            let branch = self.session.branch().await?;
            let saved_model = branch.iter().rev().find_map(|entry| match &entry.payload {
                SessionPayload::ModelChange { provider, model_id } => Some((provider, model_id)),
                _ => None,
            });
            if saved_model != Some((&model.provider, &model.id)) {
                self.append_payload(SessionPayload::ModelChange {
                    provider: model.provider.clone(),
                    model_id: model.id.clone(),
                })
                .await?;
            }
            let saved_thinking = branch
                .iter()
                .rev()
                .find_map(|entry| match entry.payload {
                    SessionPayload::ThinkingLevelChange { thinking_level } => Some(thinking_level),
                    _ => None,
                })
                .unwrap_or_default();
            if saved_thinking != self.config.thinking_level {
                self.append_payload(SessionPayload::ThinkingLevelChange {
                    thinking_level: self.config.thinking_level,
                })
                .await?;
            }
        }
        self.emit(AgentEvent::TurnStart);
        self.emit(AgentEvent::MessageStart {
            message: prompt.clone(),
        });
        self.append_payload(SessionPayload::Message {
            message: prompt.clone(),
        })
        .await?;
        self.emit(AgentEvent::MessageEnd { message: prompt });
        let mut first_turn = true;
        let mut pending: Vec<Message> = Vec::new();
        let mut turns = 0_usize;

        loop {
            if !first_turn {
                self.emit(AgentEvent::TurnStart);
            }
            first_turn = false;
            turns += 1;
            if self.config.max_turns.is_some_and(|maximum| turns > maximum) {
                self.emit(AgentEvent::AgentEnd {
                    messages: new_messages.clone(),
                    will_retry: false,
                });
                return Err(RunError::MaxTurns);
            }

            for message in pending.drain(..) {
                self.emit(AgentEvent::MessageStart {
                    message: message.clone(),
                });
                self.append_payload(SessionPayload::Message {
                    message: message.clone(),
                })
                .await?;
                self.emit(AgentEvent::MessageEnd {
                    message: message.clone(),
                });
                new_messages.push(message);
            }

            let assistant = match self.stream_with_recovery(&cancel).await {
                Ok(message) => message,
                Err(error) => {
                    let message = Message::Assistant {
                        content: Vec::new(),
                        stop_reason: if cancel.is_cancelled() {
                            StopReason::Aborted
                        } else {
                            StopReason::Error
                        },
                        usage: Usage::default(),
                        provider: self.provider.name().into(),
                        model: self.provider.model().into(),
                        timestamp: now_ms(),
                        error_message: Some(error.to_string()),
                    };
                    self.append_payload(SessionPayload::Message {
                        message: message.clone(),
                    })
                    .await?;
                    self.emit(AgentEvent::MessageEnd {
                        message: message.clone(),
                    });
                    new_messages.push(message.clone());
                    self.emit(AgentEvent::TurnEnd {
                        message,
                        tool_results: Vec::new(),
                    });
                    self.emit(AgentEvent::AgentEnd {
                        messages: new_messages.clone(),
                        will_retry: false,
                    });
                    return Err(error);
                }
            };
            self.append_payload(SessionPayload::Message {
                message: assistant.clone(),
            })
            .await?;
            self.emit(AgentEvent::MessageEnd {
                message: assistant.clone(),
            });
            new_messages.push(assistant.clone());

            let calls = assistant
                .assistant_content()
                .unwrap_or_default()
                .iter()
                .filter_map(|block| match block {
                    AssistantContent::ToolCall {
                        id,
                        name,
                        arguments,
                        ..
                    } => Some((id.clone(), name.clone(), arguments.clone())),
                    _ => None,
                })
                .collect::<Vec<_>>();
            let (tool_results, terminate) = if calls.is_empty() {
                (Vec::new(), false)
            } else if matches!(
                &assistant,
                Message::Assistant {
                    stop_reason: StopReason::Length,
                    ..
                }
            ) {
                (
                    calls
                        .iter()
                        .map(|(id, name, _)| {
                            Message::ToolResult {
                        tool_call_id: id.clone(),
                        tool_name: name.clone(),
                        content:
                            "Tool call was not executed because the model response was truncated."
                                .into(),
                        is_error: true,
                        timestamp: now_ms(),
                    }
                        })
                        .collect(),
                    false,
                )
            } else {
                self.execute_calls(calls, cancel.clone()).await
            };
            for result in &tool_results {
                self.append_payload(SessionPayload::Message {
                    message: result.clone(),
                })
                .await?;
                self.emit(AgentEvent::MessageStart {
                    message: result.clone(),
                });
                self.emit(AgentEvent::MessageEnd {
                    message: result.clone(),
                });
                new_messages.push(result.clone());
            }
            self.emit(AgentEvent::TurnEnd {
                message: assistant.clone(),
                tool_results: tool_results.clone(),
            });

            if cancel.is_cancelled() {
                break;
            }
            self.maybe_compact(cancel.clone()).await?;
            if cancel.is_cancelled() {
                break;
            }
            pending = self.drain_queue(true).await;
            if (!tool_results.is_empty() && !terminate) || !pending.is_empty() {
                continue;
            }
            pending = self.drain_queue(false).await;
            if pending.is_empty() {
                break;
            }
        }

        self.emit(AgentEvent::AgentEnd {
            messages: new_messages.clone(),
            will_retry: false,
        });
        Ok(new_messages)
    }

    async fn stream_assistant(
        &self,
        messages: Vec<Message>,
        cancel: &CancellationToken,
    ) -> Result<Message, ProviderError> {
        let request = ProviderRequest {
            system_prompt: self.config.system_prompt.clone(),
            messages,
            tools: self.tools.specs(),
            model: self.config.model.clone(),
            thinking_level: self.config.thinking_level,
            thinking_budget: self.config.thinking_budget,
            http_idle_timeout_ms: self.config.http_idle_timeout_ms,
            session_id: self.config.session_id.clone(),
        };
        let (tx, mut rx) = mpsc::unbounded_channel();
        let future = self.provider.stream(request, tx, cancel.clone());
        tokio::pin!(future);
        let mut partial = Message::Assistant {
            content: Vec::new(),
            stop_reason: StopReason::Stop,
            usage: Usage::default(),
            provider: self.provider.name().into(),
            model: self.provider.model().into(),
            timestamp: now_ms(),
            error_message: None,
        };
        let mut started = false;
        let mut indices = std::collections::HashMap::new();
        loop {
            tokio::select! {
                result = &mut future => {
                    while let Ok(update) = rx.try_recv() { self.apply_provider_event(&mut partial, &update, &mut started, &mut indices); }
                    return result.map(|mut message| {
                        if let Message::Assistant { content, usage, .. } = &mut message {
                            self.estimate_usage_cost(usage);
                            let streamed = partial.assistant_content().unwrap_or_default();
                            let mut remaining = std::mem::take(content);
                            for (index, block) in streamed.iter().enumerate() {
                                let position = remaining.iter().position(|candidate| match (block, candidate) {
                                    (AssistantContent::ToolCall { id, .. }, AssistantContent::ToolCall { id: other, .. }) => id == other,
                                    (AssistantContent::Text { text }, AssistantContent::Text { text: other }) => other.starts_with(text),
                                    (AssistantContent::Thinking { thinking, .. }, AssistantContent::Thinking { thinking: other, .. }) => other.starts_with(thinking),
                                    _ => false,
                                });
                                let block = position.map_or_else(|| block.clone(), |position| remaining.remove(position));
                                let update = match &block {
                                    AssistantContent::Text { text } => ProviderEvent::TextEnd { content: text.clone() },
                                    AssistantContent::Thinking { thinking, .. } => ProviderEvent::ThinkingEnd { content: thinking.clone() },
                                    AssistantContent::ToolCall { .. } => ProviderEvent::ToolCallEnd { tool_call: block.clone() },
                                };
                                content.push(block);
                                self.emit(AgentEvent::MessageUpdate {
                                    usage: usage.clone(), update, content_index: index,
                                });
                            }
                            content.extend(remaining);
                        }
                        if !started {
                            self.emit(AgentEvent::MessageStart { message: message.clone() });
                        }
                        message
                    });
                }
                Some(update) = rx.recv() => self.apply_provider_event(&mut partial, &update, &mut started, &mut indices),
            }
        }
    }

    async fn stream_with_recovery(&self, cancel: &CancellationToken) -> Result<Message, RunError> {
        let mut attempts = 0_usize;
        let mut compacted = false;
        loop {
            let context = self.session.build_context().await?;
            match self.stream_assistant(context, cancel).await {
                Ok(message) => {
                    if attempts > 0 {
                        self.emit(AgentEvent::AutoRetryEnd {
                            success: true,
                            attempt: attempts,
                            final_error: None,
                        });
                    }
                    return Ok(message);
                }
                Err(ProviderError::ContextOverflow(message))
                    if !compacted && self.auto_compaction.load(Ordering::Acquire) =>
                {
                    compacted = true;
                    if self.compact_context(cancel.clone(), Some("The provider rejected the previous context as too large. Preserve all information required to retry the current turn."), "overflow").await?.is_none() {
                        return Err(ProviderError::ContextOverflow(message).into());
                    }
                }
                Err(error @ (ProviderError::RateLimited(_) | ProviderError::Retryable(_)))
                    if self.auto_retry.load(Ordering::Acquire)
                        && attempts < self.config.max_retries =>
                {
                    attempts += 1;
                    let exponent = u32::try_from(attempts.saturating_sub(1))
                        .unwrap_or(31)
                        .min(16);
                    let delay = self
                        .config
                        .retry_base_delay_ms
                        .saturating_mul(2_u64.pow(exponent))
                        .min(self.config.max_retry_delay_ms);
                    self.emit(AgentEvent::AutoRetryStart {
                        attempt: attempts,
                        max_attempts: self.config.max_retries,
                        delay_ms: delay,
                        error_message: error.to_string(),
                    });
                    tokio::select! {
                        () = cancel.cancelled() => return Err(ProviderError::Aborted.into()),
                        () = tokio::time::sleep(std::time::Duration::from_millis(delay)) => {}
                    }
                }
                Err(error) => {
                    if attempts > 0 {
                        self.emit(AgentEvent::AutoRetryEnd {
                            success: false,
                            attempt: attempts,
                            final_error: Some(error.to_string()),
                        });
                    }
                    return Err(error.into());
                }
            }
        }
    }

    fn apply_provider_event(
        &self,
        partial: &mut Message,
        update: &ProviderEvent,
        started: &mut bool,
        indices: &mut std::collections::HashMap<StreamBlock, usize>,
    ) {
        if let ProviderEvent::UsageUpdate { usage } = update {
            if let Message::Assistant { usage: current, .. } = partial {
                *current = usage.clone();
                self.estimate_usage_cost(current);
            }
            return;
        }
        if !*started {
            self.emit(AgentEvent::MessageStart {
                message: partial.clone(),
            });
            *started = true;
        }
        let (block, update) = match update {
            ProviderEvent::TextDelta { .. } => (StreamBlock::Text(None), update.clone()),
            ProviderEvent::ThinkingDelta { .. } => (StreamBlock::Thinking(None), update.clone()),
            ProviderEvent::IndexedTextDelta {
                index,
                delta,
                thinking,
            } => {
                if *thinking {
                    (
                        StreamBlock::Thinking(Some(*index)),
                        ProviderEvent::ThinkingDelta {
                            delta: delta.clone(),
                        },
                    )
                } else {
                    (
                        StreamBlock::Text(Some(*index)),
                        ProviderEvent::TextDelta {
                            delta: delta.clone(),
                        },
                    )
                }
            }
            ProviderEvent::ToolCallStart { index, .. }
            | ProviderEvent::ToolCallDelta { index, .. } => {
                (StreamBlock::Tool(*index), update.clone())
            }
            _ => return,
        };
        let Message::Assistant { content, usage, .. } = partial else {
            return;
        };
        let mut start = None;
        let content_index = match update {
            ProviderEvent::ToolCallStart {
                ref id, ref name, ..
            } => {
                let index = content.len();
                indices.insert(block, index);
                content.push(AssistantContent::ToolCall {
                    id: id.clone(),
                    name: name.clone(),
                    arguments: Value::Null,
                    thought_signature: None,
                });
                index
            }
            ProviderEvent::ToolCallDelta { ref delta, .. } => {
                let Some(&index) = indices.get(&block) else {
                    return;
                };
                if let AssistantContent::ToolCall { arguments, .. } = &mut content[index] {
                    match arguments {
                        Value::String(raw) => raw.push_str(delta),
                        _ => *arguments = Value::String(delta.clone()),
                    }
                }
                index
            }
            ProviderEvent::TextDelta { ref delta } | ProviderEvent::ThinkingDelta { ref delta } => {
                let index = *indices.entry(block).or_insert_with(|| {
                    let index = content.len();
                    if matches!(block, StreamBlock::Thinking(_)) {
                        start = Some(ProviderEvent::ThinkingStart);
                        content.push(AssistantContent::Thinking {
                            thinking: String::new(),
                            signature: None,
                            redacted: false,
                        });
                    } else {
                        start = Some(ProviderEvent::TextStart);
                        content.push(AssistantContent::Text {
                            text: String::new(),
                        });
                    }
                    index
                });
                match &mut content[index] {
                    AssistantContent::Text { text }
                    | AssistantContent::Thinking { thinking: text, .. } => text.push_str(delta),
                    AssistantContent::ToolCall { .. } => {}
                }
                index
            }
            _ => return,
        };
        if let Some(update) = start {
            self.emit(AgentEvent::MessageUpdate {
                usage: usage.clone(),
                update,
                content_index,
            });
        }
        self.emit(AgentEvent::MessageUpdate {
            usage: usage.clone(),
            update,
            content_index,
        });
    }

    fn estimate_usage_cost(&self, usage: &mut Usage) {
        if let Some(model) = &self.config.model {
            usage.cost.input = model.cost.input * usage.input as f64 / 1_000_000.0;
            usage.cost.output = model.cost.output * usage.output as f64 / 1_000_000.0;
            usage.cost.cache_read = model.cost.cache_read * usage.cache_read as f64 / 1_000_000.0;
            usage.cost.cache_write =
                model.cost.cache_write * usage.cache_write as f64 / 1_000_000.0;
            usage.cost.total = usage.cost.input
                + usage.cost.output
                + usage.cost.cache_read
                + usage.cost.cache_write;
        }
    }

    async fn execute_calls(
        &self,
        calls: Vec<(String, String, Value)>,
        cancel: CancellationToken,
    ) -> (Vec<Message>, bool) {
        let mut prepared = Vec::new();
        for (index, (id, name, args)) in calls.into_iter().enumerate() {
            self.emit(AgentEvent::ToolExecutionStart {
                tool_call_id: id.clone(),
                tool_name: name.clone(),
                args: args.clone(),
            });
            let validation_error = self
                .tools
                .get(&name)
                .and_then(|tool| validate_arguments(&tool.spec().parameters, &args).err());
            let blocked = if let Some(error) = validation_error {
                Some(error)
            } else {
                match self.policy.before_tool_call(&name, &args).await {
                    PolicyDecision::Allow => None,
                    PolicyDecision::Block { reason } => Some(reason),
                }
            };
            prepared.push((index, id, name, args, blocked));
        }
        if self.config.tool_execution == ToolExecutionMode::Sequential {
            let mut results = Vec::new();
            for item in prepared {
                results.push(self.execute_one(item, cancel.clone()).await);
            }
            let terminate =
                !results.is_empty() && results.iter().all(|(_, _, terminate)| *terminate);
            return (
                results.into_iter().map(|(_, message, _)| message).collect(),
                terminate,
            );
        }
        let mut futures = FuturesUnordered::new();
        for item in prepared {
            futures.push(self.execute_one(item, cancel.clone()));
        }
        let mut results = Vec::new();
        while let Some(result) = futures.next().await {
            results.push(result);
        }
        results.sort_by_key(|(index, _, _)| *index);
        let terminate = !results.is_empty() && results.iter().all(|(_, _, terminate)| *terminate);
        (
            results.into_iter().map(|(_, message, _)| message).collect(),
            terminate,
        )
    }

    async fn execute_one(
        &self,
        item: (usize, String, String, Value, Option<String>),
        cancel: CancellationToken,
    ) -> (usize, Message, bool) {
        let (index, id, name, args, blocked) = item;
        let output = if let Some(reason) = blocked {
            ToolOutput::error(reason)
        } else if let Some(tool) = self.tools.get(&name) {
            let (tx, mut rx) = mpsc::unbounded_channel();
            let future = tool.execute(args.clone(), tx, cancel);
            tokio::pin!(future);
            loop {
                tokio::select! {
                    result = &mut future => break match result { Ok(output) => output, Err(error) => ToolOutput::error(error.to_string()) },
                    Some(partial_result) = rx.recv() => self.emit(AgentEvent::ToolExecutionUpdate { tool_call_id: id.clone(), tool_name: name.clone(), args: args.clone(), partial_result }),
                }
            }
        } else {
            ToolOutput::error(format!("Tool not found: {name}"))
        };
        let output = self.policy.after_tool_call(&name, &args, output).await;
        self.emit(AgentEvent::ToolExecutionEnd {
            tool_call_id: id.clone(),
            tool_name: name.clone(),
            result: output.content.clone(),
            is_error: output.is_error,
        });
        let terminate = output.terminate;
        (
            index,
            Message::ToolResult {
                tool_call_id: id,
                tool_name: name,
                content: output.content,
                is_error: output.is_error,
                timestamp: now_ms(),
            },
            terminate,
        )
    }

    async fn drain_queue(&self, steering: bool) -> Vec<Message> {
        let (queue, mode) = if steering {
            (&self.steer_queue, self.config.steering_mode)
        } else {
            (&self.follow_up_queue, self.config.follow_up_mode)
        };
        let mut queue = queue.lock().await;
        let messages = match mode {
            QueueMode::All => queue.drain(..).collect(),
            QueueMode::OneAtATime => queue.pop_front().into_iter().collect(),
        };
        drop(queue);
        self.emit_queue_update().await;
        messages
    }

    async fn maybe_compact(&self, cancel: CancellationToken) -> Result<(), RunError> {
        if !self.auto_compaction.load(Ordering::Acquire) {
            return Ok(());
        }
        let messages = self.session.build_context().await?;
        let tokens = total_context_tokens(&messages);
        if !should_compact(
            tokens,
            self.config.model.as_ref().map_or_else(
                || self.provider.context_window(),
                |model| model.context_window,
            ),
            &self.config.compaction,
        ) {
            return Ok(());
        }
        let _ = self.compact_context(cancel, None, "threshold").await?;
        Ok(())
    }

    pub(crate) async fn summarize_branch(
        &self,
        messages: &[Message],
        instructions: &str,
    ) -> Result<(String, Usage), RunError> {
        let mut prompt = summarization_prompt(messages);
        if !instructions.is_empty() {
            prompt.push_str("\n\nAdditional instructions:\n");
            prompt.push_str(instructions);
        }
        self.call_summarizer(prompt, CancellationToken::new()).await
    }

    pub async fn compact(
        &self,
        custom_instructions: Option<&str>,
    ) -> Result<Option<CompactionResult>, RunError> {
        if self.is_running() {
            return Err(RunError::Busy);
        }
        self.compact_context(CancellationToken::new(), custom_instructions, "manual")
            .await
    }

    async fn compact_context(
        &self,
        cancel: CancellationToken,
        custom_instructions: Option<&str>,
        reason: &str,
    ) -> Result<Option<CompactionResult>, RunError> {
        let messages = self.session.build_context().await?;
        let tokens = total_context_tokens(&messages);
        let branch = self.session.branch().await?;
        let Some(cut_point) = select_cut_point(&branch, self.config.compaction.keep_recent_tokens)
        else {
            return Ok(None);
        };
        let first_kept_entry_id = cut_point.first_kept_entry_id;
        let cut = branch
            .iter()
            .position(|entry| entry.id == first_kept_entry_id)
            .unwrap_or(branch.len());
        let turn_start = cut_point
            .turn_start_entry_id
            .and_then(|id| branch.iter().position(|entry| entry.id == id));
        let history_end = turn_start.unwrap_or(cut);
        let history = branch[..history_end]
            .iter()
            .filter_map(|entry| match &entry.payload {
                SessionPayload::Message { message } => Some(message.clone()),
                SessionPayload::Compaction { summary, .. }
                | SessionPayload::BranchSummary { summary, .. } => {
                    Some(Message::CompactionSummary {
                        summary: summary.clone(),
                        tokens_before: match &entry.payload {
                            SessionPayload::Compaction { tokens_before, .. } => *tokens_before,
                            _ => 0,
                        },
                        timestamp: chrono::DateTime::parse_from_rfc3339(&entry.timestamp)
                            .ok()
                            .and_then(|time| u64::try_from(time.timestamp_millis()).ok())
                            .unwrap_or_else(now_ms),
                    })
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        let turn_prefix = turn_start.map_or_else(Vec::new, |start| {
            branch[start..cut]
                .iter()
                .filter_map(|entry| match &entry.payload {
                    SessionPayload::Message { message } => Some(message.clone()),
                    _ => None,
                })
                .collect()
        });
        if history.is_empty() && turn_prefix.is_empty() {
            return Ok(None);
        }
        self.emit(AgentEvent::CompactionStart {
            reason: reason.into(),
        });
        let (history_summary, history_usage) = if history.is_empty() {
            ("No earlier history.".into(), Usage::default())
        } else {
            let mut prompt = summarization_prompt(&history);
            if let Some(instructions) = custom_instructions {
                prompt.push_str("\n\nAdditional instructions:\n");
                prompt.push_str(instructions);
            }
            self.call_summarizer(prompt, cancel.clone()).await?
        };
        let (mut summary, summary_usage, split_turn) = if turn_prefix.is_empty() {
            (history_summary, history_usage, false)
        } else {
            let prompt = format!(
                "Summarize only the prefix of the current turn below. Explain the user's request, work attempted, tool calls and results, and the exact state needed to continue from the retained assistant message. Do not continue the work.\n\n{}",
                serde_json::to_string_pretty(&turn_prefix).unwrap_or_default()
            );
            let (prefix_summary, prefix_usage) =
                self.call_summarizer(prompt, cancel.clone()).await?;
            (
                format!(
                    "{history_summary}\n\n---\n\n**Turn Context (split turn):**\n\n{prefix_summary}"
                ),
                combine_usage(history_usage, prefix_usage),
                true,
            )
        };
        let (read_files, modified_files) =
            collect_file_operations(history.iter().chain(turn_prefix.iter()));
        if !read_files.is_empty() {
            summary.push_str(&format!(
                "\n\n**Files read:**\n{}",
                read_files
                    .iter()
                    .map(|path| format!("- {path}"))
                    .collect::<Vec<_>>()
                    .join("\n")
            ));
        }
        if !modified_files.is_empty() {
            summary.push_str(&format!(
                "\n\n**Files modified:**\n{}",
                modified_files
                    .iter()
                    .map(|path| format!("- {path}"))
                    .collect::<Vec<_>>()
                    .join("\n")
            ));
        }
        let details = Some(
            serde_json::json!({"readFiles":read_files,"modifiedFiles":modified_files,"splitTurn":split_turn}),
        );
        self.append_payload(SessionPayload::Compaction {
            summary: summary.clone(),
            tokens_before: tokens,
            first_kept_entry_id: first_kept_entry_id.clone(),
            details: details.clone(),
            usage: Some(summary_usage.clone()),
            from_hook: false,
        })
        .await?;
        let result = CompactionResult {
            estimated_tokens_after: Some(
                estimate_tokens(&Message::CompactionSummary {
                    summary: summary.clone(),
                    tokens_before: tokens,
                    timestamp: now_ms(),
                }) + self.config.compaction.keep_recent_tokens,
            ),
            summary,
            first_kept_entry_id,
            tokens_before: tokens,
            usage: Some(summary_usage),
            details,
        };
        self.emit(AgentEvent::CompactionEnd {
            reason: reason.into(),
            result: serde_json::to_value(&result).ok(),
            aborted: false,
            will_retry: reason == "overflow",
            error_message: None,
        });
        Ok(Some(result))
    }

    async fn call_summarizer(
        &self,
        prompt: String,
        cancel: CancellationToken,
    ) -> Result<(String, Usage), RunError> {
        let request = ProviderRequest { system_prompt: "You are a context summarization assistant. Do not continue the conversation; only produce the structured summary requested by the user.".into(), messages: vec![Message::user(prompt)], tools: Vec::new(), model: self.config.model.clone(), thinking_level: ThinkingLevel::Off, thinking_budget: None, http_idle_timeout_ms: self.config.http_idle_timeout_ms, session_id: self.config.session_id.clone() };
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut response = self.provider.stream(request, tx, cancel).await?;
        apply_model_cost(self.config.model.as_ref(), &mut response);
        let usage = match &response {
            Message::Assistant { usage, .. } => usage.clone(),
            _ => Usage::default(),
        };
        let text = response
            .assistant_content()
            .unwrap_or_default()
            .iter()
            .filter_map(|block| match block {
                AssistantContent::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        Ok((text, usage))
    }

    fn emit(&self, event: AgentEvent) {
        let _ = self.events.send(event);
    }

    async fn append_payload(
        &self,
        payload: SessionPayload,
    ) -> Result<crate::session::SessionEntry, SessionError> {
        let entry = self.session.append(payload).await?;
        self.emit(AgentEvent::EntryAppended {
            entry: entry.clone(),
        });
        Ok(entry)
    }

    fn queued_text(message: &Message) -> String {
        match message {
            Message::User { content, .. } => content
                .iter()
                .map(|block| match block {
                    crate::protocol::UserContent::Text { text } => text.as_str(),
                })
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        }
    }

    async fn emit_queue_update(&self) {
        self.emit(AgentEvent::QueueUpdate {
            steering: self
                .steer_queue
                .lock()
                .await
                .iter()
                .map(Self::queued_text)
                .collect(),
            follow_up: self
                .follow_up_queue
                .lock()
                .await
                .iter()
                .map(Self::queued_text)
                .collect(),
        });
    }
}

fn validate_arguments(schema: &Value, args: &Value) -> Result<(), String> {
    let object = args
        .as_object()
        .ok_or_else(|| "Tool arguments must be an object".to_owned())?;
    if let Some(required) = schema.get("required").and_then(Value::as_array) {
        for name in required.iter().filter_map(Value::as_str) {
            if !object.contains_key(name) {
                return Err(format!("Missing required argument: {name}"));
            }
        }
    }
    if schema.get("additionalProperties").and_then(Value::as_bool) == Some(false) {
        let properties = schema.get("properties").and_then(Value::as_object);
        if let Some(name) = object
            .keys()
            .find(|name| properties.is_none_or(|properties| !properties.contains_key(*name)))
        {
            return Err(format!("Unexpected argument: {name}"));
        }
    }
    Ok(())
}

fn apply_model_cost(model: Option<&Model>, message: &mut Message) {
    let (Some(model), Message::Assistant { usage, .. }) = (model, message) else {
        return;
    };
    usage.cost.input = model.cost.input * usage.input as f64 / 1_000_000.0;
    usage.cost.output = model.cost.output * usage.output as f64 / 1_000_000.0;
    usage.cost.cache_read = model.cost.cache_read * usage.cache_read as f64 / 1_000_000.0;
    usage.cost.cache_write = model.cost.cache_write * usage.cache_write as f64 / 1_000_000.0;
    usage.cost.total =
        usage.cost.input + usage.cost.output + usage.cost.cache_read + usage.cost.cache_write;
}

fn combine_usage(mut first: Usage, second: Usage) -> Usage {
    first.input += second.input;
    first.output += second.output;
    first.cache_read += second.cache_read;
    first.cache_write += second.cache_write;
    first.cache_write_1h =
        Some(first.cache_write_1h.unwrap_or(0) + second.cache_write_1h.unwrap_or(0))
            .filter(|value| *value > 0);
    first.reasoning = Some(first.reasoning.unwrap_or(0) + second.reasoning.unwrap_or(0))
        .filter(|value| *value > 0);
    first.reported_total_tokens += second.reported_total_tokens;
    first.cost.input += second.cost.input;
    first.cost.output += second.cost.output;
    first.cost.cache_read += second.cost.cache_read;
    first.cost.cache_write += second.cost.cache_write;
    first.cost.total += second.cost.total;
    first
}

fn collect_file_operations<'a>(
    messages: impl Iterator<Item = &'a Message>,
) -> (Vec<String>, Vec<String>) {
    let mut read = BTreeSet::new();
    let mut modified = BTreeSet::new();
    for message in messages {
        let Some(content) = message.assistant_content() else {
            continue;
        };
        for block in content {
            let AssistantContent::ToolCall {
                name, arguments, ..
            } = block
            else {
                continue;
            };
            let Some(path) = arguments.get("path").and_then(Value::as_str) else {
                continue;
            };
            match name.as_str() {
                "read" | "grep" | "find" | "ls" => {
                    read.insert(path.to_owned());
                }
                "edit" | "write" => {
                    modified.insert(path.to_owned());
                }
                _ => {}
            }
        }
    }
    (read.into_iter().collect(), modified.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::permission::AllowAllPolicy;
    use crate::provider::FakeProvider;
    use crate::session::MemorySession;
    use serde_json::json;

    fn assistant(content: Vec<AssistantContent>, stop_reason: StopReason) -> Message {
        Message::Assistant {
            content,
            stop_reason,
            usage: Usage::default(),
            provider: "fake".into(),
            model: "fake-model".into(),
            timestamp: now_ms(),
            error_message: None,
        }
    }

    #[tokio::test]
    async fn runs_tool_loop_and_persists_source_order() {
        let dir = tempfile::tempdir().unwrap();
        let provider = Arc::new(FakeProvider::new([
            assistant(
                vec![AssistantContent::ToolCall {
                    id: "1".into(),
                    name: "write".into(),
                    arguments: json!({"path":"out.txt","content":"ok"}),
                    thought_signature: None,
                }],
                StopReason::ToolUse,
            ),
            assistant(
                vec![AssistantContent::Text {
                    text: "done".into(),
                }],
                StopReason::Stop,
            ),
        ]));
        let session = Arc::new(MemorySession::default());
        let harness = Harness::new(
            provider,
            session.clone(),
            ToolRegistry::coding_tools(dir.path()),
            Arc::new(AllowAllPolicy),
            HarnessConfig::new("test"),
        );
        let messages = harness.prompt("write it").await.unwrap();
        assert_eq!(
            tokio::fs::read_to_string(dir.path().join("out.txt"))
                .await
                .unwrap(),
            "ok"
        );
        assert_eq!(messages.len(), 4);
        assert_eq!(session.build_context().await.unwrap().len(), 4);
    }

    #[tokio::test]
    async fn policy_can_block_tools_with_error_results() {
        struct Deny;
        #[async_trait::async_trait]
        impl ToolPolicy for Deny {
            async fn before_tool_call(&self, _: &str, _: &Value) -> PolicyDecision {
                PolicyDecision::Block {
                    reason: "denied".into(),
                }
            }
        }
        let provider = Arc::new(FakeProvider::new([
            assistant(
                vec![AssistantContent::ToolCall {
                    id: "1".into(),
                    name: "write".into(),
                    arguments: json!({"path":"out.txt","content":"bad"}),
                    thought_signature: None,
                }],
                StopReason::ToolUse,
            ),
            assistant(
                vec![AssistantContent::Text {
                    text: "stopped".into(),
                }],
                StopReason::Stop,
            ),
        ]));
        let session = Arc::new(MemorySession::default());
        let dir = tempfile::tempdir().unwrap();
        let harness = Harness::new(
            provider,
            session.clone(),
            ToolRegistry::coding_tools(dir.path()),
            Arc::new(Deny),
            HarnessConfig::new("test"),
        );
        harness.prompt("write it").await.unwrap();
        assert!(!dir.path().join("out.txt").exists());
        assert!(matches!(
            session.build_context().await.unwrap()[2],
            Message::ToolResult { is_error: true, .. }
        ));
    }

    #[tokio::test]
    async fn drains_follow_up_as_a_new_agent_turn() {
        let provider = Arc::new(FakeProvider::new([
            assistant(
                vec![AssistantContent::Text {
                    text: "first".into(),
                }],
                StopReason::Stop,
            ),
            assistant(
                vec![AssistantContent::Text {
                    text: "second".into(),
                }],
                StopReason::Stop,
            ),
        ]));
        let harness = Harness::new(
            provider.clone(),
            Arc::new(MemorySession::default()),
            ToolRegistry::default(),
            Arc::new(AllowAllPolicy),
            HarnessConfig::new("test"),
        );

        harness.follow_up("next").await;
        harness.prompt("start").await.unwrap();

        let requests = provider.requests().await;
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[1].messages.len(), 3);
    }

    #[tokio::test]
    async fn automatically_compacts_old_turns() {
        let provider = Arc::new(
            FakeProvider::new([
                assistant(
                    vec![AssistantContent::Text {
                        text: "a".repeat(100),
                    }],
                    StopReason::Stop,
                ),
                assistant(
                    vec![AssistantContent::Text {
                        text: "summary one".into(),
                    }],
                    StopReason::Stop,
                ),
                assistant(
                    vec![AssistantContent::Text {
                        text: "b".repeat(100),
                    }],
                    StopReason::Stop,
                ),
                assistant(
                    vec![AssistantContent::Text {
                        text: "summary two".into(),
                    }],
                    StopReason::Stop,
                ),
                assistant(
                    vec![AssistantContent::Text {
                        text: "summary three".into(),
                    }],
                    StopReason::Stop,
                ),
            ])
            .with_context_window(40),
        );
        let session = Arc::new(MemorySession::default());
        let mut config = HarnessConfig::new("test");
        config.compaction.reserve_tokens = 5;
        config.compaction.keep_recent_tokens = 1;
        let harness = Harness::new(
            provider,
            session.clone(),
            ToolRegistry::default(),
            Arc::new(AllowAllPolicy),
            config,
        );

        harness.follow_up("next").await;
        harness.prompt("start").await.unwrap();

        assert!(
            session
                .entries()
                .await
                .unwrap()
                .iter()
                .any(|entry| matches!(entry.payload, SessionPayload::Compaction { .. }))
        );
        assert!(matches!(
            session.build_context().await.unwrap().first(),
            Some(Message::CompactionSummary { .. })
        ));
    }
}
