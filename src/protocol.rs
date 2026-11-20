use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "type",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
pub enum UserContent {
    Text { text: String },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "type",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
pub enum AssistantContent {
    Text {
        text: String,
    },
    Thinking {
        thinking: String,
        #[serde(
            default,
            rename = "thinkingSignature",
            alias = "signature",
            skip_serializing_if = "Option::is_none"
        )]
        signature: Option<String>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        redacted: bool,
    },
    ToolCall {
        id: String,
        name: String,
        arguments: Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        thought_signature: Option<String>,
    },
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Usage {
    pub input: u64,
    pub output: u64,
    pub cache_read: u64,
    pub cache_write: u64,
    pub cache_write_1h: Option<u64>,
    pub reasoning: Option<u64>,
    pub reported_total_tokens: u64,
    pub cost: UsageCost,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UsageCost {
    pub input: f64,
    pub output: f64,
    pub cache_read: f64,
    pub cache_write: f64,
    pub total: f64,
}

impl Usage {
    #[must_use]
    pub const fn total_tokens(&self) -> u64 {
        if self.reported_total_tokens > 0 {
            self.reported_total_tokens
        } else {
            self.input + self.output + self.cache_read + self.cache_write
        }
    }
}

impl Serialize for Usage {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeStruct;
        let mut state = serializer.serialize_struct("Usage", 8)?;
        state.serialize_field("input", &self.input)?;
        state.serialize_field("output", &self.output)?;
        state.serialize_field("cacheRead", &self.cache_read)?;
        state.serialize_field("cacheWrite", &self.cache_write)?;
        if let Some(value) = self.cache_write_1h {
            state.serialize_field("cacheWrite1h", &value)?;
        }
        if let Some(value) = self.reasoning {
            state.serialize_field("reasoning", &value)?;
        }
        state.serialize_field("totalTokens", &self.total_tokens())?;
        state.serialize_field("cost", &self.cost)?;
        state.end()
    }
}

impl<'de> Deserialize<'de> for Usage {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct Wire {
            #[serde(default)]
            input: u64,
            #[serde(default)]
            output: u64,
            #[serde(default)]
            cache_read: u64,
            #[serde(default)]
            cache_write: u64,
            #[serde(default)]
            cache_write_1h: Option<u64>,
            #[serde(default)]
            reasoning: Option<u64>,
            #[serde(default)]
            total_tokens: u64,
            #[serde(default)]
            cost: UsageCost,
        }
        let wire = Wire::deserialize(deserializer)?;
        Ok(Self {
            input: wire.input,
            output: wire.output,
            cache_read: wire.cache_read,
            cache_write: wire.cache_write,
            cache_write_1h: wire.cache_write_1h,
            reasoning: wire.reasoning,
            reported_total_tokens: wire.total_tokens,
            cost: wire.cost,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum StopReason {
    Stop,
    ToolUse,
    Length,
    Aborted,
    Error,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "role",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
pub enum Message {
    User {
        #[serde(deserialize_with = "user_content")]
        content: Vec<UserContent>,
        timestamp: u64,
    },
    Assistant {
        content: Vec<AssistantContent>,
        stop_reason: StopReason,
        usage: Usage,
        provider: String,
        model: String,
        timestamp: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error_message: Option<String>,
    },
    ToolResult {
        tool_call_id: String,
        tool_name: String,
        #[serde(deserialize_with = "tool_result_text")]
        content: String,
        is_error: bool,
        timestamp: u64,
    },
    BashExecution {
        command: String,
        output: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        exit_code: Option<i32>,
        cancelled: bool,
        truncated: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        full_output_path: Option<String>,
        timestamp: u64,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        exclude_from_context: bool,
    },
    CompactionSummary {
        summary: String,
        tokens_before: u64,
        timestamp: u64,
    },
}

fn user_content<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<UserContent>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Wire {
        Text(String),
        Blocks(Vec<UserContent>),
    }
    Ok(match Wire::deserialize(deserializer)? {
        Wire::Text(text) => vec![UserContent::Text { text }],
        Wire::Blocks(blocks) => blocks,
    })
}

fn tool_result_text<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Wire {
        Text(String),
        Blocks(Vec<Value>),
    }
    Ok(match Wire::deserialize(deserializer)? {
        Wire::Text(text) => text,
        Wire::Blocks(blocks) => blocks
            .iter()
            .filter(|block| block["type"] == "text")
            .filter_map(|block| block["text"].as_str())
            .collect::<Vec<_>>()
            .join("\n"),
    })
}

impl Message {
    #[must_use]
    pub fn user(text: impl Into<String>) -> Self {
        Self::User {
            content: vec![UserContent::Text { text: text.into() }],
            timestamp: now_ms(),
        }
    }

    #[must_use]
    pub fn assistant_content(&self) -> Option<&[AssistantContent]> {
        match self {
            Self::Assistant { content, .. } => Some(content),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "type",
    rename_all = "snake_case",
    rename_all_fields = "camelCase"
)]
pub enum ProviderEvent {
    Start,
    UsageUpdate {
        usage: Usage,
    },
    IndexedTextDelta {
        index: usize,
        delta: String,
        thinking: bool,
    },
    TextStart,
    TextEnd {
        content: String,
    },
    ThinkingStart,
    ThinkingEnd {
        content: String,
    },
    ToolCallEnd {
        tool_call: AssistantContent,
    },
    TextDelta {
        delta: String,
    },
    ThinkingDelta {
        delta: String,
    },
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolCallDelta {
        index: usize,
        delta: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "type",
    rename_all = "snake_case",
    rename_all_fields = "camelCase"
)]
pub enum AgentEvent {
    AgentStart,
    AgentEnd {
        messages: Vec<Message>,
        will_retry: bool,
    },
    TurnStart,
    TurnEnd {
        message: Message,
        tool_results: Vec<Message>,
    },
    MessageStart {
        message: Message,
    },
    MessageUpdate {
        usage: Usage,
        update: ProviderEvent,
        content_index: usize,
    },
    MessageEnd {
        message: Message,
    },
    ToolExecutionStart {
        tool_call_id: String,
        tool_name: String,
        args: Value,
    },
    ToolExecutionUpdate {
        tool_call_id: String,
        tool_name: String,
        args: Value,
        partial_result: String,
    },
    ToolExecutionEnd {
        tool_call_id: String,
        tool_name: String,
        result: String,
        is_error: bool,
    },
    QueueUpdate {
        steering: Vec<String>,
        follow_up: Vec<String>,
    },
    EntryAppended {
        entry: crate::session::SessionEntry,
    },
    SessionInfoChanged {
        name: Option<String>,
    },
    ThinkingLevelChanged {
        level: crate::model::ThinkingLevel,
    },
    CompactionStart {
        reason: String,
    },
    CompactionEnd {
        reason: String,
        result: Option<Value>,
        aborted: bool,
        will_retry: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error_message: Option<String>,
    },
    AutoRetryStart {
        attempt: usize,
        max_attempts: usize,
        delay_ms: u64,
        error_message: String,
    },
    AutoRetryEnd {
        success: bool,
        attempt: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        final_error: Option<String>,
    },
    AgentSettled {
        aborted: bool,
    },
}

#[must_use]
pub fn now_ms() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    u64::try_from(millis).unwrap_or(u64::MAX)
}

pub fn wire_message(message: &Message, api: Option<&str>) -> serde_json::Result<Value> {
    let mut value = serde_json::to_value(message)?;
    message_to_wire(&mut value, api);
    Ok(value)
}

fn tool_content(text: &str) -> Value {
    serde_json::json!([{ "type": "text", "text": text }])
}

fn message_to_wire(message: &mut Value, api: Option<&str>) {
    if message["role"] == "assistant"
        && let Some(api) = api
    {
        message["api"] = Value::String(api.to_owned());
    }
    if message["role"] == "toolResult" {
        let content = tool_content(message["content"].as_str().unwrap_or_default());
        message["content"] = content;
    }
}

/// Convert internal events to the Pi RPC and JSONL wire format.
pub fn json_event(event: &AgentEvent, api: Option<&str>) -> serde_json::Result<Value> {
    use serde_json::json;

    if let AgentEvent::MessageUpdate {
        usage,
        update,
        content_index,
    } = event
    {
        let delta = match update {
            ProviderEvent::Start | ProviderEvent::UsageUpdate { .. } => json!({"type":"start"}),
            ProviderEvent::IndexedTextDelta {
                delta, thinking, ..
            } => {
                json!({"type": if *thinking {"thinking_delta"} else {"text_delta"}, "contentIndex":content_index, "delta":delta})
            }

            ProviderEvent::TextStart => json!({"type":"text_start","contentIndex":content_index}),
            ProviderEvent::TextEnd { content } => {
                json!({"type":"text_end","contentIndex":content_index,"content":content})
            }
            ProviderEvent::ThinkingStart => {
                json!({"type":"thinking_start","contentIndex":content_index})
            }
            ProviderEvent::ThinkingEnd { content } => {
                json!({"type":"thinking_end","contentIndex":content_index,"content":content})
            }
            ProviderEvent::ToolCallEnd { tool_call } => {
                json!({"type":"toolcall_end","contentIndex":content_index,"toolCall":tool_call})
            }

            ProviderEvent::TextDelta { delta } => {
                json!({"type":"text_delta","contentIndex":content_index,"delta":delta})
            }
            ProviderEvent::ThinkingDelta { delta } => {
                json!({"type":"thinking_delta","contentIndex":content_index,"delta":delta})
            }
            ProviderEvent::ToolCallStart { id, name, .. } => {
                json!({"type":"toolcall_start","contentIndex":content_index,"id":id,"toolName":name})
            }
            ProviderEvent::ToolCallDelta { delta, .. } => {
                json!({"type":"toolcall_delta","contentIndex":content_index,"delta":delta})
            }
        };
        return Ok(json!({"type":"message_update","usage":usage,"assistantMessageEvent":delta}));
    }

    let mut value = serde_json::to_value(event)?;
    match event {
        AgentEvent::ToolExecutionUpdate { partial_result, .. } => {
            value["partialResult"] = json!({"content":tool_content(partial_result)});
        }
        AgentEvent::ToolExecutionEnd { result, .. } => {
            value["result"] = json!({"content":tool_content(result)});
        }
        _ => {}
    }
    if let Some(message) = value.get_mut("message") {
        message_to_wire(message, api);
    }
    for key in ["messages", "toolResults"] {
        if let Some(messages) = value.get_mut(key).and_then(Value::as_array_mut) {
            messages
                .iter_mut()
                .for_each(|message| message_to_wire(message, api));
        }
    }
    Ok(value)
}
