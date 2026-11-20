use std::collections::BTreeMap;

use async_trait::async_trait;
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::protocol::{AssistantContent, Message, ProviderEvent, StopReason, Usage, now_ms};

use super::sse::SseDecoder;
use super::{Provider, ProviderError, ProviderRequest, http_error, with_provider_headers};

#[derive(Debug, Clone)]
pub struct ChatCompletionsProvider {
    client: reqwest::Client,
    provider_name: String,
    api_key: String,
    auth_header: String,
    auth_prefix: String,
    base_url: String,
    model: String,
    context_window: u64,
    thinking_format: &'static str,
    supports_reasoning_effort: bool,
    requires_reasoning_content: bool,
    normalize_tool_ids: bool,
}

impl ChatCompletionsProvider {
    #[must_use]
    pub fn new(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            client: reqwest::Client::new(),
            provider_name: "deepseek".into(),
            api_key: api_key.into(),
            auth_header: "authorization".into(),
            auth_prefix: "Bearer ".into(),
            base_url: "https://api.deepseek.com".into(),
            model: model.into(),
            context_window: 1_000_000,
            thinking_format: "deepseek",
            supports_reasoning_effort: true,
            requires_reasoning_content: true,
            normalize_tool_ids: false,
        }
    }

    #[must_use]
    pub fn compatible(
        provider_name: impl Into<String>,
        api_key: impl Into<String>,
        base_url: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        Self {
            client: reqwest::Client::new(),
            provider_name: provider_name.into(),
            api_key: api_key.into(),
            auth_header: "authorization".into(),
            auth_prefix: "Bearer ".into(),
            base_url: base_url.into().trim_end_matches('/').to_owned(),
            model: model.into(),
            context_window: 128_000,
            thinking_format: "none",
            supports_reasoning_effort: false,
            requires_reasoning_content: false,
            normalize_tool_ids: false,
        }
    }

    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into().trim_end_matches('/').to_owned();
        self
    }

    #[must_use]
    pub fn with_auth_header(
        mut self,
        header: impl Into<String>,
        prefix: impl Into<String>,
    ) -> Self {
        self.auth_header = header.into();
        self.auth_prefix = prefix.into();
        self
    }

    #[must_use]
    pub const fn with_thinking_compat(
        mut self,
        format: &'static str,
        supports_reasoning_effort: bool,
        requires_reasoning_content: bool,
    ) -> Self {
        self.thinking_format = format;
        self.supports_reasoning_effort = supports_reasoning_effort;
        self.requires_reasoning_content = requires_reasoning_content;
        self
    }

    #[must_use]
    pub const fn with_context_window(mut self, tokens: u64) -> Self {
        self.context_window = tokens;
        self
    }

    #[must_use]
    pub const fn with_mistral_tool_ids(mut self) -> Self {
        self.normalize_tool_ids = true;
        self
    }
}

fn tool_id(id: &str, normalize: bool) -> String {
    if !normalize {
        return id.to_owned();
    }
    let cleaned = id
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .collect::<String>();
    if cleaned.len() == 9 {
        return cleaned;
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in id.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    const ALPHABET: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    (0..9)
        .map(|_| {
            let character = char::from(ALPHABET[(hash % 62) as usize]);
            hash /= 62;
            character
        })
        .collect()
}

fn chat_messages(
    system_prompt: &str,
    messages: &[Message],
    requires_reasoning_content: bool,
    normalize_tool_ids: bool,
    system_role: &str,
) -> Vec<Value> {
    let mut result = vec![json!({"role":system_role,"content":system_prompt})];
    for message in messages {
        match message {
            Message::User { content, .. } => {
                let text = content
                    .iter()
                    .map(|block| match block {
                        crate::protocol::UserContent::Text { text } => text.as_str(),
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                result.push(json!({"role":"user","content":text}));
            }
            Message::Assistant { content, .. } => {
                let text = content
                    .iter()
                    .filter_map(|block| match block {
                        AssistantContent::Text { text } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                let reasoning = content
                    .iter()
                    .filter_map(|block| match block {
                        AssistantContent::Thinking { thinking, .. } => Some(thinking.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                let calls = content
                    .iter()
                    .filter_map(|block| match block {
                        AssistantContent::ToolCall {
                            id,
                            name,
                            arguments,
                            ..
                        } => Some(json!({
                            "id":tool_id(id, normalize_tool_ids),
                            "type":"function",
                            "function":{"name":name,"arguments":arguments.to_string()}
                        })),
                        _ => None,
                    })
                    .collect::<Vec<_>>();
                let mut value = Map::from_iter([
                    ("role".into(), Value::String("assistant".into())),
                    (
                        "content".into(),
                        if text.is_empty() {
                            Value::Null
                        } else {
                            Value::String(text)
                        },
                    ),
                ]);
                if requires_reasoning_content {
                    value.insert("reasoning_content".into(), Value::String(reasoning));
                }
                if !calls.is_empty() {
                    value.insert("tool_calls".into(), Value::Array(calls));
                }
                result.push(Value::Object(value));
            }
            Message::ToolResult {
                tool_call_id,
                content,
                ..
            } => result.push(json!({
                "role":"tool",
                "tool_call_id":tool_id(tool_call_id, normalize_tool_ids),
                "content":content
            })),
            Message::CompactionSummary { summary, .. } => result.push(json!({
                "role":"user",
                "content":format!("<context-summary>\n{summary}\n</context-summary>")
            })),
            Message::BashExecution {
                command, output, ..
            } => result.push(
                json!({"role":"user","content":format!("Ran `{command}`\n```\n{output}\n```")}),
            ),
        }
    }
    result
}

#[async_trait]
impl Provider for ChatCompletionsProvider {
    fn name(&self) -> &str {
        &self.provider_name
    }

    fn model(&self) -> &str {
        &self.model
    }

    fn context_window(&self) -> u64 {
        self.context_window
    }

    async fn stream(
        &self,
        request: ProviderRequest,
        events: mpsc::UnboundedSender<ProviderEvent>,
        cancel: CancellationToken,
    ) -> Result<Message, ProviderError> {
        let tools = request
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "type":"function",
                    "function":{
                        "name":tool.name,
                        "description":tool.description,
                        "parameters":tool.parameters
                    }
                })
            })
            .collect::<Vec<_>>();
        let compat = request
            .model
            .as_ref()
            .and_then(|model| model.compat.as_ref())
            .and_then(Value::as_object);
        let system_role = if compat
            .and_then(|value| value.get("supportsDeveloperRole"))
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            "developer"
        } else {
            "system"
        };
        let mut payload = json!({
            "model":self.model,
            "messages":chat_messages(
                &request.system_prompt,
                &request.messages,
                self.requires_reasoning_content,
                self.normalize_tool_ids,
                system_role,
            ),
            "stream":true
        });
        if compat
            .and_then(|value| value.get("supportsUsageInStreaming"))
            .and_then(Value::as_bool)
            .unwrap_or(true)
        {
            payload["stream_options"] = json!({"include_usage":true});
        }
        if let Some(model) = request.model.as_ref().filter(|model| model.max_tokens > 0) {
            let field = compat
                .and_then(|value| value.get("maxTokensField"))
                .and_then(Value::as_str)
                .unwrap_or("max_tokens");
            payload[field] = Value::from(model.max_tokens);
        }
        if compat
            .and_then(|value| value.get("supportsStore"))
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            payload["store"] = Value::Bool(false);
        }
        let thinking = request
            .model
            .as_ref()
            .and_then(|model| model.map_thinking_level(request.thinking_level));
        let thinking_format = compat
            .and_then(|value| value.get("thinkingFormat"))
            .and_then(Value::as_str)
            .unwrap_or(self.thinking_format);
        match (thinking_format, thinking.as_deref()) {
            ("deepseek", Some(_)) => payload["thinking"] = json!({"type":"enabled"}),
            ("qwen", Some(_)) => payload["enable_thinking"] = Value::Bool(true),
            ("zai", Some(_)) => {
                payload["thinking"] = json!({"type":"enabled","clear_thinking":false});
            }
            _ => {}
        }
        if self.supports_reasoning_effort
            && let Some(thinking) = thinking
        {
            payload["reasoning_effort"] = Value::String(thinking);
        }
        if !tools.is_empty() {
            payload["tools"] = Value::Array(tools);
        }
        let mut http_request = self
            .client
            .post(format!("{}/chat/completions", self.base_url))
            .json(&payload);
        if !self.api_key.is_empty() {
            http_request = http_request.header(
                &self.auth_header,
                format!("{}{}", self.auth_prefix, self.api_key),
            );
        }
        let http_request = with_provider_headers(http_request, &self.provider_name, &request);
        let response = tokio::select! {
            () = cancel.cancelled() => return Err(ProviderError::Aborted),
            response = http_request.send() => response.map_err(|error| ProviderError::Request(error.to_string()))?,
        };
        if !response.status().is_success() {
            let status = response.status();
            return Err(http_error(
                status,
                response.text().await.unwrap_or_default(),
            ));
        }

        let _ = events.send(ProviderEvent::Start);
        let mut decoder = SseDecoder::new(response, request.http_idle_timeout_ms);
        let mut text = String::new();
        let mut thinking = String::new();
        let mut calls: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
        let mut usage = Usage::default();
        let mut stop_reason = StopReason::Stop;
        loop {
            let data = tokio::select! {
                () = cancel.cancelled() => return Err(ProviderError::Aborted),
                data = decoder.next_data() => data?,
            };
            let Some(data) = data else {
                break;
            };
            if data == "[DONE]" {
                break;
            }
            let chunk: Value = serde_json::from_str(&data)
                .map_err(|error| ProviderError::Protocol(error.to_string()))?;
            if let Some(raw) = chunk.get("usage").filter(|usage| !usage.is_null()) {
                let prompt = raw
                    .get("prompt_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                usage.cache_read = raw
                    .get("prompt_cache_hit_tokens")
                    .or_else(|| raw.pointer("/prompt_tokens_details/cached_tokens"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                usage.reasoning = raw
                    .pointer("/completion_tokens_details/reasoning_tokens")
                    .and_then(Value::as_u64);
                usage.reported_total_tokens = raw["total_tokens"].as_u64().unwrap_or(0);
                usage.input = raw
                    .get("prompt_cache_miss_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(prompt.saturating_sub(usage.cache_read));
                usage.output = raw
                    .get("completion_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let _ = events.send(ProviderEvent::UsageUpdate {
                    usage: usage.clone(),
                });
            }
            let Some(choice) = chunk
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|v| v.first())
            else {
                continue;
            };
            let delta = &choice["delta"];
            if let Some(value) = delta.get("reasoning_content").and_then(Value::as_str) {
                thinking.push_str(value);
                let _ = events.send(ProviderEvent::ThinkingDelta {
                    delta: value.into(),
                });
            }
            if let Some(value) = delta.get("content").and_then(Value::as_str) {
                text.push_str(value);
                let _ = events.send(ProviderEvent::TextDelta {
                    delta: value.into(),
                });
            }
            if let Some(tool_deltas) = delta.get("tool_calls").and_then(Value::as_array) {
                for tool_delta in tool_deltas {
                    let index = tool_delta
                        .get("index")
                        .and_then(Value::as_u64)
                        .and_then(|value| usize::try_from(value).ok())
                        .unwrap_or(calls.len());
                    let function = &tool_delta["function"];
                    let is_new = !calls.contains_key(&index);
                    let call = calls.entry(index).or_default();
                    if let Some(value) = tool_delta.get("id").and_then(Value::as_str) {
                        call.0.push_str(value);
                    }
                    if let Some(value) = function.get("name").and_then(Value::as_str) {
                        call.1.push_str(value);
                    }
                    if is_new {
                        let _ = events.send(ProviderEvent::ToolCallStart {
                            index,
                            id: call.0.clone(),
                            name: call.1.clone(),
                        });
                    }
                    if let Some(value) = function.get("arguments").and_then(Value::as_str) {
                        call.2.push_str(value);
                        let _ = events.send(ProviderEvent::ToolCallDelta {
                            index,
                            delta: value.into(),
                        });
                    }
                }
            }
            if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
                stop_reason = match reason {
                    "tool_calls" => StopReason::ToolUse,
                    "length" => StopReason::Length,
                    "insufficient_system_resource" => {
                        return Err(ProviderError::Request(reason.into()));
                    }
                    _ => StopReason::Stop,
                };
            }
        }

        let mut content = Vec::new();
        if !thinking.is_empty() {
            content.push(AssistantContent::Thinking {
                thinking,
                signature: None,
                redacted: false,
            });
        }
        if !text.is_empty() {
            content.push(AssistantContent::Text { text });
        }
        for (_, (id, name, arguments)) in calls {
            content.push(AssistantContent::ToolCall {
                id,
                name,
                arguments: serde_json::from_str(if arguments.is_empty() {
                    "{}"
                } else {
                    &arguments
                })
                .map_err(|error| {
                    ProviderError::Protocol(format!("invalid tool arguments: {error}"))
                })?,
                thought_signature: None,
            });
        }
        Ok(Message::Assistant {
            content,
            stop_reason,
            usage,
            provider: self.name().into(),
            model: self.model.clone(),
            timestamp: now_ms(),
            error_message: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_tool_call_round_trip_to_chat_messages() {
        let messages = vec![
            Message::Assistant {
                content: vec![
                    AssistantContent::Thinking {
                        thinking: "Need to inspect the file.".into(),
                        signature: None,
                        redacted: false,
                    },
                    AssistantContent::ToolCall {
                        id: "call-1".into(),
                        name: "read".into(),
                        arguments: json!({"path":"README.md"}),
                        thought_signature: None,
                    },
                ],
                stop_reason: StopReason::ToolUse,
                usage: Usage::default(),
                provider: "deepseek".into(),
                model: "test".into(),
                timestamp: now_ms(),
                error_message: None,
            },
            Message::ToolResult {
                tool_call_id: "call-1".into(),
                tool_name: "read".into(),
                content: "contents".into(),
                is_error: false,
                timestamp: now_ms(),
            },
        ];

        let mapped = chat_messages("system", &messages, true, false, "system");
        assert_eq!(mapped[0]["role"], "system");
        assert_eq!(mapped[1]["tool_calls"][0]["id"], "call-1");
        assert_eq!(mapped[1]["reasoning_content"], "Need to inspect the file.");
        assert_eq!(mapped[2]["role"], "tool");
        assert_eq!(mapped[2]["tool_call_id"], "call-1");

        let mistral = chat_messages("system", &messages, false, true, "system");
        assert_eq!(
            mistral[1]["tool_calls"][0]["id"],
            mistral[2]["tool_call_id"]
        );
        assert_eq!(mistral[1]["tool_calls"][0]["id"].as_str().unwrap().len(), 9);
    }
}
