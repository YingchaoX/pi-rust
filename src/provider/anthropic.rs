use std::collections::BTreeMap;

use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::protocol::{AssistantContent, Message, ProviderEvent, StopReason, Usage, now_ms};

use super::sse::SseDecoder;
use super::{Provider, ProviderError, ProviderRequest, http_error, with_provider_headers};

#[derive(Debug, Clone)]
pub struct AnthropicProvider {
    client: reqwest::Client,
    provider_name: String,
    api_key: String,
    auth_header: String,
    auth_prefix: String,
    base_url: String,
    model: String,
    context_window: u64,
    max_tokens: u64,
}

impl AnthropicProvider {
    #[must_use]
    pub fn new(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            client: reqwest::Client::new(),
            provider_name: "anthropic".into(),
            api_key: api_key.into(),
            auth_header: "x-api-key".into(),
            auth_prefix: String::new(),
            base_url: "https://api.anthropic.com/v1".into(),
            model: model.into(),
            context_window: 200_000,
            max_tokens: 16_384,
        }
    }

    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into().trim_end_matches('/').to_owned();
        self
    }

    #[must_use]
    pub fn with_provider_name(mut self, provider_name: impl Into<String>) -> Self {
        self.provider_name = provider_name.into();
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
}

fn anthropic_messages(messages: &[Message]) -> Vec<Value> {
    let mut result: Vec<Value> = Vec::new();
    for message in messages {
        let (role, content) = match message {
            Message::User { content, .. } => ("user", content.iter().map(|block| match block { crate::protocol::UserContent::Text{text} => json!({"type":"text","text":text}) }).collect()),
            Message::Assistant { content, .. } => ("assistant", content.iter().map(|block| match block {
                AssistantContent::Text { text } => json!({"type":"text","text":text}),
                AssistantContent::Thinking { signature: Some(data), redacted: true, .. } => json!({"type":"redacted_thinking","data":data}),
                AssistantContent::Thinking { thinking, signature: Some(signature), .. } => json!({"type":"thinking","thinking":thinking,"signature":signature}),
                AssistantContent::Thinking { thinking, signature: None, .. } => json!({"type":"text","text":format!("<thinking-summary>{thinking}</thinking-summary>")}),
                AssistantContent::ToolCall { id, name, arguments, .. } => json!({"type":"tool_use","id":id,"name":name,"input":arguments}),
            }).collect()),
            Message::ToolResult { tool_call_id, content, is_error, .. } => ("user", vec![json!({"type":"tool_result","tool_use_id":tool_call_id,"content":content,"is_error":is_error})]),
            Message::CompactionSummary { summary, .. } => ("user", vec![json!({"type":"text","text":format!("<context-summary>\n{summary}\n</context-summary>")})]),
            Message::BashExecution { command, output, .. } => ("user", vec![json!({"type":"text","text":format!("Ran `{command}`\n```\n{output}\n```")})]),
        };
        if let Some(last) = result
            .last_mut()
            .filter(|last| last.get("role").and_then(Value::as_str) == Some(role))
        {
            last["content"]
                .as_array_mut()
                .expect("content array")
                .extend(content);
        } else {
            result.push(json!({"role":role,"content":content}));
        }
    }
    result
}

#[async_trait]
impl Provider for AnthropicProvider {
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
        let tools = request.tools.iter().map(|tool| json!({"name":tool.name,"description":tool.description,"input_schema":tool.parameters})).collect::<Vec<_>>();
        let model = request.model.as_ref();
        let mut payload = json!({"model":self.model,"system":request.system_prompt,"messages":anthropic_messages(&request.messages),"tools":tools,"max_tokens":model.map_or(self.max_tokens, |model| model.max_tokens),"stream":true});
        let configured_level = model.and_then(|model| {
            if model
                .compat
                .as_ref()
                .and_then(|compat| compat.get("forceAdaptiveThinking"))
                .and_then(Value::as_bool)
                .unwrap_or(false)
                && request.thinking_level != crate::model::ThinkingLevel::Off
            {
                Some("adaptive".into())
            } else {
                model.map_thinking_level(request.thinking_level)
            }
        });
        if let Some(level) = configured_level {
            let budget = request.thinking_budget.unwrap_or(match level.as_str() {
                "minimal" => 1_024,
                "low" => 2_048,
                "medium" => 8_192,
                "high" => 16_384,
                "xhigh" => 32_768,
                "max" => 64_000,
                "adaptive" => 0,
                _ => 8_192,
            });
            payload["thinking"] = if level == "adaptive" {
                json!({"type":"adaptive"})
            } else {
                json!({"type":"enabled","budget_tokens":budget})
            };
        }
        let mut http_request = self
            .client
            .post(format!("{}/messages", self.base_url))
            .header(
                &self.auth_header,
                format!("{}{}", self.auth_prefix, self.api_key),
            )
            .header("anthropic-version", "2023-06-01")
            .json(&payload);
        http_request = with_provider_headers(http_request, &self.provider_name, &request);
        if self.api_key.contains("sk-ant-oat") {
            http_request = http_request
                .header("anthropic-beta", "claude-code-20250219,oauth-2025-04-20")
                .header("user-agent", "claude-cli/2.1.2")
                .header("x-app", "cli");
        }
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
        let mut blocks: BTreeMap<usize, AssistantContent> = BTreeMap::new();
        let mut argument_buffers: BTreeMap<usize, String> = BTreeMap::new();
        let mut usage = Usage::default();
        let mut stop_reason = StopReason::Stop;
        loop {
            let data = tokio::select! { () = cancel.cancelled() => return Err(ProviderError::Aborted), data = decoder.next_data() => data? };
            let Some(data) = data else {
                break;
            };
            let event: Value = serde_json::from_str(&data)
                .map_err(|error| ProviderError::Protocol(error.to_string()))?;
            match event
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or_default()
            {
                "message_start" => {
                    usage.input = event
                        .pointer("/message/usage/input_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    usage.cache_read = event
                        .pointer("/message/usage/cache_read_input_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    usage.cache_write = event
                        .pointer("/message/usage/cache_creation_input_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    usage.cache_write_1h = event
                        .pointer("/message/usage/cache_creation/ephemeral_1h_input_tokens")
                        .and_then(Value::as_u64);
                    let _ = events.send(ProviderEvent::UsageUpdate {
                        usage: usage.clone(),
                    });
                }
                "content_block_start" => {
                    let index = event
                        .get("index")
                        .and_then(Value::as_u64)
                        .and_then(|value| usize::try_from(value).ok())
                        .unwrap_or(0);
                    let block = &event["content_block"];
                    match block.get("type").and_then(Value::as_str) {
                        Some("text") => {
                            blocks.insert(
                                index,
                                AssistantContent::Text {
                                    text: String::new(),
                                },
                            );
                        }
                        Some("thinking") => {
                            blocks.insert(
                                index,
                                AssistantContent::Thinking {
                                    thinking: String::new(),
                                    signature: None,
                                    redacted: false,
                                },
                            );
                        }
                        Some("redacted_thinking") => {
                            blocks.insert(
                                index,
                                AssistantContent::Thinking {
                                    thinking: "[Reasoning redacted]".into(),
                                    signature: block
                                        .get("data")
                                        .and_then(Value::as_str)
                                        .map(str::to_owned),
                                    redacted: true,
                                },
                            );
                        }
                        Some("tool_use") => {
                            let id = block
                                .get("id")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_owned();
                            let name = block
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_owned();
                            blocks.insert(
                                index,
                                AssistantContent::ToolCall {
                                    id: id.clone(),
                                    name: name.clone(),
                                    arguments: Value::Null,
                                    thought_signature: None,
                                },
                            );
                            argument_buffers.insert(index, String::new());
                            let _ = events.send(ProviderEvent::ToolCallStart { index, id, name });
                        }
                        _ => {}
                    }
                }
                "content_block_delta" => {
                    let index = event
                        .get("index")
                        .and_then(Value::as_u64)
                        .and_then(|value| usize::try_from(value).ok())
                        .unwrap_or(0);
                    let delta = &event["delta"];
                    match delta.get("type").and_then(Value::as_str) {
                        Some("text_delta") => {
                            if let Some(value) = delta.get("text").and_then(Value::as_str) {
                                if let Some(AssistantContent::Text { text }) =
                                    blocks.get_mut(&index)
                                {
                                    text.push_str(value);
                                }
                                let _ = events.send(ProviderEvent::IndexedTextDelta {
                                    index,
                                    thinking: false,
                                    delta: value.into(),
                                });
                            }
                        }
                        Some("thinking_delta") => {
                            if let Some(value) = delta.get("thinking").and_then(Value::as_str) {
                                if let Some(AssistantContent::Thinking { thinking, .. }) =
                                    blocks.get_mut(&index)
                                {
                                    thinking.push_str(value);
                                }
                                let _ = events.send(ProviderEvent::IndexedTextDelta {
                                    index,
                                    thinking: true,
                                    delta: value.into(),
                                });
                            }
                        }
                        Some("input_json_delta") => {
                            if let Some(value) = delta.get("partial_json").and_then(Value::as_str) {
                                argument_buffers.entry(index).or_default().push_str(value);
                                let _ = events.send(ProviderEvent::ToolCallDelta {
                                    index,
                                    delta: value.into(),
                                });
                            }
                        }
                        _ => {}
                    }
                }
                "content_block_stop" => {
                    let index = event
                        .get("index")
                        .and_then(Value::as_u64)
                        .and_then(|value| usize::try_from(value).ok())
                        .unwrap_or(0);
                    if let (Some(AssistantContent::ToolCall { arguments, .. }), Some(raw)) =
                        (blocks.get_mut(&index), argument_buffers.remove(&index))
                    {
                        *arguments = serde_json::from_str(&raw).map_err(|error| {
                            ProviderError::Protocol(format!("invalid tool arguments: {error}"))
                        })?;
                    }
                }
                "message_delta" => {
                    usage.output = event
                        .pointer("/usage/output_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(usage.output);
                    stop_reason = match event.pointer("/delta/stop_reason").and_then(Value::as_str)
                    {
                        Some("tool_use") => StopReason::ToolUse,
                        Some("max_tokens") => StopReason::Length,
                        _ => StopReason::Stop,
                    };
                }
                "error" => return Err(ProviderError::Request(event.to_string())),
                _ => {}
            }
        }
        Ok(Message::Assistant {
            content: blocks.into_values().collect(),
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
    fn coalesces_adjacent_user_and_tool_result_content() {
        let messages = vec![
            Message::user("use the tool"),
            Message::ToolResult {
                tool_call_id: "call-1".into(),
                tool_name: "read".into(),
                content: "contents".into(),
                is_error: false,
                timestamp: now_ms(),
            },
        ];

        let mapped = anthropic_messages(&messages);
        assert_eq!(mapped.len(), 1);
        assert_eq!(mapped[0]["role"], "user");
        assert_eq!(mapped[0]["content"].as_array().unwrap().len(), 2);
        assert_eq!(mapped[0]["content"][1]["type"], "tool_result");
    }
}
