use std::collections::BTreeMap;

use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::protocol::{AssistantContent, Message, ProviderEvent, StopReason, Usage, now_ms};

use super::sse::SseDecoder;
use super::{Provider, ProviderError, ProviderRequest, http_error};

#[derive(Debug, Clone)]
pub struct PiMessagesProvider {
    client: reqwest::Client,
    provider_name: String,
    api_key: String,
    base_url: String,
    model: String,
    context_window: u64,
}

impl PiMessagesProvider {
    #[must_use]
    pub fn new(
        provider_name: impl Into<String>,
        api_key: impl Into<String>,
        base_url: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        Self {
            client: reqwest::Client::new(),
            provider_name: provider_name.into(),
            api_key: api_key.into(),
            base_url: base_url.into().trim_end_matches('/').to_owned(),
            model: model.into(),
            context_window: 1_048_576,
        }
    }
}

fn pi_message(message: &Message) -> Value {
    match message {
        Message::User { content, timestamp } => {
            json!({"role":"user","content":content,"timestamp":timestamp})
        }
        Message::Assistant {
            content,
            stop_reason,
            usage,
            provider,
            model,
            timestamp,
            error_message,
        } => json!({
            "role":"assistant",
            "content":content.iter().map(|block| match block {
                AssistantContent::Text { text } => json!({"type":"text","text":text}),
                AssistantContent::Thinking { thinking, signature, redacted } => json!({"type":"thinking","thinking":thinking,"thinkingSignature":signature,"redacted":redacted}),
                AssistantContent::ToolCall { id, name, arguments, thought_signature } => json!({"type":"toolCall","id":id,"name":name,"arguments":arguments,"thoughtSignature":thought_signature}),
            }).collect::<Vec<_>>(),
            "api":"pi-messages",
            "provider":provider,
            "model":model,
            "usage":{"input":usage.input,"output":usage.output,"cacheRead":usage.cache_read,"cacheWrite":usage.cache_write,"totalTokens":usage.total_tokens(),"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}},
            "stopReason":match stop_reason { StopReason::Stop => "stop", StopReason::ToolUse => "toolUse", StopReason::Length => "length", StopReason::Aborted => "aborted", StopReason::Error => "error" },
            "timestamp":timestamp,
            "errorMessage":error_message
        }),
        Message::ToolResult {
            tool_call_id,
            tool_name,
            content,
            is_error,
            timestamp,
        } => json!({
            "role":"toolResult","toolCallId":tool_call_id,"toolName":tool_name,
            "content":[{"type":"text","text":content}],"isError":is_error,"timestamp":timestamp
        }),
        Message::CompactionSummary {
            summary, timestamp, ..
        } => json!({
            "role":"user","content":[{"type":"text","text":format!("<context-summary>\n{summary}\n</context-summary>")}],"timestamp":timestamp
        }),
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
            json!({"role":"bashExecution","command":command,"output":output,"exitCode":exit_code,"cancelled":cancelled,"truncated":truncated,"fullOutputPath":full_output_path,"timestamp":timestamp,"excludeFromContext":exclude_from_context})
        }
    }
}

#[async_trait]
impl Provider for PiMessagesProvider {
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
        let payload = json!({
            "model":self.model,
            "context":{"systemPrompt":request.system_prompt,"messages":request.messages.iter().map(pi_message).collect::<Vec<_>>(),"tools":request.tools},
            "options":{"reasoning":request.model.as_ref().and_then(|model| model.map_thinking_level(request.thinking_level)).unwrap_or_else(|| "off".into())}
        });
        let response = tokio::select! {
            () = cancel.cancelled() => return Err(ProviderError::Aborted),
            response = self.client.post(format!("{}/messages", self.base_url)).bearer_auth(&self.api_key).header("accept", "text/event-stream").json(&payload).send() => response.map_err(|error| ProviderError::Request(error.to_string()))?,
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
        let mut partial_arguments: BTreeMap<usize, String> = BTreeMap::new();
        let mut usage = Usage::default();
        let stop_reason = loop {
            let data = tokio::select! {
                () = cancel.cancelled() => return Err(ProviderError::Aborted),
                data = decoder.next_data() => data?,
            };
            let Some(data) = data else {
                return Err(ProviderError::Protocol(
                    "pi-messages stream ended without a terminal event".into(),
                ));
            };
            if data == "[DONE]" {
                continue;
            }
            let event: Value = serde_json::from_str(&data)
                .map_err(|error| ProviderError::Protocol(error.to_string()))?;
            let index = event
                .get("contentIndex")
                .and_then(Value::as_u64)
                .and_then(|value| usize::try_from(value).ok())
                .unwrap_or(0);
            match event
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or_default()
            {
                "start" => {}
                "text_start" => {
                    blocks.insert(
                        index,
                        AssistantContent::Text {
                            text: String::new(),
                        },
                    );
                }
                "text_delta" => {
                    if let Some(delta) = event.get("delta").and_then(Value::as_str) {
                        if let Some(AssistantContent::Text { text }) = blocks.get_mut(&index) {
                            text.push_str(delta);
                        }
                        let _ = events.send(ProviderEvent::IndexedTextDelta {
                            index,
                            thinking: false,
                            delta: delta.into(),
                        });
                    }
                }
                "thinking_start" => {
                    blocks.insert(
                        index,
                        AssistantContent::Thinking {
                            thinking: String::new(),
                            signature: None,
                            redacted: event
                                .get("redacted")
                                .and_then(Value::as_bool)
                                .unwrap_or(false),
                        },
                    );
                }
                "thinking_delta" => {
                    if let Some(delta) = event.get("delta").and_then(Value::as_str) {
                        if let Some(AssistantContent::Thinking { thinking, .. }) =
                            blocks.get_mut(&index)
                        {
                            thinking.push_str(delta);
                        }
                        let _ = events.send(ProviderEvent::IndexedTextDelta {
                            index,
                            thinking: true,
                            delta: delta.into(),
                        });
                    }
                }
                "thinking_end" => {
                    if let Some(AssistantContent::Thinking { signature, .. }) =
                        blocks.get_mut(&index)
                    {
                        *signature = event
                            .get("contentSignature")
                            .and_then(Value::as_str)
                            .map(str::to_owned);
                    }
                }
                "toolcall_start" => {
                    let id = event
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned();
                    let name = event
                        .get("toolName")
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
                    partial_arguments.insert(index, String::new());
                    let _ = events.send(ProviderEvent::ToolCallStart { index, id, name });
                }
                "toolcall_delta" => {
                    if let Some(delta) = event.get("delta").and_then(Value::as_str) {
                        partial_arguments.entry(index).or_default().push_str(delta);
                        let _ = events.send(ProviderEvent::ToolCallDelta {
                            index,
                            delta: delta.into(),
                        });
                    }
                }
                "toolcall_end" => {
                    let wire = &event["toolCall"];
                    if let Some(AssistantContent::ToolCall {
                        id,
                        name,
                        arguments,
                        thought_signature,
                    }) = blocks.get_mut(&index)
                    {
                        if let Some(value) = wire.get("id").and_then(Value::as_str) {
                            *id = value.into();
                        }
                        if let Some(value) = wire.get("name").and_then(Value::as_str) {
                            *name = value.into();
                        }
                        *arguments = wire.get("arguments").cloned().unwrap_or_else(|| {
                            serde_json::from_str(
                                partial_arguments.get(&index).map_or("{}", String::as_str),
                            )
                            .unwrap_or_else(|_| json!({}))
                        });
                        *thought_signature = wire
                            .get("thoughtSignature")
                            .and_then(Value::as_str)
                            .map(str::to_owned);
                    }
                }
                "done" => {
                    read_usage(&event["usage"], &mut usage);
                    break match event.get("reason").and_then(Value::as_str) {
                        Some("toolUse") => StopReason::ToolUse,
                        Some("length") => StopReason::Length,
                        _ => StopReason::Stop,
                    };
                }
                "error" => {
                    return Err(ProviderError::Request(
                        event
                            .get("errorMessage")
                            .and_then(Value::as_str)
                            .unwrap_or("pi-messages provider error")
                            .into(),
                    ));
                }
                _ => {}
            }
        };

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

fn read_usage(raw: &Value, usage: &mut Usage) {
    usage.input = raw.get("input").and_then(Value::as_u64).unwrap_or(0);
    usage.output = raw.get("output").and_then(Value::as_u64).unwrap_or(0);
    usage.cache_read = raw.get("cacheRead").and_then(Value::as_u64).unwrap_or(0);
    usage.cache_write = raw.get("cacheWrite").and_then(Value::as_u64).unwrap_or(0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_tool_results_to_pi_wire_format() {
        let value = pi_message(&Message::ToolResult {
            tool_call_id: "call-1".into(),
            tool_name: "read".into(),
            content: "ok".into(),
            is_error: false,
            timestamp: 1,
        });
        assert_eq!(value["role"], "toolResult");
        assert_eq!(value["toolCallId"], "call-1");
        assert_eq!(value["content"][0]["type"], "text");
    }
}
