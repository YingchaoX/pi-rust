use std::collections::BTreeMap;

use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::protocol::{AssistantContent, Message, ProviderEvent, StopReason, Usage, now_ms};

use super::sse::SseDecoder;
use super::{Provider, ProviderError, ProviderRequest, http_error, with_provider_headers};

#[derive(Debug, Clone)]
pub struct OpenAiProvider {
    client: reqwest::Client,
    provider_name: String,
    api_key: String,
    auth_header: String,
    auth_prefix: String,
    base_url: String,
    endpoint: String,
    model: String,
    request_model: String,
    extra_headers: BTreeMap<String, String>,
    codex_compat: bool,
    codex_auth_dir: Option<std::path::PathBuf>,
    context_window: u64,
}

impl OpenAiProvider {
    #[must_use]
    pub fn new(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            client: reqwest::Client::new(),
            provider_name: "openai".into(),
            api_key: api_key.into(),
            auth_header: "authorization".into(),
            auth_prefix: "Bearer ".into(),
            base_url: "https://api.openai.com/v1".into(),
            endpoint: "responses".into(),
            model: model.into(),
            request_model: String::new(),
            extra_headers: BTreeMap::new(),
            codex_compat: false,
            codex_auth_dir: None,
            context_window: 200_000,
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
    pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.endpoint = endpoint.into().trim_start_matches('/').to_owned();
        self
    }

    #[must_use]
    pub fn with_request_model(mut self, request_model: impl Into<String>) -> Self {
        self.request_model = request_model.into();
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
    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.extra_headers.insert(name.into(), value.into());
        self
    }

    #[must_use]
    pub const fn with_codex_compat(mut self) -> Self {
        self.codex_compat = true;
        self
    }

    pub(crate) fn with_codex_auth_dir(mut self, path: &std::path::Path) -> Self {
        self.codex_auth_dir = Some(path.to_owned());
        self
    }

    #[must_use]
    pub const fn with_context_window(mut self, tokens: u64) -> Self {
        self.context_window = tokens;
        self
    }
}

fn input_items(messages: &[Message], include_reasoning: bool) -> Vec<Value> {
    let mut items = Vec::new();
    for message in messages {
        match message {
            Message::User { content, .. } => items.push(json!({"role":"user","content":content.iter().map(|block| match block { crate::protocol::UserContent::Text{text} => json!({"type":"input_text","text":text}) }).collect::<Vec<_>>() })),
            Message::Assistant { content, .. } => for block in content {
                match block {
                    AssistantContent::Text { text } => items.push(json!({"role":"assistant","content":[{"type":"output_text","text":text}]})),
                    AssistantContent::Thinking { thinking, signature, .. } if include_reasoning && signature.is_some() => items.push(json!({"type":"reasoning","encrypted_content":signature,"summary":if thinking.is_empty() { Vec::<Value>::new() } else { vec![json!({"type":"summary_text","text":thinking})] }})),
                    AssistantContent::Thinking { .. } => {},
                    AssistantContent::ToolCall { id, name, arguments, .. } => items.push(json!({"type":"function_call","call_id":id,"name":name,"arguments":arguments.to_string()})),
                }
            },
            Message::ToolResult { tool_call_id, content, .. } => items.push(json!({"type":"function_call_output","call_id":tool_call_id,"output":content})),
            Message::CompactionSummary { summary, .. } => items.push(json!({"role":"user","content":[{"type":"input_text","text":format!("<context-summary>\n{summary}\n</context-summary>")}]})),
            Message::BashExecution { command, output, .. } => items.push(json!({"role":"user","content":[{"type":"input_text","text":format!("Ran `{command}`\n```\n{output}\n```")}]})),
        }
    }
    items
}

#[async_trait]
impl Provider for OpenAiProvider {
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
        let tools = request.tools.iter().map(|tool| json!({"type":"function","name":tool.name,"description":tool.description,"parameters":tool.parameters,"strict":false})).collect::<Vec<_>>();
        let request_model = if self.request_model.is_empty() {
            &self.model
        } else {
            &self.request_model
        };
        let include_reasoning = request.model.as_ref().is_some_and(|model| model.reasoning);
        let mut payload = json!({"model":request_model,"instructions":request.system_prompt,"input":input_items(&request.messages, include_reasoning),"tools":tools,"stream":true});
        if let Some(model) = request.model.as_ref() {
            payload["max_output_tokens"] = Value::from(model.max_tokens);
            if model
                .compat
                .as_ref()
                .and_then(|compat| compat.get("supportsStore"))
                .and_then(Value::as_bool)
                .unwrap_or(true)
            {
                payload["store"] = Value::Bool(false);
            }
        }
        if self.codex_compat {
            payload["store"] = Value::Bool(false);
            payload["text"] = json!({"verbosity":"low"});
            payload["include"] = json!(["reasoning.encrypted_content"]);
            payload["tool_choice"] = Value::String("auto".into());
            payload["parallel_tool_calls"] = Value::Bool(true);
        }
        if let Some(effort) = request
            .model
            .as_ref()
            .and_then(|model| model.map_thinking_level(request.thinking_level))
        {
            payload["reasoning"] = json!({"effort":effort,"summary":"auto"});
            payload["include"] = json!(["reasoning.encrypted_content"]);
        }
        let codex = if let Some(directory) = &self.codex_auth_dir {
            Some(tokio::select! {
                () = cancel.cancelled() => return Err(ProviderError::Aborted),
                result = crate::auth::codex_credentials(directory) =>
                    result.map_err(|error| ProviderError::Authentication(error.to_string()))?,
            })
        } else {
            None
        };
        let mut http_request = self
            .client
            .post(format!("{}/{}", self.base_url, self.endpoint))
            .header(
                &self.auth_header,
                format!(
                    "{}{}",
                    self.auth_prefix,
                    codex
                        .as_ref()
                        .map_or(self.api_key.as_str(), |(access, _)| access)
                ),
            )
            .json(&payload);
        if let Some((_, account)) = codex {
            http_request = http_request.header("chatgpt-account-id", account);
        }
        for (name, value) in &self.extra_headers {
            http_request = http_request.header(name, value);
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
        let mut thinking_signature = None;
        let mut calls: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
        let mut usage = Usage::default();
        loop {
            let data = tokio::select! { () = cancel.cancelled() => return Err(ProviderError::Aborted), data = decoder.next_data() => data? };
            let Some(data) = data else {
                break;
            };
            if data == "[DONE]" {
                break;
            }
            let event: Value = serde_json::from_str(&data)
                .map_err(|error| ProviderError::Protocol(error.to_string()))?;
            match event
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or_default()
            {
                "response.output_text.delta" => {
                    if let Some(delta) = event.get("delta").and_then(Value::as_str) {
                        text.push_str(delta);
                        let _ = events.send(ProviderEvent::TextDelta {
                            delta: delta.into(),
                        });
                    }
                }
                "response.reasoning_summary_text.delta" => {
                    if let Some(delta) = event.get("delta").and_then(Value::as_str) {
                        thinking.push_str(delta);
                        let _ = events.send(ProviderEvent::ThinkingDelta {
                            delta: delta.into(),
                        });
                    }
                }
                "response.output_item.added" => {
                    let index = event
                        .get("output_index")
                        .and_then(Value::as_u64)
                        .and_then(|value| usize::try_from(value).ok())
                        .unwrap_or(calls.len());
                    let item = &event["item"];
                    if item.get("type").and_then(Value::as_str) == Some("function_call") {
                        let id = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned();
                        let name = item
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned();
                        calls.insert(index, (id.clone(), name.clone(), String::new()));
                        let _ = events.send(ProviderEvent::ToolCallStart { index, id, name });
                    }
                }
                "response.output_item.done" => {
                    let item = &event["item"];
                    if item.get("type").and_then(Value::as_str) == Some("reasoning") {
                        thinking_signature = item
                            .get("encrypted_content")
                            .and_then(Value::as_str)
                            .map(str::to_owned);
                    }
                }
                "response.function_call_arguments.delta" => {
                    let index = event
                        .get("output_index")
                        .and_then(Value::as_u64)
                        .and_then(|value| usize::try_from(value).ok())
                        .unwrap_or(0);
                    if let Some(delta) = event.get("delta").and_then(Value::as_str) {
                        if let Some(call) = calls.get_mut(&index) {
                            call.2.push_str(delta);
                        }
                        let _ = events.send(ProviderEvent::ToolCallDelta {
                            index,
                            delta: delta.into(),
                        });
                    }
                }
                "response.completed" => {
                    let raw = &event["response"]["usage"];
                    usage.input = raw.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
                    usage.output = raw
                        .get("output_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    usage.cache_read = raw
                        .pointer("/input_tokens_details/cached_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                }
                "error" | "response.failed" => {
                    return Err(ProviderError::Request(event.to_string()));
                }
                _ => {}
            }
        }
        let mut content = Vec::new();
        if !thinking.is_empty() || thinking_signature.is_some() {
            content.push(AssistantContent::Thinking {
                thinking,
                signature: thinking_signature,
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
                arguments: serde_json::from_str(&arguments).map_err(|error| {
                    ProviderError::Protocol(format!("invalid tool arguments: {error}"))
                })?,
                thought_signature: None,
            });
        }
        let stop_reason = if content
            .iter()
            .any(|block| matches!(block, AssistantContent::ToolCall { .. }))
        {
            StopReason::ToolUse
        } else {
            StopReason::Stop
        };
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
    fn maps_tool_calls_and_results_to_responses_items() {
        let messages = vec![
            Message::Assistant {
                content: vec![AssistantContent::ToolCall {
                    id: "call-1".into(),
                    name: "read".into(),
                    arguments: json!({"path":"README.md"}),
                    thought_signature: None,
                }],
                stop_reason: StopReason::ToolUse,
                usage: Usage::default(),
                provider: "openai".into(),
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

        let items = input_items(&messages, false);
        assert_eq!(items[0]["type"], "function_call");
        assert_eq!(items[0]["call_id"], "call-1");
        assert_eq!(items[1]["type"], "function_call_output");
        assert_eq!(items[1]["call_id"], "call-1");
    }
}
