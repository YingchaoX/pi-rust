use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::protocol::{AssistantContent, Message, ProviderEvent, StopReason, Usage, now_ms};

use super::sse::SseDecoder;
use super::{Provider, ProviderError, ProviderRequest, http_error};

#[derive(Debug, Clone)]
pub struct GoogleProvider {
    client: reqwest::Client,
    provider_name: String,
    api_key: String,
    auth_header: String,
    auth_prefix: String,
    base_url: String,
    model: String,
    context_window: u64,
}

impl GoogleProvider {
    #[must_use]
    pub fn new(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            client: reqwest::Client::new(),
            provider_name: "google".into(),
            api_key: api_key.into(),
            auth_header: "x-goog-api-key".into(),
            auth_prefix: String::new(),
            base_url: "https://generativelanguage.googleapis.com/v1beta".into(),
            model: model.into(),
            context_window: 1_048_576,
        }
    }

    #[must_use]
    pub fn with_provider_name(mut self, provider_name: impl Into<String>) -> Self {
        self.provider_name = provider_name.into();
        self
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
}

fn google_contents(messages: &[Message]) -> Vec<Value> {
    messages
        .iter()
        .map(|message| match message {
            Message::User { content, .. } => json!({
                "role":"user",
                "parts":content.iter().map(|block| match block {
                    crate::protocol::UserContent::Text { text } => json!({"text":text}),
                }).collect::<Vec<_>>()
            }),
            Message::Assistant { content, .. } => json!({
                "role":"model",
                "parts":content.iter().map(|block| match block {
                    AssistantContent::Text { text } => json!({"text":text}),
                    AssistantContent::Thinking { thinking, signature, .. } => {
                        let mut part = json!({"text":thinking,"thought":true});
                        if let Some(signature) = signature {
                            part["thoughtSignature"] = Value::String(signature.clone());
                        }
                        part
                    }
                    AssistantContent::ToolCall { id, name, arguments, thought_signature } => {
                        let mut part = json!({"functionCall":{"id":id,"name":name,"args":arguments}});
                        if let Some(signature) = thought_signature {
                            part["thoughtSignature"] = Value::String(signature.clone());
                        }
                        part
                    }
                }).collect::<Vec<_>>()
            }),
            Message::ToolResult { tool_call_id, tool_name, content, is_error, .. } => json!({
                "role":"user",
                "parts":[{"functionResponse":{
                    "id":tool_call_id,
                    "name":tool_name,
                    "response":{"output":content,"is_error":is_error}
                }}]
            }),
            Message::CompactionSummary { summary, .. } => json!({
                "role":"user",
                "parts":[{"text":format!("<context-summary>\n{summary}\n</context-summary>")}]
            }),
            Message::BashExecution { command, output, .. } => json!({"role":"user","parts":[{"text":format!("Ran `{command}`\n```\n{output}\n```")}]}),
        })
        .collect()
}

#[async_trait]
impl Provider for GoogleProvider {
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
        let declarations = request
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "name":tool.name,
                    "description":tool.description,
                    "parameters":tool.parameters
                })
            })
            .collect::<Vec<_>>();
        let mut payload = json!({
            "systemInstruction":{"parts":[{"text":request.system_prompt}]},
            "contents":google_contents(&request.messages)
        });
        if !declarations.is_empty() {
            payload["tools"] = json!([{"functionDeclarations":declarations}]);
        }
        if let Some(level) = request
            .model
            .as_ref()
            .and_then(|model| model.map_thinking_level(request.thinking_level))
        {
            payload["generationConfig"]["thinkingConfig"] = if level == "max" {
                json!({"thinkingBudget":-1,"includeThoughts":true})
            } else {
                let budget = request.thinking_budget.unwrap_or(match level.as_str() {
                    "minimal" => 1_024,
                    "low" => 2_048,
                    "medium" => 8_192,
                    "high" => 16_384,
                    "xhigh" => 32_768,
                    _ => 8_192,
                });
                json!({"thinkingBudget":budget,"includeThoughts":true})
            };
        }
        let url = format!(
            "{}/models/{}:streamGenerateContent?alt=sse",
            self.base_url, self.model
        );
        let response = tokio::select! {
            () = cancel.cancelled() => return Err(ProviderError::Aborted),
            response = self.client.post(url).header(&self.auth_header, format!("{}{}", self.auth_prefix, self.api_key)).json(&payload).send() => {
                response.map_err(|error| ProviderError::Request(error.to_string()))?
            }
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
        let mut content = Vec::new();
        let mut usage = Usage::default();
        let mut stop_reason = StopReason::Stop;
        let mut call_index = 0_usize;
        loop {
            let data = tokio::select! {
                () = cancel.cancelled() => return Err(ProviderError::Aborted),
                data = decoder.next_data() => data?,
            };
            let Some(data) = data else {
                break;
            };
            let chunk: Value = serde_json::from_str(&data)
                .map_err(|error| ProviderError::Protocol(error.to_string()))?;
            if let Some(raw) = chunk.get("usageMetadata") {
                let prompt = raw
                    .get("promptTokenCount")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                usage.cache_read = raw
                    .get("cachedContentTokenCount")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                usage.input = prompt.saturating_sub(usage.cache_read);
                usage.output = raw
                    .get("candidatesTokenCount")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
            }
            let Some(candidate) = chunk
                .get("candidates")
                .and_then(Value::as_array)
                .and_then(|items| items.first())
            else {
                continue;
            };
            if candidate.get("finishReason").and_then(Value::as_str) == Some("MAX_TOKENS") {
                stop_reason = StopReason::Length;
            }
            let parts = candidate
                .pointer("/content/parts")
                .and_then(Value::as_array)
                .into_iter()
                .flatten();
            for part in parts {
                let signature = part
                    .get("thoughtSignature")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                if let Some(call) = part.get("functionCall") {
                    let id = call
                        .get("id")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                        .unwrap_or_else(|| format!("google-{}-{call_index}", now_ms()));
                    let name = call
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned();
                    let arguments = call.get("args").cloned().unwrap_or_else(|| json!({}));
                    let _ = events.send(ProviderEvent::ToolCallStart {
                        index: call_index,
                        id: id.clone(),
                        name: name.clone(),
                    });
                    let _ = events.send(ProviderEvent::ToolCallDelta {
                        index: call_index,
                        delta: arguments.to_string(),
                    });
                    content.push(AssistantContent::ToolCall {
                        id,
                        name,
                        arguments,
                        thought_signature: signature,
                    });
                    call_index += 1;
                } else if let Some(text) = part.get("text").and_then(Value::as_str) {
                    if part.get("thought").and_then(Value::as_bool) == Some(true) {
                        let _ = events.send(ProviderEvent::IndexedTextDelta {
                            index: content.len(),
                            delta: text.into(),
                            thinking: true,
                        });
                        content.push(AssistantContent::Thinking {
                            thinking: text.into(),
                            signature,
                            redacted: false,
                        });
                    } else {
                        let _ = events.send(ProviderEvent::IndexedTextDelta {
                            index: content.len(),
                            delta: text.into(),
                            thinking: false,
                        });
                        content.push(AssistantContent::Text { text: text.into() });
                    }
                }
            }
        }
        if content
            .iter()
            .any(|block| matches!(block, AssistantContent::ToolCall { .. }))
        {
            stop_reason = StopReason::ToolUse;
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
    fn preserves_function_ids_and_thought_signatures() {
        let messages = vec![Message::Assistant {
            content: vec![AssistantContent::ToolCall {
                id: "call-1".into(),
                name: "read".into(),
                arguments: json!({"path":"README.md"}),
                thought_signature: Some("signature".into()),
            }],
            stop_reason: StopReason::ToolUse,
            usage: Usage::default(),
            provider: "google".into(),
            model: "test".into(),
            timestamp: now_ms(),
            error_message: None,
        }];
        let mapped = google_contents(&messages);
        assert_eq!(mapped[0]["parts"][0]["functionCall"]["id"], "call-1");
        assert_eq!(mapped[0]["parts"][0]["thoughtSignature"], "signature");
    }
}
