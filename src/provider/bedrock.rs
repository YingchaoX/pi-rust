use std::collections::BTreeMap;

use async_trait::async_trait;
use aws_config::BehaviorVersion;
use aws_sdk_bedrockruntime::types::{
    ContentBlock, ContentBlockDelta, ContentBlockStart, ConversationRole, ConverseStreamOutput,
    Message as BedrockMessage, ReasoningContentBlock, ReasoningContentBlockDelta,
    ReasoningTextBlock, SystemContentBlock, Tool, ToolConfiguration, ToolInputSchema,
    ToolResultBlock, ToolResultContentBlock, ToolResultStatus, ToolSpecification, ToolUseBlock,
};
use aws_smithy_types::{Document, Number};
use serde_json::Value;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::protocol::{AssistantContent, Message, ProviderEvent, StopReason, Usage, now_ms};

use super::{Provider, ProviderError, ProviderRequest, classify_error};

#[derive(Debug, Clone)]
pub struct BedrockProvider {
    model: String,
    context_window: u64,
}

impl BedrockProvider {
    #[must_use]
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            context_window: 1_000_000,
        }
    }
}

fn document(value: &Value) -> Document {
    match value {
        Value::Null => Document::Null,
        Value::Bool(value) => Document::Bool(*value),
        Value::Number(value) => value
            .as_i64()
            .map(|number| Document::Number(Number::NegInt(number)))
            .or_else(|| {
                value
                    .as_u64()
                    .map(|number| Document::Number(Number::PosInt(number)))
            })
            .or_else(|| {
                value
                    .as_f64()
                    .map(|number| Document::Number(Number::Float(number)))
            })
            .unwrap_or(Document::Null),
        Value::String(value) => Document::String(value.clone()),
        Value::Array(values) => Document::Array(values.iter().map(document).collect()),
        Value::Object(values) => Document::Object(
            values
                .iter()
                .map(|(key, value)| (key.clone(), document(value)))
                .collect(),
        ),
    }
}

fn bedrock_messages(messages: &[Message]) -> Result<Vec<BedrockMessage>, ProviderError> {
    messages
        .iter()
        .map(|message| {
            let (role, content) = match message {
                Message::User { content, .. } => (
                    ConversationRole::User,
                    content
                        .iter()
                        .map(|block| match block {
                            crate::protocol::UserContent::Text { text } => {
                                ContentBlock::Text(text.clone())
                            }
                        })
                        .collect(),
                ),
                Message::Assistant { content, .. } => {
                    let mut converted = Vec::new();
                    for block in content {
                        match block {
                            AssistantContent::Text { text } => {
                                converted.push(ContentBlock::Text(text.clone()));
                            }
                            AssistantContent::Thinking {
                                thinking,
                                signature,
                                ..
                            } => {
                                let block = ReasoningTextBlock::builder()
                                    .text(thinking)
                                    .set_signature(signature.clone())
                                    .build()
                                    .map_err(|error| ProviderError::Protocol(error.to_string()))?;
                                converted.push(ContentBlock::ReasoningContent(
                                    ReasoningContentBlock::ReasoningText(block),
                                ));
                            }
                            AssistantContent::ToolCall {
                                id,
                                name,
                                arguments,
                                ..
                            } => converted.push(ContentBlock::ToolUse(
                                ToolUseBlock::builder()
                                    .tool_use_id(id)
                                    .name(name)
                                    .input(document(arguments))
                                    .build()
                                    .map_err(|error| ProviderError::Protocol(error.to_string()))?,
                            )),
                        }
                    }
                    (ConversationRole::Assistant, converted)
                }
                Message::ToolResult {
                    tool_call_id,
                    content,
                    is_error,
                    ..
                } => (
                    ConversationRole::User,
                    vec![ContentBlock::ToolResult(
                        ToolResultBlock::builder()
                            .tool_use_id(tool_call_id)
                            .content(ToolResultContentBlock::Text(content.clone()))
                            .status(if *is_error {
                                ToolResultStatus::Error
                            } else {
                                ToolResultStatus::Success
                            })
                            .build()
                            .map_err(|error| ProviderError::Protocol(error.to_string()))?,
                    )],
                ),
                Message::CompactionSummary { summary, .. } => (
                    ConversationRole::User,
                    vec![ContentBlock::Text(format!(
                        "<context-summary>\n{summary}\n</context-summary>"
                    ))],
                ),
                Message::BashExecution {
                    command, output, ..
                } => (
                    ConversationRole::User,
                    vec![ContentBlock::Text(format!(
                        "Ran `{command}`\n```\n{output}\n```"
                    ))],
                ),
            };
            BedrockMessage::builder()
                .role(role)
                .set_content(Some(content))
                .build()
                .map_err(|error| ProviderError::Protocol(error.to_string()))
        })
        .collect()
}

fn tool_configuration(
    request: &ProviderRequest,
) -> Result<Option<ToolConfiguration>, ProviderError> {
    if request.tools.is_empty() {
        return Ok(None);
    }
    let tools = request
        .tools
        .iter()
        .map(|tool| {
            ToolSpecification::builder()
                .name(&tool.name)
                .description(&tool.description)
                .input_schema(ToolInputSchema::Json(document(&tool.parameters)))
                .build()
                .map(Tool::ToolSpec)
                .map_err(|error| ProviderError::Protocol(error.to_string()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Some(
        ToolConfiguration::builder()
            .set_tools(Some(tools))
            .build()
            .map_err(|error| ProviderError::Protocol(error.to_string()))?,
    ))
}

#[async_trait]
impl Provider for BedrockProvider {
    fn name(&self) -> &str {
        "amazon-bedrock"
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
        let region = std::env::var("AWS_BEDROCK_REGION")
            .or_else(|_| std::env::var("AWS_REGION"))
            .unwrap_or_else(|_| "us-east-1".into());
        let mut loader = aws_config::defaults(BehaviorVersion::latest())
            .region(aws_types::region::Region::new(region));
        if let Ok(profile) = std::env::var("AWS_PROFILE") {
            loader = loader.profile_name(profile);
        }
        if let Ok(token) = std::env::var("AWS_BEARER_TOKEN_BEDROCK") {
            loader = loader
                .token_provider(aws_credential_types::Token::new(token, None))
                .auth_scheme_preference([
                    aws_smithy_runtime_api::client::auth::AuthSchemeId::from("httpBearerAuth"),
                ]);
        }
        let config = loader.load().await;
        let client = aws_sdk_bedrockruntime::Client::new(&config);
        let mut operation = client
            .converse_stream()
            .model_id(&self.model)
            .set_messages(Some(bedrock_messages(&request.messages)?))
            .set_system(
                (!request.system_prompt.is_empty())
                    .then(|| vec![SystemContentBlock::Text(request.system_prompt.clone())]),
            )
            .set_tool_config(tool_configuration(&request)?);
        operation = operation.inference_config(
            aws_sdk_bedrockruntime::types::InferenceConfiguration::builder()
                .max_tokens(
                    i32::try_from(
                        request
                            .model
                            .as_ref()
                            .map_or(16_384, |model| model.max_tokens),
                    )
                    .unwrap_or(i32::MAX),
                )
                .build(),
        );
        if request.thinking_level != crate::model::ThinkingLevel::Off
            && request.model.as_ref().is_some_and(|model| {
                model.reasoning && model.id.to_ascii_lowercase().contains("claude")
            })
        {
            let adaptive = request.model.as_ref().is_some_and(|model| {
                model
                    .compat
                    .as_ref()
                    .and_then(|compat| compat.get("forceAdaptiveThinking"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
            });
            let fields = if adaptive {
                serde_json::json!({"thinking":{"type":"adaptive","display":"summarized"},"output_config":{"effort":request.model.as_ref().and_then(|model| model.map_thinking_level(request.thinking_level)).unwrap_or_else(|| "high".into())}})
            } else {
                let budget = request
                    .thinking_budget
                    .unwrap_or(match request.thinking_level {
                        crate::model::ThinkingLevel::Minimal => 1_024,
                        crate::model::ThinkingLevel::Low => 2_048,
                        crate::model::ThinkingLevel::Medium => 8_192,
                        _ => 16_384,
                    });
                serde_json::json!({"thinking":{"type":"enabled","budget_tokens":budget,"display":"summarized"},"anthropic_beta":["interleaved-thinking-2025-05-14"]})
            };
            operation = operation.additional_model_request_fields(document(&fields));
        }
        let response = tokio::select! {
            () = cancel.cancelled() => return Err(ProviderError::Aborted),
            response = operation.send() => response.map_err(|error| classify_error(error.to_string()))?,
        };
        let _ = events.send(ProviderEvent::Start);

        let mut stream = response.stream;
        let mut blocks = BTreeMap::<usize, AssistantContent>::new();
        let mut arguments = BTreeMap::<usize, String>::new();
        let mut usage = Usage::default();
        let mut stop_reason = StopReason::Stop;
        loop {
            let item = tokio::select! {
                () = cancel.cancelled() => return Err(ProviderError::Aborted),
                item = stream.recv() => item.map_err(|error| classify_error(error.to_string()))?,
            };
            let Some(item) = item else { break };
            match item {
                ConverseStreamOutput::ContentBlockStart(event) => {
                    let index = usize::try_from(event.content_block_index()).unwrap_or(0);
                    if let Some(ContentBlockStart::ToolUse(tool)) = event.start() {
                        blocks.insert(
                            index,
                            AssistantContent::ToolCall {
                                id: tool.tool_use_id().into(),
                                name: tool.name().into(),
                                arguments: Value::Null,
                                thought_signature: None,
                            },
                        );
                        arguments.insert(index, String::new());
                        let _ = events.send(ProviderEvent::ToolCallStart {
                            index,
                            id: tool.tool_use_id().into(),
                            name: tool.name().into(),
                        });
                    }
                }
                ConverseStreamOutput::ContentBlockDelta(event) => {
                    let index = usize::try_from(event.content_block_index()).unwrap_or(0);
                    match event.delta() {
                        Some(ContentBlockDelta::Text(delta)) => {
                            if let AssistantContent::Text { text } = blocks
                                .entry(index)
                                .or_insert_with(|| AssistantContent::Text {
                                    text: String::new(),
                                })
                            {
                                text.push_str(delta);
                            }
                            let _ = events.send(ProviderEvent::IndexedTextDelta {
                                index,
                                thinking: false,
                                delta: delta.clone(),
                            });
                        }
                        Some(ContentBlockDelta::ToolUse(delta)) => {
                            arguments.entry(index).or_default().push_str(delta.input());
                            let _ = events.send(ProviderEvent::ToolCallDelta {
                                index,
                                delta: delta.input().into(),
                            });
                        }
                        Some(ContentBlockDelta::ReasoningContent(delta)) => match delta {
                            ReasoningContentBlockDelta::Text(text) => {
                                if let AssistantContent::Thinking { thinking, .. } = blocks
                                    .entry(index)
                                    .or_insert_with(|| AssistantContent::Thinking {
                                        thinking: String::new(),
                                        signature: None,
                                        redacted: false,
                                    })
                                {
                                    thinking.push_str(text);
                                }
                                let _ = events.send(ProviderEvent::IndexedTextDelta {
                                    index,
                                    thinking: true,
                                    delta: text.clone(),
                                });
                            }
                            ReasoningContentBlockDelta::Signature(value) => {
                                if let Some(AssistantContent::Thinking { signature, .. }) =
                                    blocks.get_mut(&index)
                                {
                                    *signature = Some(value.clone());
                                }
                            }
                            _ => {}
                        },
                        _ => {}
                    }
                }
                ConverseStreamOutput::ContentBlockStop(event) => {
                    let index = usize::try_from(event.content_block_index()).unwrap_or(0);
                    if let Some(AssistantContent::ToolCall {
                        arguments: value, ..
                    }) = blocks.get_mut(&index)
                    {
                        *value = serde_json::from_str(
                            arguments.get(&index).map_or("{}", String::as_str),
                        )
                        .map_err(|error| {
                            ProviderError::Protocol(format!(
                                "invalid Bedrock tool arguments: {error}"
                            ))
                        })?;
                    }
                }
                ConverseStreamOutput::MessageStop(event) => {
                    stop_reason = match event.stop_reason().as_str() {
                        "tool_use" => StopReason::ToolUse,
                        "max_tokens" => StopReason::Length,
                        _ => StopReason::Stop,
                    };
                }
                ConverseStreamOutput::Metadata(event) => {
                    if let Some(raw) = event.usage() {
                        usage.input = u64::try_from(raw.input_tokens()).unwrap_or(0);
                        usage.output = u64::try_from(raw.output_tokens()).unwrap_or(0);
                        usage.cache_read = raw
                            .cache_read_input_tokens()
                            .and_then(|value| u64::try_from(value).ok())
                            .unwrap_or(0);
                        usage.cache_write = raw
                            .cache_write_input_tokens()
                            .and_then(|value| u64::try_from(value).ok())
                            .unwrap_or(0);
                    }
                }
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
    use serde_json::json;

    #[test]
    fn converts_json_schema_to_smithy_document() {
        let value = json!({"type":"object","required":["path"],"flag":true});
        assert!(matches!(document(&value), Document::Object(_)));
    }
}
