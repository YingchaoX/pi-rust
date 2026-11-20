mod anthropic;
#[cfg(feature = "bedrock")]
mod bedrock;
mod deepseek;
mod fake;
mod google;
mod openai;
mod pi_messages;
mod registry;
mod sse;

use async_trait::async_trait;
use serde_json::Value;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::model::{Model, ThinkingLevel};
use crate::protocol::{Message, ProviderEvent};
use crate::tools::ToolSpec;

pub use anthropic::AnthropicProvider;
#[cfg(feature = "bedrock")]
pub use bedrock::BedrockProvider;
pub use deepseek::ChatCompletionsProvider;
pub use fake::FakeProvider;
pub use google::GoogleProvider;
pub use openai::OpenAiProvider;
pub use pi_messages::PiMessagesProvider;
pub(crate) use registry::{OPENAI_COMPATIBLE, create_configured_provider};
pub use registry::{
    ProviderConfigError, ProviderInfo, ProviderProtocol, create_provider, detect_provider,
    provider_catalog, provider_info,
};

#[derive(Debug, Clone)]
pub struct ProviderRequest {
    pub system_prompt: String,
    pub messages: Vec<Message>,
    pub tools: Vec<ToolSpec>,
    pub model: Option<Model>,
    pub thinking_level: ThinkingLevel,
    pub thinking_budget: Option<u64>,
    pub http_idle_timeout_ms: Option<u64>,
    pub session_id: Option<String>,
}

#[derive(Debug, thiserror::Error)]
pub enum ProviderError {
    #[error("request aborted")]
    Aborted,
    #[error("provider request failed: {0}")]
    Request(String),
    #[error("provider returned invalid data: {0}")]
    Protocol(String),
    #[error("provider context window exceeded: {0}")]
    ContextOverflow(String),
    #[error("provider rate limited the request: {0}")]
    RateLimited(String),
    #[error("retryable provider failure: {0}")]
    Retryable(String),
    #[error("provider authentication failed: {0}")]
    Authentication(String),
}

pub(crate) fn http_error(status: reqwest::StatusCode, body: String) -> ProviderError {
    let detail = format!("HTTP {status}: {body}");
    let lower = body.to_ascii_lowercase();
    if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
        ProviderError::Authentication(detail)
    } else if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
        ProviderError::RateLimited(detail)
    } else if matches!(status.as_u16(), 408 | 409 | 425 | 500 | 502 | 503 | 504) {
        ProviderError::Retryable(detail)
    } else if lower.contains("context_length_exceeded")
        || lower.contains("context window")
        || lower.contains("maximum context")
        || lower.contains("too many tokens")
        || lower.contains("prompt is too long")
    {
        ProviderError::ContextOverflow(detail)
    } else {
        ProviderError::Request(detail)
    }
}

#[cfg(feature = "bedrock")]
pub(crate) fn classify_error(message: String) -> ProviderError {
    let lower = message.to_ascii_lowercase();
    if lower.contains("contextlength")
        || lower.contains("context window")
        || lower.contains("too many tokens")
        || lower.contains("input is too long")
    {
        ProviderError::ContextOverflow(message)
    } else if lower.contains("throttl")
        || lower.contains("rate limit")
        || lower.contains("too many requests")
    {
        ProviderError::RateLimited(message)
    } else if lower.contains("unauthorized")
        || lower.contains("forbidden")
        || lower.contains("invalid api key")
        || lower.contains("access denied")
    {
        ProviderError::Authentication(message)
    } else if lower.contains("timeout")
        || lower.contains("temporarily unavailable")
        || lower.contains("service unavailable")
    {
        ProviderError::Retryable(message)
    } else {
        ProviderError::Request(message)
    }
}

#[async_trait]
pub trait Provider: Send + Sync {
    fn name(&self) -> &str;
    fn model(&self) -> &str;
    fn context_window(&self) -> u64;

    async fn stream(
        &self,
        request: ProviderRequest,
        events: mpsc::UnboundedSender<ProviderEvent>,
        cancel: CancellationToken,
    ) -> Result<Message, ProviderError>;

    async fn transform_payload(&self, payload: Value) -> Result<Value, ProviderError> {
        Ok(payload)
    }
}

fn with_provider_headers(
    mut request: reqwest::RequestBuilder,
    provider: &str,
    context: &ProviderRequest,
) -> reqwest::RequestBuilder {
    if provider == "github-copilot" {
        let initiator = if matches!(context.messages.last(), Some(Message::User { .. })) {
            "user"
        } else {
            "agent"
        };
        request = request
            .header("user-agent", "GitHubCopilotChat/0.35.0")
            .header("editor-version", "vscode/1.107.0")
            .header("editor-plugin-version", "copilot-chat/0.35.0")
            .header("copilot-integration-id", "vscode-chat")
            .header("x-initiator", initiator)
            .header("openai-intent", "conversation-edits");
    } else if provider == "kimi-coding" {
        request = request.header("user-agent", "KimiCLI/1.5");
    } else if provider == "nvidia" {
        request = request.header("nvcf-poll-seconds", "3600");
    }
    if let Some(model) = &context.model {
        for (name, value) in &model.headers {
            if let Some(value) = crate::model_registry::config_value(value) {
                request = request.header(name, value);
            }
        }
    }
    request
}
