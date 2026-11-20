use std::collections::VecDeque;

use async_trait::async_trait;
use tokio::sync::{Mutex, mpsc};
use tokio_util::sync::CancellationToken;

use crate::protocol::{Message, ProviderEvent};

use super::{Provider, ProviderError, ProviderRequest};

#[derive(Debug)]
pub struct FakeProvider {
    responses: Mutex<VecDeque<Message>>,
    requests: Mutex<Vec<ProviderRequest>>,
    context_window: u64,
}

impl FakeProvider {
    #[must_use]
    pub fn new(responses: impl IntoIterator<Item = Message>) -> Self {
        Self {
            responses: Mutex::new(responses.into_iter().collect()),
            requests: Mutex::new(Vec::new()),
            context_window: 200_000,
        }
    }

    pub async fn requests(&self) -> Vec<ProviderRequest> {
        self.requests.lock().await.clone()
    }

    #[must_use]
    pub const fn with_context_window(mut self, context_window: u64) -> Self {
        self.context_window = context_window;
        self
    }
}

#[async_trait]
impl Provider for FakeProvider {
    fn name(&self) -> &str {
        "fake"
    }
    fn model(&self) -> &str {
        "fake-model"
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
        if cancel.is_cancelled() {
            return Err(ProviderError::Aborted);
        }
        self.requests.lock().await.push(request);
        let message = self.responses.lock().await.pop_front().ok_or_else(|| {
            ProviderError::Protocol("fake provider has no scripted response".into())
        })?;
        let _ = events.send(ProviderEvent::Start);
        if let Some(content) = message.assistant_content() {
            for (index, block) in content.iter().enumerate() {
                match block {
                    crate::protocol::AssistantContent::Text { text } => {
                        let _ = events.send(ProviderEvent::IndexedTextDelta {
                            index,
                            thinking: false,
                            delta: text.clone(),
                        });
                    }
                    crate::protocol::AssistantContent::Thinking { thinking, .. } => {
                        let _ = events.send(ProviderEvent::IndexedTextDelta {
                            index,
                            thinking: true,
                            delta: thinking.clone(),
                        });
                    }
                    crate::protocol::AssistantContent::ToolCall {
                        id,
                        name,
                        arguments,
                        ..
                    } => {
                        let _ = events.send(ProviderEvent::ToolCallStart {
                            index,
                            id: id.clone(),
                            name: name.clone(),
                        });
                        let _ = events.send(ProviderEvent::ToolCallDelta {
                            index,
                            delta: arguments.to_string(),
                        });
                    }
                }
            }
        }
        Ok(message)
    }
}
