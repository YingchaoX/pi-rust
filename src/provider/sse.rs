use futures_util::stream::{BoxStream, StreamExt};

use super::ProviderError;

pub struct SseDecoder {
    stream: BoxStream<'static, Result<bytes::Bytes, reqwest::Error>>,
    buffer: String,
    idle_timeout: Option<std::time::Duration>,
}

impl SseDecoder {
    pub fn new(response: reqwest::Response, idle_timeout_ms: Option<u64>) -> Self {
        Self {
            stream: response.bytes_stream().boxed(),
            buffer: String::new(),
            idle_timeout: idle_timeout_ms
                .filter(|timeout| *timeout > 0)
                .map(std::time::Duration::from_millis),
        }
    }

    pub async fn next_data(&mut self) -> Result<Option<String>, ProviderError> {
        loop {
            if let Some(end) = self.buffer.find("\n\n") {
                let frame = self.buffer.drain(..end + 2).collect::<String>();
                let data = frame
                    .lines()
                    .filter_map(|line| line.strip_prefix("data:"))
                    .map(str::trim_start)
                    .collect::<Vec<_>>()
                    .join("\n");
                if !data.is_empty() {
                    return Ok(Some(data));
                }
            }
            let next = if let Some(timeout) = self.idle_timeout {
                tokio::time::timeout(timeout, self.stream.next())
                    .await
                    .map_err(|_| {
                        ProviderError::Retryable(format!(
                            "HTTP stream idle for {} ms",
                            timeout.as_millis()
                        ))
                    })?
            } else {
                self.stream.next().await
            };
            let Some(chunk) = next else {
                if self.buffer.trim().is_empty() {
                    return Ok(None);
                }
                self.buffer.push_str("\n\n");
                continue;
            };
            let chunk = chunk.map_err(|error| ProviderError::Request(error.to_string()))?;
            self.buffer
                .push_str(&String::from_utf8_lossy(&chunk).replace("\r\n", "\n"));
        }
    }
}
