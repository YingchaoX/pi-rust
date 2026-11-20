use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::model::ThinkingLevel;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TransportSetting {
    #[default]
    Auto,
    Sse,
    Websocket,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct CompactionConfig {
    pub enabled: bool,
    pub reserve_tokens: u64,
    pub keep_recent_tokens: u64,
}

impl Default for CompactionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            reserve_tokens: 16_384,
            keep_recent_tokens: 20_000,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ProviderRetryConfig {
    pub timeout_ms: Option<u64>,
    pub max_retries: Option<usize>,
    pub max_retry_delay_ms: u64,
}

impl Default for ProviderRetryConfig {
    fn default() -> Self {
        Self {
            timeout_ms: None,
            max_retries: None,
            max_retry_delay_ms: 60_000,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct RetryConfig {
    pub enabled: bool,
    pub max_retries: usize,
    pub base_delay_ms: u64,
    pub provider: ProviderRetryConfig,
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_retries: 3,
            base_delay_ms: 2_000,
            provider: ProviderRetryConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Settings {
    pub default_provider: Option<String>,
    pub default_model: Option<String>,
    pub default_base_url: Option<String>,
    pub default_thinking_level: ThinkingLevel,
    pub transport: TransportSetting,
    pub steering_mode: String,
    pub follow_up_mode: String,
    pub compaction: CompactionConfig,
    pub retry: RetryConfig,
    pub thinking_budgets: BTreeMap<ThinkingLevel, u64>,
    pub session_dir: Option<PathBuf>,
    pub http_idle_timeout_ms: Option<u64>,
    pub websocket_connect_timeout_ms: Option<u64>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            default_provider: None,
            default_model: None,
            default_base_url: None,
            default_thinking_level: ThinkingLevel::Off,
            transport: TransportSetting::Auto,
            steering_mode: "one-at-a-time".into(),
            follow_up_mode: "one-at-a-time".into(),
            compaction: CompactionConfig::default(),
            retry: RetryConfig::default(),
            thinking_budgets: BTreeMap::new(),
            session_dir: None,
            http_idle_timeout_ms: None,
            websocket_connect_timeout_ms: None,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SettingsError {
    #[error("failed to read settings at {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("invalid settings at {path}: {source}")]
    Invalid {
        path: PathBuf,
        source: serde_json::Error,
    },
}

impl Settings {
    pub async fn load(
        agent_dir: &Path,
        cwd: &Path,
        project_trusted: bool,
    ) -> Result<Self, SettingsError> {
        let mut merged = serde_json::to_value(Self::default()).expect("settings serialize");
        merge_file(&mut merged, &agent_dir.join("settings.json")).await?;
        if project_trusted {
            merge_file(&mut merged, &cwd.join(".pi/settings.json")).await?;
        }
        serde_json::from_value(merged).map_err(|source| SettingsError::Invalid {
            path: cwd.join(".pi/settings.json"),
            source,
        })
    }
}

async fn merge_file(target: &mut Value, path: &Path) -> Result<(), SettingsError> {
    let contents = match tokio::fs::read_to_string(path).await {
        Ok(contents) => contents,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(source) => {
            return Err(SettingsError::Io {
                path: path.to_path_buf(),
                source,
            });
        }
    };
    let source = serde_json::from_str(&contents).map_err(|source| SettingsError::Invalid {
        path: path.to_path_buf(),
        source,
    })?;
    deep_merge(target, source);
    Ok(())
}

fn deep_merge(target: &mut Value, source: Value) {
    match (target, source) {
        (Value::Object(target), Value::Object(source)) => {
            for (key, value) in source {
                deep_merge(target.entry(key).or_insert(Value::Null), value);
            }
        }
        (target, source) => *target = source,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn project_settings_deep_merge_over_global_when_trusted() {
        let temp = tempfile::tempdir().unwrap();
        let agent = temp.path().join("agent");
        let cwd = temp.path().join("project");
        tokio::fs::create_dir_all(cwd.join(".pi")).await.unwrap();
        tokio::fs::create_dir_all(&agent).await.unwrap();
        tokio::fs::write(
            agent.join("settings.json"),
            r#"{"compaction":{"reserveTokens":100},"defaultProvider":"openai","defaultBaseUrl":"https://global.example/v1"}"#,
        )
        .await
        .unwrap();
        tokio::fs::write(
            cwd.join(".pi/settings.json"),
            r#"{"compaction":{"keepRecentTokens":50},"defaultBaseUrl":"https://project.example/v1"}"#,
        )
        .await
        .unwrap();
        let settings = Settings::load(&agent, &cwd, true).await.unwrap();
        assert_eq!(settings.default_provider.as_deref(), Some("openai"));
        assert_eq!(
            settings.default_base_url.as_deref(),
            Some("https://project.example/v1")
        );
        assert_eq!(settings.compaction.reserve_tokens, 100);
        assert_eq!(settings.compaction.keep_recent_tokens, 50);
        let untrusted = Settings::load(&agent, &cwd, false).await.unwrap();
        assert_eq!(
            untrusted.default_base_url.as_deref(),
            Some("https://global.example/v1")
        );
        assert_eq!(untrusted.compaction.keep_recent_tokens, 20_000);
    }
}
