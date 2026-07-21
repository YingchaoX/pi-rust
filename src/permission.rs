use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::tools::ToolOutput;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PolicyDecision {
    Allow,
    Block { reason: String },
}

#[async_trait]
pub trait ToolPolicy: Send + Sync {
    async fn before_tool_call(&self, _name: &str, _args: &Value) -> PolicyDecision {
        PolicyDecision::Allow
    }
    async fn after_tool_call(&self, _name: &str, _args: &Value, output: ToolOutput) -> ToolOutput {
        output
    }
}

#[derive(Debug, Default)]
pub struct AllowAllPolicy;

#[async_trait]
impl ToolPolicy for AllowAllPolicy {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DefaultTrust {
    Ask,
    Always,
    Never,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct TrustData(BTreeMap<PathBuf, bool>);

#[derive(Debug, Clone)]
pub struct ProjectTrust {
    path: PathBuf,
    data: TrustData,
}

impl ProjectTrust {
    pub async fn load(agent_dir: &Path) -> Result<Self, std::io::Error> {
        let path = agent_dir.join("trust.json");
        let data = match tokio::fs::read_to_string(&path).await {
            Ok(text) => serde_json::from_str(&text).map_err(std::io::Error::other)?,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => TrustData::default(),
            Err(error) => return Err(error),
        };
        Ok(Self { path, data })
    }

    #[must_use]
    pub fn decision(&self, cwd: &Path) -> Option<bool> {
        cwd.ancestors()
            .find_map(|ancestor| self.data.0.get(ancestor).copied())
    }

    pub async fn set(&mut self, cwd: PathBuf, trusted: bool) -> Result<(), std::io::Error> {
        self.data.0.insert(cwd, trusted);
        if let Some(parent) = self.path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let text = serde_json::to_string_pretty(&self.data).map_err(std::io::Error::other)?;
        tokio::fs::write(&self.path, format!("{text}\n")).await
    }

    pub async fn has_trust_requiring_resources(cwd: &Path) -> bool {
        let pi = cwd.join(".pi");
        for name in [
            "settings.json",
            "extensions",
            "skills",
            "prompts",
            "themes",
            "packages.json",
        ] {
            if tokio::fs::metadata(pi.join(name)).await.is_ok() {
                return true;
            }
        }
        for ancestor in cwd.ancestors() {
            if tokio::fs::metadata(ancestor.join(".agents/skills"))
                .await
                .is_ok()
            {
                return true;
            }
        }
        false
    }

    pub async fn resolve_non_interactive(
        &self,
        cwd: &Path,
        override_value: Option<bool>,
        default: DefaultTrust,
    ) -> bool {
        if let Some(value) = override_value {
            return value;
        }
        if !Self::has_trust_requiring_resources(cwd).await {
            return true;
        }
        self.decision(cwd)
            .unwrap_or(matches!(default, DefaultTrust::Always))
    }
}
