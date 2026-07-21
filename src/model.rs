use std::collections::BTreeMap;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingLevel {
    #[default]
    Off,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

impl ThinkingLevel {
    pub const ALL: [Self; 7] = [
        Self::Off,
        Self::Minimal,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::Xhigh,
        Self::Max,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
            Self::Max => "max",
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelCost {
    #[serde(default)]
    pub input: f64,
    #[serde(default)]
    pub output: f64,
    #[serde(default)]
    pub cache_read: f64,
    #[serde(default)]
    pub cache_write: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Model {
    pub id: String,
    pub name: String,
    pub api: String,
    pub provider: String,
    pub base_url: String,
    #[serde(default)]
    pub reasoning: bool,
    #[serde(default)]
    pub input: Vec<String>,
    #[serde(default)]
    pub cost: ModelCost,
    pub context_window: u64,
    pub max_tokens: u64,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compat: Option<Value>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub thinking_level_map: BTreeMap<ThinkingLevel, Option<String>>,
}

impl Model {
    #[must_use]
    pub fn available_thinking_levels(&self) -> Vec<ThinkingLevel> {
        if !self.reasoning {
            return vec![ThinkingLevel::Off];
        }
        ThinkingLevel::ALL
            .into_iter()
            .filter(|level| {
                if self
                    .thinking_level_map
                    .get(level)
                    .is_some_and(Option::is_none)
                {
                    return false;
                }
                if matches!(level, ThinkingLevel::Xhigh | ThinkingLevel::Max) {
                    return self
                        .thinking_level_map
                        .get(level)
                        .is_some_and(Option::is_some);
                }
                true
            })
            .collect()
    }

    #[must_use]
    pub fn map_thinking_level(&self, requested: ThinkingLevel) -> Option<String> {
        if requested == ThinkingLevel::Off || !self.reasoning {
            return None;
        }
        match self.thinking_level_map.get(&requested) {
            Some(mapped) => mapped.clone(),
            None => Some(requested.as_str().to_owned()),
        }
    }
}

pub type ModelCatalog = BTreeMap<String, BTreeMap<String, Model>>;
static CATALOG: OnceLock<ModelCatalog> = OnceLock::new();

#[must_use]
pub fn model_catalog() -> &'static ModelCatalog {
    CATALOG.get_or_init(|| {
        serde_json::from_str(include_str!("../data/models.json"))
            .expect("generated model catalog must be valid JSON")
    })
}

#[must_use]
pub fn find_model(provider: &str, model: &str) -> Option<&'static Model> {
    model_catalog().get(provider)?.get(model)
}

pub fn all_models() -> impl Iterator<Item = &'static Model> {
    model_catalog().values().flat_map(|models| models.values())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};
    #[test]
    fn generated_catalog_has_unique_provider_model_pairs() {
        let count = all_models().count();
        assert_eq!(
            count,
            model_catalog().values().map(BTreeMap::len).sum::<usize>()
        );
        assert!(count > 30);
    }

    #[test]
    fn generated_catalog_matches_checked_in_provenance() {
        let metadata: Value =
            serde_json::from_str(include_str!("../data/models.meta.json")).unwrap();
        assert_eq!(
            metadata["modelCount"].as_u64(),
            Some(all_models().count() as u64)
        );
        let digest = format!(
            "{:x}",
            Sha256::digest(include_bytes!("../data/models.json"))
        );
        assert_eq!(metadata["sha256"].as_str(), Some(digest.as_str()));
        assert!(
            metadata["sourceCommit"]
                .as_str()
                .is_some_and(|commit| commit.len() >= 7)
        );
    }
}
