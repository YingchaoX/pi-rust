use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::model::{Model, ModelCatalog, ThinkingLevel, model_catalog};

#[derive(Clone)]
pub struct ModelRegistry {
    models: ModelCatalog,
    providers: BTreeMap<String, ProviderOverrides>,
}

#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ProviderOverrides {
    pub api_key: Option<String>,
    #[serde(default)]
    pub auth_header: bool,
    pub base_url: Option<String>,
    pub api: Option<String>,
    pub headers: Option<Value>,
    pub compat: Option<Value>,
    #[serde(default)]
    models: Vec<Value>,
    #[serde(default)]
    model_overrides: BTreeMap<String, Value>,
}

impl ModelRegistry {
    pub async fn load(agent_dir: &Path) -> Result<Self> {
        let path = agent_dir.join("models.json");
        let providers = match tokio::fs::read_to_string(&path).await {
            Ok(text) => {
                #[derive(Deserialize)]
                struct Config {
                    providers: BTreeMap<String, ProviderOverrides>,
                }
                serde_json::from_str::<Config>(&text)
                    .with_context(|| format!("parse {}", path.display()))?
                    .providers
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => BTreeMap::new(),
            Err(error) => return Err(error.into()),
        };
        let mut models = model_catalog().clone();
        for (provider, config) in &providers {
            let catalog = models.entry(provider.clone()).or_default();
            let mut defaults = json!({});
            for (key, value) in [
                (
                    "baseUrl",
                    config.base_url.as_ref().map(|value| json!(value)),
                ),
                ("api", config.api.as_ref().map(|value| json!(value))),
                ("headers", config.headers.clone()),
                ("compat", config.compat.clone()),
            ] {
                if let Some(value) = value {
                    defaults[key] = value;
                }
            }
            for (id, model) in catalog.iter_mut() {
                let mut effective = serde_json::to_value(&*model)?;
                merge(&mut effective, &defaults);
                if let Some(patch) = config.model_overrides.get(id) {
                    merge(&mut effective, patch);
                }
                effective["id"] = json!(id);
                effective["provider"] = json!(provider);
                *model = serde_json::from_value(effective)
                    .with_context(|| format!("models.json override {provider}/{id}"))?;
            }
            for model in &config.models {
                if model
                    .get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|kind| kind != "chat")
                {
                    continue;
                }
                let id = model["id"]
                    .as_str()
                    .context("models.json model requires an id")?;
                let mut effective = json!({
                    "name":id, "input":["text"], "contextWindow":128000, "maxTokens":16384
                });
                merge(&mut effective, &defaults);
                merge(&mut effective, model);
                effective["id"] = json!(id);
                effective["provider"] = json!(provider);
                let model = serde_json::from_value(effective)
                    .with_context(|| format!("models.json model {provider}/{id}"))?;
                catalog.insert(id.to_owned(), model);
            }
            for model in catalog.values() {
                validate_endpoint(&model.base_url)
                    .with_context(|| format!("models.json endpoint for {provider}/{}", model.id))?;
            }
        }
        Ok(Self { models, providers })
    }

    pub fn get(&self, provider: &str, id: &str) -> Option<&Model> {
        self.models.get(provider)?.get(id)
    }

    pub fn models(&self) -> impl Iterator<Item = &Model> {
        self.models.values().flat_map(|models| models.values())
    }

    pub(crate) fn overrides(&self, provider: &str) -> Option<&ProviderOverrides> {
        self.providers.get(provider)
    }

    pub fn select(
        &self,
        pattern: &str,
        provider: Option<&str>,
    ) -> Result<(&Model, Option<ThinkingLevel>)> {
        let (pattern, thinking) = pattern
            .rsplit_once(':')
            .and_then(|(model, suffix)| {
                ThinkingLevel::ALL
                    .into_iter()
                    .find(|level| level.as_str() == suffix)
                    .map(|level| (model, Some(level)))
            })
            .unwrap_or((pattern, None));
        let eligible = || {
            self.models()
                .filter(|model| provider.is_none_or(|name| name == model.provider))
        };
        for exact in [true, false] {
            let matches = eligible()
                .filter(|model| {
                    let qualified = format!("{}/{}", model.provider, model.id);
                    if exact {
                        model.id.eq_ignore_ascii_case(pattern)
                            || qualified.eq_ignore_ascii_case(pattern)
                    } else {
                        let pattern = pattern.to_ascii_lowercase();
                        matches_pattern(&model.id.to_ascii_lowercase(), &pattern)
                            || matches_pattern(&qualified.to_ascii_lowercase(), &pattern)
                    }
                })
                .collect::<Vec<_>>();
            match matches.as_slice() {
                [model] => return Ok((model, thinking)),
                [] => {}
                _ => bail!("Ambiguous model pattern {pattern:?}. Specify provider/model ID."),
            }
        }
        bail!("No model matches {pattern:?}")
    }
}

pub(crate) fn matches_pattern(value: &str, pattern: &str) -> bool {
    if !pattern.contains('*') {
        return value.contains(pattern);
    }
    let mut parts = pattern.split('*');
    let first = parts.next().unwrap_or_default();
    let Some(mut rest) = value.strip_prefix(first) else {
        return false;
    };
    let mut parts = parts.peekable();
    while let Some(part) = parts.next() {
        if parts.peek().is_none() {
            return rest.ends_with(part);
        }
        let Some((_, suffix)) = rest.split_once(part) else {
            return false;
        };
        rest = suffix;
    }
    true
}

pub fn validate_endpoint(endpoint: &str) -> Result<()> {
    let url = reqwest::Url::parse(endpoint)?;
    if !matches!(url.scheme(), "http" | "https")
        || url.host().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        bail!("expected an HTTP(S) base URL without credentials, query or fragment");
    }
    Ok(())
}

fn merge(target: &mut Value, override_value: &Value) {
    if let (Some(target), Some(source)) = (target.as_object_mut(), override_value.as_object()) {
        for (key, value) in source {
            merge(target.entry(key.clone()).or_insert(Value::Null), value);
        }
    } else {
        *target = override_value.clone();
    }
}

/// Pi config values accept environment variable names and literal strings.
pub(crate) fn config_value(value: &str) -> Option<String> {
    if value.starts_with('!') {
        return None;
    }
    if !value.is_empty()
        && value
            .bytes()
            .all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit() || byte == b'_')
    {
        std::env::var(value).ok()
    } else {
        Some(value.to_owned())
    }
}
