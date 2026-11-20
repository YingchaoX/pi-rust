use std::sync::Arc;

use crate::model::{Model, find_model};
use crate::model_registry::{ProviderOverrides, config_value, validate_endpoint};

use super::{
    AnthropicProvider, ChatCompletionsProvider, GoogleProvider, OpenAiProvider, PiMessagesProvider,
    Provider,
};

pub(crate) const OPENAI_COMPATIBLE: &str = "openai-compatible";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderProtocol {
    AnthropicMessages,
    OpenAiCompletions,
    OpenAiResponses,
    GoogleGenerativeAi,
    GoogleVertex,
    MistralConversations,
    AzureOpenAiResponses,
    BedrockConverseStream,
    OpenAiCodexResponses,
    PiMessages,
}

#[derive(Debug, Clone, Copy)]
pub struct ProviderInfo {
    pub id: &'static str,
    pub name: &'static str,
    pub env_vars: &'static [&'static str],
    pub default_model: &'static str,
    pub default_base_url: &'static str,
    pub protocol: ProviderProtocol,
}

#[derive(Debug, thiserror::Error)]
pub enum ProviderConfigError {
    #[error("unknown provider: {0}")]
    Unknown(String),
    #[error("provider {provider} uses API {api}, which is not implemented for custom endpoints")]
    UnsupportedApi { provider: String, api: String },
    #[error("{provider} requires one of: {variables}")]
    MissingCredential { provider: String, variables: String },
    #[error("{provider} requires configuration variable {variable}")]
    MissingConfiguration { provider: String, variable: String },
    #[error("{provider} requires {option}")]
    MissingOption {
        provider: String,
        option: &'static str,
    },
    #[error("{provider} requires an HTTP or HTTPS base URL without a query or fragment")]
    InvalidBaseUrl { provider: String },
    #[error("provider {provider} uses {protocol:?}, which is not implemented yet")]
    UnsupportedProtocol {
        provider: String,
        protocol: ProviderProtocol,
    },
}

const PROVIDERS: &[ProviderInfo] = &[
    info(
        "amazon-bedrock",
        "Amazon Bedrock",
        &[],
        "amazon.nova-2-lite-v1:0",
        "",
        ProviderProtocol::BedrockConverseStream,
    ),
    info(
        "ant-ling",
        "Ant Ling",
        &["ANT_LING_API_KEY"],
        "Ling-2.6-flash",
        "https://api.ant-ling.com/v1",
        ProviderProtocol::OpenAiCompletions,
    ),
    info(
        "anthropic",
        "Anthropic",
        &["ANTHROPIC_OAUTH_TOKEN", "ANTHROPIC_API_KEY"],
        "claude-opus-4-8",
        "https://api.anthropic.com/v1",
        ProviderProtocol::AnthropicMessages,
    ),
    info(
        "azure-openai-responses",
        "Azure OpenAI",
        &["AZURE_OPENAI_API_KEY"],
        "gpt-5.4",
        "",
        ProviderProtocol::AzureOpenAiResponses,
    ),
    info(
        "cerebras",
        "Cerebras",
        &["CEREBRAS_API_KEY"],
        "gpt-oss-120b",
        "https://api.cerebras.ai/v1",
        ProviderProtocol::OpenAiCompletions,
    ),
    info(
        "cloudflare-ai-gateway",
        "Cloudflare AI Gateway",
        &["CLOUDFLARE_API_KEY"],
        "workers-ai/@cf/zai-org/glm-5.2",
        "",
        ProviderProtocol::OpenAiCompletions,
    ),
    info(
        "cloudflare-workers-ai",
        "Cloudflare Workers AI",
        &["CLOUDFLARE_API_KEY"],
        "@cf/zai-org/glm-5.2",
        "",
        ProviderProtocol::OpenAiCompletions,
    ),
    info(
        "deepseek",
        "DeepSeek",
        &["DEEPSEEK_API_KEY"],
        "deepseek-v4-flash",
        "https://api.deepseek.com",
        ProviderProtocol::OpenAiCompletions,
    ),
    info(
        "fireworks",
        "Fireworks",
        &["FIREWORKS_API_KEY"],
        "accounts/fireworks/models/kimi-k2p7-code",
        "https://api.fireworks.ai/inference/v1",
        ProviderProtocol::AnthropicMessages,
    ),
    info(
        "github-copilot",
        "GitHub Copilot",
        &["COPILOT_GITHUB_TOKEN"],
        "gpt-5.4",
        "https://api.individual.githubcopilot.com",
        ProviderProtocol::OpenAiResponses,
    ),
    info(
        "google",
        "Google",
        &["GEMINI_API_KEY"],
        "gemini-3.5-flash",
        "https://generativelanguage.googleapis.com/v1beta",
        ProviderProtocol::GoogleGenerativeAi,
    ),
    info(
        "google-vertex",
        "Google Vertex AI",
        &["GOOGLE_CLOUD_API_KEY"],
        "gemini-3.1-pro-preview",
        "",
        ProviderProtocol::GoogleVertex,
    ),
    info(
        "groq",
        "Groq",
        &["GROQ_API_KEY"],
        "openai/gpt-oss-120b",
        "https://api.groq.com/openai/v1",
        ProviderProtocol::OpenAiCompletions,
    ),
    info(
        "huggingface",
        "Hugging Face",
        &["HF_TOKEN"],
        "Qwen/Qwen3-Coder-Next",
        "https://router.huggingface.co/v1",
        ProviderProtocol::OpenAiCompletions,
    ),
    info(
        "kimi-coding",
        "Kimi For Coding",
        &["KIMI_API_KEY"],
        "k3",
        "https://api.kimi.com/coding/v1",
        ProviderProtocol::AnthropicMessages,
    ),
    info(
        "minimax",
        "MiniMax",
        &["MINIMAX_API_KEY"],
        "MiniMax-M2.7",
        "https://api.minimax.io/anthropic/v1",
        ProviderProtocol::AnthropicMessages,
    ),
    info(
        "minimax-cn",
        "MiniMax CN",
        &["MINIMAX_CN_API_KEY"],
        "MiniMax-M2.7",
        "https://api.minimaxi.com/anthropic/v1",
        ProviderProtocol::AnthropicMessages,
    ),
    info(
        "mistral",
        "Mistral",
        &["MISTRAL_API_KEY"],
        "devstral-latest",
        "https://api.mistral.ai",
        ProviderProtocol::MistralConversations,
    ),
    info(
        "moonshotai",
        "Moonshot AI",
        &["MOONSHOT_API_KEY"],
        "kimi-k2.6",
        "https://api.moonshot.ai/v1",
        ProviderProtocol::OpenAiCompletions,
    ),
    info(
        "moonshotai-cn",
        "Moonshot AI CN",
        &["MOONSHOT_API_KEY"],
        "kimi-k2.6",
        "https://api.moonshot.cn/v1",
        ProviderProtocol::OpenAiCompletions,
    ),
    info(
        "nvidia",
        "NVIDIA",
        &["NVIDIA_API_KEY"],
        "moonshotai/kimi-k2.6",
        "https://integrate.api.nvidia.com/v1",
        ProviderProtocol::OpenAiCompletions,
    ),
    info(
        "openai",
        "OpenAI",
        &["OPENAI_API_KEY"],
        "gpt-5.5",
        "https://api.openai.com/v1",
        ProviderProtocol::OpenAiResponses,
    ),
    info(
        "openai-codex",
        "OpenAI Codex",
        &["OPENAI_CODEX_ACCESS_TOKEN"],
        "gpt-5.4",
        "https://chatgpt.com/backend-api",
        ProviderProtocol::OpenAiCodexResponses,
    ),
    info(
        OPENAI_COMPATIBLE,
        "OpenAI-compatible Chat Completions",
        &["OPENAI_COMPATIBLE_API_KEY"],
        "",
        "",
        ProviderProtocol::OpenAiCompletions,
    ),
    info(
        "opencode",
        "OpenCode Zen",
        &["OPENCODE_API_KEY"],
        "big-pickle",
        "https://opencode.ai/zen/v1",
        ProviderProtocol::OpenAiCompletions,
    ),
    info(
        "opencode-go",
        "OpenCode Zen Go",
        &["OPENCODE_API_KEY"],
        "kimi-k2.7-code",
        "https://opencode.ai/zen/go/v1",
        ProviderProtocol::OpenAiCompletions,
    ),
    info(
        "openrouter",
        "OpenRouter",
        &["OPENROUTER_API_KEY"],
        "openrouter/auto",
        "https://openrouter.ai/api/v1",
        ProviderProtocol::OpenAiCompletions,
    ),
    info(
        "qwen-token-plan",
        "Qwen Token Plan",
        &["QWEN_TOKEN_PLAN_API_KEY"],
        "qwen3.7-plus",
        "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1",
        ProviderProtocol::OpenAiCompletions,
    ),
    info(
        "qwen-token-plan-cn",
        "Qwen Token Plan CN",
        &["QWEN_TOKEN_PLAN_CN_API_KEY"],
        "qwen3.7-plus",
        "https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
        ProviderProtocol::OpenAiCompletions,
    ),
    info(
        "radius",
        "Radius",
        &["RADIUS_API_KEY"],
        "auto",
        "https://radius.pi.dev/v1",
        ProviderProtocol::PiMessages,
    ),
    info(
        "together",
        "Together",
        &["TOGETHER_API_KEY"],
        "moonshotai/Kimi-K2.6",
        "https://api.together.ai/v1",
        ProviderProtocol::OpenAiCompletions,
    ),
    info(
        "vercel-ai-gateway",
        "Vercel AI Gateway",
        &["AI_GATEWAY_API_KEY"],
        "anthropic/claude-sonnet-4.6",
        "https://ai-gateway.vercel.sh/v1",
        ProviderProtocol::AnthropicMessages,
    ),
    info(
        "xai",
        "xAI",
        &["XAI_API_KEY"],
        "grok-4.3",
        "https://api.x.ai/v1",
        ProviderProtocol::OpenAiCompletions,
    ),
    info(
        "xiaomi",
        "Xiaomi",
        &["XIAOMI_API_KEY"],
        "mimo-v2.5-pro",
        "https://api.xiaomimimo.com/v1",
        ProviderProtocol::OpenAiCompletions,
    ),
    info(
        "xiaomi-token-plan-ams",
        "Xiaomi Token Plan AMS",
        &["XIAOMI_TOKEN_PLAN_AMS_API_KEY"],
        "mimo-v2-pro",
        "https://token-plan-ams.xiaomimimo.com/v1",
        ProviderProtocol::OpenAiCompletions,
    ),
    info(
        "xiaomi-token-plan-cn",
        "Xiaomi Token Plan CN",
        &["XIAOMI_TOKEN_PLAN_CN_API_KEY"],
        "mimo-v2-pro",
        "https://token-plan-cn.xiaomimimo.com/v1",
        ProviderProtocol::OpenAiCompletions,
    ),
    info(
        "xiaomi-token-plan-sgp",
        "Xiaomi Token Plan SGP",
        &["XIAOMI_TOKEN_PLAN_SGP_API_KEY"],
        "mimo-v2-pro",
        "https://token-plan-sgp.xiaomimimo.com/v1",
        ProviderProtocol::OpenAiCompletions,
    ),
    info(
        "zai",
        "Z.AI",
        &["ZAI_API_KEY"],
        "glm-5.1",
        "https://api.z.ai/api/coding/paas/v4",
        ProviderProtocol::OpenAiCompletions,
    ),
    info(
        "zai-coding-cn",
        "Z.AI Coding CN",
        &["ZAI_CODING_CN_API_KEY"],
        "glm-5.1",
        "https://open.bigmodel.cn/api/coding/paas/v4",
        ProviderProtocol::OpenAiCompletions,
    ),
];

const fn info(
    id: &'static str,
    name: &'static str,
    env_vars: &'static [&'static str],
    default_model: &'static str,
    default_base_url: &'static str,
    protocol: ProviderProtocol,
) -> ProviderInfo {
    ProviderInfo {
        id,
        name,
        env_vars,
        default_model,
        default_base_url,
        protocol,
    }
}

#[must_use]
pub const fn provider_catalog() -> &'static [ProviderInfo] {
    PROVIDERS
}

#[must_use]
pub fn provider_info(id: &str) -> Option<&'static ProviderInfo> {
    PROVIDERS.iter().find(|provider| provider.id == id)
}

#[must_use]
pub fn detect_provider() -> Option<&'static ProviderInfo> {
    let keyed = PROVIDERS.iter().find(|provider| {
        provider.id != OPENAI_COMPATIBLE
            && provider
                .env_vars
                .iter()
                .any(|name| std::env::var_os(name).is_some())
    });
    keyed
        .or_else(|| {
            codex_auth_path()
                .is_some_and(|path| path.is_file())
                .then(|| provider_info("openai-codex"))
                .flatten()
        })
        .or_else(|| {
            [
                "AWS_BEARER_TOKEN_BEDROCK",
                "AWS_PROFILE",
                "AWS_ACCESS_KEY_ID",
                "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
                "AWS_CONTAINER_CREDENTIALS_FULL_URI",
                "AWS_WEB_IDENTITY_TOKEN_FILE",
            ]
            .iter()
            .any(|name| std::env::var_os(name).is_some())
            .then(|| provider_info("amazon-bedrock"))
            .flatten()
        })
}

pub(crate) fn create_configured_provider(
    model: &Model,
    config: &ProviderOverrides,
    endpoint: &str,
) -> Result<Arc<dyn Provider>, ProviderConfigError> {
    let provider = model.provider.as_str();
    let built_in = provider_info(provider);
    if config.api_key.is_none()
        && config.api.is_none()
        && !config.auth_header
        && built_in.is_some()
        && find_model(provider, &model.id).is_some_and(|original| original.api == model.api)
    {
        return create_provider(provider, Some(&model.id), Some(endpoint));
    }
    validate_endpoint(endpoint).map_err(|_| ProviderConfigError::InvalidBaseUrl {
        provider: provider.into(),
    })?;
    let key = match config.api_key.as_deref() {
        Some(value) => {
            config_value(value).ok_or_else(|| ProviderConfigError::MissingCredential {
                provider: provider.into(),
                variables: "apiKey in models.json".into(),
            })?
        }
        None => built_in
            .and_then(|info| {
                info.env_vars
                    .iter()
                    .find_map(|name| std::env::var(name).ok())
            })
            .unwrap_or_default(),
    };
    match model.api.as_str() {
        "openai-completions" => Ok(Arc::new(
            ChatCompletionsProvider::compatible(provider, key, endpoint, &model.id)
                .with_context_window(model.context_window)
                .with_thinking_compat(
                    "none",
                    model
                        .compat
                        .as_ref()
                        .and_then(|compat| compat["supportsReasoningEffort"].as_bool())
                        .unwrap_or(model.reasoning),
                    model
                        .compat
                        .as_ref()
                        .and_then(|compat| compat["requiresReasoningContent"].as_bool())
                        .unwrap_or(false),
                ),
        )),
        "openai-responses" => Ok(Arc::new(
            OpenAiProvider::new(key, &model.id)
                .with_provider_name(provider)
                .with_base_url(endpoint)
                .with_context_window(model.context_window),
        )),
        "anthropic-messages" => {
            let api = AnthropicProvider::new(key, &model.id)
                .with_provider_name(provider)
                .with_base_url(endpoint);
            Ok(Arc::new(if config.auth_header {
                api.with_auth_header("authorization", "Bearer ")
            } else {
                api
            }))
        }
        _ => Err(ProviderConfigError::UnsupportedApi {
            provider: provider.into(),
            api: model.api.clone(),
        }),
    }
}

pub fn create_provider(
    provider_id: &str,
    model: Option<&str>,
    base_url: Option<&str>,
) -> Result<Arc<dyn Provider>, ProviderConfigError> {
    let info = provider_info(provider_id)
        .ok_or_else(|| ProviderConfigError::Unknown(provider_id.to_owned()))?;
    if provider_id == OPENAI_COMPATIBLE {
        let model = model.filter(|id| !id.trim().is_empty()).ok_or_else(|| {
            ProviderConfigError::MissingOption {
                provider: provider_id.into(),
                option: "--model",
            }
        })?;
        let base_url = base_url
            .filter(|url| !url.trim().is_empty())
            .ok_or_else(|| ProviderConfigError::MissingOption {
                provider: provider_id.into(),
                option: "--base-url or defaultBaseUrl in settings.json",
            })?;
        if !reqwest::Url::parse(base_url).is_ok_and(|url| {
            matches!(url.scheme(), "http" | "https")
                && url.host().is_some()
                && url.query().is_none()
                && url.fragment().is_none()
        }) {
            return Err(ProviderConfigError::InvalidBaseUrl {
                provider: provider_id.into(),
            });
        }
        let api_key = std::env::var(info.env_vars[0]).unwrap_or_default();
        return Ok(Arc::new(ChatCompletionsProvider::compatible(
            provider_id,
            api_key,
            base_url,
            model,
        )));
    }
    let protocol = protocol_for_model(provider_id, model.unwrap_or(info.default_model));
    if protocol == ProviderProtocol::BedrockConverseStream {
        #[cfg(feature = "bedrock")]
        return Ok(Arc::new(super::BedrockProvider::new(
            model.unwrap_or(info.default_model),
        )));
        #[cfg(not(feature = "bedrock"))]
        return Err(ProviderConfigError::UnsupportedProtocol {
            provider: provider_id.into(),
            protocol,
        });
    }
    let codex_auth = (protocol == ProviderProtocol::OpenAiCodexResponses)
        .then(resolve_codex_auth)
        .transpose()?;
    let (credential_name, api_key) = if let Some((token, _)) = &codex_auth {
        ("OPENAI_CODEX_ACCESS_TOKEN", token.clone())
    } else {
        info.env_vars
            .iter()
            .find_map(|name| std::env::var(name).ok().map(|value| (*name, value)))
            .ok_or_else(|| ProviderConfigError::MissingCredential {
                provider: provider_id.to_owned(),
                variables: info.env_vars.join(", "),
            })?
    };
    let model = model.unwrap_or(info.default_model);
    let (base_url, auth_header, auth_prefix) =
        resolve_endpoint_and_auth(info, protocol, base_url, credential_name)?;

    match protocol {
        ProviderProtocol::OpenAiCompletions if provider_id == "deepseek" => Ok(Arc::new(
            ChatCompletionsProvider::new(api_key, model)
                .with_base_url(&base_url)
                .with_auth_header(auth_header, auth_prefix),
        )),
        ProviderProtocol::OpenAiCompletions if !base_url.is_empty() => Ok(Arc::new(
            ChatCompletionsProvider::compatible(provider_id, api_key, &base_url, model)
                .with_auth_header(auth_header, auth_prefix)
                .with_thinking_compat(
                    chat_thinking_compat(provider_id, model).0,
                    chat_thinking_compat(provider_id, model).1,
                    chat_thinking_compat(provider_id, model).2,
                ),
        )),
        ProviderProtocol::AnthropicMessages if !base_url.is_empty() => Ok(Arc::new(
            AnthropicProvider::new(api_key, model)
                .with_provider_name(provider_id)
                .with_base_url(&base_url)
                .with_auth_header(auth_header, auth_prefix),
        )),
        ProviderProtocol::OpenAiResponses if !base_url.is_empty() => Ok(Arc::new(
            OpenAiProvider::new(api_key, model)
                .with_provider_name(provider_id)
                .with_base_url(&base_url)
                .with_auth_header(auth_header, auth_prefix),
        )),
        ProviderProtocol::OpenAiCodexResponses if !base_url.is_empty() => {
            let (_, account_id) = codex_auth.expect("Codex auth was resolved above");
            Ok(Arc::new(
                OpenAiProvider::new(api_key, model)
                    .with_provider_name(provider_id)
                    .with_base_url(&base_url)
                    .with_endpoint("codex/responses")
                    .with_codex_compat()
                    .with_auth_header(auth_header, auth_prefix)
                    .with_header("chatgpt-account-id", account_id)
                    .with_header("originator", "pi")
                    .with_header("openai-beta", "responses=experimental")
                    .with_header(
                        "user-agent",
                        format!("pi-rust/{}", env!("CARGO_PKG_VERSION")),
                    ),
            ))
        }
        ProviderProtocol::AzureOpenAiResponses if !base_url.is_empty() => {
            let deployment = azure_deployment_for_model(model);
            let api_version =
                std::env::var("AZURE_OPENAI_API_VERSION").unwrap_or_else(|_| "v1".into());
            Ok(Arc::new(
                OpenAiProvider::new(api_key, model)
                    .with_provider_name(provider_id)
                    .with_base_url(&base_url)
                    .with_endpoint(format!("responses?api-version={api_version}"))
                    .with_request_model(deployment)
                    .with_auth_header(auth_header, auth_prefix),
            ))
        }
        ProviderProtocol::GoogleGenerativeAi if !base_url.is_empty() => Ok(Arc::new(
            GoogleProvider::new(api_key, model)
                .with_provider_name(provider_id)
                .with_base_url(&base_url)
                .with_auth_header(auth_header, auth_prefix),
        )),
        ProviderProtocol::GoogleVertex if !base_url.is_empty() => Ok(Arc::new(
            GoogleProvider::new(api_key, model)
                .with_provider_name(provider_id)
                .with_base_url(&base_url)
                .with_auth_header(auth_header, auth_prefix),
        )),
        ProviderProtocol::MistralConversations if !base_url.is_empty() => Ok(Arc::new(
            ChatCompletionsProvider::compatible(
                provider_id,
                api_key,
                format!("{base_url}/v1"),
                model,
            )
            .with_auth_header(auth_header, auth_prefix)
            .with_mistral_tool_ids(),
        )),
        ProviderProtocol::PiMessages if !base_url.is_empty() => Ok(Arc::new(
            PiMessagesProvider::new(provider_id, api_key, &base_url, model),
        )),
        protocol => Err(ProviderConfigError::UnsupportedProtocol {
            provider: provider_id.to_owned(),
            protocol,
        }),
    }
}

fn resolve_codex_auth() -> Result<(String, String), ProviderConfigError> {
    if let Ok(token) = std::env::var("OPENAI_CODEX_ACCESS_TOKEN") {
        let account_id = std::env::var("OPENAI_CODEX_ACCOUNT_ID").map_err(|_| {
            ProviderConfigError::MissingConfiguration {
                provider: "openai-codex".into(),
                variable: "OPENAI_CODEX_ACCOUNT_ID".into(),
            }
        })?;
        return Ok((token, account_id));
    }

    let auth_path = codex_auth_path();
    let Some(auth_path) = auth_path else {
        return Err(ProviderConfigError::MissingCredential {
            provider: "openai-codex".into(),
            variables: "OPENAI_CODEX_ACCESS_TOKEN or ~/.pi/agent/auth.json".into(),
        });
    };
    let auth: serde_json::Value = std::fs::read_to_string(&auth_path)
        .ok()
        .and_then(|contents| serde_json::from_str(&contents).ok())
        .ok_or_else(|| ProviderConfigError::MissingCredential {
            provider: "openai-codex".into(),
            variables: "OPENAI_CODEX_ACCESS_TOKEN or ~/.pi/agent/auth.json".into(),
        })?;
    let credential = &auth["openai-codex"];
    let access = credential["access"].as_str();
    let account_id = credential["accountId"].as_str();
    match (access, account_id) {
        (Some(access), Some(account_id)) => Ok((access.to_owned(), account_id.to_owned())),
        _ => Err(ProviderConfigError::MissingCredential {
            provider: "openai-codex".into(),
            variables: "valid openai-codex entry in ~/.pi/agent/auth.json".into(),
        }),
    }
}

fn codex_auth_path() -> Option<std::path::PathBuf> {
    std::env::var_os("PI_CODING_AGENT_DIR")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .map(std::path::PathBuf::from)
                .map(|home| home.join(".pi/agent"))
        })
        .map(|directory| directory.join("auth.json"))
}

fn chat_thinking_compat(provider: &str, model: &str) -> (&'static str, bool, bool) {
    if provider.starts_with("xiaomi") {
        return ("deepseek", true, true);
    }
    if model.contains("deepseek-v4") {
        let native_effort = matches!(provider, "openrouter" | "opencode");
        return ("deepseek", native_effort, true);
    }
    if matches!(provider, "moonshotai" | "moonshotai-cn")
        && (model.contains("thinking")
            || model.contains("k2.5")
            || model.contains("k2.6")
            || model.contains("k2.7")
            || model.contains("k3"))
    {
        return ("deepseek", false, model.contains("k3"));
    }
    if provider.starts_with("qwen-token-plan") {
        return ("qwen", false, false);
    }
    if provider.starts_with("zai") {
        return ("zai", model == "glm-5.2", false);
    }
    ("none", false, false)
}

fn required_env(provider: &str, name: &str) -> Result<String, ProviderConfigError> {
    std::env::var(name).map_err(|_| ProviderConfigError::MissingConfiguration {
        provider: provider.to_owned(),
        variable: name.to_owned(),
    })
}

fn azure_deployment_for_model(model: &str) -> String {
    if let Ok(entries) = std::env::var("AZURE_OPENAI_DEPLOYMENT_NAME_MAP") {
        for entry in entries.split(',') {
            if let Some((id, deployment)) = entry.trim().split_once('=')
                && id.trim() == model
            {
                return deployment.trim().to_owned();
            }
        }
    }
    std::env::var("AZURE_OPENAI_DEPLOYMENT_NAME").unwrap_or_else(|_| model.to_owned())
}

fn resolve_endpoint_and_auth(
    info: &ProviderInfo,
    protocol: ProviderProtocol,
    override_base_url: Option<&str>,
    credential_name: &str,
) -> Result<(String, &'static str, &'static str), ProviderConfigError> {
    if info.id == "azure-openai-responses" {
        let configured = override_base_url
            .map(str::to_owned)
            .or_else(|| std::env::var("AZURE_OPENAI_BASE_URL").ok())
            .or_else(|| {
                std::env::var("AZURE_OPENAI_RESOURCE_NAME")
                    .ok()
                    .map(|resource| format!("https://{resource}.openai.azure.com"))
            })
            .ok_or_else(|| ProviderConfigError::MissingConfiguration {
                provider: info.id.to_owned(),
                variable: "AZURE_OPENAI_BASE_URL or AZURE_OPENAI_RESOURCE_NAME".into(),
            })?;
        let base = configured.trim_end_matches('/');
        let normalized = if base.ends_with("/openai/v1") {
            base.to_owned()
        } else {
            format!("{base}/openai/v1")
        };
        return Ok((normalized, "api-key", ""));
    }
    if info.id == "google-vertex" {
        if let Some(base_url) = override_base_url {
            return Ok((base_url.to_owned(), "x-goog-api-key", ""));
        }
        let project = std::env::var("GOOGLE_CLOUD_PROJECT")
            .or_else(|_| std::env::var("GCLOUD_PROJECT"))
            .map_err(|_| ProviderConfigError::MissingConfiguration {
                provider: info.id.to_owned(),
                variable: "GOOGLE_CLOUD_PROJECT or GCLOUD_PROJECT".into(),
            })?;
        let location = required_env(info.id, "GOOGLE_CLOUD_LOCATION")?;
        return Ok((
            format!(
                "https://{location}-aiplatform.googleapis.com/v1/projects/{project}/locations/{location}/publishers/google"
            ),
            "x-goog-api-key",
            "",
        ));
    }
    if let Some(base_url) = override_base_url {
        return Ok(default_auth(protocol, credential_name, base_url.to_owned()));
    }
    match info.id {
        "github-copilot" => Ok((
            if protocol == ProviderProtocol::AnthropicMessages {
                format!("{}/v1", info.default_base_url)
            } else {
                info.default_base_url.to_owned()
            },
            "authorization",
            "Bearer ",
        )),
        "cloudflare-workers-ai" => {
            let account = required_env(info.id, "CLOUDFLARE_ACCOUNT_ID")?;
            Ok((
                format!("https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1"),
                "authorization",
                "Bearer ",
            ))
        }
        "cloudflare-ai-gateway" => {
            let account = required_env(info.id, "CLOUDFLARE_ACCOUNT_ID")?;
            let gateway = required_env(info.id, "CLOUDFLARE_GATEWAY_ID")?;
            let upstream = match protocol {
                ProviderProtocol::AnthropicMessages => "anthropic",
                ProviderProtocol::OpenAiResponses => "openai",
                _ => "compat",
            };
            Ok((
                format!("https://gateway.ai.cloudflare.com/v1/{account}/{gateway}/{upstream}"),
                "cf-aig-authorization",
                "Bearer ",
            ))
        }
        _ => Ok(default_auth(
            protocol,
            credential_name,
            info.default_base_url.to_owned(),
        )),
    }
}

fn default_auth(
    protocol: ProviderProtocol,
    credential_name: &str,
    base_url: String,
) -> (String, &'static str, &'static str) {
    match protocol {
        ProviderProtocol::AnthropicMessages if credential_name == "ANTHROPIC_OAUTH_TOKEN" => {
            (base_url, "authorization", "Bearer ")
        }
        ProviderProtocol::AnthropicMessages => (base_url, "x-api-key", ""),
        ProviderProtocol::GoogleGenerativeAi | ProviderProtocol::GoogleVertex => {
            (base_url, "x-goog-api-key", "")
        }
        _ => (base_url, "authorization", "Bearer "),
    }
}

fn protocol_for_model(provider: &str, model: &str) -> ProviderProtocol {
    if let Some(model) = find_model(provider, model) {
        return match model.api.as_str() {
            "anthropic-messages" => ProviderProtocol::AnthropicMessages,
            "openai-completions" => ProviderProtocol::OpenAiCompletions,
            "openai-responses" => ProviderProtocol::OpenAiResponses,
            "openai-codex-responses" => ProviderProtocol::OpenAiCodexResponses,
            "azure-openai-responses" => ProviderProtocol::AzureOpenAiResponses,
            "google-generative-ai" => ProviderProtocol::GoogleGenerativeAi,
            "google-vertex" => ProviderProtocol::GoogleVertex,
            "mistral-conversations" => ProviderProtocol::MistralConversations,
            "bedrock-converse-stream" => ProviderProtocol::BedrockConverseStream,
            "pi-messages" => ProviderProtocol::PiMessages,
            _ => provider_info(provider)
                .map_or(ProviderProtocol::OpenAiCompletions, |info| info.protocol),
        };
    }
    match provider {
        "fireworks" if model.contains("glm-5p2") => ProviderProtocol::OpenAiCompletions,
        "fireworks" => ProviderProtocol::AnthropicMessages,
        "cloudflare-ai-gateway" if model.starts_with("workers-ai/") => {
            ProviderProtocol::OpenAiCompletions
        }
        "cloudflare-ai-gateway" if model.starts_with("gpt-") || model.starts_with('o') => {
            ProviderProtocol::OpenAiResponses
        }
        "cloudflare-ai-gateway" => ProviderProtocol::AnthropicMessages,
        "github-copilot" if model.starts_with("claude-") && !model.starts_with("claude-fable-") => {
            ProviderProtocol::AnthropicMessages
        }
        "github-copilot"
            if model.starts_with("gpt-5")
                || model.starts_with("oswe")
                || model.starts_with("mai-") =>
        {
            ProviderProtocol::OpenAiResponses
        }
        "github-copilot" => ProviderProtocol::OpenAiCompletions,
        "opencode"
            if model.starts_with("claude-") || matches!(model, "qwen3.5-plus" | "qwen3.6-plus") =>
        {
            ProviderProtocol::AnthropicMessages
        }
        "opencode" if model.starts_with("gemini-") => ProviderProtocol::GoogleGenerativeAi,
        "opencode" if model.starts_with("gpt-") || model == "grok-4.5" => {
            ProviderProtocol::OpenAiResponses
        }
        "opencode" => ProviderProtocol::OpenAiCompletions,
        "opencode-go" if matches!(model, "minimax-m3" | "qwen3.7-max" | "qwen3.7-plus") => {
            ProviderProtocol::AnthropicMessages
        }
        "opencode-go" if model == "grok-4.5" => ProviderProtocol::OpenAiResponses,
        "opencode-go" => ProviderProtocol::OpenAiCompletions,
        "xai" if model == "grok-4.5" => ProviderProtocol::OpenAiResponses,
        _ => provider_info(provider)
            .map_or(ProviderProtocol::OpenAiCompletions, |info| info.protocol),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_matches_pi_provider_count_and_has_unique_ids() {
        assert_eq!(
            provider_catalog()
                .iter()
                .filter(|provider| provider.id != OPENAI_COMPATIBLE)
                .count(),
            38
        );
        let mut ids = provider_catalog()
            .iter()
            .map(|provider| provider.id)
            .collect::<Vec<_>>();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), provider_catalog().len());
    }

    #[test]
    fn mixed_providers_route_models_to_their_native_protocol() {
        assert_eq!(
            protocol_for_model("opencode", "claude-opus-4-8"),
            ProviderProtocol::AnthropicMessages
        );
        assert_eq!(
            protocol_for_model("opencode", "gemini-3.5-flash"),
            ProviderProtocol::GoogleGenerativeAi
        );
        assert_eq!(
            protocol_for_model("opencode", "gpt-5.5"),
            ProviderProtocol::OpenAiResponses
        );
    }
}
