//! A headless Rust implementation of the core Pi agent-harness semantics.

pub mod agent;
pub mod auth;
pub mod context;
pub mod model;
pub mod model_registry;
pub mod permission;
pub mod prompt;
pub mod protocol;
pub mod provider;
pub mod rpc;
pub mod runtime;
pub mod session;
pub mod settings;
pub mod tools;

pub use agent::{Harness, HarnessConfig, RunError};
pub use model::{Model, ModelCatalog, ThinkingLevel, all_models, find_model, model_catalog};
pub use permission::{AllowAllPolicy, ProjectTrust, ToolPolicy};
pub use protocol::{AgentEvent, Message, StopReason};
pub use provider::{AnthropicProvider, FakeProvider, OpenAiProvider, Provider};
pub use runtime::{AgentSessionRuntime, RuntimeConfig, RuntimeError, RuntimeSnapshot};
pub use session::{JsonlSession, MemorySession, SessionStore};
