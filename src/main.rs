use std::io::{IsTerminal as _, Write as _};
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::{Parser, ValueEnum};
use tokio::io::AsyncReadExt;

mod terminal;

use pi_rust::AgentEvent;
use pi_rust::model::ThinkingLevel;
use pi_rust::model_registry::{ModelRegistry, validate_endpoint};
use pi_rust::permission::{DefaultTrust, ProjectTrust};
use pi_rust::prompt::{build_system_prompt, load_context_files};
use pi_rust::protocol::ProviderEvent;
use pi_rust::provider::{detect_provider, provider_catalog};
use pi_rust::runtime::{AgentSessionRuntime, RuntimeConfig, default_session_path};
use pi_rust::session::{JsonlSession, SessionError, SessionStore, resolve_session, saved_sessions};
use pi_rust::settings::Settings;
use pi_rust::tools::ToolRegistry;

#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
enum Mode {
    Text,
    Json,
    Rpc,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum LegacyFormat {
    Text,
    Jsonl,
}

#[derive(Debug, Parser)]
#[command(name = "pi-rust", version, about = "Pi-compatible Rust coding agent")]
struct Args {
    /// Prompt. Omit it for interactive text mode, or pass '-' to read stdin.
    prompt: Option<String>,
    #[arg(long)]
    provider: Option<String>,
    #[arg(long)]
    list_providers: bool,
    #[arg(long, value_name = "PROVIDER")]
    login: Option<String>,
    #[arg(long, num_args = 0..=1, default_missing_value = "")]
    list_models: Option<String>,
    #[arg(long, env = "PI_MODEL")]
    model: Option<String>,
    #[arg(long)]
    base_url: Option<String>,
    #[arg(long, default_value = ".")]
    cwd: PathBuf,
    #[arg(long, value_enum, default_value = "text")]
    mode: Mode,
    /// Backwards-compatible alias for the old output selector.
    #[arg(long, value_enum)]
    format: Option<LegacyFormat>,
    #[arg(long, conflicts_with_all = ["resume", "continue_session", "fork", "ephemeral"])]
    session: Option<PathBuf>,
    #[arg(short = 'c', long = "continue", conflicts_with_all = ["resume", "fork", "ephemeral"])]
    continue_session: bool,
    #[arg(short, long, conflicts_with_all = ["fork", "ephemeral"])]
    resume: bool,
    #[arg(long, conflicts_with = "ephemeral")]
    fork: Option<PathBuf>,
    #[arg(long)]
    thinking: Option<String>,
    #[arg(long)]
    ephemeral: bool,
    #[arg(long)]
    max_turns: Option<usize>,
    #[arg(long, env = "PI_CODING_AGENT_DIR")]
    agent_dir: Option<PathBuf>,
    #[arg(long, conflicts_with = "no_approve")]
    approve: bool,
    #[arg(long, conflicts_with = "approve")]
    no_approve: bool,
    #[arg(long)]
    no_context_files: bool,
    #[arg(long)]
    no_user_config: bool,
    #[arg(long)]
    append_system_prompt: Option<String>,
    /// Enable optional tools too (grep, find, ls), or provide a comma-separated allow-list.
    #[arg(long, value_delimiter = ',')]
    tools: Vec<String>,
    /// Exclude tools from the selected set.
    #[arg(long = "no-tools", value_delimiter = ',')]
    no_tools: Vec<String>,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    if args.list_providers {
        for provider in provider_catalog() {
            println!(
                "{:<28} {:<28} {:<28} {:?}",
                provider.id,
                provider.default_model,
                provider.env_vars.join(","),
                provider.protocol
            );
        }
        return Ok(());
    }

    let mut cwd = tokio::fs::canonicalize(&args.cwd)
        .await
        .with_context(|| format!("invalid working directory {}", args.cwd.display()))?;
    let agent_dir = args
        .agent_dir
        .or_else(|| std::env::var_os("PI_RUST_AGENT_DIR").map(PathBuf::from))
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".pi-rust/agent")))
        .unwrap_or_else(|| cwd.join(".pi-rust/agent"));

    if let Some(provider) = args.login {
        tokio::select! {
            result = pi_rust::auth::login(&provider, &agent_dir) => result?,
            signal = tokio::signal::ctrl_c() => {
                signal?;
                bail!("Login cancelled");
            }
        }
        eprintln!("Signed in to {provider}");
        return Ok(());
    }
    let mode = args.format.map_or(args.mode, |format| match format {
        LegacyFormat::Text => Mode::Text,
        LegacyFormat::Jsonl => Mode::Json,
    });
    let interactive = mode == Mode::Text && args.prompt.is_none() && std::io::stdin().is_terminal();
    let global_settings = Settings::load(&agent_dir, &cwd, false).await?;
    let mut session = None;
    let mut allow_missing_session_cwd = false;
    if args.session.is_some() || args.fork.is_some() || args.resume || args.continue_session {
        let mut sessions = saved_sessions(&agent_dir.join("sessions")).await?;
        if let Some(directory) = global_settings.session_dir.as_deref() {
            sessions.extend(saved_sessions(directory).await?);
            sessions.sort_by_key(|item| std::cmp::Reverse(item.modified));
            let mut seen = std::collections::HashSet::new();
            sessions.retain(|item| seen.insert(item.path.clone()));
        }
        let mut fork = args.fork.is_some();
        if let Some(selector) = args.fork.as_deref().or(args.session.as_deref()) {
            if !fork
                && selector.extension().is_some_and(|ext| ext == "jsonl")
                && !tokio::fs::try_exists(selector).await?
            {
                session = Some(selector.to_path_buf());
            } else {
                session = Some(resolve_session(selector, &sessions).await?);
            }
        } else if args.resume {
            if sessions.is_empty() {
                bail!("No saved sessions");
            }
            if !std::io::stdin().is_terminal() {
                bail!("--resume requires a terminal. Use --session to select a session directly.");
            }
            for (index, item) in sessions.iter().enumerate() {
                eprintln!("{}  {}  {}", index + 1, item.header.id, item.header.cwd);
            }
            let Some(index) = select_number("Resume session", sessions.len())? else {
                return Ok(());
            };
            session = Some(sessions[index].path.clone());
        } else {
            session = sessions
                .into_iter()
                .find(|item| std::path::Path::new(&item.header.cwd) == cwd)
                .map(|item| item.path);
        }
        if let Some(path) = session.as_ref().filter(|path| path.is_file()) {
            let source = JsonlSession::open(path).await?;
            if !fork {
                match source.check_cwd().await {
                    Ok(()) => {
                        if let Some(header) =
                            source.header().filter(|header| !header.cwd.is_empty())
                        {
                            cwd = tokio::fs::canonicalize(header.cwd).await?;
                        }
                    }
                    Err(error @ SessionError::MissingCwd(_)) if interactive => {
                        eprintln!(
                            "{error}\n1  Continue in {}\n2  Fork into {}\n3  Cancel",
                            cwd.display(),
                            cwd.display()
                        );
                        match select_number("Choose", 3)? {
                            Some(0) => allow_missing_session_cwd = true,
                            Some(1) => fork = true,
                            _ => return Ok(()),
                        }
                    }
                    Err(error) => return Err(error.into()),
                }
            }
            if fork {
                let destination =
                    default_session_path(&agent_dir, &cwd, global_settings.session_dir.as_deref());
                source.fork_to(&destination, &cwd).await?;
                session = Some(destination);
            }
        }
    }

    let trust = ProjectTrust::load(&agent_dir)
        .await
        .context("load project trust store")?;
    let trust_override = args
        .approve
        .then_some(true)
        .or_else(|| args.no_approve.then_some(false));
    let trusted = trust
        .resolve_non_interactive(&cwd, trust_override, DefaultTrust::Ask)
        .await;
    if !trusted && ProjectTrust::has_trust_requiring_resources(&cwd).await {
        eprintln!("Project-local settings and context are not trusted and will be ignored.");
    }
    let settings = Settings::load(&agent_dir, &cwd, trusted)
        .await
        .context("load settings")?;
    let registry = ModelRegistry::load(&agent_dir).await?;
    if let Some(filter) = args.list_models {
        let filter = filter.to_ascii_lowercase();
        println!(
            "{:<22} {:<44} {:>10} {:>10}  REASONING",
            "PROVIDER", "MODEL", "CONTEXT", "MAX OUTPUT"
        );
        for model in registry.models().filter(|model| {
            args.provider
                .as_ref()
                .is_none_or(|provider| model.provider == *provider)
                && format!("{}/{}", model.provider, model.id)
                    .to_ascii_lowercase()
                    .contains(&filter)
        }) {
            println!(
                "{:<22} {:<44} {:>10} {:>10}  {}",
                model.provider, model.id, model.context_window, model.max_tokens, model.reasoning
            );
        }
        return Ok(());
    }
    if let Some(endpoint) = args.base_url.as_deref() {
        validate_endpoint(endpoint).context("invalid --base-url")?;
    }
    let mut thinking = args
        .thinking
        .as_ref()
        .map(|level| {
            ThinkingLevel::ALL
                .into_iter()
                .find(|item| item.as_str() == level)
                .with_context(|| format!("invalid thinking level: {level}"))
        })
        .transpose()?;
    let model_explicit = args.model.is_some() || args.provider.is_some();
    let mut provider = args.provider;
    let mut model = args.model;
    if let Some(pattern) = model.as_ref()
        && provider.as_deref() != Some("openai-compatible")
        && provider.as_deref() != Some("radius")
    {
        let (selected, level) = registry.select(pattern, provider.as_deref())?;
        provider = Some(selected.provider.clone());
        model = Some(selected.id.clone());
        thinking = thinking.or(level);
    }
    if !model_explicit && let Some(path) = session.as_ref().filter(|path| path.is_file()) {
        let source = JsonlSession::open(path).await?;
        if let Some((restored_provider, restored_model)) = source
            .branch()
            .await?
            .into_iter()
            .rev()
            .find_map(|entry| match entry.payload {
                pi_rust::session::SessionPayload::ModelChange { provider, model_id }
                    if registry.get(&provider, &model_id).is_some()
                        || provider == "openai-compatible" =>
                {
                    Some((provider, model_id))
                }
                _ => None,
            })
        {
            provider = Some(restored_provider);
            model = Some(restored_model);
        }
    }
    let provider = provider
        .or_else(|| settings.default_provider.clone())
        .or_else(|| detect_provider().map(|provider| provider.id.to_owned()))
        .or_else(|| {
            registry
                .models()
                .find(|model| pi_rust::provider::provider_info(&model.provider).is_none())
                .map(|model| model.provider.clone())
        })
        .context(
            "select --provider, configure defaultProvider, or set a supported provider API key",
        )?;
    let model = model.or_else(|| {
        (settings.default_provider.as_deref() == Some(provider.as_str()))
            .then(|| settings.default_model.clone())
            .flatten()
    });

    let include_optional = args
        .tools
        .iter()
        .any(|tool| tool == "grep" || tool == "find" || tool == "ls");
    let tools = if include_optional {
        ToolRegistry::coding_tools_with_optional(&cwd)
    } else {
        ToolRegistry::coding_tools(&cwd)
    }
    .filtered(&args.tools, &args.no_tools);
    let context_files = if args.no_context_files {
        Vec::new()
    } else {
        load_context_files(&cwd, (!args.no_user_config).then_some(agent_dir.as_path())).await
    };
    let system_prompt = build_system_prompt(
        &cwd,
        &tools.specs(),
        &context_files,
        args.append_system_prompt.as_deref(),
    );
    let runtime = AgentSessionRuntime::new(RuntimeConfig {
        cwd,
        agent_dir: agent_dir.clone(),
        system_prompt,
        provider,
        model,
        registry,
        thinking,
        model_explicit,
        base_url: args.base_url,
        max_turns: args.max_turns,
        session,
        allow_missing_session_cwd,
        ephemeral: args.ephemeral,
        settings,
        tools,
    })
    .await?;

    if mode == Mode::Rpc {
        return pi_rust::rpc::run_rpc(runtime).await;
    }
    if mode == Mode::Text && args.prompt.is_none() && std::io::stdin().is_terminal() {
        return terminal::run(runtime, agent_dir).await;
    }

    let prompt = read_prompt(args.prompt).await?;
    run_prompt(&runtime, mode, prompt).await
}

fn select_number(label: &str, max: usize) -> Result<Option<usize>> {
    eprint!("{label} (1-{max}, Enter to cancel) ");
    std::io::stderr().flush()?;
    let mut line = String::new();
    std::io::stdin().read_line(&mut line)?;
    Ok(line
        .trim()
        .parse::<usize>()
        .ok()
        .filter(|number| (1..=max).contains(number))
        .map(|number| number - 1))
}

async fn run_prompt(runtime: &AgentSessionRuntime, mode: Mode, prompt: String) -> Result<()> {
    let mut events = runtime.subscribe();
    let api = runtime.snapshot().await?.model.api;
    let event_task = tokio::spawn(async move {
        loop {
            let event = match events.recv().await {
                Ok(event) => event,
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
            };
            match mode {
                Mode::Json => println!(
                    "{}",
                    pi_rust::protocol::json_event(&event, Some(&api)).expect("event serialization")
                ),
                Mode::Text => {
                    if let AgentEvent::MessageUpdate {
                        update: ProviderEvent::TextDelta { delta },
                        ..
                    } = &event
                    {
                        print!("{delta}");
                        let _ = std::io::stdout().flush();
                    }
                }
                Mode::Rpc => unreachable!(),
            }
            if matches!(event, AgentEvent::AgentSettled { .. }) {
                break;
            }
        }
    });
    let run = runtime.prompt(prompt);
    tokio::pin!(run);
    let (interrupted, result) = tokio::select! {
        biased;
        result = &mut run => (false, result),
        signal = tokio::signal::ctrl_c() => {
            signal.context("install Ctrl-C handler")?;
            runtime.abort().await;
            (true, run.await)
        }
    };
    event_task.await.context("event task panicked")?;
    if interrupted {
        bail!("aborted");
    }
    result?;
    if mode == Mode::Text {
        println!();
    }
    Ok(())
}

async fn read_prompt(argument: Option<String>) -> Result<String> {
    if let Some(prompt) = argument.filter(|prompt| prompt != "-") {
        return Ok(prompt);
    }
    let mut prompt = String::new();
    tokio::io::stdin().read_to_string(&mut prompt).await?;
    if prompt.trim().is_empty() {
        bail!("prompt is empty");
    }
    Ok(prompt)
}
