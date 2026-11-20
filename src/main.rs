use std::io::{IsTerminal as _, Write as _};
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use clap::{Parser, ValueEnum};
use tokio::io::AsyncReadExt;

use pi_rust::AgentEvent;
use pi_rust::permission::{DefaultTrust, ProjectTrust};
use pi_rust::prompt::{build_system_prompt, load_context_files};
use pi_rust::protocol::ProviderEvent;
use pi_rust::provider::{detect_provider, provider_catalog};
use pi_rust::runtime::{AgentSessionRuntime, RuntimeConfig};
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
#[command(
    name = "pi-rust",
    version,
    about = "Headless Pi-compatible Rust agent harness"
)]
struct Args {
    /// Prompt. Omit it for interactive text mode, or pass '-' to read stdin.
    prompt: Option<String>,
    #[arg(long)]
    provider: Option<String>,
    #[arg(long)]
    list_providers: bool,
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
    #[arg(long)]
    session: Option<PathBuf>,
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

    let cwd = tokio::fs::canonicalize(&args.cwd)
        .await
        .with_context(|| format!("invalid working directory {}", args.cwd.display()))?;
    let agent_dir = args
        .agent_dir
        .or_else(|| std::env::var_os("PI_RUST_AGENT_DIR").map(PathBuf::from))
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".pi-rust/agent")))
        .unwrap_or_else(|| cwd.join(".pi-rust/agent"));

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
    let provider_was_explicit = args.provider.is_some();
    let provider = args
        .provider
        .or_else(|| settings.default_provider.clone())
        .or_else(|| detect_provider().map(|provider| provider.id.to_owned()))
        .context(
            "select --provider, configure defaultProvider, or set a supported provider API key",
        )?;
    let model = args.model.or_else(|| {
        (!provider_was_explicit || settings.default_provider.as_deref() == Some(provider.as_str()))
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
        agent_dir,
        system_prompt,
        provider,
        model,
        base_url: args.base_url,
        max_turns: args.max_turns,
        session: args.session,
        ephemeral: args.ephemeral,
        settings,
        tools,
    })
    .await?;

    let mode = args.format.map_or(args.mode, |format| match format {
        LegacyFormat::Text => Mode::Text,
        LegacyFormat::Jsonl => Mode::Json,
    });
    if mode == Mode::Rpc {
        return pi_rust::rpc::run_rpc(runtime).await;
    }
    if mode == Mode::Text && args.prompt.is_none() && std::io::stdin().is_terminal() {
        return run_repl(runtime).await;
    }

    let prompt = read_prompt(args.prompt).await?;
    run_prompt(&runtime, mode, prompt).await
}

async fn run_repl(runtime: Arc<AgentSessionRuntime>) -> Result<()> {
    loop {
        eprint!("pi> ");
        std::io::stderr().flush()?;

        // Read only between turns so tool subprocesses can use stdin during a turn.
        // A detached reader lets Ctrl-C exit even while stdin is blocked.
        let (send_line, receive_line) = tokio::sync::oneshot::channel();
        std::thread::spawn(move || {
            let mut line = String::new();
            let result = std::io::stdin()
                .read_line(&mut line)
                .map(|bytes| (bytes != 0).then_some(line));
            let _ = send_line.send(result);
        });
        let line = tokio::select! {
            line = receive_line => line.context("read terminal input")??,
            signal = tokio::signal::ctrl_c() => {
                signal.context("install Ctrl-C handler")?;
                return Ok(());
            }
        };
        let Some(line) = line else {
            return Ok(());
        };
        let prompt = line.trim_end_matches(['\r', '\n']);
        if prompt.trim() == "/exit" {
            return Ok(());
        }
        if !prompt.trim().is_empty()
            && let Err(error) = run_prompt(&runtime, Mode::Text, prompt.to_owned()).await
        {
            eprintln!("{error:#}");
        }
    }
}

async fn run_prompt(runtime: &AgentSessionRuntime, mode: Mode, prompt: String) -> Result<()> {
    let mut events = runtime.subscribe();
    let event_task = tokio::spawn(async move {
        while let Ok(event) = events.recv().await {
            match mode {
                Mode::Json => println!(
                    "{}",
                    serde_json::to_string(&event).expect("event serialization")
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
            if matches!(event, AgentEvent::AgentSettled) {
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
