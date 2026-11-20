# pi-rust

[![CI](https://github.com/YingchaoX/pi-rust/actions/workflows/ci.yml/badge.svg)](https://github.com/YingchaoX/pi-rust/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/YingchaoX/pi-rust)](https://github.com/YingchaoX/pi-rust/releases)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

An independent Rust implementation of the [Pi agent](https://github.com/earendil-works/pi). This project uses Pi as its compatibility baseline and aims to keep the coding-agent harness aligned with Pi's features, wire formats, runtime behavior, and user-facing semantics while implementing them in Rust.

> This independent implementation uses Pi v1.5.2 as the reference for the terminal workflow, headless protocol, and session behavior described here.

## Compatibility goal

pi-rust tracks Pi Agent as the reference implementation. Where a feature exists in the current milestone, the intended behavior is Pi-compatible rather than a project-specific approximation. In particular, prompt construction, tools, project trust, the agent loop, context management, model metadata, provider routing, RPC events, and session persistence are designed to produce the same experience at the headless evaluation boundary.

The project is being aligned incrementally:

| Area | Current status |
| --- | --- |
| Headless agent loop and queues | P0 aligned |
| RPC JSONL contract | P0 aligned |
| Pi v3 sessions and context compaction | P0 aligned |
| Model catalog, thinking levels, and text providers | P0 aligned |
| Core coding tools | P0 aligned; auxiliary tools are opt-in |
| Interactive terminal | Rust editor with streaming output, history, and session navigation |
| Interactive OAuth | OpenAI Codex device-code login and refresh |
| Images, skills, extensions, and MCP | Outside the current scope |

Compatibility gaps are treated as work to be completed, not intentional product differences, unless this README explicitly says otherwise.

## What works

- Pi-compatible LF-delimited RPC JSONL for evaluator and client integration
- Pi v3 sessions, including resume, tree, fork, clone, compaction, and preservation of unknown entries
- Prompt, steering and follow-up queues, abort, retry, thinking levels, and long-context recovery
- Model metadata generated from Pi's catalog and checked into the binary at build time
- Anthropic Messages, OpenAI Responses and Chat Completions, Google Generative AI, AWS Bedrock, OpenAI Codex, Azure Responses, and Radius `pi-messages` protocol families
- `read`, `bash`, `edit`, and `write` coding tools, with optional `grep`, `find`, and `ls`
- Isolated user state by default, plus explicit interoperability with an existing Pi agent directory

Image execution, Vertex ADC, skills, extensions, MCP, packages, prompt templates, and themes are outside the current scope.

## Install

Download an archive for your platform from [GitHub Releases](https://github.com/YingchaoX/pi-rust/releases), unpack it, and put `pi-rust` (or `pi-rust.exe`) on your `PATH`.

Release tags publish these native binaries:

| Platform | Architecture | Asset |
| --- | --- | --- |
| Linux | x86_64 | `pi-rust-linux-x86_64.tar.gz` |
| Windows | x86_64 | `pi-rust-windows-x86_64.zip` |
| macOS | Apple Silicon | `pi-rust-macos-aarch64.tar.gz` |
| macOS | Intel | `pi-rust-macos-x86_64.tar.gz` |

Each release includes `SHA256SUMS`. To build locally, install Rust 1.94.1 or newer and run:

```bash
git clone https://github.com/YingchaoX/pi-rust.git
cd pi-rust
cargo build --release --locked --bin pi-rust
./target/release/pi-rust --help
```

The Linux x86-64 release uses static musl linking and runs without a system glibc dependency. The release workflow checks that the Linux executable is under 10 MB. Build with `--features bedrock` to include the AWS SDK and Bedrock provider.

## Quick start

Set the API key for a supported provider and give the harness a prompt:

```bash
export ANTHROPIC_API_KEY=...
pi-rust --provider anthropic --ephemeral "Inspect this repository"

export OPENAI_API_KEY=...
pi-rust --provider openai --ephemeral "Fix the failing tests"

export DEEPSEEK_API_KEY=...
pi-rust --provider deepseek --ephemeral "Explain this codebase"
```

Provider detection uses available credentials when `--provider` is omitted. Run `pi-rust --list-providers` to see the complete catalog, default models, credential environment variables, and selected protocols. Select a model with `--model PROVIDER_MODEL_ID` and override a compatible endpoint with `--base-url URL`.

For a self-hosted model or an internal gateway that serves OpenAI-compatible streaming Chat Completions with tool calls, pass its API base URL and model ID directly:

```bash
pi-rust --provider openai-compatible \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen3-32B \
  "Inspect this repository"
```

The endpoint receives requests at `<base-url>/chat/completions`. Set `OPENAI_COMPATIBLE_API_KEY` if the server requires bearer authentication. The server controls the output token limit, and the harness assumes a 32,768-token context window for proactive compaction.

To use the same endpoint by default, save these values in `~/.pi-rust/agent/settings.json`:

```json
{
  "defaultProvider": "openai-compatible",
  "defaultModel": "Qwen3-32B",
  "defaultBaseUrl": "http://127.0.0.1:8000/v1"
}
```

Run `pi-rust` in a terminal to enter an interactive session. Each line continues the same conversation. Type `/exit` or press Ctrl-D to leave. Run `pi-rust "Inspect this repository"` for a single turn, or pipe a prompt into stdin.

The interactive terminal renders Markdown replies and summarizes tool activity. Press Ctrl-O to show the latest tool output.

`defaultBaseUrl` applies to `defaultProvider`, and `--base-url` overrides it.

The default tools are `read,bash,edit,write`. Passing `--tools` creates an allow-list; optional tools must be enabled explicitly:

```bash
pi-rust --provider deepseek \
  --tools read,bash,grep,find,ls \
  --no-tools write,edit \
  "Audit this repository without changing files"
```

## Offline and intranet setup

Download the Linux x86-64 archive on a connected machine, then transfer it to the target server. The v0.1.3 Linux package uses static musl linking. Running the prebuilt binary requires no Rust installation, public internet access, or OAuth login. The server must be able to reach the model endpoint on the intranet or loopback.

```bash
tar -xzf pi-rust-linux-x86_64.tar.gz
install -Dm755 pi-rust-linux-x86_64/pi-rust "$HOME/.local/bin/pi-rust"
export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$HOME/.pi-rust/agent"
pi-rust --version
```

Download the archive from the [v0.1.3 release](https://github.com/YingchaoX/pi-rust/releases/tag/v0.1.3).

Save the provider and model in `~/.pi-rust/agent/models.json`. Replace the base URL and model ID with the values from your server. The base URL ends at `/v1` in this example. pi-rust appends `/chat/completions`.

```json
{
  "providers": {
    "intranet": {
      "baseUrl": "http://127.0.0.1:8000/v1",
      "api": "openai-completions",
      "apiKey": "INTRANET_API_KEY",
      "models": [
        {
          "id": "Qwen3-32B",
          "contextWindow": 32768,
          "maxTokens": 8192
        }
      ]
    }
  }
}
```

Set `INTRANET_API_KEY` in the process environment when the endpoint requires a bearer token. For an endpoint without authentication, remove the `apiKey` field. Set the context window and output limit to match your server.

To launch with plain `pi-rust`, select that entry in `~/.pi-rust/agent/settings.json`:

```json
{
  "defaultProvider": "intranet",
  "defaultModel": "Qwen3-32B"
}
```

Use `pi-rust --list-models Qwen3-32B` to check the registry, then run a one-turn request to check the endpoint. You can also select the registry entry directly without changing your default.

```bash
pi-rust --model intranet/Qwen3-32B --ephemeral "Reply with OK"
pi-rust
```

Place both files in the directory selected by `--agent-dir` or `PI_CODING_AGENT_DIR` if you use a custom agent directory.

## RPC mode

RPC mode is the stable headless boundary for harness evaluation. It reserves stdout for one JSON object per line; logs and diagnostics go to stderr.

```bash
printf '%s\n' '{"id":"1","type":"get_state"}' \
  | pi-rust --mode rpc --provider deepseek --ephemeral --approve
```

The runtime supports prompt/queue/abort/state, model and thinking changes, manual compaction and retry, bash execution, and P0 session operations. Prompt acceptance is asynchronous: clients should continue consuming agent events until `agent_settled`. Non-empty image input and `export_html` currently return Pi-shaped unsupported errors.

`--approve` and `--no-approve` only record whether project-local configuration and context files are trusted. They are **not** per-tool authorization controls.

## Sessions and settings

State is isolated under `~/.pi-rust/agent` by default. Point at another directory only when interoperability is intentional:

```bash
pi-rust --agent-dir ~/.pi/agent --provider deepseek "Resume compatible Pi data"
# Equivalent environment variable:
export PI_CODING_AGENT_DIR="$HOME/.pi/agent"
```

Sessions are grouped by working directory under `sessions/`. New sessions use Pi v3 headers, UUIDv7 IDs, ISO timestamps, and camelCase wire fields. Headerless legacy pi-rust sessions remain readable but are never rewritten in place.

Use `--continue` for the most recent session in the current directory, `--resume` to choose a session, or `--session <path|id>` to open a file or unique ID prefix. `--fork <path|id>` copies the active path into a new session for the current directory. When a stored working directory is missing, the terminal offers Continue, Fork, and Cancel. Headless startup and RPC report the missing path.

Settings are recursively merged with this precedence:

1. CLI arguments
2. trusted project `.pi/settings.json`
3. agent-directory `settings.json`
4. built-in defaults

P0 settings cover default provider/model/base URL/thinking, transport, queue modes, compaction, retry, thinking budgets, session directory, and HTTP/WebSocket timeouts.

## Providers and credentials

The checked-in catalog currently mirrors Pi's text-provider catalog and routes each model using its metadata rather than provider-wide protocol assumptions. API-key providers read the environment variables printed by `--list-providers`.

OpenAI Codex can reuse an existing Pi `auth.json`. Bedrock uses the AWS SDK default credential chain and supports `AWS_BEARER_TOKEN_BEDROCK`. OAuth-only providers require an existing Pi credential or explicit token because interactive login and token refresh are not part of P0.

To refresh the model snapshot from an explicit Pi checkout:

```bash
cargo run --bin sync-models -- --pi-dir ../pi
```

The command validates provider/model uniqueness and records upstream provenance in `data/models.meta.json`; normal execution never depends on `../pi`.

## Security model

Like upstream Pi, pi-rust has no built-in sandbox or per-tool permission dialog. Tool calls inherit the filesystem, process, and network permissions of `pi-rust`. Use a disposable checkout, container, VM, or another OS-level sandbox for unattended evaluation, and avoid exposing credentials that the evaluated task does not require.

## Development

The same commands run in CI:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --all-targets --locked
```

CI runs formatting and Clippy on Linux, then runs all tests on Linux, Windows, and macOS. Dependabot checks Cargo and GitHub Actions dependencies weekly.

To publish a release, first update the version in `Cargo.toml`, commit the matching `Cargo.lock`, then push a semantic version tag:

```bash
git tag v0.1.0
git push origin v0.1.0
```

The release workflow builds four native archives, generates SHA-256 checksums, and creates the GitHub Release with generated notes. See [the project research notes](docs/research-existing-rust-pi.md) for the original scope analysis.

## License

MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
