use std::io::{Write, stdout};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Result, bail};
use crossterm::{
    cursor::{MoveDown, MoveToColumn, MoveUp, RestorePosition, SavePosition},
    event::{
        self, DisableBracketedPaste, EnableBracketedPaste, Event, KeyCode, KeyEventKind,
        KeyModifiers,
    },
    execute,
    style::{Color, Stylize},
    terminal::{Clear, ClearType, disable_raw_mode, enable_raw_mode},
};
use pi_rust::protocol::{AgentEvent, AssistantContent, Message, ProviderEvent};
use pi_rust::runtime::{AgentSessionRuntime, RuntimeError};
use pi_rust::session::{SessionError, SessionPayload, resolve_session, saved_sessions};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

mod markdown;

const ACCENT: Color = Color::Rgb {
    r: 174,
    g: 157,
    b: 235,
};
const MUTED: Color = Color::DarkGrey;
const USER_BACKGROUND: Color = Color::Rgb {
    r: 30,
    g: 54,
    b: 68,
};
const USER_FOREGROUND: Color = Color::Rgb {
    r: 233,
    g: 241,
    b: 247,
};

struct Terminal;

impl Terminal {
    fn enter() -> Result<Self> {
        enable_raw_mode()?;
        let terminal = Self;
        execute!(stdout(), EnableBracketedPaste)?;
        Ok(terminal)
    }
}

impl Drop for Terminal {
    fn drop(&mut self) {
        let _ = execute!(stdout(), DisableBracketedPaste);
        let _ = disable_raw_mode();
    }
}

#[derive(Default)]
struct Editor {
    input: Vec<char>,
    cursor: usize,
    history: Vec<String>,
    history_index: Option<usize>,
    draft: String,
}

impl Editor {
    fn replace(&mut self, text: &str) {
        self.input = text.chars().collect();
        self.cursor = self.input.len();
    }

    fn history(&mut self, older: bool) {
        let index = self.history_index.unwrap_or(self.history.len());
        if older && index == self.history.len() {
            self.draft = self.input.iter().collect();
        }
        let index = if older {
            index.saturating_sub(1)
        } else {
            (index + 1).min(self.history.len())
        };
        self.history_index = (index < self.history.len()).then_some(index);
        let text = self.history.get(index).unwrap_or(&self.draft).clone();
        self.replace(&text);
    }

    fn redraw(&self, running: bool, preview: &str, model: &str) -> Result<()> {
        let mut out = stdout().lock();
        let divider = "─".repeat(terminal_width()?).with(ACCENT);
        write!(out, "{divider}\r\n\r\n{divider}\r\n")?;
        execute!(out, MoveUp(2))?;
        drop(out);
        self.draw_input()?;
        draw_status(running, preview, model)
    }

    fn draw_input(&self) -> Result<()> {
        let mut out = stdout().lock();
        let columns = terminal_width()?;
        let prefix = if columns > 5 { "pi> " } else { "›" };
        let width = columns.saturating_sub(prefix.width()).max(1);
        let mut start = self.cursor;
        let mut cursor_column = 0;
        for character in self.input[..self.cursor].iter().rev() {
            let cells = character.width().unwrap_or(0);
            if cursor_column + cells >= width {
                break;
            }
            cursor_column += cells;
            start -= 1;
        }
        let input = self.input[start..].iter().collect::<String>();
        let visible = markdown::wrap(&input, width)[0];
        execute!(out, MoveToColumn(0), Clear(ClearType::CurrentLine))?;
        write!(out, "{}{visible}", prefix.with(ACCENT))?;
        execute!(out, MoveToColumn((prefix.width() + cursor_column) as u16))?;
        out.flush()?;
        Ok(())
    }
}

fn draw_status(running: bool, preview: &str, model: &str) -> Result<()> {
    let status = if running {
        format!(
            "Working · Esc to cancel  {}",
            safe_text(preview).replace('\t', " ")
        )
    } else {
        model.to_owned()
    };
    let visible = markdown::wrap(&status, terminal_width()?)[0];
    let mut out = stdout().lock();
    execute!(
        out,
        SavePosition,
        MoveDown(2),
        MoveToColumn(0),
        Clear(ClearType::CurrentLine)
    )?;
    write!(out, "{}", visible.with(MUTED))?;
    execute!(out, RestorePosition)?;
    Ok(())
}

fn clear_input() -> Result<()> {
    execute!(
        stdout(),
        MoveUp(1),
        MoveToColumn(0),
        Clear(ClearType::FromCursorDown)
    )?;
    Ok(())
}

fn terminal_width() -> Result<usize> {
    let columns = crossterm::terminal::size()?.0;
    Ok(if columns == 0 {
        79
    } else {
        usize::from(columns.saturating_sub(1).max(1))
    })
}

fn safe_text(text: &str) -> String {
    text.chars()
        .filter(|character| !character.is_control() || matches!(character, '\n' | '\t'))
        .collect()
}

fn display(text: &str) -> Result<()> {
    display_styled(&safe_text(text))
}

fn display_styled(text: &str) -> Result<()> {
    let mut out = stdout().lock();
    write!(out, "{}\r\n", text.replace('\n', "\r\n"))?;
    out.flush()?;
    Ok(())
}

fn display_user(text: &str) -> Result<()> {
    let width = terminal_width()?;
    let mut card = String::from("\n");
    let text = safe_text(text).replace('\t', "    ");
    for line in markdown::wrap(&text, width.saturating_sub(2).max(1)) {
        let padding = " ".repeat(width.saturating_sub(line.width() + 1));
        card.push_str(&format!(
            "{}\n",
            format!(" {line}{padding}")
                .with(USER_FOREGROUND)
                .on(USER_BACKGROUND)
        ));
    }
    display_styled(&card)
}

pub async fn run(runtime: Arc<AgentSessionRuntime>, agent_dir: PathBuf) -> Result<()> {
    let _terminal = Terminal::enter()?;
    let history_path = agent_dir.join("input-history.json");
    let history = match tokio::fs::read(&history_path).await {
        Ok(data) => serde_json::from_slice(&data).unwrap_or_default(),
        Err(_) => Vec::new(),
    };
    let mut editor = Editor {
        history,
        ..Editor::default()
    };
    let mut events = runtime.subscribe();
    let mut interval = tokio::time::interval(Duration::from_millis(25));
    let mut running = false;
    let mut stream_line = String::new();
    let mut preview_changed = false;
    let mut selection = Vec::new();
    let mut model = safe_text(&runtime.snapshot().await?.model.id).replace(['\n', '\t'], " ");
    let mut last_tool_result = None;
    editor.redraw(running, &stream_line, &model)?;
    loop {
        tokio::select! {
            received = events.recv() => {
                let event = match received {
                    Ok(event) => event,
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                        clear_input()?;
                        break;
                    }
                };
                match event {
                    AgentEvent::MessageUpdate {
                        update: ProviderEvent::TextDelta { delta } | ProviderEvent::ThinkingDelta { delta },
                        ..
                    } => {
                        if let Some((_, remainder)) = delta.rsplit_once('\n') {
                            stream_line = remainder.to_owned();
                        } else {
                            stream_line.push_str(&delta);
                        }
                        if stream_line.len() > 512 {
                            let start = stream_line.ceil_char_boundary(stream_line.len() - 512);
                            stream_line.drain(..start);
                        }
                        preview_changed = true;
                        continue;
                    }
                    AgentEvent::MessageEnd { message: Message::Assistant { content, .. } } => {
                        clear_input()?;
                        let width = terminal_width()?;
                        for block in content {
                            if let AssistantContent::Text { text } = block
                                && !text.trim().is_empty()
                            {
                                display_styled(&format!("{}\n", markdown::render(&text, width)))?;
                            }
                        }
                        stream_line.clear();
                    }
                    AgentEvent::ToolExecutionStart { tool_name, .. } => {
                        clear_input()?;
                        display_styled(&format!("{} {}", "↳".with(MUTED), safe_text(&tool_name).with(ACCENT)))?;
                    }
                    AgentEvent::ToolExecutionEnd { tool_name, result, is_error, .. } => {
                        clear_input()?;
                        let summary = if is_error { "failed" } else { "done" };
                        display_styled(&format!("{}  {}", format!("{} {summary}", safe_text(&tool_name)).with(if is_error { Color::Red } else { Color::Green }), "Ctrl+O  output".with(MUTED)))?;
                        last_tool_result = Some(result);
                    }
                    AgentEvent::AgentSettled { aborted } => {
                        clear_input()?;
                        running = false;
                        stream_line.clear();
                        if aborted { display("Aborted")?; }
                    }
                    _ => continue,
                }
                editor.redraw(running, &stream_line, &model)?;
                preview_changed = false;
            }
            _ = interval.tick() => {
                if !event::poll(Duration::ZERO)? {
                    if preview_changed {
                        draw_status(running, &stream_line, &model)?;
                        preview_changed = false;
                    }
                    continue;
                }
                let mut redraw = false;
                match event::read()? {
                    Event::Resize(..) => {
                        clear_input()?;
                        redraw = true;
                    }
                    Event::Paste(text) => {
                        let pasted = text.chars().map(|character| {
                            if matches!(character, '\n' | '\r' | '\t') { ' ' } else { character }
                        }).filter(|character| !character.is_control()).collect::<Vec<_>>();
                        let length = pasted.len();
                        editor.input.splice(editor.cursor..editor.cursor, pasted);
                        editor.cursor += length;
                    }
                    Event::Key(key) if key.kind != KeyEventKind::Release => {
                        match key.code {
                            KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                                if running {
                                    runtime.abort().await;
                                } else if editor.input.is_empty() {
                                    clear_input()?;
                                    break;
                                } else {
                                    editor.replace("");
                                }
                            }
                            KeyCode::Esc => {
                                if running { runtime.abort().await; }
                                editor.replace("");
                                selection.clear();
                            }
                            KeyCode::Char('o') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                                if let Some(result) = &last_tool_result {
                                    clear_input()?;
                                    display(result)?;
                                    redraw = true;
                                }
                            }
                            KeyCode::Char('d') if key.modifiers.contains(KeyModifiers::CONTROL) && !running && editor.input.is_empty() => {
                                clear_input()?;
                                break;
                            }
                            KeyCode::Char(character) if !key.modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) => {
                                editor.input.insert(editor.cursor, character);
                                editor.cursor += 1;
                            }
                            KeyCode::Backspace if editor.cursor > 0 => {
                                editor.cursor -= 1;
                                editor.input.remove(editor.cursor);
                            }
                            KeyCode::Delete if editor.cursor < editor.input.len() => { editor.input.remove(editor.cursor); }
                            KeyCode::Left => editor.cursor = editor.cursor.saturating_sub(1),
                            KeyCode::Right => editor.cursor = (editor.cursor + 1).min(editor.input.len()),
                            KeyCode::Home => editor.cursor = 0,
                            KeyCode::End => editor.cursor = editor.input.len(),
                            KeyCode::Up => editor.history(true),
                            KeyCode::Down => editor.history(false),
                            KeyCode::Enter => {
                                let mut line = editor.input.iter().collect::<String>();
                                editor.replace("");
                                editor.history_index = None;
                                let choice = line.trim().parse::<usize>().ok().and_then(|number| number.checked_sub(1));
                                if let Some(command) = choice.and_then(|index| selection.get(index)) {
                                    line = String::clone(command);
                                }
                                selection.clear();
                                if !line.trim().is_empty() {
                                    clear_input()?;
                                    if matches!(line.trim(), "/exit" | "/quit") {
                                        runtime.abort().await;
                                        runtime.wait_for_idle().await;
                                        break;
                                    }
                                    display_user(&line)?;
                                    editor.history.push(line.clone());
                                    if editor.history.len() > 500 { editor.history.remove(0); }
                                    if line.starts_with('/') {
                                        if let Err(error) = slash(&runtime, &agent_dir, &line, running, &mut selection).await {
                                            display(&error.to_string())?;
                                        }
                                        if !running {
                                            model = safe_text(&runtime.snapshot().await?.model.id).replace(['\n', '\t'], " ");
                                        }
                                    } else if running {
                                        runtime.steer(line).await?;
                                    } else {
                                        running = true;
                                        let runtime = runtime.clone();
                                        let (ready, admitted) = tokio::sync::oneshot::channel();
                                        tokio::spawn(async move {
                                            let _ = runtime.prompt_with_admission(line, async {
                                                let _ = ready.send(());
                                            }).await;
                                        });
                                        admitted.await?;
                                    }
                                    redraw = true;
                                }
                            }
                            _ => {}
                        }
                    }
                    _ => {}
                }
                if redraw {
                    editor.redraw(running, &stream_line, &model)?;
                } else {
                    editor.draw_input()?;
                    if preview_changed {
                        draw_status(running, &stream_line, &model)?;
                    }
                }
                preview_changed = false;
            }
        }
    }
    tokio::fs::create_dir_all(&agent_dir).await?;
    tokio::fs::write(history_path, serde_json::to_vec(&editor.history)?).await?;
    Ok(())
}

async fn slash(
    runtime: &Arc<AgentSessionRuntime>,
    agent_dir: &Path,
    line: &str,
    running: bool,
    selection: &mut Vec<String>,
) -> Result<()> {
    let (command, argument) = line.split_once(' ').unwrap_or((line, ""));
    let argument = argument.trim();
    if running
        && !matches!(
            command,
            "/steer" | "/follow-up" | "/abort" | "/clear-queue" | "/help"
        )
    {
        bail!("Wait for the current turn or press Esc to abort");
    }
    match command {
        "/help" => display(
            "/model  /thinking  /resume  /tree  /fork  /new  /compact  /export  /diff  /steer  /follow-up  /clear-queue  /abort  /exit",
        )?,
        "/abort" => runtime.abort().await,
        "/steer" => runtime.steer(argument).await?,
        "/follow-up" => runtime.follow_up(argument).await?,
        "/clear-queue" => {
            let (steering, follow_up) = runtime.clear_queue().await;
            display(&format!(
                "Removed {} queued messages",
                steering.len() + follow_up.len()
            ))?;
        }
        "/model" if argument.is_empty() => {
            let state = runtime.snapshot().await?;
            display(&format!(
                "Current: {}/{}",
                state.model.provider, state.model.id
            ))?;
            let models = runtime.selectable_models().await;
            if models.len() > 30 {
                display("Showing 30 models. Use /model <pattern> to select another model.")?;
            }
            for model in models.into_iter().take(30) {
                let id = format!("{}/{}", model.provider, model.id);
                selection.push(format!("/model {id}"));
                display(&format!("{}  {id}", selection.len()))?;
            }
        }
        "/model" => {
            let model = runtime.select_model(argument).await?;
            display(&format!("{}/{}", model.provider, model.id))?;
        }
        "/thinking" if argument.is_empty() => {
            let state = runtime.snapshot().await?;
            for level in state.model.available_thinking_levels() {
                let level = level.as_str();
                selection.push(format!("/thinking {level}"));
                display(&format!("{}  {level}", selection.len()))?;
            }
        }
        "/thinking" => {
            let level = pi_rust::model::ThinkingLevel::ALL
                .into_iter()
                .find(|level| level.as_str() == argument)
                .ok_or_else(|| anyhow::anyhow!("Unknown thinking level"))?;
            runtime.set_thinking_level(level).await?;
        }
        "/resume" => {
            let sessions = saved_sessions(&agent_dir.join("sessions")).await?;
            if argument.is_empty() {
                for session in sessions {
                    selection.push(format!("/resume {}", session.path.display()));
                    display(&format!(
                        "{}  {}  {}",
                        selection.len(),
                        session.header.id,
                        session.header.cwd
                    ))?;
                }
            } else {
                let path = resolve_session(Path::new(argument), &sessions).await?;
                match runtime.switch_session(&path).await {
                    Err(RuntimeError::Session(SessionError::MissingCwd(directory))) => {
                        display(&format!("Session cwd does not exist: {directory}"))?;
                        selection.extend([
                            format!("/resume-continue {}", path.display()),
                            format!("/resume-fork {}", path.display()),
                            "/resume-cancel".to_owned(),
                        ]);
                        display(
                            "1  Continue in current directory\n2  Fork into current directory\n3  Cancel",
                        )?;
                    }
                    other => other?,
                }
            }
        }
        "/resume-continue" | "/resume-fork" => {
            runtime
                .open_session(
                    Path::new(argument),
                    command == "/resume-continue",
                    command == "/resume-fork",
                )
                .await?;
        }
        "/resume-cancel" => {}
        "/tree" if argument.is_empty() => {
            let (entries, leaf) = runtime.entries().await?;
            let mut depths = std::collections::HashMap::new();
            for entry in entries {
                let depth = entry
                    .parent_id
                    .as_ref()
                    .and_then(|parent| depths.get(parent))
                    .copied()
                    .map_or(0, |depth| depth + 1);
                depths.insert(entry.id.clone(), depth);
                let label = match &entry.payload {
                    SessionPayload::Message {
                        message: pi_rust::protocol::Message::User { content, .. },
                    } => content
                        .iter()
                        .map(|block| match block {
                            pi_rust::protocol::UserContent::Text { text } => text.as_str(),
                        })
                        .collect::<Vec<_>>()
                        .join(" "),
                    _ => serde_json::to_value(&entry)?["type"]
                        .as_str()
                        .unwrap_or("entry")
                        .to_owned(),
                };
                selection.push(format!("/tree {}", entry.id));
                display(&format!(
                    "{}  {}{} {} {}",
                    selection.len(),
                    "  ".repeat(depth.min(20)),
                    if leaf.as_ref() == Some(&entry.id) {
                        "*"
                    } else {
                        " "
                    },
                    entry.id,
                    label.chars().take(80).collect::<String>()
                ))?;
            }
        }
        "/tree" => {
            let (id, summary) = argument.split_once(' ').unwrap_or((argument, ""));
            runtime
                .navigate_tree(id, summary.strip_prefix("--summary").map(str::trim))
                .await?;
        }
        "/fork" if argument.is_empty() => runtime.clone_session().await?,
        "/fork" => {
            runtime.fork(argument.into(), true).await?;
        }
        "/new" => runtime.new_session(None).await?,
        "/compact" => {
            runtime
                .compact((!argument.is_empty()).then_some(argument))
                .await?;
        }
        "/export" => display(
            &runtime
                .export_html((!argument.is_empty()).then_some(argument))
                .await?
                .display()
                .to_string(),
        )?,
        "/diff" => {
            let result = runtime
                .execute_bash("git --no-pager diff --no-ext-diff", true)
                .await?;
            display(&result.output)?;
        }
        _ => bail!("Unknown command. Use /help"),
    }
    Ok(())
}
