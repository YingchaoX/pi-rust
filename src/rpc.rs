use std::collections::HashMap;
use std::sync::Arc;

use anyhow::Result;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::Mutex;

use crate::model::ThinkingLevel;
use crate::protocol::{AssistantContent, Message};
use crate::runtime::{AgentSessionRuntime, RuntimeError};
use crate::session::{SessionEntry, SessionPayload};

type Writer = Arc<Mutex<tokio::io::Stdout>>;

pub async fn run_rpc(runtime: Arc<AgentSessionRuntime>) -> Result<()> {
    let writer = Arc::new(Mutex::new(tokio::io::stdout()));
    let mut events = runtime.subscribe();
    let event_writer = writer.clone();
    let event_runtime = runtime.clone();
    tokio::spawn(async move {
        loop {
            let event = match events.recv().await {
                Ok(event) => event,
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
            };
            let api = event_runtime.model_api().await;
            if write_json(
                &event_writer,
                crate::protocol::json_event(&event, Some(&api))
                    .unwrap_or_else(|error| json!({"type":"error","message":error.to_string()})),
            )
            .await
            .is_err()
            {
                break;
            }
        }
    });

    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    while let Some(line) = lines.next_line().await? {
        let command: Value = match serde_json::from_str(line.trim_end_matches('\r')) {
            Ok(command) => command,
            Err(error) => {
                write_json(
                    &writer,
                    failure(None, "parse", format!("Failed to parse command: {error}")),
                )
                .await?;
                continue;
            }
        };
        let id = command.get("id").cloned();
        let kind = command
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        if kind == "prompt" && !runtime.snapshot().await?.is_streaming {
            match reject_images(&command).and_then(|()| required_string(&command, "message")) {
                Ok(message) => {
                    let (acknowledged, ack) = tokio::sync::oneshot::channel();
                    let message = message.to_owned();
                    let writer = writer.clone();
                    let runtime = runtime.clone();
                    tokio::spawn(async move {
                        let admitted = async {
                            let result = write_json(
                                &writer,
                                success(id, "prompt", json!({"disposition":"started"})),
                            )
                            .await;
                            let _ = acknowledged.send(result);
                        };
                        let _ = runtime.prompt_with_admission(message, admitted).await;
                    });
                    ack.await??;
                }
                Err(error) => write_json(&writer, failure(id, &kind, error.to_string())).await?,
            }
            continue;
        }
        match handle_command(runtime.clone(), &kind, &command).await {
            Ok(Some(data)) => write_json(&writer, success(id, &kind, data)).await?,
            Ok(None) => write_json(&writer, success(id, &kind, Value::Null)).await?,
            Err(error) => write_json(&writer, failure(id, &kind, error.to_string())).await?,
        }
    }
    runtime.abort().await;
    Ok(())
}

async fn handle_command(
    runtime: Arc<AgentSessionRuntime>,
    kind: &str,
    command: &Value,
) -> Result<Option<Value>, RuntimeError> {
    match kind {
        "prompt" => {
            reject_images(command)?;
            let message = required_string(command, "message")?.to_owned();
            match command.get("streamingBehavior").and_then(Value::as_str) {
                Some("steer") => runtime.steer(message).await?,
                Some("followUp") => runtime.follow_up(message).await?,
                _ => return Err(RuntimeError::Busy),
            }
            Ok(Some(json!({"disposition":"queued"})))
        }
        "steer" => {
            reject_images(command)?;
            runtime.steer(required_string(command, "message")?).await?;
            Ok(Some(json!({"disposition":"queued"})))
        }
        "follow_up" => {
            reject_images(command)?;
            runtime
                .follow_up(required_string(command, "message")?)
                .await?;
            Ok(Some(json!({"disposition":"queued"})))
        }
        "clear_queue" => {
            let (steering, follow_up) = runtime.clear_queue().await;
            Ok(Some(json!({"steering":steering,"followUp":follow_up})))
        }
        "abort" => {
            runtime.abort().await;
            runtime.wait_for_idle().await;
            Ok(None)
        }
        "new_session" => {
            runtime
                .new_session(
                    command
                        .get("parentSession")
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                )
                .await?;
            Ok(Some(json!({"cancelled":false})))
        }
        "get_state" => Ok(Some(
            serde_json::to_value(runtime.snapshot().await?).expect("state serialization"),
        )),
        "get_messages" => {
            let api = runtime.model_api().await;
            let messages = runtime
                .transcript()
                .await?
                .iter()
                .map(|message| crate::protocol::wire_message(message, Some(&api)))
                .collect::<Result<Vec<_>, _>>()
                .expect("message serialization");
            Ok(Some(json!({"messages": messages})))
        }
        "set_model" => {
            let model = runtime
                .set_model(
                    required_string(command, "provider")?,
                    required_string(command, "modelId")?,
                )
                .await?;
            Ok(Some(
                serde_json::to_value(model).expect("model serialization"),
            ))
        }
        "cycle_model" => {
            let current = runtime.snapshot().await?.model;
            let models = runtime.selectable_models().await;
            let index = models
                .iter()
                .position(|model| model.provider == current.provider && model.id == current.id)
                .unwrap_or(0);
            let Some(next) = models.get((index + 1) % models.len()).cloned() else {
                return Ok(Some(Value::Null));
            };
            runtime.set_model(&next.provider, &next.id).await?;
            let thinking = runtime.snapshot().await?.thinking_level;
            Ok(Some(
                json!({"model":next,"thinkingLevel":thinking,"isScoped":false}),
            ))
        }
        "get_available_models" => Ok(Some(json!({"models":runtime.selectable_models().await}))),
        "set_thinking_level" => {
            runtime
                .set_thinking_level(parse_thinking(command.get("level"))?)
                .await?;
            Ok(None)
        }
        "cycle_thinking_level" => {
            let state = runtime.snapshot().await?;
            let levels = state.model.available_thinking_levels();
            if levels.len() <= 1 {
                return Ok(Some(Value::Null));
            }
            let index = levels
                .iter()
                .position(|level| *level == state.thinking_level)
                .unwrap_or(0);
            let level = levels[(index + 1) % levels.len()];
            runtime.set_thinking_level(level).await?;
            Ok(Some(json!({"level":level})))
        }
        "get_available_thinking_levels" => Ok(Some(
            json!({"levels":runtime.snapshot().await?.model.available_thinking_levels()}),
        )),
        "set_steering_mode" => {
            runtime
                .set_queue_mode(true, required_string(command, "mode")?)
                .await?;
            Ok(None)
        }
        "set_follow_up_mode" => {
            runtime
                .set_queue_mode(false, required_string(command, "mode")?)
                .await?;
            Ok(None)
        }
        "compact" => {
            let result = runtime
                .compact(command.get("customInstructions").and_then(Value::as_str))
                .await?;
            let result =
                result.ok_or_else(|| RuntimeError::Unsupported("nothing to compact".into()))?;
            Ok(Some(
                serde_json::to_value(result).expect("compaction serialization"),
            ))
        }
        "set_auto_compaction" => {
            runtime
                .set_auto_compaction(
                    command
                        .get("enabled")
                        .and_then(Value::as_bool)
                        .unwrap_or(true),
                )
                .await;
            Ok(None)
        }
        "set_auto_retry" => {
            runtime
                .set_auto_retry(
                    command
                        .get("enabled")
                        .and_then(Value::as_bool)
                        .unwrap_or(true),
                )
                .await;
            Ok(None)
        }
        "abort_retry" => {
            runtime.abort().await;
            Ok(None)
        }
        "bash" => Ok(Some(
            serde_json::to_value(
                runtime
                    .execute_bash(
                        required_string(command, "command")?,
                        command
                            .get("excludeFromContext")
                            .and_then(Value::as_bool)
                            .unwrap_or(false),
                    )
                    .await?,
            )
            .expect("bash serialization"),
        )),
        "abort_bash" => {
            runtime.abort_bash().await;
            Ok(None)
        }
        "switch_session" => {
            runtime
                .switch_session(required_string(command, "sessionPath")?)
                .await?;
            Ok(Some(json!({"cancelled":false})))
        }
        "fork" => {
            let id = required_string(command, "entryId")?.to_owned();
            let text = runtime.fork(id, false).await?;
            Ok(Some(json!({"text":text,"cancelled":false})))
        }
        "clone" => {
            runtime.clone_session().await?;
            Ok(Some(json!({"cancelled":false})))
        }
        "get_entries" => {
            let (mut entries, leaf) = runtime.entries().await?;
            if let Some(since) = command.get("since").and_then(Value::as_str) {
                let id = since;
                let index = entries
                    .iter()
                    .position(|entry| entry.id == id)
                    .ok_or_else(|| RuntimeError::Unsupported(format!("entry not found: {id}")))?;
                entries = entries.split_off(index + 1);
            }
            Ok(Some(json!({"entries":entries,"leafId":leaf})))
        }
        "get_tree" => {
            let (entries, leaf) = runtime.entries().await?;
            Ok(Some(json!({"tree":build_tree(&entries),"leafId":leaf})))
        }
        "navigate_tree" => {
            let summarize = command
                .get("summarize")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let instructions = summarize.then(|| {
                command
                    .get("customInstructions")
                    .and_then(Value::as_str)
                    .unwrap_or("")
            });
            runtime
                .navigate_tree(required_string(command, "entryId")?, instructions)
                .await?;
            Ok(Some(json!({"cancelled":false})))
        }
        "get_fork_messages" => {
            let (entries, _) = runtime.entries().await?;
            let messages = entries.iter().filter_map(|entry| match &entry.payload {
                SessionPayload::Message { message: Message::User { content, .. } } => Some(json!({"entryId":entry.id,"text":content.iter().map(|block| match block { crate::protocol::UserContent::Text { text } => text.as_str() }).collect::<Vec<_>>().join("\n")})),
                _ => None,
            }).collect::<Vec<_>>();
            Ok(Some(json!({"messages":messages})))
        }
        "get_last_assistant_text" => {
            let text = runtime
                .messages()
                .await?
                .iter()
                .rev()
                .find_map(|message| match message {
                    Message::Assistant { content, .. } => Some(
                        content
                            .iter()
                            .filter_map(|block| match block {
                                AssistantContent::Text { text } => Some(text.as_str()),
                                _ => None,
                            })
                            .collect::<Vec<_>>()
                            .join("\n"),
                    ),
                    _ => None,
                });
            Ok(Some(json!({"text":text})))
        }
        "set_session_name" => {
            runtime
                .set_session_name(required_string(command, "name")?.into())
                .await?;
            Ok(None)
        }
        "get_session_stats" => {
            let state = runtime.snapshot().await?;
            let messages = runtime.messages().await?;
            let user_messages = messages
                .iter()
                .filter(|message| matches!(message, Message::User { .. }))
                .count();
            let assistant_messages = messages
                .iter()
                .filter(|message| matches!(message, Message::Assistant { .. }))
                .count();
            let tool_results = messages
                .iter()
                .filter(|message| matches!(message, Message::ToolResult { .. }))
                .count();
            let tool_calls = messages
                .iter()
                .filter_map(Message::assistant_content)
                .flatten()
                .filter(|block| matches!(block, AssistantContent::ToolCall { .. }))
                .count();
            let usage = messages.iter().filter_map(|message| match message {
                Message::Assistant { usage, .. } => Some(usage),
                _ => None,
            });
            let (input, output, cache_read, cache_write, cost) =
                usage.fold((0, 0, 0, 0, 0.0), |sum, usage| {
                    (
                        sum.0 + usage.input,
                        sum.1 + usage.output,
                        sum.2 + usage.cache_read,
                        sum.3 + usage.cache_write,
                        sum.4 + usage.cost.total,
                    )
                });
            let context_tokens = messages.iter().rev().find_map(|message| match message {
                Message::Assistant { usage, .. } if usage.total_tokens() > 0 => {
                    Some(usage.total_tokens())
                }
                _ => None,
            });
            Ok(Some(
                json!({"sessionId":state.session_id,"sessionFile":state.session_file,"userMessages":user_messages,"assistantMessages":assistant_messages,"toolCalls":tool_calls,"toolResults":tool_results,"totalMessages":messages.len(),"tokens":{"input":input,"output":output,"cacheRead":cache_read,"cacheWrite":cache_write,"total":input+output+cache_read+cache_write},"cost":cost,"contextUsage":context_tokens.map(|tokens| json!({"tokens":tokens,"contextWindow":state.model.context_window,"percent":tokens as f64 / state.model.context_window as f64 * 100.0}))}),
            ))
        }
        "get_commands" => Ok(Some(json!({"commands":[]}))),
        "export_html" => {
            let path = runtime
                .export_html(command.get("outputPath").and_then(Value::as_str))
                .await?;
            Ok(Some(json!({"path":path})))
        }
        _ => Err(RuntimeError::Unsupported(format!(
            "unknown command: {kind}"
        ))),
    }
}

fn required_string<'a>(value: &'a Value, field: &str) -> Result<&'a str, RuntimeError> {
    value
        .get(field)
        .and_then(Value::as_str)
        .ok_or_else(|| RuntimeError::Unsupported(format!("{field} must be a string")))
}

fn reject_images(command: &Value) -> Result<(), RuntimeError> {
    if command
        .get("images")
        .and_then(Value::as_array)
        .is_some_and(|images| !images.is_empty())
    {
        return Err(RuntimeError::Unsupported(
            "image input is outside the P0 text harness scope".into(),
        ));
    }
    Ok(())
}

fn parse_thinking(value: Option<&Value>) -> Result<ThinkingLevel, RuntimeError> {
    serde_json::from_value(value.cloned().unwrap_or(Value::Null))
        .map_err(|_| RuntimeError::Unsupported("invalid thinking level".into()))
}

fn build_tree(entries: &[SessionEntry]) -> Vec<Value> {
    fn node(
        id: &str,
        entries: &HashMap<String, &SessionEntry>,
        children: &HashMap<Option<String>, Vec<String>>,
    ) -> Value {
        json!({"entry":entries[id],"children":children.get(&Some(id.to_owned())).into_iter().flatten().map(|child| node(child, entries, children)).collect::<Vec<_>>()})
    }
    let by_id = entries
        .iter()
        .map(|entry| (entry.id.clone(), entry))
        .collect::<HashMap<_, _>>();
    let mut children = HashMap::<Option<String>, Vec<String>>::new();
    for entry in entries {
        children
            .entry(entry.parent_id.clone())
            .or_default()
            .push(entry.id.clone());
    }
    children
        .get(&None)
        .into_iter()
        .flatten()
        .map(|id| node(id, &by_id, &children))
        .collect()
}

fn success(id: Option<Value>, command: &str, data: Value) -> Value {
    let mut value = json!({"type":"response","command":command,"success":true});
    if let Some(id) = id {
        value["id"] = id;
    }
    if !data.is_null() {
        value["data"] = data;
    }
    value
}

fn failure(id: Option<Value>, command: &str, error: String) -> Value {
    let mut value = json!({"type":"response","command":command,"success":false,"error":error});
    if let Some(id) = id {
        value["id"] = id;
    }
    value
}

async fn write_json(writer: &Writer, value: Value) -> Result<()> {
    let mut writer = writer.lock().await;
    writer.write_all(&serde_json::to_vec(&value)?).await?;
    writer.write_all(b"\n").await?;
    writer.flush().await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::SessionPayload;

    #[test]
    fn builds_parent_child_tree() {
        let root = "root1234".to_owned();
        let child = "child123".to_owned();
        let entries = vec![
            SessionEntry {
                id: root.clone(),
                parent_id: None,
                timestamp: chrono::Utc::now().to_rfc3339(),
                payload: SessionPayload::Message {
                    message: Message::user("root"),
                },
            },
            SessionEntry {
                id: child,
                parent_id: Some(root),
                timestamp: chrono::Utc::now().to_rfc3339(),
                payload: SessionPayload::Message {
                    message: Message::user("child"),
                },
            },
        ];
        let tree = build_tree(&entries);
        assert_eq!(tree.len(), 1);
        assert_eq!(tree[0]["children"].as_array().unwrap().len(), 1);
    }
}
