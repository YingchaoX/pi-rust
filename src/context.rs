use crate::protocol::{AssistantContent, Message};
use crate::session::{SessionEntry, SessionPayload};

#[derive(Debug, Clone)]
pub struct CompactionSettings {
    pub enabled: bool,
    pub reserve_tokens: u64,
    pub keep_recent_tokens: u64,
}

impl Default for CompactionSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            reserve_tokens: 16_384,
            keep_recent_tokens: 20_000,
        }
    }
}

#[must_use]
pub fn estimate_tokens(message: &Message) -> u64 {
    let chars = match message {
        Message::User { content, .. } => {
            serde_json::to_string(content).map_or(0, |text| text.len())
        }
        Message::Assistant { content, .. } => content
            .iter()
            .map(|block| match block {
                AssistantContent::Text { text } => text.len(),
                AssistantContent::Thinking { thinking, .. } => thinking.len(),
                AssistantContent::ToolCall {
                    arguments, name, ..
                } => arguments.to_string().len() + name.len(),
            })
            .sum(),
        Message::ToolResult { content, .. } => content.len(),
        Message::BashExecution {
            command, output, ..
        } => command.len() + output.len(),
        Message::CompactionSummary { summary, .. } => summary.len(),
    };
    u64::try_from(chars.div_ceil(4)).unwrap_or(u64::MAX)
}

#[must_use]
pub fn total_context_tokens(messages: &[Message]) -> u64 {
    if let Some((index, usage_tokens)) =
        messages
            .iter()
            .enumerate()
            .rev()
            .find_map(|(index, message)| {
                if let Message::Assistant {
                    usage, stop_reason, ..
                } = message
                    && !matches!(
                        stop_reason,
                        crate::protocol::StopReason::Aborted | crate::protocol::StopReason::Error
                    )
                    && usage.total_tokens() > 0
                {
                    return Some((index, usage.total_tokens()));
                }
                None
            })
    {
        usage_tokens
            + messages[index + 1..]
                .iter()
                .map(estimate_tokens)
                .sum::<u64>()
    } else {
        messages.iter().map(estimate_tokens).sum()
    }
}

#[must_use]
pub fn should_compact(tokens: u64, context_window: u64, settings: &CompactionSettings) -> bool {
    settings.enabled && tokens > context_window.saturating_sub(settings.reserve_tokens)
}

#[derive(Debug, Clone)]
pub struct CutPoint {
    pub first_kept_entry_id: String,
    pub turn_start_entry_id: Option<String>,
}

pub fn select_cut_point(branch: &[SessionEntry], keep_recent_tokens: u64) -> Option<CutPoint> {
    let mut tokens = 0;
    let mut threshold_index = None;
    for (index, entry) in branch.iter().enumerate().rev() {
        if let SessionPayload::Message { message } = &entry.payload {
            tokens += estimate_tokens(message);
            if tokens >= keep_recent_tokens {
                threshold_index = Some(index);
                break;
            }
        }
    }
    let threshold = threshold_index?;
    let kept_index = (threshold..branch.len()).find(|index| {
        matches!(
            branch[*index].payload,
            SessionPayload::Message {
                message: Message::User { .. } | Message::Assistant { .. }
            }
        )
    })?;
    let starts_turn = matches!(
        branch[kept_index].payload,
        SessionPayload::Message {
            message: Message::User { .. }
        }
    );
    let turn_start_entry_id = (!starts_turn)
        .then(|| {
            branch[..kept_index]
                .iter()
                .rfind(|entry| {
                    matches!(
                        entry.payload,
                        SessionPayload::Message {
                            message: Message::User { .. }
                        }
                    )
                })
                .map(|entry| entry.id.clone())
        })
        .flatten();
    Some(CutPoint {
        first_kept_entry_id: branch[kept_index].id.clone(),
        turn_start_entry_id,
    })
}

#[must_use]
pub fn summarization_prompt(messages: &[Message]) -> String {
    format!(
        "The messages below are a conversation to summarize. Create a structured context checkpoint another coding agent can use to continue the work. Use these sections: Goal, Constraints and decisions, Completed work, Files read or modified, Commands and results, Current state, and Remaining work. Preserve exact paths, identifiers, errors, and unresolved user requests. If an earlier context summary is present, merge it incrementally rather than discarding still-relevant facts. Do not continue the task.\n\n<conversation>\n{}\n</conversation>",
        serde_json::to_string_pretty(messages).unwrap_or_default()
    )
}
