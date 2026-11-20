use crossterm::style::{Attribute, Stylize};
use pulldown_cmark::{CodeBlockKind, Event, Options, Parser, Tag, TagEnd};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use super::{ACCENT, MUTED, safe_text};

pub(super) fn render(markdown: &str, width: usize) -> String {
    let markdown = safe_text(markdown);
    let mut output = String::new();
    let mut lists = Vec::<Option<u64>>::new();
    let mut table = Table::default();
    let mut in_table = false;
    let mut code_block = false;
    let mut link = None;
    for event in Parser::new_ext(
        &markdown,
        Options::ENABLE_TABLES | Options::ENABLE_TASKLISTS,
    ) {
        if in_table {
            match event {
                Event::Start(Tag::TableHead | Tag::TableRow) => table.rows.push(Vec::new()),
                Event::End(TagEnd::TableCell) => {
                    if let Some(row) = table.rows.last_mut() {
                        row.push(std::mem::take(&mut table.cell));
                    }
                }
                Event::Text(text) | Event::Code(text) | Event::InlineHtml(text) => {
                    table.cell.push_str(&safe_text(&text).replace('\t', " "));
                }
                Event::SoftBreak | Event::HardBreak => table.cell.push(' '),
                Event::End(TagEnd::Table) => {
                    output.push_str(&table.render(width));
                    output.push_str("\n\n");
                    table = Table::default();
                    in_table = false;
                }
                _ => {}
            }
            continue;
        }
        match event {
            Event::Start(Tag::Table(_)) => in_table = true,
            Event::Start(Tag::Heading { .. } | Tag::Strong) => {
                output.push_str(&Attribute::Bold.to_string());
            }
            Event::End(TagEnd::Heading(_) | TagEnd::Strong) => {
                output.push_str(&Attribute::NormalIntensity.to_string());
                if matches!(event, Event::End(TagEnd::Heading(_))) {
                    output.push_str("\n\n");
                }
            }
            Event::Start(Tag::Emphasis) => output.push_str(&Attribute::Italic.to_string()),
            Event::End(TagEnd::Emphasis) => output.push_str(&Attribute::NoItalic.to_string()),
            Event::Start(Tag::CodeBlock(kind)) => {
                code_block = true;
                if let CodeBlockKind::Fenced(info) = kind
                    && let Some(language) = info.split_whitespace().next()
                {
                    output.push_str(&format!("{}\n", safe_text(language).with(MUTED)));
                }
            }
            Event::End(TagEnd::CodeBlock) => {
                code_block = false;
                output.push('\n');
            }
            Event::Start(Tag::List(number)) => lists.push(number),
            Event::End(TagEnd::List(_)) => {
                lists.pop();
                if lists.is_empty() {
                    output.push('\n');
                }
            }
            Event::Start(Tag::Item) => {
                if !output.is_empty() && !output.ends_with('\n') {
                    output.push('\n');
                }
                output.push_str(&"  ".repeat(lists.len().saturating_sub(1)));
                match lists.last_mut() {
                    Some(Some(number)) => {
                        output.push_str(&format!("{} ", format!("{number}.").with(ACCENT)));
                        *number = number.saturating_add(1);
                    }
                    _ => output.push_str(&format!("{} ", "•".with(ACCENT))),
                }
            }
            Event::End(TagEnd::Item) if !output.ends_with('\n') => output.push('\n'),
            Event::Start(Tag::BlockQuote(_)) => output.push_str(&format!("{} ", "│".with(MUTED))),
            Event::Start(Tag::Link { dest_url, .. }) => link = Some(dest_url),
            Event::End(TagEnd::Link) => {
                if let Some(url) = link.take()
                    && !output.ends_with(url.as_ref())
                {
                    output.push_str(&format!(
                        " {}",
                        format!("({})", safe_text(&url)).with(MUTED)
                    ));
                }
            }
            Event::Text(text) if code_block => {
                for line in safe_text(&text).lines() {
                    output.push_str(&format!("{} {line}\n", "│".with(MUTED)));
                }
            }
            Event::Text(text) | Event::Html(text) | Event::InlineHtml(text) => {
                output.push_str(&safe_text(&text));
            }
            Event::Code(code) => output.push_str(&safe_text(&code).with(ACCENT).to_string()),
            Event::End(TagEnd::Paragraph) if lists.is_empty() => output.push_str("\n\n"),
            Event::End(TagEnd::Paragraph) | Event::HardBreak => output.push('\n'),
            Event::SoftBreak => output.push(' '),
            Event::TaskListMarker(checked) => {
                output.push_str(if checked { "[x] " } else { "[ ] " })
            }
            Event::Rule => output.push_str(&format!("{}\n\n", "─".repeat(width).with(MUTED))),
            _ => {}
        }
    }
    output.trim_matches('\n').to_owned()
}

// Split by terminal cells so CJK text does not shift table borders.
pub(super) fn wrap(mut text: &str, width: usize) -> Vec<&str> {
    let mut lines = Vec::new();
    while !text.is_empty() {
        let mut cells = 0;
        let mut end = text.len();
        for (index, character) in text.char_indices() {
            cells += character.width().unwrap_or(0);
            if index > 0 && cells > width {
                end = index;
                break;
            }
        }
        let (line, remainder) = text.split_at(end);
        lines.push(line);
        text = remainder;
    }
    if lines.is_empty() {
        lines.push("");
    }
    lines
}

#[derive(Default)]
struct Table {
    rows: Vec<Vec<String>>,
    cell: String,
}

impl Table {
    fn render(&self, width: usize) -> String {
        let columns = self.rows.iter().map(Vec::len).max().unwrap_or_default();
        if columns == 0 || width < columns * 5 + 1 {
            return self
                .rows
                .iter()
                .map(|row| row.join(" · "))
                .collect::<Vec<_>>()
                .join("\n");
        }
        let mut widths = vec![2; columns];
        for row in &self.rows {
            for (column, cell) in row.iter().enumerate() {
                widths[column] = widths[column].max(cell.width().min(width));
            }
        }
        while widths.iter().sum::<usize>() + columns * 3 + 1 > width {
            if let Some(largest) = widths.iter_mut().max() {
                *largest -= 1;
            }
        }
        let border = |left, join, right| {
            let body = widths
                .iter()
                .map(|width| "─".repeat(width + 2))
                .collect::<Vec<_>>()
                .join(join);
            format!("{}\n", format!("{left}{body}{right}").with(MUTED))
        };
        let mut output = border("┌", "┬", "┐");
        let separator = "│".with(MUTED);
        for (index, row) in self.rows.iter().enumerate() {
            if index == 1 {
                output.push_str(&border("├", "┼", "┤"));
            }
            let cells = widths
                .iter()
                .enumerate()
                .map(|(column, width)| wrap(row.get(column).map_or("", String::as_str), *width))
                .collect::<Vec<_>>();
            let height = cells.iter().map(Vec::len).max().unwrap_or_default();
            for line in 0..height {
                output.push_str(&separator.to_string());
                for (width, cell) in widths.iter().zip(&cells) {
                    let text = cell.get(line).copied().unwrap_or_default();
                    let padding = " ".repeat(width.saturating_sub(text.width()));
                    if index == 0 {
                        output.push_str(&format!(" {}{padding} {separator}", text.bold()));
                    } else {
                        output.push_str(&format!(" {text}{padding} {separator}"));
                    }
                }
                output.push('\n');
            }
        }
        output.push_str(border("└", "┴", "┘").trim_end_matches('\n'));
        output
    }
}
