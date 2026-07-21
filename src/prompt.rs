use std::path::{Path, PathBuf};

use crate::tools::ToolSpec;

#[derive(Debug, Clone)]
pub struct ContextFile {
    pub path: PathBuf,
    pub content: String,
}

pub async fn load_context_files(cwd: &Path, agent_dir: Option<&Path>) -> Vec<ContextFile> {
    let mut directories = Vec::new();
    let mut cursor = Some(cwd);
    while let Some(directory) = cursor {
        directories.push(directory.to_path_buf());
        cursor = directory.parent();
    }
    directories.reverse();

    let mut result = Vec::new();
    if let Some(agent_dir) = agent_dir
        && let Some(file) = load_first_context_file(agent_dir).await
    {
        result.push(file);
    }
    for directory in directories {
        if let Some(file) = load_first_context_file(&directory).await
            && !result
                .iter()
                .any(|existing: &ContextFile| existing.path == file.path)
        {
            result.push(file);
        }
    }
    result
}

async fn load_first_context_file(directory: &Path) -> Option<ContextFile> {
    for name in ["AGENTS.md", "AGENTS.MD", "CLAUDE.md", "CLAUDE.MD"] {
        let path = directory.join(name);
        if let Ok(content) = tokio::fs::read_to_string(&path).await {
            return Some(ContextFile { path, content });
        }
    }
    None
}

#[must_use]
pub fn build_system_prompt(
    cwd: &Path,
    tools: &[ToolSpec],
    context_files: &[ContextFile],
    append: Option<&str>,
) -> String {
    let snippets = tools
        .iter()
        .map(|tool| format!("- {}: {}", tool.name, tool.description))
        .collect::<Vec<_>>()
        .join("\n");
    let mut prompt = format!(
        "You are an expert coding assistant operating inside pi, a coding agent harness. You help users by reading files, executing commands, editing code, and writing new files.\n\nAvailable tools:\n{snippets}\n\nIn addition to the tools above, you may have access to other custom tools depending on the project.\n\nGuidelines:\n- Use bash for file operations like ls, rg, find\n- Use edit for precise changes\n- Be concise in your responses\n- Show file paths clearly when working with files"
    );
    if let Some(append) = append {
        prompt.push_str("\n\n");
        prompt.push_str(append);
    }
    if !context_files.is_empty() {
        prompt
            .push_str("\n\n<project_context>\n\nProject-specific instructions and guidelines:\n\n");
        for file in context_files {
            prompt.push_str(&format!(
                "<project_instructions path=\"{}\">\n{}\n</project_instructions>\n\n",
                file.path.display(),
                file.content
            ));
        }
        prompt.push_str("</project_context>\n");
    }
    prompt.push_str(&format!("\nCurrent working directory: {}", cwd.display()));
    prompt
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn context_files_are_loaded_root_to_leaf_with_agents_precedence() {
        let dir = tempfile::tempdir().unwrap();
        let child = dir.path().join("a/b");
        tokio::fs::create_dir_all(&child).await.unwrap();
        tokio::fs::write(dir.path().join("AGENTS.md"), "root")
            .await
            .unwrap();
        tokio::fs::write(dir.path().join("a/CLAUDE.md"), "child")
            .await
            .unwrap();
        let files = load_context_files(&child, None).await;
        assert_eq!(
            files
                .iter()
                .map(|file| file.content.as_str())
                .collect::<Vec<_>>(),
            ["root", "child"]
        );
    }
}
