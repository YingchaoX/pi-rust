use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use clap::Parser;
use serde_json::json;
use sha2::{Digest, Sha256};

use pi_rust::model::ModelCatalog;

#[derive(Debug, Parser)]
struct Args {
    #[arg(long, default_value = "../pi")]
    pi_dir: PathBuf,
    #[arg(long, default_value = "data/models.json")]
    output: PathBuf,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let pi_dir = args.pi_dir.canonicalize().context("resolve Pi checkout")?;
    let generator = pi_dir.join("packages/ai/scripts/generate-models.ts");
    if !generator.is_file() {
        bail!("Pi model generator not found at {}", generator.display());
    }
    let temp = std::env::temp_dir().join(format!("pi-rust-models-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&temp)?;
    let status = Command::new("node")
        .arg(&generator)
        .arg("--json-only")
        .arg("--json-output")
        .arg(&temp)
        .arg("--pretty")
        .current_dir(&pi_dir)
        .status()
        .context("run Pi model generator")?;
    if !status.success() {
        bail!("Pi model generator exited with {status}");
    }
    let generated = std::fs::read(temp.join("models.json"))?;
    let catalog: ModelCatalog =
        serde_json::from_slice(&generated).context("validate generated catalog")?;
    let count = catalog
        .values()
        .map(std::collections::BTreeMap::len)
        .sum::<usize>();
    if count == 0 {
        bail!("generated model catalog is empty");
    }
    if let Some(parent) = args.output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut stable = serde_json::to_vec_pretty(&catalog)?;
    stable.push(b'\n');
    std::fs::write(&args.output, &stable)?;
    let commit = git_commit(&pi_dir).unwrap_or_else(|| "unknown".into());
    let digest = format!("{:x}", Sha256::digest(&stable));
    let metadata = json!({
        "sourceCommit": commit,
        "generatedAt": chrono::Utc::now().to_rfc3339(),
        "sha256": digest,
        "modelCount": count,
    });
    std::fs::write(
        args.output.with_extension("meta.json"),
        serde_json::to_vec_pretty(&metadata)?,
    )?;
    let _ = std::fs::remove_dir_all(&temp);
    println!("generated {count} models at {}", args.output.display());
    Ok(())
}

fn git_commit(directory: &Path) -> Option<String> {
    let output = Command::new("git")
        .arg("rev-parse")
        .arg("HEAD")
        .current_dir(directory)
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}
