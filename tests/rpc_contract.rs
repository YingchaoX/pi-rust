use std::io::Write;
use std::process::{Command, Stdio};

use serde_json::Value;

#[test]
fn rpc_uses_clean_lf_jsonl_and_correlates_ids() {
    let agent_dir = tempfile::tempdir().unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_pi-rust"))
        .args([
            "--mode",
            "rpc",
            "--provider",
            "openai-compatible",
            "--model",
            "local-model",
            "--base-url",
            "http://127.0.0.1:1/v1",
            "--ephemeral",
            "--approve",
            "--no-context-files",
            "--agent-dir",
        ])
        .arg(agent_dir.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let commands = [
        serde_json::json!({"id":"state-1","type":"get_state"}),
        serde_json::json!({"id":"commands-1","type":"get_commands"}),
        serde_json::json!({"id":"steer-1","type":"steer","message":"idle"}),
        serde_json::json!({"id":"image-1","type":"prompt","message":"x","images":[{"type":"image","data":"x","mimeType":"image/png"}]}),
        serde_json::json!({"id":"export-1","type":"export_html"}),
    ];
    {
        let stdin = child.stdin.as_mut().unwrap();
        for command in commands {
            writeln!(stdin, "{}", serde_json::to_string(&command).unwrap()).unwrap();
        }
    }
    drop(child.stdin.take());
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.stderr.is_empty(),
        "RPC diagnostics leaked for valid commands: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(!output.stdout.contains(&b'\r'));
    assert!(output.stdout.ends_with(b"\n"));
    let responses = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .filter(|line| line["type"] == "response")
        .collect::<Vec<_>>();
    assert_eq!(responses.len(), 5);
    for (response, id) in
        responses
            .iter()
            .zip(["state-1", "commands-1", "steer-1", "image-1", "export-1"])
    {
        assert_eq!(response["type"], "response");
        assert_eq!(response["id"], id);
    }
    assert_eq!(responses[0]["success"], true);
    assert_eq!(responses[1]["data"]["commands"], serde_json::json!([]));
    assert_eq!(responses[2]["data"]["disposition"], "queued");
    assert!(responses[3]["error"].as_str().unwrap().contains("image"));
    assert_eq!(responses[4]["success"], false);
}
