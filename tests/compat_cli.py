"""CLI/RPC/PTY contract checks against a local OpenAI-compatible SSE server.

Run with: python3 tests/compat_cli.py target/debug/pi-rust
"""
import fcntl
import http.server
import json
import os
from pathlib import Path
import pty
import queue
import re
import select
import struct
import subprocess
import sys
import tempfile
import termios
import threading
import time
import unittest

BINARY = Path(sys.argv.pop(1)).resolve()
TIMEOUT = 10


class ModelHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.put((self.path, dict(self.headers), request))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        text = request["messages"][-1].get("content", "")
        if text == "hold":
            self.server.unblock.wait(TIMEOUT)
        tool_result = any(message["role"] == "tool" for message in request["messages"])
        chunks = [{"choices": [{"delta": {"content": "answer <tag>"}}]}]
        if text == "table":
            chunks = [{"choices": [{"delta": {"content": (
                "## 工具\n\n| 工具 | 用途 |\n| --- | --- |\n"
                "| `read` | 读取文件 |\n| `write` | 写入文件 |"
            )}}]}]
        if text == "tools" and not tool_result:
            chunks = [
                {"choices": [{"delta": {"reasoning_content": "plan"}}]},
                {"choices": [{"delta": {"content": "read"}}]},
                {"choices": [{"delta": {"tool_calls": [
                    {"index": 0, "id": "call_a", "function": {"name": "read", "arguments": '{"path":'}},
                    {"index": 1, "id": "call_b", "function": {"name": "read", "arguments": '{"path":'}},
                ]}}]},
                {"choices": [{"delta": {"reasoning_content": " again", "content": " files"}}]},
                {"choices": [{"delta": {"tool_calls": [
                    {"index": 0, "function": {"arguments": '"a.txt"}'}},
                    {"index": 1, "function": {"arguments": '"b.txt"}'}},
                ]}, "finish_reason": "tool_calls"}]},
            ]
        chunks.append({"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}})
        try:
            for chunk in chunks:
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
        except (BrokenPipeError, ConnectionResetError):
            pass


class Compat(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)
        self.agent = self.dir / "agent"
        self.agent.mkdir()
        (self.dir / "a.txt").write_text("alpha")
        (self.dir / "b.txt").write_text("beta")
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), ModelHandler)
        server.requests = queue.Queue()
        server.unblock = threading.Event()
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.server = server
        self.endpoint = f"http://127.0.0.1:{server.server_port}/v1"
        self.common = [
            BINARY, "--cwd", self.dir, "--agent-dir", self.agent, "--no-context-files", "--approve"
        ]
        self.config = [
            *self.common, "--provider", "openai-compatible", "--model", "local",
            "--base-url", self.endpoint,
        ]

    def rpc(self, args=None):
        child = subprocess.Popen(
            [*(args or self.config), "--mode", "rpc"],
            cwd=self.dir, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        def cleanup():
            if child.poll() is None:
                child.kill()
            child.communicate(timeout=TIMEOUT)
        self.addCleanup(cleanup)
        lines = queue.Queue()
        def reader():
            for line in child.stdout:
                lines.put(line)
            lines.put(None)
        threading.Thread(target=reader, daemon=True).start()
        return child, lines

    def send(self, child, kind, **fields):
        child.stdin.write((json.dumps({"type": kind, **fields}) + "\n").encode())
        child.stdin.flush()

    def until(self, lines, predicate):
        result = []
        deadline = time.monotonic() + TIMEOUT
        while time.monotonic() < deadline:
            line = lines.get(timeout=max(0.01, deadline - time.monotonic()))
            self.assertIsNotNone(line, result)
            self.assertNotIn(b"\r", line)
            result.append(json.loads(line))
            if predicate(result[-1]):
                return result
        self.fail(result)

    def response(self, child, lines, kind, **fields):
        self.send(child, kind, id=kind, **fields)
        return self.until(lines, lambda event: event.get("id") == kind)[-1]

    def test_rpc_stream_queue_and_export(self):
        child, lines = self.rpc()
        self.send(child, "prompt", id="work", message="tools")
        events = self.until(lines, lambda event: event["type"] == "agent_settled")
        self.assertEqual(events[0]["id"], "work")
        self.assertEqual(events[0]["data"]["disposition"], "started")
        deltas = [event for event in events if event["type"] == "message_update"]
        self.assertTrue(all(set(event) == {"type", "usage", "assistantMessageEvent"} for event in deltas))
        updates = [event["assistantMessageEvent"] for event in deltas]
        self.assertIn({"type": "thinking_delta", "contentIndex": 0, "delta": "plan"}, updates)
        self.assertIn({"type": "text_delta", "contentIndex": 1, "delta": "read"}, updates)
        self.assertIn({"type": "thinking_delta", "contentIndex": 0, "delta": " again"}, updates)
        self.assertIn({"type": "text_delta", "contentIndex": 1, "delta": " files"}, updates)
        starts = [event for event in updates if event["type"] == "toolcall_start"]
        self.assertEqual([(event["id"], event["contentIndex"]) for event in starts],
                         [("call_a", 2), ("call_b", 3)])
        for index, filename in [(2, "a.txt"), (3, "b.txt")]:
            args = "".join(event["delta"] for event in updates
                           if event["type"] == "toolcall_delta" and event["contentIndex"] == index)
            self.assertEqual(json.loads(args), {"path": filename})
        self.assertTrue(any(event["usage"]["totalTokens"] == 5 for event in deltas))
        results = [event["result"]["content"][0]["text"]
                   for event in events if event["type"] == "tool_execution_end"]
        self.assertEqual(sorted(results), ["alpha", "beta"])
        export = self.dir / "transcript.html"
        self.assertTrue(self.response(child, lines, "export_html", outputPath=str(export))["success"])
        self.assertIn("answer &lt;tag&gt;", export.read_text())
        current = self.response(child, lines, "get_state")["data"]["sessionFile"]
        self.assertTrue(self.response(child, lines, "switch_session", sessionPath=current)["success"])
        transcript = self.response(child, lines, "get_messages")["data"]["messages"]
        self.assertEqual(sum(message["role"] == "toolResult" for message in transcript), 2)

        self.response(child, lines, "prompt", message="hold")
        self.assertEqual(self.response(child, lines, "prompt", message="a", streamingBehavior="steer")["data"],
                         {"disposition": "queued"})
        self.assertEqual(self.response(child, lines, "follow_up", message="b")["data"],
                         {"disposition": "queued"})
        self.assertTrue(self.response(child, lines, "abort")["success"])
        self.assertEqual(self.response(child, lines, "clear_queue")["data"],
                         {"steering": ["a"], "followUp": ["b"]})

    def test_custom_registry_and_json(self):
        (self.agent / "models.json").write_text(json.dumps({"providers": {"local": {
            "baseUrl": self.endpoint, "api": "openai-completions", "apiKey": "mock-key",
            "headers": {"X-Mock": "local-test"},
            "models": [{"id": "intranet/foo", "reasoning": True, "maxTokens": 1234},
                       {"id": "intranet/bar", "reasoning": True, "maxTokens": 500}],
        }}}))
        listed = subprocess.check_output([*self.common, "--list-models", "intranet"], text=True)
        self.assertIn("intranet/foo", listed)
        output = subprocess.check_output(
            [*self.common, "--model", "local/intranet/f*:high", "--mode", "json", "hello"],
            cwd=self.dir, timeout=TIMEOUT,
        )
        events = [json.loads(line) for line in output.splitlines()]
        self.assertTrue(any(event["type"] == "message_update" and "assistantMessageEvent" in event
                            for event in events))
        endpoint, headers, request = self.server.requests.get(timeout=TIMEOUT)
        self.assertEqual(endpoint, "/v1/chat/completions")
        lowered = {key.lower(): value for key, value in headers.items()}
        self.assertEqual(lowered["authorization"], "Bearer mock-key")
        self.assertEqual(lowered["x-mock"], "local-test")
        self.assertEqual(request["reasoning_effort"], "high")
        self.assertEqual(request["max_tokens"], 1234)
        child, lines = self.rpc([*self.common, "--continue"])
        restored = self.response(child, lines, "get_state")["data"]
        self.assertEqual(restored["model"]["id"], "intranet/foo")
        self.assertEqual(restored["thinkingLevel"], "high")
        selected = self.response(child, lines, "set_model", provider="local", modelId="intranet/bar")
        self.assertEqual(selected["data"]["id"], "intranet/bar")
        self.send(child, "prompt", id="switched", message="next")
        self.until(lines, lambda event: event["type"] == "agent_settled")
        _, _, request = self.server.requests.get(timeout=TIMEOUT)
        self.assertEqual(request["model"], "intranet/bar")
        self.assertEqual(request["max_tokens"], 500)

    def test_session_lookup_fork_and_branch(self):
        sessions = self.agent / "sessions"
        sessions.mkdir()
        def fixture(path, session_id):
            values = [
                {"type": "session", "version": 3, "id": session_id,
                 "cwd": str(self.dir / "removed"), "timestamp": "2025-01-01T00:00:00Z"},
                {"type": "message", "id": "aa", "parentId": None, "timestamp": "2025-01-01T00:00:00Z",
                 "message": {"role": "user", "content": [{"type": "text", "text": "root"}], "timestamp": 0}},
                {"type": "message", "id": "bb", "parentId": "aa", "timestamp": "2025-01-01T00:00:01Z",
                 "message": {"role": "user", "content": [{"type": "text", "text": "leaf"}], "timestamp": 1}},
            ]
            path.write_text("".join(json.dumps(value) + "\n" for value in values))
        original = sessions / "first.jsonl"
        fixture(original, "shared-first")
        fixture(sessions / "second.jsonl", "shared-second")
        original_bytes = original.read_bytes()
        for selector, error in [("shared-", "ambiguous session ID"), ("shared-fi", "Session cwd does not exist")]:
            failed = subprocess.run([*self.config, "--session", selector, "--mode", "rpc"],
                                    input=b"", capture_output=True, timeout=TIMEOUT)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn(error, failed.stderr.decode())
        child, lines = self.rpc([*self.config, "--fork", "shared-fi"])
        state = self.response(child, lines, "get_state")["data"]
        fork = Path(state["sessionFile"])
        header = json.loads(fork.read_text().splitlines()[0])
        self.assertEqual(header["cwd"], str(self.dir))
        self.assertNotEqual(header["id"], "shared-first")
        self.assertEqual(original.read_bytes(), original_bytes)
        self.assertFalse(self.response(child, lines, "switch_session", sessionPath=str(original))["success"])
        tree = self.response(child, lines, "get_tree")["data"]
        self.assertEqual(tree["leafId"], "bb")
        self.assertTrue(self.response(child, lines, "navigate_tree", entryId="aa", summarize=True)["success"])
        entries = self.response(child, lines, "get_entries")["data"]["entries"]
        self.assertEqual(entries[-1]["type"], "branch_summary")
        self.assertEqual(entries[-1]["parentId"], "aa")

    def terminal(self, args=None):
        master, slave = pty.openpty()
        self.addCleanup(os.close, slave)
        self.addCleanup(os.close, master)
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 100, 0, 0))
        before = termios.tcgetattr(slave)
        child = subprocess.Popen(args or self.config, cwd=self.dir, stdin=slave, stdout=slave, stderr=slave)
        def cleanup():
            if child.poll() is None:
                child.kill()
                child.wait(timeout=TIMEOUT)
        self.addCleanup(cleanup)

        chunks = queue.Queue()
        stopped = threading.Event()
        def drain_output():
            while not stopped.is_set():
                if select.select([master], [], [], 0.05)[0]:
                    chunks.put(os.read(master, 65536))
        reader = threading.Thread(target=drain_output, daemon=True)
        reader.start()
        def stop_reader():
            stopped.set()
            reader.join(timeout=TIMEOUT)
        self.addCleanup(stop_reader)

        def read_until(needle):
            deadline = time.monotonic() + TIMEOUT
            data = b""
            while needle not in data and time.monotonic() < deadline:
                try:
                    data += chunks.get(timeout=max(0, deadline - time.monotonic()))
                except queue.Empty:
                    break
            self.assertIn(needle, data)
            return data

        return child, master, slave, before, read_until

    def test_terminal_missing_cwd_choices(self):
        original = self.dir / "old.jsonl"
        header = {"type": "session", "version": 3, "id": "original",
                  "cwd": str(self.dir / "removed"), "timestamp": "2025-01-01T00:00:00Z"}
        entry = {"type": "message", "id": "aa", "parentId": None,
                 "timestamp": "2025-01-01T00:00:00Z",
                 "message": {"role": "user", "content": "prior text", "timestamp": 0}}
        original.write_text(json.dumps(header) + "\n" + json.dumps(entry) + "\n")
        child, master, _, _, read_until = self.terminal([*self.config, "--session", original])
        read_until(b"3  Cancel")
        os.write(master, b"3\n")
        self.assertEqual(child.wait(timeout=TIMEOUT), 0)
        self.assertEqual(json.loads(original.read_text().splitlines()[0]), header)

        child, master, _, _, read_until = self.terminal([*self.config, "--session", original])
        read_until(b"3  Cancel")
        os.write(master, b"1\n")
        read_until(b"pi> ")
        os.write(master, b"resumed\r")
        _, _, request = self.server.requests.get(timeout=TIMEOUT)
        self.assertIn("prior text", [message.get("content") for message in request["messages"]])
        read_until(b"answer <tag>")
        os.write(master, b"/exit\r")
        self.assertEqual(child.wait(timeout=TIMEOUT), 0)
        self.assertEqual(json.loads(original.read_text().splitlines()[0]), header)

    def test_terminal_edit_stream_abort_and_restore(self):
        child, master, slave, before, read_until = self.terminal()
        read_until(b"pi> ")
        os.write(master, b"helo\x1b[Dl\r")
        read_until(b"answer <tag>")
        _, _, request = self.server.requests.get(timeout=TIMEOUT)
        self.assertEqual(request["messages"][-1]["content"], "hello")
        os.write(master, b"hold\r")
        self.server.requests.get(timeout=TIMEOUT)
        os.write(master, b"\x03")
        read_until(b"Aborted")
        os.write(master, b"\x1b[A")
        read_until(b"hold")
        os.write(master, b"\x1b")
        time.sleep(0.1)
        os.write(master, b"/exit\r")
        self.assertEqual(child.wait(timeout=TIMEOUT), 0)
        self.assertEqual(termios.tcgetattr(slave), before)

    def test_terminal_renders_markdown_table(self):
        child, master, _, _, read_until = self.terminal()
        read_until(b"pi> ")
        os.write(master, b"table\r")
        screen = read_until("┘".encode()).decode()
        screen = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", screen)
        rows = [line for line in screen.splitlines() if line.startswith("│")]
        self.assertEqual(rows, [
            "│ 工具  │ 用途     │",
            "│ read  │ 读取文件 │",
            "│ write │ 写入文件 │",
        ])
        os.write(master, b"/exit\r")
        self.assertEqual(child.wait(timeout=TIMEOUT), 0)

        printed = subprocess.run([*self.config, "table"], capture_output=True, check=True).stdout
        self.assertIn(b"| `read` |", printed)
        self.assertNotIn(b"\x1b[", printed)


if __name__ == "__main__":
    unittest.main()
