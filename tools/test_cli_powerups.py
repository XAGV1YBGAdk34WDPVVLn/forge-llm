#!/usr/bin/env python3
"""Deterministic tests for Track 2 CLI power-ups: /diff+/undo checkpoints, parallel subagents, and MCP stdio client."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from nk_cli.checkpoints import TurnCheckpointer
from nk_cli.mcp_client import McpManager
from nk_cli.skills import AgentRegistry, SkillRegistry
from nk_cli.subagent import run_parallel_subagents


MOCK_MCP_SERVER = r"""
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req.get("id")
    method = req.get("method")
    if rid is None:
        continue
    if method == "initialize":
        res = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "mock"}}
    elif method == "tools/list":
        res = {"tools": [{"name": "echo", "description": "Echo text", "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}}}]}
    elif method == "tools/call":
        args = (req.get("params") or {}).get("arguments") or {}
        res = {"content": [{"type": "text", "text": "ECHO:" + str(args.get("text", ""))}]}
    else:
        res = {}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": res}) + "\n")
    sys.stdout.flush()
"""


class TestCliPowerups(unittest.TestCase):
    def test_git_checkpoints_diff_and_undo(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nk_cp_test_") as tmp:
            ws = Path(tmp)
            subprocess.run(["git", "init"], cwd=tmp, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "t@t.local"], cwd=tmp, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp, check=True, capture_output=True)
            f = ws / "app.py"
            f.write_text("x = 1\n", encoding="utf-8")
            subprocess.run(["git", "add", "app.py"], cwd=tmp, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=tmp, check=True, capture_output=True)

            cp = TurnCheckpointer(ws)
            self.assertTrue(cp.enabled)
            snap = cp.snapshot("edit app.py")
            self.assertIsNotNone(snap)

            # Simulate agent editing app.py and creating a new file
            f.write_text("x = 2\ny = 3\n", encoding="utf-8")
            new_f = ws / "extra.txt"
            new_f.write_text("temp", encoding="utf-8")

            diff_out = cp.colorized_diff(since_last_turn=True)
            self.assertIn("+x = 2", diff_out)
            self.assertIn("-x = 1", diff_out)

            ok, msg = cp.undo_last_turn()
            self.assertTrue(ok, msg)
            self.assertEqual(f.read_text(encoding="utf-8"), "x = 1\n")
            self.assertFalse(new_f.exists(), "newly created untracked file should be removed on /undo")

    def test_parallel_subagents_concurrent_with_statusbar_chips(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nk_par_test_") as tmp:
            ws = Path(tmp)
            skills = SkillRegistry(ws)
            agents = AgentRegistry(ws)

            events_lock = threading.Lock()
            started_ids: list[str] = []
            finished_ids: list[str] = []

            class _SpySB:
                enabled = True
                def start_task(self, tid: str, _label: str) -> None:
                    with events_lock:
                        started_ids.append(tid)
                def update_task(self, _tid: str, _label: str) -> None:
                    pass
                def finish_task(self, tid: str) -> None:
                    with events_lock:
                        finished_ids.append(tid)

            def _mock_complete(model, messages, tools, max_tokens, temp, **kwargs):
                time.sleep(0.05)
                prompt = str(messages[-1].get("content", ""))
                return f"done:{prompt}", [], {}, {}

            results = run_parallel_subagents(
                workspace=ws,
                tasks=[
                    ("research", "task-alpha"),
                    ("review", "task-beta"),
                    ("research", "task-gamma"),
                ],
                active_model="mock-model",
                agent_registry=agents,
                skill_registry=skills,
                completion_fn=_mock_complete,
                statusbar=_SpySB(),
            )
            self.assertEqual(len(results), 3)
            self.assertIn("done:task-alpha", results[0][2])
            self.assertIn("done:task-beta", results[1][2])
            self.assertIn("done:task-gamma", results[2][2])
            self.assertEqual(set(started_ids), {"sub:research#1", "sub:review#2", "sub:research#3"})
            self.assertEqual(set(finished_ids), {"sub:research#1", "sub:review#2", "sub:research#3"})

    def test_mcp_stdio_client_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nk_mcp_test_") as tmp:
            srv_py = Path(tmp) / "mock_mcp.py"
            srv_py.write_text(MOCK_MCP_SERVER, encoding="utf-8")
            cfg_path = Path(tmp) / "mcp.json"
            cfg_path.write_text(
                json.dumps({"mcpServers": {"mock": {"command": sys.executable, "args": [str(srv_py)]}}}),
                encoding="utf-8",
            )
            mgr = McpManager(config_path=cfg_path)
            try:
                notes = mgr.load_and_connect()
                self.assertTrue(any("mock: 1 tools" in n for n in notes), notes)
                tools = mgr.openai_tools()
                self.assertEqual(len(tools), 1)
                self.assertEqual(tools[0]["function"]["name"], "mcp__mock__echo")
                self.assertTrue(mgr.handles_tool("mcp__mock__echo"))
                out = mgr.execute("mcp__mock__echo", {"text": "nulkast-v2"})
                self.assertEqual(out, "ECHO:nulkast-v2")
            finally:
                mgr.close_all()


if __name__ == "__main__":
    unittest.main()
