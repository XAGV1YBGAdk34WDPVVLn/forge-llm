#!/usr/bin/env python3
"""ForgeLLM 5-Layer Automated Test Harness.

Zero external dependencies (Python 3 stdlib only).
Validates architecture invariants, Rust unit/SIMD parity, live HTTP/SSE/OpenAI/Ollama
API contracts (including <2s time-to-first-SSE-event to prevent silent hangs!),
CLI workspace/document tools + path-escape security, and optional live benchmarks.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import forge_context  # noqa: E402
import forge_shell  # noqa: E402
import forge_tools  # noqa: E402

SERVER_URL = "http://127.0.0.1:8205"


def run_step(name: str, fn) -> tuple[bool, str, float]:
    t0 = time.perf_counter()
    try:
        detail = fn()
        return True, str(detail), (time.perf_counter() - t0) * 1000.0
    except Exception as e:
        return False, f"{type(e).__name__}: {e}", (time.perf_counter() - t0) * 1000.0


def test_layer1_arch_qa() -> str:
    res = subprocess.run(["python3", str(ROOT / "tools/forge_dev.py"), "qa"], capture_output=True, text=True)
    if res.returncode != 0:
        raise AssertionError(res.stdout + res.stderr)
    data = json.loads(res.stdout)
    assert data["status"] == "PASS", data
    return "DAG, SAFETY comments, zero-CDN, fixtures, skills/subagents PASS"


def test_layer2_rust_tests() -> str:
    res = subprocess.run(
        ["docker", "compose", "run", "--rm", "forge-dev", "bash", "-c",
         "cargo test --workspace && cargo clippy --workspace --all-targets -- -D warnings"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise AssertionError(res.stderr[-1000:] or res.stdout[-1000:])
    return "cargo test --workspace & clippy -D warnings PASS"


def test_layer3_http_and_sse() -> str:
    # Basic endpoints
    with urllib.request.urlopen(f"{SERVER_URL}/", timeout=5) as r:
        assert r.status == 200 and "ForgeLLM" in r.read().decode()
    with urllib.request.urlopen(f"{SERVER_URL}/api/diagnostics", timeout=5) as r:
        diag = json.loads(r.read().decode())
        assert diag["status"] == "ok" and diag["backend"]["threads"] >= 1
    with urllib.request.urlopen(f"{SERVER_URL}/api/discover", timeout=15) as r:
        disc = json.loads(r.read().decode())
        assert disc["count"] > 0, "discover catalog empty"
    with urllib.request.urlopen(f"{SERVER_URL}/api/jobs", timeout=5) as r:
        jobs = json.loads(r.read().decode())
        assert "active" in jobs and "jobs" in jobs
    with urllib.request.urlopen(f"{SERVER_URL}/v1/models", timeout=5) as r:
        models = json.loads(r.read().decode()).get("data", [])

    if not models:
        return f"HTTP/diag/discover({disc['count']})/jobs PASS (no model installed for SSE test)"

    model_id = models[0]["id"]
    # Verify <2s time-to-first-SSE-event (anti-silent-hang gate!) + prefill progress + [DONE]
    req = urllib.request.Request(
        f"{SERVER_URL}/v1/chat/completions",
        data=json.dumps({
            "model": model_id,
            "messages": [{"role": "user", "content": "Say hi in 2 words."}],
            "tools": forge_tools.AGENT_TOOLS[:2],
            "max_tokens": 12,
            "temperature": 0.0,
            "stream": True,
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_event_ms = None
    saw_prefill = False
    saw_token = False
    saw_done = False
    with urllib.request.urlopen(req, timeout=120) as r:
        assert "text/event-stream" in r.headers.get("Content-Type", "")
        for raw in r:
            s = raw.decode("utf-8", errors="replace").strip()
            if not s.startswith("data:"):
                continue
            if first_event_ms is None:
                first_event_ms = (time.perf_counter() - t0) * 1000.0
            payload = s[5:].strip()
            if payload == "[DONE]":
                saw_done = True
                break
            obj = json.loads(payload)
            if obj.get("forge_status", {}).get("phase") == "prefill":
                saw_prefill = True
            if (obj.get("choices") or [{}])[0].get("delta", {}).get("content"):
                saw_token = True

    assert first_event_ms is not None and first_event_ms < 2000.0, f"First SSE event too slow: {first_event_ms} ms"
    assert saw_prefill, "Missing prefill progress SSE events"
    assert saw_token and saw_done, "Missing streamed tokens or [DONE]"
    return f"HTTP + SSE PASS (first_event={first_event_ms:.0f}ms, prefill_progress=ok, model={model_id})"


def test_layer4_cli_and_workspace_tools() -> str:
    with tempfile.TemporaryDirectory() as td:
        ws = Path(td)
        wt = forge_tools.WorkspaceTools(ws, auto_approve_shell=True)

        # Security: path traversal & non-HTTP web_fetch schemes MUST be blocked
        esc = wt.execute("read_file", {"path": "../../etc/passwd"})
        assert "escapes workspace" in esc, f"Path escape not blocked: {esc}"
        bad_url = wt.execute("web_fetch", {"url": "file:///etc/passwd"})
        assert "only allows http://" in bad_url, f"file:// scheme not blocked: {bad_url}"

        # Built-in `web_fetch` (JSON + json_path + HTML strip) & Python `jq` fallback shim
        import http.server
        import threading

        class _MockHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/eth":
                    body = json.dumps({"market_data": {"market_cap": {"usd": 176001226239}}}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    body = b"<html><style>x{}</style><body><h1>Hello</h1><p>World</p></body></html>"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(body)
            def log_message(self, *_):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), _MockHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            wf_json = wt.execute("web_fetch", {"url": f"http://127.0.0.1:{port}/eth", "json_path": "market_data.market_cap.usd"})
            assert "176001226239" in wf_json, wf_json
            wf_html = wt.execute("web_fetch", {"url": f"http://127.0.0.1:{port}/page"})
            assert "Hello World" in wf_html and "<style>" not in wf_html, wf_html
            # Verify jq fallback shim directly (works identically even if host lacks `jq`)
            shim_dir = forge_tools._build_jq_shim_dir()
            shim_res = subprocess.run(
                [f"{shim_dir}/jq", "-r", ".market_data.market_cap.usd"],
                input=json.dumps({"market_data": {"market_cap": {"usd": 176001226239}}}),
                capture_output=True,
                text=True,
                timeout=5,
            )
            assert shim_res.returncode == 0 and shim_res.stdout.strip() == "176001226239", shim_res
        finally:
            srv.shutdown()
            srv.server_close()

        # Coding + Document + Shell + Undo
        wt.execute("write_file", {"path": "src/app.py", "content": "def compute():\n    x = 1\n    return x\nprint(compute())\n"})
        wt.execute("edit_file", {"path": "src/app.py", "target": "x = 1", "replacement": "x = 42"})
        hits = wt.execute("grep_search", {"pattern": "42"})
        assert "src/app.py:2:" in hits, hits
        out = wt.execute("run_command", {"command": "python3 src/app.py"})
        assert "42" in out, out
        wt.execute("create_document", {"path": "docs/spec.md", "title": "Spec", "format": "md", "content": "Hello"})
        wt.execute("create_document", {"path": "docs/report.html", "title": "Report", "format": "html", "content": "<p>OK</p>"})
        assert (ws / "docs/spec.md").exists() and (ws / "docs/report.html").exists()
        wt.undo_last()
        assert not (ws / "docs/report.html").exists(), "Undo failed"

        # Repo map + pinned rules
        (ws / "FORGE.md").write_text("Never delete prod DB.", encoding="utf-8")
        rmap = forge_context.build_repo_map(ws)
        assert "src/app.py" in rmap and "compute" in rmap, f"Repo map missed symbol: {rmap}"
        rules = forge_context.load_project_rules(ws)
        assert rules and "Never delete prod DB" in rules, rules

        # Multi-tier compaction: prefix-pinning, WorkingSet dedup, structured 7-section handoff, FTS5 recall
        db_path = ws / "sessions.db"
        cm = forge_context.ContextManager(ws, db_path=db_path, context_window=600, reserve_tokens=150, keep_recent_msgs=2)
        wt_ctx = forge_tools.WorkspaceTools(ws, auto_approve_shell=True, context_manager=cm)
        sid = cm.session_id
        sys_prompt = "You are Forge, a concise local coding agent."

        # Dynamic context sync
        cm.sync_context_window(16384)
        assert cm.context_window == 16384 and cm.reserve_tokens == 2048
        cm.context_window = 600
        cm.reserve_tokens = 150

        # WorkingSet file-read deduplication + lossless FTS5 recall needle + error->fix capture
        t_first_read = cm.append(
            "tool",
            "UNIQUE_NEEDLE_9942\n" + ("old_content_line " * 40),
            tool_name="read_file",
            tool_path="src/app.py",
        )
        cm.append("user", "Never commit credentials or secrets to git.")
        cm.append("tool", "Exit code: 1\nAssertionError: broken_widget failed", tool_name="run_command")
        cm.append("tool", "Edited src/app.py successfully.", tool_name="edit_file", tool_path="src/app.py")
        # Older read_file(src/app.py) MUST be automatically superseded!
        assert str(cm.active_messages[0]["content"]).startswith("[superseded turn #"), cm.active_messages[0]
        cm.append("tool", "Exit code: 0\nPASS all tests", tool_name="run_command")
        for i in range(4):
            cm.append("user", f"Step {i}: inspect src/app.py")
            cm.append("tool", "LINE " + ("abcdef0123456789 " * 30) + f" step={i}", tool_name="grep_search")
            cm.append("assistant", f"Completed step {i}.")

        sys_before = cm.build_request_messages(sys_prompt)[0]["content"]
        # Simulate high server-reported token count and verify `/shake` clears stale `last_prompt_tokens`!
        cm.last_prompt_tokens = 590
        assert cm.needs_auto_compact(sys_prompt)
        pruned, saved_shake = cm.shake(keep_last_n=2)
        assert pruned >= 3 and saved_shake > 100, f"Shake failed: pruned={pruned}, saved={saved_shake}"
        assert cm.last_prompt_tokens is None, "shake() must clear stale last_prompt_tokens!"
        res = cm.compact(files_touched=wt.files_touched)
        assert res["compacted"] and res["tokens_after"] < res["tokens_before"], res
        summary = cm.compaction_summary or ""
        assert "src/app.py" in summary, summary
        assert "## 3. Errors & Fixes" in summary and "AssertionError" in summary, summary
        assert "## 5. Constraints & Commitments" in summary and "Never commit" in summary, summary

        # Multi-round compaction (Round 2 & 3): early constraints & errors survive with ZERO nested `## 0.` headers!
        cm.append("tool", "Exit code: 1\nRuntimeError: transient_net_err", tool_name="run_command")
        for j in range(3):
            cm.append("user", f"Round 0 follow-up {j}")
            cm.append("assistant", f"Handled round 0 step {j}.")
        assert cm.compact(files_touched=wt.files_touched)["compacted"]
        assert "UNRESOLVED:" in (cm.compaction_summary or "")
        # Round 2 fixes the unresolved error and passes tests -> UNRESOLVED must auto-resolve!
        cm.append("tool", "Exit code: 0\nPASS", tool_name="run_command")
        for j in range(3):
            cm.append("user", f"Round 1 follow-up {j}")
            cm.append("assistant", f"Handled round 1 step {j}.")
        assert cm.compact(files_touched=wt.files_touched)["compacted"]
        s_multi = cm.compaction_summary or ""
        assert "## 0." not in s_multi, f"Unexpected nested carryover header: {s_multi}"
        assert "Never commit" in s_multi and "AssertionError" in s_multi, f"Multi-round lost early state: {s_multi}"
        assert "UNRESOLVED:" not in s_multi and "resolved later" in s_multi, f"Stale UNRESOLVED not cleared: {s_multi}"
        st_snap = cm.stats(sys_prompt)
        assert st_snap["prefix_pinned"] and st_snap["compactions"] == 3 and st_snap["dedup_saved_tokens"] > 0

        # Prefix-Pinned Compaction invariant: system message[0] MUST stay byte-for-byte identical!
        req_after = cm.build_request_messages(sys_prompt)
        assert req_after[0]["role"] == "system" and req_after[0]["content"] == sys_before, "System prefix mutated!"
        assert "Prior Session Checkpoint" in req_after[1]["content"]

        # Lossless FTS5 recall tools (`search_history` + tolerant `#ID` & `offset` in `read_turn`)!
        hits = wt_ctx.execute("search_history", {"query": "UNIQUE_NEEDLE_9942"})
        assert f"turn #{t_first_read}" in hits, f"FTS5 search missed compacted turn: {hits}"
        exact = wt_ctx.execute("read_turn", {"turn_id": f"#{t_first_read}", "offset": 0})
        assert "UNIQUE_NEEDLE_9942" in exact, f"read_turn missed verbatim content: {exact}"

        # Non-destructive resume + structured state persistence + export
        cm2 = forge_context.ContextManager(ws, db_path=db_path, keep_recent_msgs=2)
        assert cm2.resume_session(sid) and cm2.compaction_summary is not None
        assert any("Never commit" in c for c in cm2.structured_state["constraints"])
        exported = cm2.export_markdown(ws / "export.md")
        assert exported == 31, f"Expected all 31 raw messages preserved, got {exported}"

    # CLI direct commands
    for cmd in [["forge", "status"], ["forge", "diag"], ["forge", "opencode-config"]]:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        assert r.returncode == 0, f"{cmd} failed: {r.stderr}"
    return "WorkspaceTools, path-escape, repo-map, /shake, /compact, SQLite WAL sessions & CLI PASS"


def test_layer5_bench() -> str:
    with urllib.request.urlopen(f"{SERVER_URL}/v1/models", timeout=5) as r:
        models = json.loads(r.read().decode()).get("data", [])
    if not models:
        return "Skipped (no model installed)"
    model_id = models[0]["id"]
    req = urllib.request.Request(
        f"{SERVER_URL}/api/bench",
        data=json.dumps({"model": model_id, "gen_tokens": 12}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        b = json.loads(r.read().decode())
    assert b["decode_tok_s"] > 0 and b["prefill_tok_s"] > 0, b
    return f"prefill={b['prefill_tok_s']} tok/s | decode={b['decode_tok_s']} tok/s | bw={b['eff_bw_gbs']} GB/s"


def main() -> int:
    p = argparse.ArgumentParser(description="ForgeLLM 5-Layer Automated Test Harness")
    p.add_argument("--skip-rust", action="store_true", help="Skip Docker cargo test/clippy layer")
    p.add_argument("--with-bench", action="store_true", help="Include live /api/bench speed gate")
    args = p.parse_args()

    layers = [("Layer 1: Architecture & QA Gate", test_layer1_arch_qa)]
    if not args.skip_rust:
        layers.append(("Layer 2: Rust Unit, SIMD Parity & Clippy", test_layer2_rust_tests))
    layers.extend([
        ("Layer 3: Live HTTP, SSE & Anti-Hang Prefill Gate", test_layer3_http_and_sse),
        ("Layer 4: CLI, Workspace Tools & Security Gate", test_layer4_cli_and_workspace_tools),
    ])
    if args.with_bench:
        layers.append(("Layer 5: Live Inference Speed Benchmark", test_layer5_bench))

    failures = 0
    for title, fn in layers:
        ok, detail, ms = run_step(title, fn)
        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] {title} ({ms:.0f} ms)\n       {detail}")
        if not ok:
            failures += 1

    print(f"\nSummary: {len(layers) - failures}/{len(layers)} layers passed.")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
