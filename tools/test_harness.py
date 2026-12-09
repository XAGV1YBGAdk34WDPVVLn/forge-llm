#!/usr/bin/env python3
"""NulKast-LLM 5-Layer Automated Test Harness.

Zero external dependencies (Python 3 stdlib only).
Validates architecture invariants, Rust unit/SIMD parity, live HTTP/SSE/OpenAI/Ollama
API contracts (including <2s time-to-first-SSE-event to prevent silent hangs!),
CLI workspace/document tools + path-escape security, and optional live benchmarks.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import nk_context  # noqa: E402
import nk_shell  # noqa: E402
import nk_tools  # noqa: E402

SERVER_URL = "http://127.0.0.1:8205"


def run_step(name: str, fn) -> tuple[bool, str, float]:
    t0 = time.perf_counter()
    try:
        detail = fn()
        return True, str(detail), (time.perf_counter() - t0) * 1000.0
    except Exception as e:
        return False, f"{type(e).__name__}: {e}", (time.perf_counter() - t0) * 1000.0


def test_layer1_arch_qa() -> str:
    res = subprocess.run(["python3", str(ROOT / "tools/nk_dev.py"), "qa"], capture_output=True, text=True)
    if res.returncode != 0:
        raise AssertionError(res.stdout + res.stderr)
    data = json.loads(res.stdout)
    assert data["status"] == "PASS", data
    return "DAG, SAFETY comments, zero-CDN, fixtures, skills/subagents PASS"


def test_layer2_rust_tests() -> str:
    res = subprocess.run(
        ["docker", "compose", "run", "--rm", "nk-dev", "bash", "-c",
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
        assert r.status == 200 and "NulKast-LLM" in r.read().decode()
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
            "tools": nk_tools.AGENT_TOOLS[:2],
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
            if obj.get("nk_status", {}).get("phase") == "prefill":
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
        wt = nk_tools.WorkspaceTools(ws, auto_approve_shell=True)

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
            shim_dir = nk_tools._build_jq_shim_dir()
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
        (ws / "NULKAST.md").write_text("Never delete prod DB.", encoding="utf-8")
        rmap = nk_context.build_repo_map(ws)
        assert "src/app.py" in rmap and "compute" in rmap, f"Repo map missed symbol: {rmap}"
        rules = nk_context.load_project_rules(ws)
        assert rules and "Never delete prod DB" in rules, rules

        # Multi-tier compaction: prefix-pinning, WorkingSet dedup, structured 7-section handoff, FTS5 recall
        db_path = ws / "sessions.db"
        cm = nk_context.ContextManager(ws, db_path=db_path, context_window=600, reserve_tokens=150, keep_recent_msgs=2)
        wt_ctx = nk_tools.WorkspaceTools(ws, auto_approve_shell=True, context_manager=cm)
        sid = cm.session_id
        sys_prompt = "You are NulKast, a concise local coding agent."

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
        # Append-only KV prefix invariant: editing a previously read file MUST NOT mutate
        # earlier turns in-place (otherwise every edit busts the GPU KV/SSM prefix cache!).
        cm.append("tool", "Edited src/app.py successfully.", tool_name="edit_file", tool_path="src/app.py")
        assert "UNIQUE_NEEDLE_9942" in str(cm.active_messages[0]["content"]), (
            f"Edit eagerly mutated earlier read_file and busted KV prefix cache: {cm.active_messages[0]}"
        )
        # Lazy WorkingSet dedup runs during /shake (or enforce_budget) and supersedes stale reads.
        shook_n, _ = cm.shake()
        assert shook_n >= 1 and str(cm.active_messages[0]["content"]).startswith("[superseded turn #"), (
            f"Lazy WorkingSet dedup failed during shake(): {cm.active_messages[0]}"
        )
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
        cm2 = nk_context.ContextManager(ws, db_path=db_path, keep_recent_msgs=2)
        assert cm2.resume_session(sid) and cm2.compaction_summary is not None
        assert any("Never commit" in c for c in cm2.structured_state["constraints"])
        exported = cm2.export_markdown(ws / "export.md")
        assert exported == 31, f"Expected all 31 raw messages preserved, got {exported}"

        # Adversarial Tool & Context Stress Tests (minified 50KB line, 33KB markdown, 5-file 73KB burst)
        (ws / "minified.js").write_text("var a=" + ("1," * 25000) + "0;\n", encoding="utf-8")
        min_out = wt.execute("read_file", {"path": "minified.js"})
        assert len(min_out) < 6600 and "truncated" in min_out, f"Minified file not capped: {len(min_out)}"

        big_md_lines = [f"| row_{i:03d} | " + ("payload_token " * 12) + " |" for i in range(190)]
        (ws / "BIG_DOC.md").write_text("\n".join(big_md_lines), encoding="utf-8")
        md_p1 = wt.execute("read_file", {"path": "BIG_DOC.md"})
        assert len(md_p1) < 6600 and "start_line=" in md_p1, f"Big markdown not capped: {len(md_p1)}"
        m_next = re.search(r"start_line=(\d+)", md_p1)
        assert m_next, f"Missing start_line hint: {md_p1[-200:]}"
        md_p2 = wt.execute("read_file", {"path": "BIG_DOC.md", "start_line": int(m_next.group(1))})
        assert f"{m_next.group(1)}:" in md_p2, f"Pagination failed: {md_p2[:120]}"

        # 5-file parallel burst (~73KB inside keep_recent_msgs=6) MUST stay strictly under 16K budget!
        cm_burst = nk_context.ContextManager(
            ws, db_path=ws / "burst.db", context_window=16384, reserve_tokens=2048, keep_recent_msgs=6
        )
        cm_burst.append("user", "audit the code in this folder")
        cm_burst.append("assistant", "", tool_calls=[{"function": {"name": "list_dir", "arguments": "{}"}}])
        cm_burst.append("tool", "[dir] src\nBIG_DOC.md\napp.py", tool_name="list_dir", tool_path=".")
        cm_burst.append("assistant", "Reading key files now.", tool_calls=[{"function": {"name": "read_file", "arguments": "{}"}}])
        giant_tid = cm_burst.append("tool", "GIANT_RAW_MARKER_881\n" + ("X" * 33000), tool_name="read_file", tool_path="SKILLPACK.md")
        for fn, sz in [("ARCHITECTURE.md", 12500), ("app.py", 9000), ("db.py", 10200), ("scanner.py", 7500)]:
            cm_burst.append("tool", f"File: {fn}\n" + ("Y" * sz), tool_name="read_file", tool_path=fn)

        b_res = cm_burst.enforce_budget(sys_prompt, files_touched=["SKILLPACK.md"], tool_overhead=1200)
        assert b_res["tokens_after"] < b_res["tokens_before"], f"Budget gate grew tokens: {b_res}"
        assert b_res["tokens_after"] <= (16384 - 2048), f"Budget gate exceeded max_seq threshold: {b_res}"
        req_burst = cm_burst.build_request_messages(sys_prompt)
        assert req_burst[0]["role"] == "system" and req_burst[0]["content"] == sys_prompt
        assert all(m["role"] != "system" for m in req_burst[1:]), "System role leaked past index 0!"
        # Lossless check: full 33KB raw text is STILL verbatim in SQLite!
        raw_turn = cm_burst.read_turn(giant_tid, max_chars=40000)
        assert raw_turn and "GIANT_RAW_MARKER_881" in raw_turn["content"] and raw_turn["total_chars"] > 33000, raw_turn

        # Regression: single-file grep_search, edit_file hints/ambiguity, disjoint read_file dedup, <think> stripping
        single_grep = wt.execute("grep_search", {"path": "src/app.py", "pattern": "compute"})
        assert "src/app.py:1:" in single_grep and "compute" in single_grep, f"Single-file grep failed: {single_grep}"
        (ws / "dup.py").write_text("val = 1\nval = 1\n", encoding="utf-8")
        amb_err = wt.execute("edit_file", {"path": "dup.py", "target": "val = 1", "replacement": "val = 2"})
        assert "matched 2 times" in amb_err, f"Expected ambiguity error: {amb_err}"
        rep_ok = wt.execute("edit_file", {"path": "dup.py", "target": "val = 1", "replacement": "val = 2", "replace_all": True})
        assert "2 replacement(s)" in rep_ok and (ws / "dup.py").read_text(encoding="utf-8") == "val = 2\nval = 2\n", rep_ok
        hint_err = wt.execute("edit_file", {"path": "src/app.py", "target": "def compute():\n    wrong = 99", "replacement": "x"})
        assert "Hint: similar text appears around line 1" in hint_err, f"Missing edit_file hint: {hint_err}"

        cm_page = nk_context.ContextManager(ws, db_path=ws / "page.db", context_window=4096, keep_recent_msgs=2)
        cm_page.append("tool", "File: app.py (lines 1-149 of 896)\n1: first_chunk_marker", tool_name="read_file", tool_path="app.py")
        cm_page.append("tool", "File: app.py (lines 150-278 of 896)\n150: second_chunk_marker", tool_name="read_file", tool_path="app.py")
        assert "first_chunk_marker" in cm_page.active_messages[0]["content"], "Disjoint paginated read was erroneously superseded!"
        assert "second_chunk_marker" in cm_page.active_messages[1]["content"]
        # <think> stripping in active_messages, read_turn, and compaction Last Findings preservation
        t_rep = cm_page.append("assistant", "<think>" + ("secret_thought " * 200) + "</think>\n### Audit Findings\n1. Dead code bug in scanner.py:185\n" + ("details " * 30))
        assert "<think>" not in cm_page.active_messages[-1]["content"] and "Audit Findings" in cm_page.active_messages[-1]["content"]
        rt_rep = cm_page.read_turn(t_rep)
        assert rt_rep and rt_rep["content"].startswith("### Audit Findings"), f"read_turn returned <think> first: {rt_rep}"
        for k in range(3):
            cm_page.append("user", f"follow up {k}")
            cm_page.append("assistant", f"ok {k}")
        cm_page.compact()
        assert "## 2b. Latest Findings / Plan" in (cm_page.compaction_summary or "")
        assert "Dead code bug in scanner.py:185" in (cm_page.compaction_summary or "")

        # REPL flag parsing (`-y` / `--yes` / `--yolo` / `--always-yes`, `-m`, and subcommand pass-through)
        import nk_shell
        assert nk_shell.parse_repl_flags(["-y"]) == (True, True, None)
        assert nk_shell.parse_repl_flags(["--yes"]) == (True, True, None)
        assert nk_shell.parse_repl_flags(["--yolo"]) == (True, True, None)
        assert nk_shell.parse_repl_flags(["--always-yes", "-m", "qwen4"]) == (True, True, "qwen4")
        assert nk_shell.parse_repl_flags(["diag"]) == (False, False, None)
        assert nk_shell.parse_repl_flags(["doctor"]) == (False, False, None)
        assert nk_shell.parse_repl_flags(["bench", "qwen4"]) == (False, False, None)

        # Readline ANSI prompt width markers & multi-line input (`\` continuation and `"""` block)
        wrapped = nk_shell.rl_prompt("\x1b[1mnk\x1b[0m > ")
        assert wrapped == "\x01\x1b[1m\x02nk\x01\x1b[0m\x02 > ", f"Bad rl_prompt: {wrapped!r}"
        it_bs = iter(["line one \\", "line two \\", "line three"])
        assert nk_shell.read_multiline_input("> ", input_fn=lambda _: next(it_bs)) == "line one \nline two \nline three"
        it_tq = iter(['"""', "first line", "second line", '"""'])
        assert nk_shell.read_multiline_input("> ", input_fn=lambda _: next(it_tq)) == "first line\nsecond line"

        # Persistent default model selection (`~/.nk/config.json`)
        cfg_file = ws / ".nk_test_cfg.json"
        nk_shell.set_default_model("qwen4-35b-a3b:q4_k_m", config_path=cfg_file)
        assert nk_shell.get_default_model(config_path=cfg_file) == "qwen4-35b-a3b:q4_k_m"
        sample_models = [
            {"name": "fast-9b", "vram_fit": "full_gpu"},
            {"name": "qwen4-35b-a3b:q4_k_m", "vram_fit": "hybrid"},
        ]
        assert nk_shell.pick_default_model(sample_models, saved_default="qwen4-35b-a3b:q4_k_m") == "qwen4-35b-a3b:q4_k_m"
        assert nk_shell.pick_default_model(sample_models, saved_default="deleted-model") == "fast-9b"

        # Token-efficient lazy Skills & Subagents (`nk_cli.skills`, `nk_cli.subagent`)
        from nk_cli.skills import AgentRegistry, SkillRegistry
        from nk_cli.subagent import run_subagent, select_subagent_tools

        nk_home = ws / ".nk_home"
        sr = SkillRegistry(ws, nk_home=nk_home)
        assert sr.prompt_index() == "", "Empty skill registry must add 0 tokens"
        sr.create_skill("rust-perf", "SIMD and zero-alloc profiling checklist", body="## Checklist\n- Zero alloc decode", scope="global")
        sr.create_skill("rust-perf", "Project override checklist", body="## Project\n- Run make qa", scope="project")
        assert len(sr.list_skills()) == 1
        assert "Project override checklist" in sr.prompt_index()
        assert "Run make qa" not in sr.prompt_index(), "Skill body must stay lazy until load()"
        assert "Run make qa" in sr.load("rust-perf")

        ar = AgentRegistry(ws, nk_home=nk_home)
        ar.create_agent("auditor", "Read-only security reviewer", readonly=True, scope="project")
        assert ar.get("auditor") is not None and ar.get("auditor").readonly is True
        ro_names = {t["function"]["name"] for t in select_subagent_tools(readonly=True)}
        assert "read_file" in ro_names and "write_file" not in ro_names and "spawn_agent" not in ro_names

        # Isolated subagent execution (mock completion: 1 tool call + 1 final summary)
        calls = {"n": 0}
        def _mock_complete(model, messages, tools, max_tokens, temperature, quiet=False):
            calls["n"] += 1
            if calls["n"] == 1:
                return "", [{"function": {"name": "list_dir", "arguments": "{}"}}], {}, {"total_tokens": 50}
            return "Found app.py and AGENTS.md cleanly.", [], {}, {"total_tokens": 90}

        sub_out = run_subagent(
            workspace=ws,
            task="List top-level workspace files",
            active_model="mock-model",
            agent_registry=ar,
            skill_registry=sr,
            role="research",
            completion_fn=_mock_complete,
        )
        assert "[Subagent:research Summary]" in sub_out and "Found app.py" in sub_out

        # Continue / resume flags + fresh-session cross-session continuity & FTS5 recall
        from nk_cli.repl import parse_repl_options

        assert parse_repl_options(["-c"])["continue_last"] is True
        assert parse_repl_options(["--continue", "-y"])["auto_yes"] is True
        assert parse_repl_options(["-r"])["resume_target"] == ""
        assert parse_repl_options(["-r", "1"])["resume_target"] == "1"
        assert parse_repl_options(["--resume=abc123"])["resume_target"] == "abc123"
        assert parse_repl_options(["doctor"]) is None

        cm_fresh = nk_context.ContextManager(ws, db_path=db_path)
        latest = cm_fresh.latest_workspace_session()
        assert latest is not None and latest["id"] == sid, f"Expected latest session {sid}, got {latest}"
        brief = cm_fresh.recent_workspace_brief()
        assert sid in brief and "src/app.py" in brief, f"Missing prior session brief: {brief}"
        # Fresh session auto-falls back to workspace-wide FTS5 history & can read_turn() from prior session!
        cross_hits = cm_fresh.search_history("UNIQUE_NEEDLE_9942")
        assert cross_hits and cross_hits[0]["turn_id"] == t_first_read, f"Cross-session FTS5 failed: {cross_hits}"
        cross_turn = cm_fresh.read_turn(t_first_read)
        assert cross_turn and "UNIQUE_NEEDLE_9942" in cross_turn["content"]
        # Empty session stub cleanup
        stub_sid = cm_fresh.session_id
        cm_fresh.delete_if_empty(stub_sid)
        assert all(s["id"] != stub_sid for s in cm_fresh.list_sessions())

        # Typeahead queueing & draft pre-fill during streaming/subagent work
        from nk_cli.terminal import TypeaheadQueue

        ta = TypeaheadQueue()
        for ch in "fix typo":
            ta.feed_char(ch)
        ta.feed_char("\x7f")  # backspace -> "fix typ"
        ta.feed_char("e")     # -> "fix type"
        assert 'typing:"fix type"' in ta.status_suffix()
        assert ta.feed_char("\n") == "fix type"
        assert ta.queued_count() == 1 and "queued:1" in ta.status_suffix()
        for ch in "unfinished":
            ta.feed_char(ch)
        assert ta.pop_queued() == "fix type"
        assert ta.take_draft() == "unfinished"
        assert ta.status_suffix() == ""

        # Pinned 3-row bottom dock (divider + live input row + status/task bar)
        from nk_cli.statusbar import StatusBar

        sb = StatusBar(enabled=False, typeahead=ta)
        sb.set_idle_info("qwen4-35b", "code", 24.0)
        idle_line = sb.format_line(max_cols=80)
        assert "ready" in idle_line and "qwen4-35b" in idle_line and "ctx:24%" in idle_line, idle_line
        sb.start_task("subagent:research", "subagent:research (2/8)")
        ta.feed_char("h")
        ta.feed_char("i")
        busy_line = sb.format_line(max_cols=80)
        inp_line = sb.format_input_line(max_cols=80)
        assert "subagent:research (2/8)" in busy_line, busy_line
        assert "hi▌" in inp_line, f"Expected live typed draft on input row, got: {inp_line!r}"
        assert len(sb.format_line(max_cols=30)) <= 29
        sb.finish_task("subagent:research")
        assert "ready" in sb.format_line(max_cols=80)

        # Real PTY + VT100 DECSTBM regression test: 3-row dock (rows 22=divider, 23=input, 24=status)
        # while transcript scrolls cleanly inside rows 1..21 (never collapsing onto 1 line!).
        import fcntl
        import os
        import pty
        import re as _re
        import struct
        import termios

        m_fd, s_fd = pty.openpty()
        fcntl.ioctl(s_fd, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 80, 0, 0))
        pty_code = (
            "import sys; sys.path.insert(0, 'tools'); "
            "from nk_cli.statusbar import StatusBar; "
            "from nk_cli.terminal import TypeaheadQueue; "
            "ta = TypeaheadQueue(); "
            "sb = StatusBar(enabled=True, typeahead=ta); "
            "sb.set_idle_info('m', 'code', 10.0); sb.start(); "
            "[print(f'ROW_CHECK_{k}', flush=True) for k in range(1, 6)]; "
            "sb.start_task('llm', 'streaming m'); ta.feed_char('o'); ta.feed_char('k'); sb.refresh(); "
            "sb.finish_task('llm'); sb.stop()"
        )
        p_pty = subprocess.Popen(
            [sys.executable, "-c", pty_code],
            stdin=s_fd, stdout=s_fd, stderr=s_fd, close_fds=True, cwd=str(Path(__file__).resolve().parent.parent),
        )
        os.close(s_fd)
        raw_pty = b""
        while True:
            try:
                ch_b = os.read(m_fd, 4096)
                if not ch_b:
                    break
                raw_pty += ch_b
            except OSError:
                break
        os.close(m_fd)
        p_pty.wait(timeout=5)
        txt_pty = raw_pty.decode("utf-8", errors="replace")
        scr = [[" "] * 80 for _ in range(24)]
        rr, cc, top_m, bot_m, sv = 23, 0, 0, 23, (23, 0)
        idx_p = 0
        while idx_p < len(txt_pty):
            ch_p = txt_pty[idx_p]
            if ch_p == "\x1b":
                if idx_p + 1 < len(txt_pty) and txt_pty[idx_p + 1] == "7":
                    sv = (rr, cc); idx_p += 2; continue
                if idx_p + 1 < len(txt_pty) and txt_pty[idx_p + 1] == "8":
                    rr, cc = sv; idx_p += 2; continue
                m_csi = _re.match(r"\x1b\[([0-9;]*)([A-Za-z])", txt_pty[idx_p:])
                if m_csi:
                    ps = [int(x) for x in m_csi.group(1).split(";") if x] if m_csi.group(1) else []
                    cm_c = m_csi.group(2)
                    if cm_c == "r":
                        top_m = (ps[0] - 1) if len(ps) >= 1 else 0
                        bot_m = (ps[1] - 1) if len(ps) >= 2 else 23
                        rr, cc = 0, 0
                    elif cm_c == "H":
                        rr = max(0, min(23, (ps[0] - 1) if len(ps) >= 1 else 0))
                        cc = max(0, min(79, (ps[1] - 1) if len(ps) >= 2 else 0))
                    elif cm_c == "K":
                        scr[rr] = [" "] * 80
                    idx_p += len(m_csi.group(0))
                    continue
                idx_p += 1
                continue
            if ch_p == "\r":
                cc = 0
            elif ch_p == "\n":
                if rr == bot_m:
                    scr[top_m:bot_m] = scr[top_m + 1:bot_m + 1]
                    scr[bot_m] = [" "] * 80
                elif rr < 23:
                    rr += 1
            elif ch_p >= " " and cc < 80:
                scr[rr][cc] = ch_p
                cc += 1
            idx_p += 1
        scr_lines = ["".join(r_row).rstrip() for r_row in scr]
        row_map = {k: i + 1 for i, ln in enumerate(scr_lines) for k in range(1, 6) if f"ROW_CHECK_{k}" in ln}
        assert len(row_map) == 5 and len(set(row_map.values())) == 5, f"DECSTBM collapsed lines: {row_map}"
        assert all(1 <= r <= 20 for r in row_map.values()), f"Output leaked into 4-row dock (rows 21..24): {row_map}"

        # Compact vs Verbose mode: ThinkStreamFilter, config persistence, flags, and 1-line tool summary
        from nk_cli.client import ThinkStreamFilter
        from nk_cli.config import get_verbose, set_verbose
        from nk_cli.repl import _format_compact_tool

        tf = ThinkStreamFilter()
        chunks = ["<thi", "nk>secret plan\nstep 2</th", "ink>\nFinal answer!"]
        visible = "".join(tf.feed(c) for c in chunks) + tf.flush()
        assert visible == "Final answer!" and tf.think_tokens >= 1, f"Bad ThinkStreamFilter: {visible!r}"
        set_verbose(True, config_path=cfg_file)
        assert get_verbose(config_path=cfg_file) is True
        set_verbose(False, config_path=cfg_file)
        assert get_verbose(config_path=cfg_file) is False
        assert parse_repl_options(["-v"])["verbose"] is True
        assert parse_repl_options(["--compact"])["verbose"] is False
        c_ok = _format_compact_tool("edit_file", {"path": "src/app.py"}, "Edited src/app.py successfully.")
        c_err = _format_compact_tool("run_command", {"command": "pytest"}, "Exit code: 1\nFAILED")
        assert "edit_file(src/app.py)" in c_ok and "Exit code: 1" in c_err

    # CLI direct commands
    for cmd in [["nk", "status"], ["nk", "diag"], ["nk", "opencode-config"]]:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        assert r.returncode == 0, f"{cmd} failed: {r.stderr}"
    return "WorkspaceTools, char-cap pagination, 73KB parallel-burst budget, /shake, /compact, FTS5 & CLI PASS"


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


def test_layer6_live_agent_e2e(all_models: bool = False) -> str:
    """Live E2E 2-turn tool-calling + Jinja + prefix-cache + budget-cap test against installed models."""
    sys.path.insert(0, str(ROOT / "tools"))
    import nk_context
    import nk_tools

    with urllib.request.urlopen(f"{SERVER_URL}/v1/models", timeout=5) as r:
        models = [m["id"] for m in json.loads(r.read().decode()).get("data", [])]
    if not models:
        return "Skipped (no model installed)"
    targets = models if all_models else models[:1]
    summaries = []

    with tempfile.TemporaryDirectory() as td:
        ws = Path(td)
        (ws / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        (ws / "HUGE.md").write_text("\n".join(f"line {i}: " + ("doc " * 60) for i in range(180)), encoding="utf-8")
        wt = nk_tools.WorkspaceTools(ws, auto_approve_shell=True)
        sys_p = (
            f"You are NulKast, a concise coding agent in `{ws}`. "
            "When asked to inspect code in this workspace, immediately use your tools (list_dir, read_file)."
        )
        tool_oh = nk_context.estimate_tokens(json.dumps(nk_tools.AGENT_TOOLS, separators=(",", ":"))) + 160

        for model_id in targets:
            cm = nk_context.ContextManager(ws, db_path=ws / "e2e.db", context_window=16384)
            cm.append("user", "Inspect the files in this directory and tell me what app.py does.")
            req1 = urllib.request.Request(
                f"{SERVER_URL}/v1/chat/completions",
                data=json.dumps({
                    "model": model_id,
                    "messages": cm.build_request_messages(sys_p),
                    "tools": nk_tools.AGENT_TOOLS,
                    "max_tokens": 256,
                    "temperature": 0.1,
                    "stream": False,
                }).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req1, timeout=180) as r:
                r1 = json.loads(r.read().decode())
            with urllib.request.urlopen(f"{SERVER_URL}/api/diagnostics", timeout=5) as dr:
                lm = json.loads(dr.read().decode()).get("loaded_model") or {}
            m1 = r1["choices"][0]["message"]
            tcs = m1.get("tool_calls") or []
            assert len(tcs) >= 1, f"{model_id} failed to emit tool_calls on Turn 1: {m1}"
            cm.append("assistant", m1.get("content", ""), tool_calls=tcs)
            for tc in tcs:
                fn = tc["function"]["name"]
                args = json.loads(tc["function"]["arguments"]) if isinstance(tc["function"]["arguments"], str) else tc["function"]["arguments"]
                res = wt.execute(fn, args)
                cm.append("tool", res, tool_name=fn, tool_path=str(args.get("path", "")))
            cm.enforce_budget(sys_p, files_touched=wt.files_touched, tool_overhead=tool_oh)

            req2 = urllib.request.Request(
                f"{SERVER_URL}/v1/chat/completions",
                data=json.dumps({
                    "model": model_id,
                    "messages": cm.build_request_messages(sys_p),
                    "tools": nk_tools.AGENT_TOOLS,
                    "max_tokens": 192,
                    "temperature": 0.1,
                    "stream": False,
                }).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req2, timeout=180) as r:
                r2 = json.loads(r.read().decode())
            perf2 = r2.get("nk_perf") or {}
            usage2 = r2.get("usage") or {}
            max_seq = lm.get("max_seq", 16384)
            assert perf2.get("cached_prompt_tokens", 0) > 0, f"{model_id} missed prefix cache on Turn 2: {perf2}"
            assert usage2.get("prompt_tokens", 0) < max_seq, f"{model_id} overflowed max_seq: {usage2}"
            short = model_id.split(":")[-1]
            summaries.append(
                f"{short} ({lm.get('chat_dialect')}/{lm.get('template_engine')}, "
                f"calls={len(tcs)}, cached={perf2.get('cached_prompt_tokens')})"
            )
    return " | ".join(summaries)


def main() -> int:
    p = argparse.ArgumentParser(description="NulKast-LLM 6-Layer Automated Test Harness")
    p.add_argument("--skip-rust", action="store_true", help="Skip Docker cargo test/clippy layer")
    p.add_argument("--with-bench", action="store_true", help="Include live /api/bench speed gate")
    p.add_argument("--with-agent", action="store_true", help="Include live 2-turn Jinja tool-calling E2E agent gate")
    p.add_argument("--all-models", action="store_true", help="Run live agent E2E gate across every installed model")
    args = p.parse_args()

    layers = [("Layer 1: Architecture & QA Gate", test_layer1_arch_qa)]
    if not args.skip_rust:
        layers.append(("Layer 2: Rust Unit, SIMD Parity & Clippy", test_layer2_rust_tests))
    layers.extend([
        ("Layer 3: Live HTTP, SSE & Anti-Hang Prefill Gate", test_layer3_http_and_sse),
        ("Layer 4: CLI, Workspace Tools & Adversarial Budget Gate", test_layer4_cli_and_workspace_tools),
    ])
    if args.with_bench:
        layers.append(("Layer 5: Live Inference Speed Benchmark", test_layer5_bench))
    if args.with_agent or args.all_models:
        layers.append((
            "Layer 6: Live Multi-Turn Jinja Agent & Tool-Calling E2E Gate",
            lambda: test_layer6_live_agent_e2e(all_models=args.all_models),
        ))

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
