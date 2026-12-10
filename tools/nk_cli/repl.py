"""Interactive `nk` REPL loop, slash commands, CLI flags, and main entrypoint."""

from __future__ import annotations

import base64
import json
import mimetypes
import readline
import shlex
import sys
from pathlib import Path

from nk_context import ContextManager, build_repo_map, estimate_tokens, load_project_rules
from nk_tools import AGENT_TOOLS, WorkspaceTools

from .client import (
    container_running,
    delete_model,
    ensure_server_running,
    fetch_installed_models,
    fetch_server_context_window,
    fetch_server_ctx_info,
    run_nk_docker,
    set_server_ctx,
    start_web_server,
    stop_web_server,
    stream_chat_completion,
)
from .config import (
    C_BOLD,
    C_CYAN,
    C_DIM,
    C_GREEN,
    C_MAGENTA,
    C_RED,
    C_RESET,
    C_YELLOW,
    CONTAINER_NAME,
    HISTORY_FILE,
    SERVER_URL,
    format_ctx_short,
    format_vram_badge,
    get_ctx_setting,
    get_default_model,
    get_verbose,
    parse_ctx_value,
    pick_default_model,
    resolve_model_choice,
    set_ctx_setting,
    set_default_model,
    set_verbose,
    short_model_label,
)
from .diagnostics import (
    print_diagnostics,
    print_hardware_recommendations,
    print_opencode_config,
    run_benchmark,
    run_doctor,
)
from .checkpoints import TurnCheckpointer
from .dock_input import read_dock_input
from .mcp_client import McpManager
from .skills import AgentRegistry, SkillRegistry
from .statusbar import StatusBar
from .subagent import run_parallel_subagents, run_subagent
from .theme import (
    format_compact_tool as _format_compact_tool,
    format_perf_line as _format_perf_line,
    format_tool_call_header as _format_tool_call_header,
    format_tool_result_preview as _format_tool_result_preview,
)
from .terminal import EscCancelMonitor, TurnCancelled, TypeaheadQueue, read_multiline_input

CODE_TOOL_OVERHEAD_TOKENS = estimate_tokens(json.dumps(AGENT_TOOLS, separators=(",", ":"))) + 160


def print_help() -> None:
    print(f"""{C_BOLD}NulKast-LLM Local Agent Commands:{C_RESET}
  {C_CYAN}/mode code|ask{C_RESET}        Switch between coding/doc agent (`code`) and pure chat (`ask`)
  {C_CYAN}/shake{C_RESET}                Salience-aware observation masking (zero LLM cost, keeps turn IDs)
  {C_CYAN}/compact [--llm]{C_RESET}      Prefix-pinned 7-section handoff compaction (fast default, or --llm)
  {C_CYAN}/ctx [auto|32k|N]{C_RESET}     Inspect or set context window (`auto` recommends per-model VRAM limit)
  {C_CYAN}/history <query>{C_RESET}      Search lossless SQLite FTS5 session transcript (incl. compacted turns)
  {C_CYAN}/turn <id>{C_RESET}            Read exact verbatim text of any earlier turn by ID
  {C_CYAN}/btw <question>{C_RESET}       Ask an isolated side question without polluting session context
  {C_CYAN}/map{C_RESET}                  Print Aider-style compact structural repo map of this workspace
  {C_CYAN}/skills{C_RESET} | {C_CYAN}/skill <name|new>{C_RESET} List, inspect, or create lazy-loaded SKILL.md skills
  {C_CYAN}/agents{C_RESET} | {C_CYAN}/agent <role> <task>{C_RESET} List, create, or run isolated subagents (`research`, `worker`, custom)
  {C_CYAN}/parallel <t1> ;; <t2>{C_RESET} Run multiple subagents concurrently with live status chips
  {C_CYAN}/mcp [reload]{C_RESET}         Inspect or reload stdio MCP servers configured in `~/.nk/mcp.json`
  {C_CYAN}/image <path>{C_RESET}         Attach a local PNG/JPEG/WEBP image to your next message
  {C_CYAN}/sessions{C_RESET} | {C_CYAN}/continue{C_RESET} | {C_CYAN}/resume [#|id]{C_RESET} List, continue last, or pick a persisted SQLite WAL session
  {C_CYAN}/new{C_RESET} | {C_CYAN}/export <file>{C_RESET} Start fresh session (retains recent workspace brief) or export Markdown
  {C_CYAN}/diff [all]{C_RESET} | {C_CYAN}/undo{C_RESET}   Review colored diff or roll back the last agent turn cleanly
  {C_CYAN}/list{C_RESET} | {C_CYAN}/model <#|name>{C_RESET} List or switch active model (saved as default in `~/.nk/config.json`)
  {C_CYAN}/pull <spec>{C_RESET} | {C_CYAN}/rm <#>{C_RESET} Pull from Ollama/HF or remove model
  {C_CYAN}/diag{C_RESET} | {C_CYAN}/bench [N]{C_RESET} | {C_CYAN}/doctor{C_RESET} Diagnostics, speed benchmark, or full GPU/bottleneck check
  {C_CYAN}/tokens <N>{C_RESET} | {C_CYAN}/temp <T>{C_RESET} | {C_CYAN}/steps <N>{C_RESET} Tune max_tokens (4096), temp (0.6), tool steps (30)
  {C_CYAN}/opencode{C_RESET}             Print `opencode.json` config to connect OpenCode to NulKast-LLM
  {C_CYAN}/yes{C_RESET} | {C_CYAN}/yolo{C_RESET}          Toggle auto-approve for all shell/web tool calls (CLI: `nk -y`)
  {C_CYAN}/verbose [on|off]{C_RESET}     Toggle verbose reasoning/diffs vs. compact activity + summary (CLI: `nk -v`)
  {C_CYAN}/serve{C_RESET} | {C_CYAN}/stop{C_RESET} | {C_CYAN}/exit{C_RESET} Manage Web UI (:8205) or quit (Esc / Ctrl-C stops current turn)
  {C_DIM}Multi-line input: auto-wraps cleanly; use Ctrl-J / Alt+Enter / trailing `\\` / `\"\"\"` or paste multi-line blocks.{C_RESET}""")


def parse_repl_options(argv: list[str]) -> dict | None:
    """Parse REPL startup flags (`-y`/`--yes`/`--yolo`, `-v`/`--verbose`/`--compact`, `-m`/`--model`, `-c`/`--continue`, `-r`/`--resume`).

    Returns a dict of REPL options, or `None` if `argv` is a non-REPL subcommand (e.g. `diag`, `doctor`).
    """
    auto_yes = False
    initial_model: str | None = None
    continue_last = False
    resume_target: str | None = None
    verbose_override: bool | None = None
    ctx_override: str | None = None
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("-y", "--yes", "--yolo", "--always-yes"):
            auto_yes = True
            i += 1
        elif a in ("-v", "--verbose"):
            verbose_override = True
            i += 1
        elif a in ("--compact", "--quiet"):
            verbose_override = False
            i += 1
        elif a in ("-c", "--continue"):
            continue_last = True
            i += 1
        elif a in ("-r", "--resume"):
            if i + 1 < len(argv) and not argv[i + 1].startswith("-"):
                resume_target = argv[i + 1]
                i += 2
            else:
                resume_target = ""  # interactive picker
                i += 1
        elif a.startswith("--resume="):
            resume_target = a.split("=", 1)[1]
            i += 1
        elif a in ("-m", "--model") and i + 1 < len(argv):
            initial_model = argv[i + 1]
            i += 2
        elif a.startswith("--model="):
            initial_model = a.split("=", 1)[1]
            i += 1
        elif a == "--ctx" and i + 1 < len(argv):
            ctx_override = argv[i + 1]
            i += 2
        elif a.startswith("--ctx="):
            ctx_override = a.split("=", 1)[1]
            i += 1
        else:
            return None
    return {
        "auto_yes": auto_yes,
        "initial_model": initial_model,
        "continue_last": continue_last,
        "resume_target": resume_target,
        "verbose": verbose_override,
        "ctx": ctx_override,
    }


def parse_repl_flags(argv: list[str]) -> tuple[bool, bool, str | None]:
    """Backward-compatible wrapper returning `(is_repl, auto_yes, initial_model)`."""
    opts = parse_repl_options(argv)
    if opts is None:
        return False, False, None
    return True, bool(opts["auto_yes"]), opts["initial_model"]


def _resolve_and_resume_session(
    ctx: ContextManager,
    target: str | None = None,
    interactive_pick: bool = False,
) -> tuple[bool, str]:
    """Resume a session by ID, 1-based index, latest workspace session, or interactive picker."""
    stub_id = ctx.session_id
    recent = [
        s for s in ctx.list_sessions(limit=12, workspace_only=True, non_empty_only=True)
        if s["id"] != stub_id
    ]
    if not recent and not target:
        return False, "No prior non-empty sessions found for this workspace."

    chosen_id: str | None = None
    if target:
        t = target.strip()
        if t.isdigit():
            idx = int(t) - 1
            if 0 <= idx < len(recent):
                chosen_id = recent[idx]["id"]
        else:
            chosen_id = t
    elif interactive_pick:
        print(f"{C_BOLD}Recent Sessions in This Workspace:{C_RESET}")
        for i, s in enumerate(recent[:10], 1):
            day = (s["updated_at"] or "")[:16].replace("T", " ")
            print(f"  [{i}] {C_CYAN}{s['id']}{C_RESET} {C_DIM}({day}, {s['messages']} msgs){C_RESET} {s['title']}")
        try:
            pick = input(f"Select session [1-{min(10, len(recent))}, default=1, q=cancel]: ").strip()
        except (KeyboardInterrupt, EOFError):
            return False, "Cancelled."
        if pick.lower() in ("q", "quit", "cancel"):
            return False, "Cancelled."
        if not pick:
            chosen_id = recent[0]["id"]
        elif pick.isdigit() and 1 <= int(pick) <= min(10, len(recent)):
            chosen_id = recent[int(pick) - 1]["id"]
        else:
            chosen_id = pick
    else:
        chosen_id = recent[0]["id"] if recent else None

    if chosen_id and ctx.resume_session(chosen_id):
        if stub_id != chosen_id:
            ctx.delete_if_empty(stub_id)
        return True, f"Resumed session {C_GREEN}{ctx.session_id}{C_RESET} ({len(ctx.active_messages)} active msgs)."
    return False, f"Session '{chosen_id or target}' not found."


def _handle_skill_cmd(arg: str, skills: SkillRegistry) -> None:
    parts = shlex.split(arg) if arg else []
    if not parts:
        print("Usage: /skill <name> | /skill new [--global] <name> <description>")
        return
    if parts[0].lower() == "new":
        scope = "project"
        rest = parts[1:]
        if rest and rest[0] in ("--global", "-g"):
            scope = "global"
            rest = rest[1:]
        if len(rest) < 2:
            print("Usage: /skill new [--global] <name> <description>")
            return
        name = rest[0]
        desc = " ".join(rest[1:])
        p = skills.create_skill(name, desc, scope=scope)
        print(f"{C_GREEN}Created {scope} skill:{C_RESET} {p}")
        return
    print(skills.load(parts[0]))


def _handle_agent_cmd(
    arg: str,
    agents: AgentRegistry,
    skills: SkillRegistry,
    workspace: Path,
    active_model: str | None,
    tools_exec: WorkspaceTools,
    ctx: ContextManager,
    typeahead: TypeaheadQueue | None = None,
    statusbar: StatusBar | None = None,
) -> None:
    parts = shlex.split(arg) if arg else []
    if not parts:
        print("Usage: /agent <role> <task> | /agent new [--global] [--rw] <name> <description>")
        return
    if parts[0].lower() == "new":
        scope = "project"
        readonly = True
        rest = parts[1:]
        while rest and rest[0].startswith("-"):
            flag = rest.pop(0)
            if flag in ("--global", "-g"):
                scope = "global"
            elif flag in ("--rw", "--write"):
                readonly = False
        if len(rest) < 2:
            print("Usage: /agent new [--global] [--rw] <name> <description>")
            return
        name = rest[0]
        desc = " ".join(rest[1:])
        p = agents.create_agent(name, desc, readonly=readonly, scope=scope)
        print(f"{C_GREEN}Created {scope} subagent ({'ro' if readonly else 'rw'}):{C_RESET} {p}")
        return
    if not active_model:
        print(f"{C_YELLOW}No model selected. Run /list or /pull first.{C_RESET}")
        return
    if len(parts) < 2:
        print("Usage: /agent <role> <task> (roles: research, worker, or see /agents)")
        return
    role = parts[0]
    task = arg[len(parts[0]) :].strip()
    try:
        summary = run_subagent(
            workspace=workspace,
            task=task,
            active_model=active_model,
            agent_registry=agents,
            skill_registry=skills,
            role=role,
            auto_approve=tools_exec.auto_approve_shell,
            context_window=ctx.context_window,
            typeahead=typeahead,
            statusbar=statusbar,
        )
        print(summary)
    except TurnCancelled:
        pass


def run_repl(
    auto_yes: bool = False,
    initial_model: str | None = None,
    continue_last: bool = False,
    resume_target: str | None = None,
    verbose: bool | None = None,
    ctx_override: str | None = None,
) -> int:
    try:
        if HISTORY_FILE.exists():
            readline.read_history_file(HISTORY_FILE)
    except Exception:
        pass

    workspace = Path.cwd()
    ctx = ContextManager(workspace)
    skills = SkillRegistry(workspace)
    agents = AgentRegistry(workspace)
    pinned_rules = load_project_rules(workspace)
    statusbar = StatusBar()
    typeahead = TypeaheadQueue(on_change=statusbar.refresh)
    statusbar.set_typeahead(typeahead)
    statusbar.start()

    resumed_msg: str | None = None
    if continue_last:
        ok, msg = _resolve_and_resume_session(ctx, target=None, interactive_pick=False)
        resumed_msg = msg if ok else f"{C_DIM}{msg} Starting fresh session.{C_RESET}"
    elif resume_target is not None:
        ok, msg = _resolve_and_resume_session(
            ctx,
            target=resume_target or None,
            interactive_pick=(resume_target == ""),
        )
        resumed_msg = msg if ok else f"{C_YELLOW}{msg} Starting fresh session.{C_RESET}"

    prior_brief = "" if ctx.active_messages else ctx.recent_workspace_brief()

    ensure_server_running()
    models = fetch_installed_models()
    saved_default = get_default_model()
    active_model: str | None = (
        resolve_model_choice(initial_model, models) if initial_model else None
    ) or pick_default_model(models, saved_default=saved_default)

    # Apply persisted or CLI `--ctx` preference (`None` = auto-recommended per model & VRAM).
    desired_ctx: int | None = get_ctx_setting()
    if ctx_override is not None:
        ok_c, parsed_c, err_c = parse_ctx_value(ctx_override)
        if ok_c:
            desired_ctx = parsed_c
            set_ctx_setting(desired_ctx)
        elif err_c:
            print(f"{C_YELLOW}{err_c}{C_RESET}")
    ok_set, ctx_info = set_server_ctx(desired_ctx, active_model)
    if not ok_set or not ctx_info:
        ctx_info = fetch_server_ctx_info(active_model)
    srv_ctx = ctx_info.get("active_max_seq") or fetch_server_context_window(active_model)
    if srv_ctx:
        ctx.sync_context_window(int(srv_ctx))
    mode = "code"
    verbose_state: list[bool] = [get_verbose() if verbose is None else verbose]
    max_tokens = 4096
    max_code_steps = 30
    temperature = 0.6
    custom_system: str | None = None

    def _run_subagent_tool(
        task: str,
        role: str = "research",
        readonly_override: bool | None = None,
        model_override: str | None = None,
    ) -> str:
        if not active_model:
            return "Error: no active model selected."
        resolved_override = resolve_model_choice(model_override, models) if model_override else None
        return run_subagent(
            workspace=workspace,
            task=task,
            active_model=active_model,
            agent_registry=agents,
            skill_registry=skills,
            role=role,
            readonly_override=readonly_override,
            model_override=resolved_override or model_override,
            auto_approve=tools_exec.auto_approve_shell,
            context_window=ctx.context_window,
            typeahead=typeahead,
            statusbar=statusbar,
        )

    tools_exec = WorkspaceTools(
        workspace,
        auto_approve_shell=auto_yes,
        context_manager=ctx,
        skill_loader=skills.load,
        subagent_runner=_run_subagent_tool,
        verbose=verbose_state[0],
    )

    def _toggle_verbose_live() -> None:
        verbose_state[0] = not verbose_state[0]
        tools_exec.verbose = verbose_state[0]
        set_verbose(verbose_state[0])
        statusbar.set_verbose(verbose_state[0])
        if verbose_state[0]:
            for lbl, detail, el in statusbar.active_task_details():
                if detail:
                    print(f"\n{C_YELLOW}▸ [running {el:.1f}s] {lbl}{C_RESET}\n{C_DIM}  {detail}{C_RESET}")

    checkpointer = TurnCheckpointer(workspace)
    mcp_mgr = McpManager()
    mcp_notes = mcp_mgr.load_and_connect()
    pending_images: list[tuple[str, str]] = []  # (filename, data_uri)

    n_skills = len(skills.list_skills())
    n_custom_agents = sum(1 for a in agents.list_agents() if a.scope != "builtin")
    meta_tags = [f"{workspace}", f"session {ctx.session_id}"]
    if n_skills:
        meta_tags.append(f"{n_skills} skills")
    if n_custom_agents:
        meta_tags.append(f"{n_custom_agents} custom agents")
    if mcp_mgr.servers:
        meta_tags.append(f"{len(mcp_mgr.servers)} MCP")
    print(f"{C_BOLD}NulKast-LLM Agent{C_RESET} {C_DIM}({' | '.join(meta_tags)}){C_RESET}")
    if resumed_msg:
        print(resumed_msg)
    elif prior_brief:
        print(f"{C_DIM}Prior workspace sessions detected — use `nk -c` / `/continue` to resume, or ask naturally (FTS5 recall active).{C_RESET}")
    if pinned_rules:
        print(f"{C_DIM}Pinned project rules loaded (survives compaction).{C_RESET}")
    active_meta = next((m for m in models if m["name"] == active_model), {})
    badge = format_vram_badge(active_meta)
    badge_s = f" {badge}" if badge else ""
    auto_s = f" | {C_YELLOW}AUTO-YES (-y){C_RESET}" if auto_yes else ""
    verb_s = "verbose" if verbose_state[0] else "compact"
    ctx_mode_lbl = ctx_info.get("ctx_mode") or ("auto" if desired_ctx is None else "manual")
    rec_ctx = ctx_info.get("recommended_max_seq")
    ctx_short = format_ctx_short(ctx.context_window)
    if ctx_mode_lbl == "manual" and rec_ctx and int(rec_ctx) != ctx.context_window:
        ctx_badge = f"{C_CYAN}{ctx_short}{C_RESET} {C_DIM}(manual, rec {format_ctx_short(int(rec_ctx))}){C_RESET}"
    else:
        ctx_badge = f"{C_CYAN}{ctx_short}{C_RESET} {C_DIM}({ctx_mode_lbl}){C_RESET}"
    print(f"Model: {C_CYAN}{active_model or 'none'}{C_RESET}{badge_s} | Ctx: {ctx_badge} | Mode: {C_GREEN}{mode}{C_RESET} ({verb_s}){auto_s} | {C_DIM}Ctrl-O verbose · Esc stops · /help{C_RESET}")

    def make_system_prompt() -> str:
        base = custom_system or (
            f"You are NulKast, a concise local coding and document agent working directly in `{workspace}`. "
            "When asked to inspect, audit, explain, edit, or create code/files in this workspace, "
            "immediately use your tools (list_dir, read_file, grep_search, write_file, edit_file, run_command) "
            "instead of asking the user to paste files. "
            "Work efficiently: use grep_search and targeted read_file ranges instead of paginating entire 1000-line files; "
            "delegate broad multi-file searches to `spawn_agent(role='research', task=...)` to keep context lean; "
            "run existing tests early via run_command (e.g. unittest/pytest/cargo test); "
            "keep internal reasoning brief and action-oriented; "
            "when asked to fix issues, apply concrete edit_file changes and re-run tests to verify before concluding."
            if mode == "code"
            else "You are NulKast, a helpful, concise local AI assistant."
        )
        parts = [base]
        if pinned_rules:
            parts.append(pinned_rules)
        if prior_brief:
            parts.append(prior_brief)
        if mode == "code":
            skill_idx = skills.prompt_index()
            if skill_idx:
                parts.append(skill_idx)
            agent_idx = agents.prompt_index()
            if agent_idx:
                parts.append(agent_idx)
        return "\n\n".join(parts)

    try:
      while True:
        label = short_model_label(active_model)
        tool_overhead = CODE_TOOL_OVERHEAD_TOKENS if mode == "code" else 0
        pct = ctx.usage_pct(make_system_prompt(), tool_overhead=tool_overhead)
        statusbar.set_idle_info(label, mode, pct, verbose=verbose_state[0])
        pct_color = C_RED if pct >= 80 else (C_YELLOW if pct >= 60 else C_DIM)
        yolo_tag = f" {C_YELLOW}auto-yes{C_RESET}" if (tools_exec.auto_approve_shell and tools_exec.auto_approve_web) else ""
        prompt_str = (
            f"{C_BOLD}nk{C_RESET} [{C_GREEN}{mode}{C_RESET} {C_CYAN}{label}{C_RESET}{yolo_tag} "
            f"{pct_color}ctx:{pct:.0f}%{C_RESET} {C_DIM}n={max_tokens}{C_RESET}] > "
        )
        if typeahead.has_queued():
            line = typeahead.pop_queued() or ""
            print(f"\n{C_CYAN}» [queued]{C_RESET} {line}")
        else:
            draft = typeahead.take_draft()
            if statusbar.enabled:
                dock_prompt = (
                    f"{C_BOLD}nk{C_RESET}{yolo_tag} {C_GREEN}›{C_RESET} "
                )
                dock_prompt_plain_len = 5 + (9 if yolo_tag else 0)
                statusbar.begin_input_prompt()
                try:
                    line = read_dock_input(
                        dock_prompt,
                        dock_prompt_plain_len,
                        statusbar,
                        prefill=draft,
                        on_toggle_verbose=_toggle_verbose_live,
                    )
                except KeyboardInterrupt:
                    statusbar.end_input_prompt("")
                    continue
                except EOFError:
                    statusbar.end_input_prompt("")
                    break
                statusbar.end_input_prompt(line)
            else:
                print()
                try:
                    line = read_multiline_input(prompt_str, prefill=draft)
                except KeyboardInterrupt:
                    print()
                    continue
                except EOFError:
                    print()
                    break
        if not line:
            continue

        if line.startswith("/"):
            try:
                parts = shlex.split(line)
            except ValueError:
                parts = line.split()
            cmd = parts[0].lower()
            arg = line[len(parts[0]) :].strip()

            if cmd in ("/exit", "/quit", "/q"):
                break
            elif cmd in ("/help", "/?"):
                print_help()
            elif cmd == "/mode":
                if arg in ("code", "ask"):
                    mode = arg
                    print(f"Mode -> {C_GREEN}{mode}{C_RESET}")
                else:
                    print(f"Current mode: {mode}. Usage: /mode code | /mode ask")
            elif cmd == "/shake":
                pruned, saved = ctx.shake()
                print(f"Shook {pruned} stale tool outputs (saved ~{saved} tokens, zero LLM cost).")
            elif cmd == "/compact":
                use_llm = "--llm" in arg
                summarizer = None
                if use_llm and active_model:
                    def _llm_sum(p: str) -> str:
                        txt, _, _, _ = stream_chat_completion(
                            active_model, [{"role": "user", "content": p}], None, 256, 0.0
                        )
                        return txt
                    summarizer = _llm_sum
                res = ctx.compact(files_touched=tools_exec.files_touched, summarizer=summarizer)
                print(
                    f"Compaction ({'LLM' if use_llm else 'fast'}): {res['tokens_before']} → {res['tokens_after']} est tok "
                    f"(saved ~{res['saved_tokens']} tok)."
                )
            elif cmd == "/ctx":
                sub = arg.strip()
                if sub.startswith("set "):
                    sub = sub[4:].strip()
                if sub:
                    ok_c, parsed_c, err_c = parse_ctx_value(sub)
                    if not ok_c:
                        print(f"{C_RED}{err_c}{C_RESET}")
                    else:
                        set_ctx_setting(parsed_c)
                        ok_s, new_info = set_server_ctx(parsed_c, active_model)
                        if not ok_s:
                            err_msg = str(new_info.get("error", "unknown"))
                            if parsed_c is not None:
                                ctx.sync_context_window(parsed_c)
                            if "404" in err_msg:
                                print(
                                    f"{C_YELLOW}Saved context setting ({'auto' if parsed_c is None else format_ctx_short(parsed_c)}) to ~/.nk/config.json,{C_RESET} "
                                    f"but the running server on {SERVER_URL} is an older build without `/api/config/ctx`.\n"
                                    f"{C_DIM}Rebuild & restart the server to resize GPU KV cache: "
                                    f"`docker compose run --rm nk-dev cargo build --release --bin nk && docker restart nulkast-llm-ui`{C_RESET}"
                                )
                            else:
                                print(
                                    f"{C_YELLOW}Saved to ~/.nk/config.json, but server update failed:{C_RESET} {err_msg}"
                                )
                        else:
                            ctx_info = new_info
                            new_seq = int(new_info.get("active_max_seq") or (parsed_c or ctx.context_window))
                            ctx.sync_context_window(new_seq)
                            mode_s = new_info.get("ctx_mode", "auto" if parsed_c is None else "manual")
                            rec_s = new_info.get("recommended_max_seq")
                            nat_s = new_info.get("native_max_seq")
                            kv_kb = new_info.get("kv_kb_per_tok")
                            kv_note = f", ~{(new_seq * kv_kb) / 1024.0:.0f} MiB KV" if kv_kb else ""
                            rec_note = f", recommended={format_ctx_short(int(rec_s))}" if rec_s else ""
                            nat_note = f", model_max={format_ctx_short(int(nat_s))}" if nat_s else ""
                            reload_note = " (model will reload on next turn)" if new_info.get("unloaded") else ""
                            print(
                                f"Context window -> {C_GREEN}{format_ctx_short(new_seq)} ({new_seq:,} tok, {mode_s}){C_RESET}"
                                f" {C_DIM}[saved{kv_note}{rec_note}{nat_note}]{reload_note}{C_RESET}"
                            )
                else:
                    live_info = fetch_server_ctx_info(active_model) or ctx_info
                    if live_info.get("active_max_seq"):
                        ctx.sync_context_window(int(live_info["active_max_seq"]))
                    st = ctx.stats(make_system_prompt())
                    mode_s = live_info.get("ctx_mode", "auto")
                    rec_s = live_info.get("recommended_max_seq")
                    nat_s = live_info.get("native_max_seq")
                    kv_kb = live_info.get("kv_kb_per_tok")
                    kv_line = ""
                    if rec_s or nat_s or kv_kb:
                        parts = [f"mode={mode_s}"]
                        if rec_s:
                            parts.append(f"recommended={format_ctx_short(int(rec_s))} ({int(rec_s):,})")
                        if nat_s:
                            parts.append(f"model_max={format_ctx_short(int(nat_s))} ({int(nat_s):,})")
                        if kv_kb:
                            parts.append(f"KV≈{(st['context_window'] * kv_kb) / 1024.0:.0f} MiB ({kv_kb:.1f} KiB/tok)")
                        kv_line = f"\n  Limit    : {' | '.join(parts)}"
                    print(
                        f"{C_BOLD}Context & Compaction Status{C_RESET} (session {C_CYAN}{st['session_id']}{C_RESET})\n"
                        f"  Window   : {st['used_tokens']}/{st['context_window']} tok ({st['usage_pct']}%, reserve={st['reserve_tokens']})"
                        f"{kv_line}\n"
                        f"  Active   : {st['active_messages']} msgs | {st['compactions']} compactions | Prefix-Pinned=ON\n"
                        f"  Memory   : {st['raw_turns_indexed']} raw turns in SQLite {'FTS5' if st['fts5_enabled'] else 'LIKE'} | "
                        f"WorkingSet={st['working_set_files']} files (~{st['dedup_saved_tokens']} tok deduped)\n"
                        f"  {C_DIM}Change with `/ctx set 32k` or `/ctx auto` (persisted in ~/.nk/config.json).{C_RESET}"
                    )
            elif cmd == "/history":
                if not arg:
                    print("Usage: /history <query> (full-text search across raw & compacted turns)")
                else:
                    hits = ctx.search_history(arg, limit=8)
                    if not hits:
                        print(f"{C_DIM}No matching turns in session {ctx.session_id}.{C_RESET}")
                    else:
                        for h in hits:
                            tag = f" {h['tool_name']}({h['tool_path']})" if h["tool_name"] else ""
                            print(f" {C_CYAN}#{h['turn_id']}{C_RESET} [{h['role']}{tag}] {h['snippet']}")
            elif cmd == "/turn":
                if not arg.isdigit():
                    print("Usage: /turn <turn_id>")
                else:
                    turn = ctx.read_turn(int(arg))
                    if not turn:
                        print(f"{C_YELLOW}Turn #{arg} not found in session {ctx.session_id}.{C_RESET}")
                    else:
                        print(f"{C_BOLD}Turn #{turn['turn_id']} [{turn['role']}]{C_RESET}\n{turn['content']}")
            elif cmd == "/btw":
                if not arg or not active_model:
                    print("Usage: /btw <side question> (runs isolated without polluting session history)")
                else:
                    try:
                        stream_chat_completion(
                            active_model,
                            [{"role": "system", "content": "Answer concisely."}, {"role": "user", "content": arg}],
                            None, max_tokens, temperature,
                        )
                    except TurnCancelled:
                        pass
            elif cmd == "/map":
                print(f"{C_BOLD}Workspace Repo Map:{C_RESET}\n{build_repo_map(workspace)}")
            elif cmd == "/skills":
                skills.refresh()
                slist = skills.list_skills()
                if not slist:
                    print(f"{C_DIM}No skills found. Create one with: /skill new <name> <description>{C_RESET}")
                else:
                    print(f"{C_BOLD}Available Skills ({len(slist)}):{C_RESET}")
                    for sm in slist:
                        print(f"  {C_CYAN}{sm.name}{C_RESET} {C_DIM}[{sm.scope}]{C_RESET} — {sm.description}")
            elif cmd == "/skill":
                _handle_skill_cmd(arg, skills)
            elif cmd == "/agents":
                agents.refresh()
                alist = agents.list_agents()
                print(f"{C_BOLD}Available Subagents ({len(alist)}):{C_RESET}")
                for ag in alist:
                    rw = "ro" if ag.readonly else "rw"
                    mdl = f", model={ag.model}" if ag.model else ""
                    print(f"  {C_CYAN}{ag.name}{C_RESET} {C_DIM}[{ag.scope}, {rw}{mdl}]{C_RESET} — {ag.description}")
            elif cmd == "/agent":
                _handle_agent_cmd(arg, agents, skills, workspace, active_model, tools_exec, ctx, typeahead, statusbar)
            elif cmd == "/sessions":
                for idx, s in enumerate(ctx.list_sessions(limit=15, workspace_only=True, non_empty_only=True), 1):
                    mark = f"{C_GREEN}*{C_RESET}" if s["id"] == ctx.session_id else " "
                    print(f" {mark} [{idx}] {C_CYAN}{s['id']}{C_RESET} | msgs={s['messages']:3d} cmp={s['compactions']} | {s['title']}")
            elif cmd in ("/continue", "/c"):
                ok, msg = _resolve_and_resume_session(ctx, target=arg or None, interactive_pick=False)
                if ok:
                    prior_brief = ""
                print(msg)
            elif cmd == "/resume":
                ok, msg = _resolve_and_resume_session(ctx, target=arg or None, interactive_pick=(not arg))
                if ok:
                    prior_brief = ""
                print(msg)
            elif cmd == "/export":
                out_p = Path(arg) if arg else workspace / f"nk-session-{ctx.session_id}.md"
                n = ctx.export_markdown(out_p)
                print(f"Exported {n} raw messages to {out_p}")
            elif cmd == "/new":
                old_id = ctx.session_id
                sid = ctx.new_session()
                ctx.delete_if_empty(old_id)
                prior_brief = ctx.recent_workspace_brief()
                print(f"Started fresh session {C_GREEN}{sid}{C_RESET}")
            elif cmd == "/undo":
                if checkpointer.enabled and checkpointer.count() > 0:
                    ok, msg = checkpointer.undo_last_turn()
                    color = C_GREEN if ok else C_YELLOW
                    print(f"{color}{msg}{C_RESET}")
                else:
                    print(tools_exec.undo_last())
            elif cmd == "/list":
                models = fetch_installed_models()
                cur_def = get_default_model()
                for i, m in enumerate(models, 1):
                    mark = f"{C_GREEN}*{C_RESET}" if m["name"] == active_model else " "
                    badge = format_vram_badge(m)
                    badge_s = f" {badge}" if badge else ""
                    def_s = f" {C_DIM}(default){C_RESET}" if m["name"] == cur_def else ""
                    print(f" {mark} [{i}] {m['name']} {C_DIM}({m['size'] / 1048576:.1f} MiB){C_RESET}{badge_s}{def_s}")
            elif cmd == "/model":
                models = fetch_installed_models()
                chosen = resolve_model_choice(arg, models) if arg else None
                if chosen:
                    active_model = chosen
                    set_default_model(active_model)
                    ctx_info = fetch_server_ctx_info(active_model) or ctx_info
                    srv_ctx = ctx_info.get("active_max_seq") or fetch_server_context_window(active_model)
                    if srv_ctx:
                        ctx.sync_context_window(int(srv_ctx))
                    c_mode = ctx_info.get("ctx_mode", "auto")
                    print(
                        f"Active model -> {C_GREEN}{active_model}{C_RESET} "
                        f"{C_DIM}(saved as default, ctx={format_ctx_short(ctx.context_window)} {c_mode}){C_RESET}"
                    )
                else:
                    print(f"Active model: {active_model or 'none'} {C_DIM}(default: {get_default_model() or 'auto'}){C_RESET}")
            elif cmd == "/pull":
                if arg and run_nk_docker(["pull", arg]) == 0:
                    active_model = arg
                    set_default_model(active_model)
                    models = fetch_installed_models()
                    print(f"{C_DIM}Active & default model set to {active_model}.{C_RESET}")
            elif cmd == "/rm":
                models = fetch_installed_models()
                target = resolve_model_choice(arg, models) if arg else None
                if target:
                    ok, msg = delete_model(target)
                    print(f"{C_GREEN if ok else C_RED}{msg}{C_RESET}")
                    models = fetch_installed_models()
                    if active_model == target:
                        active_model = pick_default_model(models)
                else:
                    print("Usage: /rm <#|model_name> (see /list)")
            elif cmd == "/info":
                if active_model:
                    run_nk_docker(["info", active_model])
            elif cmd == "/diag":
                print_diagnostics()
            elif cmd == "/doctor":
                run_doctor(arg or active_model)
            elif cmd == "/recommend":
                print_hardware_recommendations()
            elif cmd == "/bench":
                if active_model:
                    run_benchmark(active_model, int(arg) if arg.isdigit() else 24)
            elif cmd == "/tokens":
                if arg.isdigit() and int(arg) > 0:
                    max_tokens = int(arg)
                    print(f"max_tokens = {max_tokens}")
            elif cmd == "/steps":
                if arg.isdigit() and int(arg) > 0:
                    max_code_steps = int(arg)
                    print(f"max_steps = {max_code_steps}")
            elif cmd == "/temp":
                try:
                    temperature = float(arg)
                    print(f"temperature = {temperature}")
                except ValueError:
                    pass
            elif cmd == "/system":
                custom_system = None if arg.lower() in ("off", "clear", "none") else (arg or custom_system)
                print(f"System prompt: {custom_system or '(default)'}")
            elif cmd == "/opencode":
                print_opencode_config(active_model)
            elif cmd in ("/yes", "/yolo"):
                new_val = not (tools_exec.auto_approve_shell and tools_exec.auto_approve_web)
                tools_exec.auto_approve_shell = new_val
                tools_exec.auto_approve_web = new_val
                state_s = f"{C_YELLOW}ON (auto-approving all shell & web calls){C_RESET}" if new_val else f"{C_GREEN}OFF (asking before shell & web calls){C_RESET}"
                print(f"Auto-approve: {state_s}")
            elif cmd in ("/verbose", "/v"):
                low = arg.lower()
                if low in ("on", "true", "1"):
                    verbose_state[0] = True
                elif low in ("off", "false", "0", "compact"):
                    verbose_state[0] = False
                else:
                    verbose_state[0] = not verbose_state[0]
                tools_exec.verbose = verbose_state[0]
                set_verbose(verbose_state[0])
                statusbar.set_verbose(verbose_state[0])
                desc = "ON (full reasoning, diffs & tool output)" if verbose_state[0] else "OFF (compact tool activity + final summary)"
                print(f"Verbose output: {C_CYAN}{desc}{C_RESET} {C_DIM}(saved; Ctrl-O toggles live during streaming){C_RESET}")
            elif cmd == "/diff":
                since_last = arg.strip().lower() != "all"
                print(checkpointer.colorized_diff(since_last_turn=since_last))
            elif cmd == "/parallel":
                # Usage: /parallel task1 ;; task2 [;; task3]
                raw_tasks = [t.strip() for t in arg.split(";;") if t.strip()]
                if len(raw_tasks) < 1:
                    print(f"{C_YELLOW}Usage: /parallel <task 1> ;; <task 2> [;; <task 3>]{C_RESET}")
                elif not active_model:
                    print(f"{C_YELLOW}No model selected.{C_RESET}")
                else:
                    task_specs: list[tuple[str, str]] = []
                    for rt in raw_tasks:
                        if ":" in rt and rt.split(":", 1)[0].strip() in ("research", "review", "code"):
                            rname, rprompt = rt.split(":", 1)
                            task_specs.append((rname.strip(), rprompt.strip()))
                        else:
                            task_specs.append(("research", rt))
                    print(f"{C_MAGENTA}Launching {len(task_specs)} parallel subagent(s)...{C_RESET}")
                    res_list = run_parallel_subagents(
                        workspace=workspace,
                        tasks=task_specs,
                        active_model=active_model,
                        agent_registry=agents,
                        skill_registry=skills,
                        auto_approve=auto_yes,
                        context_window=ctx.context_window,
                        temperature=temperature,
                        max_tokens=min(1024, max_tokens),
                        statusbar=statusbar,
                    )
                    for rname, rprompt, rsummary in res_list:
                        print(f"\n{C_BOLD}{C_MAGENTA}── [{rname}] {rprompt[:60]} ──{C_RESET}\n{rsummary}")
            elif cmd == "/mcp":
                if arg.strip().lower() == "reload":
                    mcp_mgr.close_all()
                    mcp_notes = mcp_mgr.load_and_connect()
                    print(f"MCP reloaded: {', '.join(mcp_notes) if mcp_notes else 'no servers configured'}")
                elif not mcp_mgr.servers:
                    print(f"{C_DIM}No MCP servers connected. Configure ~/.nk/mcp.json and run `/mcp reload`.{C_RESET}")
                else:
                    for sname, conn in mcp_mgr.servers.items():
                        tnames = ", ".join(t.get("name", "?") for t in conn.tools) or "(no tools)"
                        print(f"  {C_CYAN}{sname}{C_RESET}: {tnames}")
            elif cmd == "/image":
                img_path = Path(arg.strip()).expanduser()
                if not arg.strip() or not img_path.is_file():
                    print(f"{C_YELLOW}Usage: /image <path/to/image.png|jpg|webp>{C_RESET}")
                else:
                    mime, _ = mimetypes.guess_type(str(img_path))
                    mime = mime or "image/png"
                    raw_b = img_path.read_bytes()
                    b64 = base64.b64encode(raw_b).decode("ascii")
                    pending_images.append((img_path.name, f"data:{mime};base64,{b64}"))
                    print(f"{C_GREEN}Attached image:{C_RESET} {img_path.name} ({mime}, {len(raw_b):,} bytes) — will be sent with your next message.")
            elif cmd in ("/web", "/serve"):
                start_web_server()
            elif cmd == "/stop":
                stop_web_server()
            else:
                print(f"{C_RED}Unknown command '{cmd}'. Type /help.{C_RESET}")
            continue

        if not active_model:
            print(f"{C_YELLOW}No model selected. Run /list or /pull first.{C_RESET}")
            continue
        if not ensure_server_running():
            print(f"{C_RED}Could not connect to NulKast-LLM server at {SERVER_URL}.{C_RESET}")
            continue

        if mode == "code":
            checkpointer.snapshot(line)
        ctx.append("user", line)
        turn_images = list(pending_images)
        pending_images.clear()
        sys_prompt = make_system_prompt()
        mcp_tools = mcp_mgr.openai_tools() if mode == "code" else []
        tool_overhead = CODE_TOOL_OVERHEAD_TOKENS if mode == "code" else 0
        max_steps = max_code_steps if mode == "code" else 1
        seen_reads: set[tuple[str, int, int]] = set()
        try:
            for _step in range(max_steps):
                b = ctx.enforce_budget(
                    sys_prompt,
                    files_touched=tools_exec.files_touched,
                    tool_overhead=tool_overhead,
                )
                if b["action"] != "none":
                    details = []
                    if b.get("shook"):
                        details.append(f"shook {b['shook']}")
                    if b.get("compacted"):
                        details.append("compacted older")
                    if b.get("trimmed"):
                        details.append(f"trimmed {b['trimmed']} oversized tool output(s)")
                    print(
                        f"{C_YELLOW}[auto-budget] {b['tokens_before']} → {b['tokens_after']} est tok "
                        f"({', '.join(details)}; full FTS5 history in SQLite){C_RESET}"
                    )

                req_messages = ctx.build_request_messages(sys_prompt)
                if _step == 0 and turn_images and req_messages and req_messages[-1].get("role") == "user":
                    parts_content: list[dict] = [{"type": "text", "text": str(req_messages[-1].get("content", ""))}]
                    for _fname, uri in turn_images:
                        parts_content.append({"type": "image_url", "image_url": {"url": uri}})
                    req_messages[-1] = {"role": "user", "content": parts_content}
                is_final_step = mode == "code" and _step == max_steps - 1
                if is_final_step:
                    req_messages.append({
                        "role": "user",
                        "content": (
                            "You have reached the tool-call budget for this turn. Do NOT invoke any more tools. "
                            "Provide your complete, structured final answer now based on everything you inspected."
                        ),
                    })
                elif mode == "code" and max_steps >= 6 and _step == max_steps - 3:
                    req_messages.append({
                        "role": "user",
                        "content": (
                            "Tool-call budget notice: 2 tool rounds remaining in this turn. "
                            "Finish any pending edits and run tests to verify now."
                        ),
                    })
                tools_param = (AGENT_TOOLS + mcp_tools) if mode == "code" else None
                text, tool_calls, perf, usage = stream_chat_completion(
                    active_model, req_messages, tools_param, max_tokens, temperature,
                    typeahead=typeahead, statusbar=statusbar,
                    verbose=verbose_state[0],
                    verbose_getter=lambda: verbose_state[0],
                    on_toggle_verbose=_toggle_verbose_live,
                )
                if usage.get("total_tokens"):
                    ctx.last_prompt_tokens = int(usage["total_tokens"])
                if perf:
                    print(_format_perf_line(perf, ctx.usage_pct(sys_prompt, tool_overhead=tool_overhead)))

                if not tool_calls:
                    ctx.append("assistant", text)
                    steers = typeahead.pop_steer_all()
                    if steers:
                        joined = "\n".join(steers)
                        print(f"\n{C_MAGENTA}↳ [steering]{C_RESET} {joined}")
                        ctx.append("user", f"[Live user guidance while working]: {joined}")
                        continue
                    break

                ctx.append("assistant", text, tool_calls=tool_calls)
                for tc in tool_calls:
                    fn = tc.get("function", {})
                    tname = fn.get("name", "")
                    raw_args = fn.get("arguments", "{}")
                    try:
                        targs = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    except json.JSONDecodeError:
                        targs = {}
                    targs_d = targs if isinstance(targs, dict) else {}
                    if verbose_state[0]:
                        print(_format_tool_call_header(tname, targs_d))
                    tpath = targs_d.get("path")
                    if tname in ("edit_file", "write_file", "create_document") and tpath:
                        seen_reads = {r for r in seen_reads if r[0] != str(tpath)}

                    # Build descriptive status bar label + full expandable detail (visible via ^O)
                    if tname == "run_command":
                        cmd_full = str(targs_d.get("command", "")).strip()
                        cmd_short = (cmd_full[:44] + "…") if len(cmd_full) > 45 else cmd_full
                        task_lbl, task_detail = f"cmd:{cmd_short}", cmd_full
                    elif tname == "read_file" and tpath:
                        task_lbl, task_detail = f"read:{tpath}", f"read_file({tpath}, L{targs_d.get('start_line', 1)}-{targs_d.get('end_line', 'end')})"
                    elif tname in ("edit_file", "write_file") and tpath:
                        verb = "edit" if tname == "edit_file" else "write"
                        task_lbl, task_detail = f"{verb}:{tpath}", f"{tname}({tpath})"
                    elif tname == "grep_search":
                        pat = str(targs_d.get("pattern") or targs_d.get("query") or "")
                        task_lbl, task_detail = f"grep:{pat[:28]}", f"grep_search(pattern={pat!r}, path={tpath or '.'})"
                    elif tname == "list_dir":
                        task_lbl, task_detail = f"ls:{tpath or '.'}", f"list_dir({tpath or '.'})"
                    elif mcp_mgr.handles_tool(tname):
                        task_lbl, task_detail = f"mcp:{tname}", f"{tname}({json.dumps(targs_d)[:200]})"
                    else:
                        task_lbl, task_detail = f"tool:{tname}", f"{tname}({json.dumps(targs_d)[:200]})"

                    # Keep Esc/Alt-M/↑/^O hotkeys active during tool runs unless tool needs interactive approval
                    needs_prompt = (tname == "run_command" and not tools_exec.auto_approve_shell) or (
                        tname == "web_fetch" and not tools_exec.auto_approve_web
                    )

                    def _exec_with_monitor(fn_call):
                        statusbar.start_task("tool", task_lbl, detail=task_detail)
                        try:
                            if needs_prompt:
                                return fn_call()
                            with EscCancelMonitor(
                                on_cancel=tools_exec.abort_active_command,
                                typeahead=typeahead,
                                on_toggle_verbose=_toggle_verbose_live,
                            ) as mon:
                                res = fn_call()
                                if mon.cancelled.is_set():
                                    raise TurnCancelled()
                                return res
                        finally:
                            statusbar.finish_task("tool")

                    if tname == "read_file" and tpath:
                        rk = (str(tpath), int(targs_d.get("start_line", 1)), int(targs_d.get("end_line", 0)))
                        if rk in seen_reads:
                            result = (
                                f"Note: you already read {tpath} (start_line={rk[1]}) in this turn and the file has not changed. "
                                "Do not re-read the same lines; proceed to apply edits with edit_file or verify with run_command."
                            )
                        else:
                            seen_reads.add(rk)
                            result = _exec_with_monitor(lambda: tools_exec.execute(tname, targs_d))
                    elif mcp_mgr.handles_tool(tname):
                        result = _exec_with_monitor(lambda: mcp_mgr.execute(tname, targs_d))
                    else:
                        result = _exec_with_monitor(lambda: tools_exec.execute(tname, targs_d))
                    if verbose_state[0]:
                        print(_format_tool_result_preview(result))
                    else:
                        print(_format_compact_tool(tname, targs_d, result))
                    ctx.append("tool", result, tool_name=tname, tool_path=str(tpath) if tpath else None)

                # Inject any Alt-M live steering messages right after the tool step so the model works them in!
                steers = typeahead.pop_steer_all()
                if steers:
                    joined = "\n".join(steers)
                    print(f"\n{C_MAGENTA}↳ [steering]{C_RESET} {joined}")
                    ctx.append("user", f"[Live user guidance while working]: {joined}")
        except TurnCancelled:
            typeahead.clear_all()
        except KeyboardInterrupt:
            typeahead.clear_all()
            print(f"\n{C_YELLOW}[stopped via Ctrl-C — back to prompt]{C_RESET}")
    finally:
        mcp_mgr.close_all()
        statusbar.stop()

    ctx.delete_if_empty(ctx.session_id)
    ctx.close()
    try:
        readline.write_history_file(HISTORY_FILE)
    except Exception:
        pass
    return 0


def main() -> int:
    if len(sys.argv) == 1:
        return run_repl()
    opts = parse_repl_options(sys.argv[1:])
    if opts is not None:
        return run_repl(
            auto_yes=bool(opts["auto_yes"]),
            initial_model=opts["initial_model"],
            continue_last=bool(opts["continue_last"]),
            resume_target=opts["resume_target"],
            verbose=opts["verbose"],
            ctx_override=opts["ctx"],
        )
    cmd = sys.argv[1]
    if cmd == "serve":
        start_web_server()
        return 0
    if cmd == "stop":
        stop_web_server()
        return 0
    if cmd == "status":
        print(f"{CONTAINER_NAME}: {'running (http://localhost:8205)' if container_running() else 'stopped'}")
        return 0
    if cmd == "opencode-config":
        print_opencode_config()
        return 0
    if cmd == "diag":
        ensure_server_running()
        print_diagnostics()
        return 0
    if cmd == "doctor":
        ensure_server_running()
        run_doctor(sys.argv[2] if len(sys.argv) > 2 else None)
        return 0
    if cmd == "recommend":
        ensure_server_running()
        print_hardware_recommendations()
        return 0
    if cmd in ("rm", "delete"):
        if len(sys.argv) < 3:
            print("Usage: nk rm <#|model_name>")
            return 1
        models = fetch_installed_models()
        target = resolve_model_choice(sys.argv[2], models) or sys.argv[2]
        ok, msg = delete_model(target)
        print(f"{C_GREEN if ok else C_RED}{msg}{C_RESET}")
        return 0 if ok else 1
    if cmd == "bench":
        ensure_server_running()
        models = fetch_installed_models()
        target = sys.argv[2] if len(sys.argv) > 2 else pick_default_model(models, get_default_model())
        if not target:
            print("No model installed.")
            return 1
        n = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 24
        run_benchmark(target, n)
        return 0
    return run_nk_docker(sys.argv[1:])
