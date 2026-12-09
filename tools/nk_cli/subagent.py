"""Token-efficient isolated subagent runner (`spawn_agent` tool and `/agent` command).

Why subagents save tokens on local LLMs:
- Noisy searches (reading 10+ files, grepping logs, iterative test runs) stay inside an ephemeral
  isolated `ContextManager` instead of bloating the parent session.
- Only a compact, bounded summary (<= 2000 chars) is returned to the parent conversation.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import sys
import tempfile
from pathlib import Path

from nk_context import ContextManager, estimate_tokens
from nk_tools import AGENT_TOOLS, WorkspaceTools

from .client import stream_chat_completion
from .config import C_DIM, C_MAGENTA, C_RESET
from .skills import AgentRegistry, SkillRegistry

READONLY_TOOL_NAMES = frozenset({
    "list_dir",
    "read_file",
    "grep_search",
    "load_skill",
})


def select_subagent_tools(readonly: bool) -> list[dict]:
    """Return tool schemas for a subagent (never exposes recursive `spawn_agent`)."""
    out: list[dict] = []
    for t in AGENT_TOOLS:
        name = t.get("function", {}).get("name", "")
        if name in ("spawn_agent", "search_history", "read_turn"):
            continue
        if readonly and name not in READONLY_TOOL_NAMES:
            continue
        out.append(t)
    return out


def run_subagent(
    *,
    workspace: Path,
    task: str,
    active_model: str,
    agent_registry: AgentRegistry,
    skill_registry: SkillRegistry,
    role: str = "research",
    readonly_override: bool | None = None,
    model_override: str | None = None,
    auto_approve: bool = False,
    context_window: int = 16384,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    max_return_chars: int = 2000,
    completion_fn=stream_chat_completion,
    typeahead=None,
    statusbar=None,
    task_id_override: str | None = None,
    quiet_console: bool = False,
) -> str:
    """Execute a bounded, isolated subagent loop and return a compact summary."""
    persona = agent_registry.get(role) or agent_registry.get("research")
    assert persona is not None
    readonly = persona.readonly if readonly_override is None else readonly_override
    model = model_override or persona.model or active_model
    max_steps = persona.max_steps
    tools_schema = select_subagent_tools(readonly=readonly)
    tool_overhead = estimate_tokens(json.dumps(tools_schema, separators=(",", ":"))) + 120

    base_prompt = agent_registry.load_prompt(persona)
    skill_idx = skill_registry.prompt_index(max_chars=500)
    sys_prompt = (
        f"{base_prompt}\nWorkspace: `{workspace}`."
        + (f"\n\n{skill_idx}" if skill_idx else "")
    )

    if not quiet_console:
        print(f"{C_MAGENTA}↳ Subagent [{persona.name} | {'ro' if readonly else 'rw'} | {model}]{C_RESET} {C_DIM}{task[:90]}{C_RESET}")

    task_key = task_id_override or f"subagent:{persona.name}"
    if statusbar is not None:
        statusbar.start_task(task_key, f"{task_key} (1/{max_steps})")
    try:
      with tempfile.TemporaryDirectory(prefix="nk_subagent_") as tmpdir:
        sub_ctx = ContextManager(
            workspace,
            db_path=Path(tmpdir) / "sub.db",
            context_window=context_window,
            reserve_tokens=min(2048, max(512, context_window // 6)),
            keep_recent_msgs=4,
        )
        sub_tools = WorkspaceTools(
            workspace,
            auto_approve_shell=auto_approve,
            auto_approve_web=auto_approve,
            context_manager=sub_ctx,
            skill_loader=skill_registry.load,
        )
        sub_ctx.append("user", task)
        final_text = ""

        for step in range(max_steps):
            if statusbar is not None:
                statusbar.update_task(task_key, f"{task_key} ({step + 1}/{max_steps})")
            if not quiet_console and not (statusbar is not None and getattr(statusbar, "enabled", False)):
                ta = typeahead.status_suffix() if typeahead else ""
                sys.stdout.write(f"\r{C_DIM}  [{task_key} step {step + 1}/{max_steps}]{ta}...{' ' * 12}{C_RESET}")
                sys.stdout.flush()

            sub_ctx.enforce_budget(
                sys_prompt,
                files_touched=sub_tools.files_touched,
                tool_overhead=tool_overhead,
            )
            req_msgs = sub_ctx.build_request_messages(sys_prompt)
            if step == max_steps - 1:
                req_msgs.append({
                    "role": "user",
                    "content": "Subagent step limit reached. Do NOT call any more tools. Return your concise final summary now.",
                })

            if completion_fn is stream_chat_completion:
                text, tool_calls, _, usage = completion_fn(
                    model, req_msgs, tools_schema, max_tokens, temperature, quiet=True, typeahead=typeahead
                )
            else:
                text, tool_calls, _, usage = completion_fn(
                    model, req_msgs, tools_schema, max_tokens, temperature, quiet=True
                )
            if usage.get("total_tokens"):
                sub_ctx.last_prompt_tokens = int(usage["total_tokens"])

            if not tool_calls:
                final_text = text.strip()
                break

            sub_ctx.append("assistant", text, tool_calls=tool_calls)
            for tc in tool_calls:
                fn = tc.get("function", {})
                tname = fn.get("name", "")
                if readonly and tname not in READONLY_TOOL_NAMES:
                    result = f"Denied: '{tname}' is disabled for read-only subagent '{persona.name}'."
                elif tname == "spawn_agent":
                    result = "Denied: recursive spawn_agent is not allowed."
                else:
                    raw_args = fn.get("arguments", "{}")
                    try:
                        targs = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    except json.JSONDecodeError:
                        targs = {}
                    result = sub_tools.execute(tname, targs)
                sub_ctx.append("tool", result, tool_name=tname)

        if not quiet_console and not (statusbar is not None and getattr(statusbar, "enabled", False)):
            sys.stdout.write("\r\x1b[2K")
            sys.stdout.flush()
    finally:
        if statusbar is not None:
            statusbar.finish_task(task_key)

    if not final_text:
        final_text = "(subagent returned no final summary)"
    if len(final_text) > max_return_chars:
        final_text = final_text[:max_return_chars] + "\n... [subagent summary truncated]"
    return f"[Subagent:{persona.name} Summary]\n{final_text}"


def run_parallel_subagents(
    *,
    workspace: Path,
    tasks: list[tuple[str, str]],
    active_model: str,
    agent_registry: AgentRegistry,
    skill_registry: SkillRegistry,
    auto_approve: bool = False,
    context_window: int = 16384,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    max_workers: int = 4,
    completion_fn=stream_chat_completion,
    statusbar=None,
) -> list[tuple[str, str, str]]:
    """Run multiple isolated subagents concurrently with live per-agent status bar chips.

    `tasks`: list of `(role, prompt)` tuples.
    Returns list of `(role, prompt, summary)` in original task order.
    """
    if not tasks:
        return []
    workers = max(1, min(max_workers, len(tasks)))
    results: list[tuple[str, str, str] | None] = [None] * len(tasks)

    def _run_one(idx: int, role: str, prompt: str) -> tuple[int, str, str, str]:
        tid = f"sub:{role}#{idx + 1}"
        try:
            summary = run_subagent(
                workspace=workspace,
                task=prompt,
                active_model=active_model,
                agent_registry=agent_registry,
                skill_registry=skill_registry,
                role=role,
                auto_approve=auto_approve,
                context_window=context_window,
                temperature=temperature,
                max_tokens=max_tokens,
                completion_fn=completion_fn,
                statusbar=statusbar,
                task_id_override=tid,
                quiet_console=True,
            )
        except Exception as exc:
            summary = f"[Subagent:{role} Error] {exc}"
        return idx, role, prompt, summary

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_run_one, i, role, prompt) for i, (role, prompt) in enumerate(tasks)]
        for fut in as_completed(futs):
            idx, role, prompt, summary = fut.result()
            results[idx] = (role, prompt, summary)

    return [r for r in results if r is not None]
