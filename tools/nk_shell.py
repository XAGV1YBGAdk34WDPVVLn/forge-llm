#!/usr/bin/env python3
"""NulKast-LLM Local Agentic Coding & Document CLI (`nk`).

Lean interactive terminal shell importing:
- `nk_tools.py`   : Sandboxed workspace coding/document tools, colored diffs, /undo
- `nk_context.py` : Multi-tier compaction (/shake, /compact), Aider-style /map,
                       Claude-style pinned project rules, oh-my-pi /btw, SQLite WAL sessions
"""

from __future__ import annotations

import json
import os
import re
import readline
import select
import shlex
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

try:
    import termios
except ImportError:
    termios = None  # type: ignore[assignment]

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from nk_context import ContextManager, build_repo_map, estimate_tokens, load_project_rules  # noqa: E402
from nk_tools import AGENT_TOOLS, WorkspaceTools  # noqa: E402

CODE_TOOL_OVERHEAD_TOKENS = estimate_tokens(json.dumps(AGENT_TOOLS, separators=(",", ":"))) + 160

PROJECT_DIR = TOOLS_DIR.parent
CONTAINER_NAME = "nulkast-llm-ui"
BIN_PATH = "./target/release/nk"
HISTORY_FILE = Path.home() / ".nk_history"
SERVER_URL = os.environ.get("NULKAST_URL", "http://127.0.0.1:8205")

IS_TTY = sys.stdout.isatty()
C_BOLD = "\033[1m" if IS_TTY else ""
C_DIM = "\033[2m" if IS_TTY else ""
C_CYAN = "\033[36m" if IS_TTY else ""
C_GREEN = "\033[32m" if IS_TTY else ""
C_YELLOW = "\033[33m" if IS_TTY else ""
C_RED = "\033[31m" if IS_TTY else ""
C_MAGENTA = "\033[35m" if IS_TTY else ""
C_RESET = "\033[0m" if IS_TTY else ""


_ANSI_SGR_RE = re.compile(r"\x1b\[[0-9;]*m")


def rl_prompt(prompt: str) -> str:
    """Wrap ANSI escape sequences in RL_PROMPT_START/END_IGNORE (\\001/\\002) so GNU readline
    computes exact visible column width and wraps long lines cleanly onto subsequent rows."""
    if not prompt or "\x1b[" not in prompt:
        return prompt
    return _ANSI_SGR_RE.sub(lambda m: f"\x01{m.group(0)}\x02", prompt)


def read_multiline_input(prompt: str, input_fn=input) -> str:
    """Read a user prompt with proper readline line-wrapping and multi-line support.

    Supports:
    - Natural terminal wrapping for long single prompts (via `rl_prompt` width markers)
    - Trailing `\\` line continuation (`... ` prompt)
    - Triple-quoted `\"\"\"` multi-line blocks (type or paste multiple lines, end with `\"\"\"`)
    """
    cont_prompt = rl_prompt(f"{C_DIM}... {C_RESET}")
    first = input_fn(rl_prompt(prompt))
    stripped = first.strip()

    # Triple-quote multi-line block mode: `"""` ... `"""`
    if stripped.startswith('"""'):
        after = stripped[3:]
        if after.endswith('"""') and len(after) >= 3:
            return after[:-3].strip()
        lines: list[str] = [after] if after else []
        while True:
            nxt = input_fn(cont_prompt)
            if nxt.strip().endswith('"""'):
                tail = nxt.rstrip()
                tail = tail[:-3]
                if tail:
                    lines.append(tail)
                break
            lines.append(nxt)
        return "\n".join(lines).strip()

    # Trailing backslash `\` continuation mode
    lines = [first]
    while lines[-1].rstrip().endswith("\\") and not lines[-1].rstrip().endswith("\\\\"):
        lines[-1] = lines[-1].rstrip()[:-1]
        lines.append(input_fn(cont_prompt))
    return "\n".join(lines).strip()


def container_running() -> bool:
    res = subprocess.run(
        ["docker", "inspect", "-f", "{{.State.Running}}", CONTAINER_NAME],
        capture_output=True,
        text=True,
    )
    return res.returncode == 0 and res.stdout.strip() == "true"


def build_docker_cmd(nk_args: list[str], interactive: bool = True) -> list[str]:
    use_tty = interactive and sys.stdin.isatty() and sys.stdout.isatty()
    if container_running():
        cmd = ["docker", "exec"]
        if use_tty:
            cmd.append("-it")
        cmd.extend([CONTAINER_NAME, BIN_PATH, *nk_args])
        return cmd
    cmd = ["docker", "compose", "-f", str(PROJECT_DIR / "docker-compose.yml"), "run", "--rm"]
    if not use_tty:
        cmd.append("-T")
    cmd.extend(["nk-dev", BIN_PATH, *nk_args])
    return cmd


def run_nk_docker(nk_args: list[str], interactive: bool = True) -> int:
    return subprocess.run(build_docker_cmd(nk_args, interactive=interactive), cwd=PROJECT_DIR).returncode


def start_web_server(quiet: bool = False) -> None:
    if container_running():
        if not quiet:
            print(f"{C_GREEN}NulKast-LLM server already running at http://localhost:8205{C_RESET}")
        return
    subprocess.run(["docker", "rm", "-f", CONTAINER_NAME], capture_output=True)
    has_nvidia = subprocess.run(["nvidia-smi"], capture_output=True).returncode == 0
    if has_nvidia:
        proj = PROJECT_DIR.name.lower()
        cmd = [
            "docker", "run", "-d",
            "--name", CONTAINER_NAME,
            "--restart", "unless-stopped",
            "-p", "8205:8205",
            "-v", f"{PROJECT_DIR}:/workspace",
            "-v", f"{proj}_nk-cargo-target:/workspace/target",
            "-v", f"{proj}_nk-models:/data/models",
            "-e", "NULKAST_HOST=0.0.0.0",
            "-e", "NULKAST_PORT=8205",
            "-e", "NULKAST_DATA_DIR=/data/models",
            "-e", "NULKAST_WEB_DIR=/workspace/web",
            "-e", "NULKAST_BACKEND=auto",
            "--gpus", "all",
            "nulkast-llm-dev:cpu",
            "/workspace/target/release/nk", "serve",
        ]
    else:
        cmd = [
            "docker", "compose", "-f", str(PROJECT_DIR / "docker-compose.yml"),
            "run", "-d", "--name", CONTAINER_NAME, "-p", "8205:8205",
            "nk-dev", BIN_PATH, "serve", "--host", "0.0.0.0", "--port", "8205", "--web-dir", "web",
        ]
    res = subprocess.run(cmd, cwd=PROJECT_DIR, capture_output=True, text=True)
    if not quiet:
        if res.returncode == 0:
            print(f"{C_GREEN}Started NulKast-LLM server at http://localhost:8205{C_RESET}")
        else:
            print(f"{C_RED}Failed to start server:{C_RESET} {res.stderr.strip()}")


def stop_web_server() -> None:
    subprocess.run(["docker", "rm", "-f", CONTAINER_NAME], capture_output=True)
    print(f"{C_YELLOW}Stopped {CONTAINER_NAME}.{C_RESET}")


def ensure_server_running() -> bool:
    try:
        with urllib.request.urlopen(f"{SERVER_URL}/api/health", timeout=1.5) as r:
            if r.status == 200:
                return True
    except Exception:
        pass
    print(f"{C_DIM}Starting local NulKast-LLM server on {SERVER_URL}...{C_RESET}")
    start_web_server(quiet=True)
    for _ in range(20):
        try:
            with urllib.request.urlopen(f"{SERVER_URL}/api/health", timeout=1.0) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.25)
    return False


def delete_model(target: str) -> tuple[bool, str]:
    """Delete an installed model (via live server API to also free VRAM immediately, else Docker CLI)."""
    try:
        req = urllib.request.Request(
            f"{SERVER_URL}/api/delete",
            data=json.dumps({"name": target}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="DELETE",
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            res = json.loads(r.read().decode())
        freed_mb = res.get("freed_bytes", 0) / (1024 * 1024)
        vram_note = " (VRAM unloaded)" if res.get("unloaded_vram") else ""
        return True, f"Removed {target} — freed {freed_mb:.1f} MiB{vram_note}"
    except urllib.error.HTTPError as e:
        try:
            err = json.loads(e.read().decode()).get("error", str(e))
        except Exception:
            err = str(e)
        return False, f"Failed to remove '{target}': {err}"
    except Exception:
        rc = run_nk_docker(["rm", target], interactive=False)
        return (rc == 0, f"Removed {target}" if rc == 0 else f"Failed to remove '{target}'")


def fetch_installed_models() -> list[dict]:
    try:
        with urllib.request.urlopen(f"{SERVER_URL}/api/tags", timeout=1.5) as r:
            return json.loads(r.read().decode()).get("models", [])
    except Exception:
        return []


def print_opencode_config(active_model: str | None = None) -> None:
    models = fetch_installed_models()
    model_id = active_model or (models[0]["name"] if models else "ollama:qwen2.5-coder:7b")
    model_map = {
        m["name"]: {"name": m["name"], "limit": {"context": 16384, "output": 2048}}
        for m in models
    } or {model_id: {"name": model_id, "limit": {"context": 16384, "output": 2048}}}
    cfg = {
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            "nulkast": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "NulKast-LLM (Local)",
                "options": {"baseURL": "http://localhost:8205/v1", "apiKey": "nk-local"},
                "models": model_map,
            }
        },
        "model": f"nk/{model_id}",
    }
    print(f"{C_BOLD}OpenCode (`opencode.json`) / OpenAI-Compatible Client Config:{C_RESET}")
    print(json.dumps(cfg, indent=2))
    print(f"\n{C_DIM}Also works with Aider (`--openai-api-base http://localhost:8205/v1`), Cline, Continue, and Cursor.{C_RESET}")


class TurnCancelled(Exception):
    """Raised when the user presses Esc or Ctrl-C to stop the current turn."""


class _EscCancelMonitor:
    """Watches TTY stdin for bare `Esc` presses during streaming/prefill without breaking Ctrl-C."""

    def __init__(self, on_cancel=None) -> None:
        self.cancelled = threading.Event()
        self._stop = threading.Event()
        self._on_cancel = on_cancel
        self._orig_attrs = None
        self._fd: int | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "_EscCancelMonitor":
        if termios is None or not sys.stdin.isatty():
            return self
        try:
            self._fd = sys.stdin.fileno()
            self._orig_attrs = termios.tcgetattr(self._fd)
            new_attrs = termios.tcgetattr(self._fd)
            # Disable canonical line buffering and echo, but KEEP ISIG so Ctrl-C still raises KeyboardInterrupt!
            new_attrs[3] &= ~(termios.ICANON | termios.ECHO)
            new_attrs[6][termios.VMIN] = 0
            new_attrs[6][termios.VTIME] = 0
            termios.tcsetattr(self._fd, termios.TCSADRAIN, new_attrs)
            self._thread = threading.Thread(target=self._watch, daemon=True)
            self._thread.start()
        except Exception:
            self._orig_attrs = None
            self._fd = None
        return self

    def _watch(self) -> None:
        fd = self._fd
        if fd is None:
            return
        while not self._stop.is_set():
            try:
                ready, _, _ = select.select([fd], [], [], 0.05)
            except Exception:
                break
            if not ready:
                continue
            try:
                ch = os.read(fd, 1)
            except OSError:
                break
            if ch == b"\x1b":
                # Distinguish bare Esc from ANSI escape sequences (e.g. arrow keys send \x1b[A).
                try:
                    more, _, _ = select.select([fd], [], [], 0.025)
                except Exception:
                    more = []
                if more:
                    try:
                        os.read(fd, 16)
                    except OSError:
                        pass
                    continue
                self.cancelled.set()
                if self._on_cancel is not None:
                    try:
                        self._on_cancel()
                    except Exception:
                        pass
                break

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.2)
        if self._fd is not None and self._orig_attrs is not None and termios is not None:
            try:
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._orig_attrs)
            except Exception:
                pass


def stream_chat_completion(
    model: str,
    messages: list[dict],
    tools: list[dict] | None,
    max_tokens: int,
    temperature: float,
) -> tuple[str, list[dict], dict, dict]:
    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    if tools:
        payload["tools"] = tools

    req = urllib.request.Request(
        f"{SERVER_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    full_text = ""
    tool_calls: list[dict] = []
    perf: dict = {}
    usage: dict = {}
    finish_reason: str | None = None
    in_think = False

    sys.stdout.write(f"{C_DIM}⏳ Sending request to {model}... (Esc / Ctrl-C to stop){C_RESET}")
    sys.stdout.flush()
    status_shown = True
    resp_holder: list = []

    def _abort_stream() -> None:
        if resp_holder:
            r = resp_holder[0]
            try:
                if getattr(r, "fp", None) is not None and getattr(r.fp, "raw", None) is not None:
                    sock = getattr(r.fp.raw, "_sock", None)
                    if sock is not None:
                        sock.shutdown(2)
            except Exception:
                pass

    esc_mon = _EscCancelMonitor(on_cancel=_abort_stream)
    try:
        with esc_mon:
            with urllib.request.urlopen(req, timeout=300) as resp:
                resp_holder.append(resp)
                for raw_line in resp:
                    if esc_mon.cancelled.is_set():
                        raise TurnCancelled("Cancelled via Esc")
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        obj = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if "nk_status" in obj:
                        st = obj["nk_status"]
                        phase = st.get("phase", "")
                        if phase == "loading":
                            sys.stdout.write(f"\r{C_DIM}⏳ Loading {model}...{' ' * 24}{C_RESET}")
                        elif phase == "prefill":
                            done = st.get("done", 0)
                            total = st.get("total", 0)
                            tps = st.get("tok_s", 0.0)
                            eta = ((total - done) / tps) if tps > 0.1 else 0.0
                            eta_s = f" (~{eta:.0f}s left)" if eta >= 1.0 else ""
                            sys.stdout.write(
                                f"\r{C_DIM}⏳ Prefilling prompt: {done}/{total} tok ({tps:.1f} tok/s){eta_s}{' ' * 12}{C_RESET}"
                            )
                        elif phase == "tool_call":
                            tc_toks = st.get("tokens", 0)
                            sys.stdout.write(
                                f"\r{C_DIM}⚙ Generating tool call ({tc_toks} tok)...{' ' * 20}{C_RESET}"
                            )
                        sys.stdout.flush()
                        status_shown = True
                        continue
                    if "error" in obj:
                        if status_shown:
                            sys.stdout.write("\r" + " " * 72 + "\r")
                            status_shown = False
                        print(f"{C_RED}Server error: {obj['error']}{C_RESET}")
                        break
                    if "nk_perf" in obj:
                        perf = obj["nk_perf"]
                    if "usage" in obj:
                        usage = obj["usage"]
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    if choices[0].get("finish_reason"):
                        finish_reason = choices[0]["finish_reason"]
                    delta = choices[0].get("delta") or {}
                    if delta.get("tool_calls"):
                        tool_calls.extend(delta["tool_calls"])
                    piece = delta.get("content") or ""
                    if piece:
                        if status_shown:
                            sys.stdout.write("\r" + " " * 72 + "\r")
                            status_shown = False
                        full_text += piece
                        if "<think>" in piece or "[THINK]" in piece:
                            in_think = True
                            sys.stdout.write(f"{C_DIM}")
                        sys.stdout.write(piece)
                        if "</think>" in piece or "[/THINK]" in piece:
                            in_think = False
                            sys.stdout.write(f"{C_RESET}\n")
                        sys.stdout.flush()
            if esc_mon.cancelled.is_set():
                raise TurnCancelled("Cancelled via Esc")
    except (KeyboardInterrupt, TurnCancelled) as exc:
        _abort_stream()
        if status_shown:
            sys.stdout.write("\r" + " " * 72 + "\r")
        if in_think:
            sys.stdout.write(C_RESET)
        reason = "Esc" if (isinstance(exc, TurnCancelled) or esc_mon.cancelled.is_set()) else "Ctrl-C"
        print(f"\n{C_YELLOW}[stopped via {reason} — back to prompt]{C_RESET}")
        raise TurnCancelled(reason) from None
    except Exception:
        if esc_mon.cancelled.is_set():
            if status_shown:
                sys.stdout.write("\r" + " " * 72 + "\r")
            if in_think:
                sys.stdout.write(C_RESET)
            print(f"\n{C_YELLOW}[stopped via Esc — back to prompt]{C_RESET}")
            raise TurnCancelled("Esc") from None
        raise

    if status_shown:
        sys.stdout.write("\r" + " " * 72 + "\r")
    if in_think:
        sys.stdout.write(C_RESET)
    print()
    if finish_reason == "length" and not tool_calls:
        print(
            f"{C_YELLOW}[truncated: hit max_tokens={max_tokens} — run /tokens {max_tokens * 2} or say 'continue']{C_RESET}"
        )
    return full_text, tool_calls, perf, usage


def fetch_server_context_window() -> int | None:
    """Query live server `max_seq` (loaded model) or `recommended_max_ctx` (hardware profile)."""
    try:
        with urllib.request.urlopen(f"{SERVER_URL}/api/diagnostics", timeout=1.5) as r:
            d = json.loads(r.read().decode())
        lm = d.get("loaded_model")
        if lm and lm.get("max_seq"):
            return int(lm["max_seq"])
    except Exception:
        pass
    try:
        with urllib.request.urlopen(f"{SERVER_URL}/api/hardware", timeout=1.5) as r:
            hw = json.loads(r.read().decode())
        if hw.get("recommended_max_ctx"):
            return int(hw["recommended_max_ctx"])
    except Exception:
        pass
    return None


def print_diagnostics() -> None:
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(f"{SERVER_URL}/api/diagnostics", timeout=5) as r:
            d = json.loads(r.read().decode())
        ping_ms = (time.perf_counter() - t0) * 1000.0
    except Exception as e:
        print(f"{C_RED}Server unreachable at {SERVER_URL}: {e}{C_RESET}")
        return
    be = d.get("backend", {})
    lm = d.get("loaded_model")
    lp = d.get("last_perf")
    pc = d.get("prefix_cache")
    fs = d.get("nkstream")
    gpu = d.get("gpu_readiness", {})
    print(f"{C_BOLD}NulKast-LLM Diagnostics{C_RESET} ({SERVER_URL}, ping {ping_ms:.1f} ms)")
    print(f"  Backend  : {C_CYAN}{be.get('device')}{C_RESET} | ISA: {be.get('simd_isa')} | threads={be.get('threads')}")
    if gpu:
        print(f"  GPU      : {C_DIM}{gpu.get('hint', 'unknown')}{C_RESET}")
    print(f"  Catalog  : {d.get('installed_models')} installed | {d.get('active_jobs')} active pull jobs")
    if lm:
        dialect = lm.get("chat_dialect")
        tpl_eng = lm.get("template_engine")
        dialect_s = f", dialect={dialect}" + (f"/{tpl_eng}" if tpl_eng else "") if dialect else ""
        print(f"  Loaded   : {C_GREEN}{lm['name']}{C_RESET} (arch={lm['arch']}{dialect_s}, {lm['layers']}L, dim={lm['dim']}, ctx={lm.get('max_seq')})")
    else:
        print(f"  Loaded   : {C_DIM}(none — will load on first prompt){C_RESET}")
    if fs:
        print(
            f"  Stream   : KV={fs.get('kv_format')} ({fs.get('kv_budget_mb')} MiB) | "
            f"Tier-0 VRAM={fs.get('tier0_layers')}L | Tier-1 Ping-Pong={fs.get('tier1_streamed_layers')}L | "
            f"VRAM free={fs.get('vram_free_mb')}/{fs.get('vram_total_mb')} MiB"
        )
    if pc:
        kvc = pc.get("kv_compactions", 0)
        kve = pc.get("kv_tokens_evicted", 0)
        kv_s = f" | KV compactions={kvc} ({kve} evicted)" if kvc or kve else ""
        print(
            f"  Cache    : {pc.get('cached_tokens', 0)} tok cached | "
            f"{pc.get('cache_hits', 0)} hits | {pc.get('tokens_reused', 0)} prompt tok saved{kv_s}"
        )
    if lp:
        cached = lp.get("cached_prompt_tokens", 0)
        cached_s = f", cached={cached}" if cached else ""
        print(
            f"  Last Run : prompt={lp['prompt_tokens']} tok{cached_s} ({lp['prefill_tok_s']:.1f} tok/s, TTFT={lp['prefill_ms']:.0f} ms) | "
            f"gen={lp['generated_tokens']} tok ({lp['decode_tok_s']:.1f} tok/s)"
        )


def print_hardware_recommendations() -> None:
    try:
        with urllib.request.urlopen(f"{SERVER_URL}/api/hardware", timeout=5) as r:
            hw = json.loads(r.read().decode())
    except Exception as e:
        print(f"{C_RED}Server unreachable at {SERVER_URL}: {e}{C_RESET}")
        return
    print(f"{C_BOLD}NulKast-LLM Hardware Advisor{C_RESET}")
    print(f"  Profile  : {C_CYAN}{hw.get('profile')}{C_RESET}")
    print(f"  Backend  : {hw.get('backend')} | KV: {hw.get('kv_format')} | Recommended ctx={hw.get('recommended_max_ctx')}")
    print(f"  Memory   : VRAM {hw.get('vram_free_mb')}/{hw.get('vram_total_mb')} MiB free | Host RAM {hw.get('host_ram_mb')} MiB")
    print(f"\n{C_BOLD}Recommended Coding Models for Your Machine:{C_RESET}")
    for rec in hw.get("recommendations", []):
        print(f"  {C_GREEN}• {rec['role']}{C_RESET} ({rec['size_gb']} GiB · {rec['tier']})")
        print(f"    {C_DIM}nk pull {rec['pull']}{C_RESET}")


def run_benchmark(model: str, gen_tokens: int = 24) -> None:
    print(f"{C_DIM}Running benchmark on {model} ({gen_tokens} tokens)...{C_RESET}")
    req = urllib.request.Request(
        f"{SERVER_URL}/api/bench",
        data=json.dumps({"model": model, "gen_tokens": gen_tokens}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            b = json.loads(r.read().decode())
        print(f"{C_BOLD}Benchmark Result — {b['model']} ({b['arch']}){C_RESET}")
        print(f"  Load / TTFT : {b['load_ms']} ms load | {b['prefill_ms']} ms prefill ({b['prompt_tokens']} tok)")
        print(f"  Prefill     : {C_CYAN}{b['prefill_tok_s']} tok/s{C_RESET}")
        print(f"  Decode      : {C_GREEN}{b['decode_tok_s']} tok/s{C_RESET} ({b['generated_tokens']} tok in {b['decode_ms']} ms)")
        print(f"  Bandwidth   : {b['eff_bw_gbs']} GB/s effective weight read")
    except Exception as e:
        print(f"{C_RED}Benchmark failed: {e}{C_RESET}")


def _sample_nvidia_smi() -> dict | None:
    """Query live NVIDIA GPU telemetry via nvidia-smi (best-effort, returns None if unavailable)."""
    fields = [
        "name",
        "pstate",
        "power.draw",
        "power.limit",
        "clocks.gr",
        "clocks.mem",
        "memory.used",
        "memory.total",
        "utilization.gpu",
    ]
    try:
        r = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if r.returncode != 0 or not r.stdout.strip():
            return None
        parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
        if len(parts) < len(fields):
            return None

        def _f(val: str) -> float | None:
            try:
                return float(val)
            except ValueError:
                return None

        return {
            "name": parts[0],
            "pstate": parts[1],
            "power_draw_w": _f(parts[2]),
            "power_limit_w": _f(parts[3]),
            "clock_gr_mhz": _f(parts[4]),
            "clock_mem_mhz": _f(parts[5]),
            "mem_used_mb": _f(parts[6]),
            "mem_total_mb": _f(parts[7]),
            "util_gpu_pct": _f(parts[8]),
        }
    except Exception:
        return None


def _fetch_diagnostics() -> dict | None:
    try:
        with urllib.request.urlopen(f"{SERVER_URL}/api/diagnostics", timeout=5) as r:
            return json.loads(r.read().decode())
    except Exception:
        return None


def run_doctor(model_arg: str | None = None) -> None:
    """One-command diagnostic, under-load GPU telemetry, benchmark, and bottleneck report."""
    print_diagnostics()
    diag_before = _fetch_diagnostics() or {}
    models = fetch_installed_models()
    if models:
        print(f"\n{C_BOLD}Installed Models ({len(models)}):{C_RESET}")
        for i, m in enumerate(models, 1):
            badge = format_vram_badge(m)
            badge_s = f" {badge}" if badge else ""
            print(f"  [{i}] {m['name']} {C_DIM}({m['size'] / 1048576:.1f} MiB){C_RESET}{badge_s}")

    loaded_name = (diag_before.get("loaded_model") or {}).get("name")
    target = (
        (resolve_model_choice(model_arg, models) or model_arg)
        if model_arg
        else (loaded_name or pick_default_model(models))
    )

    peak_gpu: dict | None = None
    if target:
        stop_poll = threading.Event()
        samples: list[dict] = []

        def _poll_gpu() -> None:
            while not stop_poll.is_set():
                s = _sample_nvidia_smi()
                if s:
                    samples.append(s)
                stop_poll.wait(0.35)

        t = threading.Thread(target=_poll_gpu, daemon=True)
        t.start()
        print()
        try:
            run_benchmark(target, gen_tokens=32)
        finally:
            stop_poll.set()
            t.join(timeout=2.0)
        if samples:
            peak_gpu = max(
                samples,
                key=lambda s: (s.get("util_gpu_pct") or -1.0, s.get("power_draw_w") or -1.0),
            )
    else:
        print(f"\n{C_YELLOW}No model installed yet — skipping benchmark (run `nk recommend` to pull one).{C_RESET}")

    if peak_gpu is None:
        peak_gpu = _sample_nvidia_smi()

    diag = _fetch_diagnostics() or diag_before
    fs = diag.get("nkstream") or {}
    be = diag.get("backend") or {}
    gpu_ready = diag.get("gpu_readiness") or {}

    if fs and not diag_before.get("nkstream"):
        print(
            f"\n{C_BOLD}Active Stream Layout:{C_RESET}\n"
            f"  KV={fs.get('kv_format')} ({fs.get('kv_budget_mb')} MiB) | "
            f"Tier-0 VRAM={fs.get('tier0_layers')}L | Tier-1 Ping-Pong={fs.get('tier1_streamed_layers')}L | "
            f"VRAM free={fs.get('vram_free_mb')}/{fs.get('vram_total_mb')} MiB"
        )

    if peak_gpu:
        pw = f"{peak_gpu['power_draw_w']:.1f}W" if peak_gpu["power_draw_w"] is not None else "n/a"
        pl = f"{peak_gpu['power_limit_w']:.0f}W" if peak_gpu["power_limit_w"] is not None else "n/a"
        cg = f"{peak_gpu['clock_gr_mhz']:.0f} MHz" if peak_gpu["clock_gr_mhz"] is not None else "n/a"
        cm = f"{peak_gpu['clock_mem_mhz']:.0f} MHz" if peak_gpu["clock_mem_mhz"] is not None else "n/a"
        mu = f"{peak_gpu['mem_used_mb']:.0f}" if peak_gpu["mem_used_mb"] is not None else "?"
        mt = f"{peak_gpu['mem_total_mb']:.0f}" if peak_gpu["mem_total_mb"] is not None else "?"
        ut = f"{peak_gpu['util_gpu_pct']:.0f}%" if peak_gpu["util_gpu_pct"] is not None else "n/a"
        print(f"\n{C_BOLD}GPU Telemetry (peak under load):{C_RESET}")
        print(f"  GPU    : {C_CYAN}{peak_gpu['name']}{C_RESET} | P-State: {peak_gpu['pstate']} | Util: {ut}")
        print(f"  Power  : {pw} / {pl} | Clocks: {cg} core, {cm} mem | VRAM: {mu}/{mt} MiB")

    warnings: list[str] = []
    if str(be.get("device", "")).lower() == "cpu" and gpu_ready.get("nvidia_device"):
        warnings.append(
            "Backend fell back to CPU even though an NVIDIA GPU is visible inside the container — "
            "run `docker logs nulkast-llm-ui --tail 25` to inspect the CUDA init message."
        )
    t1 = int(fs.get("tier1_streamed_layers") or 0)
    if t1 > 0:
        warnings.append(
            f"Model is spilling {t1} layer(s) over PCIe (Tier-1 Ping-Pong), which throttles decode — "
            "run `nk recommend` and pull a 100%-VRAM quant for full speed."
        )
    if peak_gpu and target:
        pstate = str(peak_gpu.get("pstate") or "").upper()
        pdraw = peak_gpu.get("power_draw_w")
        plim = peak_gpu.get("power_limit_w")
        cmem = peak_gpu.get("clock_mem_mhz")
        if pstate == "P8" or (cmem is not None and cmem < 1000.0) or (
            pdraw is not None and plim is not None and plim >= 40.0 and pdraw < 20.0
        ):
            warnings.append(
                f"GPU stayed power/clock-throttled under load (P-State={pstate}, {pdraw or 0:.1f}W, "
                f"mem={cmem or 0:.0f} MHz) — check AC adapter (avoid low-wattage USB-C docks) "
                "and laptop Performance/Thermal profile."
            )

    print(f"\n{C_BOLD}Bottleneck Check:{C_RESET}")
    if warnings:
        for w in warnings:
            print(f"  {C_YELLOW}⚠ {w}{C_RESET}")
    else:
        print(f"  {C_GREEN}✓ No obvious bottlenecks detected.{C_RESET}")


def short_model_label(name: str | None) -> str:
    if not name:
        return "no-model"
    tail = name.split("/")[-1]
    return tail[:22] + ("…" if len(tail) > 22 else "")


def resolve_model_choice(arg: str, cached_models: list[dict]) -> str | None:
    if arg.isdigit():
        idx = int(arg) - 1
        return cached_models[idx]["name"] if 0 <= idx < len(cached_models) else None
    for m in cached_models:
        if m["name"] == arg:
            return m["name"]
    low = arg.lower()
    matches = [m["name"] for m in cached_models if low in m["name"].lower()]
    return matches[0] if len(matches) == 1 else (arg if matches else None)


def print_help() -> None:
    print(f"""{C_BOLD}NulKast-LLM Local Agent Commands:{C_RESET}
  {C_CYAN}/mode code|ask{C_RESET}        Switch between coding/doc agent (`code`) and pure chat (`ask`)
  {C_CYAN}/shake{C_RESET}                Salience-aware observation masking (zero LLM cost, keeps turn IDs)
  {C_CYAN}/compact [--llm]{C_RESET}      Prefix-pinned 7-section handoff compaction (fast default, or --llm)
  {C_CYAN}/ctx{C_RESET}                  Inspect live context budget, WorkingSet dedup, and FTS5 recall stats
  {C_CYAN}/history <query>{C_RESET}      Search lossless SQLite FTS5 session transcript (incl. compacted turns)
  {C_CYAN}/turn <id>{C_RESET}            Read exact verbatim text of any earlier turn by ID
  {C_CYAN}/btw <question>{C_RESET}       Ask an isolated side question without polluting session context
  {C_CYAN}/map{C_RESET}                  Print Aider-style compact structural repo map of this workspace
  {C_CYAN}/sessions{C_RESET} | {C_CYAN}/resume <id>{C_RESET} List or resume persisted SQLite WAL sessions
  {C_CYAN}/new{C_RESET} | {C_CYAN}/export <file>{C_RESET} Start fresh session or export full raw transcript to Markdown
  {C_CYAN}/undo{C_RESET}                 Revert the last file write/edit made by the agent
  {C_CYAN}/list{C_RESET} | {C_CYAN}/model <#|name>{C_RESET} List or switch active model
  {C_CYAN}/pull <spec>{C_RESET} | {C_CYAN}/rm <#>{C_RESET} Pull from Ollama/HF or remove model
  {C_CYAN}/diag{C_RESET} | {C_CYAN}/bench [N]{C_RESET} | {C_CYAN}/doctor{C_RESET} Diagnostics, speed benchmark, or full GPU/bottleneck check
  {C_CYAN}/tokens <N>{C_RESET} | {C_CYAN}/temp <T>{C_RESET} | {C_CYAN}/steps <N>{C_RESET} Tune max_tokens (4096), temp (0.6), tool steps (30)
  {C_CYAN}/opencode{C_RESET}             Print `opencode.json` config to connect OpenCode to NulKast-LLM
  {C_CYAN}/yes{C_RESET} | {C_CYAN}/yolo{C_RESET}          Toggle auto-approve for all shell/web tool calls (CLI: `nk -y`)
  {C_CYAN}/serve{C_RESET} | {C_CYAN}/stop{C_RESET} | {C_CYAN}/exit{C_RESET} Manage Web UI (:8205) or quit (Esc / Ctrl-C stops current turn)
  {C_DIM}Multi-line input: end a line with `\\` to continue, or wrap blocks in `\"\"\"` ... `\"\"\"`.{C_RESET}""")


def format_vram_badge(model_info: dict) -> str:
    fit = model_info.get("vram_fit", "")
    if fit == "full_gpu":
        return f"{C_GREEN}[100% GPU]{C_RESET}"
    if fit == "hybrid":
        return f"{C_YELLOW}[Hybrid GPU+RAM — slower]{C_RESET}"
    if fit == "cpu":
        return f"{C_DIM}[CPU]{C_RESET}"
    return ""


def pick_default_model(models: list[dict]) -> str | None:
    """Prefer the fastest 100%-GPU model on startup over a PCIe-spilled hybrid model."""
    for m in models:
        if m.get("vram_fit") == "full_gpu":
            return m["name"]
    return models[0]["name"] if models else None


def run_repl(auto_yes: bool = False, initial_model: str | None = None) -> int:
    try:
        if HISTORY_FILE.exists():
            readline.read_history_file(HISTORY_FILE)
    except Exception:
        pass

    workspace = Path.cwd()
    ctx = ContextManager(workspace)
    tools_exec = WorkspaceTools(workspace, auto_approve_shell=auto_yes, context_manager=ctx)
    pinned_rules = load_project_rules(workspace)

    ensure_server_running()
    srv_ctx = fetch_server_context_window()
    if srv_ctx:
        ctx.sync_context_window(srv_ctx)
    models = fetch_installed_models()
    active_model: str | None = (
        resolve_model_choice(initial_model, models) if initial_model else None
    ) or pick_default_model(models)
    mode = "code"
    max_tokens = 4096
    max_code_steps = 30
    temperature = 0.6
    custom_system: str | None = None

    print(f"{C_BOLD}NulKast-LLM Agent{C_RESET} {C_DIM}({workspace} | session {ctx.session_id} | ctx={ctx.context_window}){C_RESET}")
    if pinned_rules:
        print(f"{C_DIM}Pinned project rules loaded (survives compaction).{C_RESET}")
    active_meta = next((m for m in models if m["name"] == active_model), {})
    badge = format_vram_badge(active_meta)
    badge_s = f" {badge}" if badge else ""
    auto_s = f" | {C_YELLOW}AUTO-YES (-y){C_RESET}" if auto_yes else ""
    print(f"Model: {C_CYAN}{active_model or 'none'}{C_RESET}{badge_s} | Mode: {C_GREEN}{mode}{C_RESET}{auto_s} | {C_DIM}Esc/Ctrl-C stops turn · /help{C_RESET}")

    def make_system_prompt() -> str:
        base = custom_system or (
            f"You are NulKast, a concise local coding and document agent working directly in `{workspace}`. "
            "When asked to inspect, audit, explain, edit, or create code/files in this workspace, "
            "immediately use your tools (list_dir, read_file, grep_search, write_file, edit_file, run_command) "
            "instead of asking the user to paste files. "
            "Work efficiently: use grep_search and targeted read_file ranges instead of paginating entire 1000-line files; "
            "run existing tests early via run_command (e.g. unittest/pytest/cargo test); "
            "keep internal reasoning brief and action-oriented; "
            "when asked to fix issues, apply concrete edit_file changes and re-run tests to verify before concluding."
            if mode == "code"
            else "You are NulKast, a helpful, concise local AI assistant."
        )
        if pinned_rules:
            base = f"{base}\n\n{pinned_rules}"
        return base

    while True:
        label = short_model_label(active_model)
        tool_overhead = CODE_TOOL_OVERHEAD_TOKENS if mode == "code" else 0
        pct = ctx.usage_pct(make_system_prompt(), tool_overhead=tool_overhead)
        pct_color = C_RED if pct >= 80 else (C_YELLOW if pct >= 60 else C_DIM)
        yolo_tag = f" {C_YELLOW}auto-yes{C_RESET}" if (tools_exec.auto_approve_shell and tools_exec.auto_approve_web) else ""
        prompt_str = (
            f"{C_BOLD}nk{C_RESET} [{C_GREEN}{mode}{C_RESET} {C_CYAN}{label}{C_RESET}{yolo_tag} "
            f"{pct_color}ctx:{pct:.0f}%{C_RESET} {C_DIM}n={max_tokens}{C_RESET}] > "
        )
        print()
        try:
            line = read_multiline_input(prompt_str)
        except KeyboardInterrupt:
            print()
            continue
        except EOFError:
            print()
            break
        if not line:
            continue

        if line.startswith("/"):
            parts = shlex.split(line)
            cmd = parts[0].lower()
            arg = line[len(parts[0]):].strip()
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
                st = ctx.stats(make_system_prompt())
                print(
                    f"{C_BOLD}Context & Compaction Status{C_RESET} (session {C_CYAN}{st['session_id']}{C_RESET})\n"
                    f"  Window   : {st['used_tokens']}/{st['context_window']} tok ({st['usage_pct']}%, reserve={st['reserve_tokens']})\n"
                    f"  Active   : {st['active_messages']} msgs | {st['compactions']} compactions | Prefix-Pinned=ON\n"
                    f"  Memory   : {st['raw_turns_indexed']} raw turns in SQLite {'FTS5' if st['fts5_enabled'] else 'LIKE'} | "
                    f"WorkingSet={st['working_set_files']} files (~{st['dedup_saved_tokens']} tok deduped)"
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
                            None,
                            max_tokens,
                            temperature,
                        )
                    except TurnCancelled:
                        pass
            elif cmd == "/map":
                print(f"{C_BOLD}Workspace Repo Map:{C_RESET}\n{build_repo_map(workspace)}")
            elif cmd == "/sessions":
                for s in ctx.list_sessions():
                    mark = f"{C_GREEN}*{C_RESET}" if s["id"] == ctx.session_id else " "
                    print(f" {mark} {C_CYAN}{s['id']}{C_RESET} | msgs={s['messages']:3d} cmp={s['compactions']} | {s['title']}")
            elif cmd == "/resume":
                if arg and ctx.resume_session(arg):
                    print(f"Resumed session {C_GREEN}{ctx.session_id}{C_RESET} ({len(ctx.active_messages)} active msgs).")
                else:
                    print("Usage: /resume <session_id> (see /sessions)")
            elif cmd == "/export":
                out_p = Path(arg) if arg else workspace / f"nk-session-{ctx.session_id}.md"
                n = ctx.export_markdown(out_p)
                print(f"Exported {n} raw messages to {out_p}")
            elif cmd == "/new":
                sid = ctx.new_session()
                print(f"Started fresh session {C_GREEN}{sid}{C_RESET}")
            elif cmd == "/undo":
                print(tools_exec.undo_last())
            elif cmd == "/list":
                models = fetch_installed_models()
                for i, m in enumerate(models, 1):
                    mark = f"{C_GREEN}*{C_RESET}" if m["name"] == active_model else " "
                    badge = format_vram_badge(m)
                    badge_s = f" {badge}" if badge else ""
                    print(f" {mark} [{i}] {m['name']} {C_DIM}({m['size'] / 1048576:.1f} MiB){C_RESET}{badge_s}")
            elif cmd == "/model":
                models = fetch_installed_models()
                chosen = resolve_model_choice(arg, models) if arg else None
                if chosen:
                    active_model = chosen
                    srv_ctx = fetch_server_context_window()
                    if srv_ctx:
                        ctx.sync_context_window(srv_ctx)
                    print(f"Active model -> {C_GREEN}{active_model}{C_RESET} (ctx={ctx.context_window})")
                else:
                    print(f"Active model: {active_model or 'none'}")
            elif cmd == "/pull":
                if arg and run_nk_docker(["pull", arg]) == 0:
                    active_model = arg
            elif cmd == "/rm":
                models = fetch_installed_models()
                target = resolve_model_choice(arg, models) if arg else None
                if target:
                    ok, msg = delete_model(target)
                    print(f"{C_GREEN if ok else C_RED}{msg}{C_RESET}")
                    models = fetch_installed_models()
                    if active_model == target:
                        active_model = models[0]["name"] if models else None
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

        ctx.append("user", line)
        sys_prompt = make_system_prompt()
        tool_overhead = CODE_TOOL_OVERHEAD_TOKENS if mode == "code" else 0

        max_steps = max_code_steps if mode == "code" else 1
        seen_reads: set[tuple[str, int, int]] = set()
        try:
            for _step in range(max_steps):
                # Hard pre-send budget gate runs before EVERY step (including after parallel multi-file reads!)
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
                # On the final step of a multi-tool chain, keep AGENT_TOOLS (preserves 100% KV prefix cache!)
                # and inject a transient synthesis directive so the model writes its final answer cleanly.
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
                tools_param = AGENT_TOOLS if mode == "code" else None
                text, tool_calls, perf, usage = stream_chat_completion(
                    active_model, req_messages, tools_param, max_tokens, temperature
                )
                if usage.get("total_tokens"):
                    ctx.last_prompt_tokens = int(usage["total_tokens"])
                if perf:
                    cached = perf.get("cached_prompt_tokens", 0)
                    cache_tag = f" | cached: {cached} tok" if cached else ""
                    print(
                        f"{C_DIM}[prefill: {perf.get('prefill_tok_s', 0):.1f} tok/s{cache_tag} | "
                        f"decode: {perf.get('decode_tok_s', 0):.1f} tok/s | ctx: {ctx.usage_pct(sys_prompt, tool_overhead=tool_overhead):.0f}%]{C_RESET}"
                    )

                if not tool_calls:
                    ctx.append("assistant", text)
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
                    print(f"{C_MAGENTA}⚙ Tool: {tname}({json.dumps(targs)[:120]}){C_RESET}")
                    tpath = targs.get("path") if isinstance(targs, dict) else None
                    if tname in ("edit_file", "write_file", "create_document") and tpath:
                        seen_reads = {r for r in seen_reads if r[0] != str(tpath)}
                    if tname == "read_file" and isinstance(targs, dict) and tpath:
                        rk = (str(tpath), int(targs.get("start_line", 1)), int(targs.get("end_line", 0)))
                        if rk in seen_reads:
                            result = (
                                f"Note: you already read {tpath} (start_line={rk[1]}) in this turn and the file has not changed. "
                                "Do not re-read the same lines; proceed to apply edits with edit_file or verify with run_command."
                            )
                        else:
                            seen_reads.add(rk)
                            result = tools_exec.execute(tname, targs)
                    else:
                        result = tools_exec.execute(tname, targs)
                    print(f"{C_DIM}↳ {result[:240]}{'…' if len(result) > 240 else ''}{C_RESET}")
                    ctx.append("tool", result, tool_name=tname, tool_path=str(tpath) if tpath else None)
        except TurnCancelled:
            pass
        except KeyboardInterrupt:
            print(f"\n{C_YELLOW}[stopped via Ctrl-C — back to prompt]{C_RESET}")

    try:
        readline.write_history_file(HISTORY_FILE)
    except Exception:
        pass
    return 0


def parse_repl_flags(argv: list[str]) -> tuple[bool, bool, str | None]:
    """Parse REPL-only flags (`-y`/`--yes`/`--yolo`/`--always-yes`, `-m`/`--model <name>`).

    Returns `(is_repl_invocation, auto_yes, initial_model)`.
    """
    auto_yes = False
    initial_model: str | None = None
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("-y", "--yes", "--yolo", "--always-yes"):
            auto_yes = True
            i += 1
        elif a in ("-m", "--model") and i + 1 < len(argv):
            initial_model = argv[i + 1]
            i += 2
        elif a.startswith("--model="):
            initial_model = a.split("=", 1)[1]
            i += 1
        else:
            return False, False, None
    return True, auto_yes, initial_model


def main() -> int:
    if len(sys.argv) == 1:
        return run_repl()
    is_repl, auto_yes, initial_model = parse_repl_flags(sys.argv[1:])
    if is_repl:
        return run_repl(auto_yes=auto_yes, initial_model=initial_model)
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
        target = sys.argv[2] if len(sys.argv) > 2 else (models[0]["name"] if models else None)
        if not target:
            print("No model installed.")
            return 1
        n = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 24
        run_benchmark(target, n)
        return 0
    return run_nk_docker(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
