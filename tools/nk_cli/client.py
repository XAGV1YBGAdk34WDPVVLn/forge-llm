"""Docker container lifecycle and HTTP/SSE streaming client for NulKast-LLM server (:8205)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

from .config import (
    BIN_PATH,
    C_DIM,
    C_GREEN,
    C_RED,
    C_RESET,
    C_YELLOW,
    CONTAINER_NAME,
    PROJECT_DIR,
    SERVER_URL,
)
from .terminal import EscCancelMonitor, TurnCancelled, TypeaheadQueue
from .theme import C_ITALIC, StreamColorizer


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
    """Delete an installed model (via live server API to free VRAM immediately, else Docker CLI)."""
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


def fetch_server_ctx_info(model: str | None = None) -> dict:
    """Query `/api/config/ctx` for active, recommended, native context window and KV cost."""
    qs = f"?model={urllib.parse.quote(model)}" if model else ""
    try:
        with urllib.request.urlopen(f"{SERVER_URL}/api/config/ctx{qs}", timeout=1.5) as r:
            data = json.loads(r.read().decode())
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def set_server_ctx(max_ctx: int | None, model: str | None = None) -> tuple[bool, dict]:
    """Update runtime context window on `nk-server` (`None` = auto) without restarting Docker."""
    payload: dict = {"max_ctx": max_ctx}
    if model:
        payload["model"] = model
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{SERVER_URL}/api/config/ctx",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=3.0) as r:
            data = json.loads(r.read().decode())
            return True, data if isinstance(data, dict) else {}
    except urllib.error.HTTPError as e:
        try:
            err = json.loads(e.read().decode())
        except Exception:
            err = {"error": str(e)}
        return False, err
    except Exception as e:
        return False, {"error": str(e)}


def fetch_server_context_window(model: str | None = None) -> int | None:
    """Query live server `max_seq` (loaded/peeked model) or `recommended_max_ctx`."""
    info = fetch_server_ctx_info(model)
    if info.get("active_max_seq"):
        return int(info["active_max_seq"])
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


class ThinkStreamFilter:
    """Streaming filter that suppresses `<think>...</think>` / `[THINK]...[/THINK]` in compact mode."""

    _OPEN_TAGS = ("<think>", "[THINK]")
    _CLOSE_TAGS = ("</think>", "[/THINK]")
    _MAX_TAG_LEN = 8

    def __init__(self) -> None:
        self.in_think = False
        self.think_tokens = 0
        self._buf = ""

    def feed(self, piece: str) -> str:
        """Consume a streamed chunk and return only visible (non-thinking) text."""
        self._buf += piece
        out: list[str] = []
        while self._buf:
            if not self.in_think:
                idx, tag = self._find_first(self._buf, self._OPEN_TAGS)
                if idx != -1:
                    if idx > 0:
                        out.append(self._buf[:idx])
                    self._buf = self._buf[idx + len(tag):]
                    self.in_think = True
                    continue
                # Only hold back a trailing prefix if it can actually start an open tag (`<think>` / `[THINK]`).
                # Normal English text (e.g. "Let me check that now.") has 0-char holdback and flushes immediately!
                hold = self._trailing_tag_prefix_len(self._buf, self._OPEN_TAGS)
                safe = len(self._buf) - hold
                if safe > 0:
                    out.append(self._buf[:safe])
                    self._buf = self._buf[safe:]
                break
            else:
                self.think_tokens += 1
                idx, tag = self._find_first(self._buf, self._CLOSE_TAGS)
                if idx != -1:
                    self._buf = self._buf[idx + len(tag):].lstrip("\r\n")
                    self.in_think = False
                    continue
                if len(self._buf) > self._MAX_TAG_LEN:
                    self._buf = self._buf[-(self._MAX_TAG_LEN - 1):]
                break
        return "".join(out)

    def flush(self) -> str:
        if self.in_think:
            self._buf = ""
            return ""
        rem = self._buf
        self._buf = ""
        return rem

    @staticmethod
    def _trailing_tag_prefix_len(text: str, tags: tuple[str, ...]) -> int:
        """Return longest suffix length of `text` that is a proper prefix of any tag in `tags`."""
        max_len = min(len(text), max(len(t) for t in tags) - 1)
        for k in range(max_len, 0, -1):
            suf = text[-k:]
            for t in tags:
                if t.startswith(suf):
                    return k
        return 0

    @staticmethod
    def _find_first(text: str, tags: tuple[str, ...]) -> tuple[int, str]:
        best_i = -1
        best_t = ""
        for t in tags:
            i = text.find(t)
            if i != -1 and (best_i == -1 or i < best_i):
                best_i = i
                best_t = t
        return best_i, best_t


def stream_chat_completion(
    model: str,
    messages: list[dict],
    tools: list[dict] | None,
    max_tokens: int,
    temperature: float,
    quiet: bool = False,
    typeahead: TypeaheadQueue | None = None,
    statusbar=None,
    verbose: bool = True,
    verbose_getter=None,
    on_toggle_verbose=None,
) -> tuple[str, list[dict], dict, dict]:
    """Stream an OpenAI-compatible chat completion from :8205 with Esc/Ctrl-C cancellation."""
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
    think_filter = ThinkStreamFilter()
    printed_any = False
    status_shown = False
    ended_with_newline = True
    statusbar_active = bool(statusbar is not None and getattr(statusbar, "enabled", False))
    colorizer = StreamColorizer()

    def _is_verbose() -> bool:
        return bool(verbose_getter()) if verbose_getter is not None else verbose

    if not quiet and not statusbar_active:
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

    esc_mon = EscCancelMonitor(
        on_cancel=_abort_stream,
        typeahead=typeahead,
        on_toggle_verbose=on_toggle_verbose,
    )
    if statusbar is not None and not quiet:
        statusbar.start_task("llm", f"requesting {model.split('/')[-1][:18]}")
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
                        if not quiet:
                            st = obj["nk_status"]
                            phase = st.get("phase", "")
                            ta = typeahead.status_suffix() if typeahead else ""
                            inline_msg = ""
                            if phase == "loading":
                                if statusbar is not None:
                                    statusbar.update_task("llm", f"loading {model.split('/')[-1][:18]}")
                                inline_msg = f"{C_DIM}⏳ Loading {model}...{ta}{C_RESET}"
                            elif phase == "queued":
                                if statusbar is not None:
                                    statusbar.update_task("llm", "queued (GPU busy)")
                                inline_msg = f"{C_DIM}⏳ Waiting for GPU (another session active)...{ta}{C_RESET}"
                            elif phase == "prefill":
                                done = st.get("done", 0)
                                total = st.get("total", 0)
                                tps = st.get("tok_s", 0.0)
                                eta = ((total - done) / tps) if tps > 0.1 else 0.0
                                eta_s = f" (~{eta:.0f}s left)" if eta >= 1.0 else ""
                                if statusbar is not None:
                                    statusbar.update_task("llm", f"prefill {done}/{total} ({tps:.0f} t/s)")
                                inline_msg = (
                                    f"{C_DIM}⏳ Prefilling: {done}/{total} tok ({tps:.1f} tok/s){eta_s}{ta}{C_RESET}"
                                )
                            elif phase == "tool_call":
                                # Immediately flush any buffered trailing text before tool-call generation begins
                                # so a sentence never hangs unfinished while the model writes a long tool payload.
                                if not _is_verbose():
                                    rem = think_filter.flush()
                                    if rem:
                                        if status_shown:
                                            sys.stdout.write("\r\x1b[2K")
                                            status_shown = False
                                        if not printed_any:
                                            sys.stdout.write(f"{C_GREEN}nk ›{C_RESET} ")
                                        sys.stdout.write(colorizer.feed(rem))
                                        sys.stdout.flush()
                                        printed_any = True
                                        ended_with_newline = rem.endswith("\n")
                                tc_toks = st.get("tokens", 0)
                                tc_tool = st.get("tool") or ""
                                tc_label = f"tool-call:{tc_tool} ({tc_toks} tok)" if tc_tool else f"tool-call ({tc_toks} tok)"
                                if statusbar is not None:
                                    statusbar.update_task("llm", tc_label)
                                inline_msg = f"{C_DIM}⚙ Generating {tc_label}...{ta}{C_RESET}"
                            # When the pinned status bar is active, it already displays live phase/progress;
                            # writing `\r...` to stdout would clobber the last streamed line of assistant text.
                            if inline_msg and not statusbar_active:
                                if printed_any and not ended_with_newline:
                                    sys.stdout.write("\n")
                                    ended_with_newline = True
                                sys.stdout.write(f"\r\x1b[2K{inline_msg}")
                                sys.stdout.flush()
                                status_shown = True
                        continue
                    if "error" in obj:
                        if status_shown:
                            sys.stdout.write("\r\x1b[2K")
                            status_shown = False
                        elif printed_any and not ended_with_newline:
                            sys.stdout.write("\n")
                            ended_with_newline = True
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
                        full_text += piece
                        if not quiet:
                            if not _is_verbose():
                                if in_think:
                                    sys.stdout.write(C_RESET)
                                    in_think = False
                                visible = think_filter.feed(piece)
                                if think_filter.in_think and not visible:
                                    if statusbar is not None:
                                        statusbar.update_task("llm", f"thinking ({think_filter.think_tokens} tok)")
                                    if not statusbar_active:
                                        if printed_any and not ended_with_newline:
                                            sys.stdout.write("\n")
                                            ended_with_newline = True
                                        ta = typeahead.status_suffix() if typeahead else ""
                                        sys.stdout.write(
                                            f"\r\x1b[2K{C_DIM}⏳ Thinking ({think_filter.think_tokens} tok)...{ta}{C_RESET}"
                                        )
                                        sys.stdout.flush()
                                        status_shown = True
                                elif visible:
                                    if status_shown:
                                        sys.stdout.write("\r\x1b[2K")
                                        status_shown = False
                                    if statusbar is not None:
                                        statusbar.update_task("llm", f"streaming {model.split('/')[-1][:18]}")
                                    if not printed_any:
                                        sys.stdout.write(f"{C_GREEN}nk ›{C_RESET} ")
                                    sys.stdout.write(colorizer.feed(visible))
                                    sys.stdout.flush()
                                    printed_any = True
                                    ended_with_newline = visible.endswith("\n")
                            else:
                                # Keep think_filter state synced if user toggles back to compact mid-stream.
                                think_filter.feed(piece)
                                if status_shown:
                                    sys.stdout.write("\r\x1b[2K")
                                    status_shown = False
                                if statusbar is not None:
                                    statusbar.update_task("llm", f"streaming {model.split('/')[-1][:18]}")
                                if not printed_any:
                                    sys.stdout.write(f"{C_GREEN}nk ›{C_RESET} ")
                                if "<think>" in piece or "[THINK]" in piece:
                                    in_think = True
                                    sys.stdout.write(f"{C_DIM}{C_ITALIC}")
                                sys.stdout.write(piece if in_think else colorizer.feed(piece))
                                printed_any = True
                                ended_with_newline = piece.endswith("\n")
                                if "</think>" in piece or "[/THINK]" in piece:
                                    in_think = False
                                    sys.stdout.write(f"{C_RESET}\n")
                                    ended_with_newline = True
                                sys.stdout.flush()
            if esc_mon.cancelled.is_set():
                raise TurnCancelled("Cancelled via Esc")
    except (KeyboardInterrupt, TurnCancelled) as exc:
        _abort_stream()
        if status_shown:
            sys.stdout.write("\r\x1b[2K")
        if in_think:
            sys.stdout.write(C_RESET)
        reason = "Esc" if (isinstance(exc, TurnCancelled) or esc_mon.cancelled.is_set()) else "Ctrl-C"
        print(f"\n{C_YELLOW}[stopped via {reason} — back to prompt]{C_RESET}")
        raise TurnCancelled(reason) from None
    except Exception:
        if esc_mon.cancelled.is_set():
            if status_shown:
                sys.stdout.write("\r\x1b[2K")
            if in_think:
                sys.stdout.write(C_RESET)
            print(f"\n{C_YELLOW}[stopped via Esc — back to prompt]{C_RESET}")
            raise TurnCancelled("Esc") from None
        raise
    finally:
        if statusbar is not None and not quiet:
            statusbar.finish_task("llm")

    if not quiet:
        if not _is_verbose():
            rem = think_filter.flush()
            if rem:
                if status_shown:
                    sys.stdout.write("\r\x1b[2K")
                    status_shown = False
                if not printed_any:
                    sys.stdout.write(f"{C_GREEN}nk ›{C_RESET} ")
                sys.stdout.write(colorizer.feed(rem))
                sys.stdout.flush()
                printed_any = True
                ended_with_newline = rem.endswith("\n")
        rst = colorizer.reset_seq()
        if rst:
            sys.stdout.write(rst)
        if status_shown:
            sys.stdout.write("\r\x1b[2K")
        if in_think:
            sys.stdout.write(C_RESET)
        if printed_any and not ended_with_newline:
            sys.stdout.write("\n")
        elif not printed_any and not tool_calls:
            sys.stdout.write("\n")
        sys.stdout.flush()
        if finish_reason == "length" and not tool_calls:
            print(
                f"{C_YELLOW}[truncated: hit max_tokens={max_tokens} — run /tokens {max_tokens * 2} or say 'continue']{C_RESET}"
            )
    return full_text, tool_calls, perf, usage
