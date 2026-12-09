"""Persistent user config (`~/.nk/config.json`), CLI constants, and model selection helpers."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = TOOLS_DIR.parent
CONTAINER_NAME = "nulkast-llm-ui"
BIN_PATH = "./target/release/nk"
NK_HOME = Path(os.environ.get("NULKAST_HOME", str(Path.home() / ".nk")))
CONFIG_FILE = NK_HOME / "config.json"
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


def load_config(config_path: Path | None = None) -> dict:
    """Load persisted user preferences from `~/.nk/config.json` (best-effort)."""
    path = config_path or CONFIG_FILE
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def save_config(updates: dict, config_path: Path | None = None) -> dict:
    """Merge `updates` into `~/.nk/config.json` atomically and return the merged dict."""
    path = config_path or CONFIG_FILE
    cfg = load_config(path)
    cfg.update(updates)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
    except Exception:
        pass
    return cfg


def get_default_model(config_path: Path | None = None) -> str | None:
    val = load_config(config_path).get("default_model")
    return str(val) if isinstance(val, str) and val.strip() else None


def set_default_model(model_name: str, config_path: Path | None = None) -> None:
    if model_name and model_name.strip():
        save_config({"default_model": model_name.strip()}, config_path)


def get_verbose(config_path: Path | None = None) -> bool:
    val = load_config(config_path).get("verbose")
    return bool(val) if isinstance(val, bool) else False


def set_verbose(enabled: bool, config_path: Path | None = None) -> None:
    save_config({"verbose": bool(enabled)}, config_path)


def parse_ctx_value(raw: str) -> tuple[bool, int | None, str | None]:
    """Parse a user context value (`'auto'`, `'32k'`, `'65536'`) -> `(ok, int_or_none_for_auto, err)`."""
    s = (raw or "").strip().lower()
    if not s or s == "auto":
        return True, None, None
    mult = 1
    if s.endswith("k"):
        mult = 1024
        s = s[:-1].strip()
    try:
        val = int(float(s) * mult) if "." in s else int(s) * mult
    except ValueError:
        return False, None, f"Invalid context value '{raw}' (use e.g. `auto`, `16k`, `32k`, `64k`, or `32768`)."
    if val < 512:
        return False, None, f"Context length must be >= 512 tokens (got {val})."
    return True, val, None


def format_ctx_short(tokens: int | None) -> str:
    if not tokens or tokens <= 0:
        return "auto"
    if tokens % 1024 == 0:
        return f"{tokens // 1024}k"
    return str(tokens)


def get_ctx_setting(config_path: Path | None = None) -> int | None:
    """Return persisted context override (`None` means `'auto'`, the default)."""
    val = load_config(config_path).get("ctx")
    if val is None or val == "auto":
        return None
    try:
        n = int(val)
        return n if n >= 512 else None
    except (TypeError, ValueError):
        return None


def set_ctx_setting(max_ctx: int | None, config_path: Path | None = None) -> None:
    save_config({"ctx": "auto" if max_ctx is None else int(max_ctx)}, config_path)


def format_vram_badge(model_info: dict) -> str:
    fit = model_info.get("vram_fit", "")
    if fit == "full_gpu":
        return f"{C_GREEN}[100% GPU]{C_RESET}"
    if fit == "hybrid":
        return f"{C_YELLOW}[Hybrid GPU+RAM — slower]{C_RESET}"
    if fit == "cpu":
        return f"{C_DIM}[CPU]{C_RESET}"
    return ""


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


def pick_default_model(models: list[dict], saved_default: str | None = None) -> str | None:
    """Pick the active model on startup:
    1. User's persisted default model (if still installed)
    2. Fastest 100%-GPU model (over a PCIe-spilled hybrid model)
    3. First installed model
    """
    if saved_default:
        for m in models:
            if m["name"] == saved_default:
                return saved_default
    for m in models:
        if m.get("vram_fit") == "full_gpu":
            return m["name"]
    return models[0]["name"] if models else None
