#!/usr/bin/env python3
"""NulKast-LLM Local Agentic Coding & Document CLI (`nk`) entrypoint.

Thin launcher delegating to the modular `nk_cli` package:
- `nk_cli/config.py`      : Persistent `~/.nk/config.json`, default model & VRAM badges
- `nk_cli/terminal.py`    : Readline ANSI wrapping, multi-line input, Esc/Ctrl-C monitor
- `nk_cli/client.py`      : Docker container lifecycle & HTTP/SSE streaming client
- `nk_cli/diagnostics.py` : `nk diag`, `nk doctor`, `nk bench`, `nk recommend`, OpenCode config
- `nk_cli/skills.py`      : Token-efficient lazy-loaded `SKILL.md` & subagent registries
- `nk_cli/subagent.py`    : Isolated subagent runner returning compact summaries
- `nk_cli/repl.py`        : Interactive REPL loop, slash commands, and CLI dispatch
"""

from __future__ import annotations

import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

# Re-export public helpers for backward compatibility with tests & tooling.
from nk_cli.config import (  # noqa: E402, F401
    get_default_model,
    load_config,
    pick_default_model,
    resolve_model_choice,
    save_config,
    set_default_model,
)
from nk_cli.repl import main, parse_repl_flags, run_repl  # noqa: E402, F401
from nk_cli.terminal import TurnCancelled, read_multiline_input, rl_prompt  # noqa: E402, F401

if __name__ == "__main__":
    raise SystemExit(main())
