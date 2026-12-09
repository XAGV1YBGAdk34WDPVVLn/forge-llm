"""Git-backed per-turn workspace checkpoints for `/diff` and `/undo` in `nk`."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .config import C_BOLD, C_CYAN, C_DIM, C_GREEN, C_RED, C_RESET, C_YELLOW


@dataclass
class TurnCheckpoint:
    turn_id: int
    label: str
    tree_hash: str
    untracked_before: set[str]


class TurnCheckpointer:
    """Snapshots git working tree state before each agent turn so `/diff` and `/undo` work in 1 command."""

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace.resolve()
        self._stack: list[TurnCheckpoint] = []
        self._counter = 0
        self.enabled = self._is_git_repo()

    def _git(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=str(self.workspace),
            capture_output=True,
            text=True,
            timeout=10,
        )

    def _is_git_repo(self) -> bool:
        try:
            r = self._git("rev-parse", "--is-inside-work-tree")
            return r.returncode == 0 and r.stdout.strip() == "true"
        except Exception:
            return False

    def _list_untracked(self) -> set[str]:
        r = self._git("ls-files", "--others", "--exclude-standard")
        if r.returncode != 0:
            return set()
        return {ln.strip() for ln in r.stdout.splitlines() if ln.strip()}

    def snapshot(self, label: str) -> TurnCheckpoint | None:
        """Capture current working-tree state as a non-intrusive git tree object (does NOT touch HEAD or stash)."""
        if not self.enabled:
            return None
        try:
            # `git stash create` builds a dangling commit of tracked working-tree changes without modifying refs/stash.
            # If the tree is clean, it prints empty stdout and we fall back to `HEAD`.
            st = self._git("stash", "create")
            tree_ref = st.stdout.strip() if st.returncode == 0 and st.stdout.strip() else ""
            if not tree_ref:
                hd = self._git("rev-parse", "HEAD")
                if hd.returncode != 0:
                    return None
                tree_ref = hd.stdout.strip()
            self._counter += 1
            cp = TurnCheckpoint(
                turn_id=self._counter,
                label=label[:60],
                tree_hash=tree_ref,
                untracked_before=self._list_untracked(),
            )
            self._stack.append(cp)
            if len(self._stack) > 25:
                self._stack.pop(0)
            return cp
        except Exception:
            return None

    def count(self) -> int:
        return len(self._stack)

    def colorized_diff(self, since_last_turn: bool = True) -> str:
        """Return an ANSI-colored unified diff against the last checkpoint (or HEAD)."""
        if not self.enabled:
            return f"{C_DIM}(not inside a git repository — /diff unavailable){C_RESET}"
        base = self._stack[-1].tree_hash if (since_last_turn and self._stack) else "HEAD"
        r = self._git("diff", "--no-color", base)
        raw = r.stdout
        if not raw.strip():
            # Check newly created untracked files too
            if since_last_turn and self._stack:
                new_files = sorted(self._list_untracked() - self._stack[-1].untracked_before)
                if new_files:
                    return f"{C_GREEN}+ new untracked files: {', '.join(new_files)}{C_RESET}"
            return f"{C_DIM}(no workspace changes since {'last turn' if (since_last_turn and self._stack) else 'HEAD'}){C_RESET}"
        out_lines: list[str] = []
        for ln in raw.splitlines():
            if ln.startswith("+++") or ln.startswith("---") or ln.startswith("diff --git"):
                out_lines.append(f"{C_BOLD}{ln}{C_RESET}")
            elif ln.startswith("@@"):
                out_lines.append(f"{C_CYAN}{ln}{C_RESET}")
            elif ln.startswith("+"):
                out_lines.append(f"{C_GREEN}{ln}{C_RESET}")
            elif ln.startswith("-"):
                out_lines.append(f"{C_RED}{ln}{C_RESET}")
            else:
                out_lines.append(ln)
        return "\n".join(out_lines)

    def undo_last_turn(self) -> tuple[bool, str]:
        """Restore tracked files to the pre-turn snapshot and remove newly created untracked files."""
        if not self.enabled:
            return False, "Not inside a git repository."
        if not self._stack:
            return False, "No turn checkpoints to undo yet."
        cp = self._stack.pop()
        r = self._git("checkout", cp.tree_hash, "--", ".")
        if r.returncode != 0:
            return False, f"git checkout failed: {r.stderr.strip()}"
        # Clean up any new untracked files created during that turn
        new_files = self._list_untracked() - cp.untracked_before
        removed: list[str] = []
        for rel in sorted(new_files):
            target = (self.workspace / rel).resolve()
            if str(target).startswith(str(self.workspace)) and target.exists():
                if target.is_dir():
                    shutil.rmtree(target, ignore_errors=True)
                else:
                    target.unlink(missing_ok=True)
                removed.append(rel)
        extra = f" (removed {len(removed)} new file(s))" if removed else ""
        return True, f"Rolled back turn #{cp.turn_id} ('{cp.label}'){extra}."
