"""Token-efficient progressive-disclosure Skills (`SKILL.md`) and Subagent persona registries.

Design invariants:
- Startup discovery reads ONLY YAML frontmatter (first ~40 lines), never full bodies.
- `prompt_index()` returns "" when empty (0 extra tokens) and ~15-20 tokens/skill otherwise,
  keeping `messages[0]` immutable so NkStream's VRAM KV/SSM prefix cache stays 100% warm.
- Full skill instructions are loaded on demand via `load_skill(name)` or `/skill <name>`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .config import NK_HOME

_SLUG_RE = re.compile(r"[^a-z0-9_-]+")


def _slugify(name: str) -> str:
    slug = _SLUG_RE.sub("-", name.strip().lower()).strip("-_")
    return slug or "custom"


def parse_frontmatter(path: Path, max_lines: int = 45) -> tuple[dict[str, str], str]:
    """Parse lightweight YAML frontmatter (`--- ... ---`) without external PyYAML deps."""
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            head_lines = []
            for _ in range(max_lines):
                ln = f.readline()
                if not ln:
                    break
                head_lines.append(ln)
    except OSError:
        return {}, ""

    if not head_lines or head_lines[0].strip() != "---":
        return {}, ""

    meta: dict[str, str] = {}
    end_idx = None
    for i in range(1, len(head_lines)):
        raw = head_lines[i].strip()
        if raw == "---":
            end_idx = i
            break
        if ":" in raw and not raw.startswith("#"):
            k, v = raw.split(":", 1)
            meta[k.strip().lower()] = v.strip().strip("\"'")
    if end_idx is None:
        return {}, ""
    return meta, "".join(head_lines[end_idx + 1 :]).strip()


def read_markdown_body(path: Path, max_chars: int = 6000) -> str:
    """Read full markdown file stripping YAML frontmatter, bounded to `max_chars`."""
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError as e:
        return f"Error reading {path}: {e}"
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            text = parts[2].strip()
    if len(text) > max_chars:
        return text[:max_chars] + f"\n... (truncated at {max_chars} chars; full file: {path})"
    return text.strip()


@dataclass(frozen=True)
class SkillMeta:
    name: str
    description: str
    path: Path
    scope: str  # "project" | "workspace" | "global"


@dataclass(frozen=True)
class AgentPersona:
    name: str
    description: str
    readonly: bool
    max_steps: int
    model: str | None
    path: Path | None
    scope: str  # "builtin" | "project" | "workspace" | "global"
    builtin_prompt: str = ""


class SkillRegistry:
    """Discovers and lazily loads `SKILL.md` files from global, workspace, and project dirs."""

    def __init__(self, workspace: Path, nk_home: Path | None = None) -> None:
        self.workspace = workspace
        self.nk_home = nk_home or NK_HOME
        self._skills: dict[str, SkillMeta] = {}
        self.refresh()

    def refresh(self) -> None:
        self._skills.clear()
        # Lowest -> highest precedence so project skills override global skills cleanly.
        roots = [
            (self.nk_home / "skills", "global"),
            (self.workspace / ".agents" / "skills", "workspace"),
            (self.workspace / ".nk" / "skills", "project"),
        ]
        for root, scope in roots:
            if not root.is_dir():
                continue
            for skill_file in sorted(root.glob("*/SKILL.md")):
                meta, _ = parse_frontmatter(skill_file)
                name = meta.get("name") or skill_file.parent.name
                desc = meta.get("description") or f"Instructions for {name}"
                self._skills[name] = SkillMeta(
                    name=name,
                    description=desc[:140],
                    path=skill_file,
                    scope=scope,
                )

    def list_skills(self) -> list[SkillMeta]:
        return [self._skills[k] for k in sorted(self._skills)]

    def get(self, name: str) -> SkillMeta | None:
        if name in self._skills:
            return self._skills[name]
        low = name.strip().lower()
        for k, v in self._skills.items():
            if k.lower() == low:
                return v
        return None

    def load(self, name: str, max_chars: int = 6000) -> str:
        meta = self.get(name)
        if meta is None:
            avail = ", ".join(sorted(self._skills)) or "(none)"
            return f"Skill '{name}' not found. Available skills: {avail}"
        body = read_markdown_body(meta.path, max_chars=max_chars)
        return f"# Skill: {meta.name} ({meta.scope})\n{body}"

    def prompt_index(self, max_chars: int = 900) -> str:
        """Compact 1-line-per-skill index for `messages[0]`. Returns '' if no skills exist."""
        if not self._skills:
            return ""
        lines = ["# Available Skills (call `load_skill(name)` only when relevant)"]
        used = len(lines[0])
        for sm in self.list_skills():
            entry = f"- {sm.name}: {sm.description}"
            if used + len(entry) + 1 > max_chars:
                lines.append("- ... (use `/skills` for full list)")
                break
            lines.append(entry)
            used += len(entry) + 1
        return "\n".join(lines)

    def create_skill(
        self,
        name: str,
        description: str,
        body: str | None = None,
        scope: str = "project",
    ) -> Path:
        slug = _slugify(name)
        base = (self.nk_home / "skills") if scope == "global" else (self.workspace / ".nk" / "skills")
        skill_path = base / slug / "SKILL.md"
        skill_path.parent.mkdir(parents=True, exist_ok=True)
        content = (
            f"---\n"
            f"name: {slug}\n"
            f"description: {description.strip()}\n"
            f"---\n\n"
            f"# {slug}\n\n"
            f"{(body or '## Instructions\n- Add concise, actionable steps and verification commands here.').strip()}\n"
        )
        skill_path.write_text(content, encoding="utf-8")
        self.refresh()
        return skill_path


class AgentRegistry:
    """Discovers built-in and custom subagent personas (`.nk/agents/*.md`, `~/.nk/agents/*.md`)."""

    def __init__(self, workspace: Path, nk_home: Path | None = None) -> None:
        self.workspace = workspace
        self.nk_home = nk_home or NK_HOME
        self._agents: dict[str, AgentPersona] = {}
        self.refresh()

    def refresh(self) -> None:
        self._agents = {
            "research": AgentPersona(
                name="research",
                description="Read-only codebase explorer; returns concise findings with file:line citations.",
                readonly=True,
                max_steps=8,
                model=None,
                path=None,
                scope="builtin",
                builtin_prompt=(
                    "You are a fast, read-only research subagent. Inspect files using list_dir, grep_search, "
                    "and targeted read_file ranges. Never suggest edits you did not verify. Return a concise, "
                    "dense summary (<= 250 words) citing exact file paths and line numbers."
                ),
            ),
            "worker": AgentPersona(
                name="worker",
                description="Isolated coding/testing subagent; applies edits, runs tests, returns compact report.",
                readonly=False,
                max_steps=12,
                model=None,
                path=None,
                scope="builtin",
                builtin_prompt=(
                    "You are a focused coding subagent. Execute the assigned task cleanly using workspace tools, "
                    "verify with tests/commands, and return a concise summary of files changed and test results."
                ),
            ),
        }
        roots = [
            (self.nk_home / "agents", "global"),
            (self.workspace / ".agents" / "agents", "workspace"),
            (self.workspace / ".nk" / "agents", "project"),
        ]
        for root, scope in roots:
            if not root.is_dir():
                continue
            for md in sorted(root.glob("*.md")):
                meta, _ = parse_frontmatter(md)
                name = meta.get("name") or md.stem
                desc = meta.get("description") or f"Custom subagent {name}"
                ro = meta.get("readonly", "true").lower() in ("1", "true", "yes")
                try:
                    steps = max(2, min(20, int(meta.get("max_steps", "10"))))
                except ValueError:
                    steps = 10
                model = meta.get("model") or None
                self._agents[name] = AgentPersona(
                    name=name,
                    description=desc[:140],
                    readonly=ro,
                    max_steps=steps,
                    model=model,
                    path=md,
                    scope=scope,
                )

    def list_agents(self) -> list[AgentPersona]:
        return [self._agents[k] for k in sorted(self._agents)]

    def get(self, name: str) -> AgentPersona | None:
        if name in self._agents:
            return self._agents[name]
        low = name.strip().lower()
        for k, v in self._agents.items():
            if k.lower() == low:
                return v
        return None

    def load_prompt(self, persona: AgentPersona) -> str:
        if persona.path is not None:
            return read_markdown_body(persona.path, max_chars=2400)
        return persona.builtin_prompt

    def prompt_index(self, max_chars: int = 600) -> str:
        """Compact index of custom subagents (built-ins are already described in `spawn_agent` schema)."""
        customs = [a for a in self.list_agents() if a.scope != "builtin"]
        if not customs:
            return ""
        lines = ["# Custom Subagents (use `spawn_agent(role, task)` to isolate noisy searches/builds)"]
        used = len(lines[0])
        for a in customs:
            tag = "ro" if a.readonly else "rw"
            entry = f"- {a.name} ({tag}): {a.description}"
            if used + len(entry) + 1 > max_chars:
                break
            lines.append(entry)
            used += len(entry) + 1
        return "\n".join(lines)

    def create_agent(
        self,
        name: str,
        description: str,
        instructions: str | None = None,
        readonly: bool = True,
        model: str | None = None,
        scope: str = "project",
    ) -> Path:
        slug = _slugify(name)
        base = (self.nk_home / "agents") if scope == "global" else (self.workspace / ".nk" / "agents")
        agent_path = base / f"{slug}.md"
        agent_path.parent.mkdir(parents=True, exist_ok=True)
        model_line = f"model: {model}\n" if model else ""
        content = (
            f"---\n"
            f"name: {slug}\n"
            f"description: {description.strip()}\n"
            f"readonly: {'true' if readonly else 'false'}\n"
            f"max_steps: {8 if readonly else 12}\n"
            f"{model_line}"
            f"---\n\n"
            f"{(instructions or f'You are {slug}, a focused local subagent. Return a concise, verified summary.').strip()}\n"
        )
        agent_path.write_text(content, encoding="utf-8")
        self.refresh()
        return agent_path
