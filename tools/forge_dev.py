#!/usr/bin/env python3
"""ForgeLLM Token-Minimizing Developer, Architecture & QA Foundation CLI.

Zero external dependencies (Python 3.11+ stdlib only).
Subagents MUST run `python3 tools/forge_dev.py summary` first to get a complete
workspace picture in a single call instead of scanning dozens of files.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CRATES_DIR = ROOT / "crates"
AGENTS_DIR = ROOT / ".agents" / "agents"
SKILLS_DIR = ROOT / ".agents" / "skills"
FIXTURES_DIR = ROOT / "fixtures"
WEB_DIR = ROOT / "web"

# Strict architectural dependency matrix: crate -> allowed internal forge-* deps
ALLOWED_INTERNAL_DEPS: dict[str, set[str]] = {
    "forge-core": set(),
    "forge-gguf": {"forge-core"},
    "forge-safetensors": {"forge-core", "forge-gguf"},
    "forge-tokenizer": {"forge-core"},
    "forge-backend": {"forge-core"},
    "forge-backend-cpu": {"forge-core", "forge-backend"},
    "forge-backend-cuda": {"forge-core", "forge-backend"},
    "forge-backend-vulkan": {"forge-core", "forge-backend"},
    "forge-model": {"forge-core", "forge-gguf", "forge-tokenizer", "forge-backend"},
    "forge-hub": {"forge-core", "forge-gguf"},
    "forge-server": {"forge-core", "forge-model", "forge-hub", "forge-backend"},
    "forge-cli": {
        "forge-core",
        "forge-gguf",
        "forge-safetensors",
        "forge-tokenizer",
        "forge-backend",
        "forge-backend-cpu",
        "forge-backend-cuda",
        "forge-backend-vulkan",
        "forge-model",
        "forge-hub",
        "forge-server",
    },
}

# Pure compute/parsing crates that MUST NEVER pull async/HTTP/DB bloat
FORBIDDEN_EXTERNAL_DEPS: dict[str, set[str]] = {
    "forge-core": {"tokio", "axum", "reqwest", "rusqlite", "clap", "serde", "serde_json"},
    "forge-gguf": {"tokio", "axum", "reqwest", "rusqlite", "clap"},
    "forge-tokenizer": {"tokio", "axum", "reqwest", "rusqlite", "clap"},
    "forge-backend": {"tokio", "axum", "reqwest", "rusqlite", "clap"},
    "forge-backend-cpu": {"tokio", "axum", "reqwest", "rusqlite", "clap"},
    "forge-backend-cuda": {"tokio", "axum", "reqwest", "rusqlite", "clap"},
    "forge-backend-vulkan": {"tokio", "axum", "reqwest", "rusqlite", "clap"},
    "forge-model": {"tokio", "axum", "reqwest", "rusqlite", "clap"},
}


def parse_crate_manifest(crate_dir: Path) -> dict:
    data = tomllib.loads((crate_dir / "Cargo.toml").read_text(encoding="utf-8"))
    deps = list(data.get("dependencies", {}).keys())
    dev_deps = list(data.get("dev-dependencies", {}).keys())
    rs_files = sorted(crate_dir.rglob("*.rs"))
    loc = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in rs_files)
    return {
        "name": data["package"]["name"],
        "description": data["package"].get("description", ""),
        "deps": deps,
        "dev_deps": dev_deps,
        "rs_files": len(rs_files),
        "loc": loc,
    }


def load_all_crates() -> dict[str, dict]:
    result = {}
    for p in sorted(CRATES_DIR.iterdir()):
        if p.is_dir() and (p / "Cargo.toml").exists():
            info = parse_crate_manifest(p)
            result[info["name"]] = info
    return result


def detect_cycles(graph: dict[str, list[str]]) -> list[list[str]]:
    visited: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    cycles: list[list[str]] = []

    def dfs(node: str, stack: list[str]) -> None:
        visited[node] = 1
        stack.append(node)
        for nxt in graph.get(node, []):
            state = visited.get(nxt, 0)
            if state == 1:
                idx = stack.index(nxt)
                cycles.append(stack[idx:] + [nxt])
            elif state == 0 and nxt in graph:
                dfs(nxt, stack)
        stack.pop()
        visited[node] = 2

    for n in graph:
        if visited.get(n, 0) == 0:
            dfs(n, [])
    return cycles


def verify_arch() -> tuple[bool, list[str]]:
    errors: list[str] = []
    crates = load_all_crates()

    # 1. Check workspace members match crates/
    root_toml = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    members = {Path(m).name for m in root_toml.get("workspace", {}).get("members", [])}
    actual = set(crates.keys())
    if members != actual:
        errors.append(f"Workspace members mismatch: Cargo.toml={sorted(members)} vs crates/={sorted(actual)}")

    # 2. Check internal DAG + allowed boundaries + forbidden external deps
    internal_graph: dict[str, list[str]] = {}
    for name, info in crates.items():
        internal_deps = [d for d in info["deps"] if d.startswith("forge-")]
        internal_graph[name] = internal_deps
        allowed = ALLOWED_INTERNAL_DEPS.get(name)
        if allowed is None:
            errors.append(f"Unregistered crate '{name}' not in ALLOWED_INTERNAL_DEPS matrix.")
        else:
            illegal = set(internal_deps) - allowed
            if illegal:
                errors.append(f"Layer violation in '{name}': forbidden internal deps {sorted(illegal)}")
        forbidden_ext = FORBIDDEN_EXTERNAL_DEPS.get(name, set()) & set(info["deps"])
        if forbidden_ext:
            errors.append(f"Bloat violation in '{name}': forbidden external deps {sorted(forbidden_ext)}")

    cycles = detect_cycles(internal_graph)
    for c in cycles:
        errors.append(f"Dependency cycle detected: {' -> '.join(c)}")

    # 3. Check SAFETY comments on all unsafe blocks
    unsafe_re = re.compile(r"\bunsafe\s*\{")
    for rs in sorted(CRATES_DIR.rglob("*.rs")):
        lines = rs.read_text(encoding="utf-8").splitlines()
        for idx, line in enumerate(lines):
            if unsafe_re.search(line):
                window = "\n".join(lines[max(0, idx - 3) : idx + 1])
                if "SAFETY:" not in window:
                    rel = rs.relative_to(ROOT)
                    errors.append(f"Missing '// SAFETY:' comment at {rel}:{idx + 1}")

    # 4. Check zero-CDN invariant in web/
    cdn_re = re.compile(r"""(?:src|href)\s*=\s*["']https?://""", re.IGNORECASE)
    if WEB_DIR.exists():
        for wf in sorted(WEB_DIR.rglob("*")):
            if wf.is_file() and wf.suffix in {".html", ".js", ".css"}:
                txt = wf.read_text(encoding="utf-8", errors="ignore")
                if cdn_re.search(txt):
                    errors.append(f"Zero-CDN violation in {wf.relative_to(ROOT)}")

    return (len(errors) == 0, errors)


def verify_agents_and_skills() -> tuple[bool, list[str]]:
    if not (ROOT / ".agents").exists():
        # Optional local agent metadata (excluded from public git clones)
        return (True, [])
    errors: list[str] = []
    for folder, pattern in [(AGENTS_DIR, "*.md"), (SKILLS_DIR, "*/SKILL.md")]:
        if not folder.exists():
            errors.append(f"Missing directory: {folder.relative_to(ROOT)}")
            continue
        files = sorted(folder.glob(pattern))
        if not files:
            errors.append(f"No files found in {folder.relative_to(ROOT)}/{pattern}")
        for f in files:
            txt = f.read_text(encoding="utf-8")
            if not txt.startswith("---\n"):
                errors.append(f"Missing YAML frontmatter in {f.relative_to(ROOT)}")
            elif "name:" not in txt[:500] or "description:" not in txt[:800]:
                errors.append(f"Incomplete frontmatter (name/description) in {f.relative_to(ROOT)}")
    return (len(errors) == 0, errors)


def cmd_summary(as_json: bool) -> int:
    crates = load_all_crates()
    arch_ok, arch_errors = verify_arch()
    skills = sorted(p.parent.name for p in SKILLS_DIR.glob("*/SKILL.md")) if SKILLS_DIR.exists() else []
    agents = sorted(p.stem for p in AGENTS_DIR.glob("*.md")) if AGENTS_DIR.exists() else []
    fixtures = sorted(p.name for p in FIXTURES_DIR.iterdir() if p.is_file()) if FIXTURES_DIR.exists() else []

    payload = {
        "project": "forge-llm",
        "port": 8205,
        "arch_valid": arch_ok,
        "arch_errors": arch_errors,
        "crates": {
            k: {
                "loc": v["loc"],
                "files": v["rs_files"],
                "internal_deps": [d for d in v["deps"] if d.startswith("forge-")],
            }
            for k, v in crates.items()
        },
        "total_crates": len(crates),
        "total_loc": sum(v["loc"] for v in crates.values()),
        "skills": skills,
        "subagents": agents,
        "fixtures": fixtures,
    }
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"ForgeLLM Summary | port={payload['port']} | arch_valid={arch_ok} | crates={payload['total_crates']} | loc={payload['total_loc']}")
        print(f"Skills ({len(skills)}): {', '.join(skills) or 'none'}")
        print(f"Subagents ({len(agents)}): {', '.join(agents) or 'none'}")
        print(f"Fixtures ({len(fixtures)}): {', '.join(fixtures) or 'none'}")
        for name, c in payload["crates"].items():
            deps = ",".join(c["internal_deps"]) or "-"
            print(f"  - {name:22s} files={c['files']:2d} loc={c['loc']:4d} internal=[{deps}]")
        if arch_errors:
            print("ARCH ERRORS:")
            for e in arch_errors:
                print(f"  ! {e}")
    return 0 if arch_ok else 1


def cmd_qa() -> int:
    arch_ok, arch_errors = verify_arch()
    meta_ok, meta_errors = verify_agents_and_skills()
    fixtures_ok = (FIXTURES_DIR / "tiny_llama_f32.gguf").exists() and (FIXTURES_DIR / "quant_vectors.json").exists()
    fixture_errors = [] if fixtures_ok else ["Missing generated fixtures — run `python3 tools/gguf_fixture_gen.py --out-dir fixtures`"]

    all_ok = arch_ok and meta_ok and fixtures_ok
    report = {
        "status": "PASS" if all_ok else "FAIL",
        "gates": {
            "architecture_dag": {"ok": arch_ok, "errors": arch_errors},
            "skills_and_subagents": {"ok": meta_ok, "errors": meta_errors},
            "deterministic_fixtures": {"ok": fixtures_ok, "errors": fixture_errors},
        },
    }
    print(json.dumps(report, indent=2))
    return 0 if all_ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="ForgeLLM Developer & QA Foundation CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_sum = sub.add_parser("summary", help="1-shot workspace summary for agents")
    p_sum.add_argument("--json", action="store_true", help="Output JSON")
    sub.add_parser("verify-arch", help="Enforce crate DAG, layer boundaries, SAFETY comments, and zero-CDN")
    sub.add_parser("qa", help="Run full pre-flight QA gates")

    args = parser.parse_args()
    if args.cmd == "summary":
        return cmd_summary(args.json)
    if args.cmd == "verify-arch":
        ok, errs = verify_arch()
        if ok:
            print("PASS: architecture DAG, layer boundaries, SAFETY comments, and zero-CDN verified.")
            return 0
        for e in errs:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1
    if args.cmd == "qa":
        return cmd_qa()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
