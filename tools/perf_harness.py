#!/usr/bin/env python3
"""NulKast-LLM SQLite WAL Performance & Regression Ledger.

Tracks prefill tok/s, decode tok/s, TTFT, VRAM usage, and effective memory
bandwidth (GB/s) across CPU SIMD, CUDA (sm_120), and Vulkan backends.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "fixtures" / "perf_ledger.db"


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS bench_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            git_sha TEXT NOT NULL,
            backend TEXT NOT NULL,
            model TEXT NOT NULL,
            quant TEXT NOT NULL,
            prefill_tok_s REAL NOT NULL,
            decode_tok_s REAL NOT NULL,
            ttft_ms REAL NOT NULL,
            vram_mb REAL NOT NULL,
            eff_bw_gbs REAL NOT NULL,
            notes TEXT DEFAULT ''
        )
        """
    )
    conn.commit()
    return conn


def current_git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "uncommitted"


def cmd_record(args: argparse.Namespace) -> int:
    conn = get_conn()
    ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
    conn.execute(
        """
        INSERT INTO bench_runs (ts, git_sha, backend, model, quant, prefill_tok_s, decode_tok_s, ttft_ms, vram_mb, eff_bw_gbs, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (ts, current_git_sha(), args.backend, args.model, args.quant, args.prefill, args.decode, args.ttft, args.vram, args.bw, args.notes),
    )
    conn.commit()
    print(json.dumps({"status": "recorded", "backend": args.backend, "decode_tok_s": args.decode, "eff_bw_gbs": args.bw}))
    return 0


def cmd_report(limit: int) -> int:
    conn = get_conn()
    rows = conn.execute(
        "SELECT id, ts, git_sha, backend, model, quant, prefill_tok_s, decode_tok_s, ttft_ms, vram_mb, eff_bw_gbs FROM bench_runs ORDER BY id DESC LIMIT ?",
        (limit,),
    ).fetchall()
    if not rows:
        print("No benchmark runs recorded yet.")
        return 0
    print(f"{'ID':>3} {'SHA':<8} {'BACKEND':<12} {'MODEL':<18} {'QUANT':<6} {'PREFILL':>8} {'DECODE':>8} {'TTFTms':>7} {'VRAM':>6} {'GB/s':>6}")
    for r in rows:
        print(f"{r[0]:>3} {r[2]:<8} {r[3]:<12} {r[4]:<18} {r[5]:<6} {r[6]:>8.1f} {r[7]:>8.1f} {r[8]:>7.1f} {r[9]:>6.0f} {r[10]:>6.1f}")
    return 0


def cmd_check_regression(backend: str, model: str, quant: str, threshold_pct: float) -> int:
    conn = get_conn()
    rows = conn.execute(
        "SELECT id, decode_tok_s, eff_bw_gbs FROM bench_runs WHERE backend=? AND model=? AND quant=? ORDER BY id DESC LIMIT 2",
        (backend, model, quant),
    ).fetchall()
    if len(rows) < 2:
        print("OK: fewer than 2 runs for comparison.")
        return 0
    latest_id, latest_tok, latest_bw = rows[0]
    prev_id, prev_tok, prev_bw = rows[1]
    drop_pct = ((prev_tok - latest_tok) / prev_tok) * 100.0 if prev_tok > 0 else 0.0
    if drop_pct > threshold_pct:
        print(f"REGRESSION: run #{latest_id} ({latest_tok:.2f} tok/s) dropped {drop_pct:.2f}% vs #{prev_id} ({prev_tok:.2f} tok/s)", file=sys.stderr)
        return 2
    print(f"PASS: run #{latest_id} ({latest_tok:.2f} tok/s, {latest_bw:.1f} GB/s) within {threshold_pct}% of #{prev_id} ({prev_tok:.2f} tok/s).")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="NulKast-LLM Performance Ledger")
    sub = p.add_subparsers(dest="cmd", required=True)
    rec = sub.add_parser("record")
    rec.add_argument("--backend", required=True)
    rec.add_argument("--model", required=True)
    rec.add_argument("--quant", required=True)
    rec.add_argument("--prefill", type=float, required=True)
    rec.add_argument("--decode", type=float, required=True)
    rec.add_argument("--ttft", type=float, default=0.0)
    rec.add_argument("--vram", type=float, default=0.0)
    rec.add_argument("--bw", type=float, default=0.0)
    rec.add_argument("--notes", default="")

    rep = sub.add_parser("report")
    rep.add_argument("--limit", type=int, default=20)

    chk = sub.add_parser("check-regression")
    chk.add_argument("--backend", required=True)
    chk.add_argument("--model", required=True)
    chk.add_argument("--quant", required=True)
    chk.add_argument("--threshold-pct", type=float, default=3.0)

    args = parser_args = p.parse_args()
    if args.cmd == "record":
        return cmd_record(args)
    if args.cmd == "report":
        return cmd_report(args.limit)
    if args.cmd == "check-regression":
        return cmd_check_regression(args.backend, args.model, args.quant, args.threshold_pct)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
