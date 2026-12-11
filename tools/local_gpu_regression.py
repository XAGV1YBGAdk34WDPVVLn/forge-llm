#!/usr/bin/env python3
"""NulKast-LLM Local Hardware-Only Regression Suite (RTX 5080 / CUDA 12.8 / Real Models).

Runs ONLY what GitHub Actions CI cannot run:
  Gate 1: CUDA nvcc/ptxas zero-spill check on sm_86 (Ampere) + sm_120 (Blackwell)
  Gate 2: Live RTX 5080 hardware CUDA kernel parity tests (`nk-backend-cuda` via `--gpus all`)
  Gate 3: Live `:8205` E2E + real-PTY + external llama.cpp scanner suite (`tools/test_harness.py`)
  Gate 4: Real-model GPU throughput regression guard (SmolLM2 Q5_0/F16, Qwen3.5-9B, Qwen4 Unsloth)
          with automatic recording into `fixtures/perf_ledger.db`.

Usage:
  python3 tools/local_gpu_regression.py                # Gates 1-4 (fast models: SmolLM2 Q5_0 + F16)
  python3 tools/local_gpu_regression.py --with-qwen4   # Full guard including Qwen3.5-9B + Qwen4 Unsloth
  python3 tools/local_gpu_regression.py --skip-ptxas   # Skip nvcc/ptxas check if forge-nvcc image absent
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVER_URL = os.environ.get("NULKAST_URL", "http://127.0.0.1:8205")

# Critical kernels that MUST have 0 bytes spill stores & 0 bytes spill loads on sm_86 and sm_120.
ZERO_SPILL_KERNELS = (
    "matvec_q5_0",
    "dequant_q5_0_to_f16",
    "matvec_q4_k_dp4a",
    "matvec_q6_k_aligned_dp4a",
    "gemm_q4_k_mmq_sk",
    "gemm_q6_k_aligned_mmq_sk",
    "attn_gqa_q8_fa2_hd256",
    "deltanet_chunk_tc_fp16",
    "moe_q4_k_gate_up_silu_m1",
    "moe_q4_k_tc_gate_up_silu",
)


def run_gate(name: str, fn) -> tuple[bool, str, float]:
    t0 = time.perf_counter()
    try:
        detail = fn()
        return True, str(detail), (time.perf_counter() - t0) * 1000.0
    except Exception as e:
        return False, f"{type(e).__name__}: {e}", (time.perf_counter() - t0) * 1000.0


def gate1_ptxas_zero_spill() -> str:
    img_check = subprocess.run(
        ["docker", "image", "inspect", "forge-nvcc:12.8"],
        capture_output=True,
        text=True,
    )
    if img_check.returncode != 0:
        raise RuntimeError(
            "Docker image `forge-nvcc:12.8` not present locally (pass --skip-ptxas to skip Gate 1)"
        )

    cmd = [
        "docker", "run", "--rm",
        "-v", f"{ROOT}:/workspace:ro",
        "forge-nvcc:12.8",
        "bash", "-c",
        (
            "set -e; "
            "nvcc -ptx -O3 -arch=compute_80 --use_fast_math "
            "/workspace/crates/nk-backend-cuda/kernels/nk_kernels.cu -o /tmp/nk_check.ptx; "
            "for arch in sm_86 sm_120; do "
            "  echo \"=== ARCH:$arch ===\"; "
            "  ptxas -v -O3 -arch=$arch /tmp/nk_check.ptx -o /tmp/nk_$arch.cubin 2>&1; "
            "done"
        ),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if res.returncode != 0:
        raise AssertionError(f"nvcc/ptxas failed:\n{res.stdout}\n{res.stderr}")

    output = res.stdout + "\n" + res.stderr
    cur_arch = ""
    cur_fn = ""
    seen: dict[tuple[str, str], tuple[int, int]] = {}
    for line in output.splitlines():
        if line.startswith("=== ARCH:"):
            cur_arch = line.split(":", 1)[1].strip(" =")
            continue
        m_fn = re.search(r"Compiling entry function '([^']+)'", line)
        if m_fn:
            cur_fn = m_fn.group(1)
            continue
        m_sp = re.search(r"(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", line)
        if m_sp and cur_arch and cur_fn:
            seen[(cur_arch, cur_fn)] = (int(m_sp.group(1)), int(m_sp.group(2)))

    spills = []
    missing = []
    for arch in ("sm_86", "sm_120"):
        for k in ZERO_SPILL_KERNELS:
            if (arch, k) not in seen:
                missing.append(f"{arch}:{k}")
            else:
                st, ld = seen[(arch, k)]
                if st > 0 or ld > 0:
                    spills.append(f"{arch}:{k} (store={st}B, load={ld}B)")

    if missing:
        raise AssertionError(f"Missing expected PTX kernels in ptxas output: {missing}")
    if spills:
        raise AssertionError(f"Register spills detected on critical CUDA kernels: {spills}")
    return f"0 spills across {len(ZERO_SPILL_KERNELS)} critical kernels on both sm_86 & sm_120"


def gate2_cuda_gpu_parity() -> str:
    cmd = [
        "docker", "run", "--rm", "--gpus", "all",
        "-v", f"{ROOT}:/workspace",
        "-v", "nulkast-llm_nk-cargo-registry:/usr/local/cargo/registry",
        "-v", "nulkast-llm_nk-cargo-target:/workspace/target",
        "-w", "/workspace",
        "nulkast-llm-dev:cpu",
        "cargo", "test", "-p", "nk-backend-cuda", "--", "--nocapture",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    if res.returncode != 0:
        raise AssertionError(f"RTX 5080 CUDA tests failed:\n{res.stdout}\n{res.stderr}")
    m = re.search(r"test result: ok\.\s+(\d+)\s+passed;\s+0\s+failed", res.stdout)
    passed = int(m.group(1)) if m else 0
    if passed < 4:
        raise AssertionError(f"Expected >= 4 CUDA GPU parity tests to pass, got {passed}:\n{res.stdout}")
    return f"{passed}/{passed} RTX 5080 CUDA parity tests PASS (Q5_0, Qwen4Exp, Unsloth Mixed MoE, Hadamard KV)"


def gate3_live_e2e_and_pty() -> str:
    res = subprocess.run(
        ["python3", str(ROOT / "tools/test_harness.py"), "--skip-docker"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if res.returncode != 0:
        raise AssertionError(f"Live :8205 harness failed:\n{res.stdout}\n{res.stderr}")
    passed_lines = [ln for ln in res.stdout.splitlines() if ln.startswith("[PASS]")]
    return f"{len(passed_lines)}/5 live :8205 E2E + PTY + Scanner layers PASS"


def _http_json(path: str, body: dict | None = None, timeout: float = 120.0) -> dict:
    payload = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        f"{SERVER_URL}{path}",
        data=payload,
        headers={"Content-Type": "application/json"} if payload is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _bench_model_http(model: str, prompt: str, max_tokens: int) -> tuple[float, float]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    # Warmup (loads model into VRAM) + timed pass
    _http_json("/v1/chat/completions", body=body, timeout=180.0)
    out = _http_json("/v1/chat/completions", body=body, timeout=180.0)
    perf = out.get("nk_perf") or {}
    return float(perf.get("prefill_tok_s", 0.0)), float(perf.get("decode_tok_s", 0.0))


def gate4_perf_regression_guard(with_qwen4: bool) -> str:
    tags = _http_json("/api/tags", timeout=10.0)
    installed = {m["name"] for m in tags.get("models", [])}

    # (model_name, short_label, quant, min_prefill_tps, min_decode_tps, max_tokens, prompt_reps)
    targets = [
        ("llamacpp:SmolLM2-135M-Instruct-Q4_K_M", "smollm2-135m-ext", "Q5_0", 300.0, 350.0, 64, 1),
        ("ollama:smollm2:135m", "smollm2-135m", "F16", 400.0, 450.0, 64, 1),
    ]
    if with_qwen4:
        targets.extend([
            (
                "hf:unsloth/Qwen3.5-9B-GGUF:Qwen3.5-9B-Q6_K.gguf",
                "qwen3.5-9b",
                "Q6_K",
                500.0,
                50.0,
                64,
                12,
            ),
            (
                "hf:unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
                "qwen4-35b-unsloth",
                "UD-Q4K",
                250.0,
                35.0,
                64,
                12,
            ),
        ])

    ran = []
    failures = []
    for model, label, quant, min_pp, min_tg, max_toks, reps in targets:
        if model not in installed:
            continue
        prompt = ("Write a concise numbered list from 1 to 60. " * reps).strip()
        pp, tg = _bench_model_http(model, prompt, max_toks)
        subprocess.run(
            [
                "python3", str(ROOT / "tools/perf_harness.py"), "record",
                "--backend", "cuda-sm120",
                "--model", label,
                "--quant", quant,
                "--prefill", f"{pp:.2f}",
                "--decode", f"{tg:.2f}",
                "--notes", "local_gpu_regression",
            ],
            capture_output=True,
            text=True,
        )
        ran.append(f"{label}({quant}) pp={pp:.1f} tg={tg:.1f}")
        if tg < min_tg or pp < min_pp:
            failures.append(
                f"{label}: pp={pp:.1f} (floor {min_pp}), tg={tg:.1f} (floor {min_tg})"
            )

    if not ran:
        raise RuntimeError("None of the benchmark target models are installed on :8205")
    if failures:
        raise AssertionError("Performance regression detected: " + "; ".join(failures))
    return " | ".join(ran)


def main() -> int:
    ap = argparse.ArgumentParser(description="NulKast-LLM Local GPU & Perf Regression Runner")
    ap.add_argument("--with-qwen4", action="store_true", help="Also benchmark Qwen3.5-9B & Qwen4-35B Unsloth")
    ap.add_argument("--skip-ptxas", action="store_true", help="Skip nvcc/ptxas sm_86/sm_120 zero-spill gate")
    ap.add_argument("--skip-perf", action="store_true", help="Skip live throughput regression gate")
    args = ap.parse_args()

    gates = []
    if not args.skip_ptxas:
        gates.append(("Gate 1: CUDA nvcc/ptxas Zero-Spill (sm_86 + sm_120)", gate1_ptxas_zero_spill))
    gates.append(("Gate 2: Live RTX 5080 CUDA Kernel Parity", gate2_cuda_gpu_parity))
    gates.append(("Gate 3: Live :8205 E2E + PTY + Scanner", gate3_live_e2e_and_pty))
    if not args.skip_perf:
        gates.append(
            (
                f"Gate 4: GPU Throughput Regression Guard ({'Full + Qwen4 Unsloth' if args.with_qwen4 else 'Fast'})",
                lambda: gate4_perf_regression_guard(args.with_qwen4),
            )
        )

    failed = 0
    for name, fn in gates:
        ok, detail, ms = run_gate(name, fn)
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name} ({ms:.0f} ms) — {detail}")
        if not ok:
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
