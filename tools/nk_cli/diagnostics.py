"""Diagnostics, hardware advisor, live GPU telemetry, benchmark, doctor, and OpenCode config."""

from __future__ import annotations

import json
import subprocess
import threading
import time
import urllib.request

from .client import fetch_installed_models
from .config import (
    C_BOLD,
    C_CYAN,
    C_DIM,
    C_GREEN,
    C_RED,
    C_RESET,
    C_YELLOW,
    SERVER_URL,
    format_vram_badge,
    get_default_model,
    pick_default_model,
    resolve_model_choice,
)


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
    fields = [
        "name", "pstate", "power.draw", "power.limit",
        "clocks.gr", "clocks.mem", "memory.used", "memory.total", "utilization.gpu",
    ]
    try:
        r = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3,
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
            "name": parts[0], "pstate": parts[1],
            "power_draw_w": _f(parts[2]), "power_limit_w": _f(parts[3]),
            "clock_gr_mhz": _f(parts[4]), "clock_mem_mhz": _f(parts[5]),
            "mem_used_mb": _f(parts[6]), "mem_total_mb": _f(parts[7]),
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
        else (loaded_name or pick_default_model(models, get_default_model()))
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
