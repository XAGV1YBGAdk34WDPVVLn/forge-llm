#!/usr/bin/env python3
"""Deterministic CUDA PTX & Vulkan SPIR-V Shader Integrity Verifier.

Runs both on GitHub Actions CI (no GPU required) and locally:
  - CUDA PTX guard:
      * Verifies `nk_kernels.ptx` targets Ampere-universal `.target sm_80`
      * Verifies every `get_fn("...")` in `crates/nk-backend-cuda/src/lib.rs`
        exists as `.visible .entry <name>` in `nk_kernels.ptx`
      * Verifies every `extern "C" __global__ void <name>` in `nk_kernels.cu`
        exists in `nk_kernels.ptx` (catches forgetting to recompile PTX)
  - Vulkan SPIR-V guard:
      * Verifies every `*.comp` shader has a checked-in `spv/*.spv`
      * When `glslangValidator` / `spirv-val` are installed (or `--require-tools`),
        compiles every `.comp` shader with `--target-env vulkan1.2` and validates
        both compiled and checked-in `.spv` binaries with `spirv-val`.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CUDA_RS = ROOT / "crates/nk-backend-cuda/src/lib.rs"
CUDA_CU = ROOT / "crates/nk-backend-cuda/kernels/nk_kernels.cu"
CUDA_PTX = ROOT / "crates/nk-backend-cuda/kernels/nk_kernels.ptx"
VK_SHADERS = ROOT / "crates/nk-backend-vulkan/shaders"
VK_SPV = VK_SHADERS / "spv"


def check_cuda_ptx() -> list[str]:
    errors: list[str] = []
    for p in (CUDA_RS, CUDA_CU, CUDA_PTX):
        if not p.is_file():
            return [f"Missing required CUDA file: {p}"]

    ptx_text = CUDA_PTX.read_text(encoding="utf-8", errors="replace")
    rs_text = CUDA_RS.read_text(encoding="utf-8")
    cu_text = CUDA_CU.read_text(encoding="utf-8")

    # 1. Enforce Ampere-universal `.target sm_80`
    m_target = re.search(r"^\.target\s+(\S+)", ptx_text, re.MULTILINE)
    if not m_target:
        errors.append("nk_kernels.ptx missing `.target` directive")
    elif m_target.group(1) != "sm_80":
        errors.append(
            f"nk_kernels.ptx has `.target {m_target.group(1)}` — MUST be `sm_80` "
            "(compile with `nvcc -ptx -O3 -arch=compute_80 --use_fast_math` for Ampere+Blackwell compatibility)"
        )

    ptx_entries = set(re.findall(r"\.visible\s+\.entry\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", ptx_text))
    if not ptx_entries:
        errors.append("No `.visible .entry` kernels found in nk_kernels.ptx")

    # 2. Every Rust `get_fn("...")` must resolve to an entry in PTX
    rs_syms = set(re.findall(r'get_fn\("([A-Za-z_][A-Za-z0-9_]*)"\)', rs_text))
    missing_from_ptx = sorted(rs_syms - ptx_entries)
    if missing_from_ptx:
        errors.append(f"Rust get_fn() symbols missing from nk_kernels.ptx: {missing_from_ptx}")

    # 3. Every CUDA `__global__ void <name>` in `.cu` must be compiled into PTX
    cu_syms = set(
        re.findall(
            r'extern\s+"C"\s+__global__\s+(?:__launch_bounds__\([^)]*\)\s+)?void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(',
            cu_text,
        )
    )
    stale_cu = sorted(cu_syms - ptx_entries)
    if stale_cu:
        errors.append(
            f"CUDA kernels in nk_kernels.cu missing from nk_kernels.ptx (recompile PTX!): {stale_cu}"
        )

    if not errors:
        print(
            f"[PASS] CUDA PTX guard: target=sm_80, {len(ptx_entries)} PTX entries, "
            f"{len(rs_syms)} Rust get_fn() hooks, {len(cu_syms)} .cu kernels matched"
        )
    return errors


def check_vulkan_shaders(require_tools: bool) -> list[str]:
    errors: list[str] = []
    comps = sorted(VK_SHADERS.glob("*.comp"))
    if not comps:
        return [f"No .comp shaders found in {VK_SHADERS}"]

    for comp in comps:
        spv = VK_SPV / f"{comp.stem}.spv"
        if not spv.is_file() or spv.stat().st_size == 0:
            errors.append(f"Missing checked-in SPIR-V binary for {comp.name}: {spv}")

    glslang = shutil.which("glslangValidator")
    spirv_val = shutil.which("spirv-val")
    if require_tools and (not glslang or not spirv_val):
        errors.append(
            f"Required Vulkan shader tools missing (glslangValidator={glslang}, spirv-val={spirv_val})"
        )
        return errors

    compiled_count = 0
    if glslang and spirv_val:
        with tempfile.TemporaryDirectory(prefix="nk_vk_ci_") as tmpdir:
            tmp = Path(tmpdir)
            for comp in comps:
                out_spv = tmp / f"{comp.stem}.spv"
                r1 = subprocess.run(
                    [glslang, "-V", "--target-env", "vulkan1.2", str(comp), "-o", str(out_spv)],
                    capture_output=True,
                    text=True,
                )
                if r1.returncode != 0:
                    errors.append(f"glslangValidator failed for {comp.name}: {r1.stdout}{r1.stderr}")
                    continue
                r2 = subprocess.run(
                    [spirv_val, "--target-env", "vulkan1.2", str(out_spv)],
                    capture_output=True,
                    text=True,
                )
                if r2.returncode != 0:
                    errors.append(f"spirv-val failed for freshly compiled {comp.name}: {r2.stdout}{r2.stderr}")
                checked_in = VK_SPV / f"{comp.stem}.spv"
                if checked_in.is_file():
                    r3 = subprocess.run(
                        [spirv_val, "--target-env", "vulkan1.2", str(checked_in)],
                        capture_output=True,
                        text=True,
                    )
                    if r3.returncode != 0:
                        errors.append(f"spirv-val failed for checked-in {checked_in.name}: {r3.stdout}{r3.stderr}")
                compiled_count += 1

    if not errors:
        tool_note = (
            f"compiled & validated {compiled_count}/{len(comps)} shaders (vulkan1.2)"
            if glslang and spirv_val
            else "checked-in .spv presence verified (glslangValidator not installed locally)"
        )
        print(f"[PASS] Vulkan SPIR-V guard: {len(comps)} shaders ({tool_note})")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify CUDA PTX & Vulkan SPIR-V shader integrity")
    ap.add_argument("--ptx-only", action="store_true", help="Only run CUDA PTX checks")
    ap.add_argument("--vulkan-only", action="store_true", help="Only run Vulkan shader checks")
    ap.add_argument("--require-tools", action="store_true", help="Fail if glslangValidator/spirv-val are absent")
    args = ap.parse_args()

    errors: list[str] = []
    if not args.vulkan_only:
        errors.extend(check_cuda_ptx())
    if not args.ptx_only:
        errors.extend(check_vulkan_shaders(require_tools=args.require_tools))

    if errors:
        for e in errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
