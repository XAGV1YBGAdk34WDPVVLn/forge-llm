#!/usr/bin/env python3
"""Deterministic GGUF v3 & Quantized Block Fixture Generator for NulKast-LLM.

Generates tiny (<32KB), spec-compliant GGUF v3 binary files and golden numerical
test vectors (F32, F16, Q8_0, Q4_0) so unit tests and cross-backend parity tests
(CPU SIMD vs CUDA vs Vulkan) run in milliseconds without downloading real models.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import struct
from pathlib import Path

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
DEFAULT_ALIGNMENT = 32

# GGUF metadata value types
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

# GGML tensor dtypes
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def pack_kv_str(key: str, val: str) -> bytes:
    return pack_str(key) + struct.pack("<I", GGUF_TYPE_STRING) + pack_str(val)


def pack_kv_u32(key: str, val: int) -> bytes:
    return pack_str(key) + struct.pack("<II", GGUF_TYPE_UINT32, val)


def pack_kv_f32(key: str, val: float) -> bytes:
    return pack_str(key) + struct.pack("<If", GGUF_TYPE_FLOAT32, val)


def pack_kv_str_array(key: str, vals: list[str]) -> bytes:
    out = pack_str(key) + struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_STRING, len(vals))
    for v in vals:
        out += pack_str(v)
    return out


def align_up(offset: int, alignment: int = DEFAULT_ALIGNMENT) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def f32_to_f16_bytes(val: float) -> bytes:
    return struct.pack("<e", val)


def f16_bytes_to_f32(raw: bytes) -> float:
    return struct.unpack("<e", raw)[0]


def quantize_q8_0_block(vals: list[float]) -> tuple[bytes, list[float]]:
    """Quantize 32 floats into GGML Q8_0 (f16 scale + 32 int8 = 34 bytes)."""
    assert len(vals) == 32
    amax = max(abs(v) for v in vals)
    d = amax / 127.0 if amax > 0 else 0.0
    d_f16_bytes = f32_to_f16_bytes(d)
    d_eff = f16_bytes_to_f32(d_f16_bytes)
    inv_d = 1.0 / d_eff if d_eff != 0.0 else 0.0
    qs = [max(-128, min(127, int(round(v * inv_d)))) for v in vals]
    raw = d_f16_bytes + struct.pack("<32b", *qs)
    dequant = [q * d_eff for q in qs]
    return raw, dequant


def quantize_q4_0_block(vals: list[float]) -> tuple[bytes, list[float]]:
    """Quantize 32 floats into GGML Q4_0 (f16 scale + 16 packed bytes = 18 bytes).
    GGML Q4_0 nibble layout: low nibbles = elements 0..15, high nibbles = elements 16..31.
    """
    assert len(vals) == 32
    amax = max(abs(v) for v in vals)
    d = amax / 7.0 if amax > 0 else 0.0
    d_f16_bytes = f32_to_f16_bytes(d)
    d_eff = f16_bytes_to_f32(d_f16_bytes)
    inv_d = 1.0 / d_eff if d_eff != 0.0 else 0.0

    q_u4 = [max(0, min(15, int(round(v * inv_d)) + 8)) for v in vals]
    packed = bytearray(16)
    for i in range(16):
        packed[i] = (q_u4[i] & 0x0F) | ((q_u4[i + 16] & 0x0F) << 4)
    raw = d_f16_bytes + bytes(packed)
    dequant = [(q - 8) * d_eff for q in q_u4]
    return raw, dequant


def write_tiny_llama_gguf(out_path: Path) -> dict:
    rng = random.Random(42)
    dim = 32
    vocab = 16
    tokens = ["<bos>", "<eos>", "hello", "world", "nulkast", "llm", "rust", "cuda", "vulkan", "simd", " ", "!", ".", "?", "a", "b"]

    kvs = [
        pack_kv_str("general.architecture", "llama"),
        pack_kv_str("general.name", "nk-tiny-fixture"),
        pack_kv_u32("general.alignment", DEFAULT_ALIGNMENT),
        pack_kv_u32("llama.block_count", 1),
        pack_kv_u32("llama.embedding_length", dim),
        pack_kv_u32("llama.feed_forward_length", 64),
        pack_kv_u32("llama.attention.head_count", 4),
        pack_kv_u32("llama.attention.head_count_kv", 2),
        pack_kv_u32("llama.context_length", 128),
        pack_kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5),
        pack_kv_f32("llama.rope.freq_base", 10000.0),
        pack_kv_str_array("tokenizer.ggml.tokens", tokens),
    ]

    # Tensors: token_embd (vocab x dim F32) + output_norm (dim F32) + full 1-layer blk.0 weights
    embd_vals = [round(rng.uniform(-0.5, 0.5), 4) for _ in range(vocab * dim)]
    norm_vals = [1.0 + round(rng.uniform(-0.05, 0.05), 4) for _ in range(dim)]

    embd_bytes = struct.pack(f"<{len(embd_vals)}f", *embd_vals)
    norm_bytes = struct.pack(f"<{len(norm_vals)}f", *norm_vals)

    def rand_f32(n: int, scale: float = 0.25) -> bytes:
        vals = [round(rng.uniform(-scale, scale), 4) for _ in range(n)]
        return struct.pack(f"<{n}f", *vals)

    def ones_f32(n: int) -> bytes:
        vals = [1.0 + round(rng.uniform(-0.05, 0.05), 4) for _ in range(n)]
        return struct.pack(f"<{n}f", *vals)

    kv_dim = (dim // 4) * 2  # head_dim=8, n_kv_heads=2 -> 16
    ffn_dim = 64

    tensors = [
        ("token_embd.weight", [dim, vocab], GGML_TYPE_F32, embd_bytes),
        ("output_norm.weight", [dim], GGML_TYPE_F32, norm_bytes),
        ("blk.0.attn_norm.weight", [dim], GGML_TYPE_F32, ones_f32(dim)),
        ("blk.0.attn_q.weight", [dim, dim], GGML_TYPE_F32, rand_f32(dim * dim)),
        ("blk.0.attn_k.weight", [dim, kv_dim], GGML_TYPE_F32, rand_f32(dim * kv_dim)),
        ("blk.0.attn_v.weight", [dim, kv_dim], GGML_TYPE_F32, rand_f32(dim * kv_dim)),
        ("blk.0.attn_output.weight", [dim, dim], GGML_TYPE_F32, rand_f32(dim * dim)),
        ("blk.0.ffn_norm.weight", [dim], GGML_TYPE_F32, ones_f32(dim)),
        ("blk.0.ffn_gate.weight", [dim, ffn_dim], GGML_TYPE_F32, rand_f32(dim * ffn_dim)),
        ("blk.0.ffn_up.weight", [dim, ffn_dim], GGML_TYPE_F32, rand_f32(dim * ffn_dim)),
        ("blk.0.ffn_down.weight", [ffn_dim, dim], GGML_TYPE_F32, rand_f32(ffn_dim * dim)),
    ]

    # Build tensor info table with aligned relative offsets
    tensor_infos = bytearray()
    data_blob = bytearray()
    for name, dims, dtype, raw in tensors:
        rel_offset = align_up(len(data_blob), DEFAULT_ALIGNMENT)
        data_blob.extend(b"\x00" * (rel_offset - len(data_blob)))
        tensor_infos.extend(pack_str(name))
        tensor_infos.extend(struct.pack("<I", len(dims)))
        for d in dims:
            tensor_infos.extend(struct.pack("<Q", d))
        tensor_infos.extend(struct.pack("<IQ", dtype, rel_offset))
        data_blob.extend(raw)

    header = bytearray()
    header.extend(GGUF_MAGIC)
    header.extend(struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs)))
    for kv in kvs:
        header.extend(kv)
    header.extend(tensor_infos)

    pad = align_up(len(header), DEFAULT_ALIGNMENT) - len(header)
    full_bytes = bytes(header) + (b"\x00" * pad) + bytes(data_blob)
    out_path.write_bytes(full_bytes)

    return {
        "file": out_path.name,
        "bytes": len(full_bytes),
        "sha256": hashlib.sha256(full_bytes).hexdigest(),
        "tensors": len(tensors),
        "kv_count": len(kvs),
        "token_embd_row0_sum": sum(embd_vals[:dim]),
    }


def write_quant_vectors(out_path: Path) -> dict:
    rng = random.Random(1337)
    vec_a = [round(rng.uniform(-2.0, 2.0), 5) for _ in range(64)]
    vec_b = [round(rng.uniform(-1.5, 1.5), 5) for _ in range(64)]

    q8_blocks_hex, q8_dequant = [], []
    q4_blocks_hex, q4_dequant = [], []
    for i in range(0, 64, 32):
        raw8, dq8 = quantize_q8_0_block(vec_a[i : i + 32])
        q8_blocks_hex.append(raw8.hex())
        q8_dequant.extend(dq8)
        raw4, dq4 = quantize_q4_0_block(vec_a[i : i + 32])
        q4_blocks_hex.append(raw4.hex())
        q4_dequant.extend(dq4)

    # Golden dot products and RMSNorm
    dot_f32 = sum(a * b for a, b in zip(vec_a, vec_b))
    dot_q8_f32 = sum(a * b for a, b in zip(q8_dequant, vec_b))
    dot_q4_f32 = sum(a * b for a, b in zip(q4_dequant, vec_b))

    eps = 1e-5
    rms = math.sqrt(sum(x * x for x in vec_a) / len(vec_a) + eps)
    rmsnorm_f32 = [x / rms for x in vec_a]

    payload = {
        "seed": 1337,
        "len": 64,
        "vec_a": vec_a,
        "vec_b": vec_b,
        "q8_0_blocks_hex": q8_blocks_hex,
        "q8_0_dequant": q8_dequant,
        "q4_0_blocks_hex": q4_blocks_hex,
        "q4_0_dequant": q4_dequant,
        "golden": {
            "dot_f32": dot_f32,
            "dot_q8_0_vs_f32": dot_q8_f32,
            "dot_q4_0_vs_f32": dot_q4_f32,
            "rmsnorm_eps": eps,
            "rmsnorm_f32": rmsnorm_f32,
        },
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"file": out_path.name, "dot_f32": dot_f32, "dot_q8_0": dot_q8_f32, "dot_q4_0": dot_q4_f32}


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic NulKast-LLM GGUF & quantization fixtures")
    parser.add_argument("--out-dir", type=Path, default=Path("fixtures"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    m1 = write_tiny_llama_gguf(args.out_dir / "tiny_llama_f32.gguf")
    m2 = write_quant_vectors(args.out_dir / "quant_vectors.json")
    print(json.dumps({"tiny_llama_gguf": m1, "quant_vectors": m2}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
