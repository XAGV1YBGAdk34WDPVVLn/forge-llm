//! NkStream GPU-Resident & Dual-Stream Ping-Pong Execution Engine:
//! - Hadamard-Rotated `Q8_0` KV Cache (4x smaller KV VRAM, faster long-context FlashAttention)
//! - Automatic VRAM Budgeting (`cuMemGetInfo_v2`) — zero manual `-ngl` guesswork
//! - Tier 0 (Static GDDR7 VRAM) + Tier 1 (Pinned Host RAM + Dual-Stream Async Ping-Pong DMA)
//! - VRAM-to-VRAM Prefix Checkpointing (`cuMemcpyDtoDAsync_v2`)

use std::sync::{Arc, OnceLock};
use std::time::Instant;

fn gpu_profile_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("NULKAST_PROFILE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    })
}

use nk_backend::{
    ComputeBackend, DeviceBuf, GpuAttnParams, GpuBackend, GpuDeltaNetParams, GpuGraph, PinnedBuf,
};
use nk_core::{DType, NkError, Result, TensorView};

use crate::{DeltaNetProjs, LayerMixer, ModelArch, TransformerModel};

pub const MAX_GPU_TILE: usize = 512;

/// Live memory tiering telemetry exposed via `/api/diagnostics` and `nk diag`.
#[derive(Debug, Clone)]
pub struct GpuTierStats {
    pub kv_format: &'static str,
    pub vram_total_mb: usize,
    pub vram_free_mb: usize,
    pub tier0_layers: usize,
    pub tier1_streamed_layers: usize,
    pub kv_budget_mb: usize,
    pub weights_vram_mb: usize,
}

fn gpu_dtype_supported(gpu: &dyn GpuBackend, dt: DType) -> bool {
    gpu.supports_dtype(dt)
}

#[inline]
fn align256(n: usize) -> usize {
    (n + 255) & !255
}

fn upload_vec(gpu: &dyn GpuBackend, v: &[f32]) -> Result<DeviceBuf> {
    let buf = gpu.alloc_f32(v.len())?;
    gpu.upload_f32(buf, v)?;
    Ok(buf)
}

fn upload_opt_vec(gpu: &dyn GpuBackend, v: Option<&[f32]>) -> Result<Option<DeviceBuf>> {
    match v {
        Some(slice) => Ok(Some(upload_vec(gpu, slice)?)),
        None => Ok(None),
    }
}

#[derive(Debug, Clone, Copy)]
struct TensorSlotMeta {
    offset: usize,
    dtype: DType,
    rows: usize,
    cols: usize,
}

#[derive(Debug, Clone, Copy)]
enum PackedDeltaNetProjs {
    Fused {
        qkv_gate: TensorSlotMeta,
        beta_alpha: TensorSlotMeta,
    },
    Split {
        qkv: TensorSlotMeta,
        gate: TensorSlotMeta,
        beta: TensorSlotMeta,
        alpha: TensorSlotMeta,
    },
}

#[derive(Debug, Clone, Copy)]
enum PackedMixerMeta {
    Attention {
        wq: TensorSlotMeta,
        wk: TensorSlotMeta,
        wv: TensorSlotMeta,
        wo: TensorSlotMeta,
    },
    DeltaNet {
        projs: PackedDeltaNetProjs,
        ssm_out: TensorSlotMeta,
    },
}

/// A Tier-1 overflow layer packed into a single contiguous page-locked host RAM blob
/// for peak PCIe Gen 4/5 async DMA into the 2-slot VRAM ping-pong ring.
#[derive(Debug)]
struct PinnedLayerBlob {
    pinned: PinnedBuf,
    total_bytes: usize,
    mixer: PackedMixerMeta,
    w_gate: TensorSlotMeta,
    w_up: TensorSlotMeta,
    w_down: TensorSlotMeta,
}

#[derive(Debug)]
pub(crate) struct GpuAttnNorms {
    q_bias: Option<DeviceBuf>,
    k_bias: Option<DeviceBuf>,
    v_bias: Option<DeviceBuf>,
    q_norm: Option<DeviceBuf>,
    k_norm: Option<DeviceBuf>,
}

#[derive(Debug)]
pub(crate) struct GpuDeltaNetNorms {
    conv1d: DeviceBuf,
    ssm_a: DeviceBuf,
    ssm_dt_bias: DeviceBuf,
    ssm_norm: DeviceBuf,
}

#[derive(Debug)]
pub(crate) enum GpuLayerMixer {
    Attention(GpuAttnNorms),
    DeltaNet(GpuDeltaNetNorms),
}

#[derive(Debug)]
pub(crate) struct GpuLayerWeights {
    attn_norm: DeviceBuf,
    ffn_norm: DeviceBuf,
    mixer: GpuLayerMixer,
}

#[derive(Debug, Clone, Copy)]
struct OwnedTensor {
    buf: DeviceBuf,
    dtype: DType,
    rows: usize,
    cols: usize,
}

fn upload_weight_owned(gpu: &dyn GpuBackend, tv: &TensorView<'_>) -> Result<OwnedTensor> {
    let buf = gpu.alloc_weight(tv)?;
    Ok(OwnedTensor {
        buf,
        dtype: tv.dtype,
        rows: tv.rows(),
        cols: tv.cols(),
    })
}

#[derive(Debug, Clone, Copy)]
enum Tier0DeltaNetProjs {
    Fused {
        qkv_gate: OwnedTensor,
        beta_alpha: OwnedTensor,
    },
    Split {
        qkv: OwnedTensor,
        gate: OwnedTensor,
        beta: OwnedTensor,
        alpha: OwnedTensor,
    },
}

#[derive(Debug)]
enum Tier0MixerWeights {
    Attention {
        wq: OwnedTensor,
        wk: OwnedTensor,
        wv: OwnedTensor,
        wo: OwnedTensor,
    },
    DeltaNet {
        projs: Tier0DeltaNetProjs,
        ssm_out: OwnedTensor,
    },
}

#[derive(Debug)]
struct Tier0LayerWeights {
    mixer: Tier0MixerWeights,
    w_gate: OwnedTensor,
    w_up: OwnedTensor,
    w_down: OwnedTensor,
}

/// Pre-uploaded 1D vectors + owned Tier-0 static VRAM weights + optional Tier-1 pinned ping-pong ring.
/// Every VRAM allocation is deterministically freed in `Drop` (zero VRAM leaks on model switch!).
pub(crate) struct GpuModelWeights {
    backend: Arc<dyn ComputeBackend>,
    layers: Vec<GpuLayerWeights>,
    tier0: Vec<Tier0LayerWeights>,
    out_weight: OwnedTensor,
    output_norm: DeviceBuf,
    overflow: Vec<PinnedLayerBlob>,
    pingpong_slots: [DeviceBuf; 2],
    pub(crate) stats: GpuTierStats,
}

impl std::fmt::Debug for GpuModelWeights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuModelWeights")
            .field("tier0_layers", &self.tier0.len())
            .field("tier1_streamed_layers", &self.overflow.len())
            .finish()
    }
}

fn layer_weight_bytes(model: &TransformerModel, l: usize) -> usize {
    let lw = &model.layers[l];
    let mut tot = 0usize;
    let mut add = |tv: TensorView<'_>| {
        tot = align256(tot) + tv.data.len();
    };
    match &lw.mixer {
        LayerMixer::Attention(att) => {
            add(model.gguf.tensor_from_handle(&att.wq));
            add(model.gguf.tensor_from_handle(&att.wk));
            add(model.gguf.tensor_from_handle(&att.wv));
            add(model.gguf.tensor_from_handle(&att.wo));
        }
        LayerMixer::DeltaNet(dn) => {
            match &dn.projs {
                DeltaNetProjs::Fused { qkv_gate, beta_alpha } => {
                    add(model.gguf.tensor_from_handle(qkv_gate));
                    add(model.gguf.tensor_from_handle(beta_alpha));
                }
                DeltaNetProjs::Split { qkv, gate, beta, alpha } => {
                    add(model.gguf.tensor_from_handle(qkv));
                    add(model.gguf.tensor_from_handle(gate));
                    add(model.gguf.tensor_from_handle(beta));
                    add(model.gguf.tensor_from_handle(alpha));
                }
            }
            add(model.gguf.tensor_from_handle(&dn.ssm_out));
        }
    }
    add(model.gguf.tensor_from_handle(&lw.w_gate));
    add(model.gguf.tensor_from_handle(&lw.w_up));
    add(model.gguf.tensor_from_handle(&lw.w_down));
    align256(tot)
}

fn pack_overflow_layer(
    gpu: &dyn GpuBackend,
    model: &TransformerModel,
    l: usize,
) -> Result<PinnedLayerBlob> {
    let lw = &model.layers[l];
    let cap = layer_weight_bytes(model, l);
    let mut staging = vec![0u8; cap];
    let mut cursor = 0usize;

    let mut append = |tv: TensorView<'_>| -> TensorSlotMeta {
        cursor = align256(cursor);
        let off = cursor;
        staging[off..off + tv.data.len()].copy_from_slice(tv.data);
        cursor = off + tv.data.len();
        TensorSlotMeta {
            offset: off,
            dtype: tv.dtype,
            rows: tv.rows(),
            cols: tv.cols(),
        }
    };

    let mixer = match &lw.mixer {
        LayerMixer::Attention(att) => PackedMixerMeta::Attention {
            wq: append(model.gguf.tensor_from_handle(&att.wq)),
            wk: append(model.gguf.tensor_from_handle(&att.wk)),
            wv: append(model.gguf.tensor_from_handle(&att.wv)),
            wo: append(model.gguf.tensor_from_handle(&att.wo)),
        },
        LayerMixer::DeltaNet(dn) => {
            let projs = match &dn.projs {
                DeltaNetProjs::Fused { qkv_gate, beta_alpha } => PackedDeltaNetProjs::Fused {
                    qkv_gate: append(model.gguf.tensor_from_handle(qkv_gate)),
                    beta_alpha: append(model.gguf.tensor_from_handle(beta_alpha)),
                },
                DeltaNetProjs::Split { qkv, gate, beta, alpha } => PackedDeltaNetProjs::Split {
                    qkv: append(model.gguf.tensor_from_handle(qkv)),
                    gate: append(model.gguf.tensor_from_handle(gate)),
                    beta: append(model.gguf.tensor_from_handle(beta)),
                    alpha: append(model.gguf.tensor_from_handle(alpha)),
                },
            };
            PackedMixerMeta::DeltaNet {
                projs,
                ssm_out: append(model.gguf.tensor_from_handle(&dn.ssm_out)),
            }
        }
    };
    let w_gate = append(model.gguf.tensor_from_handle(&lw.w_gate));
    let w_up = append(model.gguf.tensor_from_handle(&lw.w_up));
    let w_down = append(model.gguf.tensor_from_handle(&lw.w_down));
    let total_bytes = align256(cursor);

    let pinned = gpu.alloc_pinned_from(&staging[..total_bytes])?;
    Ok(PinnedLayerBlob {
        pinned,
        total_bytes,
        mixer,
        w_gate,
        w_up,
        w_down,
    })
}

impl GpuModelWeights {
    pub(crate) fn try_build(model: &TransformerModel) -> Option<Self> {
        let gpu = model.backend.as_gpu()?;
        let cfg = &model.config;
        if cfg.head_dim > 256 || cfg.ssm_state_size > 256 {
            return None;
        }
        let out_tv = model.gguf.tensor_from_handle(&model.out_handle);
        if !gpu_dtype_supported(gpu, out_tv.dtype) {
            return None;
        }
        for lw in &model.layers {
            for h in [&lw.w_gate, &lw.w_up, &lw.w_down] {
                if !gpu_dtype_supported(gpu, model.gguf.tensor_from_handle(h).dtype) {
                    return None;
                }
            }
            match &lw.mixer {
                LayerMixer::Attention(att) => {
                    for h in [&att.wq, &att.wk, &att.wv, &att.wo] {
                        if !gpu_dtype_supported(gpu, model.gguf.tensor_from_handle(h).dtype) {
                            return None;
                        }
                    }
                }
                LayerMixer::DeltaNet(dn) => {
                    match &dn.projs {
                        DeltaNetProjs::Fused { qkv_gate, beta_alpha } => {
                            for h in [qkv_gate, beta_alpha, &dn.ssm_out] {
                                if !gpu_dtype_supported(gpu, model.gguf.tensor_from_handle(h).dtype) {
                                    return None;
                                }
                            }
                        }
                        DeltaNetProjs::Split { qkv, gate, beta, alpha } => {
                            for h in [qkv, gate, beta, alpha, &dn.ssm_out] {
                                if !gpu_dtype_supported(gpu, model.gguf.tensor_from_handle(h).dtype) {
                                    return None;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Compute exact VRAM budget using Hadamard-Q8_0 KV sizing (4x smaller than F32!)
        let (free_vram, total_vram) = gpu.vram_info().ok()?;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let qkv_dim = cfg.ssm_qkv_dim();
        let conv_hist_len = cfg.ssm_conv_kernel.saturating_sub(1) * qkv_dim;
        let state_len = cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size;

        let mut kv_bytes = 0usize;
        for lw in &model.layers {
            match lw.mixer {
                LayerMixer::Attention(_) => {
                    // int8 K + int8 V + f32 k_scale + f32 v_scale
                    kv_bytes += cfg.max_seq_len * kv_dim * 2 + cfg.max_seq_len * cfg.n_kv_heads * 8;
                }
                LayerMixer::DeltaNet(_) => {
                    kv_bytes += (conv_hist_len + state_len) * 4;
                }
            }
        }
        // Account for activation scratch (~64 MiB), output head, and safety reserve.
        // On WSL2 (`/dev/dxg`), Windows WDDM silently spills CUDA allocations into Shared System RAM
        // (collapsing bandwidth 10x+) if VRAM nears capacity, so reserve 2048 MiB automatically!
        let default_reserve_mb = if std::path::Path::new("/dev/dxg").exists() {
            2560
        } else {
            640
        };
        let reserve_mb = std::env::var("NULKAST_VRAM_RESERVE_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(default_reserve_mb);
        let scratch_and_out = 224 * 1024 * 1024 + out_tv.data.len() + reserve_mb * 1024 * 1024;
        let per_layer_sizes: Vec<usize> = (0..model.layers.len())
            .map(|l| layer_weight_bytes(model, l))
            .collect();
        let max_layer_bytes = per_layer_sizes.iter().copied().max().unwrap_or(0);
        let total_layer_bytes: usize = per_layer_sizes.iter().sum();

        // Decide how many layers stay statically pinned in Tier-0 VRAM vs Tier-1 Ping-Pong Stream.
        let forced_gpu_layers = std::env::var("NULKAST_GPU_LAYERS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok());

        let avail_for_weights = free_vram.saturating_sub(kv_bytes + scratch_and_out);
        let tier0_layers = if let Some(forced) = forced_gpu_layers {
            forced.min(model.layers.len())
        } else if total_layer_bytes <= avail_for_weights {
            model.layers.len()
        } else {
            // Reserve 2 ping-pong staging slots so overflow layers stream at peak PCIe Gen 5 DMA!
            let budget_with_ring = avail_for_weights.saturating_sub(max_layer_bytes * 2);
            let mut used = 0usize;
            let mut count = 0usize;
            for &sz in &per_layer_sizes {
                if used + sz <= budget_with_ring {
                    used += sz;
                    count += 1;
                } else {
                    break;
                }
            }
            count
        };

        // Upload 1D norms/biases for all layers (tiny, <4 MiB total) + owned Tier-0 static 2D weights.
        let mut layers = Vec::with_capacity(model.layers.len());
        let mut tier0 = Vec::with_capacity(tier0_layers);
        let mut overflow = Vec::with_capacity(model.layers.len().saturating_sub(tier0_layers));
        let mut weights_vram_bytes = out_tv.data.len();

        for (l, lw) in model.layers.iter().enumerate() {
            let attn_norm = upload_vec(gpu, &lw.attn_norm).ok()?;
            let ffn_norm = upload_vec(gpu, &lw.ffn_norm).ok()?;
            let is_tier0 = l < tier0_layers;

            let (mixer, t0_mixer) = match &lw.mixer {
                LayerMixer::Attention(att) => {
                    let t0m = if is_tier0 {
                        Some(Tier0MixerWeights::Attention {
                            wq: upload_weight_owned(gpu, &model.gguf.tensor_from_handle(&att.wq)).ok()?,
                            wk: upload_weight_owned(gpu, &model.gguf.tensor_from_handle(&att.wk)).ok()?,
                            wv: upload_weight_owned(gpu, &model.gguf.tensor_from_handle(&att.wv)).ok()?,
                            wo: upload_weight_owned(gpu, &model.gguf.tensor_from_handle(&att.wo)).ok()?,
                        })
                    } else {
                        None
                    };
                    (
                        GpuLayerMixer::Attention(GpuAttnNorms {
                            q_bias: upload_opt_vec(gpu, att.q_bias.as_deref()).ok()?,
                            k_bias: upload_opt_vec(gpu, att.k_bias.as_deref()).ok()?,
                            v_bias: upload_opt_vec(gpu, att.v_bias.as_deref()).ok()?,
                            q_norm: upload_opt_vec(gpu, att.q_norm.as_deref()).ok()?,
                            k_norm: upload_opt_vec(gpu, att.k_norm.as_deref()).ok()?,
                        }),
                        t0m,
                    )
                }
                LayerMixer::DeltaNet(dn) => {
                    let t0m = if is_tier0 {
                        let projs = match &dn.projs {
                            DeltaNetProjs::Fused { qkv_gate, beta_alpha } => Tier0DeltaNetProjs::Fused {
                                qkv_gate: upload_weight_owned(gpu, &model.gguf.tensor_from_handle(qkv_gate)).ok()?,
                                beta_alpha: upload_weight_owned(gpu, &model.gguf.tensor_from_handle(beta_alpha)).ok()?,
                            },
                            DeltaNetProjs::Split { qkv, gate, beta, alpha } => Tier0DeltaNetProjs::Split {
                                qkv: upload_weight_owned(gpu, &model.gguf.tensor_from_handle(qkv)).ok()?,
                                gate: upload_weight_owned(gpu, &model.gguf.tensor_from_handle(gate)).ok()?,
                                beta: upload_weight_owned(gpu, &model.gguf.tensor_from_handle(beta)).ok()?,
                                alpha: upload_weight_owned(gpu, &model.gguf.tensor_from_handle(alpha)).ok()?,
                            },
                        };
                        Some(Tier0MixerWeights::DeltaNet {
                            projs,
                            ssm_out: upload_weight_owned(gpu, &model.gguf.tensor_from_handle(&dn.ssm_out)).ok()?,
                        })
                    } else {
                        None
                    };
                    (
                        GpuLayerMixer::DeltaNet(GpuDeltaNetNorms {
                            conv1d: upload_vec(gpu, &dn.conv1d).ok()?,
                            ssm_a: upload_vec(gpu, &dn.ssm_a).ok()?,
                            ssm_dt_bias: upload_vec(gpu, &dn.ssm_dt_bias).ok()?,
                            ssm_norm: upload_vec(gpu, &dn.ssm_norm).ok()?,
                        }),
                        t0m,
                    )
                }
            };

            if let Some(t0m) = t0_mixer {
                tier0.push(Tier0LayerWeights {
                    mixer: t0m,
                    w_gate: upload_weight_owned(gpu, &model.gguf.tensor_from_handle(&lw.w_gate)).ok()?,
                    w_up: upload_weight_owned(gpu, &model.gguf.tensor_from_handle(&lw.w_up)).ok()?,
                    w_down: upload_weight_owned(gpu, &model.gguf.tensor_from_handle(&lw.w_down)).ok()?,
                });
                weights_vram_bytes += per_layer_sizes[l];
            } else {
                overflow.push(pack_overflow_layer(gpu, model, l).ok()?);
            }

            layers.push(GpuLayerWeights {
                attn_norm,
                ffn_norm,
                mixer,
            });
        }

        let pingpong_slots = if !overflow.is_empty() {
            let slot_sz = overflow.iter().map(|b| b.total_bytes).max().unwrap_or(0);
            weights_vram_bytes += slot_sz * 2;
            [gpu.alloc_bytes(slot_sz).ok()?, gpu.alloc_bytes(slot_sz).ok()?]
        } else {
            [DeviceBuf::NULL, DeviceBuf::NULL]
        };

        let out_weight = upload_weight_owned(gpu, &out_tv).ok()?;
        let output_norm = upload_vec(gpu, &model.output_norm).ok()?;
        let (free_after, _) = gpu.vram_info().unwrap_or((0, total_vram));

        let stats = GpuTierStats {
            kv_format: "Hadamard-Q8_0",
            vram_total_mb: total_vram / (1024 * 1024),
            vram_free_mb: free_after / (1024 * 1024),
            tier0_layers: tier0.len(),
            tier1_streamed_layers: overflow.len(),
            kv_budget_mb: kv_bytes / (1024 * 1024),
            weights_vram_mb: weights_vram_bytes / (1024 * 1024),
        };

        Some(Self {
            backend: Arc::clone(&model.backend),
            layers,
            tier0,
            out_weight,
            output_norm,
            overflow,
            pingpong_slots,
            stats,
        })
    }
}

impl Drop for GpuModelWeights {
    fn drop(&mut self) {
        if let Some(gpu) = self.backend.as_gpu() {
            let _ = gpu.free_buf(self.output_norm);
            let _ = gpu.free_buf(self.out_weight.buf);
            for t0 in &self.tier0 {
                match &t0.mixer {
                    Tier0MixerWeights::Attention { wq, wk, wv, wo } => {
                        for b in [wq.buf, wk.buf, wv.buf, wo.buf] {
                            let _ = gpu.free_buf(b);
                        }
                    }
                    Tier0MixerWeights::DeltaNet { projs, ssm_out } => {
                        match projs {
                            Tier0DeltaNetProjs::Fused { qkv_gate, beta_alpha } => {
                                for b in [qkv_gate.buf, beta_alpha.buf, ssm_out.buf] {
                                    let _ = gpu.free_buf(b);
                                }
                            }
                            Tier0DeltaNetProjs::Split { qkv, gate, beta, alpha } => {
                                for b in [qkv.buf, gate.buf, beta.buf, alpha.buf, ssm_out.buf] {
                                    let _ = gpu.free_buf(b);
                                }
                            }
                        }
                    }
                }
                for b in [t0.w_gate.buf, t0.w_up.buf, t0.w_down.buf] {
                    let _ = gpu.free_buf(b);
                }
            }
            for slot in self.pingpong_slots {
                let _ = gpu.free_buf(slot);
            }
            for blob in &self.overflow {
                let _ = gpu.free_pinned(blob.pinned);
            }
            for lw in &self.layers {
                let _ = gpu.free_buf(lw.attn_norm);
                let _ = gpu.free_buf(lw.ffn_norm);
                match &lw.mixer {
                    GpuLayerMixer::Attention(a) => {
                        for b in [a.q_bias, a.k_bias, a.v_bias, a.q_norm, a.k_norm].into_iter().flatten() {
                            let _ = gpu.free_buf(b);
                        }
                    }
                    GpuLayerMixer::DeltaNet(d) => {
                        let _ = gpu.free_buf(d.conv1d);
                        let _ = gpu.free_buf(d.ssm_a);
                        let _ = gpu.free_buf(d.ssm_dt_bias);
                        let _ = gpu.free_buf(d.ssm_norm);
                    }
                }
            }
        }
    }
}

#[derive(Debug)]
struct GpuDeltaNetState {
    conv_hist: DeviceBuf,
    conv_hist_len: usize,
    state: DeviceBuf,
    state_len: usize,
}

#[derive(Debug)]
struct GpuKvQ8Layer {
    k_q8: DeviceBuf,
    k_scale: DeviceBuf,
    v_q8: DeviceBuf,
    v_scale: DeviceBuf,
}

/// Compact VRAM prefix snapshot storing Hadamard-Q8_0 KV slices + DeltaNet state.
pub(crate) struct GpuPrefixSnapshot {
    backend: Arc<dyn ComputeBackend>,
    pub(crate) tokens: Vec<u32>,
    kv_len: usize,
    kv_dim: usize,
    n_kv_heads: usize,
    kv: Vec<Option<GpuKvQ8Layer>>,
    ssm: Vec<Option<GpuDeltaNetState>>,
}

impl std::fmt::Debug for GpuPrefixSnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuPrefixSnapshot")
            .field("tokens", &self.tokens.len())
            .finish()
    }
}

impl Drop for GpuPrefixSnapshot {
    fn drop(&mut self) {
        if let Some(gpu) = self.backend.as_gpu() {
            for layer in self.kv.iter().flatten() {
                let _ = gpu.free_buf(layer.k_q8);
                let _ = gpu.free_buf(layer.k_scale);
                let _ = gpu.free_buf(layer.v_q8);
                let _ = gpu.free_buf(layer.v_scale);
            }
            for s in self.ssm.iter().flatten() {
                let _ = gpu.free_buf(s.conv_hist);
                let _ = gpu.free_buf(s.state);
            }
        }
    }
}

/// Full GPU-resident session state (Hadamard-Q8_0 KV cache, SnapKV importance scores,
/// VRAM DeltaNet states, and scratch buffers).
pub(crate) struct GpuSessionState {
    backend: Arc<dyn ComputeBackend>,
    max_seq: usize,
    kv_dim: usize,
    n_kv_heads: usize,
    kv: Vec<Option<GpuKvQ8Layer>>,
    kv_imp: Vec<Option<DeviceBuf>>,
    ssm: Vec<Option<GpuDeltaNetState>>,
    d_x: DeviceBuf,
    d_xb: DeviceBuf,
    d_xb2: DeviceBuf,
    d_q_raw: DeviceBuf,
    d_q: DeviceBuf,
    d_q_gate: DeviceBuf,
    d_k: DeviceBuf,
    d_v: DeviceBuf,
    d_attn_out: DeviceBuf,
    d_ffn_gate: DeviceBuf,
    d_ffn_up: DeviceBuf,
    d_ssm_qkv_gate: DeviceBuf,
    d_ssm_ba: DeviceBuf,
    d_ssm_conv: DeviceBuf,
    d_ssm_out: DeviceBuf,
    d_logits: DeviceBuf,
    host_x: Vec<f32>,
    pub(crate) system_checkpoint: Option<GpuPrefixSnapshot>,
    /// Captured 1-call CUDA Graphs for single-token Tier-0 decode (`short`: seq<512, `splitk`: seq>=512).
    decode_graph_short: Option<GpuGraph>,
    decode_graph_splitk: Option<GpuGraph>,
}

impl std::fmt::Debug for GpuSessionState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuSessionState")
            .field("max_seq", &self.max_seq)
            .field("kv_dim", &self.kv_dim)
            .finish()
    }
}

impl GpuSessionState {
    pub(crate) fn try_new(model: &TransformerModel) -> Option<Self> {
        model.gpu_weights.as_ref()?;
        let gpu = model.backend.as_gpu()?;
        let cfg = &model.config;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let ssm_qkv_dim = cfg.ssm_qkv_dim();
        let ssm_qkv_gate_dim = ssm_qkv_dim + cfg.ssm_inner_size;
        let conv_hist_len = cfg.ssm_conv_kernel.saturating_sub(1) * ssm_qkv_dim;
        let state_len = cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size;

        struct AllocGuard<'a> {
            gpu: &'a dyn GpuBackend,
            bufs: Vec<DeviceBuf>,
        }
        impl<'a> AllocGuard<'a> {
            fn bytes(&mut self, n: usize) -> Option<DeviceBuf> {
                let b = self.gpu.alloc_bytes(n).ok()?;
                self.bufs.push(b);
                Some(b)
            }
            fn f32(&mut self, n: usize) -> Option<DeviceBuf> {
                let b = self.gpu.alloc_f32(n).ok()?;
                self.bufs.push(b);
                Some(b)
            }
            fn disarm(mut self) {
                self.bufs.clear();
            }
        }
        impl Drop for AllocGuard<'_> {
            fn drop(&mut self) {
                for &b in &self.bufs {
                    let _ = self.gpu.free_buf(b);
                }
            }
        }

        let mut ag = AllocGuard { gpu, bufs: Vec::with_capacity(cfg.n_layers * 5 + 16) };
        let mut kv = Vec::with_capacity(cfg.n_layers);
        let mut kv_imp = Vec::with_capacity(cfg.n_layers);
        let mut ssm = Vec::with_capacity(cfg.n_layers);
        let mut has_attn = false;
        let mut has_gated_q = false;
        let mut has_ssm = false;

        for lw in &model.layers {
            match &lw.mixer {
                LayerMixer::Attention(att) => {
                    has_attn = true;
                    if att.gated_q {
                        has_gated_q = true;
                    }
                    kv.push(Some(GpuKvQ8Layer {
                        k_q8: ag.bytes(cfg.max_seq_len * kv_dim)?,
                        k_scale: ag.f32(cfg.max_seq_len * cfg.n_kv_heads)?,
                        v_q8: ag.bytes(cfg.max_seq_len * kv_dim)?,
                        v_scale: ag.f32(cfg.max_seq_len * cfg.n_kv_heads)?,
                    }));
                    kv_imp.push(Some(ag.f32(cfg.max_seq_len)?));
                    ssm.push(None);
                }
                LayerMixer::DeltaNet(_) => {
                    has_ssm = true;
                    kv.push(None);
                    kv_imp.push(None);
                    ssm.push(Some(GpuDeltaNetState {
                        conv_hist: ag.f32(conv_hist_len)?,
                        conv_hist_len,
                        state: ag.f32(state_len)?,
                        state_len,
                    }));
                }
            }
        }

        let b = MAX_GPU_TILE;
        let state = Self {
            backend: Arc::clone(&model.backend),
            max_seq: cfg.max_seq_len,
            kv_dim,
            n_kv_heads: cfg.n_kv_heads,
            kv,
            kv_imp,
            ssm,
            d_x: ag.f32(b * cfg.dim)?,
            d_xb: ag.f32(b * cfg.dim)?,
            d_xb2: ag.f32(b * cfg.dim)?,
            d_q_raw: if has_gated_q { ag.f32(b * q_dim * 2)? } else { DeviceBuf::NULL },
            d_q: if has_attn { ag.f32(b * q_dim)? } else { DeviceBuf::NULL },
            d_q_gate: if has_gated_q { ag.f32(b * q_dim)? } else { DeviceBuf::NULL },
            d_k: if has_attn { ag.f32(b * kv_dim)? } else { DeviceBuf::NULL },
            d_v: if has_attn { ag.f32(b * kv_dim)? } else { DeviceBuf::NULL },
            d_attn_out: if has_attn { ag.f32(b * q_dim)? } else { DeviceBuf::NULL },
            d_ffn_gate: ag.f32(b * cfg.hidden_dim)?,
            d_ffn_up: ag.f32(b * cfg.hidden_dim)?,
            d_ssm_qkv_gate: if has_ssm { ag.f32(b * ssm_qkv_gate_dim)? } else { DeviceBuf::NULL },
            d_ssm_ba: if has_ssm { ag.f32(b * cfg.ssm_time_step_rank * 2)? } else { DeviceBuf::NULL },
            d_ssm_conv: if has_ssm { ag.f32(b * ssm_qkv_dim)? } else { DeviceBuf::NULL },
            d_ssm_out: if has_ssm { ag.f32(b * cfg.ssm_inner_size)? } else { DeviceBuf::NULL },
            d_logits: ag.f32(cfg.vocab_size)?,
            host_x: vec![0.0f32; b * cfg.dim],
            system_checkpoint: None,
            decode_graph_short: None,
            decode_graph_splitk: None,
        };
        ag.disarm();
        Some(state)
    }

    pub(crate) fn clear(&mut self) -> Result<()> {
        let Some(gpu) = self.backend.as_gpu() else {
            return Ok(());
        };
        let kv_bytes = self.max_seq * self.kv_dim;
        let sc_floats = self.max_seq * self.n_kv_heads;
        for layer in self.kv.iter().flatten() {
            gpu.zero_bytes(layer.k_q8, kv_bytes)?;
            gpu.zero_f32(layer.k_scale, sc_floats)?;
            gpu.zero_bytes(layer.v_q8, kv_bytes)?;
            gpu.zero_f32(layer.v_scale, sc_floats)?;
        }
        for imp in self.kv_imp.iter().flatten() {
            gpu.zero_f32(*imp, self.max_seq)?;
        }
        for s in self.ssm.iter().flatten() {
            gpu.zero_f32(s.conv_hist, s.conv_hist_len)?;
            gpu.zero_f32(s.state, s.state_len)?;
        }
        Ok(())
    }

    pub(crate) fn save_checkpoint(&mut self, tokens: &[u32]) -> Result<()> {
        let Some(gpu) = self.backend.as_gpu() else {
            return Ok(());
        };
        let len = tokens.len().min(self.max_seq);
        let q8_span = len * self.kv_dim;
        let sc_span = len * self.n_kv_heads;
        let mut kv_snap = Vec::with_capacity(self.kv.len());
        let mut ssm_snap = Vec::with_capacity(self.ssm.len());

        for l in 0..self.kv.len() {
            if let Some(layer) = &self.kv[l] {
                let kq = gpu.alloc_bytes(q8_span)?;
                let ks = gpu.alloc_f32(sc_span)?;
                let vq = gpu.alloc_bytes(q8_span)?;
                let vs = gpu.alloc_f32(sc_span)?;
                gpu.copy_d2d_bytes(kq, 0, layer.k_q8, 0, q8_span)?;
                gpu.copy_d2d_f32(ks, 0, layer.k_scale, 0, sc_span)?;
                gpu.copy_d2d_bytes(vq, 0, layer.v_q8, 0, q8_span)?;
                gpu.copy_d2d_f32(vs, 0, layer.v_scale, 0, sc_span)?;
                kv_snap.push(Some(GpuKvQ8Layer {
                    k_q8: kq,
                    k_scale: ks,
                    v_q8: vq,
                    v_scale: vs,
                }));
                ssm_snap.push(None);
            } else {
                kv_snap.push(None);
                if let Some(s) = &self.ssm[l] {
                    let ch = gpu.alloc_f32(s.conv_hist_len)?;
                    let st = gpu.alloc_f32(s.state_len)?;
                    gpu.copy_d2d_f32(ch, 0, s.conv_hist, 0, s.conv_hist_len)?;
                    gpu.copy_d2d_f32(st, 0, s.state, 0, s.state_len)?;
                    ssm_snap.push(Some(GpuDeltaNetState {
                        conv_hist: ch,
                        conv_hist_len: s.conv_hist_len,
                        state: st,
                        state_len: s.state_len,
                    }));
                } else {
                    ssm_snap.push(None);
                }
            }
        }
        self.system_checkpoint = Some(GpuPrefixSnapshot {
            backend: Arc::clone(&self.backend),
            tokens: tokens[..len].to_vec(),
            kv_len: len,
            kv_dim: self.kv_dim,
            n_kv_heads: self.n_kv_heads,
            kv: kv_snap,
            ssm: ssm_snap,
        });
        Ok(())
    }

    pub(crate) fn restore_checkpoint(&mut self) -> Result<usize> {
        let Some(gpu) = self.backend.as_gpu() else {
            return Ok(0);
        };
        let Some(snap) = &self.system_checkpoint else {
            return Ok(0);
        };
        let q8_span = snap.kv_len * snap.kv_dim;
        let sc_span = snap.kv_len * snap.n_kv_heads;
        for l in 0..self.kv.len() {
            if let (Some(dst), Some(src)) = (&self.kv[l], &snap.kv[l]) {
                gpu.copy_d2d_bytes(dst.k_q8, 0, src.k_q8, 0, q8_span)?;
                gpu.copy_d2d_f32(dst.k_scale, 0, src.k_scale, 0, sc_span)?;
                gpu.copy_d2d_bytes(dst.v_q8, 0, src.v_q8, 0, q8_span)?;
                gpu.copy_d2d_f32(dst.v_scale, 0, src.v_scale, 0, sc_span)?;
            }
            if let (Some(dst), Some(src)) = (&self.ssm[l], &snap.ssm[l]) {
                gpu.copy_d2d_f32(dst.conv_hist, 0, src.conv_hist, 0, dst.conv_hist_len)?;
                gpu.copy_d2d_f32(dst.state, 0, src.state, 0, dst.state_len)?;
            }
        }
        for imp in self.kv_imp.iter().flatten() {
            gpu.zero_f32(*imp, self.max_seq)?;
        }
        Ok(snap.tokens.len())
    }

    /// Engine-level NkStream KV-Cache Compaction (Attention-Sink + SnapKV Heavy-Hitter) in VRAM:
    /// - Lazily allocates 1 single-layer temporary gather buffer (0 VRAM overhead during normal decode)
    /// - Keeps first `sink_tokens` + top-K heavy-hitter middle tokens + verbatim recent sliding window
    /// - Leaves DeltaNet SSM layers untouched (constant O(1) recurrent state!)
    ///
    /// Returns the number of evicted KV slots (`kv_len - target_len`).
    pub(crate) fn compact_kv(
        &mut self,
        kv_len: usize,
        head_dim: usize,
        sink_tokens: usize,
        target_len: usize,
    ) -> Result<usize> {
        if target_len >= kv_len || kv_len == 0 {
            return Ok(0);
        }
        let Some(gpu) = self.backend.as_gpu() else {
            return Ok(0);
        };
        let attn_layers: Vec<usize> = self
            .kv
            .iter()
            .enumerate()
            .filter_map(|(l, k)| (k.is_some() && self.kv_imp[l].is_some()).then_some(l))
            .collect();
        if attn_layers.is_empty() {
            return Ok(0);
        }

        // Phase 1: Download importance scores and build ONE batched keep-index table for all attention layers
        // so Phase 2 uploads ONCE and runs all gather+D2D compactions back-to-back with ZERO host stalls!
        let mut host_imp = vec![0.0f32; kv_len];
        let mut all_keep_bytes = Vec::<u8>::with_capacity(attn_layers.len() * target_len * 4);
        let mut layer_keep_lens = Vec::<usize>::with_capacity(attn_layers.len());
        let mut final_new_len = target_len;
        for &l in &attn_layers {
            let imp_buf = self.kv_imp[l].unwrap();
            gpu.download_f32(imp_buf, &mut host_imp)?;
            let keep = crate::select_kv_keep_indices(&host_imp, kv_len, sink_tokens, target_len);
            final_new_len = keep.len();
            layer_keep_lens.push(keep.len());
            for &idx in &keep {
                all_keep_bytes.extend_from_slice(&(idx as i32).to_ne_bytes());
            }
        }

        let q8_span = target_len * self.kv_dim;
        let sc_span = target_len * self.n_kv_heads;

        // RAII guard ensures zero VRAM leaks even if an allocation fails partway through.
        struct TempBufGuard<'a> {
            gpu: &'a dyn GpuBackend,
            bufs: [DeviceBuf; 5],
        }
        impl Drop for TempBufGuard<'_> {
            fn drop(&mut self) {
                for b in self.bufs {
                    if b.0 != 0 {
                        let _ = self.gpu.free_buf(b);
                    }
                }
            }
        }
        let mut guard = TempBufGuard {
            gpu,
            bufs: [DeviceBuf::NULL; 5],
        };
        guard.bufs[0] = gpu.alloc_bytes(q8_span)?;
        guard.bufs[1] = gpu.alloc_f32(sc_span)?;
        guard.bufs[2] = gpu.alloc_bytes(q8_span)?;
        guard.bufs[3] = gpu.alloc_f32(sc_span)?;
        guard.bufs[4] = gpu.alloc_bytes(all_keep_bytes.len())?;
        let [tmp_k, tmp_ks, tmp_v, tmp_vs, d_keep_all] = guard.bufs;

        // Phase 2: Single HtoD upload + fully pipelined GPU gather & D2D copy across all attention layers!
        gpu.upload_bytes(d_keep_all, &all_keep_bytes)?;
        let mut keep_byte_off = 0usize;
        for (&l, &klen) in attn_layers.iter().zip(layer_keep_lens.iter()) {
            let layer = self.kv[l].as_ref().unwrap();
            let imp_buf = self.kv_imp[l].unwrap();
            let d_keep_l = d_keep_all.offset_bytes(keep_byte_off);
            keep_byte_off += klen * std::mem::size_of::<i32>();
            gpu.gpu_kv_compact_gather_q8(
                layer.k_q8,
                layer.k_scale,
                layer.v_q8,
                layer.v_scale,
                tmp_k,
                tmp_ks,
                tmp_v,
                tmp_vs,
                d_keep_l,
                klen,
                self.n_kv_heads,
                head_dim,
            )?;
            let cp_q8 = klen * self.kv_dim;
            let cp_sc = klen * self.n_kv_heads;
            gpu.copy_d2d_bytes(layer.k_q8, 0, tmp_k, 0, cp_q8)?;
            gpu.copy_d2d_f32(layer.k_scale, 0, tmp_ks, 0, cp_sc)?;
            gpu.copy_d2d_bytes(layer.v_q8, 0, tmp_v, 0, cp_q8)?;
            gpu.copy_d2d_f32(layer.v_scale, 0, tmp_vs, 0, cp_sc)?;
            gpu.zero_f32(imp_buf, self.max_seq)?;
        }
        Ok(kv_len.saturating_sub(final_new_len))
    }
}

impl Drop for GpuSessionState {
    fn drop(&mut self) {
        if let Some(gpu) = self.backend.as_gpu() {
            for g in [self.decode_graph_short, self.decode_graph_splitk].into_iter().flatten() {
                let _ = gpu.graph_destroy(g);
            }
            for layer in self.kv.iter().flatten() {
                let _ = gpu.free_buf(layer.k_q8);
                let _ = gpu.free_buf(layer.k_scale);
                let _ = gpu.free_buf(layer.v_q8);
                let _ = gpu.free_buf(layer.v_scale);
            }
            for imp in self.kv_imp.iter().flatten() {
                let _ = gpu.free_buf(*imp);
            }
            for s in self.ssm.iter().flatten() {
                let _ = gpu.free_buf(s.conv_hist);
                let _ = gpu.free_buf(s.state);
            }
            for b in [
                self.d_x,
                self.d_xb,
                self.d_xb2,
                self.d_q_raw,
                self.d_q,
                self.d_q_gate,
                self.d_k,
                self.d_v,
                self.d_attn_out,
                self.d_ffn_gate,
                self.d_ffn_up,
                self.d_ssm_qkv_gate,
                self.d_ssm_ba,
                self.d_ssm_conv,
                self.d_ssm_out,
                self.d_logits,
            ] {
                let _ = gpu.free_buf(b);
            }
        }
    }
}

/// Execute `tokens` (`1..=MAX_GPU_TILE`) starting at physical `kv_start_pos` and logical `rope_start_pos`.
/// Tier-0 layers run from static GDDR7 VRAM; Tier-1 overflow layers stream asynchronously
/// over PCIe via `copy_stream` into a 2-slot ping-pong ring overlapped with `compute_stream`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_gpu_batch(
    model: &TransformerModel,
    tokens: &[u32],
    kv_start_pos: usize,
    rope_start_pos: usize,
    record_importance: bool,
    st: &mut GpuSessionState,
    logits_out: Option<&mut [f32]>,
    greedy_token_out: Option<&mut u32>,
) -> Result<()> {
    let batch = tokens.len();
    if batch == 0 {
        return Ok(());
    }
    if batch > MAX_GPU_TILE {
        return Err(NkError::Bounds(format!(
            "GPU batch {batch} exceeds MAX_GPU_TILE {MAX_GPU_TILE}"
        )));
    }
    if kv_start_pos + batch > st.max_seq {
        return Err(NkError::Bounds(format!(
            "GPU position {}..{} exceeds max_seq {}",
            kv_start_pos,
            kv_start_pos + batch,
            st.max_seq
        )));
    }

    let gpu = model
        .backend
        .as_gpu()
        .ok_or_else(|| NkError::Backend("missing GPU backend".into()))?;
    let gw = model
        .gpu_weights
        .as_ref()
        .ok_or_else(|| NkError::Backend("missing GPU weights".into()))?;
    let cfg = &model.config;
    let q_dim = cfg.n_heads * cfg.head_dim;
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;
    let ssm_qkv_dim = cfg.ssm_qkv_dim();
    let ssm_qkv_gate_dim = ssm_qkv_dim + cfg.ssm_inner_size;

    let prof = gpu_profile_enabled() && batch >= 16;
    let mut t_emb = 0.0f64;
    let mut t_norm = 0.0f64;
    let mut t_attn_proj = 0.0f64;
    let mut t_attn_core = 0.0f64;
    let mut t_dn_proj = 0.0f64;
    let mut t_dn_core = 0.0f64;
    let mut t_ffn_gu = 0.0f64;
    let mut t_ffn_act = 0.0f64;
    let mut t_ffn_down = 0.0f64;
    let mut t_lm = 0.0f64;
    let t_step = Instant::now();

    // 1. Embed `tokens` into small staging buffer and upload ONCE to `d_x`.
    let embd = model.gguf.tensor_from_handle(&model.embd_handle);
    let gemma_scale = (cfg.dim as f32).sqrt();
    if batch >= 32 {
        let dim = cfg.dim;
        let n_threads = 4usize.min(batch / 16);
        let chunk_toks = batch.div_ceil(n_threads);
        let backend = model.backend.as_ref();
        let is_gemma = cfg.arch == ModelArch::Gemma;
        let mut err: Option<NkError> = None;
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            let mut tok_off = 0usize;
            for dst_chunk in st.host_x[..batch * dim].chunks_mut(chunk_toks * dim) {
                let count = dst_chunk.len() / dim;
                let tok_slice = &tokens[tok_off..tok_off + count];
                tok_off += count;
                handles.push(s.spawn(move || -> Result<()> {
                    for (i, &tok) in tok_slice.iter().enumerate() {
                        let dst = &mut dst_chunk[i * dim..(i + 1) * dim];
                        backend.embed_lookup(&embd, tok as usize, dst)?;
                        if is_gemma {
                            for v in dst.iter_mut() {
                                *v *= gemma_scale;
                            }
                        }
                    }
                    Ok(())
                }));
            }
            for h in handles {
                if let Ok(Err(e)) = h.join() && err.is_none() {
                    err = Some(e);
                }
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
    } else {
        for (t, &tok) in tokens.iter().enumerate() {
            let dst = &mut st.host_x[t * cfg.dim..(t + 1) * cfg.dim];
            model.backend.embed_lookup(&embd, tok as usize, dst)?;
            if cfg.arch == ModelArch::Gemma {
                for v in dst.iter_mut() {
                    *v *= gemma_scale;
                }
            }
        }
    }
    let want_output = logits_out.is_some() || greedy_token_out.is_some();
    if batch == 1 && want_output {
        gpu.upload_decode_x_async(st.d_x, &st.host_x[..cfg.dim])?;
    } else {
        gpu.upload_f32(st.d_x, &st.host_x[..batch * cfg.dim])?;
    }
    if prof {
        gpu.sync_compute()?;
        t_emb = t_step.elapsed().as_secs_f64() * 1000.0;
    }

    // Fast path: 1-call CUDA Graph replay for single-token Tier-0 VRAM decode!
    // Eliminates ~600-900 per-token WSL2 `/dev/dxg` `cuLaunchKernel` round-trips.
    let can_use_graph = batch == 1
        && !record_importance
        && gw.overflow.is_empty()
        && want_output
        && gpu.supports_cuda_graphs();
    let use_splitk_graph = kv_start_pos + 1 >= 512;
    let mut capturing_graph = false;

    if can_use_graph {
        gpu.graph_set_dev_pos(kv_start_pos, rope_start_pos)?;
        let cached_graph = if use_splitk_graph {
            st.decode_graph_splitk
        } else {
            st.decode_graph_short
        };
        if let Some(graph) = cached_graph {
            gpu.graph_launch(graph)?;
            if let Some(gtok) = greedy_token_out {
                *gtok = gpu.gpu_argmax_read()?;
            } else if let Some(logits) = logits_out {
                gpu.download_f32(st.d_logits, logits)?;
            }
            return Ok(());
        }
        let max_cols = cfg.dim.max(cfg.hidden_dim).max(q_dim).max(cfg.ssm_inner_size);
        gpu.graph_prepare_scratch(max_cols, cfg.n_heads, cfg.head_dim)?;
        if gpu.graph_begin_capture().is_ok() {
            capturing_graph = true;
        }
    }

    // If Tier-1 overflow streaming is active, kick off prefetch of overflow[0] right away
    // so PCIe DMA overlaps with Tier-0 layers!
    if !gw.overflow.is_empty() {
        gpu.stream_prefetch_slot(0, gw.pingpong_slots[0], gw.overflow[0].pinned, gw.overflow[0].total_bytes)?;
    }

    // 2. Enqueue all transformer / DeltaNet layers asynchronously (ZERO CPU syncs, ZERO HashMap lookups!).
    let tier0_count = gw.tier0.len();
    let use_fused_decode = batch == 1 && cfg.dim.is_multiple_of(32);
    let use_fused_prefill = batch >= 4 && cfg.dim.is_multiple_of(256);
    let is_dp4a = |dt: DType, cols: usize| -> bool {
        (dt == DType::Q8_0 && cols.is_multiple_of(32))
            || (matches!(dt, DType::Q3K | DType::Q4K | DType::Q6K) && cols.is_multiple_of(256))
    };
    let is_mmq = |dt: DType, cols: usize| -> bool {
        matches!(dt, DType::Q3K | DType::Q4K | DType::Q6K | DType::Q8_0) && cols.is_multiple_of(256)
    };
    let mut pending_resid = false;
    for (l, (lw, glw)) in model.layers.iter().zip(gw.layers.iter()).enumerate() {
        let overflow_idx = l.checked_sub(tier0_count);
        let active_slot = if let Some(oidx) = overflow_idx {
            let slot = oidx & 1;
            let next_slot = 1 - slot;
            gpu.stream_wait_slot(slot)?;
            if oidx + 1 < gw.overflow.len() {
                let next_blob = &gw.overflow[oidx + 1];
                gpu.stream_prefetch_slot(
                    next_slot,
                    gw.pingpong_slots[next_slot],
                    next_blob.pinned,
                    next_blob.total_bytes,
                )?;
            }
            Some((slot, gw.pingpong_slots[slot], &gw.overflow[oidx]))
        } else {
            None
        };

        // Resolve unified OwnedTensor handles for either Tier-0 (static VRAM) or Tier-1 (ping-pong slot)
        let from_meta = |slot_buf: DeviceBuf, m: TensorSlotMeta| OwnedTensor {
            buf: slot_buf.offset_bytes(m.offset),
            dtype: m.dtype,
            rows: m.rows,
            cols: m.cols,
        };

        let (attn_all_dp4a, attn_all_mmq) = if let Some((_, _, blob)) = active_slot {
            match blob.mixer {
                PackedMixerMeta::Attention { wq, wk, wv, .. } => (
                    is_dp4a(wq.dtype, wq.cols) && is_dp4a(wk.dtype, wk.cols) && is_dp4a(wv.dtype, wv.cols),
                    is_mmq(wq.dtype, wq.cols) && is_mmq(wk.dtype, wk.cols) && is_mmq(wv.dtype, wv.cols),
                ),
                PackedMixerMeta::DeltaNet { projs, .. } => match projs {
                    PackedDeltaNetProjs::Fused { qkv_gate, beta_alpha } => (
                        is_dp4a(qkv_gate.dtype, qkv_gate.cols) && is_dp4a(beta_alpha.dtype, beta_alpha.cols),
                        is_mmq(qkv_gate.dtype, qkv_gate.cols) && is_mmq(beta_alpha.dtype, beta_alpha.cols),
                    ),
                    PackedDeltaNetProjs::Split { qkv, gate, beta, alpha } => (
                        is_dp4a(qkv.dtype, qkv.cols)
                            && is_dp4a(gate.dtype, gate.cols)
                            && is_dp4a(beta.dtype, beta.cols)
                            && is_dp4a(alpha.dtype, alpha.cols),
                        is_mmq(qkv.dtype, qkv.cols)
                            && is_mmq(gate.dtype, gate.cols)
                            && is_mmq(beta.dtype, beta.cols)
                            && is_mmq(alpha.dtype, alpha.cols),
                    ),
                },
            }
        } else {
            match gw.tier0[l].mixer {
                Tier0MixerWeights::Attention { wq, wk, wv, .. } => (
                    is_dp4a(wq.dtype, wq.cols) && is_dp4a(wk.dtype, wk.cols) && is_dp4a(wv.dtype, wv.cols),
                    is_mmq(wq.dtype, wq.cols) && is_mmq(wk.dtype, wk.cols) && is_mmq(wv.dtype, wv.cols),
                ),
                Tier0MixerWeights::DeltaNet { projs, .. } => match projs {
                    Tier0DeltaNetProjs::Fused { qkv_gate, beta_alpha } => (
                        is_dp4a(qkv_gate.dtype, qkv_gate.cols) && is_dp4a(beta_alpha.dtype, beta_alpha.cols),
                        is_mmq(qkv_gate.dtype, qkv_gate.cols) && is_mmq(beta_alpha.dtype, beta_alpha.cols),
                    ),
                    Tier0DeltaNetProjs::Split { qkv, gate, beta, alpha } => (
                        is_dp4a(qkv.dtype, qkv.cols)
                            && is_dp4a(gate.dtype, gate.cols)
                            && is_dp4a(beta.dtype, beta.cols)
                            && is_dp4a(alpha.dtype, alpha.cols),
                        is_mmq(qkv.dtype, qkv.cols)
                            && is_mmq(gate.dtype, gate.cols)
                            && is_mmq(beta.dtype, beta.cols)
                            && is_mmq(alpha.dtype, alpha.cols),
                    ),
                },
            }
        };

        let ts0 = if prof { Some(Instant::now()) } else { None };
        if (use_fused_decode
            && gpu.gpu_add_rmsnorm_q8_1(
                st.d_x,
                pending_resid.then_some(st.d_xb2),
                glw.attn_norm,
                st.d_xb,
                cfg.dim,
                cfg.rms_eps,
                !attn_all_dp4a,
            )?)
            || (use_fused_prefill
                && gpu.gpu_add_rmsnorm_q8_k(
                    st.d_x,
                    pending_resid.then_some(st.d_xb2),
                    glw.attn_norm,
                    st.d_xb,
                    batch,
                    cfg.dim,
                    cfg.rms_eps,
                    !attn_all_mmq,
                )?)
        {
            pending_resid = false;
        } else {
            if pending_resid {
                gpu.gpu_add_inplace(st.d_x, st.d_xb2, batch * cfg.dim)?;
                pending_resid = false;
            }
            gpu.gpu_rmsnorm(st.d_x, glw.attn_norm, st.d_xb, batch, cfg.dim, cfg.rms_eps)?;
        }
        if let Some(t0) = ts0 {
            gpu.sync_compute()?;
            t_norm += t0.elapsed().as_secs_f64() * 1000.0;
        }

        match (&lw.mixer, &glw.mixer) {
            (LayerMixer::Attention(att), GpuLayerMixer::Attention(gatt)) => {
                let (wq, wk, wv, wo) = if let Some((_, slot_buf, blob)) = active_slot {
                    let PackedMixerMeta::Attention { wq, wk, wv, wo } = blob.mixer else {
                        return Err(NkError::Backend("packed mixer mismatch".into()));
                    };
                    (
                        from_meta(slot_buf, wq),
                        from_meta(slot_buf, wk),
                        from_meta(slot_buf, wv),
                        from_meta(slot_buf, wo),
                    )
                } else {
                    let Tier0MixerWeights::Attention { wq, wk, wv, wo } = gw.tier0[l].mixer else {
                        return Err(NkError::Backend("tier0 mixer mismatch".into()));
                    };
                    (wq, wk, wv, wo)
                };

                let tp0 = if prof { Some(Instant::now()) } else { None };
                if att.gated_q {
                    gpu.gpu_matvec_raw(wq.buf, wq.dtype, wq.rows, wq.cols, st.d_xb, st.d_q_raw, batch)?;
                    gpu.gpu_split_gated_q(st.d_q_raw, st.d_q, st.d_q_gate, batch, cfg.n_heads, cfg.head_dim)?;
                } else {
                    gpu.gpu_matvec_raw(wq.buf, wq.dtype, wq.rows, wq.cols, st.d_xb, st.d_q, batch)?;
                }
                if batch == 1 && wk.dtype == wv.dtype && wk.cols == wv.cols {
                    gpu.gpu_matvec_dual_raw(
                        wk.buf, wv.buf, wk.dtype, wk.rows, wv.rows, wk.cols,
                        st.d_xb, st.d_k, st.d_v, 1,
                    )?;
                } else {
                    gpu.gpu_matvec_raw(wk.buf, wk.dtype, wk.rows, wk.cols, st.d_xb, st.d_k, batch)?;
                    gpu.gpu_matvec_raw(wv.buf, wv.dtype, wv.rows, wv.cols, st.d_xb, st.d_v, batch)?;
                }
                if let Some(t0) = tp0 {
                    gpu.sync_compute()?;
                    t_attn_proj += t0.elapsed().as_secs_f64() * 1000.0;
                }

                let tc0 = if prof { Some(Instant::now()) } else { None };
                apply_attn_core(
                    gpu,
                    cfg,
                    att,
                    gatt,
                    st,
                    l,
                    kv_start_pos,
                    rope_start_pos,
                    record_importance,
                    batch,
                    q_dim,
                    kv_dim,
                )?;
                if let Some(t0) = tc0 {
                    gpu.sync_compute()?;
                    t_attn_core += t0.elapsed().as_secs_f64() * 1000.0;
                }

                let tp1 = if prof { Some(Instant::now()) } else { None };
                gpu.gpu_matvec_raw(wo.buf, wo.dtype, wo.rows, wo.cols, st.d_attn_out, st.d_xb2, batch)?;
                if let Some(t0) = tp1 {
                    gpu.sync_compute()?;
                    t_attn_proj += t0.elapsed().as_secs_f64() * 1000.0;
                }
            }
            (LayerMixer::DeltaNet(_), GpuLayerMixer::DeltaNet(gdn)) => {
                let (projs, w_out) = if let Some((_, slot_buf, blob)) = active_slot {
                    let PackedMixerMeta::DeltaNet { projs, ssm_out } = blob.mixer else {
                        return Err(NkError::Backend("packed mixer mismatch".into()));
                    };
                    let tp = match projs {
                        PackedDeltaNetProjs::Fused { qkv_gate, beta_alpha } => Tier0DeltaNetProjs::Fused {
                            qkv_gate: from_meta(slot_buf, qkv_gate),
                            beta_alpha: from_meta(slot_buf, beta_alpha),
                        },
                        PackedDeltaNetProjs::Split { qkv, gate, beta, alpha } => Tier0DeltaNetProjs::Split {
                            qkv: from_meta(slot_buf, qkv),
                            gate: from_meta(slot_buf, gate),
                            beta: from_meta(slot_buf, beta),
                            alpha: from_meta(slot_buf, alpha),
                        },
                    };
                    (tp, from_meta(slot_buf, ssm_out))
                } else {
                    let Tier0MixerWeights::DeltaNet { projs, ssm_out } = gw.tier0[l].mixer else {
                        return Err(NkError::Backend("tier0 mixer mismatch".into()));
                    };
                    (projs, ssm_out)
                };

                match projs {
                    Tier0DeltaNetProjs::Fused { qkv_gate, beta_alpha } => {
                        gpu.gpu_matvec_raw(qkv_gate.buf, qkv_gate.dtype, qkv_gate.rows, qkv_gate.cols, st.d_xb, st.d_ssm_qkv_gate, batch)?;
                        gpu.gpu_matvec_raw(beta_alpha.buf, beta_alpha.dtype, beta_alpha.rows, beta_alpha.cols, st.d_xb, st.d_ssm_ba, batch)?;
                        run_deltanet_core(
                            gpu,
                            cfg,
                            gdn,
                            st,
                            l,
                            batch,
                            st.d_ssm_qkv_gate,
                            st.d_ssm_qkv_gate.offset_f32(ssm_qkv_dim),
                            st.d_ssm_ba,
                            st.d_ssm_ba.offset_f32(cfg.ssm_time_step_rank),
                            ssm_qkv_dim,
                            ssm_qkv_gate_dim,
                            ssm_qkv_gate_dim,
                            cfg.ssm_time_step_rank * 2,
                            is_mmq(w_out.dtype, w_out.cols),
                        )?;
                    }
                    Tier0DeltaNetProjs::Split { qkv, gate, beta, alpha } => {
                        let d_qkv = st.d_ssm_qkv_gate;
                        let d_z = st.d_ssm_qkv_gate.offset_f32(batch * ssm_qkv_dim);
                        let d_beta = st.d_ssm_ba;
                        let d_alpha = st.d_ssm_ba.offset_f32(batch * cfg.ssm_time_step_rank);
                        let td0 = if prof { Some(Instant::now()) } else { None };
                        if batch == 1 && qkv.dtype == gate.dtype && qkv.cols == gate.cols {
                            gpu.gpu_matvec_dual_raw(
                                qkv.buf, gate.buf, qkv.dtype, qkv.rows, gate.rows, qkv.cols,
                                st.d_xb, d_qkv, d_z, 1,
                            )?;
                        } else {
                            gpu.gpu_matvec_raw(qkv.buf, qkv.dtype, qkv.rows, qkv.cols, st.d_xb, d_qkv, batch)?;
                            gpu.gpu_matvec_raw(gate.buf, gate.dtype, gate.rows, gate.cols, st.d_xb, d_z, batch)?;
                        }
                        if batch == 1 && beta.dtype == alpha.dtype && beta.rows == alpha.rows && beta.cols == alpha.cols {
                            gpu.gpu_matvec_dual_raw(
                                beta.buf, alpha.buf, beta.dtype, beta.rows, alpha.rows, beta.cols,
                                st.d_xb, d_beta, d_alpha, 1,
                            )?;
                        } else {
                            gpu.gpu_matvec_raw(beta.buf, beta.dtype, beta.rows, beta.cols, st.d_xb, d_beta, batch)?;
                            gpu.gpu_matvec_raw(alpha.buf, alpha.dtype, alpha.rows, alpha.cols, st.d_xb, d_alpha, batch)?;
                        }
                        if let Some(t0) = td0 {
                            gpu.sync_compute()?;
                            t_dn_proj += t0.elapsed().as_secs_f64() * 1000.0;
                        }
                        let tdc0 = if prof { Some(Instant::now()) } else { None };
                        run_deltanet_core(
                            gpu,
                            cfg,
                            gdn,
                            st,
                            l,
                            batch,
                            d_qkv,
                            d_z,
                            d_beta,
                            d_alpha,
                            ssm_qkv_dim,
                            ssm_qkv_dim,
                            cfg.ssm_inner_size,
                            cfg.ssm_time_step_rank,
                            is_mmq(w_out.dtype, w_out.cols),
                        )?;
                        if let Some(t0) = tdc0 {
                            gpu.sync_compute()?;
                            t_dn_core += t0.elapsed().as_secs_f64() * 1000.0;
                        }
                    }
                }
                let td1 = if prof { Some(Instant::now()) } else { None };
                gpu.gpu_matvec_raw(w_out.buf, w_out.dtype, w_out.rows, w_out.cols, st.d_ssm_out, st.d_xb2, batch)?;
                if let Some(t0) = td1 {
                    gpu.sync_compute()?;
                    t_dn_proj += t0.elapsed().as_secs_f64() * 1000.0;
                }
            }
            _ => return Err(NkError::Backend("layer mixer mismatch".into())),
        }

        let (wg, wu, wd) = if let Some((_, slot_buf, blob)) = active_slot {
            (
                from_meta(slot_buf, blob.w_gate),
                from_meta(slot_buf, blob.w_up),
                from_meta(slot_buf, blob.w_down),
            )
        } else {
            let t0 = &gw.tier0[l];
            (t0.w_gate, t0.w_up, t0.w_down)
        };
        let ffn_all_dp4a = is_dp4a(wg.dtype, wg.cols) && is_dp4a(wu.dtype, wu.cols);
        let ffn_all_mmq = is_mmq(wg.dtype, wg.cols) && is_mmq(wu.dtype, wu.cols);
        let tn1 = if prof { Some(Instant::now()) } else { None };
        // Fused Residual-Add + FFN RMSNorm + BlockQ8_1 (decode) or BlockQ8_K (prefill) Quantization (3 kernels -> 1!)
        if !(use_fused_decode
            && gpu.gpu_add_rmsnorm_q8_1(
                st.d_x,
                Some(st.d_xb2),
                glw.ffn_norm,
                st.d_xb,
                cfg.dim,
                cfg.rms_eps,
                !ffn_all_dp4a,
            )?)
            && !(use_fused_prefill
                && gpu.gpu_add_rmsnorm_q8_k(
                    st.d_x,
                    Some(st.d_xb2),
                    glw.ffn_norm,
                    st.d_xb,
                    batch,
                    cfg.dim,
                    cfg.rms_eps,
                    !ffn_all_mmq,
                )?)
        {
            gpu.gpu_add_inplace(st.d_x, st.d_xb2, batch * cfg.dim)?;
            gpu.gpu_rmsnorm(st.d_x, glw.ffn_norm, st.d_xb, batch, cfg.dim, cfg.rms_eps)?;
        }
        if let Some(t0) = tn1 {
            gpu.sync_compute()?;
            t_norm += t0.elapsed().as_secs_f64() * 1000.0;
        }
        let tf0 = if prof { Some(Instant::now()) } else { None };
        if batch == 1 && wg.dtype == wu.dtype && wg.cols == wu.cols {
            gpu.gpu_matvec_dual_raw(
                wg.buf, wu.buf, wg.dtype, wg.rows, wu.rows, wg.cols,
                st.d_xb, st.d_ffn_gate, st.d_ffn_up, 1,
            )?;
        } else {
            gpu.gpu_matvec_raw(wg.buf, wg.dtype, wg.rows, wg.cols, st.d_xb, st.d_ffn_gate, batch)?;
            gpu.gpu_matvec_raw(wu.buf, wu.dtype, wu.rows, wu.cols, st.d_xb, st.d_ffn_up, batch)?;
        }
        if let Some(t0) = tf0 {
            gpu.sync_compute()?;
            t_ffn_gu += t0.elapsed().as_secs_f64() * 1000.0;
        }
        let tf1 = if prof { Some(Instant::now()) } else { None };
        let can_fuse_silu_q8 = use_fused_decode
            && cfg.arch != ModelArch::Gemma
            && cfg.hidden_dim.is_multiple_of(256)
            && matches!(wd.dtype, DType::Q3K | DType::Q4K | DType::Q6K | DType::Q8_0);
        let can_fuse_silu_q8k = batch >= 4
            && cfg.arch != ModelArch::Gemma
            && cfg.hidden_dim.is_multiple_of(256)
            && matches!(wd.dtype, DType::Q3K | DType::Q4K | DType::Q6K | DType::Q8_0);
        if !(can_fuse_silu_q8 && gpu.gpu_silu_mul_q8_1(st.d_ffn_gate, st.d_ffn_up, cfg.hidden_dim)?)
            && !(can_fuse_silu_q8k
                && gpu.gpu_silu_mul_q8_k(st.d_ffn_gate, st.d_ffn_up, batch, cfg.hidden_dim)?)
        {
            if cfg.arch == ModelArch::Gemma {
                gpu.gpu_gelu_mul(st.d_ffn_gate, st.d_ffn_up, batch * cfg.hidden_dim)?;
            } else {
                gpu.gpu_silu_mul(st.d_ffn_gate, st.d_ffn_up, batch * cfg.hidden_dim)?;
            }
        }
        if let Some(t0) = tf1 {
            gpu.sync_compute()?;
            t_ffn_act += t0.elapsed().as_secs_f64() * 1000.0;
        }
        let tf2 = if prof { Some(Instant::now()) } else { None };
        gpu.gpu_matvec_raw(wd.buf, wd.dtype, wd.rows, wd.cols, st.d_ffn_gate, st.d_xb2, batch)?;
        if let Some(t0) = tf2 {
            gpu.sync_compute()?;
            t_ffn_down += t0.elapsed().as_secs_f64() * 1000.0;
        }
        if let Some((slot, _, _)) = active_slot {
            gpu.stream_release_slot(slot)?;
        }
        if use_fused_decode || use_fused_prefill {
            pending_resid = true;
        } else {
            gpu.gpu_add_inplace(st.d_x, st.d_xb2, batch * cfg.dim)?;
        }
    }

    // 3. Final RMSNorm + output logits projection + GPU argmax / DtoH sync.
    if want_output {
        let tlm0 = if prof { Some(Instant::now()) } else { None };
        let ow = gw.out_weight;
        let all_batch_logits = logits_out
            .as_ref()
            .is_some_and(|l| l.len() == batch * cfg.vocab_size && batch > 1);
        if all_batch_logits {
            if pending_resid {
                gpu.gpu_add_inplace(st.d_x, st.d_xb2, batch * cfg.dim)?;
            }
            gpu.gpu_rmsnorm(st.d_x, gw.output_norm, st.d_xb, batch, cfg.dim, cfg.rms_eps)?;
            if let Some(logits) = logits_out {
                for t in 0..batch {
                    let xb_t = st.d_xb.offset_f32(t * cfg.dim);
                    gpu.gpu_matvec_raw(ow.buf, ow.dtype, ow.rows, ow.cols, xb_t, st.d_logits, 1)?;
                    gpu.download_f32(
                        st.d_logits,
                        &mut logits[t * cfg.vocab_size..(t + 1) * cfg.vocab_size],
                    )?;
                }
            }
        } else {
            let last_x = st.d_x.offset_f32((batch - 1) * cfg.dim);
            let last_resid = st.d_xb2.offset_f32((batch - 1) * cfg.dim);
            if !(cfg.dim.is_multiple_of(32)
                && gpu.gpu_add_rmsnorm_q8_1(
                    last_x,
                    pending_resid.then_some(last_resid),
                    gw.output_norm,
                    st.d_xb,
                    cfg.dim,
                    cfg.rms_eps,
                    !is_dp4a(ow.dtype, ow.cols),
                )?)
            {
                if pending_resid {
                    gpu.gpu_add_inplace(st.d_x, st.d_xb2, batch * cfg.dim)?;
                }
                gpu.gpu_rmsnorm(last_x, gw.output_norm, st.d_xb, 1, cfg.dim, cfg.rms_eps)?;
            }
            gpu.gpu_matvec_raw(ow.buf, ow.dtype, ow.rows, ow.cols, st.d_xb, st.d_logits, 1)?;
            let has_gpu_argmax = gpu.gpu_argmax_record(st.d_logits, cfg.vocab_size)?;
            if capturing_graph {
                let graph = gpu.graph_end_capture()?;
                if use_splitk_graph {
                    st.decode_graph_splitk = Some(graph);
                } else {
                    st.decode_graph_short = Some(graph);
                }
                gpu.graph_launch(graph)?;
            }
            if let Some(gtok) = greedy_token_out {
                if has_gpu_argmax {
                    *gtok = gpu.gpu_argmax_read()?;
                } else {
                    let mut tmp = vec![0.0f32; cfg.vocab_size];
                    gpu.download_f32(st.d_logits, &mut tmp)?;
                    *gtok = tmp
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map(|(i, _)| i as u32)
                        .unwrap_or(0);
                }
            } else if let Some(logits) = logits_out {
                gpu.download_f32(st.d_logits, logits)?;
            }
        }
        if let Some(t0) = tlm0 {
            t_lm = t0.elapsed().as_secs_f64() * 1000.0;
        }
    } else if pending_resid {
        gpu.gpu_add_inplace(st.d_x, st.d_xb2, batch * cfg.dim)?;
    }
    if prof {
        gpu.sync_compute()?;
        let tot = t_step.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[NULKAST_PROFILE batch={batch} pos={kv_start_pos}] total={tot:.1}ms | emb={t_emb:.1} norm={t_norm:.1} attn_p={t_attn_proj:.1} attn_c={t_attn_core:.1} dn_p={t_dn_proj:.1} dn_c={t_dn_core:.1} ffn_gu={t_ffn_gu:.1} ffn_act={t_ffn_act:.1} ffn_dn={t_ffn_down:.1} lm={t_lm:.1}"
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_attn_core(
    gpu: &dyn GpuBackend,
    cfg: &crate::ModelConfig,
    att: &crate::StandardAttnWeights,
    gatt: &GpuAttnNorms,
    st: &GpuSessionState,
    l: usize,
    kv_start_pos: usize,
    rope_start_pos: usize,
    record_importance: bool,
    batch: usize,
    q_dim: usize,
    kv_dim: usize,
) -> Result<()> {
    if let Some(qb) = gatt.q_bias {
        gpu.gpu_add_bias(st.d_q, qb, batch, q_dim)?;
    }
    if let Some(kb) = gatt.k_bias {
        gpu.gpu_add_bias(st.d_k, kb, batch, kv_dim)?;
    }
    if let Some(vb) = gatt.v_bias {
        gpu.gpu_add_bias(st.d_v, vb, batch, kv_dim)?;
    }
    if let Some(qn) = gatt.q_norm {
        gpu.gpu_qk_norm(st.d_q, qn, batch * cfg.n_heads, cfg.head_dim, cfg.rms_eps)?;
    }
    if let Some(kn) = gatt.k_norm {
        gpu.gpu_qk_norm(st.d_k, kn, batch * cfg.n_kv_heads, cfg.head_dim, cfg.rms_eps)?;
    }

    if !gpu.gpu_rope_qk(
        st.d_q,
        st.d_k,
        batch,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.rope_params(cfg.n_heads, rope_start_pos, true),
    )? {
        gpu.gpu_rope(st.d_q, batch, cfg.rope_params(cfg.n_heads, rope_start_pos, true))?;
        gpu.gpu_rope(st.d_k, batch, cfg.rope_params(cfg.n_kv_heads, rope_start_pos, false))?;
    }

    let kv_layer = st.kv[l]
        .as_ref()
        .ok_or_else(|| NkError::Backend("missing GPU Q8_0 KV layer".into()))?;
    let attn_params = GpuAttnParams {
        n_heads: cfg.n_heads,
        n_kv_heads: cfg.n_kv_heads,
        head_dim: cfg.head_dim,
        start_pos: kv_start_pos,
        batch,
    };
    gpu.gpu_attn_gqa_q8(
        st.d_q,
        st.d_k,
        st.d_v,
        kv_layer.k_q8,
        kv_layer.k_scale,
        kv_layer.v_q8,
        kv_layer.v_scale,
        att.gated_q.then_some(st.d_q_gate),
        st.d_attn_out,
        attn_params,
    )?;
    if record_importance
        && let Some(imp_buf) = st.kv_imp[l]
    {
        gpu.gpu_kv_score_q8(st.d_q, kv_layer.k_q8, kv_layer.k_scale, imp_buf, attn_params)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_deltanet_core(
    gpu: &dyn GpuBackend,
    cfg: &crate::ModelConfig,
    gdn: &GpuDeltaNetNorms,
    st: &GpuSessionState,
    l: usize,
    batch: usize,
    d_qkv: DeviceBuf,
    d_z: DeviceBuf,
    d_beta: DeviceBuf,
    d_alpha: DeviceBuf,
    ssm_qkv_dim: usize,
    qkv_stride: usize,
    z_stride: usize,
    ba_stride: usize,
    skip_out_f32: bool,
) -> Result<()> {
    let ssm_st = st.ssm[l]
        .as_ref()
        .ok_or_else(|| NkError::Backend("missing GPU DeltaNet state".into()))?;
    gpu.gpu_deltanet_step(
        d_qkv,
        d_z,
        d_beta,
        d_alpha,
        gdn.conv1d,
        gdn.ssm_a,
        gdn.ssm_dt_bias,
        gdn.ssm_norm,
        ssm_st.conv_hist,
        st.d_ssm_conv,
        ssm_st.state,
        st.d_ssm_out,
        GpuDeltaNetParams {
            qkv_dim: ssm_qkv_dim,
            qkv_stride,
            z_stride,
            ba_stride,
            conv_k: cfg.ssm_conv_kernel,
            n_k_heads: cfg.ssm_group_count,
            n_v_heads: cfg.ssm_time_step_rank,
            d_state: cfg.ssm_state_size,
            batch,
            eps: cfg.rms_eps,
            skip_out_f32,
            sigmoid_gate: false,
        },
    )
}
