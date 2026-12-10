//! Modular Transformer & Hybrid SSM runtime (Llama, Qwen2, Qwen3, Qwen3.5 Gated DeltaNet, Mistral, Gemma, Phi3),
//! KV/SSM State Cache, and Sampler. Zero heap allocations inside `forward_token()` via `ScratchArena`.

mod gpu_runtime;
pub mod grammar;
mod qwen4_runtime;
pub mod speculative;
pub mod vision;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use nk_backend::{ComputeBackend, RopeParams};
use nk_core::quant::dequantize_row;
use nk_core::{NkError, Result, ScratchArena};
use nk_gguf::{GgufFile, MetadataValue, TensorHandle};
pub use nk_tokenizer::{ChatDialect, ChatTurn, Tokenizer, ToolCall, extract_tool_calls};
pub use gpu_runtime::GpuTierStats;
pub use speculative::{SpeculativeStats, generate_speculative};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArch {
    Llama,
    Qwen2,
    Qwen3,
    Qwen35,
    Qwen4Exp,
    Gemma,
    Phi3,
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub arch: ModelArch,
    pub arch_name: String,
    pub name: String,
    pub n_layers: usize,
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rot_dim: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub native_max_seq_len: usize,
    pub recommended_max_seq_len: usize,
    pub n_attn_layers: usize,
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    pub neox_rope: bool,
    pub rope_yarn_factor: f32,
    pub rope_yarn_orig_ctx: usize,
    pub rope_yarn_beta_fast: f32,
    pub rope_yarn_beta_slow: f32,
    pub attn_temp_scale: f32,
    pub tie_embeddings: bool,
    // Hybrid SSM / Gated DeltaNet parameters (Qwen3.5)
    pub ssm_conv_kernel: usize,
    pub ssm_state_size: usize,
    pub ssm_group_count: usize,
    pub ssm_time_step_rank: usize,
    pub ssm_inner_size: usize,
}

impl ModelConfig {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let arch_name = gguf
            .get_str("general.architecture")
            .unwrap_or("llama")
            .to_owned();
        let arch = match arch_name.as_str() {
            "llama" | "mistral" | "mistral3" | "ministral3" => ModelArch::Llama,
            "qwen2" | "qwen2moe" => ModelArch::Qwen2,
            "qwen3" => ModelArch::Qwen3,
            "qwen35" => ModelArch::Qwen35,
            "qwen4exp" => ModelArch::Qwen4Exp,
            "gemma" | "gemma2" => ModelArch::Gemma,
            "phi3" => ModelArch::Phi3,
            other => return Err(NkError::UnsupportedArch(other.to_owned())),
        };
        let get_u = |suffix: &str| -> Result<usize> {
            let key = format!("{arch_name}.{suffix}");
            gguf.get_u32(&key)
                .map(|v| v as usize)
                .ok_or(NkError::Missing(key))
        };
        let total_blocks = get_u("block_count")?;
        let nextn_layers = gguf
            .get_u32(&format!("{arch_name}.nextn_predict_layers"))
            .map(|v| v as usize)
            .unwrap_or(0);
        // Skip trailing MTP next-token-prediction blocks if their weights aren't standard layers
        let mut n_layers = total_blocks.saturating_sub(nextn_layers).max(1);
        while n_layers > 1
            && !gguf.has_tensor(&format!("blk.{}.attn_norm.weight", n_layers - 1))
            && !gguf.has_tensor(&format!("blk.{}.hc_attn_norm.weight", n_layers - 1))
        {
            n_layers -= 1;
        }

        let dim = get_u("embedding_length")?;
        let hidden_dim = get_u("feed_forward_length").unwrap_or_else(|_| {
            gguf.get_u32(&format!("{arch_name}.expert_feed_forward_length"))
                .map(|v| v as usize)
                .unwrap_or(dim * 4)
        });
        let n_heads = get_u("attention.head_count")?;
        let n_kv_heads = gguf
            .get_u32(&format!("{arch_name}.attention.head_count_kv"))
            .map(|v| v as usize)
            .unwrap_or(n_heads);
        let head_dim = gguf
            .get_u32(&format!("{arch_name}.attention.key_length"))
            .map(|v| v as usize)
            .unwrap_or(dim / n_heads);
        let rot_dim = gguf
            .get_u32(&format!("{arch_name}.rope.dimension_count"))
            .map(|v| v as usize)
            .unwrap_or(head_dim);
        let native_max_seq_len = gguf
            .get_u32(&format!("{arch_name}.context_length"))
            .map(|v| v as usize)
            .unwrap_or(4096);
        let n_attn_layers = if matches!(arch, ModelArch::Qwen35 | ModelArch::Qwen4Exp) {
            let mut cnt = 0usize;
            for l in 0..n_layers {
                if gguf.tensors.contains_key(&format!("blk.{l}.attn_q.weight")) {
                    cnt += 1;
                }
            }
            if cnt > 0 { cnt } else { n_layers }
        } else {
            n_layers
        };
        let ctx_cap = std::env::var("NULKAST_MAX_CTX")
            .ok()
            .filter(|v| !v.eq_ignore_ascii_case("auto"))
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n >= 512)
            .unwrap_or(16_384);
        let max_seq_len = native_max_seq_len.min(ctx_cap);
        let recommended_max_seq_len = max_seq_len;
        let rms_eps = gguf
            .get_f32(&format!("{arch_name}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-5);
        let rope_freq_base = gguf
            .get_f32(&format!("{arch_name}.rope.freq_base"))
            .unwrap_or(10000.0);
        let rope_scaling_type = gguf
            .get_str(&format!("{arch_name}.rope.scaling.type"))
            .unwrap_or("none");
        let rope_yarn_factor = if rope_scaling_type == "yarn" {
            gguf.get_f32(&format!("{arch_name}.rope.scaling.factor"))
                .unwrap_or(1.0)
        } else {
            1.0
        };
        let rope_yarn_orig_ctx = gguf
            .get_u32(&format!("{arch_name}.rope.scaling.original_context_length"))
            .map(|v| v as usize)
            .unwrap_or(0);
        let rope_yarn_beta_fast = gguf
            .get_f32(&format!("{arch_name}.rope.scaling.yarn_beta_fast"))
            .unwrap_or(32.0);
        let rope_yarn_beta_slow = gguf
            .get_f32(&format!("{arch_name}.rope.scaling.yarn_beta_slow"))
            .unwrap_or(1.0);
        let attn_temp_scale = gguf
            .get_f32(&format!("{arch_name}.attention.temperature_scale"))
            .unwrap_or(0.0);

        let embd = gguf.tensor("token_embd.weight")?;
        let vocab_size = embd.rows();
        let tie_embeddings = !gguf.has_tensor("output.weight");
        let neox_rope = matches!(
            arch,
            ModelArch::Qwen2
                | ModelArch::Qwen3
                | ModelArch::Qwen35
                | ModelArch::Qwen4Exp
                | ModelArch::Gemma
                | ModelArch::Phi3
        );
        let name = gguf.get_str("general.name").unwrap_or("unknown").to_owned();

        let ssm_conv_kernel = gguf
            .get_u32(&format!("{arch_name}.ssm.conv_kernel"))
            .map(|v| v as usize)
            .unwrap_or(4);
        let ssm_state_size = gguf
            .get_u32(&format!("{arch_name}.ssm.state_size"))
            .map(|v| v as usize)
            .unwrap_or(128);
        let ssm_group_count = gguf
            .get_u32(&format!("{arch_name}.ssm.group_count"))
            .map(|v| v as usize)
            .unwrap_or(16);
        let ssm_time_step_rank = gguf
            .get_u32(&format!("{arch_name}.ssm.time_step_rank"))
            .map(|v| v as usize)
            .unwrap_or(32);
        let ssm_inner_size = gguf
            .get_u32(&format!("{arch_name}.ssm.inner_size"))
            .map(|v| v as usize)
            .unwrap_or(ssm_time_step_rank * ssm_state_size);

        Ok(Self {
            arch,
            arch_name,
            name,
            n_layers,
            dim,
            hidden_dim,
            n_heads,
            n_kv_heads,
            head_dim,
            rot_dim,
            vocab_size,
            max_seq_len,
            native_max_seq_len,
            recommended_max_seq_len,
            n_attn_layers,
            rms_eps,
            rope_freq_base,
            neox_rope,
            rope_yarn_factor,
            rope_yarn_orig_ctx,
            rope_yarn_beta_fast,
            rope_yarn_beta_slow,
            attn_temp_scale,
            tie_embeddings,
            ssm_conv_kernel,
            ssm_state_size,
            ssm_group_count,
            ssm_time_step_rank,
            ssm_inner_size,
        })
    }

    #[inline]
    pub fn ssm_qkv_dim(&self) -> usize {
        self.ssm_group_count * self.ssm_state_size * 2 + self.ssm_inner_size
    }

    /// Exact `Q8_0` KV-cache bytes consumed per token across all full-attention layers.
    #[inline]
    pub fn kv_bytes_per_token(&self) -> usize {
        self.n_attn_layers
            .saturating_mul(self.n_kv_heads * self.head_dim * 2 + self.n_kv_heads * 8)
    }

    /// Recommend the largest safe context window tier (`4k`–`128k`) for the current hardware & model
    /// without pushing a 100%-GPU model into Hybrid mode, starving Hybrid Tier-0 VRAM layers,
    /// or triggering WDDM/CUDA OOM/faults on 8–12 GB GPUs (e.g., RTX 3000 / 4060 / 4070).
    pub fn recommend_context_len(
        &self,
        free_vram_bytes: Option<usize>,
        model_weight_bytes: usize,
    ) -> usize {
        let native = self.native_max_seq_len.max(512);
        let kv_bpt = self.kv_bytes_per_token().max(1);
        let is_wsl_dxg = std::path::Path::new("/dev/dxg").exists();
        let gib = 1024usize * 1024 * 1024;
        let (kv_budget, hw_cap) = match free_vram_bytes {
            Some(free_vram) => {
                // Match gpu_runtime.rs: reserve 2 GiB on WSL2/WDDM or <= 12 GiB GPUs, 1 GiB otherwise.
                let reserve = if is_wsl_dxg || free_vram <= 13 * gib { 2 * gib } else { gib };
                let is_full_gpu = model_weight_bytes.saturating_add(reserve) < free_vram;
                if is_full_gpu {
                    let headroom = free_vram - model_weight_bytes - reserve;
                    let budget = ((headroom * 3) / 4).min(4 * gib);
                    let cap = if free_vram <= 9 * gib { 32_768 } else { 131_072 };
                    (budget, cap)
                } else {
                    // Hybrid GPU+RAM: keep KV compact (~10% of VRAM) and cap safely on 8-12 GiB GPUs
                    let budget = (free_vram / 10).min(1536 * 1024 * 1024);
                    let cap = if free_vram <= 9 * gib {
                        16_384
                    } else if free_vram <= 13 * gib {
                        32_768
                    } else {
                        65_536
                    };
                    (budget, cap)
                }
            }
            None => {
                // CPU-only: cap KV at 1 GiB and <= 32k to keep CPU prefill responsive
                (gib, 32_768)
            }
        };
        let tiers: [usize; 6] = [4_096, 8_192, 16_384, 32_768, 65_536, 131_072];
        let mut best = native.min(4_096);
        for &t in &tiers {
            if t > native || t > hw_cap {
                break;
            }
            if t.saturating_mul(kv_bpt) <= kv_budget {
                best = t;
            }
        }
        best.max(native.min(512))
    }

    #[inline]
    pub fn rope_params(&self, n_heads: usize, pos: usize, is_query: bool) -> RopeParams {
        RopeParams {
            n_heads,
            head_dim: self.head_dim,
            rot_dim: self.rot_dim,
            pos,
            freq_base: self.rope_freq_base,
            neox: self.neox_rope,
            yarn_factor: self.rope_yarn_factor,
            yarn_orig_ctx: self.rope_yarn_orig_ctx,
            yarn_beta_fast: self.rope_yarn_beta_fast,
            yarn_beta_slow: self.rope_yarn_beta_slow,
            attn_temp_scale: if is_query { self.attn_temp_scale } else { 0.0 },
        }
    }
}

/// Lightweight (<1ms, zero weight load) context window & KV-cache estimate for a GGUF file.
#[derive(Debug, Clone, Copy)]
pub struct ContextPeekInfo {
    pub active_max_seq: usize,
    pub native_max_seq: usize,
    pub recommended_max_seq: usize,
    pub kv_bytes_per_tok: usize,
}

/// Inspect a GGUF file's metadata to compute its recommended and effective context window
/// without allocating or uploading model weights.
pub fn peek_context_info<P: AsRef<std::path::Path>>(
    path: P,
    backend: &dyn ComputeBackend,
    max_ctx_override: Option<usize>,
) -> Result<ContextPeekInfo> {
    let gguf = GgufFile::open(path)?;
    let cfg = ModelConfig::from_gguf(&gguf)?;
    // When peeking an unloaded model while *another* model is occupying VRAM, `free` is artificially
    // tiny because the previous model will be dropped before the new one loads. Use the larger of
    // live `free` and `total - 1.5 GiB` (typical idle VRAM) so recommendations stay accurate!
    let effective_vram = backend.as_gpu().and_then(|g| g.vram_info().ok()).map(|(free, total)| {
        let idle_est = total.saturating_sub(1536usize * 1024 * 1024);
        free.max(idle_est)
    });
    let weight_bytes: usize = gguf.tensors.values().map(|t| t.byte_len).sum();
    let rec = cfg.recommend_context_len(effective_vram, weight_bytes);
    let eff = max_ctx_override
        .unwrap_or(rec)
        .clamp(cfg.native_max_seq_len.min(512), cfg.native_max_seq_len);
    Ok(ContextPeekInfo {
        active_max_seq: eff,
        native_max_seq: cfg.native_max_seq_len,
        recommended_max_seq: rec,
        kv_bytes_per_tok: cfg.kv_bytes_per_token(),
    })
}

#[derive(Debug)]
pub(crate) struct StandardAttnWeights {
    pub(crate) wq: TensorHandle,
    pub(crate) wk: TensorHandle,
    pub(crate) wv: TensorHandle,
    pub(crate) wo: TensorHandle,
    pub(crate) q_bias: Option<Vec<f32>>,
    pub(crate) k_bias: Option<Vec<f32>>,
    pub(crate) v_bias: Option<Vec<f32>>,
    pub(crate) q_norm: Option<Vec<f32>>,
    pub(crate) k_norm: Option<Vec<f32>>,
    /// True when `wq` outputs `2 * n_heads * head_dim` (interleaved Q + output gate, as in Qwen3.5).
    pub(crate) gated_q: bool,
}

#[derive(Debug)]
pub(crate) enum DeltaNetProjs {
    /// Legacy fused GGUF layout (`attn_qkv_gate.weight` + `ssm_beta_alpha.weight`).
    Fused {
        qkv_gate: TensorHandle,   // [dim, qkv_dim + inner_size]
        beta_alpha: TensorHandle, // [dim, 2 * n_v_heads]
    },
    /// Upstream llama.cpp / Unsloth Qwen3.5 split layout (`attn_qkv` + `attn_gate`, `ssm_beta` + `ssm_alpha`).
    Split {
        qkv: TensorHandle,   // [dim, qkv_dim]
        gate: TensorHandle,  // [dim, inner_size]
        beta: TensorHandle,  // [dim, n_v_heads]
        alpha: TensorHandle, // [dim, n_v_heads]
    },
}

#[derive(Debug)]
pub(crate) struct DeltaNetWeights {
    pub(crate) projs: DeltaNetProjs,
    pub(crate) conv1d: Vec<f32>,         // [qkv_dim * conv_kernel]
    pub(crate) ssm_a: Vec<f32>,          // [n_v_heads] (already negative -exp(A_log))
    pub(crate) ssm_dt_bias: Vec<f32>,    // [n_v_heads]
    pub(crate) ssm_norm: Vec<f32>,       // [state_size]
    pub(crate) ssm_out: TensorHandle,    // [inner_size, dim]
}

#[derive(Debug)]
pub(crate) enum LayerMixer {
    Attention(StandardAttnWeights),
    DeltaNet(DeltaNetWeights),
}

/// Pre-decoded 1D norm & bias vectors + pre-resolved O(1) tensor handles.
#[derive(Debug)]
pub(crate) struct LayerWeights {
    pub(crate) attn_norm: Vec<f32>,
    pub(crate) ffn_norm: Vec<f32>,
    pub(crate) mixer: LayerMixer,
    pub(crate) w_gate: TensorHandle,
    pub(crate) w_up: TensorHandle,
    pub(crate) w_down: TensorHandle,
}

#[derive(Debug, Clone)]
struct DeltaNetState {
    /// Rolling causal conv history of the last `conv_k - 1` tokens: `[conv_k - 1][qkv_dim]`
    conv_hist: Vec<f32>,
    /// Recurrent state matrix per V-head: `[n_v_heads][d_state * d_state]`
    state: Vec<f32>,
}

#[inline]
fn quantize_head_q8(src: &[f32], dst: &mut [i8]) -> f32 {
    let mut amax = 0.0f32;
    for &x in src {
        let a = x.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax == 0.0 {
        dst.fill(0);
        return 0.0;
    }
    let scale = amax / 127.0;
    let inv = 127.0 / amax;
    for (d, &x) in dst.iter_mut().zip(src.iter()) {
        *d = (x * inv).round().clamp(-127.0, 127.0) as i8;
    }
    scale
}

#[inline]
fn dot_q8_head(q: &[f32], k_q8: &[i8], k_scale: f32) -> f32 {
    let mut acc = 0.0f32;
    for (&qf, &kq) in q.iter().zip(k_q8.iter()) {
        acc += qf * (kq as f32);
    }
    acc * k_scale
}

#[inline]
fn axpy_q8_head(out: &mut [f32], v_q8: &[i8], weight_times_scale: f32) {
    for (o, &vq) in out.iter_mut().zip(v_q8.iter()) {
        *o += weight_times_scale * (vq as f32);
    }
}

#[derive(Debug)]
pub struct KvCache {
    pub max_seq: usize,
    pub kv_dim: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    k_q8: Vec<Vec<i8>>,
    k_scale: Vec<Vec<f32>>,
    v_q8: Vec<Vec<i8>>,
    v_scale: Vec<Vec<f32>>,
    imp: Vec<Vec<f32>>,
    ssm: Vec<Option<DeltaNetState>>,
}

impl KvCache {
    fn new_for_model(model: &TransformerModel) -> Self {
        let cfg = &model.config;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let qkv_dim = cfg.ssm_qkv_dim();
        let conv_hist_len = cfg.ssm_conv_kernel.saturating_sub(1) * qkv_dim;
        let state_len = cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size;

        let mut k_q8 = Vec::with_capacity(cfg.n_layers);
        let mut k_scale = Vec::with_capacity(cfg.n_layers);
        let mut v_q8 = Vec::with_capacity(cfg.n_layers);
        let mut v_scale = Vec::with_capacity(cfg.n_layers);
        let mut imp = Vec::with_capacity(cfg.n_layers);
        let mut ssm = Vec::with_capacity(cfg.n_layers);
        for lw in &model.layers {
            match lw.mixer {
                LayerMixer::Attention(_) => {
                    k_q8.push(vec![0i8; cfg.max_seq_len * kv_dim]);
                    k_scale.push(vec![0.0f32; cfg.max_seq_len * cfg.n_kv_heads]);
                    v_q8.push(vec![0i8; cfg.max_seq_len * kv_dim]);
                    v_scale.push(vec![0.0f32; cfg.max_seq_len * cfg.n_kv_heads]);
                    imp.push(vec![0.0f32; cfg.max_seq_len]);
                    ssm.push(None);
                }
                LayerMixer::DeltaNet(_) => {
                    k_q8.push(Vec::new());
                    k_scale.push(Vec::new());
                    v_q8.push(Vec::new());
                    v_scale.push(Vec::new());
                    imp.push(Vec::new());
                    ssm.push(Some(DeltaNetState {
                        conv_hist: vec![0.0f32; conv_hist_len],
                        state: vec![0.0f32; state_len],
                    }));
                }
            }
        }
        Self {
            max_seq: cfg.max_seq_len,
            kv_dim,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            k_q8,
            k_scale,
            v_q8,
            v_scale,
            imp,
            ssm,
        }
    }

    #[inline]
    pub fn store_token(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        let hd = self.head_dim;
        let n_kv = self.n_kv_heads;
        let base_q = pos * self.kv_dim;
        let base_s = pos * n_kv;
        for h in 0..n_kv {
            let h_off = h * hd;
            self.k_scale[layer][base_s + h] = quantize_head_q8(
                &k[h_off..h_off + hd],
                &mut self.k_q8[layer][base_q + h_off..base_q + h_off + hd],
            );
            self.v_scale[layer][base_s + h] = quantize_head_q8(
                &v[h_off..h_off + hd],
                &mut self.v_q8[layer][base_q + h_off..base_q + h_off + hd],
            );
        }
    }

    /// Total heap bytes allocated by this Q8_0 KV cache (attention K/V + scales).
    pub fn kv_memory_bytes(&self) -> usize {
        let q_bytes: usize = self.k_q8.iter().map(|v| v.len()).sum::<usize>()
            + self.v_q8.iter().map(|v| v.len()).sum::<usize>();
        let s_bytes: usize = (self.k_scale.iter().map(|v| v.len()).sum::<usize>()
            + self.v_scale.iter().map(|v| v.len()).sum::<usize>())
            * std::mem::size_of::<f32>();
        q_bytes + s_bytes
    }

    pub fn clear(&mut self) {
        for layer in &mut self.k_q8 {
            layer.fill(0);
        }
        for layer in &mut self.k_scale {
            layer.fill(0.0);
        }
        for layer in &mut self.v_q8 {
            layer.fill(0);
        }
        for layer in &mut self.v_scale {
            layer.fill(0.0);
        }
        for layer in &mut self.imp {
            layer.fill(0.0);
        }
        for slot in self.ssm.iter_mut().flatten() {
            slot.conv_hist.fill(0.0);
            slot.state.fill(0.0);
        }
    }

    /// Attention-Sink + Heavy-Hitter (SnapKV/H2O) KV compaction on CPU.
    /// DeltaNet SSM layers remain untouched (O(1) fixed-size recurrent state!).
    /// Returns the number of evicted KV tokens (`kv_len - target_len`).
    pub fn compact_kv(&mut self, kv_len: usize, sink_tokens: usize, target_len: usize) -> usize {
        if target_len >= kv_len || kv_len == 0 {
            return 0;
        }
        let kv_dim = self.kv_dim;
        let n_kv = self.n_kv_heads;
        for l in 0..self.k_q8.len() {
            if self.k_q8[l].is_empty() {
                continue;
            }
            let keep = select_kv_keep_indices(&self.imp[l][..kv_len], kv_len, sink_tokens, target_len);
            // `keep` is strictly increasing so `src >= dst` for every slot -> safe sequential in-place copy!
            for (dst, &src) in keep.iter().enumerate() {
                if dst != src {
                    let s0 = src * kv_dim;
                    let d0 = dst * kv_dim;
                    self.k_q8[l].copy_within(s0..s0 + kv_dim, d0);
                    self.v_q8[l].copy_within(s0..s0 + kv_dim, d0);
                    let ss0 = src * n_kv;
                    let ds0 = dst * n_kv;
                    self.k_scale[l].copy_within(ss0..ss0 + n_kv, ds0);
                    self.v_scale[l].copy_within(ss0..ss0 + n_kv, ds0);
                }
            }
            self.imp[l].fill(0.0);
        }
        kv_len - target_len
    }

    pub fn has_ssm(&self) -> bool {
        self.ssm.iter().any(Option::is_some)
    }

    fn snapshot(&self, tokens: &[u32]) -> PrefixSnapshot {
        let len = tokens.len().min(self.max_seq);
        let q_span = len * self.kv_dim;
        let s_span = len * self.n_kv_heads;
        let copy_i8 = |layers: &[Vec<i8>]| -> Vec<Vec<i8>> {
            layers
                .iter()
                .map(|layer| if layer.is_empty() { Vec::new() } else { layer[..q_span].to_vec() })
                .collect()
        };
        let copy_f32 = |layers: &[Vec<f32>]| -> Vec<Vec<f32>> {
            layers
                .iter()
                .map(|layer| if layer.is_empty() { Vec::new() } else { layer[..s_span].to_vec() })
                .collect()
        };
        PrefixSnapshot {
            tokens: tokens[..len].to_vec(),
            k_q8: copy_i8(&self.k_q8),
            k_scale: copy_f32(&self.k_scale),
            v_q8: copy_i8(&self.v_q8),
            v_scale: copy_f32(&self.v_scale),
            ssm: self.ssm.clone(),
        }
    }

    fn restore(&mut self, snap: &PrefixSnapshot) {
        let len = snap.tokens.len().min(self.max_seq);
        let q_span = len * self.kv_dim;
        let s_span = len * self.n_kv_heads;
        for (dst, src) in self.k_q8.iter_mut().zip(snap.k_q8.iter()) {
            if !dst.is_empty() && src.len() >= q_span {
                dst[..q_span].copy_from_slice(&src[..q_span]);
            }
        }
        for (dst, src) in self.k_scale.iter_mut().zip(snap.k_scale.iter()) {
            if !dst.is_empty() && src.len() >= s_span {
                dst[..s_span].copy_from_slice(&src[..s_span]);
            }
        }
        for (dst, src) in self.v_q8.iter_mut().zip(snap.v_q8.iter()) {
            if !dst.is_empty() && src.len() >= q_span {
                dst[..q_span].copy_from_slice(&src[..q_span]);
            }
        }
        for (dst, src) in self.v_scale.iter_mut().zip(snap.v_scale.iter()) {
            if !dst.is_empty() && src.len() >= s_span {
                dst[..s_span].copy_from_slice(&src[..s_span]);
            }
        }
        for (dst, src) in self.ssm.iter_mut().zip(snap.ssm.iter()) {
            if let (Some(d), Some(s)) = (dst.as_mut(), src.as_ref()) {
                d.conv_hist.copy_from_slice(&s.conv_hist);
                d.state.copy_from_slice(&s.state);
            }
        }
    }
}

#[derive(Debug, Clone)]
struct PrefixSnapshot {
    tokens: Vec<u32>,
    k_q8: Vec<Vec<i8>>,
    k_scale: Vec<Vec<f32>>,
    v_q8: Vec<Vec<i8>>,
    v_scale: Vec<Vec<f32>>,
    ssm: Vec<Option<DeltaNetState>>,
}

/// Maximum number of distinct system/conversation prefix KV snapshots retained in LRU order
/// so interleaved subagents, `/btw` tangents, and multi-client IDE sessions all get instant hits.
const MAX_PREFIX_SLOTS: usize = 8;

/// Reusable per-model KV/SSM session cache enabling zero-config automatic prefix reuse
/// across multi-turn chats (both Attention KV and Qwen3.5 DeltaNet SSM) plus an LRU
/// multi-slot prefix-tree pool for instant reuse across parallel subagents, `/btw`, and IDEs.
#[derive(Debug)]
pub struct ModelSessionCache {
    pub kv: KvCache,
    pub arena: ScratchArena,
    pub cached_tokens: Vec<u32>,
    prefix_pool: Vec<PrefixSnapshot>,
    gpu: Option<gpu_runtime::GpuSessionState>,
    qwen4: Option<qwen4_runtime::Qwen4SessionState>,
    has_ssm_flag: bool,
    compacted: bool,
    pub cache_hits: u64,
    pub tokens_reused: u64,
    pub prefix_pool_hits: u64,
    pub kv_compactions: u64,
    pub kv_tokens_evicted: u64,
}

impl ModelSessionCache {
    pub fn new(model: &TransformerModel) -> Self {
        let has_ssm_flag = model.config.arch == ModelArch::Qwen4Exp
            || model
                .layers
                .iter()
                .any(|l| matches!(l.mixer, LayerMixer::DeltaNet(_)));
        let gpu = gpu_runtime::GpuSessionState::try_new(model);
        let qwen4 = qwen4_runtime::Qwen4SessionState::try_new(model);
        let (kv, arena) = if gpu.is_some() || qwen4.is_some() {
            // Avoid wasting ~300 MB of host RAM when KV/SSM state lives 100% in GPU VRAM.
            (
                KvCache {
                    max_seq: model.config.max_seq_len,
                    kv_dim: model.config.n_kv_heads * model.config.head_dim,
                    n_kv_heads: model.config.n_kv_heads,
                    head_dim: model.config.head_dim,
                    k_q8: Vec::new(),
                    k_scale: Vec::new(),
                    v_q8: Vec::new(),
                    v_scale: Vec::new(),
                    imp: Vec::new(),
                    ssm: Vec::new(),
                },
                ScratchArena::new(64),
            )
        } else {
            (model.new_kv_cache(), model.new_scratch_arena())
        };
        Self {
            kv,
            arena,
            cached_tokens: Vec::new(),
            prefix_pool: Vec::new(),
            gpu,
            qwen4,
            has_ssm_flag,
            compacted: false,
            cache_hits: 0,
            tokens_reused: 0,
            prefix_pool_hits: 0,
            kv_compactions: 0,
            kv_tokens_evicted: 0,
        }
    }

    pub fn has_ssm(&self) -> bool {
        self.has_ssm_flag
    }

    pub fn prefix_slot_count(&self) -> usize {
        self.prefix_pool.len()
            + usize::from(self.gpu.as_ref().is_some_and(|g| g.system_checkpoint.is_some()))
    }

    /// Find the LRU prefix slot yielding the longest reusable prefix for `prompt_tokens`.
    fn find_best_prefix_slot(
        &self,
        prompt_tokens: &[u32],
        max_reusable: usize,
        has_ssm: bool,
    ) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for (idx, snap) in self.prefix_pool.iter().enumerate() {
            if snap.tokens.is_empty() {
                continue;
            }
            let matched = if has_ssm {
                if snap.tokens.len() <= max_reusable
                    && prompt_tokens.starts_with(&snap.tokens)
                {
                    snap.tokens.len()
                } else {
                    0
                }
            } else {
                common_prefix_len(&snap.tokens, prompt_tokens).min(max_reusable)
            };
            if matched > 0 && best.is_none_or(|(_, b)| matched > b) {
                best = Some((idx, matched));
            }
        }
        best
    }

    /// Insert or refresh a prefix snapshot in the LRU pool (deduplicated, capped at `MAX_PREFIX_SLOTS`).
    fn insert_prefix_snapshot(&mut self, snap: PrefixSnapshot) {
        if snap.tokens.is_empty() {
            return;
        }
        if let Some(pos) = self.prefix_pool.iter().position(|s| s.tokens == snap.tokens) {
            self.prefix_pool.remove(pos);
        } else if self.prefix_pool.len() >= MAX_PREFIX_SLOTS {
            self.prefix_pool.remove(0); // Evict LRU
        }
        self.prefix_pool.push(snap);
    }

    pub fn clear(&mut self) {
        self.kv.clear();
        if let Some(ref mut g) = self.gpu {
            let _ = g.clear();
            g.system_checkpoint = None;
        }
        if let Some(ref mut q4) = self.qwen4 {
            let _ = q4.clear();
        }
        self.cached_tokens.clear();
        self.prefix_pool.clear();
        self.compacted = false;
    }
}

/// Select `target_len` strictly ascending KV indices to retain during Attention-Sink + Heavy-Hitter
/// (StreamingLLM + SnapKV/H2O) KV-cache compaction:
/// - First `sinks` tokens (BOS + system attention sinks)
/// - Last `recent` tokens (verbatim sliding window)
/// - Top `hh` highest-importance middle tokens ranked by accumulated attention mass
pub(crate) fn select_kv_keep_indices(
    importance: &[f32],
    kv_len: usize,
    sink_tokens: usize,
    target_len: usize,
) -> Vec<usize> {
    if target_len >= kv_len {
        return (0..kv_len).collect();
    }
    if target_len == 0 || kv_len == 0 {
        return Vec::new();
    }
    let sinks = sink_tokens.min((target_len / 4).max(1)).min(kv_len);
    let rem = target_len.saturating_sub(sinks);
    let recent = (rem / 2).max(1).min(kv_len.saturating_sub(sinks));
    let recent_start = kv_len - recent;
    let hh_budget = target_len.saturating_sub(sinks + recent);

    let mut keep = Vec::with_capacity(target_len);
    for i in 0..sinks {
        keep.push(i);
    }

    if hh_budget > 0 && recent_start > sinks {
        // SnapKV 1D local max-pooling (radius=2, kernel=5) preserves coherent multi-token
        // identifiers, numbers, and code spans around high-attention spikes!
        let mut mid: Vec<(usize, f32)> = (sinks..recent_start)
            .map(|idx| {
                let lo = idx.saturating_sub(2).max(sinks);
                let hi = (idx + 2).min(recent_start - 1);
                let mut pooled = 0.0f32;
                for j in lo..=hi {
                    pooled = pooled.max(importance.get(j).copied().unwrap_or(0.0));
                }
                (idx, pooled)
            })
            .collect();
        // Sort by pooled importance descending, breaking ties in favor of more recent tokens
        mid.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
        for (idx, _) in mid.into_iter().take(hh_budget) {
            keep.push(idx);
        }
    }

    for i in recent_start..kv_len {
        keep.push(i);
    }
    keep.sort_unstable();
    keep.dedup();
    keep
}

pub(crate) fn kv_compaction_params(max_seq: usize, needed_slots: usize) -> (usize, usize) {
    let keep_pct = std::env::var("NULKAST_KV_COMPACT_KEEP_PCT")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|p| p.clamp(50, 90))
        .unwrap_or(75);
    let sink_tokens = std::env::var("NULKAST_KV_SINKS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(16);
    let max_after = max_seq.saturating_sub(needed_slots.max(1));
    let target = ((max_seq * keep_pct) / 100)
        .min(max_after)
        .max(max_after.min(4));
    (sink_tokens, target)
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

#[derive(Debug, Clone)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    /// Min-P filter (`0.0` = disabled; `0.05` default keeps tokens with prob >= min_p * max_prob).
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub seed: u64,
    /// Optional OpenAI stop sequences (halts generation as soon as output ends with any stop string).
    pub stop: Vec<String>,
    /// Optional cooperative cancellation flag (set on HTTP/SSE disconnect to abort prefill/decode in <50ms).
    pub cancel: Option<Arc<AtomicBool>>,
    /// Constrain token sampling with an incremental RFC 8259 JSON grammar (`response_format: json_object/json_schema`).
    pub json_mode: bool,
    /// Optional structured grammar constraint (`Json`, `JsonSchema`, or `Gbnf`). Takes precedence over `json_mode`.
    pub grammar: Option<grammar::GrammarConstraint>,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.05,
            repeat_penalty: 1.0,
            seed: 42,
            stop: Vec::new(),
            cancel: None,
            json_mode: false,
            grammar: None,
        }
    }
}

#[derive(Debug)]
pub struct Sampler {
    cfg: SamplerConfig,
    rng_state: u64,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Self {
        let seed = if cfg.seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { cfg.seed };
        Self { cfg, rng_state: seed }
    }

    fn next_f32(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        ((x >> 40) as f32) / ((1u32 << 24) as f32)
    }

    pub fn sample(&mut self, logits: &mut [f32], recent_tokens: &[u32]) -> u32 {
        if (self.cfg.repeat_penalty - 1.0).abs() > 1e-4 {
            // Apply repeat_penalty at most ONCE per unique token in the last 64 tokens
            // (matches llama.cpp; prevents exponential crushing of spaces/braces/identifiers in code!).
            let mut seen = [u32::MAX; 64];
            let mut seen_len = 0usize;
            for &tok in recent_tokens.iter().rev().take(64) {
                if seen[..seen_len].contains(&tok) {
                    continue;
                }
                seen[seen_len] = tok;
                seen_len += 1;
                if let Some(l) = logits.get_mut(tok as usize) {
                    if *l > 0.0 {
                        *l /= self.cfg.repeat_penalty;
                    } else {
                        *l *= self.cfg.repeat_penalty;
                    }
                }
            }
        }

        if self.cfg.temperature <= 1e-5 {
            return logits
                .iter()
                .enumerate()
                .map(|(i, &l)| (i, if l.is_finite() { l } else { f32::NEG_INFINITY }))
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(i, _)| i as u32)
                .unwrap_or(0);
        }

        let inv_t = 1.0 / self.cfg.temperature;
        let mut pairs: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| {
                let v = if l.is_finite() { l * inv_t } else { f32::NEG_INFINITY };
                (i as u32, v)
            })
            .collect();
        let k = self.cfg.top_k.max(1).min(pairs.len());
        if k < pairs.len() {
            // O(N) partial selection instead of O(N log N) full sort (~20x faster on 248k vocab!)
            pairs.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
            pairs.truncate(k);
        }
        pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let max_l = pairs[0].1;
        let min_p_thresh = if self.cfg.min_p > 0.0 {
            self.cfg.min_p.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mut sum = 0.0f32;
        for (_, p) in &mut pairs {
            let v = (*p - max_l).exp();
            *p = if v >= min_p_thresh { v } else { 0.0 };
            sum += *p;
        }
        if sum <= 0.0 {
            return pairs[0].0;
        }
        let inv_sum = 1.0 / sum;
        for (_, p) in &mut pairs {
            *p *= inv_sum;
        }

        let mut cum = 0.0f32;
        let mut cutoff = pairs.len();
        for (i, (_, p)) in pairs.iter().enumerate() {
            cum += *p;
            if cum >= self.cfg.top_p {
                cutoff = i + 1;
                break;
            }
        }
        pairs.truncate(cutoff);

        let total: f32 = pairs.iter().map(|(_, p)| *p).sum();
        let mut r = self.next_f32() * total;
        for (id, p) in &pairs {
            r -= *p;
            if r <= 0.0 {
                return *id;
            }
        }
        pairs[0].0
    }
}

#[derive(Debug)]
pub struct TransformerModel {
    pub gguf: GgufFile,
    pub config: ModelConfig,
    pub tokenizer: Tokenizer,
    pub backend: Arc<dyn ComputeBackend>,
    pub(crate) layers: Vec<LayerWeights>,
    pub(crate) output_norm: Vec<f32>,
    pub(crate) embd_handle: TensorHandle,
    pub(crate) out_handle: TensorHandle,
    pub(crate) gpu_weights: Option<gpu_runtime::GpuModelWeights>,
    pub(crate) qwen4_weights: Option<qwen4_runtime::Qwen4ModelWeights>,
}

fn read_tensor_f32(gguf: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let tv = gguf.tensor(name)?;
    let mut out = vec![0.0f32; tv.num_elements()];
    dequantize_row(tv.dtype, tv.data, &mut out)?;
    Ok(out)
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

impl TransformerModel {
    pub fn load_path<P: AsRef<std::path::Path>>(path: P, backend: Arc<dyn ComputeBackend>) -> Result<Self> {
        Self::load_path_with_ctx(path, backend, None)
    }

    pub fn load_path_with_ctx<P: AsRef<std::path::Path>>(
        path: P,
        backend: Arc<dyn ComputeBackend>,
        max_ctx_override: Option<usize>,
    ) -> Result<Self> {
        let gguf = GgufFile::open(path)?;
        Self::load_with_ctx(gguf, backend, max_ctx_override)
    }

    pub fn load(gguf: GgufFile, backend: Arc<dyn ComputeBackend>) -> Result<Self> {
        Self::load_with_ctx(gguf, backend, None)
    }

    pub fn load_with_ctx(
        gguf: GgufFile,
        backend: Arc<dyn ComputeBackend>,
        max_ctx_override: Option<usize>,
    ) -> Result<Self> {
        let mut config = ModelConfig::from_gguf(&gguf)?;
        let free_vram = backend
            .as_gpu()
            .and_then(|g| g.vram_info().ok())
            .map(|(free, _)| free);
        let weight_bytes: usize = gguf.tensors.values().map(|t| t.byte_len).sum();
        config.recommended_max_seq_len = config.recommend_context_len(free_vram, weight_bytes);
        let env_ctx = std::env::var("NULKAST_MAX_CTX")
            .ok()
            .filter(|v| !v.eq_ignore_ascii_case("auto"))
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n >= 512);
        let requested = max_ctx_override.or(env_ctx).unwrap_or(config.recommended_max_seq_len);
        config.max_seq_len = requested.clamp(config.native_max_seq_len.min(512), config.native_max_seq_len);

        let vocab = gguf
            .get_str_array("tokenizer.ggml.tokens")
            .ok_or_else(|| NkError::Missing("tokenizer.ggml.tokens".into()))?;
        let model_type = gguf.get_str("tokenizer.ggml.model").unwrap_or("llama");
        let scores = gguf.get_f32_array("tokenizer.ggml.scores");
        let merges = gguf.get_str_array("tokenizer.ggml.merges");
        let token_types = gguf.get_i32_array("tokenizer.ggml.token_type");
        let bos_id = gguf.get_u32("tokenizer.ggml.bos_token_id");
        let eos_id = gguf.get_u32("tokenizer.ggml.eos_token_id");
        let add_bos = gguf
            .metadata
            .get("tokenizer.ggml.add_bos_token")
            .and_then(|v| match v {
                MetadataValue::Bool(b) => Some(*b),
                _ => None,
            })
            .unwrap_or(model_type != "gpt2");
        let chat_template = gguf.get_str("tokenizer.chat_template").map(str::to_owned);

        let tokenizer = Tokenizer::from_gguf_metadata(
            model_type,
            vocab,
            scores,
            merges,
            token_types,
            bos_id,
            eos_id,
            add_bos,
            chat_template,
        )?;

        let embd_handle = gguf.tensor_handle("token_embd.weight")?;
        let out_handle = if config.tie_embeddings {
            embd_handle
        } else {
            gguf.tensor_handle("output.weight")?
        };

        if config.arch == ModelArch::Qwen4Exp {
            let mut model = Self {
                gguf,
                config,
                tokenizer,
                backend,
                layers: Vec::new(),
                output_norm: Vec::new(),
                embd_handle,
                out_handle,
                gpu_weights: None,
                qwen4_weights: None,
            };
            model.qwen4_weights = Some(qwen4_runtime::Qwen4ModelWeights::try_build(&model)?);
            return Ok(model);
        }

        let q_dim = config.n_heads * config.head_dim;

        let mut layers = Vec::with_capacity(config.n_layers);
        for l in 0..config.n_layers {
            let mut attn_norm = read_tensor_f32(&gguf, &format!("blk.{l}.attn_norm.weight"))?;
            let ffn_norm_name = if gguf.has_tensor(&format!("blk.{l}.ffn_norm.weight")) {
                format!("blk.{l}.ffn_norm.weight")
            } else {
                format!("blk.{l}.post_attention_norm.weight")
            };
            let mut ffn_norm = read_tensor_f32(&gguf, &ffn_norm_name)?;
            if config.arch == ModelArch::Gemma {
                for v in &mut attn_norm { *v += 1.0; }
                for v in &mut ffn_norm { *v += 1.0; }
            }

            let mixer = if gguf.has_tensor(&format!("blk.{l}.ssm_out.weight")) {
                let projs = if gguf.has_tensor(&format!("blk.{l}.attn_qkv_gate.weight")) {
                    DeltaNetProjs::Fused {
                        qkv_gate: gguf.tensor_handle(&format!("blk.{l}.attn_qkv_gate.weight"))?,
                        beta_alpha: gguf.tensor_handle(&format!("blk.{l}.ssm_beta_alpha.weight"))?,
                    }
                } else {
                    DeltaNetProjs::Split {
                        qkv: gguf.tensor_handle(&format!("blk.{l}.attn_qkv.weight"))?,
                        gate: gguf.tensor_handle(&format!("blk.{l}.attn_gate.weight"))?,
                        beta: gguf.tensor_handle(&format!("blk.{l}.ssm_beta.weight"))?,
                        alpha: gguf.tensor_handle(&format!("blk.{l}.ssm_alpha.weight"))?,
                    }
                };
                LayerMixer::DeltaNet(DeltaNetWeights {
                    projs,
                    conv1d: read_tensor_f32(&gguf, &format!("blk.{l}.ssm_conv1d.weight"))?,
                    ssm_a: read_tensor_f32(&gguf, &format!("blk.{l}.ssm_a"))?,
                    ssm_dt_bias: read_tensor_f32(&gguf, &format!("blk.{l}.ssm_dt.bias"))?,
                    ssm_norm: read_tensor_f32(&gguf, &format!("blk.{l}.ssm_norm.weight"))?,
                    ssm_out: gguf.tensor_handle(&format!("blk.{l}.ssm_out.weight"))?,
                })
            } else {
                let wq = gguf.tensor_handle(&format!("blk.{l}.attn_q.weight"))?;
                let gated_q = wq.dims[1] == q_dim * 2;
                let q_bias = gguf
                    .has_tensor(&format!("blk.{l}.attn_q.bias"))
                    .then(|| read_tensor_f32(&gguf, &format!("blk.{l}.attn_q.bias")))
                    .transpose()?;
                let k_bias = gguf
                    .has_tensor(&format!("blk.{l}.attn_k.bias"))
                    .then(|| read_tensor_f32(&gguf, &format!("blk.{l}.attn_k.bias")))
                    .transpose()?;
                let v_bias = gguf
                    .has_tensor(&format!("blk.{l}.attn_v.bias"))
                    .then(|| read_tensor_f32(&gguf, &format!("blk.{l}.attn_v.bias")))
                    .transpose()?;
                let q_norm = gguf
                    .has_tensor(&format!("blk.{l}.attn_q_norm.weight"))
                    .then(|| read_tensor_f32(&gguf, &format!("blk.{l}.attn_q_norm.weight")))
                    .transpose()?;
                let k_norm = gguf
                    .has_tensor(&format!("blk.{l}.attn_k_norm.weight"))
                    .then(|| read_tensor_f32(&gguf, &format!("blk.{l}.attn_k_norm.weight")))
                    .transpose()?;
                LayerMixer::Attention(StandardAttnWeights {
                    wq,
                    wk: gguf.tensor_handle(&format!("blk.{l}.attn_k.weight"))?,
                    wv: gguf.tensor_handle(&format!("blk.{l}.attn_v.weight"))?,
                    wo: gguf.tensor_handle(&format!("blk.{l}.attn_output.weight"))?,
                    q_bias,
                    k_bias,
                    v_bias,
                    q_norm,
                    k_norm,
                    gated_q,
                })
            };

            layers.push(LayerWeights {
                attn_norm,
                ffn_norm,
                mixer,
                w_gate: gguf.tensor_handle(&format!("blk.{l}.ffn_gate.weight"))?,
                w_up: gguf.tensor_handle(&format!("blk.{l}.ffn_up.weight"))?,
                w_down: gguf.tensor_handle(&format!("blk.{l}.ffn_down.weight"))?,
            });
        }

        let mut output_norm = read_tensor_f32(&gguf, "output_norm.weight")?;
        if config.arch == ModelArch::Gemma {
            for v in &mut output_norm { *v += 1.0; }
        }

        let mut model = Self {
            gguf,
            config,
            tokenizer,
            backend,
            layers,
            output_norm,
            embd_handle,
            out_handle,
            gpu_weights: None,
            qwen4_weights: None,
        };
        model.gpu_weights = gpu_runtime::GpuModelWeights::try_build(&model);
        Ok(model)
    }

    pub fn new_kv_cache(&self) -> KvCache {
        KvCache::new_for_model(self)
    }

    pub fn gpu_tier_stats(&self) -> Option<&GpuTierStats> {
        self.gpu_weights
            .as_ref()
            .map(|gw| &gw.stats)
            .or_else(|| self.qwen4_weights.as_ref().map(|qw| &qw.stats))
    }

    pub fn new_scratch_arena(&self) -> ScratchArena {
        let cfg = &self.config;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let ssm_qkv = cfg.ssm_qkv_dim();
        let ssm_total = ssm_qkv + cfg.ssm_inner_size;
        let floats = cfg.dim * 4
            + q_dim * 4
            + kv_dim * 2
            + cfg.hidden_dim * 2
            + cfg.max_seq_len
            + ssm_total * 2
            + cfg.ssm_time_step_rank * 4
            + cfg.ssm_inner_size
            + 8192;
        ScratchArena::new(floats * std::mem::size_of::<f32>() + 8192)
    }

    /// Zero-allocation forward pass for a single token at `pos`. Writes output logits into `logits_out`.
    pub fn forward_token(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut KvCache,
        arena: &mut ScratchArena,
        logits_out: &mut [f32],
    ) -> Result<()> {
        self.forward_token_at(token_id, pos, pos, false, kv, arena, logits_out)
    }

    /// Execute one autoregressive step at physical KV slot `kv_pos` and logical RoPE position `rope_pos`.
    /// When `record_importance` is true, accumulates exact normalized attention mass into `kv.imp`
    /// for SnapKV heavy-hitter eviction.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_token_at(
        &self,
        token_id: u32,
        kv_pos: usize,
        rope_pos: usize,
        record_importance: bool,
        kv: &mut KvCache,
        arena: &mut ScratchArena,
        logits_out: &mut [f32],
    ) -> Result<()> {
        self.forward_hidden_at(None, token_id, kv_pos, rope_pos, record_importance, kv, arena, Some(logits_out))
    }

    /// Execute one forward step from an external dense embedding vector (e.g. CLIP/SigLIP visual token).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_embedding_at(
        &self,
        embed: &[f32],
        kv_pos: usize,
        rope_pos: usize,
        record_importance: bool,
        kv: &mut KvCache,
        arena: &mut ScratchArena,
        logits_out: Option<&mut [f32]>,
    ) -> Result<()> {
        if embed.len() != self.config.dim {
            return Err(NkError::Bounds(format!(
                "visual embedding dim {} != model dim {}",
                embed.len(),
                self.config.dim
            )));
        }
        self.forward_hidden_at(Some(embed), 0, kv_pos, rope_pos, record_importance, kv, arena, logits_out)
    }

    /// Inject a flat `[n_visual_tokens, dim]` visual embedding sequence into the KV cache starting at `start_pos`.
    /// Returns the next available KV/RoPE position.
    pub fn inject_image_embeddings(
        &self,
        visual_embeds: &[f32],
        start_pos: usize,
        kv: &mut KvCache,
        arena: &mut ScratchArena,
    ) -> Result<usize> {
        let dim = self.config.dim;
        if dim == 0 || !visual_embeds.len().is_multiple_of(dim) {
            return Err(NkError::InvalidFormat(format!(
                "visual_embeds length {} is not a multiple of model dim {}",
                visual_embeds.len(),
                dim
            )));
        }
        let n_toks = visual_embeds.len() / dim;
        for i in 0..n_toks {
            let emb = &visual_embeds[i * dim..(i + 1) * dim];
            self.forward_embedding_at(emb, start_pos + i, start_pos + i, false, kv, arena, None)?;
        }
        Ok(start_pos + n_toks)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_hidden_at(
        &self,
        input_embed: Option<&[f32]>,
        token_id: u32,
        kv_pos: usize,
        rope_pos: usize,
        record_importance: bool,
        kv: &mut KvCache,
        arena: &mut ScratchArena,
        logits_out: Option<&mut [f32]>,
    ) -> Result<()> {
        if kv_pos >= kv.max_seq {
            return Err(NkError::Bounds(format!(
                "position {kv_pos} exceeds max_seq {}",
                kv.max_seq
            )));
        }
        arena.reset();
        let cfg = &self.config;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let ssm_qkv_dim = cfg.ssm_qkv_dim();
        let ssm_qkv_gate_dim = ssm_qkv_dim + cfg.ssm_inner_size;

        let x = arena.alloc_f32(cfg.dim);
        let xb = arena.alloc_f32(cfg.dim);
        let xb2 = arena.alloc_f32(cfg.dim);
        let q_buf = arena.alloc_f32(q_dim * 2);
        let q = arena.alloc_f32(q_dim);
        let q_gate = arena.alloc_f32(q_dim);
        let k = arena.alloc_f32(kv_dim);
        let v = arena.alloc_f32(kv_dim);
        let attn_out = arena.alloc_f32(q_dim);
        let scores = arena.alloc_f32(kv_pos + 1);
        let ffn_gate = arena.alloc_f32(cfg.hidden_dim);
        let ffn_up = arena.alloc_f32(cfg.hidden_dim);
        let ssm_qkv_gate = arena.alloc_f32(ssm_qkv_gate_dim);
        let ssm_conv_out = arena.alloc_f32(ssm_qkv_dim);
        let ssm_ba = arena.alloc_f32(cfg.ssm_time_step_rank * 2);
        let ssm_out_buf = arena.alloc_f32(cfg.ssm_inner_size);

        if let Some(ext) = input_embed {
            x.copy_from_slice(ext);
        } else {
            let embd = self.gguf.tensor_from_handle(&self.embd_handle);
            self.backend.embed_lookup(&embd, token_id as usize, x)?;
            if cfg.arch == ModelArch::Gemma {
                let scale = (cfg.dim as f32).sqrt();
                for val in x.iter_mut() {
                    *val *= scale;
                }
            }
        }

        let heads_per_kv = cfg.n_heads / cfg.n_kv_heads;
        let inv_sqrt_hd = 1.0f32 / (cfg.head_dim as f32).sqrt();

        for (l, lw) in self.layers.iter().enumerate() {
            self.backend.rmsnorm(x, &lw.attn_norm, cfg.rms_eps, xb);

            match &lw.mixer {
                LayerMixer::Attention(att) => {
                    let wq = self.gguf.tensor_from_handle(&att.wq);
                    let wk = self.gguf.tensor_from_handle(&att.wk);
                    let wv = self.gguf.tensor_from_handle(&att.wv);
                    let wo = self.gguf.tensor_from_handle(&att.wo);

                    if att.gated_q {
                        self.backend.matvec(&wq, xb, q_buf)?;
                        // Interleaved per head: [head_dim q, head_dim gate]
                        for h in 0..cfg.n_heads {
                            let src = h * cfg.head_dim * 2;
                            let dst = h * cfg.head_dim;
                            q[dst..dst + cfg.head_dim].copy_from_slice(&q_buf[src..src + cfg.head_dim]);
                            q_gate[dst..dst + cfg.head_dim]
                                .copy_from_slice(&q_buf[src + cfg.head_dim..src + cfg.head_dim * 2]);
                        }
                    } else {
                        self.backend.matvec(&wq, xb, q)?;
                    }
                    self.backend.matvec_dual(&wk, &wv, xb, k, v)?;

                    if let Some(qb) = &att.q_bias {
                        for (a, &b) in q.iter_mut().zip(qb.iter()) { *a += b; }
                    }
                    if let Some(kb) = &att.k_bias {
                        for (a, &b) in k.iter_mut().zip(kb.iter()) { *a += b; }
                    }
                    if let Some(vb) = &att.v_bias {
                        for (a, &b) in v.iter_mut().zip(vb.iter()) { *a += b; }
                    }

                    // Per-head QK-Norm (Qwen3 / Qwen3.5)
                    if let Some(qn) = &att.q_norm {
                        for h in 0..cfg.n_heads {
                            let sl = &mut q[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                            let ss: f32 = sl.iter().map(|&val| val * val).sum();
                            let inv = 1.0f32 / (ss / (cfg.head_dim as f32) + cfg.rms_eps).sqrt();
                            for (val, &w) in sl.iter_mut().zip(qn.iter()) {
                                *val = *val * inv * w;
                            }
                        }
                    }
                    if let Some(kn) = &att.k_norm {
                        for kh in 0..cfg.n_kv_heads {
                            let sl = &mut k[kh * cfg.head_dim..(kh + 1) * cfg.head_dim];
                            let ss: f32 = sl.iter().map(|&val| val * val).sum();
                            let inv = 1.0f32 / (ss / (cfg.head_dim as f32) + cfg.rms_eps).sqrt();
                            for (val, &w) in sl.iter_mut().zip(kn.iter()) {
                                *val = *val * inv * w;
                            }
                        }
                    }

                    self.backend.rope(q, cfg.rope_params(cfg.n_heads, rope_pos, true));
                    self.backend.rope(k, cfg.rope_params(cfg.n_kv_heads, rope_pos, false));

                    kv.store_token(l, kv_pos, k, v);

                    attn_out.fill(0.0);
                    for h in 0..cfg.n_heads {
                        let q_head = &q[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                        let kv_h = h / heads_per_kv;
                        for (t, score_slot) in scores.iter_mut().enumerate() {
                            let k_off = t * kv_dim + kv_h * cfg.head_dim;
                            let k_head = &kv.k_q8[l][k_off..k_off + cfg.head_dim];
                            let k_sc = kv.k_scale[l][t * cfg.n_kv_heads + kv_h];
                            *score_slot = dot_q8_head(q_head, k_head, k_sc) * inv_sqrt_hd;
                        }
                        self.backend.softmax(scores);
                        if record_importance {
                            for (t, &w) in scores.iter().enumerate() {
                                kv.imp[l][t] += w;
                            }
                        }

                        let out_head = &mut attn_out[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                        for (t, &w) in scores.iter().enumerate() {
                            let v_off = t * kv_dim + kv_h * cfg.head_dim;
                            let v_head = &kv.v_q8[l][v_off..v_off + cfg.head_dim];
                            let v_sc = kv.v_scale[l][t * cfg.n_kv_heads + kv_h];
                            axpy_q8_head(out_head, v_head, w * v_sc);
                        }
                    }

                    if att.gated_q {
                        for (o, &g) in attn_out.iter_mut().zip(q_gate.iter()) {
                            *o *= sigmoid(g);
                        }
                    }

                    self.backend.matvec(&wo, attn_out, xb2)?;
                }
                LayerMixer::DeltaNet(dn) => {
                    let w_out = self.gguf.tensor_from_handle(&dn.ssm_out);
                    match &dn.projs {
                        DeltaNetProjs::Fused { qkv_gate, beta_alpha } => {
                            let w_qkv_gate = self.gguf.tensor_from_handle(qkv_gate);
                            let w_ba = self.gguf.tensor_from_handle(beta_alpha);
                            self.backend.matvec_dual(&w_qkv_gate, &w_ba, xb, ssm_qkv_gate, ssm_ba)?;
                        }
                        DeltaNetProjs::Split { qkv, gate, beta, alpha } => {
                            let w_qkv = self.gguf.tensor_from_handle(qkv);
                            let w_gate = self.gguf.tensor_from_handle(gate);
                            let w_beta = self.gguf.tensor_from_handle(beta);
                            let w_alpha = self.gguf.tensor_from_handle(alpha);
                            let (qkv_sl, z_sl) = ssm_qkv_gate.split_at_mut(ssm_qkv_dim);
                            let (b_sl, a_sl) = ssm_ba.split_at_mut(cfg.ssm_time_step_rank);
                            self.backend.matvec_dual(&w_qkv, &w_gate, xb, qkv_sl, z_sl)?;
                            self.backend.matvec_dual(&w_beta, &w_alpha, xb, b_sl, a_sl)?;
                        }
                    }
                    let qkv_in = &ssm_qkv_gate[..ssm_qkv_dim];
                    let z_gate = &ssm_qkv_gate[ssm_qkv_dim..];

                    let st = kv.ssm[l]
                        .as_mut()
                        .ok_or_else(|| NkError::Backend("missing DeltaNet state".into()))?;
                    let conv_k = cfg.ssm_conv_kernel;
                    let hist_frames = conv_k.saturating_sub(1);

                    // Causal depthwise Conv1d (kernel=4) + SiLU
                    for c in 0..ssm_qkv_dim {
                        let w_base = c * conv_k;
                        let mut acc = 0.0f32;
                        for f in 0..hist_frames {
                            acc += st.conv_hist[f * ssm_qkv_dim + c] * dn.conv1d[w_base + f];
                        }
                        acc += qkv_in[c] * dn.conv1d[w_base + hist_frames];
                        ssm_conv_out[c] = silu(acc);
                    }
                    // Roll history window left by 1 frame and store current raw `qkv_in`
                    if hist_frames > 0 {
                        if hist_frames > 1 {
                            st.conv_hist.copy_within(ssm_qkv_dim.., 0);
                        }
                        let last_off = (hist_frames - 1) * ssm_qkv_dim;
                        st.conv_hist[last_off..last_off + ssm_qkv_dim].copy_from_slice(qkv_in);
                    }

                    let d_state = cfg.ssm_state_size;
                    let n_k_heads = cfg.ssm_group_count;
                    let n_v_heads = cfg.ssm_time_step_rank;
                    let qk_dim = n_k_heads * d_state;
                    let q_scale = 1.0f32 / (d_state as f32).sqrt();

                    let (q_all, rest) = ssm_conv_out.split_at_mut(qk_dim);
                    let (k_all, v_all) = rest.split_at_mut(qk_dim);

                    // L2-normalize Q (with 1/sqrt(d_state) scale) and K per head
                    for kh in 0..n_k_heads {
                        let qh = &mut q_all[kh * d_state..(kh + 1) * d_state];
                        let q_norm = (qh.iter().map(|&v| v * v).sum::<f32>() + cfg.rms_eps).sqrt();
                        let q_inv = q_scale / q_norm;
                        for val in qh.iter_mut() { *val *= q_inv; }

                        let kh_sl = &mut k_all[kh * d_state..(kh + 1) * d_state];
                        let k_norm = (kh_sl.iter().map(|&v| v * v).sum::<f32>() + cfg.rms_eps).sqrt();
                        let k_inv = 1.0f32 / k_norm;
                        for val in kh_sl.iter_mut() { *val *= k_inv; }
                    }

                    // Gated Delta Rule per V-head (ggml_gated_delta_net uses modulo head mapping: kh = vh % n_k_heads):
                    // S <- g * S; delta = beta * (v - S * k); S += delta * k^T; o = S * q
                    let s_stride = d_state * d_state;
                    for vh in 0..n_v_heads {
                        let kh = vh % n_k_heads;
                        let qh = &q_all[kh * d_state..(kh + 1) * d_state];
                        let kh_sl = &k_all[kh * d_state..(kh + 1) * d_state];
                        let vh_sl = &v_all[vh * d_state..(vh + 1) * d_state];
                        let z_sl = &z_gate[vh * d_state..(vh + 1) * d_state];
                        let o_sl = &mut ssm_out_buf[vh * d_state..(vh + 1) * d_state];

                        let beta = sigmoid(ssm_ba[vh]);
                        let alpha = ssm_ba[n_v_heads + vh];
                        let decay = (dn.ssm_a[vh] * softplus(alpha + dn.ssm_dt_bias[vh])).exp();
                        let s_mat = &mut st.state[vh * s_stride..(vh + 1) * s_stride];

                        let mut ss = 0.0f32;
                        for row in 0..d_state {
                            let s_row = &mut s_mat[row * d_state..(row + 1) * d_state];
                            let mut v_pred = 0.0f32;
                            for col in 0..d_state {
                                let decayed = s_row[col] * decay;
                                s_row[col] = decayed;
                                v_pred += decayed * kh_sl[col];
                            }
                            let delta = (vh_sl[row] - v_pred) * beta;
                            let mut out_val = 0.0f32;
                            for col in 0..d_state {
                                let updated = s_row[col] + delta * kh_sl[col];
                                s_row[col] = updated;
                                out_val += updated * qh[col];
                            }
                            o_sl[row] = out_val;
                            ss += out_val * out_val;
                        }
                        // Gated RMSNorm: rmsnorm(o, ssm_norm) * silu(z_gate)
                        let inv_rms = 1.0f32 / (ss / (d_state as f32) + cfg.rms_eps).sqrt();
                        for row in 0..d_state {
                            o_sl[row] = o_sl[row] * inv_rms * dn.ssm_norm[row] * silu(z_sl[row]);
                        }
                    }

                    self.backend.matvec(&w_out, ssm_out_buf, xb2)?;
                }
            }

            for (xi, &o) in x.iter_mut().zip(xb2.iter()) {
                *xi += o;
            }

            // FFN block (SwiGLU / GeGLU)
            self.backend.rmsnorm(x, &lw.ffn_norm, cfg.rms_eps, xb);
            let w_gate = self.gguf.tensor_from_handle(&lw.w_gate);
            let w_up = self.gguf.tensor_from_handle(&lw.w_up);
            let w_down = self.gguf.tensor_from_handle(&lw.w_down);
            self.backend.matvec_dual(&w_gate, &w_up, xb, ffn_gate, ffn_up)?;
            if cfg.arch == ModelArch::Gemma {
                self.backend.gelu_mul(ffn_gate, ffn_up);
            } else {
                self.backend.silu_mul(ffn_gate, ffn_up);
            }
            self.backend.matvec(&w_down, ffn_gate, xb2)?;
            for (xi, &o) in x.iter_mut().zip(xb2.iter()) {
                *xi += o;
            }
        }

        if let Some(out) = logits_out {
            self.backend.rmsnorm(x, &self.output_norm, cfg.rms_eps, xb);
            let out_weight = self.gguf.tensor_from_handle(&self.out_handle);
            self.backend.matvec(&out_weight, xb, out)?;
        }
        Ok(())
    }

    /// Batched prompt prefill over `tokens` starting at `start_pos`.
    /// Uses `ComputeBackend::matvec_batch` so every quantized weight matrix is read ONCE per tile,
    /// and skips the expensive output vocabulary projection (`lm_head`) unless `logits_out` is `Some`.
    pub fn forward_prefill_batch(
        &self,
        tokens: &[u32],
        start_pos: usize,
        kv: &mut KvCache,
        logits_out: Option<&mut [f32]>,
    ) -> Result<()> {
        self.forward_prefill_batch_at(tokens, start_pos, start_pos, false, kv, logits_out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_prefill_batch_at(
        &self,
        tokens: &[u32],
        kv_start_pos: usize,
        rope_start_pos: usize,
        record_importance: bool,
        kv: &mut KvCache,
        logits_out: Option<&mut [f32]>,
    ) -> Result<()> {
        let batch = tokens.len();
        if batch == 0 {
            return Ok(());
        }
        if kv_start_pos + batch > kv.max_seq {
            return Err(NkError::Bounds(format!(
                "prefill range {}..{} exceeds max_seq {}",
                kv_start_pos,
                kv_start_pos + batch,
                kv.max_seq
            )));
        }

        let cfg = &self.config;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let ssm_qkv_dim = cfg.ssm_qkv_dim();
        let ssm_qkv_gate_dim = ssm_qkv_dim + cfg.ssm_inner_size;

        let mut x = vec![0.0f32; batch * cfg.dim];
        let mut xb = vec![0.0f32; batch * cfg.dim];
        let mut xb2 = vec![0.0f32; batch * cfg.dim];

        let embd = self.gguf.tensor_from_handle(&self.embd_handle);
        let gemma_scale = (cfg.dim as f32).sqrt();
        for (t, &tok) in tokens.iter().enumerate() {
            let row = &mut x[t * cfg.dim..(t + 1) * cfg.dim];
            self.backend.embed_lookup(&embd, tok as usize, row)?;
            if cfg.arch == ModelArch::Gemma {
                for val in row.iter_mut() {
                    *val *= gemma_scale;
                }
            }
        }

        let has_attn = self.layers.iter().any(|l| matches!(l.mixer, LayerMixer::Attention(_)));
        let has_gated_q = self.layers.iter().any(|l| {
            matches!(&l.mixer, LayerMixer::Attention(att) if att.gated_q)
        });
        let has_ssm = self.layers.iter().any(|l| matches!(l.mixer, LayerMixer::DeltaNet(_)));

        let mut q_raw = if has_attn {
            vec![0.0f32; batch * q_dim * if has_gated_q { 2 } else { 1 }]
        } else {
            Vec::new()
        };
        let mut q_tok = if has_attn { vec![0.0f32; q_dim] } else { Vec::new() };
        let mut q_gate = if has_gated_q { vec![0.0f32; q_dim] } else { Vec::new() };
        let mut k_all = if has_attn { vec![0.0f32; batch * kv_dim] } else { Vec::new() };
        let mut v_all = if has_attn { vec![0.0f32; batch * kv_dim] } else { Vec::new() };
        let mut attn_out = if has_attn { vec![0.0f32; batch * q_dim] } else { Vec::new() };
        let mut scores = if has_attn { vec![0.0f32; kv_start_pos + batch] } else { Vec::new() };

        let mut ssm_qkv_gate_all = if has_ssm {
            vec![0.0f32; batch * ssm_qkv_gate_dim]
        } else {
            Vec::new()
        };
        let mut ssm_ba_all = if has_ssm {
            vec![0.0f32; batch * cfg.ssm_time_step_rank * 2]
        } else {
            Vec::new()
        };
        let mut ssm_conv_out = if has_ssm { vec![0.0f32; ssm_qkv_dim] } else { Vec::new() };
        let mut ssm_out_all = if has_ssm {
            vec![0.0f32; batch * cfg.ssm_inner_size]
        } else {
            Vec::new()
        };

        let mut ffn_gate = vec![0.0f32; batch * cfg.hidden_dim];
        let mut ffn_up = vec![0.0f32; batch * cfg.hidden_dim];

        let heads_per_kv = cfg.n_heads / cfg.n_kv_heads;
        let inv_sqrt_hd = 1.0f32 / (cfg.head_dim as f32).sqrt();

        for (l, lw) in self.layers.iter().enumerate() {
            for t in 0..batch {
                self.backend.rmsnorm(
                    &x[t * cfg.dim..(t + 1) * cfg.dim],
                    &lw.attn_norm,
                    cfg.rms_eps,
                    &mut xb[t * cfg.dim..(t + 1) * cfg.dim],
                );
            }

            match &lw.mixer {
                LayerMixer::Attention(att) => {
                    let wq = self.gguf.tensor_from_handle(&att.wq);
                    let wk = self.gguf.tensor_from_handle(&att.wk);
                    let wv = self.gguf.tensor_from_handle(&att.wv);
                    let wo = self.gguf.tensor_from_handle(&att.wo);

                    let q_stride = if att.gated_q { q_dim * 2 } else { q_dim };
                    self.backend
                        .matvec_batch(&wq, &xb, &mut q_raw[..batch * q_stride], batch)?;
                    self.backend.matvec_batch(&wk, &xb, &mut k_all, batch)?;
                    self.backend.matvec_batch(&wv, &xb, &mut v_all, batch)?;

                    for t in 0..batch {
                        let kv_pos = kv_start_pos + t;
                        let rope_pos = rope_start_pos + t;
                        if att.gated_q {
                            let src_row = &q_raw[t * q_stride..(t + 1) * q_stride];
                            for h in 0..cfg.n_heads {
                                let src = h * cfg.head_dim * 2;
                                let dst = h * cfg.head_dim;
                                q_tok[dst..dst + cfg.head_dim]
                                    .copy_from_slice(&src_row[src..src + cfg.head_dim]);
                                q_gate[dst..dst + cfg.head_dim].copy_from_slice(
                                    &src_row[src + cfg.head_dim..src + cfg.head_dim * 2],
                                );
                            }
                        } else {
                            q_tok.copy_from_slice(&q_raw[t * q_dim..(t + 1) * q_dim]);
                        }
                        let k_sl = &mut k_all[t * kv_dim..(t + 1) * kv_dim];
                        let v_sl = &mut v_all[t * kv_dim..(t + 1) * kv_dim];

                        if let Some(qb) = &att.q_bias {
                            for (a, &b) in q_tok.iter_mut().zip(qb.iter()) { *a += b; }
                        }
                        if let Some(kb) = &att.k_bias {
                            for (a, &b) in k_sl.iter_mut().zip(kb.iter()) { *a += b; }
                        }
                        if let Some(vb) = &att.v_bias {
                            for (a, &b) in v_sl.iter_mut().zip(vb.iter()) { *a += b; }
                        }

                        if let Some(qn) = &att.q_norm {
                            for h in 0..cfg.n_heads {
                                let sl = &mut q_tok[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                                let ss: f32 = sl.iter().map(|&val| val * val).sum();
                                let inv = 1.0f32 / (ss / (cfg.head_dim as f32) + cfg.rms_eps).sqrt();
                                for (val, &w) in sl.iter_mut().zip(qn.iter()) {
                                    *val = *val * inv * w;
                                }
                            }
                        }
                        if let Some(kn) = &att.k_norm {
                            for kh in 0..cfg.n_kv_heads {
                                let sl = &mut k_sl[kh * cfg.head_dim..(kh + 1) * cfg.head_dim];
                                let ss: f32 = sl.iter().map(|&val| val * val).sum();
                                let inv = 1.0f32 / (ss / (cfg.head_dim as f32) + cfg.rms_eps).sqrt();
                                for (val, &w) in sl.iter_mut().zip(kn.iter()) {
                                    *val = *val * inv * w;
                                }
                            }
                        }

                        self.backend.rope(&mut q_tok, cfg.rope_params(cfg.n_heads, rope_pos, true));
                        self.backend.rope(k_sl, cfg.rope_params(cfg.n_kv_heads, rope_pos, false));

                        kv.store_token(l, kv_pos, k_sl, v_sl);

                        let ao = &mut attn_out[t * q_dim..(t + 1) * q_dim];
                        ao.fill(0.0);
                        let sc = &mut scores[..=kv_pos];
                        for h in 0..cfg.n_heads {
                            let q_head = &q_tok[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                            let kv_h = h / heads_per_kv;
                            for (tp, score_slot) in sc.iter_mut().enumerate() {
                                let k_off = tp * kv_dim + kv_h * cfg.head_dim;
                                let k_head = &kv.k_q8[l][k_off..k_off + cfg.head_dim];
                                let k_sc = kv.k_scale[l][tp * cfg.n_kv_heads + kv_h];
                                *score_slot = dot_q8_head(q_head, k_head, k_sc) * inv_sqrt_hd;
                            }
                            self.backend.softmax(sc);
                            if record_importance {
                                for (tp, &w) in sc.iter().enumerate() {
                                    kv.imp[l][tp] += w;
                                }
                            }

                            let out_head = &mut ao[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                            for (tp, &w) in sc.iter().enumerate() {
                                let v_off = tp * kv_dim + kv_h * cfg.head_dim;
                                let v_head = &kv.v_q8[l][v_off..v_off + cfg.head_dim];
                                let v_sc = kv.v_scale[l][tp * cfg.n_kv_heads + kv_h];
                                axpy_q8_head(out_head, v_head, w * v_sc);
                            }
                        }

                        if att.gated_q {
                            for (o, &g) in ao.iter_mut().zip(q_gate.iter()) {
                                *o *= sigmoid(g);
                            }
                        }
                    }

                    self.backend.matvec_batch(&wo, &attn_out, &mut xb2, batch)?;
                }
                LayerMixer::DeltaNet(dn) => {
                    let w_out = self.gguf.tensor_from_handle(&dn.ssm_out);
                    let is_split = matches!(dn.projs, DeltaNetProjs::Split { .. });
                    match &dn.projs {
                        DeltaNetProjs::Fused { qkv_gate, beta_alpha } => {
                            let w_qkv_gate = self.gguf.tensor_from_handle(qkv_gate);
                            let w_ba = self.gguf.tensor_from_handle(beta_alpha);
                            self.backend
                                .matvec_batch(&w_qkv_gate, &xb, &mut ssm_qkv_gate_all, batch)?;
                            self.backend
                                .matvec_batch(&w_ba, &xb, &mut ssm_ba_all, batch)?;
                        }
                        DeltaNetProjs::Split { qkv, gate, beta, alpha } => {
                            let w_qkv = self.gguf.tensor_from_handle(qkv);
                            let w_gate = self.gguf.tensor_from_handle(gate);
                            let w_beta = self.gguf.tensor_from_handle(beta);
                            let w_alpha = self.gguf.tensor_from_handle(alpha);
                            let (qkv_part, z_part) = ssm_qkv_gate_all.split_at_mut(batch * ssm_qkv_dim);
                            let (b_part, a_part) = ssm_ba_all.split_at_mut(batch * cfg.ssm_time_step_rank);
                            self.backend.matvec_batch(&w_qkv, &xb, qkv_part, batch)?;
                            self.backend.matvec_batch(&w_gate, &xb, z_part, batch)?;
                            self.backend.matvec_batch(&w_beta, &xb, b_part, batch)?;
                            self.backend.matvec_batch(&w_alpha, &xb, a_part, batch)?;
                        }
                    }

                    let st = kv.ssm[l]
                        .as_mut()
                        .ok_or_else(|| NkError::Backend("missing DeltaNet state".into()))?;
                    let conv_k = cfg.ssm_conv_kernel;
                    let hist_frames = conv_k.saturating_sub(1);
                    let d_state = cfg.ssm_state_size;
                    let n_k_heads = cfg.ssm_group_count;
                    let n_v_heads = cfg.ssm_time_step_rank;
                    let qk_dim = n_k_heads * d_state;
                    let q_scale = 1.0f32 / (d_state as f32).sqrt();
                    let s_stride = d_state * d_state;

                    for t in 0..batch {
                        let (qkv_in, z_gate, beta_sl, alpha_sl) = if is_split {
                            let qkv_off = t * ssm_qkv_dim;
                            let z_off = batch * ssm_qkv_dim + t * cfg.ssm_inner_size;
                            let b_off = t * n_v_heads;
                            let a_off = batch * n_v_heads + t * n_v_heads;
                            (
                                &ssm_qkv_gate_all[qkv_off..qkv_off + ssm_qkv_dim],
                                &ssm_qkv_gate_all[z_off..z_off + cfg.ssm_inner_size],
                                &ssm_ba_all[b_off..b_off + n_v_heads],
                                &ssm_ba_all[a_off..a_off + n_v_heads],
                            )
                        } else {
                            let qkv_gate_t = &ssm_qkv_gate_all[t * ssm_qkv_gate_dim..(t + 1) * ssm_qkv_gate_dim];
                            let ssm_ba = &ssm_ba_all[t * n_v_heads * 2..(t + 1) * n_v_heads * 2];
                            (
                                &qkv_gate_t[..ssm_qkv_dim],
                                &qkv_gate_t[ssm_qkv_dim..],
                                &ssm_ba[..n_v_heads],
                                &ssm_ba[n_v_heads..],
                            )
                        };
                        let ssm_out_buf = &mut ssm_out_all[t * cfg.ssm_inner_size..(t + 1) * cfg.ssm_inner_size];

                        for c in 0..ssm_qkv_dim {
                            let w_base = c * conv_k;
                            let mut acc = 0.0f32;
                            for f in 0..hist_frames {
                                acc += st.conv_hist[f * ssm_qkv_dim + c] * dn.conv1d[w_base + f];
                            }
                            acc += qkv_in[c] * dn.conv1d[w_base + hist_frames];
                            ssm_conv_out[c] = silu(acc);
                        }
                        if hist_frames > 0 {
                            if hist_frames > 1 {
                                st.conv_hist.copy_within(ssm_qkv_dim.., 0);
                            }
                            let last_off = (hist_frames - 1) * ssm_qkv_dim;
                            st.conv_hist[last_off..last_off + ssm_qkv_dim].copy_from_slice(qkv_in);
                        }

                        let (q_all, rest) = ssm_conv_out.split_at_mut(qk_dim);
                        let (k_all, v_all) = rest.split_at_mut(qk_dim);

                        for kh in 0..n_k_heads {
                            let qh = &mut q_all[kh * d_state..(kh + 1) * d_state];
                            let q_norm = (qh.iter().map(|&v| v * v).sum::<f32>() + cfg.rms_eps).sqrt();
                            let q_inv = q_scale / q_norm;
                            for val in qh.iter_mut() { *val *= q_inv; }

                            let kh_sl = &mut k_all[kh * d_state..(kh + 1) * d_state];
                            let k_norm = (kh_sl.iter().map(|&v| v * v).sum::<f32>() + cfg.rms_eps).sqrt();
                            let k_inv = 1.0f32 / k_norm;
                            for val in kh_sl.iter_mut() { *val *= k_inv; }
                        }

                        for vh in 0..n_v_heads {
                            let kh = vh % n_k_heads;
                            let qh = &q_all[kh * d_state..(kh + 1) * d_state];
                            let kh_sl = &k_all[kh * d_state..(kh + 1) * d_state];
                            let vh_sl = &v_all[vh * d_state..(vh + 1) * d_state];
                            let z_sl = &z_gate[vh * d_state..(vh + 1) * d_state];
                            let o_sl = &mut ssm_out_buf[vh * d_state..(vh + 1) * d_state];

                            let beta = sigmoid(beta_sl[vh]);
                            let alpha = alpha_sl[vh];
                            let decay = (dn.ssm_a[vh] * softplus(alpha + dn.ssm_dt_bias[vh])).exp();
                            let s_mat = &mut st.state[vh * s_stride..(vh + 1) * s_stride];

                            let mut ss = 0.0f32;
                            for row in 0..d_state {
                                let s_row = &mut s_mat[row * d_state..(row + 1) * d_state];
                                let mut v_pred = 0.0f32;
                                for col in 0..d_state {
                                    let decayed = s_row[col] * decay;
                                    s_row[col] = decayed;
                                    v_pred += decayed * kh_sl[col];
                                }
                                let delta = (vh_sl[row] - v_pred) * beta;
                                let mut out_val = 0.0f32;
                                for col in 0..d_state {
                                    let updated = s_row[col] + delta * kh_sl[col];
                                    s_row[col] = updated;
                                    out_val += updated * qh[col];
                                }
                                o_sl[row] = out_val;
                                ss += out_val * out_val;
                            }
                            let inv_rms = 1.0f32 / (ss / (d_state as f32) + cfg.rms_eps).sqrt();
                            for row in 0..d_state {
                                o_sl[row] = o_sl[row] * inv_rms * dn.ssm_norm[row] * silu(z_sl[row]);
                            }
                        }
                    }

                    self.backend.matvec_batch(&w_out, &ssm_out_all, &mut xb2, batch)?;
                }
            }

            for (xi, &o) in x.iter_mut().zip(xb2.iter()) {
                *xi += o;
            }

            // FFN block (batched GEMM across all `batch` tokens)
            for t in 0..batch {
                self.backend.rmsnorm(
                    &x[t * cfg.dim..(t + 1) * cfg.dim],
                    &lw.ffn_norm,
                    cfg.rms_eps,
                    &mut xb[t * cfg.dim..(t + 1) * cfg.dim],
                );
            }
            let w_gate = self.gguf.tensor_from_handle(&lw.w_gate);
            let w_up = self.gguf.tensor_from_handle(&lw.w_up);
            let w_down = self.gguf.tensor_from_handle(&lw.w_down);
            self.backend.matvec_batch(&w_gate, &xb, &mut ffn_gate, batch)?;
            self.backend.matvec_batch(&w_up, &xb, &mut ffn_up, batch)?;
            if cfg.arch == ModelArch::Gemma {
                self.backend.gelu_mul(&mut ffn_gate, &ffn_up);
            } else {
                self.backend.silu_mul(&mut ffn_gate, &ffn_up);
            }
            self.backend.matvec_batch(&w_down, &ffn_gate, &mut xb2, batch)?;
            for (xi, &o) in x.iter_mut().zip(xb2.iter()) {
                *xi += o;
            }
        }

        if let Some(logits) = logits_out {
            let out_weight = self.gguf.tensor_from_handle(&self.out_handle);
            if logits.len() == batch * cfg.vocab_size && batch > 1 {
                for t in 0..batch {
                    self.backend.rmsnorm(
                        &x[t * cfg.dim..(t + 1) * cfg.dim],
                        &self.output_norm,
                        cfg.rms_eps,
                        &mut xb[t * cfg.dim..(t + 1) * cfg.dim],
                    );
                }
                self.backend.matvec_batch(&out_weight, &xb, logits, batch)?;
            } else {
                let last_x = &x[(batch - 1) * cfg.dim..batch * cfg.dim];
                let last_xb = &mut xb[..cfg.dim];
                self.backend.rmsnorm(last_x, &self.output_norm, cfg.rms_eps, last_xb);
                self.backend.matvec(&out_weight, last_xb, logits)?;
            }
        }
        Ok(())
    }

    /// Generate up to `max_tokens`, invoking `on_token(text_piece)` for streaming output.
    pub fn generate<F>(
        &self,
        prompt: &str,
        max_tokens: usize,
        sampler_cfg: SamplerConfig,
        on_token: F,
    ) -> Result<GenerationStats>
    where
        F: FnMut(&str),
    {
        self.generate_with_progress(prompt, max_tokens, sampler_cfg, |_, _, _| {}, on_token)
    }

    /// Generate up to `max_tokens` with batched prefill, emitting both prefill progress
    /// `(done, total, tok_s)` and streamed tokens. Uses a fresh `ModelSessionCache`.
    pub fn generate_with_progress<P, F>(
        &self,
        prompt: &str,
        max_tokens: usize,
        sampler_cfg: SamplerConfig,
        on_prefill: P,
        on_token: F,
    ) -> Result<GenerationStats>
    where
        P: FnMut(usize, usize, f64),
        F: FnMut(&str),
    {
        let mut cache = ModelSessionCache::new(self);
        self.generate_with_cache(prompt, None, max_tokens, sampler_cfg, &mut cache, on_prefill, on_token)
    }

    /// Generate up to `max_tokens` reusing a persistent `ModelSessionCache` (KV + DeltaNet SSM)
    /// and batched CPU/GPU prefill. `checkpoint_prefix` (optional, e.g. system prompt text)
    /// is snapshotted once so new conversations or `/btw` skip re-prefilling system+tools.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_cache<P, F>(
        &self,
        prompt: &str,
        checkpoint_prefix: Option<&str>,
        max_tokens: usize,
        sampler_cfg: SamplerConfig,
        cache: &mut ModelSessionCache,
        mut on_prefill: P,
        mut on_token: F,
    ) -> Result<GenerationStats>
    where
        P: FnMut(usize, usize, f64),
        F: FnMut(&str),
    {
        let prompt_tokens = self.tokenizer.encode(prompt, true);
        if prompt_tokens.is_empty() {
            return Err(NkError::Tokenizer("prompt encoded to 0 tokens".into()));
        }
        let total_prompt = prompt_tokens.len();

        // Fast-path: Qwen4Exp GPU + Hybrid-CPU MoE runtime.
        if cache.qwen4.is_some() {
            return qwen4_runtime::generate_qwen4_with_cache(
                self,
                &prompt_tokens,
                checkpoint_prefix,
                max_tokens,
                sampler_cfg,
                cache,
                on_prefill,
                on_token,
            );
        }

        // Fast-path: 100% GPU-resident execution (VRAM KV/SSM cache, zero intermediate PCIe syncs).
        if cache.gpu.is_some() {
            return self.generate_with_gpu_cache(
                &prompt_tokens,
                checkpoint_prefix,
                max_tokens,
                sampler_cfg,
                cache,
                on_prefill,
                on_token,
            );
        }

        // Determine how many prefix tokens can be safely reused from live cache or system checkpoint.
        // If a previous turn underwent KV eviction (`cache.compacted`), skip live LCP reuse and
        // cleanly restore from the uncompacted `system_checkpoint` (or start fresh).
        let max_reusable = total_prompt.saturating_sub(1).min(cache.kv.max_seq.saturating_sub(1));
        let has_ssm = cache.kv.has_ssm();
        let lcp_live = if cache.compacted {
            0
        } else {
            common_prefix_len(&cache.cached_tokens, &prompt_tokens)
        };

        let live_reuse = if !has_ssm && lcp_live > 0 {
            lcp_live.min(max_reusable)
        } else if has_ssm
            && !cache.cached_tokens.is_empty()
            && lcp_live == cache.cached_tokens.len()
            && lcp_live <= max_reusable
        {
            lcp_live
        } else {
            0
        };
        let pool_best = cache.find_best_prefix_slot(&prompt_tokens, max_reusable, has_ssm);

        let reuse = if let Some((slot_idx, pool_reuse)) = pool_best
            && pool_reuse > live_reuse
        {
            let snap = cache.prefix_pool.remove(slot_idx);
            cache.kv.restore(&snap);
            cache.prefix_pool.push(snap); // Promote to MRU
            cache.compacted = false;
            cache.prefix_pool_hits += 1;
            pool_reuse
        } else if live_reuse > 0 {
            live_reuse
        } else {
            cache.kv.clear();
            cache.compacted = false;
            0
        };

        if reuse > 0 {
            cache.cache_hits += 1;
            cache.tokens_reused += reuse as u64;
        }

        // Optional system-prompt checkpoint boundary (if caller provided a system prefix).
        let checkpoint_len = checkpoint_prefix
            .map(|p| self.tokenizer.encode(p, true))
            .filter(|toks| {
                toks.len() >= 4
                    && toks.len() <= max_reusable
                    && prompt_tokens[..toks.len()] == toks[..]
            })
            .map(|toks| toks.len());
        let need_checkpoint = checkpoint_len.is_some_and(|cl| {
            cl > reuse
                && !cache
                    .prefix_pool
                    .iter()
                    .any(|s| s.tokens == prompt_tokens[..cl])
        });

        let mut logits = vec![0.0f32; self.config.vocab_size];
        let stop_seqs = sampler_cfg.stop.clone();
        let cancel_flag = sampler_cfg.cancel.clone();
        let is_cancelled = || {
            cancel_flag
                .as_ref()
                .is_some_and(|c| c.load(Ordering::Relaxed))
        };
        let mut json_grammar = if let Some(ref c) = sampler_cfg.grammar {
            grammar::GrammarState::try_from_constraint(c).ok()
        } else if sampler_cfg.json_mode {
            Some(grammar::GrammarState::Json(grammar::JsonGrammarState::new()))
        } else {
            None
        };
        let mut sampler = Sampler::new(sampler_cfg);
        let mut history = prompt_tokens.clone();

        const PREFILL_TILE: usize = 32;
        let max_seq = cache.kv.max_seq;
        let tile_budget = PREFILL_TILE.min((max_seq / 4).max(1));
        let obs_window = 32usize.min((max_seq / 4).max(2));
        let mut kv_compactions = 0usize;
        let mut kv_tokens_evicted = 0usize;

        let t_prefill = std::time::Instant::now();
        on_prefill(reuse, total_prompt, 0.0);

        let mut rope_cursor = reuse;
        let mut kv_cursor = reuse;
        let mut cancelled = false;
        while rope_cursor < total_prompt {
            if is_cancelled() {
                cancelled = true;
                break;
            }
            let mut tile_end = (rope_cursor + tile_budget).min(total_prompt);
            if need_checkpoint
                && let Some(cl) = checkpoint_len
                && rope_cursor < cl
                && tile_end > cl
            {
                tile_end = cl;
            }
            let slice_len = tile_end - rope_cursor;
            if kv_cursor + slice_len > max_seq {
                let (sinks, target) = kv_compaction_params(max_seq, slice_len);
                let evicted = cache.kv.compact_kv(kv_cursor, sinks, target);
                if evicted > 0 {
                    kv_cursor -= evicted;
                    kv_compactions += 1;
                    kv_tokens_evicted += evicted;
                    cache.kv_compactions += 1;
                    cache.kv_tokens_evicted += evicted as u64;
                    cache.compacted = true;
                }
            }
            let is_last = tile_end == total_prompt;
            let slice = &prompt_tokens[rope_cursor..tile_end];
            let record_imp = kv_cursor + slice.len() + obs_window >= max_seq;
            if slice.len() == 1 && is_last {
                self.forward_token_at(
                    slice[0],
                    kv_cursor,
                    rope_cursor,
                    record_imp,
                    &mut cache.kv,
                    &mut cache.arena,
                    &mut logits,
                )?;
            } else {
                self.forward_prefill_batch_at(
                    slice,
                    kv_cursor,
                    rope_cursor,
                    record_imp,
                    &mut cache.kv,
                    if is_last { Some(&mut logits) } else { None },
                )?;
            }
            kv_cursor += slice.len();
            rope_cursor = tile_end;
            if need_checkpoint && !cache.compacted && checkpoint_len == Some(rope_cursor) {
                let snap = cache.kv.snapshot(&prompt_tokens[..rope_cursor]);
                cache.insert_prefix_snapshot(snap);
            }
            let computed = rope_cursor - reuse;
            let elapsed = t_prefill.elapsed().as_secs_f64().max(0.001);
            on_prefill(rope_cursor, total_prompt, (computed as f64) / elapsed);
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let t_decode = std::time::Instant::now();
        let mut generated_tokens = 0usize;
        let mut full_text = String::new();
        let mut forwarded_tokens = prompt_tokens;

        if !cancelled {
            for _ in 0..max_tokens {
                if is_cancelled() {
                    cancelled = true;
                    break;
                }
                if let Some(ref g) = json_grammar {
                    g.mask_logits(&self.tokenizer, &mut logits);
                }
                let next_id = sampler.sample(&mut logits, &history);
                if self.tokenizer.is_stop_token(next_id) {
                    break;
                }
                let piece = self.tokenizer.decode_token(next_id);
                if let Some(ref mut g) = json_grammar {
                    g.feed_str(&piece);
                }
                full_text.push_str(&piece);
                if let Some(matched) = stop_seqs.iter().find(|s| !s.is_empty() && full_text.ends_with(s.as_str())) {
                    full_text.truncate(full_text.len() - matched.len());
                    break;
                }
                on_token(&piece);
                history.push(next_id);
                generated_tokens += 1;

                if kv_cursor >= max_seq {
                    let (sinks, target) = kv_compaction_params(max_seq, 1);
                    let evicted = cache.kv.compact_kv(kv_cursor, sinks, target);
                    if evicted == 0 {
                        break;
                    }
                    kv_cursor -= evicted;
                    kv_compactions += 1;
                    kv_tokens_evicted += evicted;
                    cache.kv_compactions += 1;
                    cache.kv_tokens_evicted += evicted as u64;
                    cache.compacted = true;
                }
                let record_imp = kv_cursor + obs_window >= max_seq;
                self.forward_token_at(
                    next_id,
                    kv_cursor,
                    rope_cursor,
                    record_imp,
                    &mut cache.kv,
                    &mut cache.arena,
                    &mut logits,
                )?;
                kv_cursor += 1;
                rope_cursor += 1;
                forwarded_tokens.push(next_id);
            }
        }
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        cache.cached_tokens = if cache.compacted || cancelled { Vec::new() } else { forwarded_tokens };

        Ok(GenerationStats {
            prompt_tokens: total_prompt,
            cached_prompt_tokens: reuse,
            generated_tokens,
            kv_compactions,
            kv_tokens_evicted,
            prefill_ms,
            decode_ms,
            text: full_text,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_with_gpu_cache<P, F>(
        &self,
        prompt_tokens: &[u32],
        checkpoint_prefix: Option<&str>,
        max_tokens: usize,
        sampler_cfg: SamplerConfig,
        cache: &mut ModelSessionCache,
        mut on_prefill: P,
        mut on_token: F,
    ) -> Result<GenerationStats>
    where
        P: FnMut(usize, usize, f64),
        F: FnMut(&str),
    {
        let total_prompt = prompt_tokens.len();
        let max_seq = self.config.max_seq_len;
        let max_reusable = total_prompt.saturating_sub(1).min(max_seq.saturating_sub(1));
        let has_ssm = cache.has_ssm_flag;
        let lcp_live = if cache.compacted {
            0
        } else {
            common_prefix_len(&cache.cached_tokens, prompt_tokens)
        };

        let gpu_st = cache
            .gpu
            .as_mut()
            .ok_or_else(|| NkError::Backend("missing GPU session state".into()))?;

        let reuse = if !has_ssm && lcp_live > 0 {
            lcp_live.min(max_reusable)
        } else if has_ssm
            && !cache.cached_tokens.is_empty()
            && lcp_live == cache.cached_tokens.len()
            && lcp_live <= max_reusable
        {
            lcp_live
        } else if let Some(ref snap) = gpu_st.system_checkpoint
            && !snap.tokens.is_empty()
            && snap.tokens.len() <= max_reusable
            && prompt_tokens[..snap.tokens.len()] == snap.tokens[..]
        {
            cache.compacted = false;
            gpu_st.restore_checkpoint()?
        } else {
            gpu_st.clear()?;
            cache.compacted = false;
            0
        };

        if reuse > 0 {
            cache.cache_hits += 1;
            cache.tokens_reused += reuse as u64;
        }

        let checkpoint_len = checkpoint_prefix
            .map(|p| self.tokenizer.encode(p, true))
            .filter(|toks| {
                toks.len() >= 16
                    && toks.len() <= max_reusable
                    && prompt_tokens[..toks.len()] == toks[..]
            })
            .map(|toks| toks.len());
        let need_checkpoint = checkpoint_len.is_some_and(|cl| {
            cl > reuse
                && gpu_st
                    .system_checkpoint
                    .as_ref()
                    .is_none_or(|s| s.tokens != prompt_tokens[..cl])
        });

        let mut logits = vec![0.0f32; self.config.vocab_size];
        let stop_seqs = sampler_cfg.stop.clone();
        let cancel_flag = sampler_cfg.cancel.clone();
        let is_cancelled = || {
            cancel_flag
                .as_ref()
                .is_some_and(|c| c.load(Ordering::Relaxed))
        };
        let mut json_grammar = if let Some(ref c) = sampler_cfg.grammar {
            grammar::GrammarState::try_from_constraint(c).ok()
        } else if sampler_cfg.json_mode {
            Some(grammar::GrammarState::Json(grammar::JsonGrammarState::new()))
        } else {
            None
        };
        let has_grammar = sampler_cfg.json_mode || sampler_cfg.grammar.is_some();
        let use_gpu_greedy = !has_grammar
            && sampler_cfg.temperature <= 1e-5
            && (sampler_cfg.repeat_penalty - 1.0).abs() <= 1e-4;
        let mut greedy_next_id = 0u32;
        let mut sampler = Sampler::new(sampler_cfg);
        let mut history = prompt_tokens.to_vec();

        let tile_budget = gpu_runtime::MAX_GPU_TILE.min((max_seq / 4).max(1));
        let obs_window = 32usize.min((max_seq / 4).max(2));
        let mut kv_compactions = 0usize;
        let mut kv_tokens_evicted = 0usize;

        let t_prefill = std::time::Instant::now();
        on_prefill(reuse, total_prompt, 0.0);

        let mut rope_cursor = reuse;
        let mut kv_cursor = reuse;
        let mut cancelled = false;
        while rope_cursor < total_prompt {
            if is_cancelled() {
                cancelled = true;
                break;
            }
            let mut tile_end = (rope_cursor + tile_budget).min(total_prompt);
            if need_checkpoint
                && let Some(cl) = checkpoint_len
                && rope_cursor < cl
                && tile_end > cl
            {
                tile_end = cl;
            }
            let slice_len = tile_end - rope_cursor;
            if kv_cursor + slice_len > max_seq {
                let (sinks, target) = kv_compaction_params(max_seq, slice_len);
                let evicted = gpu_st.compact_kv(kv_cursor, self.config.head_dim, sinks, target)?;
                if evicted > 0 {
                    kv_cursor -= evicted;
                    kv_compactions += 1;
                    kv_tokens_evicted += evicted;
                    cache.kv_compactions += 1;
                    cache.kv_tokens_evicted += evicted as u64;
                    cache.compacted = true;
                }
            }
            let is_last = tile_end == total_prompt;
            let record_imp = kv_cursor + slice_len + obs_window >= max_seq;
            gpu_runtime::forward_gpu_batch(
                self,
                &prompt_tokens[rope_cursor..tile_end],
                kv_cursor,
                rope_cursor,
                record_imp,
                gpu_st,
                if is_last && !use_gpu_greedy { Some(&mut logits) } else { None },
                if is_last && use_gpu_greedy { Some(&mut greedy_next_id) } else { None },
            )?;
            kv_cursor += slice_len;
            rope_cursor = tile_end;
            if need_checkpoint && !cache.compacted && checkpoint_len == Some(rope_cursor) {
                gpu_st.save_checkpoint(&prompt_tokens[..rope_cursor])?;
            }
            let computed = rope_cursor - reuse;
            let elapsed = t_prefill.elapsed().as_secs_f64().max(0.001);
            on_prefill(rope_cursor, total_prompt, (computed as f64) / elapsed);
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let t_decode = std::time::Instant::now();
        let mut generated_tokens = 0usize;
        let mut full_text = String::new();
        let mut forwarded_tokens = prompt_tokens.to_vec();

        if !cancelled {
            for _ in 0..max_tokens {
                if is_cancelled() {
                    cancelled = true;
                    break;
                }
                let next_id = if use_gpu_greedy {
                    greedy_next_id
                } else {
                    if let Some(ref g) = json_grammar {
                        g.mask_logits(&self.tokenizer, &mut logits);
                    }
                    sampler.sample(&mut logits, &history)
                };
                if self.tokenizer.is_stop_token(next_id) {
                    break;
                }
                let piece = self.tokenizer.decode_token(next_id);
                if let Some(ref mut g) = json_grammar {
                    g.feed_str(&piece);
                }
                full_text.push_str(&piece);
                if let Some(matched) = stop_seqs.iter().find(|s| !s.is_empty() && full_text.ends_with(s.as_str())) {
                    full_text.truncate(full_text.len() - matched.len());
                    break;
                }
                on_token(&piece);
                history.push(next_id);
                generated_tokens += 1;

                if kv_cursor >= max_seq {
                    let (sinks, target) = kv_compaction_params(max_seq, 1);
                    let evicted = gpu_st.compact_kv(kv_cursor, self.config.head_dim, sinks, target)?;
                    if evicted == 0 {
                        break;
                    }
                    kv_cursor -= evicted;
                    kv_compactions += 1;
                    kv_tokens_evicted += evicted;
                    cache.kv_compactions += 1;
                    cache.kv_tokens_evicted += evicted as u64;
                    cache.compacted = true;
                }
                let record_imp = kv_cursor + obs_window >= max_seq;
                gpu_runtime::forward_gpu_batch(
                    self,
                    &[next_id],
                    kv_cursor,
                    rope_cursor,
                    record_imp,
                    gpu_st,
                    if use_gpu_greedy { None } else { Some(&mut logits) },
                    if use_gpu_greedy { Some(&mut greedy_next_id) } else { None },
                )?;
                kv_cursor += 1;
                rope_cursor += 1;
                forwarded_tokens.push(next_id);
            }
        }
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        cache.cached_tokens = if cache.compacted || cancelled { Vec::new() } else { forwarded_tokens };

        Ok(GenerationStats {
            prompt_tokens: total_prompt,
            cached_prompt_tokens: reuse,
            generated_tokens,
            kv_compactions,
            kv_tokens_evicted,
            prefill_ms,
            decode_ms,
            text: full_text,
        })
    }
}

#[derive(Debug, Clone)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub cached_prompt_tokens: usize,
    pub generated_tokens: usize,
    pub kv_compactions: usize,
    pub kv_tokens_evicted: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub text: String,
}

impl GenerationStats {
    pub fn prefill_tok_s(&self) -> f64 {
        let computed = self.prompt_tokens.saturating_sub(self.cached_prompt_tokens);
        if self.prefill_ms > 0.0 {
            (computed as f64) / (self.prefill_ms / 1000.0)
        } else {
            0.0
        }
    }

    pub fn decode_tok_s(&self) -> f64 {
        if self.decode_ms > 0.0 {
            (self.generated_tokens as f64) / (self.decode_ms / 1000.0)
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nk_backend::BackendInfo;
    use nk_core::quant::{dequantize_row, vec_dot_scalar};
    use nk_core::TensorView;

    #[derive(Debug)]
    pub(crate) struct ScalarTestBackend;

    impl ComputeBackend for ScalarTestBackend {
        fn info(&self) -> BackendInfo {
            BackendInfo { name: "test", device: "scalar".into(), simd_isa: "scalar", threads: 1 }
        }
        fn matvec(&self, w: &TensorView<'_>, x: &[f32], out: &mut [f32]) -> Result<()> {
            let stride = w.row_bytes()?;
            for (r, slot) in out.iter_mut().enumerate() {
                *slot = vec_dot_scalar(w.dtype, &w.data[r * stride..(r + 1) * stride], x)?;
            }
            Ok(())
        }
        fn rmsnorm(&self, x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
            let ss: f32 = x.iter().map(|v| v * v).sum();
            let inv = 1.0 / (ss / (x.len() as f32) + eps).sqrt();
            for ((o, &xv), &wv) in out.iter_mut().zip(x.iter()).zip(w.iter()) {
                *o = xv * inv * wv;
            }
        }
        fn rope(&self, vec: &mut [f32], p: RopeParams) {
            let half = p.rot_dim / 2;
            for i in 0..half {
                let freq = 1.0 / p.freq_base.powf((2 * i) as f32 / (p.rot_dim as f32));
                let (s, c) = ((p.pos as f32) * freq).sin_cos();
                for h in 0..p.n_heads {
                    let b = h * p.head_dim + 2 * i;
                    let (x0, x1) = (vec[b], vec[b + 1]);
                    vec[b] = x0 * c - x1 * s;
                    vec[b + 1] = x0 * s + x1 * c;
                }
            }
        }
        fn silu_mul(&self, gate: &mut [f32], up: &[f32]) {
            for (g, &u) in gate.iter_mut().zip(up.iter()) {
                *g = (*g / (1.0 + (-*g).exp())) * u;
            }
        }
        fn gelu_mul(&self, gate: &mut [f32], up: &[f32]) {
            self.silu_mul(gate, up);
        }
        fn softmax(&self, x: &mut [f32]) {
            let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut s = 0.0;
            for v in x.iter_mut() { *v = (*v - m).exp(); s += *v; }
            for v in x.iter_mut() { *v /= s; }
        }
        fn embed_lookup(&self, embd: &TensorView<'_>, token_id: usize, out: &mut [f32]) -> Result<()> {
            dequantize_row(embd.dtype, embd.row_slice(token_id)?, out)
        }
    }

    #[test]
    fn batched_prefill_and_prefix_cache_match_single_token() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/tiny_llama_f32.gguf");
        if !path.exists() {
            return;
        }
        let model = TransformerModel::load_path(&path, Arc::new(ScalarTestBackend)).unwrap();
        let tokens = [1u32, 2, 3, 4, 5, 6];

        // Reference: single-token forward_token
        let mut kv_ref = model.new_kv_cache();
        let mut arena = model.new_scratch_arena();
        let mut logits_ref = vec![0.0f32; model.config.vocab_size];
        for (pos, &tok) in tokens.iter().enumerate() {
            model.forward_token(tok, pos, &mut kv_ref, &mut arena, &mut logits_ref).unwrap();
        }

        // Batched prefill
        let mut kv_bat = model.new_kv_cache();
        let mut logits_bat = vec![0.0f32; model.config.vocab_size];
        model.forward_prefill_batch(&tokens, 0, &mut kv_bat, Some(&mut logits_bat)).unwrap();

        for (i, (&a, &b)) in logits_ref.iter().zip(logits_bat.iter()).enumerate() {
            assert!((a - b).abs() < 1e-4, "logit mismatch at {i}: {a} vs {b}");
        }

        // Prefix cache reuse on second turn with shared prefix (tiny fixture vocab has "a" and "b")
        let mut cache = ModelSessionCache::new(&model);
        let cfg = SamplerConfig { temperature: 0.0, ..Default::default() };
        let s1 = model.generate_with_cache("ab", None, 2, cfg.clone(), &mut cache, |_, _, _| {}, |_| {}).unwrap();
        assert_eq!(s1.cached_prompt_tokens, 0);
        let s2 = model.generate_with_cache("abab", None, 2, cfg, &mut cache, |_, _, _| {}, |_| {}).unwrap();
        assert!(s2.cached_prompt_tokens > 0, "expected prefix cache hit on shared prefix");
        assert_eq!(cache.cache_hits, 1);
    }

    #[test]
    fn kv_compaction_attention_sink_heavy_hitter_and_streaming_past_max_seq() {
        // 1. Verify Attention-Sink + Heavy-Hitter + Recent Window selection invariants
        let mut imp = vec![0.01f32; 100];
        imp[25] = 9.5; // Heavy hitter #1
        imp[42] = 7.2; // Heavy hitter #2
        let keep = select_kv_keep_indices(&imp, 100, 4, 24);
        assert_eq!(keep.len(), 24);
        // Strictly ascending chronological order
        assert!(keep.windows(2).all(|w| w[0] < w[1]));
        // Attention sinks 0..4 preserved
        assert_eq!(&keep[..4], &[0, 1, 2, 3]);
        // Heavy hitters 25 and 42 preserved — plus SnapKV 1D max-pool preserves immediate neighbors 24 & 26!
        assert!(keep.contains(&25) && keep.contains(&42), "heavy hitters missing: {keep:?}");
        assert!(
            keep.contains(&24) && keep.contains(&26),
            "SnapKV neighborhood pooling should retain coherent span around spike 25: {keep:?}"
        );
        // Recent tail preserved
        assert_eq!(*keep.last().unwrap(), 99);

        // 2. End-to-end streaming past `max_seq` on tiny_llama_f32.gguf without bounds error
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/tiny_llama_f32.gguf");
        if !path.exists() {
            return;
        }
        let mut model = TransformerModel::load_path(&path, Arc::new(ScalarTestBackend)).unwrap();
        model.config.max_seq_len = 16; // Artificially tight KV buffer to force multiple compactions
        let mut cache = ModelSessionCache::new(&model);
        let cfg = SamplerConfig { temperature: 0.0, ..Default::default() };
        let long_prompt = "ab".repeat(18); // > 16 tokens!
        let stats = model
            .generate_with_cache(&long_prompt, None, 10, cfg, &mut cache, |_, _, _| {}, |_| {})
            .unwrap();
        assert!(
            stats.kv_compactions >= 1 && stats.kv_tokens_evicted > 0,
            "expected KV compaction past max_seq=16, got {stats:?}"
        );
        assert!(cache.kv_compactions >= 1 && cache.kv_tokens_evicted > 0);
    }

    #[test]
    fn test_cpu_q8_kv_cache_parity_and_memory() {
        // Verify Q8_0 per-head dot/axpy accuracy vs F32 reference
        let q: Vec<f32> = (0..64).map(|i| ((i as f32 * 0.37).sin()) * 1.5).collect();
        let k: Vec<f32> = (0..64).map(|i| ((i as f32 * 0.21).cos()) * 2.0).collect();
        let v: Vec<f32> = (0..64).map(|i| ((i as f32 * 0.13).sin()) * 1.2).collect();
        let mut k_q8 = vec![0i8; 64];
        let mut v_q8 = vec![0i8; 64];
        let k_sc = quantize_head_q8(&k, &mut k_q8);
        let v_sc = quantize_head_q8(&v, &mut v_q8);
        let dot_ref: f32 = q.iter().zip(k.iter()).map(|(a, b)| a * b).sum();
        let dot_q8 = dot_q8_head(&q, &k_q8, k_sc);
        assert!(
            (dot_ref - dot_q8).abs() < 0.15,
            "Q8_0 dot drift too large: ref={dot_ref} q8={dot_q8}"
        );
        let mut out_q8 = vec![0.0f32; 64];
        axpy_q8_head(&mut out_q8, &v_q8, 0.75 * v_sc);
        let max_v_err = out_q8
            .iter()
            .zip(v.iter())
            .map(|(a, &b)| (a - 0.75 * b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_v_err < 0.02, "Q8_0 axpy drift too large: {max_v_err}");

        // Verify KvCache heap footprint matches ModelConfig::kv_bytes_per_token() exactly (~3.7x smaller than F32)
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/tiny_llama_f32.gguf");
        if !path.exists() {
            return;
        }
        let model = TransformerModel::load_path(&path, Arc::new(ScalarTestBackend)).unwrap();
        let kv = model.new_kv_cache();
        assert_eq!(
            kv.kv_memory_bytes(),
            model.config.max_seq_len * model.config.kv_bytes_per_token(),
            "CPU Q8_0 KvCache bytes must match ModelConfig::kv_bytes_per_token()"
        );
    }

    #[test]
    fn multi_slot_prefix_tree_reuses_interleaved_conversations() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/tiny_llama_f32.gguf");
        if !path.exists() {
            return;
        }
        let model = TransformerModel::load_path(&path, Arc::new(ScalarTestBackend)).unwrap();
        let mut cache = ModelSessionCache::new(&model);
        let cfg = SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        };

        // Turn 1: Conversation A with system prefix A
        let sys_a = "aaaaaabbbbbb";
        let _ = model
            .generate_with_cache("aaaaaabbbbbbab", Some(sys_a), 2, cfg.clone(), &mut cache, |_, _, _| {}, |_| {})
            .unwrap();
        // Turn 2: Conversation B with completely different system prefix B
        let sys_b = "bbbbbbaaaaaa";
        let _ = model
            .generate_with_cache("bbbbbbaaaaaaba", Some(sys_b), 2, cfg.clone(), &mut cache, |_, _, _| {}, |_| {})
            .unwrap();
        assert_eq!(cache.prefix_slot_count(), 2, "both prefix slots should be retained");

        // Turn 3: Return to Conversation A -> MUST hit prefix pool slot A without re-prefilling sys_a!
        let stats_a2 = model
            .generate_with_cache("aaaaaabbbbbbaa", Some(sys_a), 2, cfg, &mut cache, |_, _, _| {}, |_| {})
            .unwrap();
        assert!(
            stats_a2.cached_prompt_tokens >= 4 && cache.prefix_pool_hits >= 1,
            "expected multi-slot prefix pool hit on interleaved conv A, got cached={} pool_hits={}",
            stats_a2.cached_prompt_tokens,
            cache.prefix_pool_hits
        );
    }

    #[test]
    fn multimodal_image_embeddings_attend_into_llm_logits() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/tiny_llama_f32.gguf");
        if !path.exists() {
            return;
        }
        let model = TransformerModel::load_path(&path, Arc::new(ScalarTestBackend)).unwrap();
        let dim = model.config.dim;
        let vocab = model.config.vocab_size;

        let run_with_visual = |scale: f32| -> Vec<f32> {
            let mut cache = ModelSessionCache::new(&model);
            let vis: Vec<f32> = (0..(3 * dim)).map(|i| ((i as f32) * 0.13).sin() * scale).collect();
            let next_pos = model
                .inject_image_embeddings(&vis, 0, &mut cache.kv, &mut cache.arena)
                .unwrap();
            assert_eq!(next_pos, 3);
            let mut logits = vec![0.0f32; vocab];
            model
                .forward_token(1, next_pos, &mut cache.kv, &mut cache.arena, &mut logits)
                .unwrap();
            logits
        };

        let l1 = run_with_visual(0.5);
        let l2 = run_with_visual(-1.5);
        assert!(l1.iter().all(|v| v.is_finite()));
        assert!(l2.iter().all(|v| v.is_finite()));
        let max_diff = l1
            .iter()
            .zip(l2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff > 1e-4, "visual embeddings must influence subsequent LLM logits (diff={max_diff})");
    }
}
