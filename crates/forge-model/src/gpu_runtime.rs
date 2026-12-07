//! GPU-resident Transformer & Hybrid DeltaNet SSM execution engine and VRAM KV/SSM prefix cache.
//! Keeps all activations, 1D norms/biases, quantized 2D weights, KV caches, and DeltaNet states
//! resident in GPU VRAM so an entire 32-layer forward pass executes with ZERO intermediate PCIe syncs.

use std::sync::Arc;

use forge_backend::{
    ComputeBackend, DeviceBuf, GpuAttnParams, GpuBackend, GpuDeltaNetParams, RopeParams,
};
use forge_core::{DType, ForgeError, Result};

use crate::{LayerMixer, ModelArch, TransformerModel};

pub const MAX_GPU_TILE: usize = 32;

fn gpu_dtype_supported(dt: DType) -> bool {
    matches!(
        dt,
        DType::F32 | DType::F16 | DType::Q8_0 | DType::Q4_0 | DType::Q4K | DType::Q6K
    )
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

/// Pre-uploaded 1D norm/bias/SSM vectors in VRAM (quantized 2D weights are cached in `GpuBackend`).
pub(crate) struct GpuModelWeights {
    backend: Arc<dyn ComputeBackend>,
    layers: Vec<GpuLayerWeights>,
    output_norm: DeviceBuf,
}

impl std::fmt::Debug for GpuModelWeights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuModelWeights")
            .field("layers", &self.layers.len())
            .finish()
    }
}

impl GpuModelWeights {
    pub(crate) fn try_build(model: &TransformerModel) -> Option<Self> {
        let gpu = model.backend.as_gpu()?;
        let cfg = &model.config;
        if cfg.max_seq_len > 4096 || cfg.head_dim > 256 || cfg.ssm_state_size > 256 {
            return None;
        }
        // Verify every 2D projection weight uses a GPU-supported quantization format.
        let out_tv = model.gguf.tensor_from_handle(&model.out_handle);
        if !gpu_dtype_supported(out_tv.dtype) {
            return None;
        }
        for lw in &model.layers {
            for h in [&lw.w_gate, &lw.w_up, &lw.w_down] {
                if !gpu_dtype_supported(model.gguf.tensor_from_handle(h).dtype) {
                    return None;
                }
            }
            match &lw.mixer {
                LayerMixer::Attention(att) => {
                    for h in [&att.wq, &att.wk, &att.wv, &att.wo] {
                        if !gpu_dtype_supported(model.gguf.tensor_from_handle(h).dtype) {
                            return None;
                        }
                    }
                }
                LayerMixer::DeltaNet(dn) => {
                    for h in [&dn.qkv_gate, &dn.beta_alpha, &dn.ssm_out] {
                        if !gpu_dtype_supported(model.gguf.tensor_from_handle(h).dtype) {
                            return None;
                        }
                    }
                }
            }
        }

        // Upload 1D vectors and pre-upload all 2D quantized weight matrices into GDDR7 VRAM once.
        let mut layers = Vec::with_capacity(model.layers.len());
        for lw in &model.layers {
            let attn_norm = upload_vec(gpu, &lw.attn_norm).ok()?;
            let ffn_norm = upload_vec(gpu, &lw.ffn_norm).ok()?;
            let mixer = match &lw.mixer {
                LayerMixer::Attention(att) => {
                    gpu.preupload_weight(&model.gguf.tensor_from_handle(&att.wq)).ok()?;
                    gpu.preupload_weight(&model.gguf.tensor_from_handle(&att.wk)).ok()?;
                    gpu.preupload_weight(&model.gguf.tensor_from_handle(&att.wv)).ok()?;
                    gpu.preupload_weight(&model.gguf.tensor_from_handle(&att.wo)).ok()?;
                    GpuLayerMixer::Attention(GpuAttnNorms {
                        q_bias: upload_opt_vec(gpu, att.q_bias.as_deref()).ok()?,
                        k_bias: upload_opt_vec(gpu, att.k_bias.as_deref()).ok()?,
                        v_bias: upload_opt_vec(gpu, att.v_bias.as_deref()).ok()?,
                        q_norm: upload_opt_vec(gpu, att.q_norm.as_deref()).ok()?,
                        k_norm: upload_opt_vec(gpu, att.k_norm.as_deref()).ok()?,
                    })
                }
                LayerMixer::DeltaNet(dn) => {
                    gpu.preupload_weight(&model.gguf.tensor_from_handle(&dn.qkv_gate)).ok()?;
                    gpu.preupload_weight(&model.gguf.tensor_from_handle(&dn.beta_alpha)).ok()?;
                    gpu.preupload_weight(&model.gguf.tensor_from_handle(&dn.ssm_out)).ok()?;
                    GpuLayerMixer::DeltaNet(GpuDeltaNetNorms {
                        conv1d: upload_vec(gpu, &dn.conv1d).ok()?,
                        ssm_a: upload_vec(gpu, &dn.ssm_a).ok()?,
                        ssm_dt_bias: upload_vec(gpu, &dn.ssm_dt_bias).ok()?,
                        ssm_norm: upload_vec(gpu, &dn.ssm_norm).ok()?,
                    })
                }
            };
            gpu.preupload_weight(&model.gguf.tensor_from_handle(&lw.w_gate)).ok()?;
            gpu.preupload_weight(&model.gguf.tensor_from_handle(&lw.w_up)).ok()?;
            gpu.preupload_weight(&model.gguf.tensor_from_handle(&lw.w_down)).ok()?;
            layers.push(GpuLayerWeights {
                attn_norm,
                ffn_norm,
                mixer,
            });
        }
        gpu.preupload_weight(&out_tv).ok()?;
        let output_norm = upload_vec(gpu, &model.output_norm).ok()?;

        Some(Self {
            backend: Arc::clone(&model.backend),
            layers,
            output_norm,
        })
    }
}

impl Drop for GpuModelWeights {
    fn drop(&mut self) {
        if let Some(gpu) = self.backend.as_gpu() {
            let _ = gpu.free_buf(self.output_norm);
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

/// Compact VRAM prefix snapshot for instant (`<0.1 ms`) D2D system-prompt checkpoint restoration.
pub(crate) struct GpuPrefixSnapshot {
    backend: Arc<dyn ComputeBackend>,
    pub(crate) tokens: Vec<u32>,
    kv_len: usize,
    kv_dim: usize,
    k: Vec<DeviceBuf>,
    v: Vec<DeviceBuf>,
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
            for &b in &self.k { let _ = gpu.free_buf(b); }
            for &b in &self.v { let _ = gpu.free_buf(b); }
            for s in self.ssm.iter().flatten() {
                let _ = gpu.free_buf(s.conv_hist);
                let _ = gpu.free_buf(s.state);
            }
        }
    }
}

/// Full GPU-resident session state (VRAM KV cache, VRAM DeltaNet states, and persistent scratch buffers).
pub(crate) struct GpuSessionState {
    backend: Arc<dyn ComputeBackend>,
    max_seq: usize,
    kv_dim: usize,
    k: Vec<DeviceBuf>,
    v: Vec<DeviceBuf>,
    ssm: Vec<Option<GpuDeltaNetState>>,
    // Reusable VRAM scratch buffers sized for up to `MAX_GPU_TILE` tokens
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

        let mut k = Vec::with_capacity(cfg.n_layers);
        let mut v = Vec::with_capacity(cfg.n_layers);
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
                    k.push(gpu.alloc_f32(cfg.max_seq_len * kv_dim).ok()?);
                    v.push(gpu.alloc_f32(cfg.max_seq_len * kv_dim).ok()?);
                    ssm.push(None);
                }
                LayerMixer::DeltaNet(_) => {
                    has_ssm = true;
                    k.push(DeviceBuf::NULL);
                    v.push(DeviceBuf::NULL);
                    ssm.push(Some(GpuDeltaNetState {
                        conv_hist: gpu.alloc_f32(conv_hist_len).ok()?,
                        conv_hist_len,
                        state: gpu.alloc_f32(state_len).ok()?,
                        state_len,
                    }));
                }
            }
        }

        let b = MAX_GPU_TILE;
        Some(Self {
            backend: Arc::clone(&model.backend),
            max_seq: cfg.max_seq_len,
            kv_dim,
            k,
            v,
            ssm,
            d_x: gpu.alloc_f32(b * cfg.dim).ok()?,
            d_xb: gpu.alloc_f32(b * cfg.dim).ok()?,
            d_xb2: gpu.alloc_f32(b * cfg.dim).ok()?,
            d_q_raw: if has_gated_q { gpu.alloc_f32(b * q_dim * 2).ok()? } else { DeviceBuf::NULL },
            d_q: if has_attn { gpu.alloc_f32(b * q_dim).ok()? } else { DeviceBuf::NULL },
            d_q_gate: if has_gated_q { gpu.alloc_f32(b * q_dim).ok()? } else { DeviceBuf::NULL },
            d_k: if has_attn { gpu.alloc_f32(b * kv_dim).ok()? } else { DeviceBuf::NULL },
            d_v: if has_attn { gpu.alloc_f32(b * kv_dim).ok()? } else { DeviceBuf::NULL },
            d_attn_out: if has_attn { gpu.alloc_f32(b * q_dim).ok()? } else { DeviceBuf::NULL },
            d_ffn_gate: gpu.alloc_f32(b * cfg.hidden_dim).ok()?,
            d_ffn_up: gpu.alloc_f32(b * cfg.hidden_dim).ok()?,
            d_ssm_qkv_gate: if has_ssm { gpu.alloc_f32(b * ssm_qkv_gate_dim).ok()? } else { DeviceBuf::NULL },
            d_ssm_ba: if has_ssm { gpu.alloc_f32(b * cfg.ssm_time_step_rank * 2).ok()? } else { DeviceBuf::NULL },
            d_ssm_conv: if has_ssm { gpu.alloc_f32(b * ssm_qkv_dim).ok()? } else { DeviceBuf::NULL },
            d_ssm_out: if has_ssm { gpu.alloc_f32(b * cfg.ssm_inner_size).ok()? } else { DeviceBuf::NULL },
            d_logits: gpu.alloc_f32(cfg.vocab_size).ok()?,
            host_x: vec![0.0f32; b * cfg.dim],
            system_checkpoint: None,
        })
    }

    pub(crate) fn clear(&mut self) -> Result<()> {
        let Some(gpu) = self.backend.as_gpu() else {
            return Ok(());
        };
        let kv_floats = self.max_seq * self.kv_dim;
        for &buf in &self.k {
            if buf.0 != 0 {
                gpu.zero_f32(buf, kv_floats)?;
            }
        }
        for &buf in &self.v {
            if buf.0 != 0 {
                gpu.zero_f32(buf, kv_floats)?;
            }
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
        let span = len * self.kv_dim;
        let mut k_snap = Vec::with_capacity(self.k.len());
        let mut v_snap = Vec::with_capacity(self.v.len());
        let mut ssm_snap = Vec::with_capacity(self.ssm.len());

        for l in 0..self.k.len() {
            if self.k[l].0 != 0 {
                let kb = gpu.alloc_f32(span)?;
                let vb = gpu.alloc_f32(span)?;
                gpu.copy_d2d_f32(kb, 0, self.k[l], 0, span)?;
                gpu.copy_d2d_f32(vb, 0, self.v[l], 0, span)?;
                k_snap.push(kb);
                v_snap.push(vb);
                ssm_snap.push(None);
            } else {
                k_snap.push(DeviceBuf::NULL);
                v_snap.push(DeviceBuf::NULL);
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
            k: k_snap,
            v: v_snap,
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
        let span = snap.kv_len * snap.kv_dim;
        for l in 0..self.k.len() {
            if self.k[l].0 != 0 && snap.k[l].0 != 0 {
                gpu.copy_d2d_f32(self.k[l], 0, snap.k[l], 0, span)?;
                gpu.copy_d2d_f32(self.v[l], 0, snap.v[l], 0, span)?;
            }
            if let (Some(dst), Some(src)) = (&self.ssm[l], &snap.ssm[l]) {
                gpu.copy_d2d_f32(dst.conv_hist, 0, src.conv_hist, 0, dst.conv_hist_len)?;
                gpu.copy_d2d_f32(dst.state, 0, src.state, 0, dst.state_len)?;
            }
        }
        Ok(snap.tokens.len())
    }
}

impl Drop for GpuSessionState {
    fn drop(&mut self) {
        if let Some(gpu) = self.backend.as_gpu() {
            for &b in &self.k { let _ = gpu.free_buf(b); }
            for &b in &self.v { let _ = gpu.free_buf(b); }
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

/// Execute `tokens` (`1..=MAX_GPU_TILE`) starting at `start_pos` 100% inside GPU VRAM.
/// Performs ONE tiny HtoD upload for embeddings, ZERO intermediate host syncs across all layers,
/// and ONE DtoH download ONLY when `logits_out` is `Some`.
pub(crate) fn forward_gpu_batch(
    model: &TransformerModel,
    tokens: &[u32],
    start_pos: usize,
    st: &mut GpuSessionState,
    logits_out: Option<&mut [f32]>,
) -> Result<()> {
    let batch = tokens.len();
    if batch == 0 {
        return Ok(());
    }
    if batch > MAX_GPU_TILE {
        return Err(ForgeError::Bounds(format!(
            "GPU batch {batch} exceeds MAX_GPU_TILE {MAX_GPU_TILE}"
        )));
    }
    if start_pos + batch > st.max_seq {
        return Err(ForgeError::Bounds(format!(
            "GPU position {}..{} exceeds max_seq {}",
            start_pos,
            start_pos + batch,
            st.max_seq
        )));
    }

    let gpu = model
        .backend
        .as_gpu()
        .ok_or_else(|| ForgeError::Backend("missing GPU backend".into()))?;
    let gw = model
        .gpu_weights
        .as_ref()
        .ok_or_else(|| ForgeError::Backend("missing GPU weights".into()))?;
    let cfg = &model.config;
    let q_dim = cfg.n_heads * cfg.head_dim;
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;
    let ssm_qkv_dim = cfg.ssm_qkv_dim();
    let ssm_qkv_gate_dim = ssm_qkv_dim + cfg.ssm_inner_size;

    // 1. Embed `tokens` into small staging buffer and upload ONCE to `d_x`.
    let embd = model.gguf.tensor_from_handle(&model.embd_handle);
    let gemma_scale = (cfg.dim as f32).sqrt();
    for (t, &tok) in tokens.iter().enumerate() {
        let dst = &mut st.host_x[t * cfg.dim..(t + 1) * cfg.dim];
        model.backend.embed_lookup(&embd, tok as usize, dst)?;
        if cfg.arch == ModelArch::Gemma {
            for v in dst.iter_mut() {
                *v *= gemma_scale;
            }
        }
    }
    gpu.upload_f32(st.d_x, &st.host_x[..batch * cfg.dim])?;

    // 2. Enqueue all transformer / DeltaNet layers asynchronously on GPU (ZERO syncs!).
    for (l, (lw, glw)) in model.layers.iter().zip(gw.layers.iter()).enumerate() {
        gpu.gpu_rmsnorm(st.d_x, glw.attn_norm, st.d_xb, batch, cfg.dim, cfg.rms_eps)?;

        match (&lw.mixer, &glw.mixer) {
            (LayerMixer::Attention(att), GpuLayerMixer::Attention(gatt)) => {
                let wq = model.gguf.tensor_from_handle(&att.wq);
                let wk = model.gguf.tensor_from_handle(&att.wk);
                let wv = model.gguf.tensor_from_handle(&att.wv);
                let wo = model.gguf.tensor_from_handle(&att.wo);

                if att.gated_q {
                    gpu.gpu_matvec(&wq, st.d_xb, st.d_q_raw, batch)?;
                    gpu.gpu_split_gated_q(st.d_q_raw, st.d_q, st.d_q_gate, batch, cfg.n_heads, cfg.head_dim)?;
                } else {
                    gpu.gpu_matvec(&wq, st.d_xb, st.d_q, batch)?;
                }
                gpu.gpu_matvec(&wk, st.d_xb, st.d_k, batch)?;
                gpu.gpu_matvec(&wv, st.d_xb, st.d_v, batch)?;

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

                gpu.gpu_rope(
                    st.d_q,
                    batch,
                    RopeParams {
                        n_heads: cfg.n_heads,
                        head_dim: cfg.head_dim,
                        rot_dim: cfg.rot_dim,
                        pos: start_pos,
                        freq_base: cfg.rope_freq_base,
                        neox: cfg.neox_rope,
                    },
                )?;
                gpu.gpu_rope(
                    st.d_k,
                    batch,
                    RopeParams {
                        n_heads: cfg.n_kv_heads,
                        head_dim: cfg.head_dim,
                        rot_dim: cfg.rot_dim,
                        pos: start_pos,
                        freq_base: cfg.rope_freq_base,
                        neox: cfg.neox_rope,
                    },
                )?;

                gpu.gpu_attn_gqa_kv(
                    st.d_q,
                    st.d_k,
                    st.d_v,
                    st.k[l],
                    st.v[l],
                    att.gated_q.then_some(st.d_q_gate),
                    st.d_attn_out,
                    GpuAttnParams {
                        n_heads: cfg.n_heads,
                        n_kv_heads: cfg.n_kv_heads,
                        head_dim: cfg.head_dim,
                        start_pos,
                        batch,
                    },
                )?;

                gpu.gpu_matvec(&wo, st.d_attn_out, st.d_xb2, batch)?;
            }
            (LayerMixer::DeltaNet(dn), GpuLayerMixer::DeltaNet(gdn)) => {
                let w_qkv_gate = model.gguf.tensor_from_handle(&dn.qkv_gate);
                let w_ba = model.gguf.tensor_from_handle(&dn.beta_alpha);
                let w_out = model.gguf.tensor_from_handle(&dn.ssm_out);

                gpu.gpu_matvec(&w_qkv_gate, st.d_xb, st.d_ssm_qkv_gate, batch)?;
                gpu.gpu_matvec(&w_ba, st.d_xb, st.d_ssm_ba, batch)?;

                let ssm_st = st.ssm[l]
                    .as_ref()
                    .ok_or_else(|| ForgeError::Backend("missing GPU DeltaNet state".into()))?;
                let params = GpuDeltaNetParams {
                    qkv_dim: ssm_qkv_dim,
                    qkv_gate_stride: ssm_qkv_gate_dim,
                    conv_k: cfg.ssm_conv_kernel,
                    n_k_heads: cfg.ssm_group_count,
                    n_v_heads: cfg.ssm_time_step_rank,
                    d_state: cfg.ssm_state_size,
                    batch,
                    eps: cfg.rms_eps,
                };
                gpu.gpu_deltanet_step(
                    st.d_ssm_qkv_gate,
                    st.d_ssm_ba,
                    gdn.conv1d,
                    gdn.ssm_a,
                    gdn.ssm_dt_bias,
                    gdn.ssm_norm,
                    ssm_st.conv_hist,
                    st.d_ssm_conv,
                    ssm_st.state,
                    st.d_ssm_out,
                    params,
                )?;

                gpu.gpu_matvec(&w_out, st.d_ssm_out, st.d_xb2, batch)?;
            }
            _ => return Err(ForgeError::Backend("layer mixer mismatch".into())),
        }

        gpu.gpu_add_inplace(st.d_x, st.d_xb2, batch * cfg.dim)?;

        // FFN block (100% GPU-resident)
        gpu.gpu_rmsnorm(st.d_x, glw.ffn_norm, st.d_xb, batch, cfg.dim, cfg.rms_eps)?;
        let w_gate = model.gguf.tensor_from_handle(&lw.w_gate);
        let w_up = model.gguf.tensor_from_handle(&lw.w_up);
        let w_down = model.gguf.tensor_from_handle(&lw.w_down);
        gpu.gpu_matvec(&w_gate, st.d_xb, st.d_ffn_gate, batch)?;
        gpu.gpu_matvec(&w_up, st.d_xb, st.d_ffn_up, batch)?;
        if cfg.arch == ModelArch::Gemma {
            gpu.gpu_gelu_mul(st.d_ffn_gate, st.d_ffn_up, batch * cfg.hidden_dim)?;
        } else {
            gpu.gpu_silu_mul(st.d_ffn_gate, st.d_ffn_up, batch * cfg.hidden_dim)?;
        }
        gpu.gpu_matvec(&w_down, st.d_ffn_gate, st.d_xb2, batch)?;
        gpu.gpu_add_inplace(st.d_x, st.d_xb2, batch * cfg.dim)?;
    }

    // 3. Final RMSNorm + output logits projection + SINGLE DtoH sync (only if logits requested).
    if let Some(logits) = logits_out {
        let last_x = st.d_x.offset_f32((batch - 1) * cfg.dim);
        gpu.gpu_rmsnorm(last_x, gw.output_norm, st.d_xb, 1, cfg.dim, cfg.rms_eps)?;
        let out_weight = model.gguf.tensor_from_handle(&model.out_handle);
        gpu.gpu_matvec(&out_weight, st.d_xb, st.d_logits, 1)?;
        gpu.download_f32(st.d_logits, logits)?;
    }
    Ok(())
}
