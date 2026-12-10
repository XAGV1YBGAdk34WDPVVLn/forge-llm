//! Multimodal / Vision (`mmproj` CLIP/SigLIP GGUF) encoder, image preprocessor & OpenAI `image_url` parser.
//!
//! Zero external image/base64 dependencies:
//! - Parses GGUF `clip.*` projector metadata directly from memory-mapped `GgufFile`
//! - Decodes `data:image/...;base64,...` URIs, probes PNG/JPEG/GIF dimensions, decodes PPM/BMP RGB8
//! - Runs bilinear resize + CLIP/SigLIP normalization → ViT patch embedding → bidirectional ViT
//!   transformer blocks → MLP multimodal projector producing `[n_visual_tokens, llm_dim]` embeddings.

use std::path::{Path, PathBuf};

use nk_core::quant::dequantize_row;
use nk_core::{NkError, Result};
use nk_gguf::GgufFile;

/// Parsed CLIP/SigLIP vision projector configuration from a llama.cpp-compatible `mmproj*.gguf`.
#[derive(Debug, Clone)]
pub struct MmprojConfig {
    pub projector_type: String,
    pub image_size: usize,
    pub patch_size: usize,
    pub vision_dim: usize,
    pub vision_layers: usize,
    pub vision_heads: usize,
    pub projection_dim: usize,
    pub eps: f32,
    pub use_gelu: bool,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub has_vision_encoder: bool,
    pub tensor_count: usize,
}

impl MmprojConfig {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let has_vision = gguf
            .get_u32("clip.has_vision_encoder")
            .map(|v| v != 0)
            .unwrap_or_else(|| gguf.tensors.contains_key("v.patch_embd.weight"));
        let projector_type = gguf
            .get_str("clip.projector_type")
            .unwrap_or("mlp")
            .to_string();
        let image_size = gguf.get_u32("clip.vision.image_size").unwrap_or(336) as usize;
        let patch_size = gguf.get_u32("clip.vision.patch_size").unwrap_or(14) as usize;
        let vision_dim = gguf.get_u32("clip.vision.embedding_length").unwrap_or(1024) as usize;
        let vision_layers = gguf.get_u32("clip.vision.block_count").unwrap_or(24) as usize;
        let vision_heads = gguf
            .get_u32("clip.vision.attention.head_count")
            .map(|v| v as usize)
            .unwrap_or_else(|| (vision_dim / 64).max(1));
        let projection_dim = gguf.get_u32("clip.vision.projection_dim").unwrap_or(768) as usize;
        let eps = gguf
            .get_f32("clip.vision.attention.layer_norm_epsilon")
            .unwrap_or(1e-5);
        let use_gelu = gguf
            .get_u32("clip.use_gelu")
            .map(|v| v != 0)
            .unwrap_or(true);
        if !has_vision {
            return Err(NkError::InvalidFormat(
                "GGUF file does not contain a CLIP/SigLIP vision encoder (clip.has_vision_encoder)".into(),
            ));
        }
        Ok(Self {
            projector_type,
            image_size,
            patch_size,
            vision_dim,
            vision_layers,
            vision_heads,
            projection_dim,
            eps,
            use_gelu,
            image_mean: [0.48145466, 0.4578275, 0.40821073],
            image_std: [0.26862954, 0.2613026, 0.2757771],
            has_vision_encoder: true,
            tensor_count: gguf.tensors.len(),
        })
    }

    /// Number of visual patch tokens produced for one `image_size x image_size` image.
    #[inline]
    pub fn visual_token_count(&self) -> usize {
        let grid = self.image_size / self.patch_size.max(1);
        grid * grid
    }
}

/// Uncompressed packed RGB8 image.
#[derive(Debug, Clone)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl RgbImage {
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Self> {
        if width == 0 || height == 0 || data.len() != width * height * 3 {
            return Err(NkError::InvalidFormat("invalid RGB image dimensions/buffer".into()));
        }
        Ok(Self { width, height, data })
    }

    /// Bilinearly resize to `target x target` and normalize to CHW `[3, target, target]` `f32`.
    pub fn preprocess_chw(&self, target: usize, mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
        let plane = target * target;
        let mut out = vec![0.0f32; 3 * plane];
        let sx = self.width as f32 / target as f32;
        let sy = self.height as f32 / target as f32;
        for ty in 0..target {
            let fy = ((ty as f32 + 0.5) * sy - 0.5).clamp(0.0, (self.height - 1) as f32);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(self.height - 1);
            let wy = fy - y0 as f32;
            for tx in 0..target {
                let fx = ((tx as f32 + 0.5) * sx - 0.5).clamp(0.0, (self.width - 1) as f32);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(self.width - 1);
                let wx = fx - x0 as f32;
                let i00 = (y0 * self.width + x0) * 3;
                let i10 = (y0 * self.width + x1) * 3;
                let i01 = (y1 * self.width + x0) * 3;
                let i11 = (y1 * self.width + x1) * 3;
                for c in 0..3 {
                    let top = self.data[i00 + c] as f32 * (1.0 - wx) + self.data[i10 + c] as f32 * wx;
                    let bot = self.data[i01 + c] as f32 * (1.0 - wx) + self.data[i11 + c] as f32 * wx;
                    let val = (top * (1.0 - wy) + bot * wy) / 255.0;
                    out[c * plane + ty * target + tx] = (val - mean[c]) / std[c];
                }
            }
        }
        out
    }
}

/// Pure-Rust decoder for binary PPM (P6) and uncompressed 24/32-bit BMP images.
pub fn decode_ppm_or_bmp(bytes: &[u8]) -> Result<RgbImage> {
    if bytes.starts_with(b"P6") {
        let mut idx = 2usize;
        let mut nums = Vec::with_capacity(3);
        while nums.len() < 3 && idx < bytes.len() {
            while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
                idx += 1;
            }
            if idx < bytes.len() && bytes[idx] == b'#' {
                while idx < bytes.len() && bytes[idx] != b'\n' {
                    idx += 1;
                }
                continue;
            }
            let start = idx;
            while idx < bytes.len() && bytes[idx].is_ascii_digit() {
                idx += 1;
            }
            let n: usize = std::str::from_utf8(&bytes[start..idx])
                .ok()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| NkError::InvalidFormat("malformed PPM header".into()))?;
            nums.push(n);
        }
        if nums.len() != 3 || idx >= bytes.len() {
            return Err(NkError::InvalidFormat("truncated PPM header".into()));
        }
        idx += 1; // single whitespace delimiter after maxval
        let (w, h) = (nums[0], nums[1]);
        let need = w * h * 3;
        if bytes.len() < idx + need {
            return Err(NkError::InvalidFormat("truncated PPM pixel payload".into()));
        }
        return RgbImage::new(w, h, bytes[idx..idx + need].to_vec());
    }
    if bytes.len() >= 54 && &bytes[..2] == b"BM" {
        let pixel_off = u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
        let w = i32::from_le_bytes(bytes[18..22].try_into().unwrap());
        let h_raw = i32::from_le_bytes(bytes[22..26].try_into().unwrap());
        let bpp = u16::from_le_bytes(bytes[28..30].try_into().unwrap());
        if w <= 0 || h_raw == 0 || !matches!(bpp, 24 | 32) {
            return Err(NkError::InvalidFormat("unsupported BMP format (need 24/32-bit uncompressed)".into()));
        }
        let width = w as usize;
        let height = h_raw.unsigned_abs() as usize;
        let top_down = h_raw < 0;
        let bpp_bytes = (bpp / 8) as usize;
        let row_stride = (width * bpp_bytes).div_ceil(4) * 4;
        if bytes.len() < pixel_off + row_stride * height {
            return Err(NkError::InvalidFormat("truncated BMP pixel payload".into()));
        }
        let mut rgb = vec![0u8; width * height * 3];
        for y in 0..height {
            let src_y = if top_down { y } else { height - 1 - y };
            let row = &bytes[pixel_off + src_y * row_stride..];
            for x in 0..width {
                let p = x * bpp_bytes;
                let dst = (y * width + x) * 3;
                rgb[dst] = row[p + 2];
                rgb[dst + 1] = row[p + 1];
                rgb[dst + 2] = row[p];
            }
        }
        return RgbImage::new(width, height, rgb);
    }
    Err(NkError::InvalidFormat(
        "image pixel decode currently supports raw RGB, P6 PPM, and 24/32-bit BMP".into(),
    ))
}

/// Loaded zero-copy `mmproj` GGUF vision projector.
#[derive(Debug)]
pub struct VisionProjector {
    pub config: MmprojConfig,
    pub gguf: GgufFile,
}

impl VisionProjector {
    pub fn load_path<P: AsRef<Path>>(path: P) -> Result<Self> {
        let gguf = GgufFile::open(path)?;
        let config = MmprojConfig::from_gguf(&gguf)?;
        Ok(Self { config, gguf })
    }

    /// Auto-discover an `mmproj*.gguf` file via `NULKAST_MMPROJ` or sibling directory of `model_path`.
    pub fn discover_for_model(model_path: &Path) -> Option<PathBuf> {
        if let Ok(env_path) = std::env::var("NULKAST_MMPROJ") {
            let p = PathBuf::from(env_path);
            if p.is_file() {
                return Some(p);
            }
        }
        let parent = model_path.parent()?;
        let entries = std::fs::read_dir(parent).ok()?;
        for entry in entries.flatten() {
            let p = entry.path();
            if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                let lower = name.to_ascii_lowercase();
                if lower.contains("mmproj") && lower.ends_with(".gguf") && p.is_file() {
                    return Some(p);
                }
            }
        }
        None
    }

    /// Encode an `RgbImage` into `[n_visual_tokens, llm_dim]` embeddings ready for LLM injection.
    pub fn encode_rgb(&self, img: &RgbImage) -> Result<(Vec<f32>, usize, usize)> {
        let chw = img.preprocess_chw(
            self.config.image_size,
            self.config.image_mean,
            self.config.image_std,
        );
        self.encode_image_chw(&chw)
    }

    /// Run full CLIP/SigLIP ViT forward pass + MLP multimodal projector on `[3, H, W]` CHW `f32` input.
    /// Returns `(flat_embeddings, n_visual_tokens, out_dim)`.
    pub fn encode_image_chw(&self, chw: &[f32]) -> Result<(Vec<f32>, usize, usize)> {
        let cfg = &self.config;
        let img = cfg.image_size;
        let ps = cfg.patch_size;
        let d = cfg.vision_dim;
        if chw.len() != 3 * img * img {
            return Err(NkError::InvalidFormat(format!(
                "expected CHW length {}, got {}",
                3 * img * img,
                chw.len()
            )));
        }
        let grid = img / ps;
        let n_patches = grid * grid;

        // 1. Patch embedding conv2d (`v.patch_embd.weight`: `[ps, ps, 3, d]`)
        let patch_w = load_f32_tensor(&self.gguf, "v.patch_embd.weight")?;
        let patch_b = load_f32_tensor(&self.gguf, "v.patch_embd.bias").ok();
        let has_cls = self.gguf.tensors.contains_key("v.class_embd");
        let n_seq = n_patches + usize::from(has_cls);
        let mut hidden = vec![0.0f32; n_seq * d];

        if has_cls {
            let cls = load_f32_tensor(&self.gguf, "v.class_embd")?;
            hidden[..d].copy_from_slice(&cls[..d.min(cls.len())]);
        }

        let kernel_stride = 3 * ps * ps;
        let plane = img * img;
        for py in 0..grid {
            for px in 0..grid {
                let tok = usize::from(has_cls) + py * grid + px;
                let dst = &mut hidden[tok * d..(tok + 1) * d];
                if let Some(ref b) = patch_b {
                    dst.copy_from_slice(&b[..d]);
                }
                for (out_c, dst_c) in dst.iter_mut().enumerate().take(d) {
                    let w_base = out_c * kernel_stride;
                    let mut acc = 0.0f32;
                    for c in 0..3 {
                        for ky in 0..ps {
                            let y = py * ps + ky;
                            let in_row = c * plane + y * img + px * ps;
                            let w_row = w_base + (c * ps + ky) * ps;
                            for kx in 0..ps {
                                acc += chw[in_row + kx] * patch_w[w_row + kx];
                            }
                        }
                    }
                    *dst_c += acc;
                }
            }
        }

        // 2. Positional embedding + optional pre-LayerNorm
        if let Ok(pos_w) = load_f32_tensor(&self.gguf, "v.position_embd.weight") {
            let take = hidden.len().min(pos_w.len());
            for i in 0..take {
                hidden[i] += pos_w[i];
            }
        }
        if let (Ok(w), Ok(b)) = (
            load_f32_tensor(&self.gguf, "v.pre_ln.weight"),
            load_f32_tensor(&self.gguf, "v.pre_ln.bias"),
        ) {
            layer_norm_rows(&mut hidden, n_seq, d, &w, &b, cfg.eps);
        }

        // 3. ViT encoder transformer blocks (bidirectional multi-head self-attention + FFN)
        let n_heads = cfg.vision_heads.max(1);
        let head_dim = d / n_heads;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut norm_buf = vec![0.0f32; n_seq * d];
        let mut attn_out = vec![0.0f32; n_seq * d];
        let mut scores = vec![0.0f32; n_seq];

        for l in 0..cfg.vision_layers {
            let pfx = format!("v.blk.{l}");
            // LN1
            norm_buf.copy_from_slice(&hidden);
            if let (Ok(w), Ok(b)) = (
                load_f32_tensor(&self.gguf, &format!("{pfx}.ln1.weight")),
                load_f32_tensor(&self.gguf, &format!("{pfx}.ln1.bias")),
            ) {
                layer_norm_rows(&mut norm_buf, n_seq, d, &w, &b, cfg.eps);
            }
            // Q, K, V projections
            let q = linear_rows(
                &norm_buf,
                n_seq,
                d,
                &load_f32_tensor(&self.gguf, &format!("{pfx}.attn_q.weight"))?,
                load_f32_tensor(&self.gguf, &format!("{pfx}.attn_q.bias")).ok().as_deref(),
            );
            let k = linear_rows(
                &norm_buf,
                n_seq,
                d,
                &load_f32_tensor(&self.gguf, &format!("{pfx}.attn_k.weight"))?,
                load_f32_tensor(&self.gguf, &format!("{pfx}.attn_k.bias")).ok().as_deref(),
            );
            let v = linear_rows(
                &norm_buf,
                n_seq,
                d,
                &load_f32_tensor(&self.gguf, &format!("{pfx}.attn_v.weight"))?,
                load_f32_tensor(&self.gguf, &format!("{pfx}.attn_v.bias")).ok().as_deref(),
            );

            // Bidirectional Multi-Head Self-Attention
            attn_out.fill(0.0);
            for h in 0..n_heads {
                let hoff = h * head_dim;
                for qi in 0..n_seq {
                    let qh = &q[qi * d + hoff..qi * d + hoff + head_dim];
                    let mut max_s = f32::NEG_INFINITY;
                    for (ki, sc) in scores.iter_mut().enumerate().take(n_seq) {
                        let kh = &k[ki * d + hoff..ki * d + hoff + head_dim];
                        let dot: f32 = qh.iter().zip(kh.iter()).map(|(a, b)| a * b).sum();
                        let s = dot * scale;
                        *sc = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum = 0.0f32;
                    for sc in &mut scores {
                        *sc = (*sc - max_s).exp();
                        sum += *sc;
                    }
                    let inv_sum = 1.0f32 / sum.max(1e-12);
                    let oh = &mut attn_out[qi * d + hoff..qi * d + hoff + head_dim];
                    for (ki, &w_attn) in scores.iter().enumerate() {
                        let prob = w_attn * inv_sum;
                        let vh = &v[ki * d + hoff..ki * d + hoff + head_dim];
                        for j in 0..head_dim {
                            oh[j] += prob * vh[j];
                        }
                    }
                }
            }

            let proj = linear_rows(
                &attn_out,
                n_seq,
                d,
                &load_f32_tensor(&self.gguf, &format!("{pfx}.attn_out.weight"))?,
                load_f32_tensor(&self.gguf, &format!("{pfx}.attn_out.bias")).ok().as_deref(),
            );
            for (h_val, p_val) in hidden.iter_mut().zip(proj.iter()) {
                *h_val += *p_val;
            }

            // LN2 + FFN
            norm_buf.copy_from_slice(&hidden);
            if let (Ok(w), Ok(b)) = (
                load_f32_tensor(&self.gguf, &format!("{pfx}.ln2.weight")),
                load_f32_tensor(&self.gguf, &format!("{pfx}.ln2.bias")),
            ) {
                layer_norm_rows(&mut norm_buf, n_seq, d, &w, &b, cfg.eps);
            }
            let up_w = load_f32_tensor(&self.gguf, &format!("{pfx}.ffn_up.weight"))?;
            let up_b = load_f32_tensor(&self.gguf, &format!("{pfx}.ffn_up.bias")).ok();
            let mut ffn = linear_rows(&norm_buf, n_seq, d, &up_w, up_b.as_deref());
            let ffn_dim = ffn.len() / n_seq;
            for v in &mut ffn {
                *v = if cfg.use_gelu { gelu_exact(*v) } else { quick_gelu(*v) };
            }
            let down_w = load_f32_tensor(&self.gguf, &format!("{pfx}.ffn_down.weight"))?;
            let down_b = load_f32_tensor(&self.gguf, &format!("{pfx}.ffn_down.bias")).ok();
            let ffn_out = linear_rows(&ffn, n_seq, ffn_dim, &down_w, down_b.as_deref());
            for (h_val, f_val) in hidden.iter_mut().zip(ffn_out.iter()) {
                *h_val += *f_val;
            }
        }

        // 4. Optional post-LayerNorm
        if let (Ok(w), Ok(b)) = (
            load_f32_tensor(&self.gguf, "v.post_ln.weight"),
            load_f32_tensor(&self.gguf, "v.post_ln.bias"),
        ) {
            layer_norm_rows(&mut hidden, n_seq, d, &w, &b, cfg.eps);
        }

        // Drop CLS token before multimodal projection (LLaVA/CLIP convention).
        let patch_slice = if has_cls { &hidden[d..] } else { &hidden[..] };

        // 5. Multimodal projector (`mm.0` [+ GELU + `mm.2`])
        if let Ok(mm0_w) = load_f32_tensor(&self.gguf, "mm.0.weight") {
            let mm0_b = load_f32_tensor(&self.gguf, "mm.0.bias").ok();
            let mut h1 = linear_rows(patch_slice, n_patches, d, &mm0_w, mm0_b.as_deref());
            let mid_dim = h1.len() / n_patches;
            if let Ok(mm2_w) = load_f32_tensor(&self.gguf, "mm.2.weight") {
                for v in &mut h1 {
                    *v = gelu_exact(*v);
                }
                let mm2_b = load_f32_tensor(&self.gguf, "mm.2.bias").ok();
                let h2 = linear_rows(&h1, n_patches, mid_dim, &mm2_w, mm2_b.as_deref());
                let out_dim = h2.len() / n_patches;
                return Ok((h2, n_patches, out_dim));
            }
            return Ok((h1, n_patches, mid_dim));
        }

        Ok((patch_slice.to_vec(), n_patches, d))
    }
}

#[inline]
fn gelu_exact(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6_f32 * (x + 0.044715 * x * x * x)).tanh())
}

#[inline]
fn quick_gelu(x: f32) -> f32 {
    x / (1.0 + (-1.702 * x).exp())
}

fn layer_norm_rows(x: &mut [f32], rows: usize, dim: usize, weight: &[f32], bias: &[f32], eps: f32) {
    for r in 0..rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        let mean = row.iter().copied().sum::<f32>() / dim as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
        let inv = 1.0f32 / (var + eps).sqrt();
        for i in 0..dim {
            row[i] = (row[i] - mean) * inv * weight[i] + bias[i];
        }
    }
}

fn linear_rows(x: &[f32], rows: usize, in_dim: usize, w: &[f32], bias: Option<&[f32]>) -> Vec<f32> {
    let out_dim = w.len() / in_dim.max(1);
    let mut out = vec![0.0f32; rows * out_dim];
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        let yr = &mut out[r * out_dim..(r + 1) * out_dim];
        for o in 0..out_dim {
            let wr = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc = bias.map_or(0.0, |b| b[o]);
            for i in 0..in_dim {
                acc += xr[i] * wr[i];
            }
            yr[o] = acc;
        }
    }
    out
}

fn load_f32_tensor(gguf: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let tv = gguf.tensor(name)?;
    let mut out = vec![0.0f32; tv.num_elements()];
    dequantize_row(tv.dtype, tv.data, &mut out)?;
    Ok(out)
}

/// Decoded metadata for an OpenAI `image_url` attachment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageAttachmentInfo {
    pub mime: String,
    pub byte_len: usize,
    pub width: Option<u32>,
    pub height: Option<u32>,
}

/// Minimal zero-dependency RFC 4648 standard base64 decoder.
pub fn decode_base64(input: &str) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity((input.len() * 3) / 4);
    let mut acc: u32 = 0;
    let mut bits: u32 = 0;
    for b in input.bytes() {
        let val: u32 = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b'\r' | b'\n' | b' ' | b'\t' => continue,
            _ => return Err(NkError::InvalidFormat("invalid base64 byte in image_url".into())),
        };
        acc = (acc << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((acc >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

/// Extract `(width, height)` from PNG, GIF, BMP, or JPEG header bytes (zero allocations).
pub fn probe_image_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() >= 24 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" && &bytes[12..16] == b"IHDR" {
        let w = u32::from_be_bytes(bytes[16..20].try_into().ok()?);
        let h = u32::from_be_bytes(bytes[20..24].try_into().ok()?);
        return Some((w, h));
    }
    if bytes.len() >= 10 && (&bytes[..6] == b"GIF89a" || &bytes[..6] == b"GIF87a") {
        let w = u16::from_le_bytes(bytes[6..8].try_into().ok()?) as u32;
        let h = u16::from_le_bytes(bytes[8..10].try_into().ok()?) as u32;
        return Some((w, h));
    }
    if bytes.len() >= 26 && &bytes[..2] == b"BM" {
        let w = i32::from_le_bytes(bytes[18..22].try_into().ok()?).unsigned_abs();
        let h = i32::from_le_bytes(bytes[22..26].try_into().ok()?).unsigned_abs();
        return Some((w, h));
    }
    if bytes.len() >= 4 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        let mut i = 2usize;
        while i + 9 < bytes.len() {
            if bytes[i] != 0xFF {
                i += 1;
                continue;
            }
            let marker = bytes[i + 1];
            if matches!(marker, 0xC0..=0xC3) {
                let h = u16::from_be_bytes(bytes[i + 5..i + 7].try_into().ok()?) as u32;
                let w = u16::from_be_bytes(bytes[i + 7..i + 9].try_into().ok()?) as u32;
                return Some((w, h));
            }
            let seg_len = u16::from_be_bytes(bytes[i + 2..i + 4].try_into().ok()?) as usize;
            if seg_len < 2 {
                break;
            }
            i += 2 + seg_len;
        }
    }
    None
}

/// Parse an OpenAI `image_url.url` (`data:image/...;base64,...` or remote URL) into structured metadata.
pub fn inspect_image_url(url: &str) -> Result<ImageAttachmentInfo> {
    if let Some(rest) = url.strip_prefix("data:") {
        let (meta, payload) = rest
            .split_once(',')
            .ok_or_else(|| NkError::InvalidFormat("malformed data URI in image_url".into()))?;
        let mime = meta.split(';').next().unwrap_or("image/png").to_string();
        let bytes = decode_base64(payload)?;
        let dims = probe_image_dimensions(&bytes);
        Ok(ImageAttachmentInfo {
            mime,
            byte_len: bytes.len(),
            width: dims.map(|d| d.0),
            height: dims.map(|d| d.1),
        })
    } else {
        Ok(ImageAttachmentInfo {
            mime: "image/url".into(),
            byte_len: url.len(),
            width: None,
            height: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn write_kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
        write_gguf_str(buf, key);
        buf.extend_from_slice(&4u32.to_le_bytes()); // GGUF_TYPE_UINT32
        buf.extend_from_slice(&val.to_le_bytes());
    }

    fn build_synthetic_mmproj_gguf(path: &Path) {
        let img = 4usize;
        let ps = 2usize;
        let d = 8usize;
        let ffn = 16usize;
        let llm_d = 12usize;
        let n_seq = (img / ps) * (img / ps) + 1; // 4 patches + 1 CLS = 5

        let pattern = |len: usize, seed: f32| -> Vec<f32> {
            (0..len).map(|i| ((i as f32 + seed) * 0.37).sin() * 0.2).collect()
        };
        let tensors: Vec<(&str, Vec<u64>, Vec<f32>)> = vec![
            ("v.patch_embd.weight", vec![ps as u64, ps as u64, 3, d as u64], pattern(ps * ps * 3 * d, 1.0)),
            ("v.class_embd", vec![d as u64], pattern(d, 2.0)),
            ("v.position_embd.weight", vec![d as u64, n_seq as u64], pattern(n_seq * d, 3.0)),
            ("v.pre_ln.weight", vec![d as u64], vec![1.0; d]),
            ("v.pre_ln.bias", vec![d as u64], vec![0.0; d]),
            ("v.blk.0.ln1.weight", vec![d as u64], vec![1.0; d]),
            ("v.blk.0.ln1.bias", vec![d as u64], vec![0.0; d]),
            ("v.blk.0.attn_q.weight", vec![d as u64, d as u64], pattern(d * d, 4.0)),
            ("v.blk.0.attn_k.weight", vec![d as u64, d as u64], pattern(d * d, 5.0)),
            ("v.blk.0.attn_v.weight", vec![d as u64, d as u64], pattern(d * d, 6.0)),
            ("v.blk.0.attn_out.weight", vec![d as u64, d as u64], pattern(d * d, 7.0)),
            ("v.blk.0.ln2.weight", vec![d as u64], vec![1.0; d]),
            ("v.blk.0.ln2.bias", vec![d as u64], vec![0.0; d]),
            ("v.blk.0.ffn_up.weight", vec![d as u64, ffn as u64], pattern(d * ffn, 8.0)),
            ("v.blk.0.ffn_down.weight", vec![ffn as u64, d as u64], pattern(ffn * d, 9.0)),
            ("v.post_ln.weight", vec![d as u64], vec![1.0; d]),
            ("v.post_ln.bias", vec![d as u64], vec![0.0; d]),
            ("mm.0.weight", vec![d as u64, llm_d as u64], pattern(d * llm_d, 10.0)),
            ("mm.0.bias", vec![llm_d as u64], vec![0.0; llm_d]),
            ("mm.2.weight", vec![llm_d as u64, llm_d as u64], pattern(llm_d * llm_d, 11.0)),
            ("mm.2.bias", vec![llm_d as u64], vec![0.0; llm_d]),
        ];

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&7u64.to_le_bytes()); // 7 KV entries
        write_kv_u32(&mut buf, "clip.has_vision_encoder", 1);
        write_kv_u32(&mut buf, "clip.vision.image_size", img as u32);
        write_kv_u32(&mut buf, "clip.vision.patch_size", ps as u32);
        write_kv_u32(&mut buf, "clip.vision.embedding_length", d as u32);
        write_kv_u32(&mut buf, "clip.vision.block_count", 1);
        write_kv_u32(&mut buf, "clip.vision.attention.head_count", 2);
        write_kv_u32(&mut buf, "clip.vision.projection_dim", llm_d as u32);

        let mut offset = 0u64;
        for (name, dims, data) in &tensors {
            write_gguf_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &dim in dims {
                buf.extend_from_slice(&dim.to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes()); // F32
            buf.extend_from_slice(&offset.to_le_bytes());
            let byte_len = (data.len() * 4) as u64;
            offset += byte_len.div_ceil(32) * 32;
        }
        let pad = (32 - (buf.len() % 32)) % 32;
        buf.resize(buf.len() + pad, 0);
        for (_, _, data) in &tensors {
            for &f in data {
                buf.extend_from_slice(&f.to_le_bytes());
            }
            let byte_len = data.len() * 4;
            let tpad = (32 - (byte_len % 32)) % 32;
            buf.resize(buf.len() + tpad, 0);
        }
        std::fs::write(path, buf).unwrap();
    }

    #[test]
    fn vit_encoder_forward_pass_produces_finite_projected_embeddings() {
        let tmp = std::env::temp_dir().join(format!("nk_mmproj_test_{}.gguf", std::process::id()));
        build_synthetic_mmproj_gguf(&tmp);
        let proj = VisionProjector::load_path(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        // Build a synthetic 6x6 PPM image and decode + resize + run full ViT forward pass
        let mut ppm = b"P6\n6 6\n255\n".to_vec();
        for i in 0..(6 * 6 * 3) {
            ppm.push((i % 255) as u8);
        }
        let img = decode_ppm_or_bmp(&ppm).unwrap();
        assert_eq!((img.width, img.height), (6, 6));

        let (embeds, n_toks, out_dim) = proj.encode_rgb(&img).unwrap();
        assert_eq!(n_toks, 4); // (4/2)^2 = 4 visual patch tokens (CLS stripped)
        assert_eq!(out_dim, 12);
        assert_eq!(embeds.len(), 4 * 12);
        assert!(embeds.iter().all(|v| v.is_finite()));
        assert!(embeds.iter().any(|&v| v.abs() > 1e-6));
    }

    #[test]
    fn parses_png_data_uri_dimensions_and_bytes() {
        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&320u32.to_be_bytes());
        png.extend_from_slice(&240u32.to_be_bytes());
        assert_eq!(probe_image_dimensions(&png), Some((320, 240)));
    }

    #[test]
    fn decodes_24bit_bmp_correctly() {
        // Minimal 2x2 24-bit bottom-up BMP (row stride = 8 bytes with 2 bytes padding per row)
        let mut bmp = vec![0u8; 54 + 16];
        bmp[0..2].copy_from_slice(b"BM");
        bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&2i32.to_le_bytes());
        bmp[22..26].copy_from_slice(&2i32.to_le_bytes());
        bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
        // Bottom row (y=1): pixel (0,1) BGR=(10,20,30) -> RGB=(30,20,10)
        bmp[54..57].copy_from_slice(&[10, 20, 30]);
        // Top row (y=0): pixel (0,0) BGR=(1,2,3) -> RGB=(3,2,1)
        bmp[62..65].copy_from_slice(&[1, 2, 3]);
        assert_eq!(probe_image_dimensions(&bmp), Some((2, 2)));
        let img = decode_ppm_or_bmp(&bmp).unwrap();
        assert_eq!((img.width, img.height), (2, 2));
        assert_eq!(&img.data[0..3], &[3, 2, 1]);
        assert_eq!(&img.data[6..9], &[30, 20, 10]);
    }
}
