//! Multimodal / Vision (`mmproj` CLIP/SigLIP GGUF) metadata loader & OpenAI `image_url` parser.
//!
//! Zero external image/base64 dependencies: parses GGUF `clip.*` projector metadata directly
//! from memory-mapped `GgufFile`, decodes `data:image/...;base64,...` URIs, and inspects
//! PNG/JPEG/WEBP/GIF dimensions for multimodal prompt construction and projector dispatch.

use std::path::Path;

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
    pub projection_dim: usize,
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
        let projection_dim = gguf.get_u32("clip.vision.projection_dim").unwrap_or(768) as usize;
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
            projection_dim,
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

/// Extract `(width, height)` from PNG or JPEG header bytes (zero allocations).
pub fn probe_image_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    // PNG signature + IHDR chunk
    if bytes.len() >= 24 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" && &bytes[12..16] == b"IHDR" {
        let w = u32::from_be_bytes(bytes[16..20].try_into().ok()?);
        let h = u32::from_be_bytes(bytes[20..24].try_into().ok()?);
        return Some((w, h));
    }
    // GIF87a / GIF89a
    if bytes.len() >= 10 && (&bytes[..6] == b"GIF89a" || &bytes[..6] == b"GIF87a") {
        let w = u16::from_le_bytes(bytes[6..8].try_into().ok()?) as u32;
        let h = u16::from_le_bytes(bytes[8..10].try_into().ok()?) as u32;
        return Some((w, h));
    }
    // JPEG SOF0/SOF2 marker scan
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

    #[test]
    fn parses_png_data_uri_dimensions_and_bytes() {
        // Minimal 1x1 PNG header (24 bytes: signature + IHDR with width=320, height=240)
        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&320u32.to_be_bytes());
        png.extend_from_slice(&240u32.to_be_bytes());
        let dims = probe_image_dimensions(&png);
        assert_eq!(dims, Some((320, 240)));

        // Base64 encode the 24-byte header (valid 1x1 PNG test URI)
        const B64: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut enc = String::new();
        for chunk in png.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = *chunk.get(1).unwrap_or(&0) as u32;
            let b2 = *chunk.get(2).unwrap_or(&0) as u32;
            let n = (b0 << 16) | (b1 << 8) | b2;
            enc.push(B64[((n >> 18) & 63) as usize] as char);
            enc.push(B64[((n >> 12) & 63) as usize] as char);
            enc.push(if chunk.len() > 1 { B64[((n >> 6) & 63) as usize] as char } else { '=' });
            enc.push(if chunk.len() > 2 { B64[(n & 63) as usize] as char } else { '=' });
        }
        let uri = format!("data:image/png;base64,{enc}");
        let info = inspect_image_url(&uri).unwrap();
        assert_eq!(info.mime, "image/png");
        assert_eq!(info.byte_len, 24);
        assert_eq!(info.width, Some(320));
        assert_eq!(info.height, Some(240));
    }
}
