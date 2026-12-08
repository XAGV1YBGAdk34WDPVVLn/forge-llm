//! Zero-copy mmap GGUF v2/v3 parser with strict bounds and alignment validation.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use forge_core::{DType, ForgeError, Result, TensorView};
use memmap2::Mmap;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: usize = 32;

#[derive(Debug, Clone)]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<MetadataValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetadataValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        match self {
            Self::U32(v) => Some(*v),
            Self::I32(v) if *v >= 0 => Some(*v as u32),
            Self::U64(v) => u32::try_from(*v).ok(),
            Self::U16(v) => Some(*v as u32),
            Self::U8(v) => Some(*v as u32),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U64(v) => Some(*v),
            Self::U32(v) => Some(*v as u64),
            Self::I64(v) if *v >= 0 => Some(*v as u64),
            Self::I32(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(*v),
            Self::F64(v) => Some(*v as f32),
            Self::U32(v) => Some(*v as f32),
            Self::I32(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[MetadataValue]> {
        match self {
            Self::Array(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TensorHandle {
    pub shard_idx: usize,
    pub abs_offset: usize,
    pub byte_len: usize,
    pub dtype: DType,
    pub dims: [usize; 4],
    pub n_dims: usize,
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<usize>,
    pub dtype: DType,
    pub shard_idx: usize,
    pub rel_offset: usize,
    pub byte_len: usize,
}

#[derive(Debug)]
pub struct GgufFile {
    mmaps: Vec<Mmap>,
    data_offsets: Vec<usize>,
    pub version: u32,
    pub alignment: usize,
    pub data_offset: usize,
    pub metadata: HashMap<String, MetadataValue>,
    pub tensors: HashMap<String, TensorInfo>,
    pub tensor_order: Vec<String>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| ForgeError::Bounds("cursor overflow".into()))?;
        if end > self.buf.len() {
            return Err(ForgeError::Bounds(format!(
                "unexpected EOF at offset {} (needed {n} bytes, len {})",
                self.pos,
                self.buf.len()
            )));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_exact(1)?[0])
    }
    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_exact(1)?[0] as i8)
    }
    fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read_exact(2)?.try_into().unwrap()))
    }
    fn read_i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.read_exact(2)?.try_into().unwrap()))
    }
    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_exact(4)?.try_into().unwrap()))
    }
    fn read_i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.read_exact(4)?.try_into().unwrap()))
    }
    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_exact(8)?.try_into().unwrap()))
    }
    fn read_i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.read_exact(8)?.try_into().unwrap()))
    }
    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.read_exact(4)?.try_into().unwrap()))
    }
    fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.read_exact(8)?.try_into().unwrap()))
    }

    fn read_string(&mut self) -> Result<String> {
        let len = usize::try_from(self.read_u64()?)
            .map_err(|_| ForgeError::Bounds("string length overflow".into()))?;
        let bytes = self.read_exact(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn read_value(&mut self, vtype: u32) -> Result<MetadataValue> {
        match vtype {
            0 => Ok(MetadataValue::U8(self.read_u8()?)),
            1 => Ok(MetadataValue::I8(self.read_i8()?)),
            2 => Ok(MetadataValue::U16(self.read_u16()?)),
            3 => Ok(MetadataValue::I16(self.read_i16()?)),
            4 => Ok(MetadataValue::U32(self.read_u32()?)),
            5 => Ok(MetadataValue::I32(self.read_i32()?)),
            6 => Ok(MetadataValue::F32(self.read_f32()?)),
            7 => Ok(MetadataValue::Bool(self.read_u8()? != 0)),
            8 => Ok(MetadataValue::String(self.read_string()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let count = usize::try_from(self.read_u64()?)
                    .map_err(|_| ForgeError::Bounds("array length overflow".into()))?;
                let mut arr = Vec::with_capacity(count.min(1_048_576));
                for _ in 0..count {
                    arr.push(self.read_value(elem_type)?);
                }
                Ok(MetadataValue::Array(arr))
            }
            10 => Ok(MetadataValue::U64(self.read_u64()?)),
            11 => Ok(MetadataValue::I64(self.read_i64()?)),
            12 => Ok(MetadataValue::F64(self.read_f64()?)),
            other => Err(ForgeError::InvalidFormat(format!(
                "unknown GGUF metadata value type {other}"
            ))),
        }
    }
}

#[inline]
fn align_up(offset: usize, alignment: usize) -> usize {
    let rem = offset % alignment;
    if rem == 0 {
        offset
    } else {
        offset + (alignment - rem)
    }
}

impl GgufFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref)?;
        // SAFETY: The GGUF file is opened read-only and treated as immutable weights during inference.
        let mmap = unsafe { Mmap::map(&file)? };
        let mut gguf = Self::from_mmap(mmap)?;

        // Auto-load multi-shard GGUF files (e.g. `model-00001-of-00003.gguf` with `split.count = 3`).
        let split_count = gguf.get_u32("split.count").unwrap_or(1) as usize;
        let split_no = gguf.get_u32("split.no").unwrap_or(0) as usize;
        if split_count > 1 && split_no == 0 {
            let file_name = path_ref
                .file_name()
                .and_then(|s| s.to_str())
                .ok_or_else(|| ForgeError::InvalidFormat("invalid split GGUF filename".into()))?;
            let needle = format!("-00001-of-{split_count:05}");
            if !file_name.contains(&needle) {
                return Err(ForgeError::InvalidFormat(format!(
                    "multi-shard GGUF '{file_name}' missing expected '{needle}' pattern"
                )));
            }
            let parent = path_ref.parent().unwrap_or_else(|| Path::new("."));
            for s in 1..split_count {
                let repl = format!("-{:05}-of-{split_count:05}", s + 1);
                let shard_path = parent.join(file_name.replace(&needle, &repl));
                let sf = File::open(&shard_path).map_err(|e| {
                    ForgeError::Io(std::io::Error::new(
                        e.kind(),
                        format!("failed to open GGUF shard {}: {e}", shard_path.display()),
                    ))
                })?;
                // SAFETY: Each GGUF shard is opened read-only and treated as immutable weights.
                let smmap = unsafe { Mmap::map(&sf)? };
                gguf.append_shard_mmap(smmap)?;
            }
        }
        Ok(gguf)
    }

    fn append_shard_mmap(&mut self, mmap: Mmap) -> Result<()> {
        let shard_idx = self.mmaps.len();
        let mut cur = Cursor::new(&mmap);
        let magic = cur.read_exact(4)?;
        if magic != GGUF_MAGIC {
            return Err(ForgeError::InvalidFormat(format!(
                "bad GGUF shard {shard_idx} magic: {magic:?}"
            )));
        }
        let version = cur.read_u32()?;
        if version != 2 && version != 3 {
            return Err(ForgeError::InvalidFormat(format!(
                "unsupported GGUF shard {shard_idx} version {version}"
            )));
        }
        let tensor_count = usize::try_from(cur.read_u64()?)
            .map_err(|_| ForgeError::Bounds("shard tensor_count overflow".into()))?;
        let kv_count = usize::try_from(cur.read_u64()?)
            .map_err(|_| ForgeError::Bounds("shard kv_count overflow".into()))?;

        let mut shard_alignment = self.alignment;
        for _ in 0..kv_count {
            let key = cur.read_string()?;
            let vtype = cur.read_u32()?;
            let val = cur.read_value(vtype)?;
            if key == "general.alignment"
                && let Some(a) = val.as_u32().map(|v| v as usize).filter(|&v| v > 0 && v.is_power_of_two())
            {
                shard_alignment = a;
            }
        }

        let mut shard_tensors = Vec::with_capacity(tensor_count.min(4096));
        for _ in 0..tensor_count {
            let name = cur.read_string()?;
            let n_dims = cur.read_u32()? as usize;
            if n_dims == 0 || n_dims > 4 {
                return Err(ForgeError::InvalidFormat(format!(
                    "shard {shard_idx} tensor '{name}' has invalid n_dims={n_dims}"
                )));
            }
            let mut dims = Vec::with_capacity(n_dims);
            let mut n_elems: usize = 1;
            for _ in 0..n_dims {
                let d = usize::try_from(cur.read_u64()?)
                    .map_err(|_| ForgeError::Bounds("shard tensor dim overflow".into()))?;
                n_elems = n_elems
                    .checked_mul(d)
                    .ok_or_else(|| ForgeError::Bounds("shard tensor element count overflow".into()))?;
                dims.push(d);
            }
            let dtype = DType::from_ggml_id(cur.read_u32()?)?;
            let rel_offset = usize::try_from(cur.read_u64()?)
                .map_err(|_| ForgeError::Bounds("shard tensor offset overflow".into()))?;
            let byte_len = dtype.byte_size(n_elems)?;
            shard_tensors.push(TensorInfo {
                name,
                dims,
                dtype,
                shard_idx,
                rel_offset,
                byte_len,
            });
        }

        let data_offset = align_up(cur.pos, shard_alignment);
        for info in &shard_tensors {
            let start = data_offset
                .checked_add(info.rel_offset)
                .ok_or_else(|| ForgeError::Bounds("shard tensor start overflow".into()))?;
            let end = start
                .checked_add(info.byte_len)
                .ok_or_else(|| ForgeError::Bounds("shard tensor end overflow".into()))?;
            if end > mmap.len() {
                return Err(ForgeError::Bounds(format!(
                    "shard {shard_idx} tensor '{}' out of bounds: {}..{} > file len {}",
                    info.name,
                    start,
                    end,
                    mmap.len()
                )));
            }
        }

        for info in shard_tensors {
            self.tensor_order.push(info.name.clone());
            self.tensors.insert(info.name.clone(), info);
        }
        self.mmaps.push(mmap);
        self.data_offsets.push(data_offset);
        Ok(())
    }

    fn from_mmap(mmap: Mmap) -> Result<Self> {
        let mut cur = Cursor::new(&mmap);
        let magic = cur.read_exact(4)?;
        if magic != GGUF_MAGIC {
            return Err(ForgeError::InvalidFormat(format!(
                "bad GGUF magic: {magic:?}"
            )));
        }
        let version = cur.read_u32()?;
        if version != 2 && version != 3 {
            return Err(ForgeError::InvalidFormat(format!(
                "unsupported GGUF version {version} (expected 2 or 3)"
            )));
        }
        let tensor_count = usize::try_from(cur.read_u64()?)
            .map_err(|_| ForgeError::Bounds("tensor_count overflow".into()))?;
        let kv_count = usize::try_from(cur.read_u64()?)
            .map_err(|_| ForgeError::Bounds("kv_count overflow".into()))?;

        let mut metadata = HashMap::with_capacity(kv_count.min(4096));
        for _ in 0..kv_count {
            let key = cur.read_string()?;
            let vtype = cur.read_u32()?;
            let val = cur.read_value(vtype)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(MetadataValue::as_u32)
            .map(|v| v as usize)
            .filter(|&v| v > 0 && v.is_power_of_two())
            .unwrap_or(DEFAULT_ALIGNMENT);

        let mut tensors = HashMap::with_capacity(tensor_count.min(8192));
        let mut tensor_order = Vec::with_capacity(tensor_count.min(8192));
        for _ in 0..tensor_count {
            let name = cur.read_string()?;
            let n_dims = cur.read_u32()? as usize;
            if n_dims == 0 || n_dims > 4 {
                return Err(ForgeError::InvalidFormat(format!(
                    "tensor '{name}' has invalid n_dims={n_dims}"
                )));
            }
            let mut dims = Vec::with_capacity(n_dims);
            let mut n_elems: usize = 1;
            for _ in 0..n_dims {
                let d = usize::try_from(cur.read_u64()?)
                    .map_err(|_| ForgeError::Bounds("tensor dim overflow".into()))?;
                n_elems = n_elems
                    .checked_mul(d)
                    .ok_or_else(|| ForgeError::Bounds("tensor element count overflow".into()))?;
                dims.push(d);
            }
            let dtype = DType::from_ggml_id(cur.read_u32()?)?;
            let rel_offset = usize::try_from(cur.read_u64()?)
                .map_err(|_| ForgeError::Bounds("tensor offset overflow".into()))?;
            let byte_len = dtype.byte_size(n_elems)?;
            tensor_order.push(name.clone());
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    dtype,
                    shard_idx: 0,
                    rel_offset,
                    byte_len,
                },
            );
        }

        let data_offset = align_up(cur.pos, alignment);
        // Validate every tensor slice fits within mmap bounds
        for info in tensors.values() {
            let start = data_offset
                .checked_add(info.rel_offset)
                .ok_or_else(|| ForgeError::Bounds("tensor start overflow".into()))?;
            let end = start
                .checked_add(info.byte_len)
                .ok_or_else(|| ForgeError::Bounds("tensor end overflow".into()))?;
            if end > mmap.len() {
                return Err(ForgeError::Bounds(format!(
                    "tensor '{}' out of bounds: {}..{} > file len {}",
                    info.name,
                    start,
                    end,
                    mmap.len()
                )));
            }
        }

        Ok(Self {
            mmaps: vec![mmap],
            data_offsets: vec![data_offset],
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
            tensor_order,
        })
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(MetadataValue::as_str)
    }

    pub fn get_u32(&self, key: &str) -> Option<u32> {
        self.metadata.get(key).and_then(MetadataValue::as_u32)
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(MetadataValue::as_f32)
    }

    pub fn get_str_array(&self, key: &str) -> Option<Vec<String>> {
        let arr = self.metadata.get(key)?.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            out.push(v.as_str()?.to_owned());
        }
        Some(out)
    }

    pub fn get_f32_array(&self, key: &str) -> Option<Vec<f32>> {
        let arr = self.metadata.get(key)?.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            out.push(v.as_f32()?);
        }
        Some(out)
    }

    pub fn get_i32_array(&self, key: &str) -> Option<Vec<i32>> {
        let arr = self.metadata.get(key)?.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            match v {
                MetadataValue::I32(x) => out.push(*x),
                MetadataValue::U32(x) => out.push(*x as i32),
                _ => return None,
            }
        }
        Some(out)
    }

    pub fn get_u32_array(&self, key: &str) -> Option<Vec<u32>> {
        let arr = self.metadata.get(key)?.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            out.push(v.as_u32()?);
        }
        Some(out)
    }

    pub fn get_u64_array(&self, key: &str) -> Option<Vec<u64>> {
        let arr = self.metadata.get(key)?.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            out.push(v.as_u64()?);
        }
        Some(out)
    }

    /// Resolve a pre-validated zero-cost handle for hot-path access (no HashMap/String lookup).
    pub fn tensor_handle(&self, name: &str) -> Result<TensorHandle> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| ForgeError::Missing(format!("tensor '{name}'")))?;
        let mut dims = [1usize; 4];
        for (i, &d) in info.dims.iter().enumerate() {
            dims[i] = d;
        }
        Ok(TensorHandle {
            shard_idx: info.shard_idx,
            abs_offset: self.data_offsets[info.shard_idx] + info.rel_offset,
            byte_len: info.byte_len,
            dtype: info.dtype,
            dims,
            n_dims: info.dims.len(),
        })
    }

    /// O(1) zero-copy view from a pre-validated `TensorHandle`.
    #[inline]
    pub fn tensor_from_handle(&self, h: &TensorHandle) -> TensorView<'_> {
        TensorView {
            dtype: h.dtype,
            dims: h.dims,
            n_dims: h.n_dims,
            data: &self.mmaps[h.shard_idx][h.abs_offset..h.abs_offset + h.byte_len],
        }
    }

    /// Zero-copy borrowed `TensorView` directly from the `mmap`.
    pub fn tensor(&self, name: &str) -> Result<TensorView<'_>> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| ForgeError::Missing(format!("tensor '{name}'")))?;
        let start = self.data_offsets[info.shard_idx] + info.rel_offset;
        let slice = &self.mmaps[info.shard_idx][start..start + info.byte_len];
        TensorView::new(info.dtype, &info.dims, slice)
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_core::quant::dequantize_row;

    #[test]
    fn parses_tiny_llama_fixture_zero_copy() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/tiny_llama_f32.gguf");
        let gguf = GgufFile::open(&path).expect("open fixture");
        assert_eq!(gguf.version, 3);
        assert_eq!(gguf.get_str("general.architecture"), Some("llama"));
        assert_eq!(gguf.get_u32("llama.embedding_length"), Some(32));
        let embd = gguf.tensor("token_embd.weight").expect("embd tensor");
        assert_eq!(embd.shape(), &[32, 16]);
        let mut row0 = [0.0f32; 32];
        dequantize_row(embd.dtype, embd.row_slice(0).unwrap(), &mut row0).unwrap();
        let sum: f32 = row0.iter().sum();
        assert!((sum - (-1.7528)).abs() < 1e-3, "got row0 sum {sum}");
    }
}
