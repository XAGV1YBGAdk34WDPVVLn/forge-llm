use crate::dtype::DType;
use crate::error::{ForgeError, Result};

/// Zero-copy borrowed view over raw tensor bytes (typically backed by `mmap`).
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    pub dtype: DType,
    pub dims: [usize; 4],
    pub n_dims: usize,
    pub data: &'a [u8],
}

impl<'a> TensorView<'a> {
    pub fn new(dtype: DType, shape: &[usize], data: &'a [u8]) -> Result<Self> {
        if shape.is_empty() || shape.len() > 4 {
            return Err(ForgeError::Bounds(format!(
                "invalid tensor rank {}, expected 1..=4",
                shape.len()
            )));
        }
        let mut dims = [1usize; 4];
        let mut n_elems: usize = 1;
        for (i, &d) in shape.iter().enumerate() {
            dims[i] = d;
            n_elems = n_elems
                .checked_mul(d)
                .ok_or_else(|| ForgeError::Bounds("tensor element count overflow".into()))?;
        }
        let expected = dtype.byte_size(n_elems)?;
        if data.len() < expected {
            return Err(ForgeError::Bounds(format!(
                "tensor slice too small: got {} bytes, need {} bytes for {:?} {:?}",
                data.len(),
                expected,
                dtype,
                shape
            )));
        }
        Ok(Self {
            dtype,
            dims,
            n_dims: shape.len(),
            data: &data[..expected],
        })
    }

    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.dims[..self.n_dims]
    }

    #[inline]
    pub fn num_elements(&self) -> usize {
        self.dims[..self.n_dims].iter().product()
    }

    /// Number of columns (fastest-varying dimension, GGML `ne[0]`).
    #[inline]
    pub fn cols(&self) -> usize {
        self.dims[0]
    }

    /// Number of rows (`ne[1]` for 2D matrices, 1 for 1D vectors).
    #[inline]
    pub fn rows(&self) -> usize {
        if self.n_dims >= 2 { self.dims[1] } else { 1 }
    }

    /// Row byte stride for row-major 2D matrices (`cols` elements per row).
    #[inline]
    pub fn row_bytes(&self) -> Result<usize> {
        self.dtype.byte_size(self.cols())
    }

    /// Zero-copy slice for a single row of a 2D tensor.
    #[inline]
    pub fn row_slice(&self, row: usize) -> Result<&'a [u8]> {
        if row >= self.rows() {
            return Err(ForgeError::Bounds(format!(
                "row {row} out of range for rows={}",
                self.rows()
            )));
        }
        let stride = self.row_bytes()?;
        let start = row * stride;
        Ok(&self.data[start..start + stride])
    }
}
