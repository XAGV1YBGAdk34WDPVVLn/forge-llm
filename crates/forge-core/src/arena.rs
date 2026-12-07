use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::cell::Cell;
use std::ptr::NonNull;

/// 64-byte-aligned pre-allocated bump arena for zero-allocation token decode.
///
/// `alloc_f32(&self)` yields disjoint `&mut [f32]` slices; `reset(&mut self)` requires
/// exclusive access, so Rust's borrow checker statically guarantees no slice outlives a reset.
#[derive(Debug)]
pub struct ScratchArena {
    ptr: NonNull<u8>,
    capacity: usize,
    offset: Cell<usize>,
}

// SAFETY: ScratchArena owns its uniquely allocated heap buffer and is never Sync (Cell is !Sync).
unsafe impl Send for ScratchArena {}

impl ScratchArena {
    const ALIGN: usize = 64;

    pub fn new(capacity_bytes: usize) -> Self {
        let cap = capacity_bytes.max(Self::ALIGN).next_multiple_of(Self::ALIGN);
        let layout = Layout::from_size_align(cap, Self::ALIGN).expect("valid arena layout");
        // SAFETY: layout has non-zero size and power-of-two alignment (64).
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).expect("scratch arena OOM");
        Self {
            ptr,
            capacity: cap,
            offset: Cell::new(0),
        }
    }

    /// Reset arena pointer in O(1) at the start of every decode step.
    /// Requires `&mut self` so no previously allocated `&mut [f32]` slice can be alive.
    #[inline]
    pub fn reset(&mut self) {
        self.offset.set(0);
    }

    /// Allocate a 64-byte-aligned disjoint mutable `f32` slice without heap allocation.
    #[allow(clippy::mut_from_ref)]
    #[inline]
    pub fn alloc_f32(&self, len: usize) -> &mut [f32] {
        let bytes = len
            .checked_mul(std::mem::size_of::<f32>())
            .expect("arena size overflow");
        let start = self.offset.get().next_multiple_of(Self::ALIGN);
        let end = start.checked_add(bytes).expect("arena offset overflow");
        assert!(
            end <= self.capacity,
            "ScratchArena exhausted: need {end} bytes, capacity {} bytes",
            self.capacity
        );
        self.offset.set(end);
        // SAFETY: `start` is 64-byte aligned (divisible by align_of::<f32>()),
        // `end <= self.capacity`, and monotonically advancing `self.offset` guarantees
        // every returned slice is strictly disjoint until `reset(&mut self)`.
        unsafe {
            let p = self.ptr.as_ptr().add(start) as *mut f32;
            std::slice::from_raw_parts_mut(p, len)
        }
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.offset.get()
    }

    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.capacity
    }
}

impl Drop for ScratchArena {
    fn drop(&mut self) {
        let layout = Layout::from_size_align(self.capacity, Self::ALIGN).expect("valid arena layout");
        // SAFETY: `self.ptr` was allocated with `alloc_zeroed(layout)` in `Self::new`.
        unsafe { dealloc(self.ptr.as_ptr(), layout) };
    }
}
