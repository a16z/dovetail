/// Pointer bundle passed in `x6` to the pipelined 5-block expansion + scalar
/// dot kernel so all eight arguments fit in `x0..x7` on both Linux and Darwin
/// `AArch64` ABIs.
#[repr(C)]
pub(super) struct ExpandDotPrevCtx {
    pub(super) overflow_state: *mut [u64; 50],
    pub(super) prev_polys: *const i32,
    pub(super) prev_weights: *const u32,
    pub(super) prev_sums: *mut u64,
}

/// Pointer bundle passed in `x6` to the full-overlap 5-block expansion +
/// scalar matrix + packed `t1` dot kernel so all eight arguments fit in
/// `x0..x7` on both Linux and Darwin `AArch64` ABIs.
#[repr(C)]
pub(super) struct ExpandDotPrevT1Ctx {
    pub(super) overflow_state: *mut [u64; 50],
    pub(super) prev_polys: *const i32,
    pub(super) prev_weights: *const u32,
    pub(super) prev_sums: *mut u64,
    pub(super) t1_packed: *const u8,
    pub(super) t1_weights: *const u32,
    pub(super) t1_sums: *mut u64,
}

/// Constant tables packed at fixed offsets for the fused in-register 5-block
/// expansion kernel: `rc` at `+0`, `idx_lo` at `+192`, `idx_hi` at `+208`,
/// `mask` at `+224`.
#[repr(C, align(16))]
pub(super) struct ExpandInRegTables {
    pub(super) rc: [u64; 24],
    pub(super) idx_lo: [u8; 16],
    pub(super) idx_hi: [u8; 16],
    pub(super) mask: [u32; 4],
}

pub(super) static EXPAND_INREG_TABLES: ExpandInRegTables = ExpandInRegTables {
    rc: ROUND_CONSTANTS,
    idx_lo: [0, 1, 2, 255, 3, 4, 5, 255, 6, 7, 8, 255, 9, 10, 11, 255],
    idx_hi: [4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255, 13, 14, 15, 255],
    mask: [0x7f_ffff; 4],
};

/// Round constants at a fixed address for the assembly permutation.
pub(super) static ROUND_CONSTANTS: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808a,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808b,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008a,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000a,
    0x0000_0000_8000_808b,
    0x8000_0000_0000_008b,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800a,
    0x8000_0000_8000_000a,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];
