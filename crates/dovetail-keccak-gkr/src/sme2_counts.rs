//! macOS Apple Silicon SME2 `BMOPA` row-mask intersection counts for the
//! binary-to-prime lift.
//!
//! For any bitstrings `a` and `b` of length `N = 64 * W`:
//! `bmopa(a, b) = popcount(!(a ^ b)) = N - pop(a) - pop(b) + 2 * pop(a & b)`,
//! so `pop(a & b) = (bmopa(a, b) + pop(a) + pop(b) - N) / 2`.
//! Two 64-mask `BMOPA` passes over each 16-row x `CHUNK_WORDS` chunk compute all
//! 2,048 intersection counts per strip while keeping each chunk bounded below `u32::MAX`.

use core::arch::aarch64::{
    vaddlvq_u8, vaddq_u32, vaddq_u8, vcntq_u8, vdupq_n_u32, vdupq_n_u8, vld1q_u32,
    vreinterpretq_u32_u64, vreinterpretq_u64_u32, vreinterpretq_u8_u32, vshrq_n_u32, vst1q_u32,
    vsubq_u32, vtrn1q_u32, vtrn1q_u64, vtrn2q_u32, vtrn2q_u64,
};
use std::ffi::{c_char, c_int, c_void, CStr};
use std::sync::OnceLock;

#[cfg(any(feature = "prover", feature = "lift-counts-parallel"))]
use rayon::prelude::*;

const LANES: usize = 16;
const NUM_MASKS: usize = 128;
// 1,024 vectors = 64 KiB per 16-row or 16-mask strip; each 64-mask pass touches
// one 16-row source strip plus four 16-mask strips (320 KiB total) and keeps
// `xnor + row_pop + mask_pop <= 3 * 32,768` well below `u32::MAX`.
const CHUNK_WORDS: usize = 512;
/// Maximum row width in `u64` words (matches `x86_counts` and the bridge limit
/// of `2^24` bits so total counts stay strictly below `u32::MAX`).
pub const MAX_ROW_WORDS: usize = 1 << 18;

/// Returns `true` when `row_words` is nonempty and bounded by [`MAX_ROW_WORDS`].
#[must_use]
pub const fn row_words_in_range(row_words: usize) -> bool {
    row_words >= 1 && row_words <= MAX_ROW_WORDS
}
type Vector = [u32; LANES];
type OutTile = [[u32; NUM_MASKS]; LANES];

unsafe extern "C" {
    fn sysctlbyname(
        name: *const c_char,
        old: *mut c_void,
        old_len: *mut usize,
        new: *mut c_void,
        new_len: usize,
    ) -> c_int;
}

fn sysctl_u32(name: &CStr) -> Option<u32> {
    let mut value = 0_u32;
    let mut len = size_of::<u32>();
    // SAFETY: `name` is NUL-terminated; output pointers are valid and aligned.
    let status = unsafe {
        sysctlbyname(
            name.as_ptr(),
            (&raw mut value).cast(),
            &raw mut len,
            core::ptr::null_mut(),
            0,
        )
    };
    (status == 0 && len == size_of::<u32>()).then_some(value)
}

/// Returns `true` when the macOS host reports SME2 + BI32I32 + 64-byte SVL
/// and `DOVETAIL_SME_WORKERS` is not set to `0`.
#[must_use]
pub fn available() -> bool {
    sme2_worker_cap().is_some()
}

/// Parse `DOVETAIL_SME_WORKERS` using the same rules as `dovetail-bit-test::sme2`:
/// absent or `"all"` leaves workers uncapped, numeric zero (`"0"`, `"00"`, ...) disables
/// SME2, positive integers cap the worker count, and invalid values fall back to `1`.
fn parse_worker_limit(setting: Option<&str>) -> Option<usize> {
    match setting {
        Some("all") | None => Some(usize::MAX),
        Some(value) => match value.parse::<usize>() {
            Ok(0) => None,
            Ok(n) => Some(n),
            Err(_) => Some(1),
        },
    }
}

fn sme2_worker_cap() -> Option<usize> {
    static CAP: OnceLock<Option<usize>> = OnceLock::new();
    *CAP.get_or_init(|| {
        let cap = parse_worker_limit(std::env::var("DOVETAIL_SME_WORKERS").ok().as_deref())?;
        let hw = sysctl_u32(c"hw.optional.arm.FEAT_SME2") == Some(1)
            && sysctl_u32(c"hw.optional.arm.SME_BI32I32") == Some(1)
            && sysctl_u32(c"hw.optional.arm.sme_max_svl_b") == Some(64);
        hw.then_some(cap)
    })
}

// The C ABI enters with streaming mode off. Refuse a live or dormant ZA
// (nonzero SVCR) or a streaming vector length other than 64 bytes before
// touching either: return 0 and write nothing. SMSTART and SMSTOP clear the
// vector registers, including the callee-saved low halves of v8-v15. This leaf
// makes no calls in SM.
// x0 points to one row strip, x1 to eight mask strip pointers, and x3 to 16
// rows of 128 u32 results. Each strip holds at least x2 vectors. The loops
// decrement before testing, so the caller must pass a positive count x2.
core::arch::global_asm!(
    r#"
    .arch armv9-a+sme2
    .text
    .globl _dovetail_lift_bmopa_128
    .private_extern _dovetail_lift_bmopa_128
    .p2align 4
_dovetail_lift_bmopa_128:
    mrs x9, SVCR
    cbnz x9, 9f
    rdsvl x9, #1
    cmp x9, #64
    b.ne 9f
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    smstart
    ptrue p0.b

    // Pass 1: masks 0..63 -> out[row][0..64]
    ldp x4, x5, [x1]
    ldp x6, x7, [x1, #16]
    zero {za}
    mov x8, #0
    mov x9, x2
    .p2align 4
2:
    ld1w {z0.s}, p0/z, [x0, x8, lsl #2]
    ld1w {z1.s}, p0/z, [x4, x8, lsl #2]
    ld1w {z2.s}, p0/z, [x5, x8, lsl #2]
    ld1w {z3.s}, p0/z, [x6, x8, lsl #2]
    ld1w {z4.s}, p0/z, [x7, x8, lsl #2]
    bmopa za0.s, p0/m, p0/m, z0.s, z1.s
    bmopa za1.s, p0/m, p0/m, z0.s, z2.s
    bmopa za2.s, p0/m, p0/m, z0.s, z3.s
    bmopa za3.s, p0/m, p0/m, z0.s, z4.s
    add x8, x8, #16
    subs x9, x9, #1
    b.ne 2b

    mov x10, x3
    mov w12, #0
3:
    st1w {za0h.s[w12, 0]}, p0, [x10]
    add x10, x10, #64
    st1w {za1h.s[w12, 0]}, p0, [x10]
    add x10, x10, #64
    st1w {za2h.s[w12, 0]}, p0, [x10]
    add x10, x10, #64
    st1w {za3h.s[w12, 0]}, p0, [x10]
    add x10, x10, #320
    add w12, w12, #1
    cmp w12, #16
    b.ne 3b

    // Pass 2: masks 64..127 -> out[row][64..128]
    ldp x4, x5, [x1, #32]
    ldp x6, x7, [x1, #48]
    zero {za}
    mov x8, #0
    mov x9, x2
    .p2align 4
4:
    ld1w {z0.s}, p0/z, [x0, x8, lsl #2]
    ld1w {z1.s}, p0/z, [x4, x8, lsl #2]
    ld1w {z2.s}, p0/z, [x5, x8, lsl #2]
    ld1w {z3.s}, p0/z, [x6, x8, lsl #2]
    ld1w {z4.s}, p0/z, [x7, x8, lsl #2]
    bmopa za0.s, p0/m, p0/m, z0.s, z1.s
    bmopa za1.s, p0/m, p0/m, z0.s, z2.s
    bmopa za2.s, p0/m, p0/m, z0.s, z3.s
    bmopa za3.s, p0/m, p0/m, z0.s, z4.s
    add x8, x8, #16
    subs x9, x9, #1
    b.ne 4b

    add x10, x3, #256
    mov w12, #0
5:
    st1w {za0h.s[w12, 0]}, p0, [x10]
    add x10, x10, #64
    st1w {za1h.s[w12, 0]}, p0, [x10]
    add x10, x10, #64
    st1w {za2h.s[w12, 0]}, p0, [x10]
    add x10, x10, #64
    st1w {za3h.s[w12, 0]}, p0, [x10]
    add x10, x10, #320
    add w12, w12, #1
    cmp w12, #16
    b.ne 5b

    smstop
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
    mov w0, #1
    ret
9:
    mov w0, #0
    ret
"#,
    options(raw)
);

unsafe extern "C" {
    fn dovetail_lift_bmopa_128(
        row_strip: *const Vector,
        mask_strips: *const *const Vector,
        vectors: usize,
        out: *mut OutTile,
    ) -> u32;
}

/// Transpose up to 16 rows of `chunk_words` u64s starting at `word_off` into
/// `2 * chunk_words` SME2 `[u32; 16]` vectors, returning each row's popcount.
#[inline]
fn pack_strip_and_pops(
    src: &[u64],
    row_words: usize,
    row_start: usize,
    valid_rows: usize,
    word_off: usize,
    chunk_words: usize,
    dst: &mut [Vector],
) -> [u32; LANES] {
    let mut pops = [0_u32; LANES];
    let vec_pairs = chunk_words / 2;
    let has_tail = chunk_words % 2 == 1;

    // Fast path: 4 rows x 4 u32s (2 u64s) NEON 4x4 transpose + byte popcount.
    let mut g = 0;
    while g < 4 {
        let lane0 = 4 * g;
        if lane0 >= valid_rows {
            for v in &mut dst[..2 * chunk_words] {
                v[lane0..lane0 + 4].fill(0);
            }
            g += 1;
            continue;
        }
        if lane0 + 4 <= valid_rows {
            let [p0, p1, p2, p3] = core::array::from_fn(|l| {
                src[(row_start + lane0 + l) * row_words + word_off..][..chunk_words].as_ptr()
            });
            let mut k = 0;
            while k < vec_pairs {
                let batch = (vec_pairs - k).min(31);
                // SAFETY: NEON is baseline on AArch64 little-endian. Each pointer covers
                // `chunk_words` words, and `2 * (k + i) + 2 <= 2 * vec_pairs <= chunk_words`.
                // `lane0 + 4 <= 16`, and `dst` is indexed with bounds checks.
                unsafe {
                    let mut a0 = vdupq_n_u8(0);
                    let mut a1 = vdupq_n_u8(0);
                    let mut a2 = vdupq_n_u8(0);
                    let mut a3 = vdupq_n_u8(0);
                    for i in 0..batch {
                        let off = 2 * (k + i);
                        let r0 = vld1q_u32(p0.add(off).cast::<u32>());
                        let r1 = vld1q_u32(p1.add(off).cast::<u32>());
                        let r2 = vld1q_u32(p2.add(off).cast::<u32>());
                        let r3 = vld1q_u32(p3.add(off).cast::<u32>());
                        a0 = vaddq_u8(a0, vcntq_u8(vreinterpretq_u8_u32(r0)));
                        a1 = vaddq_u8(a1, vcntq_u8(vreinterpretq_u8_u32(r1)));
                        a2 = vaddq_u8(a2, vcntq_u8(vreinterpretq_u8_u32(r2)));
                        a3 = vaddq_u8(a3, vcntq_u8(vreinterpretq_u8_u32(r3)));

                        let t0 = vtrn1q_u32(r0, r1);
                        let t1 = vtrn2q_u32(r0, r1);
                        let t2 = vtrn1q_u32(r2, r3);
                        let t3 = vtrn2q_u32(r2, r3);
                        let c0 = vreinterpretq_u32_u64(vtrn1q_u64(
                            vreinterpretq_u64_u32(t0),
                            vreinterpretq_u64_u32(t2),
                        ));
                        let c1 = vreinterpretq_u32_u64(vtrn1q_u64(
                            vreinterpretq_u64_u32(t1),
                            vreinterpretq_u64_u32(t3),
                        ));
                        let c2 = vreinterpretq_u32_u64(vtrn2q_u64(
                            vreinterpretq_u64_u32(t0),
                            vreinterpretq_u64_u32(t2),
                        ));
                        let c3 = vreinterpretq_u32_u64(vtrn2q_u64(
                            vreinterpretq_u64_u32(t1),
                            vreinterpretq_u64_u32(t3),
                        ));
                        let dv = 4 * (k + i);
                        vst1q_u32(dst[dv].as_mut_ptr().add(lane0), c0);
                        vst1q_u32(dst[dv + 1].as_mut_ptr().add(lane0), c1);
                        vst1q_u32(dst[dv + 2].as_mut_ptr().add(lane0), c2);
                        vst1q_u32(dst[dv + 3].as_mut_ptr().add(lane0), c3);
                    }
                    pops[lane0] += u32::from(vaddlvq_u8(a0));
                    pops[lane0 + 1] += u32::from(vaddlvq_u8(a1));
                    pops[lane0 + 2] += u32::from(vaddlvq_u8(a2));
                    pops[lane0 + 3] += u32::from(vaddlvq_u8(a3));
                }
                k += batch;
            }
            if has_tail {
                let tail_w = word_off + 2 * vec_pairs;
                let dv = 4 * vec_pairs;
                for l in 0..4 {
                    let w = src[(row_start + lane0 + l) * row_words + tail_w];
                    pops[lane0 + l] += w.count_ones();
                    dst[dv][lane0 + l] = w as u32;
                    dst[dv + 1][lane0 + l] = (w >> 32) as u32;
                }
            }
        } else {
            for v in &mut dst[..2 * chunk_words] {
                v[lane0..lane0 + 4].fill(0);
            }
            for lane in lane0..valid_rows {
                let row = &src[(row_start + lane) * row_words + word_off..][..chunk_words];
                let mut pop = 0_u32;
                for (wi, &w) in row.iter().enumerate() {
                    pop += w.count_ones();
                    dst[2 * wi][lane] = w as u32;
                    dst[2 * wi + 1][lane] = (w >> 32) as u32;
                }
                pops[lane] = pop;
            }
        }
        g += 1;
    }
    pops
}

/// Try to fill `counts` (`num_rows * 128`) using macOS SME2 `BMOPA`.
/// Returns `true` if SME2 handled the call, `false` to fall back to NEON.
/// Requires `row_words` in `1..=MAX_ROW_WORDS` (matching `x86_counts` and the bridge limit).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn try_fill_rows_128(
    bits: &[u64],
    row_words: usize,
    masks: &[u64],
    counts: &mut [u32],
) -> bool {
    let Some(worker_cap) = sme2_worker_cap() else {
        return false;
    };
    if bits.is_empty() || !row_words_in_range(row_words) || !bits.len().is_multiple_of(row_words) {
        return false;
    }
    let num_rows = bits.len() / row_words;
    if masks.len() < NUM_MASKS * row_words || counts.len() != num_rows * NUM_MASKS {
        return false;
    }
    // Pre-pack masks in `CHUNK_WORDS`-word chunks (eight 16-mask strips, 64 KiB each;
    // each 64-mask BMOPA pass reads one source strip + four 16-mask strips = 320 KiB).
    let num_chunks = row_words.div_ceil(CHUNK_WORDS);
    let mut mask_chunks: Vec<(usize, Vec<Vector>, [u32; NUM_MASKS])> =
        Vec::with_capacity(num_chunks);
    for chunk in 0..num_chunks {
        let word_off = chunk * CHUNK_WORDS;
        let len = (row_words - word_off).min(CHUNK_WORDS);
        let strip_vecs = 2 * len;
        let mut strips = vec![[0_u32; LANES]; 8 * strip_vecs];
        let mut mask_pops = [0_u32; NUM_MASKS];
        for s in 0..8 {
            let pops = pack_strip_and_pops(
                masks,
                row_words,
                s * LANES,
                LANES,
                word_off,
                len,
                &mut strips[s * strip_vecs..(s + 1) * strip_vecs],
            );
            mask_pops[s * LANES..(s + 1) * LANES].copy_from_slice(&pops);
        }
        mask_chunks.push((len, strips, mask_pops));
    }

    let process_batch = |(batch_idx, out_batch): (usize, &mut [u32])| -> bool {
        let row_start = batch_idx * LANES;
        let valid_rows = (num_rows - row_start).min(LANES);
        out_batch.fill(0);
        let max_vecs = 2 * row_words.min(CHUNK_WORDS);
        let mut row_strip = vec![[0_u32; LANES]; max_vecs];
        let mut tile = [[0_u32; NUM_MASKS]; LANES];

        for (chunk, (len, strips, mask_pops)) in mask_chunks.iter().enumerate() {
            let word_off = chunk * CHUNK_WORDS;
            let strip_vecs = 2 * *len;
            let row_pops = pack_strip_and_pops(
                bits,
                row_words,
                row_start,
                valid_rows,
                word_off,
                *len,
                &mut row_strip[..strip_vecs],
            );
            let mask_ptrs: [*const Vector; 8] =
                core::array::from_fn(|s| strips[s * strip_vecs..].as_ptr());
            // SAFETY: `sme2_worker_cap` checked SME2, SME_BI32I32 and the vector length.
            // The leaf checks this thread's vector length and SM/ZA state. Chunks are
            // nonempty, so `strip_vecs > 0`. The row strip and all eight mask strips
            // hold `strip_vecs` vectors, and `tile` holds 16 rows of 128 counts.
            let ok = unsafe {
                dovetail_lift_bmopa_128(
                    row_strip.as_ptr(),
                    mask_ptrs.as_ptr(),
                    strip_vecs,
                    &raw mut tile,
                )
            };
            if ok == 0 {
                return false;
            }
            let total_bits = (64 * *len) as u32;
            // SAFETY: NEON is baseline on AArch64; `NUM_MASKS == 128` is a multiple of 4.
            // By `xnor + row_pop + mask_pop = total_bits + 2 * pop(row & mask)`, the
            // sum never overflows `u32` (<= 3 * 32,768) and never underflows `total_bits`.
            unsafe {
                let v_n = vdupq_n_u32(total_bits);
                for r in 0..valid_rows {
                    let v_rp = vdupq_n_u32(row_pops[r]);
                    let dst_ptr = out_batch.as_mut_ptr().add(r * NUM_MASKS);
                    let src_ptr = tile[r].as_ptr();
                    let mp_ptr = mask_pops.as_ptr();
                    for m in (0..NUM_MASKS).step_by(4) {
                        let xnor = vld1q_u32(src_ptr.add(m));
                        let mp = vld1q_u32(mp_ptr.add(m));
                        let prev = vld1q_u32(dst_ptr.add(m));
                        let and_cnt =
                            vshrq_n_u32::<1>(vsubq_u32(vaddq_u32(vaddq_u32(xnor, v_rp), mp), v_n));
                        vst1q_u32(dst_ptr.add(m), vaddq_u32(prev, and_cnt));
                    }
                }
            }
        }
        true
    };

    #[cfg(any(feature = "prover", feature = "lift-counts-parallel"))]
    let all_ok = if worker_cap == 1 {
        counts
            .chunks_mut(LANES * NUM_MASKS)
            .enumerate()
            .all(process_batch)
    } else {
        let num_batches = counts.len().div_ceil(LANES * NUM_MASKS);
        let group_batches = if worker_cap < num_batches {
            num_batches.div_ceil(worker_cap)
        } else {
            1
        };
        counts
            .par_chunks_mut(group_batches * LANES * NUM_MASKS)
            .enumerate()
            .map(|(g, group_out)| {
                let base = g * group_batches;
                group_out
                    .chunks_mut(LANES * NUM_MASKS)
                    .enumerate()
                    .all(|(i, out_batch)| process_batch((base + i, out_batch)))
            })
            .reduce(|| true, |a, b| a && b)
    };
    #[cfg(not(any(feature = "prover", feature = "lift-counts-parallel")))]
    let all_ok = {
        let _ = worker_cap;
        counts
            .chunks_mut(LANES * NUM_MASKS)
            .enumerate()
            .all(process_batch)
    };

    all_ok
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether this process can run the SME2 kernel. The skip message goes
    /// straight to stderr, because libtest hides `eprintln!` output of tests
    /// that pass. `DOVETAIL_REQUIRE_SME2=1` turns a skip into a failure.
    fn available_or_skip(test: &str) -> bool {
        use std::io::Write as _;
        match std::env::var("DOVETAIL_REQUIRE_SME2").as_deref() {
            Ok("1") => assert!(available(), "{test}: SME2 BMOPA unavailable or disabled"),
            Ok("0") | Err(std::env::VarError::NotPresent) => {}
            _ => panic!("DOVETAIL_REQUIRE_SME2 must be 0, 1 or unset"),
        }
        if !available() {
            writeln!(
                std::io::stderr(),
                "skipped {test}: SME2 BMOPA unavailable or disabled"
            )
            .unwrap();
        }
        available()
    }

    #[test]
    fn row_words_width_predicate_enforces_bridge_limit() {
        assert!(!row_words_in_range(0));
        assert!(row_words_in_range(1));
        assert!(row_words_in_range(MAX_ROW_WORDS));
        assert!(!row_words_in_range(MAX_ROW_WORDS + 1));
        assert!(!try_fill_rows_128(&[], 1, &[], &mut []));
        let mut out = [0_u32; NUM_MASKS];
        assert!(!try_fill_rows_128(&[1], 0, &[1; NUM_MASKS], &mut out));
    }

    #[test]
    fn sme2_matches_scalar_across_rows_and_chunk_boundaries() {
        let mut state = 0x51a7_3c91_20f4_88ab_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            state
        };
        let available = available_or_skip("row counts against scalar");
        for num_rows in [1_usize, 3, 4, 5, 15, 16, 17] {
            for row_words in [1_usize, 64, 511, 512, 513] {
                let bits: Vec<u64> = (0..num_rows * row_words).map(|_| next()).collect();
                let masks: Vec<u64> = (0..NUM_MASKS * row_words).map(|_| next()).collect();
                let mut got = vec![0_u32; num_rows * NUM_MASKS];
                let ran = try_fill_rows_128(&bits, row_words, &masks, &mut got);
                assert_eq!(ran, available, "rows={num_rows} row_words={row_words}");
                if ran {
                    let mut want = vec![0_u32; num_rows * NUM_MASKS];
                    for r in 0..num_rows {
                        for m in 0..NUM_MASKS {
                            let mut sum = 0_u32;
                            for w in 0..row_words {
                                sum += (bits[r * row_words + w] & masks[m * row_words + w])
                                    .count_ones();
                            }
                            want[r * NUM_MASKS + m] = sum;
                        }
                    }
                    assert_eq!(got, want, "rows={num_rows} row_words={row_words}");
                }
            }
        }
    }

    #[test]
    fn worker_limit_parser_matches_sme2_contract() {
        assert_eq!(parse_worker_limit(None), Some(usize::MAX));
        assert_eq!(parse_worker_limit(Some("all")), Some(usize::MAX));
        assert_eq!(parse_worker_limit(Some("0")), None);
        assert_eq!(parse_worker_limit(Some("00")), None);
        assert_eq!(parse_worker_limit(Some("1")), Some(1));
        assert_eq!(parse_worker_limit(Some("2")), Some(2));
        assert_eq!(parse_worker_limit(Some("bad")), Some(1));
        assert_eq!(parse_worker_limit(Some("")), Some(1));
    }
}
