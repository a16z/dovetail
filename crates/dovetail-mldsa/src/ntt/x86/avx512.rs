#![allow(clippy::wildcard_imports, clippy::too_many_lines)]
use super::*;

#[derive(Clone, Copy)]
struct NearBlock512 {
    z8: [i32; 16],
    z8q: [i32; 16],
    z4: [i32; 16],
    z4q: [i32; 16],
    z2: [i32; 16],
    z2q: [i32; 16],
    z1: [i32; 16],
    z1q: [i32; 16],
}

const fn build_fwd_near_512() -> [NearBlock512; 8] {
    let zero = [0_i32; 16];
    let mut out = [NearBlock512 {
        z8: zero,
        z8q: zero,
        z4: zero,
        z4q: zero,
        z2: zero,
        z2q: zero,
        z1: zero,
        z1q: zero,
    }; 8];
    let mut b = 0;
    while b < 8 {
        let mut lane = 0;
        while lane < 16 {
            let z8 = ZETAS[16 + 2 * b + (lane / 8)];
            let z4 = ZETAS[32 + 4 * b + (lane / 4)];
            let z2 = ZETAS[64 + 8 * b + (lane / 2)];
            let z1 = ZETAS[128 + 16 * b + lane];
            out[b].z8[lane] = z8;
            out[b].z8q[lane] = z8.wrapping_mul(QINV);
            out[b].z4[lane] = z4;
            out[b].z4q[lane] = z4.wrapping_mul(QINV);
            out[b].z2[lane] = z2;
            out[b].z2q[lane] = z2.wrapping_mul(QINV);
            out[b].z1[lane] = z1;
            out[b].z1q[lane] = z1.wrapping_mul(QINV);
            lane += 1;
        }
        b += 1;
    }
    out
}

const fn build_inv_near_512() -> [NearBlock512; 8] {
    let zero = [0_i32; 16];
    let mut out = [NearBlock512 {
        z8: zero,
        z8q: zero,
        z4: zero,
        z4q: zero,
        z2: zero,
        z2q: zero,
        z1: zero,
        z1q: zero,
    }; 8];
    let mut b = 0;
    while b < 8 {
        let mut lane = 0;
        while lane < 16 {
            let z1 = -ZETAS[255 - (16 * b + lane)];
            let z2 = -ZETAS[127 - (8 * b + (lane / 2))];
            let z4 = -ZETAS[63 - (4 * b + (lane / 4))];
            let z8 = -ZETAS[31 - (2 * b + (lane / 8))];
            out[b].z1[lane] = z1;
            out[b].z1q[lane] = z1.wrapping_mul(QINV);
            out[b].z2[lane] = z2;
            out[b].z2q[lane] = z2.wrapping_mul(QINV);
            out[b].z4[lane] = z4;
            out[b].z4q[lane] = z4.wrapping_mul(QINV);
            out[b].z8[lane] = z8;
            out[b].z8q[lane] = z8.wrapping_mul(QINV);
            lane += 1;
        }
        b += 1;
    }
    out
}

static FWD_NEAR_512: [NearBlock512; 8] = build_fwd_near_512();
static INV_NEAR_512: [NearBlock512; 8] = build_inv_near_512();

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn mont_mul_const(x: __m512i, z: __m512i, zq: __m512i, vq: __m512i) -> __m512i {
    let x_odd = _mm512_srli_epi64::<32>(x);
    let p_even = _mm512_mul_epi32(x, z);
    let p_odd = _mm512_mul_epi32(x_odd, z);
    let t_even = _mm512_mul_epi32(x, zq);
    let t_odd = _mm512_mul_epi32(x_odd, zq);
    let r_even = _mm512_sub_epi64(p_even, _mm512_mul_epi32(t_even, vq));
    let r_odd = _mm512_sub_epi64(p_odd, _mm512_mul_epi32(t_odd, vq));
    _mm512_mask_mov_epi32(_mm512_srli_epi64::<32>(r_even), 0xaaaa, r_odd)
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn mont_mul_lanes(x: __m512i, z: __m512i, zq: __m512i, vq: __m512i) -> __m512i {
    let x_odd = _mm512_srli_epi64::<32>(x);
    let z_odd = _mm512_srli_epi64::<32>(z);
    let zq_odd = _mm512_srli_epi64::<32>(zq);
    let p_even = _mm512_mul_epi32(x, z);
    let p_odd = _mm512_mul_epi32(x_odd, z_odd);
    let t_even = _mm512_mul_epi32(x, zq);
    let t_odd = _mm512_mul_epi32(x_odd, zq_odd);
    let r_even = _mm512_sub_epi64(p_even, _mm512_mul_epi32(t_even, vq));
    let r_odd = _mm512_sub_epi64(p_odd, _mm512_mul_epi32(t_odd, vq));
    _mm512_mask_mov_epi32(_mm512_srli_epi64::<32>(r_even), 0xaaaa, r_odd)
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn mont_prod(x: __m512i, y: __m512i, vqinv: __m512i, vq: __m512i) -> __m512i {
    let x_odd = _mm512_srli_epi64::<32>(x);
    let y_odd = _mm512_srli_epi64::<32>(y);
    let p_even = _mm512_mul_epi32(x, y);
    let p_odd = _mm512_mul_epi32(x_odd, y_odd);
    let t_even = _mm512_mul_epi32(p_even, vqinv);
    let t_odd = _mm512_mul_epi32(p_odd, vqinv);
    let r_even = _mm512_sub_epi64(p_even, _mm512_mul_epi32(t_even, vq));
    let r_odd = _mm512_sub_epi64(p_odd, _mm512_mul_epi32(t_odd, vq));
    _mm512_mask_mov_epi32(_mm512_srli_epi64::<32>(r_even), 0xaaaa, r_odd)
}

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn forward(a: &mut [i32; RING_DEGREE]) {
    let vq = _mm512_set1_epi32(QI);
    let ptr = a.as_mut_ptr();
    // SAFETY: `a` has 256 `i32`s; all offsets stay within `0..256`.
    unsafe {
        for len in [128usize, 64, 32, 16] {
            let first = RING_DEGREE / 2 / len;
            let blocks = RING_DEGREE / (2 * len);
            for b in 0..blocks {
                let z = _mm512_set1_epi32(TWIDDLES[first + b]);
                let zq = _mm512_set1_epi32(TWIDDLES_QINV[first + b]);
                let base = b * 2 * len;
                let mut j = 0;
                while j < len {
                    let p_lo = ptr.add(base + j);
                    let p_hi = ptr.add(base + len + j);
                    let x = _mm512_loadu_si512(p_lo.cast());
                    let y = _mm512_loadu_si512(p_hi.cast());
                    let t = mont_mul_const(y, z, zq, vq);
                    _mm512_storeu_si512(p_lo.cast(), _mm512_add_epi32(x, t));
                    _mm512_storeu_si512(p_hi.cast(), _mm512_sub_epi32(x, t));
                    j += 16;
                }
            }
        }
        // Fused in-register layers: len = 8, 4, 2, 1 over 8 blocks of 32 coefficients.
        let lo8 = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23);
        let hi8 = _mm512_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31);
        let inv8_0 = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23);
        let inv8_1 =
            _mm512_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31);

        let lo4 = _mm512_setr_epi32(0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27);
        let hi4 = _mm512_setr_epi32(4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31);
        let inv4_0 = _mm512_setr_epi32(0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23);
        let inv4_1 =
            _mm512_setr_epi32(8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31);

        let lo2 = _mm512_setr_epi32(0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29);
        let hi2 = _mm512_setr_epi32(2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31);
        let inv2_0 = _mm512_setr_epi32(0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23);
        let inv2_1 =
            _mm512_setr_epi32(8, 9, 24, 25, 10, 11, 26, 27, 12, 13, 28, 29, 14, 15, 30, 31);

        let lo1 = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        let hi1 = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
        let inv1_0 = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
        let inv1_1 =
            _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);

        for (b, near) in FWD_NEAR_512.iter().enumerate() {
            let p0 = ptr.add(32 * b);
            let p1 = ptr.add(32 * b + 16);
            let v0 = _mm512_loadu_si512(p0.cast());
            let v1 = _mm512_loadu_si512(p1.cast());

            // len = 8
            let x = _mm512_permutex2var_epi32(v0, lo8, v1);
            let y = _mm512_permutex2var_epi32(v0, hi8, v1);
            let t = mont_mul_lanes(
                y,
                _mm512_loadu_si512(near.z8.as_ptr().cast()),
                _mm512_loadu_si512(near.z8q.as_ptr().cast()),
                vq,
            );
            let a8 = _mm512_add_epi32(x, t);
            let b8 = _mm512_sub_epi32(x, t);
            let v0 = _mm512_permutex2var_epi32(a8, inv8_0, b8);
            let v1 = _mm512_permutex2var_epi32(a8, inv8_1, b8);

            // len = 4
            let x = _mm512_permutex2var_epi32(v0, lo4, v1);
            let y = _mm512_permutex2var_epi32(v0, hi4, v1);
            let t = mont_mul_lanes(
                y,
                _mm512_loadu_si512(near.z4.as_ptr().cast()),
                _mm512_loadu_si512(near.z4q.as_ptr().cast()),
                vq,
            );
            let a4 = _mm512_add_epi32(x, t);
            let b4 = _mm512_sub_epi32(x, t);
            let v0 = _mm512_permutex2var_epi32(a4, inv4_0, b4);
            let v1 = _mm512_permutex2var_epi32(a4, inv4_1, b4);

            // len = 2
            let x = _mm512_permutex2var_epi32(v0, lo2, v1);
            let y = _mm512_permutex2var_epi32(v0, hi2, v1);
            let t = mont_mul_lanes(
                y,
                _mm512_loadu_si512(near.z2.as_ptr().cast()),
                _mm512_loadu_si512(near.z2q.as_ptr().cast()),
                vq,
            );
            let a2 = _mm512_add_epi32(x, t);
            let b2 = _mm512_sub_epi32(x, t);
            let v0 = _mm512_permutex2var_epi32(a2, inv2_0, b2);
            let v1 = _mm512_permutex2var_epi32(a2, inv2_1, b2);

            // len = 1
            let x = _mm512_permutex2var_epi32(v0, lo1, v1);
            let y = _mm512_permutex2var_epi32(v0, hi1, v1);
            let t = mont_mul_lanes(
                y,
                _mm512_loadu_si512(near.z1.as_ptr().cast()),
                _mm512_loadu_si512(near.z1q.as_ptr().cast()),
                vq,
            );
            let a1 = _mm512_add_epi32(x, t);
            let b1 = _mm512_sub_epi32(x, t);
            _mm512_storeu_si512(p0.cast(), _mm512_permutex2var_epi32(a1, inv1_0, b1));
            _mm512_storeu_si512(p1.cast(), _mm512_permutex2var_epi32(a1, inv1_1, b1));
        }
    }
}

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn inverse(a: &mut [i32; RING_DEGREE]) {
    let vq = _mm512_set1_epi32(QI);
    let ptr = a.as_mut_ptr();
    // SAFETY: `a` has 256 `i32`s; all offsets stay within `0..256`.
    unsafe {
        // Fused in-register layers: len = 1, 2, 4, 8 over 8 blocks of 32 coefficients.
        let lo1 = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        let hi1 = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
        let inv1_0 = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
        let inv1_1 =
            _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);

        let lo2 = _mm512_setr_epi32(0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29);
        let hi2 = _mm512_setr_epi32(2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31);
        let inv2_0 = _mm512_setr_epi32(0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23);
        let inv2_1 =
            _mm512_setr_epi32(8, 9, 24, 25, 10, 11, 26, 27, 12, 13, 28, 29, 14, 15, 30, 31);

        let lo4 = _mm512_setr_epi32(0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27);
        let hi4 = _mm512_setr_epi32(4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31);
        let inv4_0 = _mm512_setr_epi32(0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23);
        let inv4_1 =
            _mm512_setr_epi32(8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31);

        let lo8 = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23);
        let hi8 = _mm512_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31);
        let inv8_0 = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23);
        let inv8_1 =
            _mm512_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31);

        for (b, near) in INV_NEAR_512.iter().enumerate() {
            let p0 = ptr.add(32 * b);
            let p1 = ptr.add(32 * b + 16);
            let v0 = _mm512_loadu_si512(p0.cast());
            let v1 = _mm512_loadu_si512(p1.cast());

            // len = 1
            let x = _mm512_permutex2var_epi32(v0, lo1, v1);
            let y = _mm512_permutex2var_epi32(v0, hi1, v1);
            let s = _mm512_add_epi32(x, y);
            let d = mont_mul_lanes(
                _mm512_sub_epi32(x, y),
                _mm512_loadu_si512(near.z1.as_ptr().cast()),
                _mm512_loadu_si512(near.z1q.as_ptr().cast()),
                vq,
            );
            let v0 = _mm512_permutex2var_epi32(s, inv1_0, d);
            let v1 = _mm512_permutex2var_epi32(s, inv1_1, d);

            // len = 2
            let x = _mm512_permutex2var_epi32(v0, lo2, v1);
            let y = _mm512_permutex2var_epi32(v0, hi2, v1);
            let s = _mm512_add_epi32(x, y);
            let d = mont_mul_lanes(
                _mm512_sub_epi32(x, y),
                _mm512_loadu_si512(near.z2.as_ptr().cast()),
                _mm512_loadu_si512(near.z2q.as_ptr().cast()),
                vq,
            );
            let v0 = _mm512_permutex2var_epi32(s, inv2_0, d);
            let v1 = _mm512_permutex2var_epi32(s, inv2_1, d);

            // len = 4
            let x = _mm512_permutex2var_epi32(v0, lo4, v1);
            let y = _mm512_permutex2var_epi32(v0, hi4, v1);
            let s = _mm512_add_epi32(x, y);
            let d = mont_mul_lanes(
                _mm512_sub_epi32(x, y),
                _mm512_loadu_si512(near.z4.as_ptr().cast()),
                _mm512_loadu_si512(near.z4q.as_ptr().cast()),
                vq,
            );
            let v0 = _mm512_permutex2var_epi32(s, inv4_0, d);
            let v1 = _mm512_permutex2var_epi32(s, inv4_1, d);

            // len = 8
            let x = _mm512_permutex2var_epi32(v0, lo8, v1);
            let y = _mm512_permutex2var_epi32(v0, hi8, v1);
            let s = _mm512_add_epi32(x, y);
            let d = mont_mul_lanes(
                _mm512_sub_epi32(x, y),
                _mm512_loadu_si512(near.z8.as_ptr().cast()),
                _mm512_loadu_si512(near.z8q.as_ptr().cast()),
                vq,
            );
            _mm512_storeu_si512(p0.cast(), _mm512_permutex2var_epi32(s, inv8_0, d));
            _mm512_storeu_si512(p1.cast(), _mm512_permutex2var_epi32(s, inv8_1, d));
        }

        // Whole-vector layers: len = 16, 32, 64.
        for len in [16usize, 32, 64] {
            let top = RING_DEGREE / len;
            let blocks = RING_DEGREE / (2 * len);
            for b in 0..blocks {
                let idx = top - 1 - b;
                let z = _mm512_set1_epi32(NEG_TWIDDLES[idx]);
                let zq = _mm512_set1_epi32(NEG_TWIDDLES_QINV[idx]);
                let base = b * 2 * len;
                let mut j = 0;
                while j < len {
                    let p_lo = ptr.add(base + j);
                    let p_hi = ptr.add(base + len + j);
                    let x = _mm512_loadu_si512(p_lo.cast());
                    let y = _mm512_loadu_si512(p_hi.cast());
                    _mm512_storeu_si512(p_lo.cast(), _mm512_add_epi32(x, y));
                    _mm512_storeu_si512(
                        p_hi.cast(),
                        mont_mul_const(_mm512_sub_epi32(x, y), z, zq, vq),
                    );
                    j += 16;
                }
            }
        }

        // Final layer len = 128 fused with final `F` scaling.
        let z = _mm512_set1_epi32(NEG_TWIDDLES[1]);
        let zq = _mm512_set1_epi32(NEG_TWIDDLES_QINV[1]);
        let f_val = F as i32;
        let vf = _mm512_set1_epi32(f_val);
        let vfq = _mm512_set1_epi32(f_val.wrapping_mul(QINV));
        let mut j = 0;
        while j < 128 {
            let p_lo = ptr.add(j);
            let p_hi = ptr.add(128 + j);
            let x = _mm512_loadu_si512(p_lo.cast());
            let y = _mm512_loadu_si512(p_hi.cast());
            let lo = mont_mul_const(_mm512_add_epi32(x, y), vf, vfq, vq);
            let hi_t = mont_mul_const(_mm512_sub_epi32(x, y), z, zq, vq);
            let hi = mont_mul_const(hi_t, vf, vfq, vq);
            _mm512_storeu_si512(p_lo.cast(), lo);
            _mm512_storeu_si512(p_hi.cast(), hi);
            j += 16;
        }
    }
}

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn add_products(
    sum: &mut [i32; RING_DEGREE],
    x: &[i32; RING_DEGREE],
    y: &[i32; RING_DEGREE],
) {
    let vq = _mm512_set1_epi32(QI);
    let vqinv = _mm512_set1_epi32(QINV);
    // SAFETY: all slices have 256 `i32`s (`16 * 16`).
    unsafe {
        let mut i = 0;
        while i < RING_DEGREE {
            let vx = _mm512_loadu_si512(x.as_ptr().add(i).cast());
            let vy = _mm512_loadu_si512(y.as_ptr().add(i).cast());
            let ps = sum.as_mut_ptr().add(i);
            let vs = _mm512_loadu_si512(ps.cast());
            _mm512_storeu_si512(
                ps.cast(),
                _mm512_add_epi32(vs, mont_prod(vx, vy, vqinv, vq)),
            );
            i += 16;
        }
    }
}

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn add_reversed_products(
    sum: &mut [i32; RING_DEGREE],
    x: &[i32; RING_DEGREE],
    y: &[i32; RING_DEGREE],
) {
    let vq = _mm512_set1_epi32(QI);
    let vqinv = _mm512_set1_epi32(QINV);
    let rev = _mm512_setr_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    // SAFETY: all slices have 256 `i32`s (`16 * 16`).
    unsafe {
        let mut i = 0;
        while i < RING_DEGREE {
            let vx = _mm512_permutexvar_epi32(
                rev,
                _mm512_loadu_si512(x.as_ptr().add(RING_DEGREE - 16 - i).cast()),
            );
            let vy = _mm512_loadu_si512(y.as_ptr().add(i).cast());
            let ps = sum.as_mut_ptr().add(i);
            let vs = _mm512_loadu_si512(ps.cast());
            _mm512_storeu_si512(
                ps.cast(),
                _mm512_add_epi32(vs, mont_prod(vx, vy, vqinv, vq)),
            );
            i += 16;
        }
    }
}
