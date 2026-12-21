#![allow(clippy::wildcard_imports, clippy::too_many_lines)]
use super::*;

#[derive(Clone, Copy)]
struct NearBlock256 {
    z4: [i32; 8],
    z4q: [i32; 8],
    z2: [i32; 8],
    z2q: [i32; 8],
    z1: [i32; 8],
    z1q: [i32; 8],
}

const fn build_fwd_near_256() -> [NearBlock256; 16] {
    let zero = [0_i32; 8];
    let mut out = [NearBlock256 {
        z4: zero,
        z4q: zero,
        z2: zero,
        z2q: zero,
        z1: zero,
        z1q: zero,
    }; 16];
    let mut b = 0;
    while b < 16 {
        // len = 4: x = [0,1,2,3 | 8,9,10,11], y = [4,5,6,7 | 12,13,14,15]
        // lanes 0..4 use ZETAS[32 + 2*b], lanes 4..8 use ZETAS[32 + 2*b + 1]
        let z4_0 = ZETAS[32 + 2 * b];
        let z4_1 = ZETAS[32 + 2 * b + 1];
        let mut lane = 0;
        while lane < 8 {
            let z4 = if lane < 4 { z4_0 } else { z4_1 };
            out[b].z4[lane] = z4;
            out[b].z4q[lane] = z4.wrapping_mul(QINV);
            lane += 1;
        }
        // len = 2 after unpacklo/hi_epi64 on (a4=[0..4, 8..12], b4=[4..8, 12..16]):
        // x = [0,1, 4,5 | 8,9, 12,13], y = [2,3, 6,7 | 10,11, 14,15]
        let z2s = [
            ZETAS[64 + 4 * b],
            ZETAS[64 + 4 * b],
            ZETAS[64 + 4 * b + 1],
            ZETAS[64 + 4 * b + 1],
            ZETAS[64 + 4 * b + 2],
            ZETAS[64 + 4 * b + 2],
            ZETAS[64 + 4 * b + 3],
            ZETAS[64 + 4 * b + 3],
        ];
        // len = 1 after unpacklo/hi_epi32 on (a2=[0,1,4,5|8,9,12,13], b2=[2,3,6,7|10,11,14,15]):
        // x = [0, 2, 4, 6 | 8, 10, 12, 14], y = [1, 3, 5, 7 | 9, 11, 13, 15]
        //Wait: unpacklo_epi32([0,1,4,5], [2,3,6,7]) = [0,2,1,3]! Check below!
        // Instead we use permute/unpack exact lane order:
        // On lane0: a2=[0,1,4,5], b2=[2,3,6,7].
        // After unpacklo_epi64(a2, b2) = [0,1, 2,3] and unpackhi_epi64(a2, b2) = [4,5, 6,7]!
        // That restores linear order v0=[0..4, 8..12]? No, [0,1,2,3 | 8,9,10,11] and [4,5,6,7 | 12,13,14,15]!
        // Then unpacklo/hi_epi32 gives pairs:
        //   p0 = unpacklo_epi32(u0, u1) = [0,4, 1,5 | 8,12, 9,13] -- no!
        // Better: for len=1 on linear u0=[0,1,2,3 | 8,9,10,11] and u1=[4,5,6,7 | 12,13,14,15]:
        //   even = [0,2,4,6 | 8,10,12,14] via _mm256_shuffle_ps / permute!
        // Let's keep z1 in exact linear pair order [0,1,2,3, 4,5,6,7]:
        let mut l = 0;
        while l < 8 {
            out[b].z2[l] = z2s[l];
            out[b].z2q[l] = z2s[l].wrapping_mul(QINV);
            let z1 = ZETAS[128 + 8 * b + l];
            out[b].z1[l] = z1;
            out[b].z1q[l] = z1.wrapping_mul(QINV);
            l += 1;
        }
        b += 1;
    }
    out
}

const fn build_inv_near_256() -> [NearBlock256; 16] {
    let zero = [0_i32; 8];
    let mut out = [NearBlock256 {
        z4: zero,
        z4q: zero,
        z2: zero,
        z2q: zero,
        z1: zero,
        z1q: zero,
    }; 16];
    let mut b = 0;
    while b < 16 {
        let mut l = 0;
        while l < 8 {
            let z1 = -ZETAS[255 - (8 * b + l)];
            let z2 = -ZETAS[127 - (4 * b + (l / 2))];
            let z4 = -ZETAS[63 - (2 * b + (l / 4))];
            out[b].z1[l] = z1;
            out[b].z1q[l] = z1.wrapping_mul(QINV);
            out[b].z2[l] = z2;
            out[b].z2q[l] = z2.wrapping_mul(QINV);
            out[b].z4[l] = z4;
            out[b].z4q[l] = z4.wrapping_mul(QINV);
            l += 1;
        }
        b += 1;
    }
    out
}

static FWD_NEAR_256: [NearBlock256; 16] = build_fwd_near_256();
static INV_NEAR_256: [NearBlock256; 16] = build_inv_near_256();

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn mont_mul_const(x: __m256i, z: __m256i, zq: __m256i, vq: __m256i) -> __m256i {
    let x_odd = _mm256_srli_epi64::<32>(x);
    let p_even = _mm256_mul_epi32(x, z);
    let p_odd = _mm256_mul_epi32(x_odd, z);
    let t_even = _mm256_mul_epi32(x, zq);
    let t_odd = _mm256_mul_epi32(x_odd, zq);
    let r_even = _mm256_sub_epi64(p_even, _mm256_mul_epi32(t_even, vq));
    let r_odd = _mm256_sub_epi64(p_odd, _mm256_mul_epi32(t_odd, vq));
    _mm256_blend_epi32::<0xaa>(_mm256_srli_epi64::<32>(r_even), r_odd)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn mont_mul_lanes(x: __m256i, z: __m256i, zq: __m256i, vq: __m256i) -> __m256i {
    let x_odd = _mm256_srli_epi64::<32>(x);
    let z_odd = _mm256_srli_epi64::<32>(z);
    let zq_odd = _mm256_srli_epi64::<32>(zq);
    let p_even = _mm256_mul_epi32(x, z);
    let p_odd = _mm256_mul_epi32(x_odd, z_odd);
    let t_even = _mm256_mul_epi32(x, zq);
    let t_odd = _mm256_mul_epi32(x_odd, zq_odd);
    let r_even = _mm256_sub_epi64(p_even, _mm256_mul_epi32(t_even, vq));
    let r_odd = _mm256_sub_epi64(p_odd, _mm256_mul_epi32(t_odd, vq));
    _mm256_blend_epi32::<0xaa>(_mm256_srli_epi64::<32>(r_even), r_odd)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn mont_prod(x: __m256i, y: __m256i, vqinv: __m256i, vq: __m256i) -> __m256i {
    let x_odd = _mm256_srli_epi64::<32>(x);
    let y_odd = _mm256_srli_epi64::<32>(y);
    let p_even = _mm256_mul_epi32(x, y);
    let p_odd = _mm256_mul_epi32(x_odd, y_odd);
    let t_even = _mm256_mul_epi32(p_even, vqinv);
    let t_odd = _mm256_mul_epi32(p_odd, vqinv);
    let r_even = _mm256_sub_epi64(p_even, _mm256_mul_epi32(t_even, vq));
    let r_odd = _mm256_sub_epi64(p_odd, _mm256_mul_epi32(t_odd, vq));
    _mm256_blend_epi32::<0xaa>(_mm256_srli_epi64::<32>(r_even), r_odd)
}

/// Extract even (`[0,2,4,6, 8,10,12,14]`) and odd (`[1,3,5,7, 9,11,13,15]`) lanes from `(v0, v1)`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn split_even_odd(v0: __m256i, v1: __m256i) -> (__m256i, __m256i) {
    let idx = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    let p0 = _mm256_permutevar8x32_epi32(v0, idx); // [0,2,4,6 | 1,3,5,7]
    let p1 = _mm256_permutevar8x32_epi32(v1, idx); // [8,10,12,14 | 9,11,13,15]
    let even = _mm256_permute2x128_si256::<0x20>(p0, p1);
    let odd = _mm256_permute2x128_si256::<0x31>(p0, p1);
    (even, odd)
}

/// Merge even (`[0,2,4,6, 8,10,12,14]`) and odd (`[1,3,5,7, 9,11,13,15]`) back into `(v0, v1)`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn merge_even_odd(even: __m256i, odd: __m256i) -> (__m256i, __m256i) {
    let lo = _mm256_unpacklo_epi32(even, odd); // [0,1,2,3 | 8,9,10,11]
    let hi = _mm256_unpackhi_epi32(even, odd); // [4,5,6,7 | 12,13,14,15]
    let v0 = _mm256_permute2x128_si256::<0x20>(lo, hi); // [0..8]
    let v1 = _mm256_permute2x128_si256::<0x31>(lo, hi); // [8..16]
    (v0, v1)
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn forward(a: &mut [i32; RING_DEGREE]) {
    let vq = _mm256_set1_epi32(QI);
    let ptr = a.as_mut_ptr();
    // SAFETY: `a` has 256 `i32`s; all offsets stay within `0..256`.
    unsafe {
        for len in [128usize, 64, 32, 16, 8] {
            let first = RING_DEGREE / 2 / len;
            let blocks = RING_DEGREE / (2 * len);
            for b in 0..blocks {
                let z = _mm256_set1_epi32(TWIDDLES[first + b]);
                let zq = _mm256_set1_epi32(TWIDDLES_QINV[first + b]);
                let base = b * 2 * len;
                let mut j = 0;
                while j < len {
                    let p_lo = ptr.add(base + j);
                    let p_hi = ptr.add(base + len + j);
                    let x = _mm256_loadu_si256(p_lo.cast());
                    let y = _mm256_loadu_si256(p_hi.cast());
                    let t = mont_mul_const(y, z, zq, vq);
                    _mm256_storeu_si256(p_lo.cast(), _mm256_add_epi32(x, t));
                    _mm256_storeu_si256(p_hi.cast(), _mm256_sub_epi32(x, t));
                    j += 8;
                }
            }
        }
        // Fused in-register layers: len = 4, 2, 1 over 16 blocks of 16 coefficients.
        for (b, near) in FWD_NEAR_256.iter().enumerate() {
            let p0 = ptr.add(16 * b);
            let p1 = ptr.add(16 * b + 8);
            let v0 = _mm256_loadu_si256(p0.cast()); // [0..4 | 4..8]
            let v1 = _mm256_loadu_si256(p1.cast()); // [8..12 | 12..16]

            // len = 4
            let x4 = _mm256_permute2x128_si256::<0x20>(v0, v1); // [0..4 | 8..12]
            let y4 = _mm256_permute2x128_si256::<0x31>(v0, v1); // [4..8 | 12..16]
            let t4 = mont_mul_lanes(
                y4,
                _mm256_loadu_si256(near.z4.as_ptr().cast()),
                _mm256_loadu_si256(near.z4q.as_ptr().cast()),
                vq,
            );
            let a4 = _mm256_add_epi32(x4, t4); // [0..4 | 8..12]
            let b4 = _mm256_sub_epi32(x4, t4); // [4..8 | 12..16]

            // len = 2: unpacklo_epi64 -> [0,1, 4,5 | 8,9, 12,13], unpackhi_epi64 -> [2,3, 6,7 | 10,11, 14,15]
            let x2 = _mm256_unpacklo_epi64(a4, b4);
            let y2 = _mm256_unpackhi_epi64(a4, b4);
            let t2 = mont_mul_lanes(
                y2,
                _mm256_loadu_si256(near.z2.as_ptr().cast()),
                _mm256_loadu_si256(near.z2q.as_ptr().cast()),
                vq,
            );
            let a2 = _mm256_add_epi32(x2, t2); // [0,1, 4,5 | 8,9, 12,13]
            let b2 = _mm256_sub_epi32(x2, t2); // [2,3, 6,7 | 10,11, 14,15]
                                               // Restore linear order into (u0=[0..8], u1=[8..16])
            let u_lo = _mm256_unpacklo_epi64(a2, b2); // [0,1,2,3 | 8,9,10,11]
            let u_hi = _mm256_unpackhi_epi64(a2, b2); // [4,5,6,7 | 12,13,14,15]
            let v0 = _mm256_permute2x128_si256::<0x20>(u_lo, u_hi);
            let v1 = _mm256_permute2x128_si256::<0x31>(u_lo, u_hi);

            // len = 1
            let (x1, y1) = split_even_odd(v0, v1);
            let t1 = mont_mul_lanes(
                y1,
                _mm256_loadu_si256(near.z1.as_ptr().cast()),
                _mm256_loadu_si256(near.z1q.as_ptr().cast()),
                vq,
            );
            let (out0, out1) = merge_even_odd(_mm256_add_epi32(x1, t1), _mm256_sub_epi32(x1, t1));
            _mm256_storeu_si256(p0.cast(), out0);
            _mm256_storeu_si256(p1.cast(), out1);
        }
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn inverse(a: &mut [i32; RING_DEGREE]) {
    let vq = _mm256_set1_epi32(QI);
    let ptr = a.as_mut_ptr();
    // SAFETY: `a` has 256 `i32`s; all offsets stay within `0..256`.
    unsafe {
        // Fused in-register layers: len = 1, 2, 4 over 16 blocks of 16 coefficients.
        for (b, near) in INV_NEAR_256.iter().enumerate() {
            let p0 = ptr.add(16 * b);
            let p1 = ptr.add(16 * b + 8);
            let v0 = _mm256_loadu_si256(p0.cast());
            let v1 = _mm256_loadu_si256(p1.cast());

            // len = 1
            let (x1, y1) = split_even_odd(v0, v1);
            let s1 = _mm256_add_epi32(x1, y1);
            let d1 = mont_mul_lanes(
                _mm256_sub_epi32(x1, y1),
                _mm256_loadu_si256(near.z1.as_ptr().cast()),
                _mm256_loadu_si256(near.z1q.as_ptr().cast()),
                vq,
            );
            // Reorder into u_lo=[0,1,2,3 | 8,9,10,11], u_hi=[4,5,6,7 | 12,13,14,15]
            let u_lo = _mm256_unpacklo_epi32(s1, d1);
            let u_hi = _mm256_unpackhi_epi32(s1, d1);

            // len = 2
            let x2 = _mm256_unpacklo_epi64(u_lo, u_hi); // [0,1, 4,5 | 8,9, 12,13]
            let y2 = _mm256_unpackhi_epi64(u_lo, u_hi); // [2,3, 6,7 | 10,11, 14,15]
            let s2 = _mm256_add_epi32(x2, y2);
            let d2 = mont_mul_lanes(
                _mm256_sub_epi32(x2, y2),
                _mm256_loadu_si256(near.z2.as_ptr().cast()),
                _mm256_loadu_si256(near.z2q.as_ptr().cast()),
                vq,
            );
            // a4 = [0,1,2,3 | 8,9,10,11], b4 = [4,5,6,7 | 12,13,14,15]
            let x4 = _mm256_unpacklo_epi64(s2, d2);
            let y4 = _mm256_unpackhi_epi64(s2, d2);

            // len = 4
            let s4 = _mm256_add_epi32(x4, y4); // [0..4 | 8..12]
            let d4 = mont_mul_lanes(
                _mm256_sub_epi32(x4, y4),
                _mm256_loadu_si256(near.z4.as_ptr().cast()),
                _mm256_loadu_si256(near.z4q.as_ptr().cast()),
                vq,
            );
            _mm256_storeu_si256(p0.cast(), _mm256_permute2x128_si256::<0x20>(s4, d4));
            _mm256_storeu_si256(p1.cast(), _mm256_permute2x128_si256::<0x31>(s4, d4));
        }

        // Whole-vector layers: len = 8, 16, 32, 64.
        for len in [8usize, 16, 32, 64] {
            let top = RING_DEGREE / len;
            let blocks = RING_DEGREE / (2 * len);
            for b in 0..blocks {
                let idx = top - 1 - b;
                let z = _mm256_set1_epi32(NEG_TWIDDLES[idx]);
                let zq = _mm256_set1_epi32(NEG_TWIDDLES_QINV[idx]);
                let base = b * 2 * len;
                let mut j = 0;
                while j < len {
                    let p_lo = ptr.add(base + j);
                    let p_hi = ptr.add(base + len + j);
                    let x = _mm256_loadu_si256(p_lo.cast());
                    let y = _mm256_loadu_si256(p_hi.cast());
                    _mm256_storeu_si256(p_lo.cast(), _mm256_add_epi32(x, y));
                    _mm256_storeu_si256(
                        p_hi.cast(),
                        mont_mul_const(_mm256_sub_epi32(x, y), z, zq, vq),
                    );
                    j += 8;
                }
            }
        }

        // Final layer len = 128 fused with final `F` scaling.
        let z = _mm256_set1_epi32(NEG_TWIDDLES[1]);
        let zq = _mm256_set1_epi32(NEG_TWIDDLES_QINV[1]);
        let f_val = F as i32;
        let vf = _mm256_set1_epi32(f_val);
        let vfq = _mm256_set1_epi32(f_val.wrapping_mul(QINV));
        let mut j = 0;
        while j < 128 {
            let p_lo = ptr.add(j);
            let p_hi = ptr.add(128 + j);
            let x = _mm256_loadu_si256(p_lo.cast());
            let y = _mm256_loadu_si256(p_hi.cast());
            let lo = mont_mul_const(_mm256_add_epi32(x, y), vf, vfq, vq);
            let hi_t = mont_mul_const(_mm256_sub_epi32(x, y), z, zq, vq);
            let hi = mont_mul_const(hi_t, vf, vfq, vq);
            _mm256_storeu_si256(p_lo.cast(), lo);
            _mm256_storeu_si256(p_hi.cast(), hi);
            j += 8;
        }
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn add_products(
    sum: &mut [i32; RING_DEGREE],
    x: &[i32; RING_DEGREE],
    y: &[i32; RING_DEGREE],
) {
    let vq = _mm256_set1_epi32(QI);
    let vqinv = _mm256_set1_epi32(QINV);
    // SAFETY: all slices have 256 `i32`s (`32 * 8`).
    unsafe {
        let mut i = 0;
        while i < RING_DEGREE {
            let vx = _mm256_loadu_si256(x.as_ptr().add(i).cast());
            let vy = _mm256_loadu_si256(y.as_ptr().add(i).cast());
            let ps = sum.as_mut_ptr().add(i);
            let vs = _mm256_loadu_si256(ps.cast());
            _mm256_storeu_si256(
                ps.cast(),
                _mm256_add_epi32(vs, mont_prod(vx, vy, vqinv, vq)),
            );
            i += 8;
        }
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn add_reversed_products(
    sum: &mut [i32; RING_DEGREE],
    x: &[i32; RING_DEGREE],
    y: &[i32; RING_DEGREE],
) {
    let vq = _mm256_set1_epi32(QI);
    let vqinv = _mm256_set1_epi32(QINV);
    let rev = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    // SAFETY: all slices have 256 `i32`s (`32 * 8`).
    unsafe {
        let mut i = 0;
        while i < RING_DEGREE {
            let vx = _mm256_permutevar8x32_epi32(
                _mm256_loadu_si256(x.as_ptr().add(RING_DEGREE - 8 - i).cast()),
                rev,
            );
            let vy = _mm256_loadu_si256(y.as_ptr().add(i).cast());
            let ps = sum.as_mut_ptr().add(i);
            let vs = _mm256_loadu_si256(ps.cast());
            _mm256_storeu_si256(
                ps.cast(),
                _mm256_add_epi32(vs, mont_prod(vx, vy, vqinv, vq)),
            );
            i += 8;
        }
    }
}
