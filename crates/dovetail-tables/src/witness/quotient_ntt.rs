//! Modulus quotients via a 31-bit negacyclic NTT with cached twiddles.
//!
//! For `B = l*RING_DEGREE*(q/2)*gamma1 + tau*(q-1) + q`,
//! |v| <= B/q. The largest profile gives B/q < 469,762,110,
//! below p2/2 = 1,006,632,960. Thus centering `(L-w)/q mod p2`
//! recovers the integer quotient when divisibility is established by native
//! verification. The transform uses Montgomery R = 2^32.

use dovetail_mldsa::params::RING_DEGREE;
use std::sync::OnceLock;

const N: usize = RING_DEGREE;

const P: u32 = 2_013_265_921;

const NEG_INV: u32 = 2_013_265_919;

/// Montgomery product. The multiplier `m` depends on the low half of the
/// product alone, so it is taken from 32-bit products, the same word as the
/// low half of the 64-bit product times `NEG_INV`.
#[inline]
fn mul(a: u32, b: u32) -> u32 {
    let t = u64::from(a) * u64::from(b);
    let m = a.wrapping_mul(b).wrapping_mul(NEG_INV);
    let u = ((t + u64::from(m) * u64::from(P)) >> 32) as u32;
    if u >= P {
        u - P
    } else {
        u
    }
}

#[inline]
fn add(a: u32, b: u32) -> u32 {
    let s = a + b;
    if s >= P {
        s - P
    } else {
        s
    }
}

#[inline]
fn sub(a: u32, b: u32) -> u32 {
    if a >= b {
        a - b
    } else {
        a + P - b
    }
}

fn plain_mul(a: u32, b: u32) -> u32 {
    ((u64::from(a) * u64::from(b)) % u64::from(P)) as u32
}

fn pow(mut a: u32, mut n: u32) -> u32 {
    let mut out = 1;
    while n > 0 {
        if n & 1 != 0 {
            out = plain_mul(out, a);
        }
        a = plain_mul(a, a);
        n >>= 1;
    }
    out
}

/// Transform constants shared by all keys; inputs must meet the module bounds.
pub(crate) struct Ntt {
    zetas: [u32; N],
    scale: u32,
    q_inv: u32,
}

impl Ntt {
    /// Initialize and reuse the profile-independent transform constants.
    pub(crate) fn get() -> &'static Self {
        static TABLES: OnceLock<Ntt> = OnceLock::new();
        TABLES.get_or_init(|| {
            let r = ((1u64 << 32) % u64::from(P)) as u32;
            let root = pow(31, (P - 1) / 512);
            let q_inv = pow(dovetail_mldsa::params::Q, P - 2);
            Self {
                zetas: std::array::from_fn(|i| {
                    plain_mul(pow(root, u32::from((i as u8).reverse_bits())), r)
                }),
                scale: plain_mul(
                    plain_mul(pow(RING_DEGREE as u32, P - 2), q_inv),
                    plain_mul(r, r),
                ),
                q_inv: plain_mul(q_inv, r),
            }
        })
    }

    /// Transform bounded coefficient-domain input.
    #[must_use]
    pub(crate) fn forward(&self, input: &[i32; N]) -> [u32; N] {
        // All callers validate public tables/responses before entering the kernel.
        assert!(input
            .iter()
            .all(|x| x.unsigned_abs() < dovetail_mldsa::params::Q));
        let mut out = input.map(|x| {
            if x < 0 {
                (i64::from(x) + i64::from(P)) as u32
            } else {
                x as u32
            }
        });
        let mut index = 0;
        let mut half = N / 2;
        while half > 2 {
            for block in out.chunks_exact_mut(2 * half) {
                index += 1;
                for i in 0..half {
                    let value = mul(self.zetas[index], block[i + half]);
                    block[i + half] = sub(block[i], value);
                    block[i] = add(block[i], value);
                }
            }
            half /= 2;
        }
        // The last two layers have two and one butterflies per twiddle. They
        // run over whole blocks with the twiddles read in table order, the
        // same butterflies with the same twiddles as the loop above would do.
        for (block, &zeta) in out
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(&self.zetas[N / 4..N / 2])
        {
            let (v0, v1) = (mul(zeta, block[2]), mul(zeta, block[3]));
            let (a0, a1) = (block[0], block[1]);
            block[2] = sub(a0, v0);
            block[3] = sub(a1, v1);
            block[0] = add(a0, v0);
            block[1] = add(a1, v1);
        }
        for (block, &zeta) in out
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(&self.zetas[N / 2..])
        {
            let value = mul(zeta, block[1]);
            let a = block[0];
            block[1] = sub(a, value);
            block[0] = add(a, value);
        }
        out
    }

    /// Invert canonical transform residues, subtract canonical `w`, and
    /// divide by q in the auxiliary field. The caller checks the honest bound.
    #[must_use]
    pub(crate) fn quotient(&self, mut out: [u32; N], w: &[i32; N]) -> [i64; N] {
        // The first two layers have one and two butterflies per twiddle. They
        // run over whole blocks with the twiddles read down from the top of
        // the table, the same butterflies with the same twiddles as the loop
        // below would do for these two layers.
        let (lower, upper) = self.zetas.split_at(N / 2);
        for (block, &zeta) in out
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(upper.iter().rev())
        {
            let (a, b) = (block[0], block[1]);
            block[0] = add(a, b);
            block[1] = mul(P - zeta, sub(a, b));
        }
        for (block, &zeta) in out
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(lower[N / 4..].iter().rev())
        {
            let twiddle = P - zeta;
            let (a0, a1, b0, b1) = (block[0], block[1], block[2], block[3]);
            block[0] = add(a0, b0);
            block[1] = add(a1, b1);
            block[2] = mul(twiddle, sub(a0, b0));
            block[3] = mul(twiddle, sub(a1, b1));
        }
        let mut index = N / 4;
        let mut half = 4;
        while half < N {
            for block in out.chunks_exact_mut(2 * half) {
                index -= 1;
                for i in 0..half {
                    let a = block[i];
                    block[i] = add(a, block[i + half]);
                    block[i + half] = mul(P - self.zetas[index], sub(a, block[i + half]));
                }
            }
            half *= 2;
        }
        std::array::from_fn(|i| {
            let v = sub(mul(out[i], self.scale), mul(w[i] as u32, self.q_inv));
            if v > P / 2 {
                i64::from(v) - i64::from(P)
            } else {
                i64::from(v)
            }
        })
    }
}

/// Accumulate a signed pointwise product of canonical transform residues.
pub(crate) fn accumulate(acc: &mut [u32; N], a: &[u32; N], b: &[u32; N], subtract: bool) {
    for ((dst, &x), &y) in acc.iter_mut().zip(a).zip(b) {
        let value = mul(x, y);
        *dst = if subtract {
            sub(*dst, value)
        } else {
            add(*dst, value)
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `q - 1`, the largest magnitude that `forward` admits.
    const BOUND: i32 = 8_380_416;

    /// The Montgomery product in its earlier form, with the multiplier taken
    /// from the low half of the 64-bit product: the reference of the tests.
    fn reference_mul(a: u32, b: u32) -> u32 {
        let t = u64::from(a) * u64::from(b);
        let m = (t as u32).wrapping_mul(NEG_INV);
        let u = ((t + u64::from(m) * u64::from(P)) >> 32) as u32;
        if u >= P {
            u - P
        } else {
            u
        }
    }

    /// The forward transform in its earlier form: one loop for all layers.
    fn reference_forward(ntt: &Ntt, input: &[i32; N]) -> [u32; N] {
        let mut out = input.map(|x| {
            if x < 0 {
                (i64::from(x) + i64::from(P)) as u32
            } else {
                x as u32
            }
        });
        let mut index = 0;
        let mut half = N / 2;
        while half > 0 {
            for block in out.chunks_exact_mut(2 * half) {
                index += 1;
                for i in 0..half {
                    let value = reference_mul(ntt.zetas[index], block[i + half]);
                    block[i + half] = sub(block[i], value);
                    block[i] = add(block[i], value);
                }
            }
            half /= 2;
        }
        out
    }

    /// The inverse transform with the quotient in its earlier form.
    fn reference_quotient(ntt: &Ntt, mut out: [u32; N], w: &[i32; N]) -> [i64; N] {
        let mut index = N;
        let mut half = 1;
        while half < N {
            for block in out.chunks_exact_mut(2 * half) {
                index -= 1;
                for i in 0..half {
                    let a = block[i];
                    block[i] = add(a, block[i + half]);
                    block[i + half] = reference_mul(P - ntt.zetas[index], sub(a, block[i + half]));
                }
            }
            half *= 2;
        }
        std::array::from_fn(|i| {
            let v = sub(
                reference_mul(out[i], ntt.scale),
                reference_mul(w[i] as u32, ntt.q_inv),
            );
            if v > P / 2 {
                i64::from(v) - i64::from(P)
            } else {
                i64::from(v)
            }
        })
    }

    fn step(state: &mut u64) -> u64 {
        *state = state.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
        *state >> 33
    }

    fn below(state: &mut u64, bound: u32) -> u32 {
        (step(state) % u64::from(bound)) as u32
    }

    /// Coefficients of magnitude at most `q - 1`: the constant and
    /// alternating extremes, one nonzero coefficient at every index, and
    /// random words.
    fn signed_inputs(state: &mut u64) -> Vec<[i32; N]> {
        let mut inputs = vec![[0; N], [BOUND; N], [-BOUND; N]];
        let mut alternating = [BOUND; N];
        let mut pairs = [BOUND; N];
        for (i, (single, pair)) in alternating.iter_mut().zip(pairs.iter_mut()).enumerate() {
            if i & 1 == 0 {
                *single = -BOUND;
            }
            if i & 2 == 0 {
                *pair = -BOUND;
            }
        }
        inputs.push(alternating);
        inputs.push(pairs);
        for index in 0..N {
            for value in [1, -1, BOUND, -BOUND] {
                inputs.push(std::array::from_fn(|i| if i == index { value } else { 0 }));
            }
        }
        let span = 2 * BOUND.unsigned_abs() + 1;
        for _ in 0..64 {
            let mut random = [0; N];
            for c in &mut random {
                *c = i32::try_from(below(state, span)).expect("below 2q") - BOUND;
            }
            inputs.push(random);
        }
        inputs
    }

    /// Canonical residues: the constant and alternating extremes, one
    /// nonzero residue at every index, and random words.
    fn residue_inputs(state: &mut u64) -> Vec<[u32; N]> {
        let mut inputs = vec![[0; N], [P - 1; N]];
        let mut alternating = [P - 1; N];
        let mut pairs = [P - 1; N];
        for (i, (single, pair)) in alternating.iter_mut().zip(pairs.iter_mut()).enumerate() {
            if i & 1 == 0 {
                *single = 0;
            }
            if i & 2 == 0 {
                *pair = 0;
            }
        }
        inputs.push(alternating);
        inputs.push(pairs);
        for index in 0..N {
            for value in [1, P - 1] {
                inputs.push(std::array::from_fn(|i| if i == index { value } else { 0 }));
            }
        }
        for _ in 0..64 {
            let mut random = [0; N];
            for c in &mut random {
                *c = below(state, P);
            }
            inputs.push(random);
        }
        inputs
    }

    #[test]
    fn bound_is_q_minus_one() {
        assert_eq!(BOUND.unsigned_abs() + 1, dovetail_mldsa::params::Q);
    }

    #[test]
    fn mul_equals_reference_word_for_word() {
        let mut state = 0x0123_4567_89AB_CDEF_u64;
        let edges = [0, 1, 2, P / 2, P / 2 + 1, P - 2, P - 1];
        for a in edges {
            for b in edges {
                assert_eq!(mul(a, b), reference_mul(a, b), "{a} * {b}");
            }
        }
        for _ in 0..200_000 {
            let (a, b) = (below(&mut state, P), below(&mut state, P));
            assert_eq!(mul(a, b), reference_mul(a, b), "{a} * {b}");
            // Any pair of 31-bit words, canonical or not.
            let (a, b) = (step(&mut state) as u32, step(&mut state) as u32);
            assert_eq!(mul(a, b), reference_mul(a, b), "{a} * {b}");
        }
    }

    #[test]
    fn forward_equals_reference_word_for_word() {
        let ntt = Ntt::get();
        let mut state = 0x0F1E_2D3C_4B5A_6978_u64;
        for input in signed_inputs(&mut state) {
            let got = ntt.forward(&input);
            assert_eq!(got, reference_forward(ntt, &input));
            assert!(got.iter().all(|&x| x < P));
        }
    }

    #[test]
    fn quotient_equals_reference_word_for_word() {
        let ntt = Ntt::get();
        let mut state = 0x1357_9BDF_0246_8ACE_u64;
        let q = BOUND.unsigned_abs() + 1;
        let mut random = [0_i32; N];
        for c in &mut random {
            *c = i32::try_from(below(&mut state, q)).expect("below q");
        }
        let subtrahends = [[0; N], [BOUND; N], random];
        for (count, residues) in residue_inputs(&mut state).into_iter().enumerate() {
            for w in &subtrahends {
                assert_eq!(
                    ntt.quotient(residues, w),
                    reference_quotient(ntt, residues, w)
                );
            }
            // A subtrahend of its own for each input: one nonzero coefficient,
            // then a fresh random one.
            let index = count % N;
            let single: [i32; N] = std::array::from_fn(|i| if i == index { BOUND } else { 0 });
            let mut fresh = [0_i32; N];
            for c in &mut fresh {
                *c = i32::try_from(below(&mut state, q)).expect("below q");
            }
            for w in [&single, &fresh] {
                assert_eq!(
                    ntt.quotient(residues, w),
                    reference_quotient(ntt, residues, w)
                );
            }
        }
    }

    #[test]
    fn roundtrip_equals_reference_word_for_word() {
        let ntt = Ntt::get();
        let mut state = 0x2468_ACE0_1357_9BDF_u64;
        let w = [0; N];
        for input in signed_inputs(&mut state) {
            let image = ntt.forward(&input);
            assert_eq!(
                ntt.quotient(image, &w),
                reference_quotient(ntt, reference_forward(ntt, &input), &w)
            );
        }
    }

    #[test]
    fn accumulate_equals_reference_word_for_word() {
        let mut state = 0x0BAD_5EED_0BAD_5EED_u64;
        let inputs = residue_inputs(&mut state);
        for (a, b) in inputs.iter().zip(inputs.iter().rev()).take(96) {
            for subtract in [false, true] {
                let mut got = *b;
                let mut want = *b;
                accumulate(&mut got, a, b, subtract);
                for ((dst, &x), &y) in want.iter_mut().zip(a).zip(b) {
                    let value = reference_mul(x, y);
                    *dst = if subtract {
                        sub(*dst, value)
                    } else {
                        add(*dst, value)
                    };
                }
                assert_eq!(got, want);
            }
        }
    }
}
