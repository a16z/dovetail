// Adapted from leanEthereum/leanVM, commit 5bd58de304ed6b4525a59ebdcee6a79f19d83dff.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! Keccak-f\[1600\] as the protocol sees it: one bit position at a time.
//!
//! Position `j = z + 64 * (x + 5 * y)` is bit `z` of lane `x + 5 * y`. A round is the linear map
//! `theta, rho, pi`, then `chi`, then `iota`.

use crate::primitives::field::F;
pub const BITS: usize = 1600;
pub const LANES: usize = 25;
// The lane index of a claim has five variables.
const _: () = assert!(LANES <= 1 << LANE_VARS);
/// Variables of the cube the positions embed in, low ones first: `z`, then the lane.
pub const LOCAL_VARS: usize = 11;
/// Variables of the lane alone.
pub const LANE_VARS: usize = 5;

/// The position `k` columns along from `j`, in the same row and slice.
#[inline(always)]
pub const fn along(j: usize, k: usize) -> usize {
    let (lane, z) = (j / 64, j % 64);
    64 * ((lane % 5 + k) % 5 + 5 * (lane / 5)) + z
}

/// `pi(rho(theta(a)))`, over any XOR group.
#[cfg(any(test, feature = "prover"))]
pub fn linear<T: Copy + Default>(a: &[T], out: &mut [T], xor: impl Fn(T, T) -> T) {
    let mut c = [T::default(); 320];
    for x in 0..5 {
        for z in 0..64 {
            c[64 * x + z] = (1..5).fold(a[64 * x + z], |acc, y| xor(acc, a[64 * (x + 5 * y) + z]));
        }
    }
    let mut d = [T::default(); 320];
    for x in 0..5 {
        for z in 0..64 {
            d[64 * x + z] = xor(
                c[64 * ((x + 4) % 5) + z],
                c[64 * ((x + 1) % 5) + (z + 63) % 64],
            );
        }
    }
    for lane in 0..LANES {
        let rot = RHO[lane] as usize;
        for z in 0..64 {
            out[64 * PI[lane] + (z + rot) % 64] = xor(a[64 * lane + z], d[64 * (lane % 5) + z]);
        }
    }
}

/// The transpose of [`linear`] on weight vectors: `<w, linear(a)> = <linear_transpose(w), a>`.
pub fn linear_transpose(w: &[F]) -> Vec<F> {
    assert_eq!(w.len(), BITS);
    // The weight each position of `theta`'s output carries.
    let mut g = vec![F::ZERO; BITS];
    for lane in 0..LANES {
        let rot = RHO[lane] as usize;
        for z in 0..64 {
            g[64 * lane + z] = w[64 * PI[lane] + (z + rot) % 64];
        }
    }
    let mut columns = vec![F::ZERO; 320];
    for lane in 0..LANES {
        for z in 0..64 {
            columns[64 * (lane % 5) + z] += g[64 * lane + z];
        }
    }
    let mut out = g;
    for lane in 0..LANES {
        let x = lane % 5;
        for z in 0..64 {
            out[64 * lane + z] +=
                columns[64 * ((x + 1) % 5) + z] + columns[64 * ((x + 4) % 5) + (z + 1) % 64];
        }
    }
    out
}

pub const ROUNDS: usize = 24;

/// The ι round constants.
pub const RC: [u64; ROUNDS] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808A,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808B,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008A,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000A,
    0x0000_0000_8000_808B,
    0x8000_0000_0000_008B,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800A,
    0x8000_0000_8000_000A,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

/// The ρ rotation (left) of lane `x + 5y`.
pub const RHO: [u32; LANES] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];

/// Where π sends lane `x + 5y`: to lane `y + 5·((2x + 3y) mod 5)`.
pub const PI: [usize; LANES] = {
    let mut p = [0usize; LANES];
    let mut i = 0;
    while i < LANES {
        let (x, y) = (i % 5, i / 5);
        p[i] = y + 5 * ((2 * x + 3 * y) % 5);
        i += 1;
    }
    p
};

#[cfg(any(test, feature = "test-hooks"))]
pub fn keccak_f(s: &mut [u64; 25]) {
    struct Permute<'a>(&'a mut [u64; 25]);
    impl dovetail_keccak::BackendClosure for Permute<'_> {
        fn call_once<B: dovetail_keccak::Backend>(self) {
            B::get_f1600()(self.0);
        }
    }
    dovetail_keccak::with_backend(Permute(s));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::test_rng::Rng;

    /// Whether `iota` flips position `z` of lane 0 in round `round`, counted from 1.
    #[inline]
    fn iota_bit(round: usize, z: usize) -> bool {
        debug_assert!((1..=ROUNDS).contains(&round));
        RC[round - 1] >> z & 1 == 1
    }

    #[test]
    fn a_round_matches_the_permutation() {
        let mut rng = Rng::new(3);
        let lanes: [u64; LANES] = std::array::from_fn(|_| rng.next_u64());
        let mut bits: Vec<bool> = (0..BITS)
            .map(|j| lanes[j / 64] >> (j % 64) & 1 == 1)
            .collect();
        for round in 1..=ROUNDS {
            let mut u = vec![false; BITS];
            linear(&bits, &mut u, |a, b| a ^ b);
            for j in 0..BITS {
                bits[j] =
                    u[j] ^ (!u[along(j, 1)] & u[along(j, 2)]) ^ (j < 64 && iota_bit(round, j));
            }
        }
        let mut expected = lanes;
        crate::keccak::keccak_f(&mut expected);
        for j in 0..BITS {
            assert_eq!(
                bits[j],
                expected[j / 64] >> (j % 64) & 1 == 1,
                "position {j}"
            );
        }
    }

    #[test]
    fn the_transpose_is_the_adjoint() {
        let mut rng = Rng::new(5);
        let a: Vec<bool> = (0..BITS).map(|_| rng.next_u64() & 1 == 1).collect();
        let w = rng.ext_vec(BITS);
        let mut u = vec![false; BITS];
        linear(&a, &mut u, |a, b| a ^ b);
        let dot = |w: &[F], a: &[bool]| {
            w.iter()
                .zip(a)
                .fold(F::ZERO, |s, (&w, &a)| if a { s + w } else { s })
        };
        assert_eq!(dot(&w, &u), dot(&linear_transpose(&w), &a));
    }
}
