//! Interpolation on the native outer grid and expansion to record weights.

use super::{WIDE_EVALS, WIDE_FOLD};
use dovetail_mldsa::params::Q;
use dovetail_mldsa_arith::extension::{equality_table, Ext6};

const Q64: u64 = Q as u64;

const fn mod_pow_q(mut base: u64, mut exp: u32) -> u32 {
    let mut acc = 1_u64;
    base %= Q64;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = (acc * base) % Q64;
        }
        base = (base * base) % Q64;
        exp >>= 1;
    }
    acc as u32
}

const fn mod_inv_q(a: u32) -> u32 {
    assert!(
        a > 0 && a < Q,
        "base-field inverse requires nonzero residue"
    );
    mod_pow_q(a as u64, Q - 2)
}

const fn sub_mod_q(a: usize, b: usize) -> u32 {
    if a >= b {
        ((a - b) as u64 % Q64) as u32
    } else {
        let diff = ((b - a) as u64) % Q64;
        if diff == 0 {
            0
        } else {
            (Q64 - diff) as u32
        }
    }
}

/// Precomputed base-field inverses of `prod_{j in D_M, j != m} (m - j) mod q`.
const GRID_DENOM_INVS: [u32; WIDE_FOLD] = {
    let mut invs = [0_u32; WIDE_FOLD];
    let mut m = 0;
    while m < WIDE_FOLD {
        let mut den = 1_u64;
        let mut j = 0;
        while j < WIDE_FOLD {
            if j != m {
                den = (den * sub_mod_q(m, j) as u64) % Q64;
            }
            j += 1;
        }
        invs[m] = mod_inv_q(den as u32);
        m += 1;
    }
    invs
};

/// Precomputed base-field inverses of `prod_{j in S_M, j != x} (x - j) mod q`
/// for `x = M + i`, `i in 0..(M - 1)`, where `S_M = {0, ..., 2M - 2}`.
const WIDE_DENOM_INVS: [u32; WIDE_EVALS] = {
    let total = 2 * WIDE_FOLD - 1;
    let mut invs = [0_u32; WIDE_EVALS];
    let mut i = 0;
    while i < WIDE_EVALS {
        let x = WIDE_FOLD + i;
        let mut den = 1_u64;
        let mut j = 0;
        while j < total {
            if j != x {
                den = (den * sub_mod_q(x, j) as u64) % Q64;
            }
            j += 1;
        }
        invs[i] = mod_inv_q(den as u32);
        i += 1;
    }
    invs
};

// Compile-time checks on the wide-fold width, field characteristic, and
// denominator invertibility. Format Dovetail v1 fixes M = 4 so one format
// identifier maps to one wire width.
const _: () = {
    assert!(WIDE_FOLD == 4, "Dovetail v1 fixes WIDE_FOLD = 4");
    assert!(2 * WIDE_FOLD - 1 < Q as usize);

    let mut m = 0;
    while m < WIDE_FOLD {
        let mut den = 1_u64;
        let mut j = 0;
        while j < WIDE_FOLD {
            if j != m {
                den = (den * sub_mod_q(m, j) as u64) % Q64;
            }
            j += 1;
        }
        assert!((den * GRID_DENOM_INVS[m] as u64) % Q64 == 1);
        m += 1;
    }

    let total = 2 * WIDE_FOLD - 1;
    let mut i = 0;
    while i < WIDE_EVALS {
        let x = WIDE_FOLD + i;
        let mut den = 1_u64;
        let mut j = 0;
        while j < total {
            if j != x {
                den = (den * sub_mod_q(x, j) as u64) % Q64;
            }
            j += 1;
        }
        assert!((den * WIDE_DENOM_INVS[i] as u64) % Q64 == 1);
        i += 1;
    }
};

/// Evaluate the degree-`(M - 1)` Lagrange basis polynomials `L_0(r), ..., L_{M-1}(r)`
/// on `D_M = {0, ..., M - 1}` at any `r` in `E`, without field inversion (exact
/// even when `r` lies on `D_M`).
#[must_use]
pub fn lagrange_grid(r: Ext6) -> [Ext6; WIDE_FOLD] {
    let diffs: [Ext6; WIDE_FOLD] = core::array::from_fn(|j| r - Ext6::from_base(j as u32));
    let mut pref = [Ext6::ONE; WIDE_FOLD];
    for m in 1..WIDE_FOLD {
        pref[m] = pref[m - 1] * diffs[m - 1];
    }
    let mut suff = [Ext6::ONE; WIDE_FOLD];
    for m in (0..WIDE_FOLD - 1).rev() {
        suff[m] = suff[m + 1] * diffs[m + 1];
    }
    core::array::from_fn(|m| (pref[m] * suff[m]).mul_base(GRID_DENOM_INVS[m]))
}

/// Evaluate the unique degree-`(2M - 2)` polynomial vanishing on `D_M = {0, ..., M - 1}`
/// and taking values `evals[i]` at `M + i` (`i in 0..(M - 1)`) at any `r` in `E`,
/// without field inversion (returns `0` when `r` is in `D_M`, `evals[i]` when `r = M + i`).
#[must_use]
pub fn eval_wide_round(evals: &[Ext6; WIDE_EVALS], r: Ext6) -> Ext6 {
    let mut z_grid = Ext6::ONE;
    for m in 0..WIDE_FOLD {
        z_grid = z_grid * (r - Ext6::from_base(m as u32));
    }
    let off_diffs: [Ext6; WIDE_EVALS] =
        core::array::from_fn(|i| r - Ext6::from_base((WIDE_FOLD + i) as u32));
    let mut pref = [Ext6::ONE; WIDE_EVALS];
    for i in 1..WIDE_EVALS {
        pref[i] = pref[i - 1] * off_diffs[i - 1];
    }
    let mut suff = [Ext6::ONE; WIDE_EVALS];
    for i in (0..WIDE_EVALS - 1).rev() {
        suff[i] = suff[i + 1] * off_diffs[i + 1];
    }
    let mut acc = Ext6::ZERO;
    for i in 0..WIDE_EVALS {
        let basis_off = (pref[i] * suff[i]).mul_base(WIDE_DENOM_INVS[i]);
        acc = acc + evals[i] * basis_off;
    }
    z_grid * acc
}

/// Compute the `N = M * 2^{|r_tail|}` per-record evaluation weights
/// `w_rec[M * q + m] = L_m(r_top) * eq(r_tail, q)`.
#[must_use]
pub fn wide_record_weights(r_top: Ext6, r_tail: &[Ext6]) -> Vec<Ext6> {
    let lag = lagrange_grid(r_top);
    let eq_tail = equality_table(r_tail);
    let mut out = Vec::with_capacity(eq_tail.len() * WIDE_FOLD);
    for &eq_q in &eq_tail {
        for &lm in &lag {
            out.push(eq_q * lm);
        }
    }
    out
}
