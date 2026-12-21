use super::{Q64, WIDE_EVALS, WIDE_FOLD};

/// Exact integer magnitudes `|L_m(M + i)|` for `i in 0..(M - 1)`, `m in 0..M`.
/// The sign of `L_m(x)` for `x >= M` is `(-1)^{M - 1 - m}` (positive when
/// `(M - 1 - m)` is even, negative when odd).
#[allow(
    clippy::manual_is_multiple_of,
    reason = "the remainder is taken in a constant initialiser"
)]
const OFF_GRID_ABS: [[u64; WIDE_FOLD]; WIDE_EVALS] = {
    let mut tbl = [[0_u64; WIDE_FOLD]; WIDE_EVALS];
    let mut i = 0;
    while i < WIDE_EVALS {
        let x = WIDE_FOLD + i;
        let mut m = 0;
        while m < WIDE_FOLD {
            let mut num = 1_u128;
            let mut den = 1_u128;
            let mut j = 0;
            while j < WIDE_FOLD {
                if j != m {
                    num *= (x - j) as u128;
                    den *= if m > j {
                        (m - j) as u128
                    } else {
                        (j - m) as u128
                    };
                }
                j += 1;
            }
            assert!(
                num % den == 0,
                "off-grid Lagrange weight must be an integer"
            );
            let val = num / den;
            assert!(val <= u64::MAX as u128, "off-grid weight fits u64");
            tbl[i][m] = val as u64;
            m += 1;
        }
        i += 1;
    }
    tbl
};

/// Residues `L_m(M + i) mod q` in `[0, q)` for `Ext6::mul_base`.
pub const OFF_GRID_MOD_Q: [[u32; WIDE_FOLD]; WIDE_EVALS] = {
    let mut tbl = [[0_u32; WIDE_FOLD]; WIDE_EVALS];
    let mut i = 0;
    while i < WIDE_EVALS {
        let mut m = 0;
        while m < WIDE_FOLD {
            let mag = OFF_GRID_ABS[i][m] % Q64;
            tbl[i][m] = if ((WIDE_FOLD - 1 - m) & 1) == 0 {
                mag as u32
            } else if mag == 0 {
                0
            } else {
                (Q64 - mag) as u32
            };
            m += 1;
        }
        i += 1;
    }
    tbl
};

const _: () = {
    let mut i = 0;
    while i < WIDE_EVALS {
        let mut signed_sum = 0_i128;
        let mut m = 0;
        while m < WIDE_FOLD {
            let v = OFF_GRID_ABS[i][m] as i128;
            if ((WIDE_FOLD - 1 - m) & 1) == 0 {
                signed_sum += v;
            } else {
                signed_sum -= v;
            }
            m += 1;
        }
        assert!(signed_sum == 1, "Lagrange weights must sum to 1");
        i += 1;
    }
};
