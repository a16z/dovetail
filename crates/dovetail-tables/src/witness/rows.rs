//! Integer-lift construction and executable Decompose/UseHint constraints.

use crate::relation::{no_wrap_bound, product_bound, P64};
use crate::witness::{
    coefficients, validation, Coefficients, Error, Part, ProverKey, Result, RowPublic,
};
use dovetail_mldsa::params::RING_DEGREE;
use dovetail_mldsa::{bounded::PreparedRecord, params::Q, witness::VerifiedSignature, Params};

/// Reusable response transforms for full row export. Returned rows own their data.
#[derive(Default)]
pub struct RowScratch {
    zh: Vec<[u32; RING_DEGREE]>,
}

/// Mutable relation tables. Construction does not confer a verified type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowWitness {
    /// Centered response, l polynomials.
    pub z: Coefficients,
    /// Canonical approximate commitment, k polynomials.
    pub w_approx: Coefficients,
    /// Boolean hint coefficients, total weight at most omega.
    pub hints: Coefficients,
    /// Integer modulus quotients, k polynomials.
    pub v: Vec<[i64; RING_DEGREE]>,
    /// Decompose low parts in edge-dependent windows.
    pub r0: Coefficients,
    /// Decompose high parts in [0,m).
    pub r1: Coefficients,
    /// Boolean q-edge selector.
    pub e: Coefficients,
    /// Boolean sign selector `[r0>0]`.
    pub s: Coefficients,
    /// `UseHint` wrap correction in {-m,0,m}.
    pub u: Coefficients,
}

/// Generate tables from a native prepared record and a matching public row.
/// Enforces profile/key binding and the descriptor draw cap, public shapes and
/// windows, agreement with verified c/w1, native vector shapes and the honest
/// modulus-quotient bound. `check_row` additionally checks every witness window,
/// the auxiliary equations and the collapsed integer lift.
pub fn row_witness(
    key: &ProverKey,
    public: &RowPublic,
    record: &PreparedRecord,
) -> Result<RowWitness> {
    crate::witness::validate_prepared(key, record, record.sampler().draw_ends())?;
    row_witness_with_scratch(key, public, record.verified(), &mut RowScratch::default())
}

pub(crate) fn row_witness_with_scratch(
    key: &ProverKey,
    public: &RowPublic,
    sig: &VerifiedSignature,
    scratch: &mut RowScratch,
) -> Result<RowWitness> {
    key.validate_row(public)?;
    let p = key.public().parameter_set().params();
    let z = coefficients(sig.z());
    let w_approx = coefficients(sig.w_approx());
    let hints = coefficients(sig.hints());
    validation::shape(&z, p.l(), Part::Z)?;
    validation::shape(&w_approx, p.k(), Part::WApprox)?;
    validation::shape(&hints, p.k(), Part::Hints)?;
    let recovered = sig.w1_prime().polys();
    if public.c != *sig.challenge().coeffs()
        || public.w1_prime.len() != recovered.len()
        || !public
            .w1_prime
            .iter()
            .zip(recovered)
            .all(|(public, recovered)| public == recovered.coeffs())
    {
        return Err(Error::Relation(Part::VerifiedPublicValues));
    }
    let v = modulus_quotients_with_scratch(key, public, &z, &w_approx, scratch)?;
    let mut row = RowWitness {
        z,
        w_approx,
        hints,
        v,
        r0: vec![[0; RING_DEGREE]; p.k()],
        r1: vec![[0; RING_DEGREE]; p.k()],
        e: vec![[0; RING_DEGREE]; p.k()],
        s: vec![[0; RING_DEGREE]; p.k()],
        u: vec![[0; RING_DEGREE]; p.k()],
    };
    decompose_with_hints(p, &mut row);
    Ok(row)
}

fn decompose_with_hints(p: &Params, row: &mut RowWitness) {
    let g = i64::from(p.gamma2());
    let m = i64::from(p.high_bits_modulus());
    for i in 0..p.k() {
        for j in 0..RING_DEGREE {
            let [low, high, edge, sign, wrap] = decompose_coefficient(
                g,
                m,
                i64::from(row.w_approx[i][j]),
                i64::from(row.hints[i][j]),
            );
            row.r0[i][j] = low as i32;
            row.r1[i][j] = high as i32;
            row.e[i][j] = edge as i32;
            row.s[i][j] = sign as i32;
            row.u[i][j] = wrap as i32;
        }
    }
}

fn decompose_coefficient(g: i64, m: i64, wa: i64, hint: i64) -> [i64; 5] {
    let mut low = wa % (2 * g);
    if low > g {
        low -= 2 * g;
    }
    let edge = wa - low == i64::from(Q) - 1;
    let high = if edge {
        low -= 1;
        0
    } else {
        (wa - low) / (2 * g)
    };
    let sign = i64::from(low > 0);
    let raw = high + hint * (2 * sign - 1);
    let wrap = if raw < 0 {
        m
    } else if raw >= m {
        -m
    } else {
        0
    };
    [low, high, i64::from(edge), sign, wrap]
}

fn modulus_quotients_with_scratch(
    key: &ProverKey,
    public: &RowPublic,
    z: &Coefficients,
    w: &Coefficients,
    scratch: &mut RowScratch,
) -> Result<Vec<[i64; RING_DEGREE]>> {
    let p = key.public().parameter_set().params();
    let ntt = crate::witness::quotient_ntt::Ntt::get();
    let images = key.quotient_images();
    scratch.zh.clear();
    scratch.zh.extend(z.iter().map(|z| ntt.forward(z)));
    finish_modulus_quotients(p, ntt, images, public, &scratch.zh, w)
}

fn finish_modulus_quotients(
    p: &Params,
    ntt: &crate::witness::quotient_ntt::Ntt,
    images: &crate::witness::key::KeyImages<u32, RING_DEGREE>,
    public: &RowPublic,
    zh: &[[u32; RING_DEGREE]],
    w: &Coefficients,
) -> Result<Vec<[i64; RING_DEGREE]>> {
    let mut quotients = Vec::with_capacity(w.len());
    fill_modulus_quotients(p, ntt, images, public, zh, w, &mut quotients)?;
    Ok(quotients)
}

/// The quotients of the rows in order into `quotients`, replacing its
/// contents. The first row outside the honest bound is refused, and no later
/// row is computed.
fn fill_modulus_quotients(
    p: &Params,
    ntt: &crate::witness::quotient_ntt::Ntt,
    images: &crate::witness::key::KeyImages<u32, RING_DEGREE>,
    public: &RowPublic,
    zh: &[[u32; RING_DEGREE]],
    w: &Coefficients,
    quotients: &mut Vec<[i64; RING_DEGREE]>,
) -> Result<()> {
    let ch = ntt.forward(&public.c);
    let honest_bound = product_bound(p).div_ceil(u128::from(Q));
    quotients.clear();
    for ((a, t), w) in images.a.iter().zip(&images.t1).zip(w) {
        let mut acc = [0; RING_DEGREE];
        for (a, z) in a.iter().zip(zh) {
            crate::witness::quotient_ntt::accumulate(&mut acc, a, z, false);
        }
        crate::witness::quotient_ntt::accumulate(&mut acc, &ch, t, true);
        let v = ntt.quotient(acc, w);
        // Honest divisibility gives |v| <= ceil(B/q) < p2/2. For a wrong
        // key, residue noise passes a coefficient with probability at most
        // 0.467; passing all 256k coefficients is overwhelmingly unlikely.
        // This detects accidental key mismatches, not adversarial key binding.
        if v.iter()
            .any(|v| u128::from(v.unsigned_abs()) > honest_bound)
        {
            return Err(Error::Relation(Part::ModulusQuotient));
        }
        quotients.push(v);
    }
    Ok(())
}

/// Ring quotients are the upper halves of the length-511 integer products.
/// Inputs must have standardized dimensions and bounded coefficients. The
/// largest product is below `7*RING_DEGREE*4190208*524288+60*1023*8192 < 2^53`,
/// making the centered Goldilocks result exact. Invalid shapes return errors.
pub fn ring_quotients(
    key: &ProverKey,
    public: &RowPublic,
    z: &Coefficients,
) -> Result<Vec<[i64; RING_DEGREE]>> {
    key.validate_row(public)?;
    let p = key.public().parameter_set().params();
    validation::responses(p, z)?;
    Ok(ring_quotients_unchecked(key, public, z))
}

fn ring_quotients_unchecked(
    key: &ProverKey,
    public: &RowPublic,
    z: &Coefficients,
) -> Vec<[i64; RING_DEGREE]> {
    let ntt = crate::witness::exact_product::Ntt::get();
    let images = key.product_images();
    let zh: Vec<_> = z.iter().map(|z| ntt.forward(z)).collect();
    let ch = ntt.forward(&public.c);
    images
        .a
        .iter()
        .zip(&images.t1)
        .map(|(a, t)| {
            let mut acc = [0; 2 * RING_DEGREE];
            for (a, z) in a.iter().zip(&zh) {
                crate::witness::exact_product::accumulate(&mut acc, a, z, false);
            }
            crate::witness::exact_product::accumulate(&mut acc, &ch, t, true);
            let product = ntt.inverse(acc);
            std::array::from_fn(|j| product[j + RING_DEGREE])
        })
        .collect()
}

fn add(a: u128, b: u128) -> u128 {
    (a + b) % P64
}

fn mul(a: u128, b: u128) -> u128 {
    (a * b) % P64
}

fn embed(x: i64) -> u128 {
    if x < 0 {
        (P64 - u128::from(x.unsigned_abs()) % P64) % P64
    } else {
        x as u128 % P64
    }
}

fn eval(values: impl DoubleEndedIterator<Item = i64>, alpha: u128) -> u128 {
    values
        .rev()
        .fold(0, |acc, x| add(mul(acc, alpha), embed(x)))
}

/// Check all windows and auxiliary equations, then the integer lift collapsed
/// at alpha modulo P64. Alpha is reduced canonically before multiplication.
/// A fixed evaluation is not a polynomial identity proof; the protocol must
/// independently bind a suitable random challenge and authenticate public data.
///
/// Compared with the lane, canonical `w_approx` excludes its harmless negative
/// virtual-value wiggle; the symmetric v window is looser than the lane's
/// `v_lo + 2^15 v_hi` window but is included in the no-wrap bound; and `e*r1=0`
/// is checked explicitly although canonical w and the edge windows imply it.
pub fn check_row(key: &ProverKey, public: &RowPublic, w: &RowWitness, alpha: u128) -> Result<()> {
    key.validate_row(public)?;
    let p = key.public().parameter_set().params();
    validation::witness(p, public, w)?;
    debug_assert!(no_wrap_bound(p) < P64 / 2);
    let alpha = alpha % P64;
    let xn = add((0..RING_DEGREE).fold(1, |x, _| mul(x, alpha)), 1);
    let ring = ring_quotients_unchecked(key, public, &w.z);
    let poly = |c: &[i32; RING_DEGREE]| eval(c.iter().copied().map(i64::from), alpha);
    let z: Vec<_> = w.z.iter().map(poly).collect();
    let c = poly(&public.c);
    for (i, r) in ring.iter().enumerate() {
        let az = public.key.a()[i]
            .iter()
            .zip(&z)
            .fold(0, |acc, (a, z)| add(acc, mul(poly(a), *z)));
        let lhs = add(az, P64 - mul(c, poly(&public.key.t1_shifted()[i])));
        let rhs = add(
            poly(&w.w_approx[i]),
            add(
                mul(u128::from(Q), eval(w.v[i].iter().copied(), alpha)),
                mul(xn, eval(r.iter().copied(), alpha)),
            ),
        );
        if lhs != rhs {
            return Err(Error::Relation(Part::IntegerLift));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::witness::KeyPublic;
    use dovetail_mldsa::ParameterSet;

    fn modulus_quotients(
        key: &ProverKey,
        public: &RowPublic,
        z: &Coefficients,
        w: &Coefficients,
    ) -> Result<Vec<[i64; RING_DEGREE]>> {
        let p = key.public().parameter_set().params();
        let ntt = crate::witness::quotient_ntt::Ntt::get();
        let images = key.quotient_images();
        let zh: Vec<_> = z.iter().map(|z| ntt.forward(z)).collect();
        finish_modulus_quotients(p, ntt, images, public, &zh, w)
    }

    #[test]
    fn reused_row_scratch_matches_fresh_tables() {
        use dovetail_mldsa::{bounded::BoundedVerifyingKey, scheme};
        use rayon::prelude::*;
        // Alternate keys, polynomial dimensions and nonzero signed records.
        let cases: Vec<_> = ParameterSet::ALL
            .into_iter()
            .enumerate()
            .map(|(i, set)| {
                let (pk, sk) = scheme::keygen_internal(set, &[41 + i as u8; 32]);
                let native = BoundedVerifyingKey::new(set, &pk).unwrap();
                let signature = scheme::sign(set, &sk, b"scratch", b"", &[0; 32]).unwrap();
                let record = native.prepare(b"scratch", &signature).unwrap();
                let key = ProverKey::new(std::sync::Arc::new(crate::relation::key_public(
                    native.verifying_key(),
                )));
                let (public, mut expected) =
                    crate::witness::row_from_prepared(&key, &record).unwrap();
                // Retain the pre-change fresh Vec construction as the quotient oracle.
                expected.v =
                    modulus_quotients(&key, &public, &expected.z, &expected.w_approx).unwrap();
                (key, record, public, expected)
            })
            .collect();
        for workers in [1, 2, 32] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| {
                    (0..192usize).into_par_iter().with_min_len(8).for_each_init(
                        RowScratch::default,
                        |scratch, i| {
                            let (key, record, public, expected) = &cases[i % cases.len()];
                            let wrong_key = &cases[(i + 1) % cases.len()].0;
                            assert_eq!(
                                crate::witness::row_from_prepared_with_scratch(
                                    wrong_key, record, scratch
                                ),
                                crate::witness::row_from_prepared(wrong_key, record)
                            );
                            // Poison retained entries so a missed overwrite is observable.
                            scratch.zh.fill([u32::MAX; RING_DEGREE]);
                            let (actual_public, actual) =
                                crate::witness::row_from_prepared_with_scratch(
                                    key, record, scratch,
                                )
                                .unwrap();
                            assert_eq!(&actual_public, public);
                            assert_eq!(&actual, expected);
                        },
                    );
                });
        }
    }

    #[test]
    fn exhaustive_decompose_use_hint() {
        for set in [ParameterSet::MlDsa44, ParameterSet::MlDsa65] {
            let p = set.params();
            let g = i64::from(p.gamma2());
            let m = i64::from(p.high_bits_modulus());
            for w in 0..i64::from(Q) {
                // FIPS 204 Algorithms 36/40: choose the nearest high part,
                // resolving a half-way tie downward, then handle q-1.
                let nearest = (w + g - 1) / (2 * g);
                let high = if nearest == m { 0 } else { nearest };
                let low = if nearest == m {
                    w - i64::from(Q)
                } else {
                    w - nearest * 2 * g
                };
                for hint in [0, 1] {
                    let expected = if hint == 0 {
                        high
                    } else if low > 0 {
                        (high + 1) % m
                    } else {
                        (high + m - 1) % m
                    };
                    let [r0, r1, e, s, u] = decompose_coefficient(g, m, w, hint);
                    let got = r1 + hint * (2 * s - 1) + u;
                    assert_eq!((r0, r1, got), (low, high, expected));
                    validation::coefficient(g, m, [w, r0, r1, e, s, hint, u, got]).unwrap();
                }
            }
        }
    }

    #[test]
    fn modulus_bound_rejects_altered_tables_independently() {
        use dovetail_mldsa::{bounded::BoundedVerifyingKey, scheme};
        let set = ParameterSet::MlDsa44;
        let (pk, sk) = scheme::keygen_internal(set, &[41; 32]);
        let native = BoundedVerifyingKey::new(set, &pk).unwrap();
        let signature = scheme::sign(set, &sk, b"quotient", b"", &[0; 32]).unwrap();
        let record = native.prepare(b"quotient", &signature).unwrap();
        let key = ProverKey::new(std::sync::Arc::new(crate::relation::key_public(
            native.verifying_key(),
        )));
        let (public, witness) = crate::witness::row_from_prepared(&key, &record).unwrap();
        let (other_pk, _) = scheme::keygen_internal(set, &[42; 32]);
        let other = dovetail_mldsa::hoisted::ExpandedVerifyingKey::new(set, &other_pk).unwrap();
        let other = crate::relation::key_public(&other);
        for edit_matrix in [true, false] {
            let (a, t1) = if edit_matrix {
                (other.a().to_vec(), public.key.t1_shifted().clone())
            } else {
                (public.key.a().to_vec(), other.t1_shifted().clone())
            };
            let changed = ProverKey::new(std::sync::Arc::new(KeyPublic::new(set, a, t1).unwrap()));
            // Exercise the arithmetic guard independently of prepared binding.
            assert_eq!(
                modulus_quotients(&changed, &public, &witness.z, &witness.w_approx),
                Err(Error::Relation(Part::ModulusQuotient))
            );
        }
        // The second row of the matrix alone is another key's. The first
        // quotient row is then the honest one and the second is refused, so
        // the bound is tested on a row after the first.
        let mut a = public.key.a().to_vec();
        a[1] = other.a()[1].clone();
        let t1 = public.key.t1_shifted().clone();
        let later = KeyPublic::new(set, a, t1).unwrap();
        let later = ProverKey::new(std::sync::Arc::new(later));
        let refused = Err(Error::Relation(Part::ModulusQuotient));
        let whole = modulus_quotients(&later, &public, &witness.z, &witness.w_approx);
        assert_eq!(whole.map(drop), refused);
        let ntt = crate::witness::quotient_ntt::Ntt::get();
        let zh: Vec<_> = witness.z.iter().map(|z| ntt.forward(z)).collect();
        let images = later.quotient_images();
        let mut rows = Vec::new();
        let filled = fill_modulus_quotients(
            set.params(),
            ntt,
            images,
            &public,
            &zh,
            &witness.w_approx,
            &mut rows,
        );
        assert_eq!(filled, refused);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0], witness.v[0]);
    }

    #[test]
    fn full_row_matches_verified_tables_and_checks_public_values_key_and_quotients() {
        use dovetail_mldsa::{bounded::BoundedVerifyingKey, scheme};
        let set = ParameterSet::MlDsa44;
        let (pk, sk) = scheme::keygen_internal(set, &[71; 32]);
        let native = BoundedVerifyingKey::new(set, &pk).unwrap();
        let signature = scheme::sign(set, &sk, b"tables", b"", &[0; 32]).unwrap();
        let record = native.prepare(b"tables", &signature).unwrap();
        let key = ProverKey::new(std::sync::Arc::new(crate::relation::key_public(
            native.verifying_key(),
        )));
        let (public, expected) = crate::witness::row_from_prepared(&key, &record).unwrap();
        let sig = record.verified();
        // The three tables are the signature's own polynomials, coefficient
        // by coefficient.
        assert_eq!(expected.z, crate::witness::coefficients(sig.z()));
        assert_eq!(
            expected.w_approx,
            crate::witness::coefficients(sig.w_approx())
        );
        assert_eq!(expected.hints, crate::witness::coefficients(sig.hints()));
        let full = |key: &ProverKey, public: &RowPublic| {
            row_witness_with_scratch(key, public, sig, &mut RowScratch::default())
        };
        let mut scratch = RowScratch::default();
        for _ in 0..2 {
            scratch.zh.fill([u32::MAX; RING_DEGREE]);
            let actual = row_witness_with_scratch(&key, &public, sig, &mut scratch).unwrap();
            assert_eq!(actual, expected);
        }
        assert_eq!(full(&key, &public), Ok(expected));
        // Two public rows that pass their own validation and are not the
        // verified ones: one challenge sign, one high part.
        let mut other_challenge = public.clone();
        let nonzero = public.c.iter().position(|&c| c != 0).unwrap();
        other_challenge.c[nonzero] = -public.c[nonzero];
        let mut other_high = public.clone();
        other_high.w1_prime[0][0] = i32::from(public.w1_prime[0][0] == 0);
        for changed in [&other_challenge, &other_high] {
            assert_eq!(
                full(&key, changed),
                Err(Error::Relation(Part::VerifiedPublicValues))
            );
        }
        // The key of another public key against this record's public row.
        let (other_pk, _) = scheme::keygen_internal(set, &[72; 32]);
        let other = dovetail_mldsa::hoisted::ExpandedVerifyingKey::new(set, &other_pk).unwrap();
        let foreign = ProverKey::new(std::sync::Arc::new(crate::relation::key_public(&other)));
        assert_eq!(full(&foreign, &public), Err(Error::Relation(Part::Key)));
        // The other key's matrix under this record's shifted key, with a
        // public row of that changed key: the arithmetic guard sees it.
        let changed = KeyPublic::new(
            set,
            foreign.public().a().to_vec(),
            public.key.t1_shifted().clone(),
        )
        .unwrap();
        let changed = ProverKey::new(std::sync::Arc::new(changed));
        let changed_public = RowPublic {
            key: std::sync::Arc::clone(changed.public()),
            c: public.c,
            w1_prime: public.w1_prime.clone(),
        };
        assert_eq!(
            full(&changed, &changed_public),
            Err(Error::Relation(Part::ModulusQuotient))
        );
    }

    #[test]
    fn extreme_products_match_i128_schoolbook() {
        for set in ParameterSet::ALL {
            let p = set.params();
            for (a_sign, z_sign) in [(1, 1), (1, -1), (-1, 1), (-1, -1)] {
                let a = [(Q / 2).cast_signed() * a_sign; RING_DEGREE];
                let z =
                    vec![[(p.gamma1() - p.beta() - 1).cast_signed() * z_sign; RING_DEGREE]; p.l()];
                let t = [(Q - 1).cast_signed(); RING_DEGREE];
                let mut c = [0; RING_DEGREE];
                c[..p.tau() as usize].fill(-a_sign * z_sign);
                let public = RowPublic {
                    key: std::sync::Arc::new(
                        KeyPublic::new(set, vec![vec![a; p.l()]; p.k()], vec![t; p.k()]).unwrap(),
                    ),
                    c,
                    w1_prime: vec![[0; RING_DEGREE]; p.k()],
                };
                let mut product = [0i128; 2 * RING_DEGREE];
                for j in 0..RING_DEGREE {
                    for k in 0..RING_DEGREE {
                        product[j + k] += p.l() as i128 * i128::from(a[j]) * i128::from(z[0][k])
                            - i128::from(c[j]) * i128::from(t[k]);
                    }
                }
                let q = i128::from(Q);
                let w: [i32; RING_DEGREE] = std::array::from_fn(|j| {
                    (product[j] - product[j + RING_DEGREE]).rem_euclid(q) as i32
                });
                let key = ProverKey::new(std::sync::Arc::clone(&public.key));
                let quotients = modulus_quotients(&key, &public, &z, &vec![w; p.k()]).unwrap();
                let rings = ring_quotients(&key, &public, &z).unwrap();
                for i in 0..p.k() {
                    for j in 0..RING_DEGREE {
                        assert_eq!(i128::from(rings[i][j]), product[j + RING_DEGREE]);
                        assert_eq!(
                            i128::from(quotients[i][j]),
                            (product[j] - product[j + RING_DEGREE] - i128::from(w[j])) / q
                        );
                    }
                }
            }
        }
    }
}
