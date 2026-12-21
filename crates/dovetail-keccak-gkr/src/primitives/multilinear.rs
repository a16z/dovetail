//! LSB-first interpolation for the packed permutation reduction.
use super::field::F;
pub fn eq_table(r: &[F]) -> Vec<F> {
    let mut out = vec![F::ZERO; 1 << r.len()];
    out[0] = F::ONE;
    for (i, &r) in r.iter().enumerate() {
        for j in 0..1 << i {
            let hi = out[j] * r;
            out[j + (1 << i)] = hi;
            out[j] += hi;
        }
    }
    out
}

pub fn poly_eval(a: &[F], x: F) -> F {
    a.iter().rev().fold(F::ZERO, |acc, &a| acc * x + a)
}
pub fn dot(a: &[F], b: &[F]) -> F {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&a, &b)| a * b).sum()
}
pub fn multilinear_eval(a: &[F], r: &[F]) -> Result<F, crate::VerifierError> {
    if a.len() != 1 << r.len() {
        return Err(crate::VerifierError::Shape);
    }
    Ok(dot(a, &eq_table(r)))
}
