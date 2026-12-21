use crate::relation::{Coefficients, Error, Part, Result};
use dovetail_mldsa::{
    params::{Q, RING_DEGREE},
    Params,
};

pub(crate) fn key(key: &crate::relation::KeyPublic) -> Result<()> {
    let p = key.parameter_set().params();
    if key.a.len() != p.k() {
        return Err(Error::Shape(Part::A));
    }
    for row in &key.a {
        if row.len() != p.l() {
            return Err(Error::Shape(Part::A));
        }
        if !row.iter().flatten().all(|x| x.unsigned_abs() <= Q / 2) {
            return Err(Error::Window(Part::A));
        }
    }
    if key.t1_shifted.len() != p.k() {
        return Err(Error::Shape(Part::T1Shifted));
    }

    if !key.t1_shifted.iter().flatten().all(|&x| {
        (0..=(Q - 1).cast_signed()).contains(&x)
            && x % (1 << dovetail_mldsa::params::D_DROPPED_BITS) == 0
    }) {
        return Err(Error::Window(Part::T1Shifted));
    }
    Ok(())
}

pub(crate) fn row_values(p: &Params, c: &[i32; RING_DEGREE], w1: &Coefficients) -> Result<()> {
    high_bits(p, w1)?;
    if !(c.iter().all(|x| (-1..=1).contains(x))
        && c.iter().filter(|&&x| x != 0).count() == p.tau() as usize)
    {
        return Err(Error::Window(Part::C));
    }
    Ok(())
}

pub(crate) fn high_bits(p: &Params, w1: &Coefficients) -> Result<()> {
    if w1.len() != p.k() {
        return Err(Error::Shape(Part::W1Prime));
    }
    let m = i64::from(p.high_bits_modulus());
    if !w1.iter().flatten().all(|&x| (0..m).contains(&i64::from(x))) {
        return Err(Error::Window(Part::W1Prime));
    }
    Ok(())
}
