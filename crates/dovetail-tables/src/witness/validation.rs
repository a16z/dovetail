use crate::witness::{
    Coefficients, Error, Part, Result, RowPublic, RowWitness, PROVEN_QUOTIENT_WINDOW,
};
use dovetail_mldsa::{
    params::{Q, RING_DEGREE},
    Params,
};

pub(crate) fn shape(v: &Coefficients, n: usize, name: Part) -> Result<()> {
    if v.len() == n {
        Ok(())
    } else {
        Err(Error::Shape(name))
    }
}

fn window(ok: bool, name: Part) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(Error::Window(name))
    }
}

pub(crate) fn responses(p: &Params, z: &Coefficients) -> Result<()> {
    shape(z, p.l(), Part::Z)?;
    window(
        z.iter()
            .flatten()
            .all(|x| x.unsigned_abs() < p.gamma1() - p.beta()),
        Part::Z,
    )
}

pub(crate) fn witness(p: &Params, r: &RowPublic, w: &RowWitness) -> Result<()> {
    responses(p, &w.z)?;
    for (v, name) in [
        (&w.w_approx, Part::WApprox),
        (&w.hints, Part::Hints),
        (&w.r0, Part::R0),
        (&w.r1, Part::R1),
        (&w.e, Part::E),
        (&w.s, Part::S),
        (&w.u, Part::U),
    ] {
        shape(v, p.k(), name)?;
    }
    if w.v.len() != p.k() {
        return Err(Error::Shape(Part::V));
    }
    window(
        w.v.iter()
            .flatten()
            .all(|v| u128::from(v.unsigned_abs()) < PROVEN_QUOTIENT_WINDOW),
        Part::V,
    )?;
    let g = i64::from(p.gamma2());
    let m = i64::from(p.high_bits_modulus());
    let mut weight = 0u32;
    for i in 0..p.k() {
        for j in 0..RING_DEGREE {
            let [wa, r0, r1, e, s, h, u, w1] = [
                w.w_approx[i][j],
                w.r0[i][j],
                w.r1[i][j],
                w.e[i][j],
                w.s[i][j],
                w.hints[i][j],
                w.u[i][j],
                r.w1_prime[i][j],
            ]
            .map(i64::from);
            coefficient(g, m, [wa, r0, r1, e, s, h, u, w1])?;
            weight += h as u32;
        }
    }
    window(weight <= p.omega(), Part::HintWeight)
}

/// Shared per-coefficient constraints, also exercised exhaustively.
pub(crate) fn coefficient(g: i64, m: i64, [wa, r0, r1, e, s, h, u, w1]: [i64; 8]) -> Result<()> {
    window((0..i64::from(Q)).contains(&wa), Part::WApprox)?;
    window((0..=1).contains(&e), Part::E)?;
    window((0..=1).contains(&s), Part::S)?;
    window((0..=1).contains(&h), Part::Hints)?;
    window(
        if e == 0 {
            (1 - g..=g).contains(&r0)
        } else {
            (-g..=-1).contains(&r0)
        },
        Part::R0,
    )?;
    window((0..m).contains(&r1), Part::R1)?;
    window([-m, 0, m].contains(&u), Part::U)?;
    if e * r1 != 0
        || wa != r1 * 2 * g + r0 + e * i64::from(Q)
        || (r0 > 0) != (s == 1)
        || w1 != r1 + h * (2 * s - 1) + u
    {
        return Err(Error::Relation(Part::DecomposeUseHint));
    }
    Ok(())
}
