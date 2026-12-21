use super::{ParameterSet, SharedVectors, DEGREE, Q, RING_DEGREE};
use crate::extension::{equality_table, Ext6};
use dovetail_mldsa::params::ParameterSet::{MlDsa44, MlDsa65, MlDsa87};

fn elem(seed: u64) -> Ext6 {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    Ext6::new(core::array::from_fn(|_| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % u64::from(Q)) as u32
    }))
    .expect("words below q")
}

fn cube_and_lambda(set: ParameterSet) -> (Vec<Ext6>, Vec<Ext6>, usize, usize) {
    let p = set.params();
    let (k, l) = (p.k(), p.l());
    let dim = k.max(l).next_power_of_two();
    let variables = u64::from(dim.trailing_zeros()) + 8;
    let point: Vec<Ext6> = (0..variables).map(|i| elem(1 + i)).collect();
    let low = equality_table(&point);
    assert_eq!(low.len(), dim * RING_DEGREE);
    let slots = (k * RING_DEGREE) as u64;
    let lambda = (0..slots).map(|i| elem(1000 + i)).collect();
    (low, lambda, k, l)
}

#[test]
fn shared_vectors_take_the_raw_column_prefix_of_the_padded_cube() {
    for set in [MlDsa44, MlDsa65, MlDsa87] {
        let (low, lambda, k, l) = cube_and_lambda(set);
        let shared = SharedVectors::new(set, &lambda, &low[..l * RING_DEGREE]);
        let last_row = k - 1;
        let last_col = l - 1;
        let probes = [
            (0, 0, 0),
            (last_row, last_col, 255),
            (last_row, 0, 17),
            (0, last_col, 200),
        ];
        for (a, b, s) in probes {
            let want = (lambda[a * RING_DEGREE + s] * low[b * RING_DEGREE + s]).words();
            let got = shared.phi_entry(a * l + b);
            for c in 0..DEGREE {
                assert_eq!(got[c][s], want[c], "{set:?} row {a} column {b} slot {s}");
            }
        }
    }
}

#[test]
#[should_panic(expected = "low length")]
fn shared_vectors_refuse_the_whole_padded_cube() {
    let (low, lambda, _, _) = cube_and_lambda(MlDsa65);
    let _ = SharedVectors::new(MlDsa65, &lambda, &low);
}
