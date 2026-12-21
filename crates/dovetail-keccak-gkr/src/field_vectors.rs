use crate::primitives::field::{Unreduced, F};

/// Oracle data generated before removing the original dependency. See the
/// adjacent data file for the exact upstream revision, seed and limb order.
#[test]
fn field_matches_flock_vectors() {
    let mut tuples = 0;
    let mut unreduced_cases = 0;
    let mut accumulator = Unreduced::ZERO;
    let mut expected_sum = F::ZERO;
    for line in include_str!("../tests/data/field-vectors.txt").lines() {
        if line.starts_with('#') {
            continue;
        }
        let mut words = line.split_whitespace();
        let kind = words.next().unwrap();
        let limbs: Vec<u64> = words
            .map(|w| u64::from_str_radix(w.strip_prefix("0x").unwrap(), 16).unwrap())
            .collect();
        let field = |i| F::new(limbs[i], limbs[i + 1]);
        let (a, b, product) = (field(0), field(2), field(4));
        assert_eq!(F::from_le_bytes(a.to_le_bytes()), a);
        assert_eq!(F::from(u128::from(a)), a);
        assert_eq!(a.limbs(), [limbs[0], limbs[1]]);
        let bytes = a.to_le_bytes();
        assert_eq!(&bytes[..8], &limbs[0].to_le_bytes());
        assert_eq!(&bytes[8..], &limbs[1].to_le_bytes());
        match kind {
            "T" => {
                assert_eq!(limbs.len(), 8);
                assert_eq!(a * b, product);
                assert_eq!(a.inv(), field(6));
                assert_eq!(a * a.inv(), F::ONE);
                tuples += 1;
            }
            "U" => {
                assert_eq!(limbs.len(), 6);
                assert_eq!(a.mul_unreduced(b).reduce(), product);
                unreduced_cases += 1;
            }
            _ => panic!("unknown vector kind"),
        }
        accumulator ^= a.mul_unreduced(b);
        expected_sum += product;
        assert_eq!(accumulator.reduce(), expected_sum);
    }
    assert_eq!(tuples, 256);
    assert_eq!(unreduced_cases, 64);
}

#[test]
fn field_boundary_coefficients() {
    let top = F::new(0, 1 << 63);
    let x = F::new(2, 0);
    assert_eq!(top * x, F::new(0x87, 0));
    assert_eq!(Unreduced::ZERO.reduce(), F::ZERO);
    for i in 0..128 {
        let bit = F::from_le_bytes((1u128 << i).to_le_bytes());
        assert_eq!(bit * F::ZERO, F::ZERO);
        assert_eq!(bit * F::ONE, bit);
        assert_eq!(bit + bit, F::ZERO);
        assert_eq!(bit * bit.inv(), F::ONE);
        let mut acc = bit.mul_unreduced(top);
        acc ^= bit.mul_unreduced(top);
        assert_eq!(acc.reduce(), F::ZERO);
    }
}

#[test]
#[should_panic(expected = "self != Self::ZERO")]
fn inverse_of_zero_is_rejected() {
    let _ = F::ZERO.inv();
}
