use super::*;

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mixed = (*state ^ (*state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    mixed ^ (mixed >> 31)
}

fn binary_point(variables: usize, state: &mut u64) -> Vec<Gf128> {
    (0..variables)
        .map(|_| Gf128::new(splitmix(state), splitmix(state)))
        .collect()
}

fn extension_element(state: &mut u64) -> Ext2 {
    let constant = Fp::from_u64(splitmix(state));
    Ext2::new(constant, Fp::from_u64(splitmix(state)))
}

fn extension_point(variables: usize, state: &mut u64) -> Vec<Ext2> {
    (0..variables).map(|_| extension_element(state)).collect()
}

fn extension_equality(point: &[Ext2], index: usize) -> Ext2 {
    let mut product = Ext2::one();
    for (variable, &coordinate) in point.iter().enumerate() {
        product *= if (index >> variable) & 1 == 1 {
            coordinate
        } else {
            Ext2::one() - coordinate
        };
    }
    product
}

fn small_shapes() -> Vec<Shape> {
    let mut shapes = Vec::new();
    for variables in 6..=12_usize {
        let rest = variables - 6;
        shapes.push(Shape::new(6, rest / 2, rest - rest / 2).unwrap());
        if rest >= 2 {
            shapes.push(Shape::new(7, rest - 2, 1).unwrap());
        }
    }
    shapes
}

#[test]
fn weight_extension_matches_the_sum_over_the_cube() {
    let mut state = 3_u64;
    for shape in small_shapes() {
        let variables = shape.variables();
        let point = binary_point(variables, &mut state);
        let xi = extension_element(&mut state);
        let weight = Weight::new(shape, &point, xi).unwrap();
        // Two additional variables: the weight is zero where either is one.
        let end = extension_point(variables + 2, &mut state);
        let mut expected = Ext2::zero();
        for index in 0..1 << variables {
            expected += extension_equality(&end, index) * weight.at(index);
        }
        let (inside, upper) = end.split_at(variables);
        assert_eq!(weight.extension(inside, upper), Ok(expected));
        assert_eq!(weight.extension(&end, upper), Err(BridgeError::Shape));
    }
}

// Multiply the three binary polynomials directly at each selected cube point.
// Compute the claim separately from the equality table over the whole cube.
fn direct_message(shape: Shape, point: &[Gf128], indices: &[usize]) -> (Vec<u64>, Gf128) {
    let (first, rest) = point.split_at(shape.first());
    let (second, third) = rest.split_at(shape.second());
    let chunks = [first, second, third].map(equality_table);
    let equality = equality_table(point);
    let mut claim = Gf128::ZERO;
    let mut coefficients = vec![0_u64; COEFFICIENTS];
    for &index in indices {
        claim += equality[index];
        let mut row = index;
        let mut product = vec![1_u64];
        for chunk in &chunks {
            let limbs = chunk[row % chunk.len()].limbs();
            row /= chunk.len();
            let mut next = vec![0; product.len() + LIFT_TERMS - 1];
            for term in 0..LIFT_TERMS {
                if limbs[term / 64] >> (term % 64) & 1 == 1 {
                    for (degree, &value) in product.iter().enumerate() {
                        next[degree + term] += value;
                    }
                }
            }
            product = next;
        }
        for (sum, value) in coefficients.iter_mut().zip(product) {
            *sum += value;
        }
    }
    (coefficients, claim)
}

#[test]
fn noncanonical_limb_is_refused_at_decoding() {
    let shape = Shape::new(6, 2, 2).unwrap();
    let mut state = 4_u64;
    let point = binary_point(shape.variables(), &mut state);
    // Three one bits keep the two end coefficients at most three, so the
    // alias `c + p` fits a 64-bit limb.
    let (coefficients, claim) = direct_message(shape, &point, &[5, 77, 1000]);
    let message = encode(&coefficients);
    assert!(check_message(&message, claim).is_ok());
    for term in [0, COEFFICIENTS - 1] {
        let honest = coefficients[term];
        assert!(honest <= u64::MAX - MODULUS);
        let alias = honest + MODULUS;
        // The alias is the same field element with the opposite parity.
        assert_eq!(Fp::from_u64(alias), Fp::from_u64(honest));
        assert_ne!(alias & 1, honest & 1);
        let mut forged = message.clone();
        forged[8 * term..8 * term + 8].copy_from_slice(&alias.to_le_bytes());
        assert_eq!(
            Coefficients::decode(&forged).unwrap_err(),
            BridgeError::NonCanonical
        );
        // Its parity image would be that of a different claim.
        let mut flipped = coefficients.clone();
        flipped[term] ^= 1;
        let image = Coefficients::decode(&encode(&flipped))
            .unwrap()
            .parity_image();
        assert_ne!(image, claim);
        assert_eq!(
            check_message(&forged, image).unwrap_err(),
            BridgeError::NonCanonical
        );
    }
    for limb in [MODULUS, u64::MAX] {
        let mut forged = message.clone();
        forged[8..16].copy_from_slice(&limb.to_le_bytes());
        assert_eq!(
            Coefficients::decode(&forged).unwrap_err(),
            BridgeError::NonCanonical
        );
    }
}

#[test]
fn changed_message_or_claim_is_refused() {
    let mut state = 5_u64;
    let shape = Shape::new(6, 3, 2).unwrap();
    let bits: Vec<u64> = (0..shape.words()).map(|_| splitmix(&mut state)).collect();
    let indices: Vec<usize> = (0..1 << shape.variables())
        .filter(|&i| bits[i / 64] >> (i % 64) & 1 == 1)
        .collect();
    let point = binary_point(shape.variables(), &mut state);
    let (coefficients, claim) = direct_message(shape, &point, &indices);
    let xi = extension_element(&mut state);
    let weight = Weight::new(shape, &point, xi).unwrap();
    let sum: Ext2 = indices.iter().map(|&i| weight.at(i)).sum();
    let message = encode(&coefficients);
    let honest = check_message(&message, claim).unwrap();
    assert_eq!(honest.evaluate(xi), sum);

    for term in [0, 127, 128, 190, 300, COEFFICIENTS - 1] {
        // An odd change moves the parity image.
        let mut odd = coefficients.clone();
        odd[term] += 1;
        assert_eq!(
            check_message(&encode(&odd), claim).unwrap_err(),
            BridgeError::Parity
        );
        // An even change keeps the parity image and breaks the linear claim.
        let mut even = coefficients.clone();
        even[term] += 2;
        let accepted = check_message(&encode(&even), claim).unwrap();
        assert_ne!(accepted.evaluate(xi), sum);
    }

    assert_eq!(
        check_message(&message, claim + Gf128::ONE).unwrap_err(),
        BridgeError::Parity
    );
    for length in [0, MESSAGE_BYTES - 8, MESSAGE_BYTES - 1] {
        assert_eq!(
            check_message(&message[..length], claim).unwrap_err(),
            BridgeError::Length
        );
    }
    let mut long = message.clone();
    long.extend_from_slice(&[0; 8]);
    assert_eq!(
        check_message(&long, claim).unwrap_err(),
        BridgeError::Length
    );
}

#[test]
fn parity_image_matches_field_multiplication_by_x() {
    let mut state = 6_u64;
    let x = Gf128::new(2, 0);
    for _ in 0..16 {
        let integers: Vec<u64> = (0..COEFFICIENTS)
            .map(|_| splitmix(&mut state) % MODULUS)
            .collect();
        let mut expected = Gf128::ZERO;
        for &integer in integers.iter().rev() {
            expected = expected * x + Gf128::new(integer & 1, 0);
        }
        assert_eq!(Coefficients(integers).parity_image(), expected);
    }
}

#[test]
fn coefficient_bound_holds_at_the_largest_cube() {
    let mut pairs = [0_u64; INNER_TERMS];
    for first in 0..LIFT_TERMS {
        for second in 0..LIFT_TERMS {
            pairs[first + second] += 1;
        }
    }
    let mut triples = [0_u64; COEFFICIENTS];
    for (sum, &count) in pairs.iter().enumerate() {
        for third in 0..LIFT_TERMS {
            triples[sum + third] += count;
        }
    }
    assert_eq!(pairs.iter().copied().max(), Some(128));
    assert_eq!(triples.iter().copied().max(), Some(MAX_EXPONENT_TRIPLES));
    assert_eq!(triples[190], MAX_EXPONENT_TRIPLES);

    let previous = Shape::new(14, 11, 6).unwrap();
    assert_eq!(previous.variables(), 31);
    assert_eq!(previous.coefficient_bound(), 12_288_u64 << 31);
    assert!(previous.coefficient_bound() < 1_u64 << 45);
    assert!(previous.coefficient_bound() < MODULUS);

    let largest = Shape::new(14, 10, 8).unwrap();
    assert_eq!(largest.variables(), MAX_VARIABLES);
    assert_eq!(largest.words(), 1 << 26);
    assert_eq!(largest.coefficient_bound(), 12_288_u64 << 32);
    assert!(largest.coefficient_bound() < 1_u64 << 46);
    assert!(largest.coefficient_bound() < MODULUS);
    // The shape at 32,768 records of 2^15 bits.
    let priced = Shape::new(15, 9, 6).unwrap();
    assert_eq!(priced.variables(), 30);
    assert_eq!(priced.words(), 1 << 24);
    assert!(priced.coefficient_bound() < 1_u64 << 44);

    assert_eq!(Shape::new(14, 11, 8), Err(BridgeError::Shape));
    assert_eq!(Shape::new(usize::MAX, 1, 1), Err(BridgeError::Shape));
    assert_eq!(Shape::new(14, usize::MAX, 8), Err(BridgeError::Shape));
    assert_eq!(Shape::new(14, 1, usize::MAX), Err(BridgeError::Shape));
    assert_eq!(Shape::new(5, 1, 1), Err(BridgeError::Shape));
    assert_eq!(Shape::new(19, 0, 6), Err(BridgeError::Shape));
}
