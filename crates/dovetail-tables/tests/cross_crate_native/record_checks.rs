use super::*;

fn negacyclic_mul_add(
    acc: &mut [i128; RING_DEGREE],
    lhs: &[i32; RING_DEGREE],
    rhs: &[i32; RING_DEGREE],
) {
    for (i, &a) in lhs.iter().enumerate() {
        let a_i128 = i128::from(a);
        if a_i128 == 0 {
            continue;
        }
        for (j, &b) in rhs.iter().enumerate() {
            let prod = a_i128 * i128::from(b);
            if i + j < RING_DEGREE {
                acc[i + j] += prod;
            } else {
                acc[i + j - RING_DEGREE] -= prod;
            }
        }
    }
}

pub(super) fn check_real_record_integer_products(
    set: ParameterSet,
    bounded_key: &BoundedVerifyingKey,
    record: &PreparedRecord,
    y_flat: &[i64],
) {
    let name = set.name();
    let evk = bounded_key.verifying_key();
    let a_mat = evk.coefficient_matrix();
    let shifted_t1 = evk.shifted_t1();
    let verified = record.verified();
    let c_coeffs = verified.challenge().coeffs();
    let modulus_signed = i128::from(Q);
    let az_lim = az_coefficient_bound(set);
    let ct1_lim = challenge_t1_shifted_bound(set);
    let mod_lim = module_coefficient_bound(set);
    let rem_lim = profile_remainder_bound(set);
    let quot_lim = coefficient_quotient_bound(set);

    for (row_idx, (a_row, t1_poly)) in a_mat.iter().zip(shifted_t1.polys()).enumerate() {
        let mut az_poly = [0_i128; RING_DEGREE];
        for (a_poly, z_poly) in a_row.iter().zip(verified.z().polys()) {
            negacyclic_mul_add(&mut az_poly, a_poly.coeffs(), z_poly.coeffs());
        }
        let mut ct1_poly = [0_i128; RING_DEGREE];
        negacyclic_mul_add(&mut ct1_poly, c_coeffs, t1_poly.coeffs());

        for (coeff_idx, (&az_val, &ct1_val)) in az_poly.iter().zip(&ct1_poly).enumerate() {
            let mod_val = az_val - ct1_val;
            let y_val = i128::from(y_flat[row_idx * RING_DEGREE + coeff_idx]);
            assert!(az_val.unsigned_abs() <= az_lim, "{name}");
            assert!(ct1_val.unsigned_abs() <= ct1_lim, "{name}");
            assert!(mod_val.unsigned_abs() <= mod_lim, "{name}");
            assert!(y_val.unsigned_abs() <= rem_lim, "{name}");
            let residual = mod_val - y_val;
            assert_eq!(residual % modulus_signed, 0, "{name}");
            let coeff_q = (residual / modulus_signed).unsigned_abs();
            assert!(coeff_q <= quot_lim, "{name}");
        }
    }
}

pub(super) fn check_real_record_quotient_rows(
    set: ParameterSet,
    bounded_key: &BoundedVerifyingKey,
    record: &PreparedRecord,
    y_flat: &[i64],
) {
    let name = set.name();
    let cube = cube_geometry(set);
    let qb = quotient_bounds(set);
    let verified = record.verified();

    let mut prng = 0x9e37_79b9_7f4a_7c15_u64;
    let functionals = QuotientFunctionals::sample(set, |block: &mut [u8; SQUEEZE_BYTES]| {
        for byte in block {
            prng ^= prng << 13;
            prng ^= prng >> 7;
            prng ^= prng << 17;
            *byte = prng.to_le_bytes()[0];
        }
        Ok::<(), ()>(())
    })
    .unwrap();

    let mut resp_weights = vec![0_i32; functionals.response_weights()];
    let mut chal_weights = vec![0_i32; CHALLENGE_WEIGHTS];
    let expected_resp_len = NATIVE_QUOTIENT_ROWS * cube.z_cells();
    assert_eq!(resp_weights.len(), expected_resp_len, "{name}");
    functionals
        .record_weights(
            bounded_key.verifying_key(),
            &mut resp_weights,
            &mut chal_weights,
        )
        .unwrap();

    let resp_flat: Vec<i64> = verified
        .z()
        .polys()
        .iter()
        .flat_map(|poly| poly.coeffs().iter().map(|&c| i64::from(c)))
        .collect();
    let chal_flat: Vec<i64> = verified
        .challenge()
        .coeffs()
        .iter()
        .map(|&c| i64::from(c))
        .collect();
    let dot = |lhs: &[i64], rhs: &[i32]| -> i128 {
        lhs.iter()
            .zip(rhs)
            .map(|(&x, &w)| i128::from(x) * i128::from(w))
            .sum()
    };
    let (digit_min, digit_max) = digit_interval(qb.balanced_base8_digits()).unwrap();
    let lane_depth = range_planes_for(set).quotient_digits();
    let (lane_min, lane_max) = digit_interval(lane_depth).unwrap();
    for row in 0..NATIVE_QUOTIENT_ROWS {
        let resp_row = &resp_weights[row * cube.z_cells()..(row + 1) * cube.z_cells()];
        let chal_row = &chal_weights[row * RING_DEGREE..(row + 1) * RING_DEGREE];
        let lifted_row = functionals.centered(row);
        assert_eq!(lifted_row.len(), cube.w_cells(), "{name}");
        let az_term = dot(&resp_flat, resp_row);
        let ct_term = dot(&chal_flat, chal_row);
        let y_term = dot(y_flat, lifted_row);
        assert!(az_term.unsigned_abs() <= qb.response_dot_max(), "{name}");
        assert!(ct_term.unsigned_abs() <= qb.challenge_dot_max_honest());
        assert!(y_term.unsigned_abs() <= qb.lifted_dot_max(), "{name}");
        let row_sum = az_term - ct_term - y_term;
        assert_eq!(row_sum % i128::from(Q), 0, "{name} row={row}");
        let sum_abs = row_sum.unsigned_abs();
        assert!(sum_abs <= qb.row_sum_max_honest(), "{name}");
        let quot = i64::try_from(row_sum / i128::from(Q)).unwrap();
        assert!(u128::from(quot.unsigned_abs()) <= qb.quotient_max_honest());
        let in_digits = (digit_min..=digit_max).contains(&quot);
        assert!(in_digits, "{name} row={row}");
        let in_lane_digits = (lane_min..=lane_max).contains(&quot);
        assert!(in_lane_digits, "{name} row={row}");
    }
}

pub(super) fn check_real_record_sampler_trace(set: ParameterSet, record: &PreparedRecord) {
    let name = set.name();
    let layout = SamplerLayout::for_set(set);
    let rp = range_planes_for(set);
    let verified = record.verified();

    let trace = record.hash_trace();
    let sib = trace.sample_in_ball();
    assert_eq!(verified.c_tilde().len(), layout.seed_bytes(), "{name}");
    assert_eq!(sib.output().len(), layout.output_bytes(), "{name}");
    let expected_cap_bytes = sampler_candidate_cap(set) + SIGN_BYTES;
    assert_eq!(sib.output().len(), expected_cap_bytes, "{name}");
    let expected_stmt_bytes = usize::try_from(squeezed_bytes(default_cap(set))).unwrap();
    assert_eq!(sib.output().len(), expected_stmt_bytes, "{name}");
    let expected_perms = layout.absorb_blocks() + layout.squeeze_blocks() - 1;
    assert_eq!(sib.permutations().len(), expected_perms, "{name}");

    let mut state_bytes = [0_u8; 200];
    for (lane_idx, &lane) in sib.permutations()[0].input.iter().enumerate() {
        state_bytes[lane_idx * 8..(lane_idx + 1) * 8].copy_from_slice(&lane.to_le_bytes());
    }
    for (byte_idx, &seed_byte) in verified.c_tilde().iter().enumerate() {
        state_bytes[byte_idx] ^= seed_byte;
    }
    // FIPS 202 Section 6.2: SHAKE256 `1111` domain suffix + `pad10*1` gives
    // `0x1f` at `pad_prefix_byte` and `0x80` at `last_pad_byte`.
    assert_eq!(state_bytes[layout.pad_prefix_byte()], 0x1f, "{name}");
    assert_eq!(state_bytes[layout.last_pad_byte()], 0x80, "{name}");
    let pad_range = layout.pad_prefix_start_bit()..layout.pad_prefix_end_bit();
    for bit in 0..1600_usize {
        let actual = (state_bytes[bit / 8] >> (bit % 8)) & 1 == 1;
        let expected = pad_range.contains(&bit) || bit == layout.last_pad_bit();
        assert_eq!(actual, expected, "{name} bit={bit}");
    }

    let draw_ends = record.sampler().draw_ends();
    let tau_count = draw_ends.len();
    assert_eq!(tau_count, layout.tau(), "{name}");
    let tau_i64 = i64::try_from(tau_count).unwrap();
    assert!(rp.times().contains(tau_i64), "{name}");
    let count_bits = layout.work().count_bits();
    let count_lo = 1_usize << (count_bits - 1);
    let count_hi = 1_usize << count_bits;
    assert!((count_lo..count_hi).contains(&tau_count), "{name}");
    let step_vars = layout.work().step_vars();
    let step_lo = (1_usize << (step_vars - 1)) + 1;
    let step_hi = 1_usize << step_vars;
    assert!((step_lo..=step_hi).contains(&tau_count), "{name}");
    let max_dim = verified
        .w1_prime()
        .polys()
        .len()
        .max(verified.z().polys().len());
    assert_eq!(
        layout.padded_module_dimension(),
        max_dim.next_power_of_two(),
        "{name}"
    );

    let mut prev = u16::try_from(SIGN_BYTES).unwrap();
    let end_limit = 1_usize << layout.work().draw_end_bits();
    for &end in draw_ends {
        assert!(end > prev, "{name} non-increasing draw end");
        assert!(usize::from(end) <= layout.output_bytes(), "{name}");
        assert!(usize::from(end) < end_limit, "{name}");
        prev = end;
    }
    let weight = verified
        .challenge()
        .coeffs()
        .iter()
        .filter(|&&c| c != 0)
        .count();
    let lane_tau = usize::try_from(challenge_weight(set)).unwrap();
    assert_eq!(weight, lane_tau, "{name}");
    assert_eq!(weight, layout.tau(), "{name}");
}
