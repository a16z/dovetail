//! Compare the table scan with the accepted draw offsets from native verification.
use super::trace;
use dovetail_mldsa::{bounded::BoundedVerifyingKey, scheme, ParameterSet};

fn check_scan(output: &[u8], ends: &[u16]) -> [i8; 256] {
    let trace = trace::derive(output).unwrap();
    assert!(trace::derive(&output[..135]).is_err());
    assert_eq!(trace.draws, output[8..136]);
    assert_eq!(ends.len(), 39);
    let mut challenge = [0; 256];
    for (k, &draw) in trace.draws.iter().enumerate() {
        // Native offsets include the eight sign bytes and end after the draw.
        let offset = u16::try_from(k + 8).unwrap();
        let step = ends.partition_point(|&end| end <= offset);
        let accepted = ends.get(step) == Some(&(offset + 1));
        assert_eq!(usize::from(trace.count[k]), step);
        assert_eq!(usize::from(trace.idx[k]), 217 + step);
        assert_eq!(trace.accept[k], accepted);
        if accepted {
            let position = usize::from(draw);
            let sign = if output[step / 8] & (1 << (step % 8)) == 0 {
                1
            } else {
                -1
            };
            assert_eq!(trace.j[step], draw);
            assert_eq!(trace.v[step], challenge[position]);
            assert_eq!(trace.s()[step], sign);
            challenge.swap(position, 217 + step);
            challenge[position] = sign;
        }
    }
    assert_eq!(trace.c, challenge);
    challenge
}

#[test]
fn native_scan_positions_values_signs_and_challenge() {
    let set = ParameterSet::MlDsa44;
    let (pk, sk) = scheme::keygen_internal(set, &[23; 32]);
    let key = BoundedVerifyingKey::new(set, &pk).unwrap();
    for i in 0..64u8 {
        let message = format!("dovetail/test/challenge/scan/{i}");
        let signature = scheme::sign(set, &sk, message.as_bytes(), b"", &[i; 32]).unwrap();
        let record = key.prepare(message.as_bytes(), &signature).unwrap();
        let output = record.hash_trace().sample_in_ball().output();
        let challenge = check_scan(output, record.sampler().draw_ends());
        assert_eq!(
            challenge.map(i32::from).as_slice(),
            record.verified().challenge().coeffs()
        );
    }
}

#[test]
fn repeated_positions_self_swaps_rejected_prefix_and_cap() {
    let immediate = (9..=47).collect::<Vec<_>>();
    check_scan(&[0; 136], &immediate);
    let mut diagonal = [0; 136];
    diagonal[..8].fill(255);
    for (byte, index) in diagonal[8..47].iter_mut().zip(217..=255) {
        *byte = index;
    }
    check_scan(&diagonal, &immediate);
    let mut delayed = [0; 136];
    delayed[8..48].fill(255);
    check_scan(&delayed, &(49..=87).collect::<Vec<_>>());
    assert!(trace::derive(&[255; 136]).is_err());
}
