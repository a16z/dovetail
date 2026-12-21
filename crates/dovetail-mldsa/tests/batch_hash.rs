#![deny(clippy::undocumented_unsafe_blocks)]
// Use the names and signed coefficient representation from the ML-DSA arithmetic.
#![allow(clippy::module_name_repetitions, clippy::similar_names)]
#![allow(clippy::cast_possible_wrap)]

use dovetail_mldsa::public::{message_representatives_into, mu_from_tr, MAX_CONTEXT_BYTES};

#[test]
fn batch_mu_validate_before_writing() {
    let tr = [7; 64];
    let mut output = [[0xa5; 64]; 2];
    assert!(message_representatives_into(&[(&tr, b"m", b"")], &mut output).is_err());
    assert_eq!(output, [[0xa5; 64]; 2]);
    assert!(message_representatives_into(
        &[(&tr, b"m", b""), (&tr, b"m", &[0; MAX_CONTEXT_BYTES + 1])],
        &mut output
    )
    .is_err());
    assert_eq!(output, [[0xa5; 64]; 2]);
}

#[test]
fn batch_mu_matches_scalar_corpus() {
    let messages: Vec<_> = (0..519).map(|i| vec![i as u8; i % 300]).collect();
    let contexts = [vec![], vec![17], vec![29; MAX_CONTEXT_BYTES]];
    let keys = [[7; 64], [19; 64], [31; 64]];
    for count in [0, 1, 3, 17, 257, 519] {
        let inputs: Vec<_> = messages[..count]
            .iter()
            .enumerate()
            .map(|(i, m)| (&keys[i % 3], m.as_slice(), contexts[i % 3].as_slice()))
            .collect();
        let mut output = vec![[0; 64]; count];
        message_representatives_into(&inputs, &mut output).unwrap();
        for ((tr, m, ctx), actual) in inputs.iter().zip(output) {
            assert_eq!(mu_from_tr(tr, m, ctx).unwrap(), actual);
        }
    }
}

#[cfg(feature = "parallel-verifier")]
#[test]
fn batch_mu_late_invalid_context_preserves_every_chunk() {
    // Enough chunks for parallel dispatch on every supported backend. One worker gives a
    // deterministic first-chunk write if whole-batch prevalidation is removed.
    let count = 4096 * dovetail_keccak::backend_parallel_width() + 1;
    let tr = [7; 64];
    let bad = [0; MAX_CONTEXT_BYTES + 1];
    let mut inputs = vec![(&tr, b"m".as_slice(), b"".as_slice()); count];
    inputs[count - 1].2 = &bad;
    for threads in [1, 4] {
        let mut output = vec![[0xa5; 64]; count];
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        assert_eq!(
            pool.install(|| message_representatives_into(&inputs, &mut output)),
            Err(dovetail_mldsa::Error::ContextTooLong)
        );
        assert!(output.iter().all(|row| row == &[0xa5; 64]));
    }
}

#[cfg(feature = "parallel-verifier")]
#[test]
fn batch_mu_parallel_success_matches_every_scalar() {
    let count = 4096 * dovetail_keccak::backend_parallel_width() + 1;
    let messages: Vec<_> = (0..count).map(|i| vec![i as u8; i % 300]).collect();
    let contexts = [vec![], vec![17], vec![29; MAX_CONTEXT_BYTES]];
    let keys = [[7; 64], [19; 64], [31; 64]];
    let inputs: Vec<_> = messages
        .iter()
        .enumerate()
        .map(|(i, m)| (&keys[i % 3], m.as_slice(), contexts[i % 3].as_slice()))
        .collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let mut output = vec![[0xa5; 64]; count];
    pool.install(|| message_representatives_into(&inputs, &mut output))
        .unwrap();
    for ((tr, message, ctx), actual) in inputs.iter().zip(output) {
        assert_eq!(mu_from_tr(tr, message, ctx).unwrap(), actual);
    }
}
