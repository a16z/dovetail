use super::*;
use sha3_legacy::{
    digest::{
        ExtendableOutput as LegacyExtendableOutput, Update as LegacyUpdate,
        XofReader as LegacyXofReader,
    },
    CShake256 as ReferenceCShake256, CShake256Core,
};
use shake::digest::{
    ExtendableOutput as ShakeExtendableOutput, Update as ShakeUpdate, XofReader as ShakeXofReader,
};
use shake::Shake256;

#[cfg(feature = "test-hooks")]
#[test]
fn unknown_backend_uses_auto_detection() {
    assert_eq!(pinned::parse("nonsense", false), None);
    assert_eq!(pinned::parse("auto", true), None);
    #[cfg(target_arch = "x86_64")]
    assert_eq!(pinned::parse("hybrid", false), None);
}

#[cfg(feature = "test-hooks")]
#[test]
#[should_panic(expected = "DOVETAIL_KECCAK_BACKEND=nonsense")]
fn unknown_backend_panics_in_tests() {
    let _ = pinned::parse("nonsense", true);
}

/// The variable of this process decides which half of the rule the test sees:
/// the suite runs once with a pinned backend and once without.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[test]
fn a_pinned_backend_withholds_the_two_state_kernels() {
    let pinned = cfg!(feature = "test-hooks")
        && std::env::var("DOVETAIL_KECCAK_BACKEND").is_ok_and(|name| name != "auto");
    assert_eq!(
        Sha3Token::detect_unpinned().is_some(),
        Sha3Token::detect().is_some() && !pinned
    );
}

#[test]
fn selected_width_matches_backend_name() {
    let width = backend_parallel_width();
    if let Ok(requested) = std::env::var("DOVETAIL_KECCAK_BACKEND") {
        assert!(requested == "auto" || cfg!(feature = "test-hooks"));
        if matches!(
            requested.as_str(),
            "platform" | "hybrid" | "avx2" | "avx512"
        ) {
            assert_eq!(backend_name(), requested);
        }
    }
    match backend_name() {
        "avx512" => assert_eq!(width, 8),
        "avx2" => assert_eq!(width, 4),
        "hybrid" => assert_eq!(width, 3),
        "platform" => {
            // RustCrypto can select a four-state x86 backend at run time.
            // Compare the requested platform path with the upstream choice.
            struct ExpectedWidth(usize);
            impl BackendClosure for ExpectedWidth {
                fn call_once<B: Backend>(self) {
                    assert_eq!(self.0, B::ParSize1600::USIZE);
                }
            }
            keccak::Keccak::new().with_backend(ExpectedWidth(width));
        }
        name => panic!("unknown backend {name}"),
    }
}

#[test]
fn chaining_values_match_scalar_shake256_across_rate_boundaries() {
    let lengths = [0, 1, 64, 135, 136, 137, 16_384, 16_385];
    let messages = lengths
        .map(|length| {
            (0_usize..length)
                .map(|index| {
                    u8::try_from(index.wrapping_mul(131) & 0xff)
                        .expect("test byte is masked to eight bits")
                })
                .collect::<Vec<_>>()
        })
        .to_vec();
    let inputs = messages.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let actual = shake256_64_batch(&inputs);
    for (input, actual) in inputs.iter().zip(actual) {
        let mut hasher = Shake256::default();
        hasher.update(input);
        let mut expected = [0_u8; SHAKE256_OUTPUT_64_BYTES];
        hasher.finalize_xof().read(&mut expected);
        assert_eq!(actual, expected, "{}-byte input", input.len());
    }
}

#[test]
fn full_parallel_groups_absorb_multiple_common_rate_blocks() {
    let width = backend_parallel_width();
    let messages = (0..width)
        .map(|lane| {
            (0..16_384 + lane)
                .map(|index| {
                    u8::try_from(index & 0xff)
                        .expect("test index is masked to one byte")
                        .wrapping_mul(131)
                        .wrapping_add(u8::try_from(lane).expect("backend width fits in one byte"))
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let inputs = messages.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let actual = shake256_64_batch(&inputs);
    for (input, actual) in inputs.iter().zip(actual) {
        let mut hasher = Shake256::default();
        hasher.update(input);
        let mut expected = [0_u8; SHAKE256_OUTPUT_64_BYTES];
        hasher.finalize_xof().read(&mut expected);
        assert_eq!(actual, expected, "lane input length {}", input.len());
    }
}

#[test]
fn streaming_cshake_matches_independent_reference_at_rate_boundaries() {
    let lengths = [0, 1, 135, 136, 137, 272, 1000];
    for function_name in [b"".as_slice(), b"dovetail/test/streaming/v1", &[0x5a; 300]] {
        for customization in [b"dovetail/test/cshake/v1".as_slice(), &[0xa5; 300]] {
            for input_len in lengths {
                let input: Vec<_> = (0..input_len)
                    .map(|i| u8::try_from(i % 251).unwrap())
                    .collect();
                let mut reference = ReferenceCShake256::from_core(
                    CShake256Core::new_with_function_name(function_name, customization),
                );
                reference.update(&input);
                let mut expected = vec![0; 1000];
                reference.finalize_xof().read(&mut expected);
                for output_len in lengths {
                    for split in lengths {
                        let input_split = split.min(input_len);
                        let mut hasher = CShake256::new(function_name, customization);
                        hasher.update(&input[..input_split]);
                        hasher.update(&[]);
                        hasher.update(&input[input_split..]);
                        let mut reader = hasher.finalize_xof();
                        let mut actual = vec![0; output_len];
                        let output_split = split.min(output_len);
                        reader.read(&mut actual[..output_split]);
                        reader.read(&mut []);
                        reader.read(&mut actual[output_split..]);
                        assert_eq!(actual, expected[..output_len]);
                    }
                }
            }
        }
    }
}

#[test]
fn customized_leaves_match_independent_cshake_at_block_and_lane_boundaries() {
    for count in [0, 1, 2, 3, 4, 7, 8, 9, 17] {
        let lengths = [0, 1, 135, 136, 137, 271, 272, 273, 16_384];
        let messages: Vec<_> = (0..count)
            .map(|i| vec![u8::try_from(i).unwrap(); lengths[i % lengths.len()]])
            .collect();
        let inputs: Vec<_> = messages.iter().map(Vec::as_slice).collect();
        for custom in [b"dovetail/test/leaf/v1".as_slice(), &[0xa5; 300]] {
            let actual = customized_chaining_values(&inputs, b"", custom);
            for (input, value) in inputs.iter().zip(actual) {
                let mut reference = ReferenceCShake256::from_core(
                    CShake256Core::new_with_function_name(b"", custom),
                );
                reference.update(input);
                let mut expected = [0; 64];
                reference.finalize_xof().read(&mut expected);
                assert_eq!(value.as_bytes(), &expected);
            }
        }
    }
}

#[test]
fn cshake_customizations_separate_identical_inputs_from_each_other_and_shake() {
    let frame = vec![0x41; 16_384];
    let raw = shake256_64_batch(&[&frame])[0];
    let leaf = customized_chaining_values(&[&frame], b"", b"dovetail/test/leaf/v1")[0];
    let node = customized_chaining_values(&[&frame], b"", b"dovetail/test/node/v1")[0];
    let root = customized_chaining_values(&[&frame], b"", b"dovetail/test/root/v1")[0];
    assert_ne!(&raw, leaf.as_bytes());
    assert_ne!(&raw, node.as_bytes());
    assert_ne!(&raw, root.as_bytes());
    assert_ne!(leaf, node);
    assert_ne!(leaf, root);
    assert_ne!(node, root);
}

#[test]
fn parallel_hash256_root_matches_independent_cshake_reference() {
    let blocks = [b"first block".as_slice(), b"second block".as_slice()];
    let chaining_values = parallel_hash256_chaining_values(&blocks);
    let customization = b"dovetail/test/binding/v1";
    let actual = parallel_hash256_root(&chaining_values, 16_384, customization);

    let mut encoded = Vec::new();
    append_left_encode(&mut encoded, 16_384);
    for value in &chaining_values {
        encoded.extend_from_slice(value.as_bytes());
    }
    append_right_encode(&mut encoded, chaining_values.len() as u64);
    append_right_encode(&mut encoded, 256);
    let core = CShake256Core::new_with_function_name(PARALLEL_HASH_FUNCTION_NAME, customization);
    let mut reference = ReferenceCShake256::from_core(core);
    reference.update(&encoded);
    let mut expected = [0_u8; PARALLEL_HASH256_OUTPUT_BYTES];
    reference.finalize_xof().read(&mut expected);
    assert_eq!(actual, expected);
}

/// The 512-bit root against an independent cSHAKE256 over the encoding
/// written out, and against the 256-bit root of the same chaining values:
/// another output, not an extension of it.
#[test]
fn parallel_hash256_root_64_matches_independent_cshake_reference() {
    let blocks = [b"first block".as_slice(), b"second block".as_slice()];
    let chaining_values = parallel_hash256_chaining_values(&blocks);
    let customization = b"dovetail/test/binding/v1";
    let actual = parallel_hash256_root_64(&chaining_values, 16_384, customization);

    let mut encoded = Vec::new();
    append_left_encode(&mut encoded, 16_384);
    for value in &chaining_values {
        encoded.extend_from_slice(value.as_bytes());
    }
    append_right_encode(&mut encoded, chaining_values.len() as u64);
    encoded.extend_from_slice(&[0x02, 0x00, 0x02]);
    let core = CShake256Core::new_with_function_name(PARALLEL_HASH_FUNCTION_NAME, customization);
    let mut reference = ReferenceCShake256::from_core(core);
    reference.update(&encoded);
    let mut expected = [0_u8; PARALLEL_HASH256_WIDE_OUTPUT_BYTES];
    reference.finalize_xof().read(&mut expected);
    assert_eq!(actual, expected);

    let narrow = parallel_hash256_root(&chaining_values, 16_384, customization);
    assert_ne!(actual[..PARALLEL_HASH256_OUTPUT_BYTES], narrow);
}

/// Keccak permutations of the root over `leaves` chaining values of blocks
/// of 16 KiB, at the two output lengths.
fn root_permutations(leaves: usize) -> (u64, u64) {
    let values = vec![ParallelHash256ChainingValue([0x5a; SHAKE256_OUTPUT_64_BYTES]); leaves];
    let counted = |root: &dyn Fn()| {
        let before = SCALAR_PERMUTATIONS.with(std::cell::Cell::get);
        root();
        SCALAR_PERMUTATIONS.with(std::cell::Cell::get) - before
    };
    (
        counted(&|| {
            let _ = parallel_hash256_root(&values, 16_384, b"dovetail/test/binding/v1");
        }),
        counted(&|| {
            let _ = parallel_hash256_root_64(&values, 16_384, b"dovetail/test/binding/v1");
        }),
    )
}

/// Both output lengths fit in the first squeeze block. Check that they
/// require the same number of permutations for 1 through 1,200 leaves.
#[test]
fn parallel_hash256_root_64_takes_the_permutations_of_the_256_bit_root() {
    // One leaf: the prefix block, then the block that holds the encoding
    // and the padding, whose permutation gives the output.
    assert_eq!(root_permutations(1), (2, 2));
    for leaves in 1..=1_200 {
        let (narrow, wide) = root_permutations(leaves);
        assert_eq!(wide, narrow, "{leaves} leaves");
        // Prefix block, then the encoding: left_encode(16,384) in three
        // bytes, the leaves, right_encode(leaves) in two or three bytes,
        // the output length in three, and at least one byte of padding.
        let encoding = 3 + 64 * leaves + if leaves < 256 { 2 } else { 3 } + 3;
        assert_eq!(
            wide,
            2 + (encoding / SHAKE256_RATE_BYTES) as u64,
            "{leaves} leaves"
        );
    }
}

#[test]
fn parallel_hash256_matches_nist_sample_one() {
    let input = [
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16,
        0x17, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27,
    ];
    let blocks = input.chunks(8).collect::<Vec<_>>();
    let chaining_values = parallel_hash256_chaining_values(&blocks);
    let actual = parallel_hash256_root_64(&chaining_values, 8, b"");
    let expected = [
        0xbc, 0x1e, 0xf1, 0x24, 0xda, 0x34, 0x49, 0x5e, 0x94, 0x8e, 0xad, 0x20, 0x7d, 0xd9, 0x84,
        0x22, 0x35, 0xda, 0x43, 0x2d, 0x2b, 0xbc, 0x54, 0xb4, 0xc1, 0x10, 0xe6, 0x4c, 0x45, 0x11,
        0x05, 0x53, 0x1b, 0x7f, 0x2a, 0x3e, 0x0c, 0xe0, 0x55, 0xc0, 0x28, 0x05, 0xe7, 0xc2, 0xde,
        0x1f, 0xb7, 0x46, 0xaf, 0x97, 0xa1, 0xdd, 0x01, 0xf4, 0x3b, 0x82, 0x4e, 0x31, 0xb8, 0x76,
        0x12, 0x41, 0x04, 0x29,
    ];
    assert_eq!(actual, expected);
}

#[test]
fn shake256_streams_match_independent_readers() {
    let messages = (0..23_usize)
        .map(|stream| {
            let length = [0, 1, 135, 136, 137, 271, 272, 600][stream % 8];
            (0..length)
                .map(|index| u8::try_from((index * 13 + stream) % 256).expect("masked"))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    for count in [0, 1, 2, 3, 5, 23] {
        let blocks_wanted = |stream: usize| 1 + (stream * 7) % 5;
        let mut actual = vec![Vec::new(); count];
        let mut finished = vec![false; count];
        let mut running = vec![None; backend_parallel_width()];
        shake256_streams(
            count,
            |stream| {
                let (head, tail) = messages[stream].split_at(messages[stream].len() / 3);
                [head, b"", tail]
            },
            |stream, lane, words| {
                assert!(!finished[stream]);
                assert!(running[lane].is_none_or(|current| current == stream));
                running[lane] = Some(stream);
                for word in words {
                    actual[stream].extend_from_slice(&word.to_le_bytes());
                }
                let more = actual[stream].len() < blocks_wanted(stream) * SHAKE256_RATE_BYTES;
                if !more {
                    finished[stream] = true;
                    running[lane] = None;
                }
                more
            },
        );
        assert!(finished.iter().all(|&done| done));
        for (stream, actual) in actual.iter().enumerate() {
            let mut hasher = Shake256::default();
            ShakeUpdate::update(&mut hasher, &messages[stream]);
            let mut expected = vec![0; blocks_wanted(stream) * SHAKE256_RATE_BYTES];
            hasher.finalize_xof().read(&mut expected);
            assert_eq!(actual, &expected, "stream {stream} of {count}");
        }
    }
}

#[test]
fn cshake_forks_match_cloned_readers() {
    for base_len in [0, 1, 127, 128, 135, 136, 137, 300] {
        let mut base = CShake256::new(b"", b"fork fixture");
        let base_input = (0..base_len)
            .map(|index| u8::try_from(index % 251).expect("masked below 251"))
            .collect::<Vec<_>>();
        base.update(&base_input);
        for count in 0..=9 {
            let suffixes = (0..count)
                .map(|fork: usize| {
                    let length = [0, 8, 9, 135, 136, 140][fork % 6];
                    (0..length)
                        .map(|index| u8::try_from((index * 7 + fork) % 256).expect("masked"))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let blocks_wanted = |fork: usize| 1 + fork % 4;
            let mut actual = vec![Vec::new(); count];
            base.squeeze_forks(&suffixes, |fork, block| {
                actual[fork].extend_from_slice(block);
                actual[fork].len() < blocks_wanted(fork) * SHAKE256_RATE_BYTES
            });
            for (fork, suffix) in suffixes.iter().enumerate() {
                let mut reader = base.clone();
                reader.update(suffix);
                let mut expected = vec![0; blocks_wanted(fork) * SHAKE256_RATE_BYTES];
                reader.finalize_xof().read(&mut expected);
                assert_eq!(
                    actual[fork], expected,
                    "base {base_len}, fork {fork}/{count}"
                );
            }
        }
    }
}

#[test]
fn parallel_hash256_matches_nist_sample_two_with_customization() {
    let input = [
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16,
        0x17, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27,
    ];
    let blocks = input.chunks(8).collect::<Vec<_>>();
    let chaining_values = parallel_hash256_chaining_values(&blocks);
    let actual = parallel_hash256_root_64(&chaining_values, 8, b"Parallel Data");
    let expected = [
        0xcd, 0xf1, 0x52, 0x89, 0xb5, 0x4f, 0x62, 0x12, 0xb4, 0xbc, 0x27, 0x05, 0x28, 0xb4, 0x95,
        0x26, 0x00, 0x6d, 0xd9, 0xb5, 0x4e, 0x2b, 0x6a, 0xdd, 0x1e, 0xf6, 0x90, 0x0d, 0xda, 0x39,
        0x63, 0xbb, 0x33, 0xa7, 0x24, 0x91, 0xf2, 0x36, 0x96, 0x9c, 0xa8, 0xaf, 0xae, 0xa2, 0x9c,
        0x68, 0x2d, 0x47, 0xa3, 0x93, 0xc0, 0x65, 0xb3, 0x8e, 0x29, 0xfa, 0xe6, 0x51, 0xa2, 0x09,
        0x1c, 0x83, 0x31, 0x10,
    ];
    assert_eq!(actual, expected);
}
