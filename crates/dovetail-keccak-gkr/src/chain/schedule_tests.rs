use super::*;

#[test]
fn every_round_is_undone_by_exactly_one_piece_and_layer() {
    let mut seen = [[0usize; ROUNDS]; PERMUTATIONS];
    for step in 0..LAYERS {
        for piece in 0..1 << PIECE_VARS {
            if let Some((permutation, round)) = scheduled_round(piece, step) {
                seen[permutation][round] += 1;
            }
        }
    }
    assert!(seen.iter().flatten().all(|&count| count == 1));
    // Every piece is active at every layer.
    for step in 0..LAYERS {
        for piece in 0..PIECES {
            assert!(
                scheduled_round(piece, step).is_some(),
                "piece {piece}, step {step}"
            );
        }
    }
    assert_eq!(scheduled_round(0, LAYERS), None);
    assert_eq!(scheduled_round(PIECES, 0), None);
}

#[test]
fn the_six_boundaries_fall_after_the_last_layer() {
    for step in 0..LAYERS - 1 {
        assert_eq!(boundaries_after(step).count(), 0, "step {step}");
    }
    // Piece `2 k` enters permutation `k` and absorbs block `k`, for `k` from 1 to 6.
    let expected: Vec<(usize, usize)> = (1..PERMUTATIONS - 1).map(|k| (2 * k, k)).collect();
    assert_eq!(expected.len(), BOUNDARIES);
    assert_eq!(boundaries_after(LAYERS - 1).collect::<Vec<_>>(), expected);
    assert_eq!(boundaries_after(LAYERS).count(), 0);
    // The sampler's first piece reaches its input in that layer.
    assert_eq!(
        scheduled_round(SAMPLER_INPUT_PIECE, LAYERS - 1),
        Some((PERMUTATIONS - 1, 0))
    );
    assert_eq!(
        scheduled_round(SAMPLER_OUTPUT_PIECE, 0),
        Some((PERMUTATIONS - 1, ROUNDS - 1))
    );
    // The pieces start at the top on rounds 11 and 23 and end on rounds 0 and 12 of their
    // permutations.
    for piece in 0..PIECES {
        let (permutation, half) = (piece / 2, piece % 2);
        assert_eq!(
            scheduled_round(piece, 0),
            Some((permutation, LAYERS * half + LAYERS - 1))
        );
        assert_eq!(
            scheduled_round(piece, LAYERS - 1),
            Some((permutation, LAYERS * half))
        );
    }
}

#[test]
fn the_tops_and_the_bottoms_read_every_cut_twice() {
    let pieces: Vec<F> = (0..PIECES).map(|m| F::from(m as u128 + 2)).collect();
    let params = ChainParams::ML_DSA_44;
    let bottoms = bottom_parts(params, &pieces);
    assert_eq!(bottoms.len(), HASH_PIECES + 1);
    assert_eq!(bottoms[0], (Table::Block(0), pieces[0]));
    for cut in 0..CUTS {
        // Cut `cut` is the whole top of piece `cut` and the bottom of the piece after it.
        assert_eq!(params.committed_top_lanes(cut), LANES);
        assert_eq!(bottoms[cut + 1], (Table::Cut(cut), pieces[cut + 1]));
    }
    assert_eq!(params.committed_top_lanes(SAMPLER_INPUT_PIECE), LANES);
    assert_eq!(
        bottoms[HASH_PIECES],
        (Table::SamplerCut, pieces[SAMPLER_OUTPUT_PIECE])
    );
    assert_eq!(params.committed_top_lanes(HASH_PIECES - 1), SEED_LANES);
    assert_eq!(
        params.committed_top_lanes(SAMPLER_OUTPUT_PIECE),
        STREAM_LANES
    );
    assert_eq!(params.committed_top_lanes(PIECES), 0);
    // Blocks 1 to 5 each leave alone at the piece weight; block 6 leaves with the
    // sampler's input.
    for (piece, permutation) in boundaries_after(LAYERS - 1) {
        let (parts, factor) = boundary_parts(ChainParams::ML_DSA_44, piece, permutation, &pieces);
        if permutation + 2 == PERMUTATIONS {
            let expected = vec![
                (Table::Block(permutation), pieces[piece]),
                (Table::SamplerInput, pieces[SAMPLER_INPUT_PIECE]),
            ];
            assert_eq!((parts, factor), (expected, F::ONE));
        } else {
            let expected = vec![(Table::Block(permutation), F::ONE)];
            assert_eq!((parts, factor), (expected, pieces[piece]));
        }
    }
}

#[test]
fn proof_length_matches_the_message_counts() {
    // `1095 + 24 l` elements on `2^l` records.
    for (log, expected) in [(8, 1287), (10, 1335), (12, 1383), (15, 1455), (16, 1479)] {
        assert_eq!(ChainShape::new(log).unwrap().proof_len(), expected);
    }
    assert_eq!(ChainShape::new(5), Err(ShapeError::ChainRecords));
    assert_eq!(ChainShape::new(17), Err(ShapeError::ChainRecords));
    assert_eq!(free_top_lanes(ChainParams::ML_DSA_44).count(), FREE_LANES);
}

#[cfg(feature = "prover")]
#[test]
fn the_layer_of_a_round_inverts_the_schedule() {
    for permutation in 0..PERMUTATIONS {
        for round in 0..ROUNDS {
            let (piece, step) = scheduled_layer(ChainParams::ML_DSA_44, permutation, round);
            assert_eq!(scheduled_round(piece, step), Some((permutation, round)));
        }
    }
}

#[test]
fn mldsa44_chain_constants_are_pinned() {
    assert_eq!(RATE_LANES, 17);
    assert_eq!(PERMUTATIONS, 8);
    assert_eq!(HASH_PIECES, 14);
    assert_eq!(SAMPLER_INPUT_PIECE, 14);
    assert_eq!(SAMPLER_OUTPUT_PIECE, 15);
    assert_eq!(PIECES, 16);
    assert_eq!(PIECE_VARS, 4);
    assert_eq!(CUTS, 13);
    assert_eq!(SEED_LANES, 4);
    assert_eq!(STREAM_LANES, 17);
    assert_eq!(FREE_LANES, 29);
    assert_eq!(BOUNDARIES, 6);
}

#[test]
fn rate_lanes_matches_shake256_rate() {
    // Keccak-f[1600] minus SHAKE-256 capacity (2 * 256 bits) is 1,088 bits = 17 lanes.
    assert_eq!(RATE_LANES * 64, BITS - 2 * 256);
    assert_eq!(RATE_LANES, STREAM_LANES);
}

#[test]
fn mldsa44_chain_constants_match_message_and_seed_lengths() {
    let mu_bytes = 64;
    let w1_encoded_bytes = 4 * 256 * 6 / 8;
    let rate_bytes = (BITS - 2 * 256) / 8;
    let active = ChainParams::new((mu_bytes + w1_encoded_bytes) / rate_bytes + 1, 1, 32 / 8);
    assert_eq!(active.permutations(), PERMUTATIONS);
    assert_eq!(active.seed_lanes(), SEED_LANES);
    assert_eq!(active.boundaries(), BOUNDARIES);
}

#[test]
#[should_panic(expected = "challenge hash needs at least one block")]
fn chain_params_rejects_zero_hash_blocks() {
    let _ = ChainParams::new(0, 1, 4);
}

#[test]
#[should_panic(expected = "sampler needs at least one block")]
fn chain_params_rejects_zero_sampler_blocks() {
    let _ = ChainParams::new(7, 0, 4);
}

#[test]
#[should_panic(expected = "seed needs at least one lane")]
fn chain_params_rejects_zero_seed_lanes() {
    let _ = ChainParams::new(7, 1, 0);
}

#[test]
fn chain_params_admits_sixteen_seed_lanes_below_rate() {
    let params = ChainParams::new(7, 1, RATE_LANES - 1);
    assert_eq!(params.seed_lanes(), RATE_LANES - 1);
}

#[test]
#[should_panic(expected = "seed lanes must be strictly below sponge rate")]
fn chain_params_rejects_full_rate_seed_lanes() {
    let _ = ChainParams::new(7, 1, RATE_LANES);
}

#[test]
#[should_panic(expected = "seed lanes must be strictly below sponge rate")]
fn chain_params_rejects_seed_lanes_above_rate() {
    let _ = ChainParams::new(7, 1, RATE_LANES + 1);
}

struct ExpectedChain {
    name: &'static str,
    w1_bytes: usize,
    sampler_blocks: usize,
    c_tilde_bytes: usize,
    hash_blocks: usize,
    permutations: usize,
    hash_pieces: usize,
    sampler_pieces: usize,
    sampler_input_piece: usize,
    sampler_output_piece: usize,
    pieces: usize,
    piece_vars: usize,
    inactive_pieces: usize,
    cuts: usize,
    sampler_cuts: usize,
    seed_lanes: usize,
    stream_lanes: usize,
    free_lanes: usize,
    boundaries: usize,
}

const EXPECTED_CHAINS: [ExpectedChain; 3] = [
    ExpectedChain {
        name: "ML-DSA-44",
        w1_bytes: 768,
        sampler_blocks: 1,
        c_tilde_bytes: 32,
        hash_blocks: 7,
        permutations: 8,
        hash_pieces: 14,
        sampler_pieces: 2,
        sampler_input_piece: 14,
        sampler_output_piece: 15,
        pieces: 16,
        piece_vars: 4,
        inactive_pieces: 0,
        cuts: 13,
        sampler_cuts: 1,
        seed_lanes: 4,
        stream_lanes: 17,
        free_lanes: 29,
        boundaries: 6,
    },
    ExpectedChain {
        name: "ML-DSA-65",
        w1_bytes: 768,
        sampler_blocks: 2,
        c_tilde_bytes: 48,
        hash_blocks: 7,
        permutations: 9,
        hash_pieces: 14,
        sampler_pieces: 4,
        sampler_input_piece: 14,
        sampler_output_piece: 17,
        pieces: 18,
        piece_vars: 5,
        inactive_pieces: 14,
        cuts: 13,
        sampler_cuts: 3,
        seed_lanes: 6,
        stream_lanes: 34,
        free_lanes: 27,
        boundaries: 6,
    },
    ExpectedChain {
        name: "ML-DSA-87",
        w1_bytes: 1024,
        sampler_blocks: 2,
        c_tilde_bytes: 64,
        hash_blocks: 9,
        permutations: 11,
        hash_pieces: 18,
        sampler_pieces: 4,
        sampler_input_piece: 18,
        sampler_output_piece: 21,
        pieces: 22,
        piece_vars: 5,
        inactive_pieces: 10,
        cuts: 17,
        sampler_cuts: 3,
        seed_lanes: 8,
        stream_lanes: 34,
        free_lanes: 25,
        boundaries: 8,
    },
];

#[test]
fn chain_params_full_counts_match_independent_derivation_for_all_sets() {
    use dovetail_keccak::trace::Shake256Trace;

    const MU_BYTES: usize = 64;
    const BITS_PER_BYTE: usize = 8;
    const LANE_BYTES: usize = 8;
    const SHAKE256_CAPACITY_BITS: usize = 512;
    const SHAKE256_RATE_BITS: usize = BITS - SHAKE256_CAPACITY_BITS;
    const SHAKE256_RATE_BYTES: usize = SHAKE256_RATE_BITS / BITS_PER_BYTE;
    // FIPS 202 SHAKE appends 4-bit suffix `1111` plus at least 2 bits (`1..1`) of `pad10*1`.
    const SHAKE_MIN_PAD_BITS: usize = 4 + 2;
    assert_eq!(SHAKE256_RATE_BITS, 1088);
    assert_eq!(SHAKE_MIN_PAD_BITS.div_ceil(SHAKE256_RATE_BITS), 1);
    assert_eq!(
        ((SHAKE256_RATE_BYTES - 1) * BITS_PER_BYTE + SHAKE_MIN_PAD_BITS)
            .div_ceil(SHAKE256_RATE_BITS),
        1
    );
    assert_eq!(
        (SHAKE256_RATE_BYTES * BITS_PER_BYTE + SHAKE_MIN_PAD_BITS).div_ceil(SHAKE256_RATE_BITS),
        2
    );

    for case in EXPECTED_CHAINS {
        let name = case.name;
        let message_bytes = MU_BYTES + case.w1_bytes;
        let derived_hash_blocks =
            (message_bytes * BITS_PER_BYTE + SHAKE_MIN_PAD_BITS).div_ceil(SHAKE256_RATE_BITS);
        let trace = Shake256Trace::new(&[&vec![0u8; message_bytes]], case.c_tilde_bytes);
        assert_eq!(derived_hash_blocks, trace.permutations().len(), "{name}");
        let derived_seed_lanes = case.c_tilde_bytes / LANE_BYTES;
        assert_eq!(derived_hash_blocks, case.hash_blocks, "{name}");
        let params = ChainParams::new(derived_hash_blocks, case.sampler_blocks, derived_seed_lanes);
        assert_eq!(params.hash_blocks(), case.hash_blocks, "{name}");
        assert_eq!(params.sampler_blocks(), case.sampler_blocks, "{name}");
        assert_eq!(params.permutations(), case.permutations, "{name}");
        assert_eq!(params.hash_pieces(), case.hash_pieces, "{name}");
        assert_eq!(params.sampler_pieces(), case.sampler_pieces, "{name}");
        assert_eq!(
            params.sampler_input_piece(),
            case.sampler_input_piece,
            "{name}"
        );
        assert_eq!(
            params.sampler_output_piece(),
            case.sampler_output_piece,
            "{name}"
        );
        assert_eq!(params.pieces(), case.pieces, "{name}");
        assert_eq!(params.piece_vars(), case.piece_vars, "{name}");
        assert_eq!(params.inactive_pieces(), case.inactive_pieces, "{name}");
        assert_eq!(params.cuts(), case.cuts, "{name}");
        assert_eq!(params.sampler_cuts(), case.sampler_cuts, "{name}");
        assert_eq!(params.seed_lanes(), case.seed_lanes, "{name}");
        assert_eq!(params.stream_lanes(), case.stream_lanes, "{name}");
        assert_eq!(params.free_lanes(), case.free_lanes, "{name}");
        assert_eq!(params.boundaries(), case.boundaries, "{name}");
    }
}

#[test]
fn chain_params_committed_top_lanes_match_per_piece_table_for_all_sets() {
    const MLDSA44_PER_PIECE: [usize; 16] = [
        25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 4, 25, 17,
    ];
    const MLDSA65_PER_PIECE: [usize; 32] = [
        25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 6, 25, 25, 25, 17, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0,
    ];
    const MLDSA87_PER_PIECE: [usize; 32] = [
        25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 8, 25, 25, 25, 17, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0,
    ];

    for (case, expected) in EXPECTED_CHAINS.iter().zip([
        MLDSA44_PER_PIECE.as_slice(),
        MLDSA65_PER_PIECE.as_slice(),
        MLDSA87_PER_PIECE.as_slice(),
    ]) {
        let params = ChainParams::new(
            case.hash_blocks,
            case.sampler_blocks,
            case.c_tilde_bytes / 8,
        );
        assert_eq!(params.piece_slots(), expected.len(), "{}", case.name);
        for (slot, &want) in expected.iter().enumerate() {
            assert_eq!(
                params.committed_top_lanes(slot),
                want,
                "{} slot {slot}",
                case.name
            );
        }
        assert_eq!(
            params.committed_top_lanes(expected.len()),
            0,
            "{} past cube",
            case.name
        );
    }
}

#[test]
fn chain_params_schedule_and_committed_top_lanes_cover_all_three_sets() {
    for case in EXPECTED_CHAINS {
        let name = case.name;
        let params = ChainParams::new(
            case.hash_blocks,
            case.sampler_blocks,
            case.c_tilde_bytes / 8,
        );
        let slots = 1usize << params.piece_vars();
        let mut seen = vec![[0usize; ROUNDS]; params.permutations()];
        for step in 0..LAYERS {
            for slot in 0..slots {
                if let Some((perm, round)) = params.scheduled_round(slot, step) {
                    seen[perm][round] += 1;
                } else {
                    assert!(slot >= params.pieces(), "{name} active slot {slot}");
                }
            }
        }
        assert!(
            seen.iter().flatten().all(|&count| count == 1),
            "{name} round bijection"
        );
        assert_eq!(params.scheduled_round(0, LAYERS), None, "{name}");
        assert_eq!(params.scheduled_round(params.pieces(), 0), None, "{name}");

        for step in 0..LAYERS - 1 {
            for slot in 0..slots {
                assert_eq!(
                    params.boundary_after(slot, step),
                    None,
                    "{name} step {step} slot {slot}"
                );
            }
        }
        let boundaries: Vec<(usize, usize)> = (0..slots)
            .filter_map(|slot| {
                params
                    .boundary_after(slot, LAYERS - 1)
                    .map(|perm| (slot, perm))
            })
            .collect();
        let expected_boundaries: Vec<(usize, usize)> =
            (1..case.hash_blocks).map(|perm| (2 * perm, perm)).collect();
        assert_eq!(boundaries, expected_boundaries, "{name}");
        assert_eq!(boundaries.len(), params.boundaries(), "{name}");

        let mut free_total = 0usize;
        for slot in 0..slots {
            let held = params.committed_top_lanes(slot);
            if slot < params.pieces() {
                free_total += LANES - held;
            } else {
                assert_eq!(held, 0, "{name} inactive slot {slot}");
            }
        }
        assert_eq!(free_total, params.free_lanes(), "{name}");
    }

    // Exact agreement with the existing ML-DSA-44 functions on their full domains.
    let mldsa44 = ChainParams::new(7, 1, 4);
    for slot in 0..=1 << PIECE_VARS {
        for step in 0..=LAYERS {
            assert_eq!(
                mldsa44.scheduled_round(slot, step),
                scheduled_round(slot, step),
                "slot {slot} step {step}"
            );
        }
    }
    for step in 0..=LAYERS {
        let from_params: Vec<(usize, usize)> = (0..PIECES)
            .filter_map(|slot| mldsa44.boundary_after(slot, step).map(|perm| (slot, perm)))
            .collect();
        let from_existing: Vec<(usize, usize)> = boundaries_after(step).collect();
        assert_eq!(from_params, from_existing, "step {step}");
    }
}

#[test]
fn chain_params_permutation_counts_match_shake256_trace_for_all_three_sets() {
    use dovetail_keccak::trace::{Phase, Shake256Trace};

    const MU_BYTES: usize = 64;
    const RATE_BYTES: usize = RATE_LANES * 8;
    for case in EXPECTED_CHAINS {
        let name = case.name;
        let params = ChainParams::new(
            case.hash_blocks,
            case.sampler_blocks,
            case.c_tilde_bytes / 8,
        );
        let msg = vec![0x5a_u8; MU_BYTES + case.w1_bytes];
        let challenge_trace = Shake256Trace::new(&[&msg], case.c_tilde_bytes);
        assert_eq!(
            challenge_trace.permutations().len(),
            params.hash_blocks(),
            "{name} challenge permutations"
        );
        assert!(
            challenge_trace
                .permutations()
                .iter()
                .all(|edge| edge.phase == Phase::Absorb),
            "{name} challenge hash needs no second squeeze permutation"
        );

        let sampler_output_bytes = case.sampler_blocks * RATE_BYTES;
        let sampler_trace = Shake256Trace::new(&[challenge_trace.output()], sampler_output_bytes);
        assert_eq!(
            sampler_trace.permutations().len(),
            params.sampler_blocks(),
            "{name} sampler permutations"
        );
        assert_eq!(
            sampler_trace.permutations()[0].phase,
            Phase::Absorb,
            "{name} sampler first perm"
        );
        assert!(
            sampler_trace.permutations()[1..]
                .iter()
                .all(|edge| edge.phase == Phase::Squeeze),
            "{name} sampler continuation perms"
        );
        assert_eq!(
            challenge_trace.permutations().len() + sampler_trace.permutations().len(),
            params.permutations(),
            "{name} total permutations"
        );
    }
}

fn assert_top_lane_partition(name: &str, params: ChainParams) {
    let slots = 1usize << params.piece_vars();
    let blocks = params.sampler_blocks();
    assert_eq!(params.piece_slots(), slots, "{name} blocks={blocks}");
    assert_eq!(
        params.pieces() + params.inactive_pieces(),
        slots,
        "{name} blocks={blocks}"
    );

    let mut free = free_top_lanes(params);
    let mut committed_total = 0;
    let mut free_total = 0;
    for slot in 0..slots {
        let held = params.committed_top_lanes(slot);
        if slot >= params.pieces() {
            assert_eq!(held, 0, "{name} blocks={blocks} inactive slot {slot}");
            continue;
        }
        assert!(held <= LANES);
        committed_total += held;
        for lane in held..LANES {
            assert_eq!(free.next(), Some((slot, lane)), "{name} blocks={blocks}");
            free_total += 1;
        }
    }
    assert_eq!(free.next(), None, "{name} blocks={blocks}");
    assert_eq!(free_total, params.free_lanes(), "{name} blocks={blocks}");
    let zero_total = params.inactive_pieces() * LANES;
    assert_eq!(committed_total + free_total + zero_total, slots * LANES);
    let expected_committed =
        (params.cuts() + params.sampler_cuts()) * LANES + params.seed_lanes() + RATE_LANES;
    assert_eq!(committed_total, expected_committed);
}

// Exercise both sampler lengths for each hash shape, including combinations
// outside the selected profiles.
fn schedules() -> impl Iterator<Item = (&'static str, ChainParams)> {
    EXPECTED_CHAINS.into_iter().flat_map(|case| {
        [1, 2].into_iter().map(move |blocks| {
            let params = ChainParams::new(case.hash_blocks, blocks, case.seed_lanes);
            (case.name, params)
        })
    })
}

#[test]
fn top_lanes_partition_the_padded_cube_for_all_sets_and_block_counts() {
    for (name, params) in schedules() {
        assert_top_lane_partition(name, params);
    }
}

#[test]
fn chain_params_piece_bottom_covers_continuation_squeezes_and_matches_mldsa44_tables() {
    use dovetail_keccak::trace::{Phase, Shake256Trace};

    for (name, params) in schedules() {
        let mut messages = params.boundaries_after(LAYERS - 1);
        for slot in 0..params.piece_slots() {
            let bottom = params.piece_bottom(slot);
            let boundary = params.boundary_after(slot, LAYERS - 1);
            if slot == 0 {
                assert_eq!(bottom, Some(PieceBottom::InitialBlock));
                assert_eq!(boundary, None);
            } else if slot < params.hash_pieces() {
                let expected_block = slot.is_multiple_of(2).then_some(slot / 2);
                assert_eq!(
                    bottom,
                    Some(PieceBottom::HashCut { cut: slot - 1 }),
                    "{name} slot {slot}"
                );
                assert_eq!(boundary, expected_block, "{name} slot {slot}");
                if let Some(block) = expected_block {
                    assert_eq!(messages.next(), Some((slot, block)), "{name} slot {slot}");
                }
            } else if slot == params.sampler_input_piece() {
                assert_eq!(bottom, Some(PieceBottom::SamplerInput));
                assert_eq!(boundary, None);
            } else if slot < params.pieces() {
                let cut = slot - params.sampler_input_piece() - 1;
                assert_eq!(
                    bottom,
                    Some(PieceBottom::SamplerCut { cut }),
                    "{name} slot {slot}"
                );
                assert_eq!(boundary, None);
            } else {
                assert_eq!(bottom, None, "{name} inactive slot {slot}");
                assert_eq!(boundary, None);
            }
        }
        assert_eq!(messages.next(), None, "{name} unexpected boundary");
        if params.sampler_blocks() == 2 {
            let perm1_first = params.sampler_input_piece() + 2;
            assert_eq!(
                params.piece_bottom(perm1_first),
                Some(PieceBottom::SamplerCut { cut: 1 }),
                "{name} sampler perm 1 first piece"
            );
            assert_eq!(
                params.scheduled_round(perm1_first, LAYERS - 1),
                Some((params.hash_blocks() + 1, 0))
            );
            let seed = vec![0x3c_u8; params.seed_lanes() * 8];
            let trace = Shake256Trace::new(&[&seed], 2 * RATE_LANES * 8);
            assert_eq!(trace.permutations().len(), 2);
            assert_eq!(trace.permutations()[1].phase, Phase::Squeeze);
            // All 25 lanes (including non-zero capacity) feed permutation 1 directly.
            assert_eq!(
                trace.permutations()[1].input,
                trace.permutations()[0].output,
                "{name} full-state continuation"
            );
            assert!(trace.permutations()[0].output[RATE_LANES..]
                .iter()
                .any(|&lane| lane != 0));
        }
    }

    // Exact agreement with ML-DSA-44 `bottom_parts`.
    let mldsa44 = ChainParams::new(7, 1, 4);
    let weights: Vec<F> = (0..PIECES).map(|idx| F::from(idx as u128 + 1)).collect();
    let existing = bottom_parts(mldsa44, &weights);
    let mut tables = Vec::new();
    assert_eq!(weights.len(), mldsa44.piece_slots());
    for (slot, &weight) in weights.iter().enumerate() {
        match mldsa44.piece_bottom(slot) {
            Some(PieceBottom::InitialBlock) => tables.push((Table::Block(0), weight)),
            Some(PieceBottom::HashCut { cut }) => {
                tables.push((Table::Cut(cut), weight));
            }
            Some(PieceBottom::SamplerCut { cut: 0 }) => {
                tables.push((Table::SamplerCut, weight));
            }
            Some(PieceBottom::SamplerInput | PieceBottom::SamplerCut { .. }) | None => {}
        }
    }
    assert_eq!(tables, existing);
}
