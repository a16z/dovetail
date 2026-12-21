use super::*;
use crate::bit_table::claims::eq_table_lsb;
use crate::params::{MlDsa65, MlDsa87};
use crate::protocol::arithmetic_stage::contract_challenge_records;
use crate::sampler_memory::{
    field_ops::ext_i64, layout::COEFFICIENTS, read_check::ReadCheckKernelFor,
};
use dovetail_proof::{field::Fp, sumcheck::SumcheckKernel};
use dovetail_prover::sampler::read::fold_ext2_in_place;
use jolt_field::{One, Ring};

fn sample_ext2(seed: u64) -> Ext2 {
    let a = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    let b = seed.wrapping_mul(0xBF58_476D_1CE4_E5B9).wrapping_add(7);
    Ext2::new(Fp::from_u64(a), Fp::from_u64(b))
}

#[test]
fn sampler_polynomial_namespaces_match_literal_bytes() {
    assert_eq!(&READ_CHECK_NS, b"dovetail/read/v1");
    assert_eq!(&SLOT_CHECK_NS, b"dovetail/slot/v1");
}

#[test]
fn fold_ext2_in_place_matches_scalar_reference() {
    let r = sample_ext2(42);
    for len in [2_usize, 4, 2048, 4096, 8192, 16384, 32768] {
        let input: Vec<Ext2> = (0..len).map(|i| sample_ext2(i as u64 + 3)).collect();
        let expected: Vec<Ext2> = input
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| p[0] + r * (p[1] - p[0]))
            .collect();
        let mut got = input;
        fold_ext2_in_place(&mut got, r);
        assert_eq!(got, expected, "mismatch at len={len}");
    }
}

#[test]
fn factored_challenge_matches_dense_at_every_round() {
    // Deterministic pseudorandom extension points and ternary coefficients.
    let mut seed = 0xd1b5_4a32_d192_ed03_u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for log_n in [0, 1, 5, 9] {
        let rho: Vec<_> = (0..log_n).map(|_| sample_ext2(next())).collect();
        let eq_rho = eq_table_lsb(&rho);
        let wa = core::array::from_fn(|_| sample_ext2(next()));
        let raw: Vec<_> = (0..COEFFICIENTS * eq_rho.len())
            .map(|_| (next() % 3) as i8 - 1)
            .collect();
        let mut w: Vec<_> = eq_rho
            .iter()
            .flat_map(|&wt| wa.iter().map(move |&a| wt * a))
            .collect();
        let mut c: Vec<_> = raw.iter().map(|&v| ext_i64(i64::from(v))).collect();
        let contracted = contract_challenge_records(&eq_rho, &raw);
        let mut product = ChallengeProduct::new(wa, contracted, eq_rho);
        for round in 0..ADDRESS_VARIABLES + log_n {
            let mut expected = (Ext2::zero(), Ext2::zero(), Ext2::zero());
            for (pw, pc) in w.as_chunks::<2>().0.iter().zip(c.as_chunks::<2>().0) {
                let dw = pw[1] - pw[0];
                let dc = pc[1] - pc[0];
                expected.0 += pw[0] * pc[0];
                expected.1 += pw[0] * dc + dw * pc[0];
                expected.2 += dw * dc;
            }
            assert_eq!(product.coefficients(), expected, "round {round}");
            let r = sample_ext2(next());
            product.bind(round, r, &raw);
            fold_ext2_in_place(&mut w, r);
            fold_ext2_in_place(&mut c, r);
        }
        assert_eq!(product.weights, w);
        assert_eq!(product.values, c);
    }
}

// The two summands are products of three multilinear columns apiece.
// Expand each pair as three linear factors, then bind all six columns.
fn fold_batch_cube(cells: &mut Vec<[Ext2; 6]>, x: Ext2) -> ([Ext2; 4], [Ext2; 2]) {
    let mut coefficients = [Ext2::zero(); 4];
    let mut endpoints = [Ext2::zero(); 2];
    *cells = cells
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| {
            let left = pair[0];
            let right = pair[1];
            let delta: [Ext2; 6] = core::array::from_fn(|i| right[i] - left[i]);
            for i in [0, 3] {
                let [a, b, c] = [left[i], left[i + 1], left[i + 2]];
                let [da, db, dc] = [delta[i], delta[i + 1], delta[i + 2]];
                let linear = a * db + da * b;
                coefficients[0] += a * b * c;
                coefficients[1] += linear * c + a * b * dc;
                coefficients[2] += da * db * c + linear * dc;
                coefficients[3] += da * db * dc;
                endpoints[0] += a * b * c;
                endpoints[1] += right[i] * right[i + 1] * right[i + 2];
            }
            core::array::from_fn(|i| left[i] + x * delta[i])
        })
        .collect();
    (coefficients, endpoints)
}

#[test]
fn batched_read_keeps_full_slot_equality() {
    batched_read_keeps_full_slot_equality_for::<MlDsa65>();
    batched_read_keeps_full_slot_equality_for::<MlDsa87>();
}

fn batched_read_keeps_full_slot_equality_for<P: ParamSet>() {
    use crate::sampler_memory::read_check::validate_shape;

    let zero = Ext2::zero();
    let one = Ext2::one();
    let beta = ext_i64(3);
    let slot_destination = [0, 0, 0, 1, 0, 0, 0, 0, 1].map(ext_i64);
    let read_coordinates = [0, 0, 0, -1, 0, 0, 0, 0, 1].map(ext_i64);
    let public_basis = [ext_i64(-1), ext_i64(2)];
    // Slot zero writes +1 at byte t in record t. Record 1 reads it again at slot 256.
    let mut slots = [0_u64; 528];
    slots[0] = 1 << 6;
    slots[264] = (1 << 6) | (1 << 16);
    slots[264 + 256] = slots[264] | (1 << 7);
    let mut masks = [0_u64; 320];
    masks[6] = 1;
    masks[160 + 6] = 1;
    masks[160 + 16] = 1;
    masks[160 + 4 * 32 + 6] = 1;
    masks[160 + 4 * 32 + 7] = 1;
    masks[160 + 4 * 32 + 16] = 1;
    let count = validate_shape::<P>(&slots, &masks, public_basis.len());
    assert_eq!(count.ok(), Some(2));
    let mut raw = [0_i8; 512];
    raw[0] = 1;
    raw[257] = 1;
    raw[511] = 1; // The second accept transfers the pre-read to target 255.
    let mut address_weights = [zero; 256];
    address_weights[0] = ext_i64(2);
    address_weights[1] = ext_i64(3);
    let s_c = ext_i64(4);

    for (slot_point, address_point, record) in [
        (slot_destination, [zero; 8], zero),
        ([sample_ext2(13); 9], [ext_i64(2); 8], sample_ext2(47)),
    ] {
        let read = ReadCheckKernelFor::<P>::from_packed(&slots, &masks, &read_coordinates, &[one]);
        let v_r = read.input_claim();
        assert_eq!(v_r, ext_i64(2));
        let contracted = contract_challenge_records(&public_basis, &raw);
        let product = ChallengeProduct::new(address_weights, contracted, public_basis.to_vec());
        let mut batch = BatchedReadCheckKernel::new(
            read,
            v_r,
            read_coordinates.to_vec(),
            beta,
            s_c,
            product,
            &raw,
        );
        // Boolean truth tables, least significant variable first. Memory persists
        // after each write, including the entire padded suffix of each address.
        let mut cells = Vec::with_capacity(2 * 256 * 512);
        for t in 0..2 {
            for a in 0..256 {
                for s in 0..512 {
                    let eq = ext_i64(2 * i64::from(s == 256) - i64::from(s == 264));
                    let ra = a == t && (s == 0 || (t == 1 && s == 256));
                    let target = t == 1 && a == 255;
                    let val = (a == t && s > 0) || (target && s > 256);
                    let address_weight = 2 * i64::from(a < 2) + i64::from(a == 1);
                    let record_weight = if t == 0 { -1 } else { 2 };
                    cells.push([
                        eq * ext_i64(i64::from(t == 1)),
                        ext_i64(i64::from(ra)),
                        ext_i64(i64::from(val)),
                        beta * eq,
                        ext_i64(record_weight * address_weight),
                        ext_i64(i64::from(a == t || target)),
                    ]);
                }
            }
        }
        let mut claim = batch.input_claim();
        assert_eq!(claim, ext_i64(14));
        assert_eq!(batch.num_rounds(), 18);
        assert_eq!(batch.degree_bound(), 3);
        let point = slot_point.into_iter().chain(address_point).chain([record]);
        for (round, x) in point.enumerate() {
            let poly = batch.round_polynomial(round, claim).expect("batch round");
            let (expected, ends) = fold_batch_cube(&mut cells, x);
            assert_eq!(poly.coefficients(), &expected[..], "batch round {round}");
            assert_eq!([poly.evaluate(zero), poly.evaluate(one)], ends);
            assert_eq!(ends[0] + ends[1], claim);
            claim = poly.evaluate(x);
            batch.bind_challenge(round, x).expect("batch bind");
        }
        batch.finish().expect("all eighteen coordinates bound");
        let [read_eq, ra, val, scaled_eq, weight, c] = cells[0];
        assert_eq!(batch.read.leaves(), Some([ra, val]));
        assert_eq!(batch.challenge.weights, [weight]);
        assert_eq!(batch.challenge.values, [c]);
        assert_eq!(batch.chall_scale, scaled_eq);
        assert_eq!(claim, read_eq * ra * val + scaled_eq * weight * c);
        if slot_point == slot_destination {
            assert_eq!([ra, val, scaled_eq, claim], [zero, one, -beta, ext_i64(6)]);
        }
    }
}

#[test]
fn challenge_address_to_record_boundary() {
    let two = ext_i64(2);
    let weights = core::array::from_fn(|a| ext_i64(2 + i64::from(a >= 128)));
    for records in [2, 1] {
        let mut raw = vec![1_i8; records * COEFFICIENTS];
        let record_weights = if records == 2 {
            raw[COEFFICIENTS..].fill(-1);
            vec![ext_i64(-1), two]
        } else {
            vec![Ext2::one()]
        };
        let contracted = contract_challenge_records(&record_weights, &raw);
        let mut product = ChallengeProduct::new(weights, contracted, record_weights);
        for round in 0..7 {
            product.bind(round, Ext2::zero(), &raw);
        }
        let value = ext_i64(if records == 2 { -3 } else { 1 });
        assert_eq!(product.address_weights(), &[two, ext_i64(3)]);
        assert_eq!(product.values, [value; 2]);
        assert_eq!(product.coefficients(), (two * value, value, Ext2::zero()));
        product.bind(7, two, &raw);
        if records == 2 {
            assert_eq!(
                product.coefficients(),
                (ext_i64(-4), ext_i64(20), ext_i64(-24)),
                "first record polynomial"
            );
            assert_eq!(product.weights, [ext_i64(-4), ext_i64(8)]);
            assert_eq!(product.values, [Ext2::one(), ext_i64(-1)]);
            product.bind(8, two, &raw);
            assert_eq!(product.weights, [ext_i64(20)]);
            assert_eq!(product.values, [ext_i64(-3)]);
        } else {
            assert_eq!(product.weights, [ext_i64(4)]);
            assert_eq!(product.values, [Ext2::one()]);
        }
    }
}

#[cfg(feature = "test-hooks")]
mod wide {
    use super::super::replay::{
        basis, finish_replay, peers, prover_channel, refused_context, verifier_channel,
    };
    use super::super::*;
    use super::{
        contract_challenge_records, eq_table_lsb, ext_i64, MlDsa65, MlDsa87, COEFFICIENTS,
    };
    use crate::sampler_memory::read_check::test_support::PreparedRowsFor;
    use crate::sampler_memory::{
        layout::PieceLayout,
        witness::{PackedWitness, RefreshSlotMasks},
    };
    use jolt_field::One;

    struct Records<P: ParamSet> {
        witness: PackedWitness<P>,
        raw: Vec<i8>,
    }

    impl<P: ParamSet> Records<P> {
        fn from_rows(rows: &PreparedRowsFor<P>, records: core::ops::Range<usize>) -> Self {
            let width = P::SAMPLER_TABLE_CELLS;
            let range = records.start * width..records.end * width;
            let a = &rows.a()[range.clone()];
            let tables = (a, &rows.b()[range]);
            let witness = PackedWitness::<P>::from_sampler_tables(&tables, records.len())
                .expect("complete prepared rows");
            let raw = a
                .chunks_exact(width)
                .flat_map(|row| &row[..COEFFICIENTS])
                .map(|&cell| i8::try_from(cell - 1).expect("decoded ternary coefficient"))
                .collect();
            Self { witness, raw }
        }

        fn product(&self, rho: &[Ext2]) -> ChallengeProduct {
            let weights = core::array::from_fn(|a| ext_i64(i64::from(a == 193)));
            let record_weights = eq_table_lsb(rho);
            let contracted = contract_challenge_records(&record_weights, &self.raw);
            ChallengeProduct::new(weights, contracted, record_weights)
        }

        fn prove(self, rho: &[Ext2], fault: SamplerFault) -> (SamplerStageOutput, Vec<u8>, Ext2) {
            let mut channel = prover_channel::<P>();
            let product = self.product(rho);
            let claim = self
                .raw
                .as_chunks::<COEFFICIENTS>()
                .0
                .iter()
                .enumerate()
                .map(|(t, row)| basis(rho, t) * ext_i64(i64::from(row[193])))
                .sum();
            let output = prove_sampler(
                &mut channel,
                self.witness,
                rho,
                product,
                &self.raw,
                claim,
                fault,
            )
            .expect("component prover");
            (output, channel.narg_string().to_vec(), claim)
        }
    }

    fn assert_round_trip<P: ParamSet>(
        sent: &SamplerStageOutput,
        bytes: &[u8],
        records: usize,
        rho: &[Ext2],
        claim: Ext2,
    ) -> Ext2 {
        let (got, public_weight) = finish_replay::<P>(bytes, records, rho, claim);
        replay::assert_same_output(&got, sent);
        public_weight
    }

    #[test]
    fn sampler_component_transcript_and_pending_finish() {
        sampler_component_transcript_and_pending_finish_for::<MlDsa65>();
        sampler_component_transcript_and_pending_finish_for::<MlDsa87>();
    }

    fn sampler_component_transcript_and_pending_finish_for<P: ParamSet>() {
        let rows = PreparedRowsFor::<P>::new();
        let record = Records::from_rows(&rows, 1..2);
        let last = record.witness.slots[263];
        assert_eq!(last & 127, 1 << 6, "last accept has label zero");
        let (sent, bytes, claim) = record.prove(&[], SamplerFault::None);
        let public_weight = assert_round_trip::<P>(&sent, &bytes, 1, &[], claim);

        let mut channel = verifier_channel::<P>(&bytes);
        let pending =
            verify_sampler_for::<P>(&mut channel, 1, &[], claim).expect("unchanged Stage 2");
        assert!(matches!(
            pending.finish(public_weight + Ext2::one()),
            Err(AkitaError::InvalidProof)
        ));
    }

    #[test]
    fn sampler_component_two_records_with_a_record_point() {
        sampler_component_two_records_with_a_record_point_for::<MlDsa65>();
        sampler_component_two_records_with_a_record_point_for::<MlDsa87>();
    }

    fn sampler_component_two_records_with_a_record_point_for<P: ParamSet>() {
        let rows = PreparedRowsFor::<P>::new();
        let rho = [ext_i64(3)];
        let records = Records::from_rows(&rows, 0..2);
        let (sent, bytes, claim) = records.prove(&rho, SamplerFault::None);
        let expected = if P::TAU.is_multiple_of(2) { 3 } else { -3 };
        assert_eq!(claim, ext_i64(expected));
        assert_round_trip::<P>(&sent, &bytes, 2, &rho, claim);
    }

    #[test]
    fn read_handoff_and_all_opening_families() {
        read_handoff_and_all_opening_families_for::<MlDsa65>();
        read_handoff_and_all_opening_families_for::<MlDsa87>();
    }

    fn read_handoff_and_all_opening_families_for<P: ParamSet>() {
        use dovetail_proof::transcript::absorb_event;
        use dovetail_types::labels::sampler_slot_label;
        use dovetail_verifier::arithmetic::receive_ext2;

        let rows = PreparedRowsFor::<P>::new();
        let (_, bytes, claim) = Records::from_rows(&rows, 1..2).prove(&[], SamplerFault::None);
        let mut channel = verifier_channel::<P>(&bytes);
        let pending =
            verify_sampler_for::<P>(&mut channel, 1, &[], claim).expect("Stage 2 terminal");
        let evaluations = pending.read_evaluations();
        let expected_mix = evaluations.beta_b;
        let read_leaves = [
            evaluations.ra_eval,
            evaluations.val_eval,
            evaluations.c_eval,
        ];
        let weight = basis(&pending.output.r_a, 193);
        let out = pending.finish(weight).expect("Stage 1c terminal");
        let words = &rows.words()[P::LIVE_DRAWS..];
        // Read the handoff independently and follow its three leaves to the next event.
        let mut prefix = verifier_channel::<P>(&bytes);
        let (read_point, mix, handoff) = replay::read_draws::<P>(&mut prefix, 0).expect("read mix");
        assert_eq!(mix, expected_mix);
        let mut read = Ext2::zero();
        let mut leaves = [Ext2::zero(); TOTAL_STAGE2_COLS];
        for (slot, &word) in words.iter().enumerate() {
            let value = i64::from(word & (1 << 7) != 0) - i64::from(word & (1 << 8) != 0);
            read += basis(&read_point, slot) * ext_i64(value);
            let w = basis(&out.r_s_tau, slot);
            for (bit, leaf) in leaves.iter_mut().enumerate() {
                if word & (1 << bit) != 0 {
                    *leaf += w;
                }
            }
        }
        assert_ne!(read, Ext2::zero());
        assert_eq!(handoff, read);
        let terminal = replay::read_handoffs::<P>(&mut prefix, 0, read + mix * claim);
        let (point, wire_leaves) = terminal.expect("read rounds");
        assert_eq!(point[read_point.len()..], out.r_a[..]);
        assert_eq!(wire_leaves, read_leaves);
        absorb_event(&mut *prefix, sampler_slot_label(P::SET), &[]).expect("slot event");
        for (i, &expected) in out.r_e.iter().enumerate() {
            let round = u32::try_from(i).expect("six sign coordinates");
            let site = draw_site(2, 1, round);
            bind_draw_list(&mut *prefix, [(site, DRAW_KIND_EXTENSION)])
                .expect("bind sign coordinate");
            prefix
                .work(WorkClass::SamplerPoint.bits())
                .expect("sign coordinate work");
            let x = challenge_extension_prebound(&mut *prefix, site).expect("sign coordinate");
            assert_eq!(x, expected);
        }
        let sign = receive_ext2(&mut *prefix).expect("sign before the zero-check points");
        let mask: Ext2 = (0..P::TAU).map(|step| basis(&out.r_e, step)).sum();
        assert_eq!(sign, mask + out.f5_target);
        assert_eq!(out.f3_leaves[..16], leaves[..16]);
        assert_eq!(out.f3_leaves[16..], leaves[24..]);
        assert_eq!(out.f4_leaves, leaves[16..24]);
        assert_ne!(out.f4_leaves[0], out.f4_leaves[1]);
        let mut negative = Ext2::zero();
        let row = &rows.b()[P::SAMPLER_TABLE_CELLS..];
        for (step, &sign) in row[..P::TAU].iter().enumerate() {
            if sign == 1 {
                negative += basis(&out.r_e, P::TAU - 1 - step);
            }
        }
        assert_eq!(out.f5_target, -(negative + negative));
    }

    mod verifier_context {
        use super::{draw_site, Ext2, ParamSet, ProtocolSiteId, SamplerFault, ADDRESS_VARIABLES};
        use akita_transcript::ProtocolMessageKind;
        use dovetail_proof::sumcheck::SumcheckRole;

        pub(super) enum RefusalBoundary {
            ReadRoundBody,
            SlotRoundBody,
            FinalSlotChallenge,
        }

        pub(super) fn assert_round_refusal<P: ParamSet>(
            site: ProtocolSiteId,
            kind_code: u32,
            rho: &[Ext2],
            fault: SamplerFault,
            boundary: RefusalBoundary,
        ) {
            // A round logs its body before reading coefficients and its challenge after work.
            // After the final challenge the canonical leaf reads and terminal emit no context.
            let slot_rounds = P::SAMPLER_SLOT_BITS + rho.len();
            let body = (SumcheckRole::RoundBody, ProtocolMessageKind::ProofAtoms);
            let (base, invocation, (role, kind)) = match boundary {
                RefusalBoundary::ReadRoundBody => {
                    assert!((site.round as usize) < slot_rounds + ADDRESS_VARIABLES);
                    (draw_site(1, 3, site.round), 0, body)
                }
                RefusalBoundary::SlotRoundBody => {
                    assert!((site.round as usize) < slot_rounds);
                    (draw_site(2, 6, site.round), 1, body)
                }
                RefusalBoundary::FinalSlotChallenge => {
                    let round = u32::try_from(slot_rounds - 1).expect("last slot round");
                    let challenge = (SumcheckRole::Challenge, ProtocolMessageKind::Challenge);
                    (draw_site(2, 6, round), 1, challenge)
                }
            };
            let expected = ProtocolSiteId {
                invocation,
                detail: role as u32,
                ..base
            };
            assert_eq!(site, expected, "{fault:?}");
            assert_eq!(kind_code, kind as u32, "{fault:?}");
        }

        pub(super) fn assert_after_sign_work<P: ParamSet>(
            (site, kind): (ProtocolSiteId, u32),
            challenge_kind: u32,
            rho: &[Ext2],
            fault: SamplerFault,
        ) {
            if site.group == 6 {
                let boundary = if kind == challenge_kind {
                    RefusalBoundary::FinalSlotChallenge
                } else {
                    RefusalBoundary::SlotRoundBody
                };
                assert_round_refusal::<P>(site, kind, rho, fault, boundary);
                return;
            }
            let valid = match (site.group, site.round) {
                (1, 5) | (2, 0..=8) | (4, 6) | (5, 0..=5) => true,
                (3, 0) => !rho.is_empty(),
                _ => false,
            };
            assert!(valid, "unexpected post-sign work context {site:?}");
            assert_eq!(site, draw_site(2, site.group, site.round));
            assert_eq!(kind, challenge_kind);
        }
    }

    use verifier_context::{assert_after_sign_work, assert_round_refusal, RefusalBoundary};

    fn assert_driver_refusal<P: ParamSet>(
        record: Records<P>,
        rho: &[Ext2],
        fault: SamplerFault,
        boundary: RefusalBoundary,
    ) {
        let records = record.raw.len() / COEFFICIENTS;
        let (_, bytes, claim) = record.prove(rho, fault);
        let mut channel = verifier_channel::<P>(&bytes);
        let (site, kind_code) = refused_context::<P>(&mut channel, records, rho, claim, fault)
            .expect("sampler replay context");
        assert_round_refusal::<P>(site, kind_code, rho, fault, boundary);
    }

    #[test]
    fn sampler_rejects_changed_handoffs_and_leaves() {
        sampler_rejects_changed_handoffs_and_leaves_for::<MlDsa65>();
        sampler_rejects_changed_handoffs_and_leaves_for::<MlDsa87>();
    }

    fn sampler_rejects_changed_handoffs_and_leaves_for<P: ParamSet>() {
        use RefusalBoundary::{FinalSlotChallenge, ReadRoundBody, SlotRoundBody};

        let rows = PreparedRowsFor::<P>::new();
        for (fault, boundary) in [
            (SamplerFault::PerturbVr, ReadRoundBody),
            (SamplerFault::PerturbRa, SlotRoundBody),
            (SamplerFault::PerturbVal, SlotRoundBody),
            (SamplerFault::PerturbC, SlotRoundBody),
            (SamplerFault::PerturbSPrime, SlotRoundBody),
        ] {
            assert_driver_refusal::<P>(Records::from_rows(&rows, 1..2), &[], fault, boundary);
        }
        for bit in 0..TOTAL_STAGE2_COLS {
            let fault = SamplerFault::PerturbStage2Leaf(bit);
            let record = Records::from_rows(&rows, 1..2);
            assert_driver_refusal::<P>(record, &[], fault, FinalSlotChallenge);
        }
    }

    #[test]
    fn sampler_rejects_changed_sign_handoff_at_two_records() {
        sampler_rejects_changed_sign_handoff_at_two_records_for::<MlDsa65>();
        sampler_rejects_changed_sign_handoff_at_two_records_for::<MlDsa87>();
    }

    fn sampler_rejects_changed_sign_handoff_at_two_records_for<P: ParamSet>() {
        let rows = PreparedRowsFor::<P>::new();
        let records = Records::from_rows(&rows, 0..2);
        assert_driver_refusal::<P>(
            records,
            &[ext_i64(3)],
            SamplerFault::PerturbSPrime,
            RefusalBoundary::SlotRoundBody,
        );
    }

    #[test]
    fn sampler_rejects_inactive_counter_with_consistent_products() {
        sampler_rejects_inactive_counter_with_consistent_products_for::<MlDsa65>();
        sampler_rejects_inactive_counter_with_consistent_products_for::<MlDsa87>();
    }

    fn sampler_rejects_inactive_counter_with_consistent_products_for<P: ParamSet>() {
        use crate::sampler_memory::slot_check::FLAG_INACTIVE;

        let mut record = Records::from_rows(&PreparedRowsFor::<P>::new(), 0..1);
        let word = &mut record.witness.slots[263];
        assert_eq!(*word & 127, 63);
        // A rejected byte 255 with counter 62 has slack 2. Its four byte
        // products are one and the low counter-pair product is zero.
        *word &= !(FLAG_INACTIVE | 1);
        *word |= (2 << 10) | (255 << 16);
        for rule in PieceLayout::two_bit().product_rules() {
            let bit = (*word >> rule.left) & (*word >> rule.right) & 1;
            *word = (*word & !(1 << rule.product)) | (bit << rule.product);
        }
        record.witness.refresh_slot_masks(263);
        assert_driver_refusal::<P>(
            record,
            &[],
            SamplerFault::AllowFalseWitness,
            RefusalBoundary::FinalSlotChallenge,
        );
    }

    #[test]
    fn sampler_rejects_missing_final_sign_of_either_polarity() {
        sampler_rejects_missing_final_sign_of_either_polarity_for::<MlDsa65>();
        sampler_rejects_missing_final_sign_of_either_polarity_for::<MlDsa87>();
    }

    fn sampler_rejects_missing_final_sign_of_either_polarity_for<P: ParamSet>() {
        for flip in [false, true] {
            let rows = PreparedRowsFor::<P>::with_sign_flip(flip);
            let mut record = Records::from_rows(&rows, 1..2);
            let sign_point = [Ext2::zero(); COUNTER_BITS];
            let (target, mask) = record.witness.sign_target(&[], &sign_point);
            let last = rows.b()[P::SAMPLER_TABLE_CELLS + P::TAU - 1];
            assert_eq!(last == 1, !P::TAU.is_multiple_of(2) ^ flip);
            assert_eq!(mask, Ext2::one());
            assert_eq!(target, ext_i64(1 - 2 * i64::from(last)));
            let slots = &mut record.witness.slots;
            // Delay the penultimate accept to the last draw. This leaves
            // only the sign target short, with all local transitions legal.
            assert_eq!(slots[261] & 127, 1);
            assert_eq!(slots[262] & 127, 65);
            assert_eq!(slots[263] & 127, 64);
            slots[263] = slots[262];
            slots[262] = slots[261];
            record.witness.refresh_slot_masks(263);
            // Undo the omitted write: its pre-read was transferred to 255.
            assert_eq!(record.witness.sign_target(&[], &sign_point), (target, mask));
            record.raw[193] = record.raw[255];
            record.raw[255] = 0;
            assert_driver_refusal::<P>(
                record,
                &[],
                SamplerFault::AllowFalseWitness,
                RefusalBoundary::FinalSlotChallenge,
            );
        }
    }

    #[test]
    fn sampler_refuses_invalid_entry_shapes_before_transcript_io() {
        sampler_refuses_invalid_entry_shapes_before_transcript_io_for::<MlDsa65>();
        sampler_refuses_invalid_entry_shapes_before_transcript_io_for::<MlDsa87>();
    }

    fn sampler_refuses_invalid_entry_shapes_before_transcript_io_for<P: ParamSet>() {
        let rows = PreparedRowsFor::<P>::new();
        // Each failed prover entry must leave its initial proof empty.
        for case in 0..10 {
            let mut record = Records::from_rows(&rows, 1..2);
            let mut product = record.product(&[]);
            let wrong_point = [Ext2::zero()];
            let mut rho = &[][..];
            match case {
                0 => rho = &wrong_point,
                1 => record.witness.slots.push(0),
                2 => record.witness.masks[159] |= 1 << 8,
                3 => product.record_weights.clear(),
                4 => product.weights.clear(),
                5 => product.values.clear(),
                6 => product.address_point.push(Ext2::one()),
                7 => record.raw.clear(),
                8 => record.raw[0] = 2,
                _ => {
                    let tables = (rows.a(), rows.b());
                    let mut pair = PackedWitness::<P>::from_sampler_tables(&tables, 2)
                        .expect("two complete prepared rows");
                    pair.slots = record.witness.slots;
                    pair.masks = record.witness.masks;
                    record.witness = pair;
                }
            }
            let mut channel = prover_channel::<P>();
            assert!(matches!(
                prove_sampler(
                    &mut channel,
                    record.witness,
                    rho,
                    product,
                    &record.raw,
                    Ext2::zero(),
                    SamplerFault::None,
                ),
                Err(AkitaError::InvalidProof)
            ));
            assert!(channel.narg_string().is_empty(), "prover entry {case}");
        }
        let (_, bytes, claim) = Records::from_rows(&rows, 1..2).prove(&[], SamplerFault::None);
        let one_bit = [Ext2::one()];
        let excess = [Ext2::zero(); 16];
        for (records, rho) in [
            (0, &[][..]),
            (3, &one_bit),
            (crate::MAX_RECORDS * 2, &excess),
            (1, &one_bit),
        ] {
            let mut channel = verifier_channel::<P>(&bytes);
            assert!(matches!(
                verify_sampler_for::<P>(&mut channel, records, rho, claim),
                Err(AkitaError::InvalidProof)
            ));
            verify_sampler_for::<P>(&mut channel, 1, &[], claim)
                .expect("entry left the channel fresh");
            channel.check_eof().expect("all bytes consumed by retry");
        }
    }

    #[test]
    fn sampler_reproduces_frozen_proofs_and_outputs() {
        sampler_reproduces_frozen_proofs_and_outputs_for::<MlDsa65>();
        sampler_reproduces_frozen_proofs_and_outputs_for::<MlDsa87>();
    }

    fn sampler_reproduces_frozen_proofs_and_outputs_for<P: ParamSet>() {
        let (own, _) = peers::<P>();
        let rows = PreparedRowsFor::<P>::new();
        let recorded = own.samples.each_ref().map(|sample| {
            let n = sample.records;
            let rho = sample.rho();
            let record = Records::from_rows(&rows, 2 - n..2);
            let (sent, bytes, claim) = record.prove(&rho, SamplerFault::None);
            let digest = replay::output_digest(&sent);
            assert_round_trip::<P>(&sent, &bytes, n, &rho, claim);
            eprintln!(
                "SAMPLER_FIXTURE {:?} {n} {} {}",
                own.set,
                replay::hex(&bytes),
                replay::hex(&digest)
            );
            (bytes, digest, claim)
        });
        for (sample, (_, _, claim)) in own.samples.iter().zip(&recorded) {
            assert_eq!(*claim, ext_i64(sample.claim), "prepared claim");
        }
        for (sample, (bytes, digest, _)) in own.samples.iter().zip(recorded) {
            assert_eq!(replay::hex(&bytes), sample.proof, "frozen proof");
            assert_eq!(replay::hex(&digest), sample.output, "frozen output");
        }
    }

    #[test]
    fn sampler_refuses_proofs_with_only_the_second_event_changed() {
        sampler_refuses_proofs_with_only_the_second_event_changed_for::<MlDsa65>();
        sampler_refuses_proofs_with_only_the_second_event_changed_for::<MlDsa87>();
    }

    fn sampler_refuses_proofs_with_only_the_second_event_changed_for<P: ParamSet>() {
        use dovetail_mldsa::ParameterSet::MlDsa44;

        let (own, other) = peers::<P>();
        let rows = PreparedRowsFor::<P>::new();
        for sample in &own.samples {
            let n = sample.records;
            let rho = sample.rho();
            let honest = sample.bytes();
            let claim = ext_i64(sample.claim);
            let (output, _) = finish_replay::<P>(&honest, n, &rho, claim);
            let prefix = replay::read_wire::<P>(sample, &honest);
            for foreign in [other.set, MlDsa44] {
                let fault = SamplerFault::SecondEvent(foreign);
                let record = Records::from_rows(&rows, 2 - n..2);
                let (sent, bytes, wire_claim) = record.prove(&rho, fault);
                assert_eq!(wire_claim, claim);
                assert!(bytes.starts_with(prefix), "identical Stage 1c wire");
                assert_eq!(sent.r_a, output.r_a);
                assert_eq!(sent.r_t, output.r_t);
                let matched = replay::sign_point::<P>(sample, &bytes, foreign, COUNTER_BITS)
                    .expect("all six producer nonces under the producer's second event");
                assert_eq!(matched, sent.r_e);
                let (_, challenge_kind) = replay::last_context().expect("last sign challenge");
                let crossed = replay::sign_point::<P>(sample, &bytes, own.set, COUNTER_BITS);
                let expected = replay::last_context();
                let mut channel = verifier_channel::<P>(&bytes);
                let last = refused_context::<P>(&mut channel, n, &rho, claim, fault);
                match crossed {
                    Err(AkitaError::InvalidProof) => assert_eq!(last, expected, "{fault:?}"),
                    Err(error) => panic!("unexpected sign work error {error:?}"),
                    Ok(_) => {
                        let context = last.expect("past all six sign checks");
                        assert_after_sign_work::<P>(context, challenge_kind, &rho, fault);
                    }
                }
            }
        }
    }
}
