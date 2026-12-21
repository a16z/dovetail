use super::protocol::ProofProfile;
use super::{
    prepare_opening, receive_commitment, verify_opening, MAX_COMMITMENT_BYTES,
    ORDINARY_COMMITMENT_BYTES,
};
use crate::field::{Ext2, Fp, PcsPrime};
use crate::transcript::new_verifier_channel;
use akita_error::AkitaError;
use akita_params::binary_setup::BinaryFieldProfile;
use akita_params::GroupCommitPhaseParams;
use akita_serialization::{AkitaDeserialize, AkitaSerialize};
use akita_types::binary::{BinaryCommittedGroupManifest, BinaryIndexMap, BinarySourceDescriptor};
use akita_types::proof::commitment::CommittedGroupKind;
use akita_types::{Commitment, CommittedGroup, RingVec};
use jolt_field::Zero;

/// One row of the commitment-kind test: name, label, expected profile,
/// live cells, the ordinary group and the binary group of that profile.
type KindCase<'a> = (
    &'a str,
    &'a [u8],
    GroupCommitPhaseParams,
    usize,
    &'a CommittedGroup<PcsPrime>,
    &'a CommittedGroup<PcsPrime>,
);

#[allow(clippy::large_types_passed_by_value)]
fn ordinary_group(profile: GroupCommitPhaseParams) -> CommittedGroup<PcsPrime> {
    let coeffs = profile
        .outer_compression_plan()
        .expect("compression plan")
        .terminal_coefficients();
    let payload = Commitment::new(RingVec::from_coeffs(vec![Fp::zero(); coeffs]));
    CommittedGroup::new(profile, payload).expect("ordinary commitment")
}

fn binary_group_for_carrier(carrier: &GroupCommitPhaseParams) -> CommittedGroup<PcsPrime> {
    let index = BinaryIndexMap::new(128, 4, 4, 1).expect("minimal binary index map");
    let profiles =
        BinaryCommittedGroupManifest::profiles_for_field(&index, 1, 7, BinaryFieldProfile::P64)
            .expect("binary setup profiles");
    let descriptor =
        BinarySourceDescriptor::new(index, vec![[1_u8; 32]], profiles).expect("descriptor");
    let manifest = BinaryCommittedGroupManifest::with_field_profile(
        descriptor,
        7,
        carrier,
        BinaryFieldProfile::P64,
    )
    .expect("binary manifest for carrier");
    let payload_len = manifest
        .payload_coefficients()
        .expect("binary payload coefficients");
    let payload = Commitment::new(RingVec::from_coeffs(vec![Fp::zero(); payload_len]));
    CommittedGroup::new_binary(*carrier, payload, manifest).expect("binary committed group")
}

fn frame_payload(payload: &[u8]) -> Vec<u8> {
    let mut wire = Vec::with_capacity(4 + payload.len());
    wire.extend_from_slice(
        &u32::try_from(payload.len())
            .expect("payload length fits u32")
            .to_le_bytes(),
    );
    wire.extend_from_slice(payload);
    wire
}

#[test]
fn opening_refuses_another_commitment_profile_before_binding() {
    use crate::work::census::{observe, Event};
    use akita_params::{CommitmentSliceCount, OuterCommitMatrixParams};

    let profile = ProofProfile::load(256).expect("load profile");
    let g = profile.g_profile();
    let v = profile.v_profile();
    let live = |p: &GroupCommitPhaseParams| {
        p.blocks.live_ring_elements_per_claim * p.inner.matrix.ring_dimension()
    };

    // Split V's four blocks across two outer slices instead of four.
    // This changes neither live prefix, point length nor evaluation count.
    let mut other = v;
    other.outer_slice_count = CommitmentSliceCount::try_new(2).expect("two slices");
    let slices = other.derive_slice_geometry().expect("slice geometry");
    other.outer.matrix = OuterCommitMatrixParams::try_new_with_min_rank(
        v.outer.matrix.sis_table_key(),
        slices.physical_input_width(),
    )
    .expect("outer matrix for two slices");
    let g_commitment = ordinary_group(g);
    let v_commitment = ordinary_group(other);
    assert_ne!(v_commitment.profile(), &v);

    let setup = profile.verifier_setup_streaming().expect("verifier setup");
    let opening = prepare_opening(&profile, setup).expect("prepare opening");
    let (result, events) = observe(|| {
        let mut channel =
            new_verifier_channel(b"dovetail/test/opening-profile/v1", &[], &[]).expect("channel");
        let result = verify_opening(
            &profile,
            Ok(opening),
            &g_commitment,
            live(&g),
            vec![Ext2::zero(); g.group.num_vars()],
            Ext2::zero(),
            &v_commitment,
            live(&v),
            vec![Ext2::zero(); v.group.num_vars()],
            Ext2::zero(),
            &mut channel,
        );
        assert_eq!(channel.check_eof(), Err(AkitaError::InvalidProof));
        result
    });
    assert_eq!(result, Err(AkitaError::InvalidProof));
    // Only invalidate borrows the channel. A later refusal of the empty
    // proof would already have absorbed the public opening binding.
    assert_eq!(events, [Event::Native]);
}

#[test]
#[allow(clippy::too_many_lines)]
fn non_ordinary_commitment_kind_refused_at_receipt_and_opening() {
    for records in super::ROOT_POLICY_TEST_SIZES {
        let profile = ProofProfile::load(records).expect("load profile");
        let g_profile = profile.g_profile();
        let v_profile = profile.v_profile();
        let g_live =
            g_profile.blocks.live_ring_elements_per_claim * g_profile.inner.matrix.ring_dimension();
        let v_live =
            v_profile.blocks.live_ring_elements_per_claim * v_profile.inner.matrix.ring_dimension();

        let g_ord = ordinary_group(g_profile);
        let v_ord = ordinary_group(v_profile);

        let g_bin = binary_group_for_carrier(&g_profile);
        let v_bin = binary_group_for_carrier(&v_profile);

        // Profile equality alone does not distinguish binary from ordinary commitments.
        assert_eq!(g_bin.profile(), &g_profile);
        assert_eq!(v_bin.profile(), &v_profile);
        assert!(!matches!(g_bin.kind(), CommittedGroupKind::Ordinary));
        assert!(!matches!(v_bin.kind(), CommittedGroupKind::Ordinary));

        let cases: [KindCase<'_>; 2] = [
            ("G", b"commit-g", g_profile, g_live, &g_ord, &g_bin),
            ("V", b"commit-v", v_profile, v_live, &v_ord, &v_bin),
        ];

        for (name, label, expected_profile, live_cells, ord_comm, bin_comm) in cases {
            let expected_len = if expected_profile
                .inner
                .matrix
                .commit_modulus()
                .small_prime()
                .is_some()
            {
                MAX_COMMITMENT_BYTES
            } else {
                ORDINARY_COMMITMENT_BYTES
            };
            // Only G above 256 records has the four-byte prime.
            let small_prime_group = records != 256 && name == "G";
            assert_eq!(
                expected_len,
                if small_prime_group { 475 } else { 471 },
                "records={records} group={name}"
            );

            let mut ord_bytes = Vec::new();
            ord_comm
                .serialize_compressed(&mut ord_bytes)
                .expect("serialize ordinary");
            assert_eq!(ord_bytes.len(), expected_len);

            let mut bin_bytes = Vec::new();
            bin_comm
                .serialize_compressed(&mut bin_bytes)
                .expect("serialize binary");
            // Tag byte 255 leads every binary commitment encoding; minimal P64
            // encoding is 5 + 252 + (215 or 219) + 512 = 984 or 988 bytes.
            assert_eq!(bin_bytes[0], 255);
            assert_eq!(bin_bytes.len(), expected_len + 513);
            let mut check_slice = bin_bytes.as_slice();
            let decoded_bin =
                CommittedGroup::<PcsPrime>::deserialize_compressed(&mut check_slice, &())
                    .expect("binary commitment round-trips cleanly");
            assert_eq!(check_slice.len(), 0);
            assert_eq!(&decoded_bin, bin_comm);

            // Honest control: ordinary commitment is accepted.
            let ord_wire = frame_payload(&ord_bytes);
            let mut v_ok =
                new_verifier_channel(b"dovetail/test/commitment-kind/v1", &[], &ord_wire)
                    .expect("v_ok");
            let got = receive_commitment(&mut v_ok, label, &expected_profile, live_cells)
                .expect("honest ordinary commitment accepted");
            assert!(matches!(got.kind(), CommittedGroupKind::Ordinary));
            v_ok.check_eof().expect("honest control reaches EOF");

            // Length-fixed binary commitment: refused by the exact-length rule at
            // bytes 0..4 of the frame before reading the commitment payload.
            let bin_wire = frame_payload(&bin_bytes);
            let mut v_len =
                new_verifier_channel(b"dovetail/test/commitment-kind/v1", &[], &bin_wire)
                    .expect("v_len");
            assert_eq!(
                receive_commitment(&mut v_len, label, &expected_profile, live_cells),
                Err(AkitaError::InvalidSize {
                    expected: expected_len,
                    actual: bin_bytes.len(),
                }),
                "records={records} group={name}: binary commitment must be refused at length header"
            );
            assert!(v_len.check_eof().is_err());

            // Bypassing only the length guard lets `bin_wire` deserialize cleanly
            // with `field.is_empty()` and `commitment.profile() == expected_profile`,
            // pinning the explicit `CommittedGroupKind::Ordinary` check at receipt.
            let mut v_kind =
                new_verifier_channel(b"dovetail/test/commitment-kind/v1", &[], &bin_wire)
                    .expect("v_kind");
            let kind_res = {
                struct Reset(bool);
                impl Drop for Reset {
                    fn drop(&mut self) {
                        super::TEST_SKIP_COMMITMENT_LEN.with(|c| c.set(self.0));
                    }
                }
                let _guard = Reset(super::TEST_SKIP_COMMITMENT_LEN.with(|c| c.replace(true)));
                receive_commitment(&mut v_kind, label, &expected_profile, live_cells)
            };
            assert_eq!(
                kind_res,
                Err(AkitaError::InvalidProof),
                "records={records} group={name}: deserialized binary commitment with matching profile must fail the explicit Ordinary kind check"
            );
            assert!(v_kind.check_eof().is_err());

            // Exact-length commitment whose first payload byte (frame byte 4) is
            // rewritten to the binary kind tag 255: no valid binary encoding fits
            // in 471 or 475 bytes, so deserialize_compressed refuses with InvalidProof.
            let mut tag_bytes = ord_bytes;
            tag_bytes[0] = 255;
            let tag_wire = frame_payload(&tag_bytes);
            let mut v_tag =
                new_verifier_channel(b"dovetail/test/commitment-kind/v1", &[], &tag_wire)
                    .expect("v_tag");
            assert_eq!(
                receive_commitment(&mut v_tag, label, &expected_profile, live_cells),
                Err(AkitaError::InvalidProof),
                "records={records} group={name}: binary tag byte at exact ordinary length must be refused"
            );
            assert!(v_tag.check_eof().is_err());
        }

        // Direct opening boundary: a binary commitment whose carrier matches the
        // expected profile must be refused by verify_opening with InvalidProof
        // before absorbing OPENING_BIND_LABEL or entering batched_verify_embedded
        // (which would otherwise fail later with InvalidInput).
        let setup = profile
            .verifier_setup_streaming()
            .expect("streaming verifier setup");
        let g_point = vec![Ext2::zero(); g_profile.group.num_vars()];
        let v_point = vec![Ext2::zero(); v_profile.group.num_vars()];

        for (name, g_arg, v_arg) in [("G", &g_bin, &v_ord), ("V", &g_ord, &v_bin)] {
            let mut v_open =
                new_verifier_channel(b"dovetail/test/opening-kind/v1", &[], &[]).expect("v_open");
            let result = verify_opening(
                &profile,
                prepare_opening(&profile, setup.clone()),
                g_arg,
                g_live,
                g_point.clone(),
                Ext2::zero(),
                v_arg,
                v_live,
                v_point.clone(),
                Ext2::zero(),
                &mut v_open,
            );
            assert_eq!(
                result,
                Err(AkitaError::InvalidProof),
                "records={records} group={name}: verify_opening must refuse non-ordinary commitment with InvalidProof"
            );
            assert!(v_open.check_eof().is_err());
        }
    }
}
