use super::super::OwnedWitness as OwnedNativeWitness;
use super::prover::{
    fold_block_wide, pack_keys, run_native_rounds, send_ext6, y_cell_residue, BIND_TASK_RECORDS,
};
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
use super::prover::{init_backward_diffs, step_backward_diffs};
#[cfg(feature = "parallel-verifier")]
use super::verifier::VERIFIER_TASK_KEYS;
use super::verifier::{prepared_key_vectors, verify_native_terminal_with_slices};
use super::*;
use crate::params::{MlDsa44, MlDsa65, MlDsa87};
use dovetail_mldsa::bounded::KeyScratch;
use dovetail_mldsa::scheme::{keygen_internal, sign};
use dovetail_mldsa_arith::{
    extension::sub_residues,
    perkey::dot_poly_planes,
    quotient_bridge::transposed,
    quotient_native::{packed_key_bytes, slot_residues, PreparedLambda, PACKED_POLY_BYTES},
};
use dovetail_proof::transcript::{new_prover_channel, new_verifier_channel};
use dovetail_proof::{
    transcript::{bind_draw_list, ProverSession, WorkChannel, DRAW_KIND_BLOCK},
    work::WorkClass,
};
use dovetail_tables::profile::LaneProfile;
use dovetail_tables::public::{RecordKey, RecordKeys};
use dovetail_types::labels::native_terminal_label;

// Keep the square-set oracle independent of the engine marker.
use dovetail_mldsa::ParameterSet;
use dovetail_mldsa_arith::quotient_bridge::RESPONSE_LIMIT;
const PARAMETER_SET: ParameterSet = ParameterSet::MlDsa44;
const MODULE_K: usize = 4;
const CELLS_PER_RECORD: usize = MODULE_K * RING_DEGREE;
const CELL_VARIABLES: usize = 10;

#[path = "fold_tests.rs"]
mod fold_tests;
#[cfg(feature = "parallel-verifier")]
#[path = "key_pass_tests.rs"]
mod key_pass_tests;
#[path = "reference.rs"]
mod reference;
#[path = "reference_tests.rs"]
mod reference_tests;

const DOMAIN: &[u8] = b"test/native-sumcheck-wide";
const RECTANGULAR_OWNERS: [usize; 8] = [0, 1, 0, 2, 2, 1, 0, 1];

// Synthetic tests bypass the record writer and supply raw columns and keys.
fn prove_raw_native_sumcheck<P: ParamSet, const K: usize, const CELLS: usize>(
    channel: &mut ProverSession,
    records: usize,
    distinct_keys: &[RecordKey<'_>],
    record_keys: &[usize],
    witness: &NativeWitness<'_>,
    fault: NativeFault,
) -> Result<NativeRoundOutput, AkitaError> {
    if record_keys.len() != records
        || record_keys
            .iter()
            .any(|&owner| owner >= distinct_keys.len())
    {
        return Err(AkitaError::InvalidProof);
    }
    // The square oracle also supplies synthetic challenges with arbitrary weight.
    if P::K != P::L {
        witness.validate::<P>(records)?;
    }
    super::prove_native_sumcheck_for::<P, K, CELLS>(
        channel,
        pack_keys::<P>(distinct_keys)?,
        record_keys,
        witness,
        fault,
    )
}

impl NativeWitness<'_> {
    fn validate<P: ParamSet>(&self, records: usize) -> Result<(), AkitaError> {
        let cells = records * P::CELLS_PER_RECORD;
        self.validate_lengths(cells, records * RING_DEGREE)?;
        for row in self.z.chunks_exact(P::CELLS_PER_RECORD) {
            if row[..P::L * RING_DEGREE]
                .iter()
                .any(|&z| i64::from(z).abs() > P::Z_SHIFT)
            {
                return Err(AkitaError::InvalidProof);
            }
        }
        for c in self.challenge.as_chunks::<RING_DEGREE>().0 {
            if !c.iter().all(|v| (-1..=1).contains(v))
                || c.iter().filter(|&&v| v != 0).count() != P::TAU
            {
                return Err(AkitaError::InvalidProof);
            }
        }
        Ok(())
    }
}

fn signed_native_witness<'a, P: ParamSet, const G: i32>(
    record_keys: impl ExactSizeIterator<Item = (&'a [u8], &'a [u8])>,
) -> OwnedNativeWitness {
    use dovetail_mldsa::{bounded::BoundedVerifyingKey, hint_tuple::hint_tuple_for};

    let set = P::SET;
    let cells = P::CELLS_PER_RECORD;
    const {
        assert!(G == P::GAMMA2_I32);
    }
    let records = record_keys.len();
    let main = records * cells;
    let mut witness = OwnedNativeWitness {
        z: vec![0; main],
        low: vec![0; main],
        sign: vec![0; main],
        step: vec![0; main],
        wrap: vec![0; main],
        high: vec![0; main],
        challenge: vec![0; records * RING_DEGREE],
    };
    for (rec, (pk, sk)) in record_keys.enumerate() {
        let msg = [u8::try_from(rec).expect("record index below eight")];
        let sig = sign(set, sk, &msg, b"", &[0; 32]).expect("sign selected set");
        let key = BoundedVerifyingKey::new(set, pk).expect("selected public key");
        let prepared = key.prepare(&msg, &sig).expect("valid selected signature");
        let verified = prepared.verified();
        let base = rec * cells;
        for col in 0..set.params().l() {
            let start = base + col * RING_DEGREE;
            witness.z[start..start + RING_DEGREE]
                .copy_from_slice(verified.z().polys()[col].coeffs());
        }
        for row in 0..set.params().k() {
            let start = base + row * RING_DEGREE;
            let words = verified.w_approx().polys()[row].coeffs();
            let hints = verified.hints().polys()[row].coeffs();
            for (j, (&word, &hint)) in words.iter().zip(hints).enumerate() {
                let t = hint_tuple_for::<G>(word, hint).expect("canonical commitment and hint");
                let cell = start + j;
                witness.low[cell] = t.low;
                witness.high[cell] = i8::try_from(t.high).expect("high in [0, 15]");
                witness.sign[cell] = i8::try_from(t.sign).expect("sign bit");
                witness.step[cell] = i8::try_from(t.step).expect("step in [-1, 1]");
                witness.wrap[cell] = i8::try_from(t.wrap).expect("wrap in [-1, 1]");
            }
        }
        let start = rec * RING_DEGREE;
        for (j, &c) in verified.challenge().coeffs().iter().enumerate() {
            witness.challenge[start + j] = i8::try_from(c).expect("challenge in [-1, 1]");
        }
    }
    witness
}

struct PreparedInput<'a> {
    record_keys: &'a [usize],
    witness: NativeWitness<'a>,
    draws: NativeDraws,
    r_top: Ext6,
    point: Vec<Ext6>,
    packed_keys: Vec<u8>,
    pair: [Ext6; 2],
}

fn run_prepared<P: ParamSet, const K: usize, const CELLS: usize>(
    input: PreparedInput<'_>,
) -> Result<NativeRoundOutput, AkitaError> {
    use dovetail_proof::transcript::new_prover_channel;

    let mut channel = new_prover_channel(b"test/native-prepared", &[]).expect("channel");
    run_native_rounds::<P, K, CELLS>(
        &mut channel,
        input.record_keys,
        &input.witness,
        input.draws,
        input.packed_keys,
        NativeFault::AllowUnsatisfied,
        Some((input.r_top, input.point.as_slice(), input.pair)),
    )
}

struct Lcg(u64);
impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 11
    }
    fn ext6(&mut self) -> Ext6 {
        Ext6::new(core::array::from_fn(|_| (self.next_u64() % Q64) as u32)).expect("below q")
    }
}
