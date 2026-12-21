use super::{hash_stage, NoHooks};
use crate::protocol::{hash_stage::HashProver, native_sumcheck::prove_native_sumcheck_for};
use akita_error::AkitaError;
use dovetail_proof::transcript::ProverSession;
use dovetail_prover::{
    arithmetic::ArithmeticWitness,
    native::NativeHooks,
    opening::OpeningSet,
    pipeline::{StageHooks, StageObserver},
};

impl StageObserver for NoHooks {
    type Session = hash_stage::BoundSession;
    type Diagnostics = crate::protocol::native_sumcheck::RoundDiagnostics;

    fn event(name: &'static str) {
        crate::protocol::prover::event(name);
    }

    fn prove_native<P: dovetail_types::ParamSet, const K: usize, const C: usize>(
        channel: &mut ProverSession,
        packed_keys: Vec<u8>,
        record_keys: &[usize],
        witness: &ArithmeticWitness<'_>,
        hooks: impl NativeHooks,
    ) -> Result<dovetail_protocol::native::NativeRoundOutput<Self::Diagnostics>, AkitaError> {
        prove_native_sumcheck_for::<P, K, C>(channel, packed_keys, record_keys, *witness, hooks)
    }
}

mod instrumented;
pub(super) use instrumented::TestHooks;

#[test]
fn default_send_clear_uses_stage_marker() {
    use super::{Ext6, DEGREE};
    use crate::params::{MlDsa44, MlDsa65, MlDsa87};
    use dovetail_proof::transcript::{new_prover_channel, FieldChannel};

    fn check<P: HashProver + OpeningSet>() -> [u8; 32] {
        let channel = || new_prover_channel(b"test/send-clear", &[]).unwrap();
        let mut actual = channel();
        let mut expected = channel();
        let mut selected = channel();
        let clear = <NoHooks as StageHooks<P>>::send_clear(
            &NoHooks,
            &mut actual,
            &[0; DEGREE],
            Ext6::ZERO,
            16,
        )
        .unwrap();
        crate::protocol::native_sumcheck::send_clear_for::<P>(clear, &mut expected).unwrap();
        crate::protocol::native_sumcheck::send_canonical(clear, &mut selected).unwrap();

        let challenge = expected.challenge_bytes::<32>().unwrap();
        assert_eq!(challenge, actual.challenge_bytes::<32>().unwrap());
        // The compatibility sender must agree only for its own package.
        assert_eq!(
            challenge == selected.challenge_bytes::<32>().unwrap(),
            crate::parameter_set_byte(P::SET) == crate::commitment::protocol::MANIFEST_SET_TAG
        );
        challenge
    }

    let a = check::<MlDsa44>();
    let b = check::<MlDsa65>();
    let c = check::<MlDsa87>();
    assert_ne!(a, b);
    assert_ne!(a, c);
    assert_ne!(b, c);
}
