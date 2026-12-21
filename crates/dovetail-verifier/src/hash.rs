//! Replay the bound hash relation and verify the binary batch and parity bridge.

mod bridge;
pub use bridge::verify_hash_and_bridge_for;

use akita_error::AkitaError;
use dovetail_hash::mldsa44::Result as HashResult;
use dovetail_keccak_gkr::{Challenger, F as Gf128};
use dovetail_proof::{
    transcript::{
        bind_draw_list, challenge_binary, challenge_binary_prebound, exchange_bytes, invalidate,
        VerifierSession, WorkChannel, DRAW_KIND_BINARY,
    },
    work::WorkClass,
};
use dovetail_protocol::hash::{
    absorb_binary_claims, batch_site, permute_hash_point_to_table, ExtractedBinaryClaims,
    HashAdapter, SHARED_BIT_VARS,
};

const TRACE_TARGET: &str = "dovetail::protocol::hash_stage";

pub trait HashVerifier: HashAdapter {
    fn bind(records: usize, commitment: Vec<u8>) -> HashResult<(Self::Profile, Self::Owner)>;
    fn verify_hash(
        profile: &Self::Profile,
        owner: &Self::Owner,
        mus: &[[u8; 64]],
        proof: &Self::HashProof,
        ch: &mut dyn Challenger,
    ) -> HashResult<Self::Claims>;
}

macro_rules! impl_hash_verifier {
    ($set:ident, $module:ident) => {
        impl HashVerifier for dovetail_types::$set {
            fn bind(
                records: usize,
                commitment: Vec<u8>,
            ) -> HashResult<(Self::Profile, Self::Owner)> {
                let profile = Self::Profile::new(records)?;
                Ok((profile, Self::Owner::new(&profile, commitment)?))
            }

            fn verify_hash(
                profile: &Self::Profile,
                owner: &Self::Owner,
                mus: &[[u8; 64]],
                proof: &Self::HashProof,
                ch: &mut dyn Challenger,
            ) -> HashResult<Self::Claims> {
                dovetail_hash::$module::verify_in_bound_session(profile, owner, mus, proof, ch)
            }
        }
    };
}
impl_hash_verifier!(MlDsa44, mldsa44);
impl_hash_verifier!(MlDsa65, mldsa65);
impl_hash_verifier!(MlDsa87, mldsa87);

/// Preserve the session error and distinguish a failed work step from a false terminal equation.
#[derive(Debug)]
pub enum BatchError {
    Transcript(AkitaError),
    Work(AkitaError),
    Terminal,
}

impl From<AkitaError> for BatchError {
    fn from(error: AkitaError) -> Self {
        Self::Transcript(error)
    }
}

impl From<BatchError> for AkitaError {
    fn from(error: BatchError) -> Self {
        match error {
            BatchError::Transcript(err) | BatchError::Work(err) => err,
            BatchError::Terminal => Self::InvalidProof,
        }
    }
}

/// Keep the checked point dimensions paired with the profile that established them.
struct BinaryClaims<P: HashVerifier> {
    claims: ExtractedBinaryClaims,
    profile: P::Profile,
}

impl<P: HashVerifier> BinaryClaims<P> {
    fn extract(claims: &P::Claims, profile: P::Profile) -> Result<Self, AkitaError> {
        Ok(Self {
            claims: P::extract(claims, profile)?,
            profile,
        })
    }
}

/// The batch borrows the session so its rounds must use the channel that drew
/// the scalars. Its output still requires the parity bridge check.
#[must_use]
pub struct BinaryBatch<'a, 'proof, P: HashVerifier> {
    claims: BinaryClaims<P>,
    scalars: Vec<Gf128>,
    channel: &'a mut VerifierSession<'proof>,
    _span: tracing::span::EnteredSpan,
}

impl<'a, 'proof, P: HashVerifier> BinaryBatch<'a, 'proof, P> {
    /// Validate the ordered hash claims and bind all batching scalars.
    pub fn bind(
        channel: &'a mut VerifierSession<'proof>,
        claims: &P::Claims,
        profile: P::Profile,
    ) -> Result<Self, AkitaError> {
        let claims = BinaryClaims::<P>::extract(claims, profile)?;
        let span =
            tracing::info_span!(target: TRACE_TARGET, "dovetail.stage2_binary_batch").entered();
        let (shared, items) = &claims.claims;
        absorb_binary_claims(channel, shared, items)?;
        let mut scalars = Vec::with_capacity(items.len());
        for idx in 0..items.len() {
            scalars.push(challenge_binary(channel, batch_site(0, idx as u32))?);
        }
        Ok(Self {
            claims,
            scalars,
            channel,
            _span: span,
        })
    }

    /// Replay the word and record rounds and check the terminal equation.
    pub fn verify(self) -> Result<(Vec<Gf128>, Gf128), BatchError> {
        let Self {
            claims,
            scalars,
            channel,
            _span,
        } = self;
        let BinaryClaims {
            claims: (shared, items),
            profile,
        } = claims;
        let log_records = P::log_records(profile);
        let total_vars = P::HASH_RECORD_VARIABLES + log_records;
        let mut running = Gf128::ZERO;
        for (&s, (_, val)) in scalars.iter().zip(&items) {
            running += s * *val;
        }

        let rounds = total_vars - SHARED_BIT_VARS;
        let mut r_batch = Vec::with_capacity(rounds);
        for round in 0..rounds {
            let mut msg = [0_u8; 32];
            exchange_bytes(channel, &mut msg)?;
            let c0 = Gf128::from_le_bytes(msg[..16].try_into().expect("16 bytes"));
            let c2 = Gf128::from_le_bytes(msg[16..].try_into().expect("16 bytes"));
            let site = batch_site(1, round as u32);
            bind_draw_list(channel, [(site, DRAW_KIND_BINARY)])?;
            channel
                .work(WorkClass::HashBatchRound.bits())
                .map_err(BatchError::Work)?;
            let r = challenge_binary_prebound(channel, site)?;
            let c1 = running + c2;
            running = c0 + r * (c1 + r * c2);
            r_batch.push(r);
        }

        let mut vh_bytes = [0_u8; 16];
        exchange_bytes(channel, &mut vh_bytes)?;
        let v_h = Gf128::from_le_bytes(vh_bytes);

        let mut w_at_r = Gf128::ZERO;
        for (&s, (pt, _)) in scalars.iter().zip(&items) {
            w_at_r += s * eq_eval_gf128(pt, &r_batch);
        }
        if v_h * w_at_r != running {
            invalidate(channel);
            return Err(BatchError::Terminal);
        }

        let mut r_hash = Vec::with_capacity(total_vars);
        r_hash.extend_from_slice(&shared);
        r_hash.extend_from_slice(&r_batch);
        let r_h_table = permute_hash_point_to_table::<P>(&r_hash, log_records);

        Ok((r_h_table, v_h))
    }
}

fn eq_eval_gf128(a: &[Gf128], b: &[Gf128]) -> Gf128 {
    debug_assert_eq!(a.len(), b.len());
    let mut prod = Gf128::ONE;
    for (&x, &y) in a.iter().zip(b) {
        // In char 2: (1 + x)(1 + y) + xy = 1 + x + y
        prod *= Gf128::ONE + x + y;
    }
    prod
}
