use super::{AkitaError, ParamSet, ROUNDS_TARGET};
use dovetail_mldsa::bounded::KeyScratch;
use dovetail_mldsa_arith::quotient_native::{
    expand_packed_keys_batch, pack_transformed_key, packed_key_bytes,
};
use dovetail_tables::public::{RecordKey, RecordKeys};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

const PROVER_KEY_TILE: usize = 16;

/// The native rounds need the same packed transforms and key order whether
/// the record pass could keep the transforms or had to defer packing.
pub enum KeyTransforms<'a> {
    Packed { owners: Vec<usize>, bytes: Vec<u8> },
    Deferred(RecordKeys<'a>),
}

impl<'a> KeyTransforms<'a> {
    #[must_use]
    pub fn new(keys: RecordKeys<'a>, packed: Option<Vec<u8>>) -> Self {
        match packed {
            Some(bytes) => Self::Packed {
                owners: keys.into_record_indices(),
                bytes,
            },
            None => Self::Deferred(keys),
        }
    }

    pub fn into_packed_for<P: ParamSet>(self) -> Result<(Vec<usize>, Vec<u8>), AkitaError> {
        match self {
            Self::Packed { owners, bytes } => Ok((owners, bytes)),
            Self::Deferred(keys) => {
                let bytes = pack_keys::<P>(&keys.distinct_stored())?;
                Ok((keys.into_record_indices(), bytes))
            }
        }
    }
}

pub fn pack_keys<P: ParamSet>(distinct_keys: &[RecordKey<'_>]) -> Result<Vec<u8>, AkitaError> {
    let key_bytes = packed_key_bytes(P::SET);
    let _w =
        tracing::info_span!(target: ROUNDS_TARGET, "dovetail.stage4_module_congruence.expand_keys")
            .entered();
    let mut packed = vec![0_u8; distinct_keys.len() * key_bytes];
    let fill_tile = |scratch: &mut KeyScratch,
                     (key_tile, dst_tile): (&[RecordKey<'_>], &mut [u8])|
     -> Result<(), AkitaError> {
        if key_tile.iter().all(|k| matches!(k, RecordKey::Own(_))) {
            let mut pks = [&[][..]; PROVER_KEY_TILE];
            let n = key_tile.len();
            for (dst, key) in pks[..n].iter_mut().zip(key_tile) {
                let RecordKey::Own(bytes) = *key else {
                    unreachable!("checked all keys are RecordKey::Own");
                };
                *dst = bytes;
            }
            expand_packed_keys_batch(P::SET, &pks[..n], dst_tile)
                .map_err(|_| AkitaError::InvalidProof)?;
        } else {
            for (key, dst_key) in key_tile.iter().zip(dst_tile.chunks_exact_mut(key_bytes)) {
                key.read_in(P::SET, scratch, |key| {
                    pack_transformed_key(key, dst_key);
                })
                .map_err(|_| AkitaError::InvalidProof)?;
            }
        }
        Ok(())
    };

    #[cfg(feature = "parallel")]
    distinct_keys
        .par_chunks(PROVER_KEY_TILE)
        .zip(packed.par_chunks_mut(PROVER_KEY_TILE * key_bytes))
        .try_for_each_init(|| KeyScratch::new(P::SET), fill_tile)?;
    #[cfg(not(feature = "parallel"))]
    {
        let mut scratch = KeyScratch::new(P::SET);
        for pair in distinct_keys
            .chunks(PROVER_KEY_TILE)
            .zip(packed.chunks_mut(PROVER_KEY_TILE * key_bytes))
        {
            fill_tile(&mut scratch, pair)?;
        }
    }
    Ok(packed)
}
