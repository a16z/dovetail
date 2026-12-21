use super::{
    digest_domain, header_bytes_for, ParamSet, RECORD_LENGTH_PREFIX_BYTES, STATEMENT_MAGIC,
};
use dovetail_keccak::{parallel_hash256_chaining_values, parallel_hash256_root};
#[cfg(feature = "parallel-verifier")]
use rayon::prelude::*;

const BLOCK_BYTES: usize = 8192;
const BATCH_BLOCKS: usize = 8;
const BATCH_BYTES: usize = BATCH_BLOCKS * BLOCK_BYTES;

/// Compute the statement digest from already validated rows in record order.
/// The caller must compute each FIPS 204 `tr` internally from the corresponding
/// public key. Both slices must cover the same rows, including repeated records.
#[doc(hidden)]
#[must_use]
pub fn digest_from_key_hashes<P: ParamSet>(
    key_hashes: &[[u8; 64]],
    messages: &[&[u8]],
) -> [u8; 32] {
    assert_eq!(key_hashes.len(), messages.len());
    let header = header_bytes_for(STATEMENT_MAGIC, P::SET, messages.len());
    let customization = digest_domain(P::SET);

    // Locate the first row and byte offset of each batch without copying messages.
    // A long message can span several batches, all starting in the same row.
    let mut starts = vec![(0, 0)];
    let mut length = header.len();
    for (row, message) in messages.iter().enumerate() {
        let end = length + key_hashes[row].len() + RECORD_LENGTH_PREFIX_BYTES + message.len();
        while starts.len() * BATCH_BYTES < end {
            starts.push((row, starts.len() * BATCH_BYTES - length));
        }
        length = end;
    }

    let scratch = || Vec::with_capacity(length.min(BATCH_BYTES));
    let hash_batch = |bytes: &mut Vec<u8>, (first, mut skip): (usize, usize)| {
        bytes.clear();
        if (first, skip) == (0, 0) {
            bytes.extend_from_slice(&header);
        }
        for (key, &message) in key_hashes[first..].iter().zip(&messages[first..]) {
            let len = u32::try_from(message.len())
                .expect("admitted message fits u32")
                .to_le_bytes();
            for part in [key.as_slice(), len.as_slice(), message] {
                let offset = skip.min(part.len());
                skip -= offset;
                let take = (part.len() - offset).min(BATCH_BYTES - bytes.len());
                bytes.extend_from_slice(&part[offset..offset + take]);
            }
            if bytes.len() == BATCH_BYTES {
                break;
            }
        }
        let mut chunks = bytes.chunks(BLOCK_BYTES);
        let count = chunks.len();
        let blocks: [&[u8]; BATCH_BLOCKS] =
            std::array::from_fn(|_| chunks.next().unwrap_or_default());
        parallel_hash256_chaining_values(&blocks[..count])
    };
    #[cfg(feature = "parallel-verifier")]
    if starts.len() > 1 && rayon::current_num_threads() > 1 {
        let values: Vec<_> = starts
            .into_par_iter()
            .map_init(scratch, hash_batch)
            .flatten_iter()
            .collect();
        return parallel_hash256_root(&values, BLOCK_BYTES, customization);
    }
    let mut bytes = scratch();
    let mut values = Vec::with_capacity(length.div_ceil(BLOCK_BYTES));
    for batch in starts {
        values.extend(hash_batch(&mut bytes, batch));
    }
    parallel_hash256_root(&values, BLOCK_BYTES, customization)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MlDsa44, MlDsa65, MlDsa87};

    #[test]
    fn ordered_rows_match_contiguous_bytes_across_block_boundaries() {
        fn check<P: ParamSet>(set: u8, customization: &[u8]) {
            let keys: Vec<_> = (0..=255u8).map(|i| [i; 64]).collect();
            let long: Vec<_> = (0..=255u8).cycle().take(150_000).collect();
            let compare = |messages: &[&[u8]]| {
                let mut bytes = b"DOVETAIL-PUBLIC\0\x01\0\x01\0".to_vec();
                bytes.extend([set, 0, 0, 0]);
                bytes.extend(256u32.to_le_bytes());
                for (key, message) in keys.iter().zip(messages) {
                    bytes.extend(key);
                    bytes.extend(u32::try_from(message.len()).unwrap().to_le_bytes());
                    bytes.extend_from_slice(message);
                }
                let blocks: Vec<_> = bytes.chunks(8192).collect();
                let expected = parallel_hash256_root(
                    &parallel_hash256_chaining_values(&blocks),
                    8192,
                    customization,
                );
                assert_eq!(digest_from_key_hashes::<P>(&keys, messages), expected);
            };

            // The 28-byte header and 256 rows of 64-byte hashes and
            // four-byte lengths leave exactly this much room in one batch.
            let mut messages: Vec<&[u8]> = vec![&[]; keys.len()];
            messages[0] = &long[..65_536 - 28 - 256 * 68];
            compare(&messages);

            // The next batch starts at the first byte of the second key.
            messages[0] = &long[..65_536 - 28 - 68];
            compare(&messages);

            // Split the second length prefix across batches, then span two
            // more batch boundaries inside the second message.
            messages[0] = &long[..65_536 - 28 - 68 - 66];
            messages[1] = &long;
            messages[255] = b"last";
            compare(&messages);
        }
        check::<MlDsa44>(44, b"dovetail/mldsa44/statement-parallel-hash/v1");
        check::<MlDsa65>(65, b"dovetail/mldsa65/statement-parallel-hash/v1");
        check::<MlDsa87>(87, b"dovetail/mldsa87/statement-parallel-hash/v1");
    }
}
