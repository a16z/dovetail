//! Incremental SHAKE wrappers.
//!
//! Thin adapters over the runtime-dispatched `shake` crate giving multi-part absorb and
//! streaming squeeze, which is what every FIPS 204 use site needs
//! (`H = SHAKE256`, `G = SHAKE128` in the standard's notation).

#[cfg(any(test, feature = "test-utils"))]
use shake::Shake128;
use shake::{ExtendableOutput, Shake256, Update, XofReader};

/// The pure-mode framing is shared by scalar and segmented batch hashing.
fn mu_parts<'a>(
    tr: &'a [u8; dovetail_keccak::SHAKE256_OUTPUT_64_BYTES],
    frame: &'a [u8; 2],
    ctx: &'a [u8],
    message: &'a [u8],
) -> [&'a [u8]; 4] {
    [tr, frame, ctx, message]
}

/// Pure-mode representative from a cached canonical public-key hash.
pub fn mu_from_tr(
    tr: &[u8; dovetail_keccak::SHAKE256_OUTPUT_64_BYTES],
    message: &[u8],
    ctx: &[u8],
) -> crate::error::Result<[u8; dovetail_keccak::SHAKE256_OUTPUT_64_BYTES]> {
    let frame = crate::scheme::pure_prefix(ctx)?;
    Ok(H256::digest(&mu_parts(tr, &frame, ctx, message)))
}

pub(crate) fn challenge_hash(
    params: &crate::Params,
    mu: &[u8; dovetail_keccak::SHAKE256_OUTPUT_64_BYTES],
    w1_bytes: &[u8],
) -> Vec<u8> {
    let mut output = vec![0; params.c_tilde_bytes()];
    H256::new()
        .absorb_parts(&[mu, w1_bytes])
        .finalize()
        .read(&mut output);
    output
}

/// SIMD representatives from `(tr, message, context)` tuples. Validate the
/// entire batch before writing, including across parallel chunk boundaries.
///
/// The context of every input is checked once, here, when its frame is made;
/// the chunks receive the frames and check nothing.
pub fn message_representatives_into(
    inputs: &[(
        &[u8; dovetail_keccak::SHAKE256_OUTPUT_64_BYTES],
        &[u8],
        &[u8],
    )],
    output: &mut [[u8; dovetail_keccak::SHAKE256_OUTPUT_64_BYTES]],
) -> crate::error::Result<()> {
    if inputs.len() != output.len() {
        return Err(crate::Error::InvalidLength {
            what: "message representatives",
            expected: inputs.len(),
            got: output.len(),
        });
    }
    // The only context check of the batch path. It ends before the first
    // row of `output` is written, with or without chunks.
    let frames = inputs
        .iter()
        .map(|(_, _, ctx)| crate::scheme::pure_prefix(ctx))
        .collect::<crate::error::Result<Vec<_>>>()?;
    #[cfg(feature = "parallel-verifier")]
    {
        use rayon::prelude::*;
        let chunk_size = MU_BATCHES_PER_CHUNK * dovetail_keccak::backend_parallel_width();
        let workers = rayon::current_num_threads();
        // Require several chunks per worker to amortize scheduling. Smaller
        // batches still use SIMD, directly on the calling thread.
        if workers == 1
            || inputs.len()
                < chunk_size
                    .saturating_mul(workers)
                    .saturating_mul(MU_CHUNKS_PER_WORKER)
        {
            for ((input, chunk_frames), out) in inputs
                .chunks(chunk_size)
                .zip(frames.chunks(chunk_size))
                .zip(output.chunks_mut(chunk_size))
            {
                mu_batch_chunk(input, chunk_frames, out);
            }
        } else {
            inputs
                .par_chunks(chunk_size)
                .zip(frames.par_chunks(chunk_size))
                .zip(output.par_chunks_mut(chunk_size))
                .for_each(|((input, chunk_frames), out)| {
                    mu_batch_chunk(input, chunk_frames, out);
                });
        }
    }
    #[cfg(not(feature = "parallel-verifier"))]
    mu_batch_chunk(inputs, &frames, output);
    Ok(())
}

// Amortize Rayon scheduling over 64 SIMD batches while retaining many chunks
// at the maximum supported row count.
#[cfg(feature = "parallel-verifier")]
const MU_BATCHES_PER_CHUNK: usize = 64;

#[cfg(feature = "parallel-verifier")]
const MU_CHUNKS_PER_WORKER: usize = 8;

const EMPTY_CTX_FRAME: [u8; 2] = [0, 0];

/// Pure-mode SIMD representatives with empty context, reading `tr` directly
/// from `key_hashes` and each message via `message_at(index)` without
/// allocating an intermediate tuple or framing vector.
pub fn empty_context_representatives_into<'a, F>(
    key_hashes: &'a [[u8; dovetail_keccak::SHAKE256_OUTPUT_64_BYTES]],
    message_at: F,
    output: &mut [[u8; dovetail_keccak::SHAKE256_OUTPUT_64_BYTES]],
) -> crate::error::Result<()>
where
    F: Fn(usize) -> &'a [u8] + Sync,
{
    if key_hashes.len() != output.len() {
        return Err(crate::Error::InvalidLength {
            what: "message representatives",
            expected: key_hashes.len(),
            got: output.len(),
        });
    }
    #[cfg(feature = "parallel-verifier")]
    {
        use rayon::prelude::*;
        let chunk_size = MU_BATCHES_PER_CHUNK * dovetail_keccak::backend_parallel_width();
        let workers = rayon::current_num_threads();
        if workers == 1
            || key_hashes.len()
                < chunk_size
                    .saturating_mul(workers)
                    .saturating_mul(MU_CHUNKS_PER_WORKER)
        {
            mu_empty_ctx_chunk(key_hashes, 0, &message_at, output);
            return Ok(());
        }
        output
            .par_chunks_mut(chunk_size)
            .enumerate()
            .for_each(|(chunk_idx, out)| {
                let base = chunk_idx * chunk_size;
                mu_empty_ctx_chunk(&key_hashes[base..base + out.len()], base, &message_at, out);
            });
        Ok(())
    }
    #[cfg(not(feature = "parallel-verifier"))]
    {
        mu_empty_ctx_chunk(key_hashes, 0, &message_at, output);
        Ok(())
    }
}

fn mu_empty_ctx_chunk<'a, F>(
    key_hashes: &'a [[u8; dovetail_keccak::SHAKE256_OUTPUT_64_BYTES]],
    base: usize,
    message_at: &F,
    output: &mut [[u8; dovetail_keccak::SHAKE256_OUTPUT_64_BYTES]],
) where
    F: Fn(usize) -> &'a [u8],
{
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(token) = dovetail_keccak::Sha3Token::detect_unpinned() {
        mu_empty_ctx_chunk_paired_sha3(token, key_hashes, base, message_at, output);
        return;
    }
    mu_empty_ctx_chunk_portable(key_hashes, base, message_at, output);
}

fn mu_empty_ctx_chunk_portable<'a, F>(
    key_hashes: &'a [[u8; dovetail_keccak::SHAKE256_OUTPUT_64_BYTES]],
    base: usize,
    message_at: &F,
    output: &mut [[u8; dovetail_keccak::SHAKE256_OUTPUT_64_BYTES]],
) where
    F: Fn(usize) -> &'a [u8],
{
    dovetail_keccak::shake256_streams(
        key_hashes.len(),
        |i| {
            [
                &key_hashes[i][..],
                &EMPTY_CTX_FRAME[..],
                message_at(base + i),
            ]
        },
        |i, _, words| {
            for (chunk, word) in output[i]
                .as_chunks_mut::<{ size_of::<u64>() }>()
                .0
                .iter_mut()
                .zip(words)
            {
                chunk.copy_from_slice(&word.to_le_bytes());
            }
            false
        },
    );
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline]
fn build_empty_ctx_one_block(
    tr: &[u8; dovetail_keccak::SHAKE256_OUTPUT_64_BYTES],
    msg: &[u8],
) -> [u8; dovetail_keccak::SHAKE256_RATE_BYTES] {
    use dovetail_keccak::{SHAKE256_OUTPUT_64_BYTES, SHAKE256_RATE_BYTES, SHAKE_SUFFIX};
    const PREFIX: usize = SHAKE256_OUTPUT_64_BYTES + EMPTY_CTX_FRAME.len();
    debug_assert!(PREFIX + msg.len() < SHAKE256_RATE_BYTES);
    let mut block = [0_u8; SHAKE256_RATE_BYTES];
    block[..SHAKE256_OUTPUT_64_BYTES].copy_from_slice(tr);
    // EMPTY_CTX_FRAME is [0, 0], already zeroed in `block[64..66]`.
    block[PREFIX..PREFIX + msg.len()].copy_from_slice(msg);
    block[PREFIX + msg.len()] = SHAKE_SUFFIX;
    block[SHAKE256_RATE_BYTES - 1] |= 0x80;
    block
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline]
fn build_empty_ctx_two_blocks(
    tr: &[u8; dovetail_keccak::SHAKE256_OUTPUT_64_BYTES],
    msg: &[u8],
) -> (
    [u8; dovetail_keccak::SHAKE256_RATE_BYTES],
    [u8; dovetail_keccak::SHAKE256_RATE_BYTES],
) {
    use dovetail_keccak::{SHAKE256_OUTPUT_64_BYTES, SHAKE256_RATE_BYTES, SHAKE_SUFFIX};
    const PREFIX: usize = SHAKE256_OUTPUT_64_BYTES + EMPTY_CTX_FRAME.len();
    const FIRST_MSG: usize = SHAKE256_RATE_BYTES - PREFIX;
    debug_assert!(msg.len() >= FIRST_MSG && msg.len() < FIRST_MSG + SHAKE256_RATE_BYTES);
    let mut first = [0_u8; SHAKE256_RATE_BYTES];
    first[..SHAKE256_OUTPUT_64_BYTES].copy_from_slice(tr);
    first[PREFIX..].copy_from_slice(&msg[..FIRST_MSG]);
    let mut last = [0_u8; SHAKE256_RATE_BYTES];
    let tail = &msg[FIRST_MSG..];
    last[..tail.len()].copy_from_slice(tail);
    last[tail.len()] = SHAKE_SUFFIX;
    last[SHAKE256_RATE_BYTES - 1] |= 0x80;
    (first, last)
}

#[cfg(all(test, target_arch = "aarch64", target_endian = "little"))]
#[derive(Debug, PartialEq, Eq)]
enum MuCall {
    SameOne(usize, usize),
    SameTwo(usize, usize),
    RegroupedOne(usize, usize),
    RegroupedTwo(usize, usize),
    Portable(usize, usize),
    Held(usize, usize),
    OddOne(usize),
    OddTwo(usize),
    OddLong(usize),
}

#[cfg(all(test, target_arch = "aarch64", target_endian = "little"))]
thread_local! {
    static MU_CALLS: std::cell::RefCell<Option<Vec<MuCall>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(all(test, target_arch = "aarch64", target_endian = "little"))]
impl MuCall {
    fn record(self) {
        MU_CALLS.with_borrow_mut(|calls| {
            if let Some(trace) = calls {
                trace.push(self);
            }
        });
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline]
fn mu_empty_ctx_one_block_pair(
    token: dovetail_keccak::Sha3Token,
    key_hashes: &[[u8; dovetail_keccak::SHAKE256_OUTPUT_64_BYTES]],
    [(i, m0), (j, m1)]: [(usize, &[u8]); 2],
    output: &mut [[u8; dovetail_keccak::SHAKE256_OUTPUT_64_BYTES]],
) {
    let last0 = build_empty_ctx_one_block(&key_hashes[i], m0);
    let last1 = build_empty_ctx_one_block(&key_hashes[j], m1);
    let (left, right) = output.split_at_mut(j);
    #[cfg(test)]
    if i / 2 == j / 2 {
        MuCall::SameOne(i, j).record();
    } else {
        MuCall::RegroupedOne(i, j).record();
    }
    token.shake256_pair_blocks_64((&[], &[]), (&last0, &last1), &mut left[i], &mut right[0]);
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline]
fn mu_empty_ctx_two_block_pair(
    token: dovetail_keccak::Sha3Token,
    key_hashes: &[[u8; dovetail_keccak::SHAKE256_OUTPUT_64_BYTES]],
    [(i, m0), (j, m1)]: [(usize, &[u8]); 2],
    output: &mut [[u8; dovetail_keccak::SHAKE256_OUTPUT_64_BYTES]],
) {
    let (full0, last0) = build_empty_ctx_two_blocks(&key_hashes[i], m0);
    let (full1, last1) = build_empty_ctx_two_blocks(&key_hashes[j], m1);
    let (left, right) = output.split_at_mut(j);
    #[cfg(test)]
    if i / 2 == j / 2 {
        MuCall::SameTwo(i, j).record();
    } else {
        MuCall::RegroupedTwo(i, j).record();
    }
    token.shake256_pair_blocks_64(
        (&full0, &full1),
        (&last0, &last1),
        &mut left[i],
        &mut right[0],
    );
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn mu_empty_ctx_chunk_paired_sha3<'a, F>(
    token: dovetail_keccak::Sha3Token,
    key_hashes: &'a [[u8; dovetail_keccak::SHAKE256_OUTPUT_64_BYTES]],
    base: usize,
    message_at: &F,
    output: &mut [[u8; dovetail_keccak::SHAKE256_OUTPUT_64_BYTES]],
) where
    F: Fn(usize) -> &'a [u8],
{
    use dovetail_keccak::{SHAKE256_OUTPUT_64_BYTES, SHAKE256_RATE_BYTES};
    const PREFIX: usize = SHAKE256_OUTPUT_64_BYTES + EMPTY_CTX_FRAME.len();
    const ONE_BLOCK_MAX: usize = SHAKE256_RATE_BYTES - PREFIX - 1;
    const TWO_BLOCK_MAX: usize = 2 * SHAKE256_RATE_BYTES - PREFIX - 1;

    fn by_class([a, b]: [(usize, &[u8]); 2]) -> [(usize, &[u8]); 2] {
        if a.1.len() <= ONE_BLOCK_MAX {
            [a, b]
        } else {
            [b, a]
        }
    }

    // Keep adjacent pairs intact except for two mixed short pairs at a time.
    // Regrouping cuts their Hybrid cost from 6 + 6 state permutations to 2 + 4.
    // The held pair precedes both current indices, so each split has i < j.
    let mut held: Option<[(usize, &[u8]); 2]> = None;
    for p in 0..key_hashes.len() / 2 {
        let i = 2 * p;
        let j = i + 1;
        let m0 = message_at(base + i);
        let m1 = message_at(base + j);
        let pair = [(i, m0), (j, m1)];
        if m0.len() > TWO_BLOCK_MAX || m1.len() > TWO_BLOCK_MAX {
            #[cfg(test)]
            MuCall::Portable(i, j).record();
            mu_empty_ctx_chunk_portable(
                &key_hashes[i..=j],
                0,
                &|lane| [m0, m1][lane],
                &mut output[i..=j],
            );
        } else if m0.len() <= ONE_BLOCK_MAX && m1.len() <= ONE_BLOCK_MAX {
            mu_empty_ctx_one_block_pair(token, key_hashes, pair, output);
        } else if m0.len() > ONE_BLOCK_MAX && m1.len() > ONE_BLOCK_MAX {
            mu_empty_ctx_two_block_pair(token, key_hashes, pair, output);
        } else if let Some(prev) = held.take() {
            let [prev_one, prev_two] = by_class(prev);
            let [one, two] = by_class(pair);
            mu_empty_ctx_one_block_pair(token, key_hashes, [prev_one, one], output);
            mu_empty_ctx_two_block_pair(token, key_hashes, [prev_two, two], output);
        } else {
            held = Some(pair);
        }
    }

    if let Some([(i, m0), (j, m1)]) = held {
        #[cfg(test)]
        MuCall::Held(i, j).record();
        mu_empty_ctx_chunk_portable(
            &key_hashes[i..=j],
            0,
            &|lane| [m0, m1][lane],
            &mut output[i..=j],
        );
    }

    if !key_hashes.len().is_multiple_of(2) {
        let last_idx = key_hashes.len() - 1;
        let msg = message_at(base + last_idx);
        let mut scratch = [0_u8; SHAKE256_OUTPUT_64_BYTES];
        if msg.len() <= ONE_BLOCK_MAX {
            let last = build_empty_ctx_one_block(&key_hashes[last_idx], msg);
            #[cfg(test)]
            MuCall::OddOne(last_idx).record();
            token.shake256_pair_blocks_64(
                (&[], &[]),
                (&last, &last),
                &mut output[last_idx],
                &mut scratch,
            );
        } else if msg.len() <= TWO_BLOCK_MAX {
            let (full, last) = build_empty_ctx_two_blocks(&key_hashes[last_idx], msg);
            #[cfg(test)]
            MuCall::OddTwo(last_idx).record();
            token.shake256_pair_blocks_64(
                (&full, &full),
                (&last, &last),
                &mut output[last_idx],
                &mut scratch,
            );
        } else {
            #[cfg(test)]
            MuCall::OddLong(last_idx).record();
            mu_empty_ctx_chunk_portable(
                &key_hashes[last_idx..],
                0,
                &|_| msg,
                &mut output[last_idx..],
            );
        }
    }
}

/// One chunk of a batch. `frames[i]` is the frame of `inputs[i]`, made and
/// checked by the caller; `inputs`, `frames` and `output` have one length.
fn mu_batch_chunk(
    inputs: &[(
        &[u8; dovetail_keccak::SHAKE256_OUTPUT_64_BYTES],
        &[u8],
        &[u8],
    )],
    frames: &[[u8; 2]],
    output: &mut [[u8; dovetail_keccak::SHAKE256_OUTPUT_64_BYTES]],
) {
    // The segmented stream scheduler fills SIMD lanes, including odd batches,
    // without allocating concatenated tr/frame/context/message buffers.
    dovetail_keccak::shake256_streams(
        inputs.len(),
        |i| mu_parts(inputs[i].0, &frames[i], inputs[i].2, inputs[i].1),
        |i, _, words| {
            for (chunk, word) in output[i]
                .as_chunks_mut::<{ size_of::<u64>() }>()
                .0
                .iter_mut()
                .zip(words)
            {
                chunk.copy_from_slice(&word.to_le_bytes());
            }
            false
        },
    );
}

/// Streaming SHAKE256.
pub struct H256 {
    state: Shake256,
}

/// Squeeze side of [`H256`].
pub struct H256Reader {
    reader: <Shake256 as ExtendableOutput>::Reader,
}

impl H256 {
    pub fn new() -> Self {
        Self {
            state: Shake256::default(),
        }
    }

    pub fn absorb(mut self, data: &[u8]) -> Self {
        self.state.update(data);
        self
    }

    pub fn absorb_parts(mut self, parts: &[&[u8]]) -> Self {
        for p in parts {
            self.state.update(p);
        }
        self
    }

    pub fn finalize(self) -> H256Reader {
        H256Reader {
            reader: self.state.finalize_xof(),
        }
    }

    /// Finalize and squeeze exactly `N` bytes.
    #[cfg(any(feature = "signing", test))]
    pub fn squeeze<const N: usize>(self) -> [u8; N] {
        let mut out = [0u8; N];
        self.finalize().read(&mut out);
        out
    }

    /// One-shot convenience: absorb `parts`, squeeze `N` bytes.
    pub fn digest<const N: usize>(parts: &[&[u8]]) -> [u8; N] {
        let mut out = [0u8; N];
        Self::new().absorb_parts(parts).finalize().read(&mut out);
        out
    }
}

impl H256Reader {
    pub fn read(&mut self, out: &mut [u8]) {
        self.reader.read(out);
    }

    pub fn read_byte(&mut self) -> u8 {
        let mut b = [0u8; 1];
        self.reader.read(&mut b);
        b[0]
    }
}

/// Streaming SHAKE128 (used only by `ExpandA`).
#[cfg(any(test, feature = "test-utils"))]
pub struct G128 {
    state: Shake128,
}

/// Squeeze side of [`G128`].
#[cfg(any(test, feature = "test-utils"))]
pub struct G128Reader {
    reader: <Shake128 as ExtendableOutput>::Reader,
}

#[cfg(any(test, feature = "test-utils"))]
impl G128 {
    pub fn new() -> Self {
        Self {
            state: Shake128::default(),
        }
    }

    pub fn absorb(mut self, data: &[u8]) -> Self {
        self.state.update(data);
        self
    }

    pub fn finalize(self) -> G128Reader {
        G128Reader {
            reader: self.state.finalize_xof(),
        }
    }
}

#[cfg(any(test, feature = "test-utils"))]
impl G128Reader {
    pub fn read(&mut self, out: &mut [u8]) {
        self.reader.read(out);
    }
}

#[cfg(test)]
mod tests;
