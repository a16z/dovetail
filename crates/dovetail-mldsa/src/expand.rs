//! Seed expansion: `ExpandA`, `ExpandS`, `ExpandMask` (FIPS 204
//! Algorithms 32-34), plus the challenge derivation.

use crate::bounded::{MatrixUsage, MAX_MATRIX_ENTRIES};
use crate::hash::H256;
use crate::params::{Params, RING_DEGREE};
use crate::poly::{Coefficients, Poly};
#[cfg(any(test, feature = "signing", feature = "test-utils"))]
use crate::polyvec::{Matrix, PolyVec};
use dovetail_keccak::{
    Array, Backend, BackendClosure, ParState1600, State1600, SHAKE128_RATE_BYTES, SHAKE_SUFFIX,
};

const MATRIX_SEED_BYTES: usize = 34;

/// Words of the sponge state that hold one rate block.
const RATE_WORDS: usize = SHAKE128_RATE_BYTES / 8;

/// Candidates of one rate block, three bytes each.
const BLOCK_CANDIDATES: usize = SHAKE128_RATE_BYTES / 3;

// Three words hold eight candidates, and a block is a whole number of both.
const _: () = assert!(RATE_WORDS.is_multiple_of(3) && BLOCK_CANDIDATES == 8 * (RATE_WORDS / 3));

/// `ExpandA(rho)`: the `k x l` matrix in the NTT domain.
/// `A_hat[r][s] = RejNTTPoly(rho || byte(s) || byte(r))`.
#[cfg(any(test, feature = "signing", feature = "test-utils"))]
#[must_use]
pub fn expand_a(params: &Params, rho: &[u8; 32]) -> Matrix {
    let mut matrix = zero_matrix(params);
    expand_matrix(
        params,
        rho,
        &mut entries_of(core::slice::from_mut(&mut matrix)),
    );
    matrix
}

#[cfg(any(test, feature = "signing", feature = "test-utils"))]
fn zero_matrix(params: &Params) -> Matrix {
    Matrix {
        rows: (0..params.k).map(|_| PolyVec::zero(params.l)).collect(),
    }
}

/// The coefficients of every entry of every matrix, matrix by matrix and in
/// row-major order within a matrix: the order of the streams of
/// [`ExpandMatrices`].
#[cfg(any(test, feature = "signing", feature = "test-utils"))]
fn entries_of(matrices: &mut [Matrix]) -> Vec<&mut Coefficients> {
    matrices
        .iter_mut()
        .flat_map(|matrix| &mut matrix.rows)
        .flat_map(|row| &mut row.v)
        .map(|poly| &mut poly.c)
        .collect()
}

/// `ExpandA(rho)` into `entries`, the coefficients of the `k * l` entries of
/// the matrix in row-major order. Every coefficient is written.
pub(crate) fn expand_matrix(params: &Params, rho: &[u8; 32], entries: &mut [&mut Coefficients]) {
    let cells = params.k * params.l;
    let mut blocks = [0; MAX_MATRIX_ENTRIES];
    dovetail_keccak::with_backend(ExpandMatrices {
        seeds: core::slice::from_ref(rho),
        cells,
        cols: params.l,
        entries,
        blocks: &mut blocks[..cells],
    });
}

/// `expand_matrix` on the kernel `B`, with the blocks that every entry
/// consumed, or the refusal of the block policy of [`MatrixUsage`]: the
/// result of [`expand_matrices_with_usage_on`] for this seed alone. Every
/// coefficient is written, for a refused seed as well. Nothing is allocated.
pub fn expand_matrix_with_usage_on<B: Backend>(
    params: &Params,
    rho: &[u8; 32],
    entries: &mut [&mut Coefficients],
) -> crate::Result<MatrixUsage> {
    let cells = params.k * params.l;
    let mut blocks = [0; MAX_MATRIX_ENTRIES];
    ExpandMatrices {
        seeds: core::slice::from_ref(rho),
        cells,
        cols: params.l,
        entries,
        blocks: &mut blocks[..cells],
    }
    .call_once::<B>();
    MatrixUsage::new(blocks[..cells].iter().copied())
}

/// `ExpandA` of every seed into `entries`, with the blocks that every entry
/// consumed: one result per seed, in the order of the seeds. `entries` holds
/// the coefficients of the `k * l` entries of every seed's matrix, seed by
/// seed and in row-major order within a seed, and every coefficient is
/// written. A seed is refused by the block policy of [`MatrixUsage`] for its
/// own counts alone, so a refused seed changes nothing in the result of
/// another.
pub fn expand_matrices_with_usage(
    params: &Params,
    seeds: &[[u8; 32]],
    entries: &mut [&mut Coefficients],
) -> Vec<crate::Result<MatrixUsage>> {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(token) = dovetail_keccak::Sha3Token::detect() {
        let cells = params.k * params.l;
        if cells.is_multiple_of(2) {
            return expand_matrices_with_usage_sha3_inreg(token, params, seeds, entries);
        }
    }

    struct ExpandWithUsage<'a, 'e> {
        params: &'a Params,
        seeds: &'a [[u8; 32]],
        entries: &'a mut [&'e mut Coefficients],
        result: &'a mut Vec<crate::Result<MatrixUsage>>,
    }

    impl BackendClosure for ExpandWithUsage<'_, '_> {
        fn call_once<B: Backend>(self) {
            *self.result =
                expand_matrices_with_usage_on::<B>(self.params, self.seeds, self.entries);
        }
    }

    let mut result = Vec::new();
    dovetail_keccak::with_backend(ExpandWithUsage {
        params,
        seeds,
        entries,
        result: &mut result,
    });
    result
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn expand_matrices_with_usage_sha3_inreg(
    token: dovetail_keccak::Sha3Token,
    params: &Params,
    seeds: &[[u8; 32]],
    entries: &mut [&mut Coefficients],
) -> Vec<crate::Result<MatrixUsage>> {
    use crate::bounded::MATRIX_BLOCKS_PER_ENTRY;
    use dovetail_keccak::{InterleavedStatePair, SHAKE_SUFFIX};

    // Each 168-byte SHAKE128 block holds at most 56 3-byte candidates (4 * 56 = 224 < 256),
    // so every ML-DSA matrix polynomial requires at least 5 blocks.
    debug_assert_eq!(MATRIX_BLOCKS_PER_ENTRY, 5);
    let cells = params.k * params.l;
    let cols = params.l;
    assert_eq!(entries.len(), seeds.len() * cells);

    let mut results = Vec::with_capacity(seeds.len());
    let mut overflow = InterleavedStatePair([0_u64; 50]);
    let mut blocks = vec![0_usize; cells];
    let mut lane_bytes = [0_u8; 168];

    let consume_lane = |ov: &InterleavedStatePair,
                        lane: usize,
                        buf: &mut [u8; 168],
                        poly: &mut Coefficients,
                        mut filled: usize|
     -> usize {
        for w in 0..21 {
            buf[8 * w..8 * w + 8].copy_from_slice(&ov.0[2 * w + lane].to_le_bytes());
        }
        let mut off = 0;
        while off < 168 && filled < RING_DEGREE {
            let cand = u32::from(buf[off])
                | (u32::from(buf[off + 1]) << 8)
                | ((u32::from(buf[off + 2]) & 0x7f) << 16);
            if cand < crate::params::Q {
                poly[filled] = cand as i32;
                filled += 1;
            }
            off += 3;
        }
        filled
    };

    for (seed, seed_entries) in seeds.iter().zip(entries.chunks_exact_mut(cells)) {
        let seed_words: [u64; 4] = core::array::from_fn(|i| {
            u64::from_le_bytes(seed[8 * i..8 * i + 8].try_into().expect("8-byte word"))
        });
        for (pair, pair_entries) in seed_entries.chunks_exact_mut(2).enumerate() {
            let [e0_slice, e1_slice] = pair_entries else {
                unreachable!()
            };
            let e0 = 2 * pair;
            let e1 = e0 + 1;
            let s0 = (e0 % cols) as u64
                | (((e0 / cols) as u64) << 8)
                | (u64::from(SHAKE_SUFFIX) << 16);
            let s1 = (e1 % cols) as u64
                | (((e1 / cols) as u64) << 8)
                | (u64::from(SHAKE_SUFFIX) << 16);
            let mut filled = token.expand_pair_5blocks_inreg(
                [&seed_words; 2],
                [s0, s1],
                e0_slice,
                e1_slice,
                &mut overflow,
            );
            let mut b0 = MATRIX_BLOCKS_PER_ENTRY;
            let mut b1 = MATRIX_BLOCKS_PER_ENTRY;
            while filled[0] < RING_DEGREE || filled[1] < RING_DEGREE {
                token.permute_pair_interleaved(&mut overflow);
                if filled[0] < RING_DEGREE {
                    b0 += 1;
                    filled[0] = consume_lane(&overflow, 0, &mut lane_bytes, e0_slice, filled[0]);
                }
                if filled[1] < RING_DEGREE {
                    b1 += 1;
                    filled[1] = consume_lane(&overflow, 1, &mut lane_bytes, e1_slice, filled[1]);
                }
            }
            blocks[e0] = b0;
            blocks[e1] = b1;
        }
        results.push(MatrixUsage::new(blocks.iter().copied()));
    }
    results
}

/// [`expand_matrices_with_usage`] with an explicit Keccak backend.
pub fn expand_matrices_with_usage_on<B: Backend>(
    params: &Params,
    seeds: &[[u8; 32]],
    entries: &mut [&mut Coefficients],
) -> Vec<crate::Result<MatrixUsage>> {
    let cells = params.k * params.l;
    let mut blocks = vec![0; seeds.len() * cells];
    ExpandMatrices {
        seeds,
        cells,
        cols: params.l,
        entries,
        blocks: &mut blocks,
    }
    .call_once::<B>();
    blocks
        .chunks_exact(cells)
        .map(|blocks| MatrixUsage::new(blocks.iter().copied()))
        .collect()
}

/// The matrices of several seeds, sampled through the lanes of one kernel.
///
/// The streams are numbered seed by seed and, within a seed, entry by entry
/// in row-major order: stream `n` is entry `n % cells` of seed `n / cells`,
/// with `cells` the entries of one matrix. `entries[n]` receives the
/// polynomial of stream `n`, every coefficient of it, and `blocks[n]` counts
/// the output blocks that stream `n` consumed.
struct ExpandMatrices<'a, 'e> {
    seeds: &'a [[u8; 32]],
    /// The entries of one matrix.
    cells: usize,
    cols: usize,
    entries: &'a mut [&'e mut Coefficients],
    blocks: &'a mut [usize],
}

/// The stream that a lane runs, and the coefficients that its polynomial
/// holds so far.
struct Stream {
    number: usize,
    filled: usize,
}

impl BackendClosure for ExpandMatrices<'_, '_> {
    /// Every lane runs one stream at a time, from its absorbed state to the
    /// block that completes its polynomial, and then takes the next stream
    /// that no lane has started, of the same seed or of the next. A lane
    /// holds one stream's sponge state and nothing of another, so the blocks
    /// of a stream, their order and their count are those of that stream
    /// run alone, whatever its neighbours are. A lane idles only when no
    /// stream is left to start.
    fn call_once<B: Backend>(self) {
        let Self {
            seeds,
            cells,
            cols,
            entries,
            blocks,
        } = self;
        debug_assert_eq!(entries.len(), seeds.len() * cells);
        debug_assert_eq!(blocks.len(), seeds.len() * cells);
        let permutation = B::get_par_f1600();
        let mut states = ParState1600::<B>::default();
        let mut lanes = Array::<Option<Stream>, B::ParSize1600>::default();
        let mut next = 0;
        for (lane, state) in lanes.iter_mut().zip(states.iter_mut()) {
            *lane = start_stream(seeds, cells, cols, &mut next, state);
        }
        while lanes.iter().any(Option::is_some) {
            permutation(&mut states);
            for (lane, state) in lanes.iter_mut().zip(states.iter_mut()) {
                let Some(stream) = lane else { continue };
                blocks[stream.number] += 1;
                // The rate block is the state without its four capacity
                // words: the pattern gives an array, and its length is
                // checked against `RATE_WORDS` at the call.
                let [block @ .., _, _, _, _] = &*state;
                let entry = &mut *entries[stream.number];
                append_ntt_words(entry, &mut stream.filled, block);
                if stream.filled == RING_DEGREE {
                    *lane = start_stream(seeds, cells, cols, &mut next, state);
                }
            }
        }
    }
}

/// Give a lane the next stream that no lane has started: `state` becomes the
/// absorbed sponge state of that stream. `None`, with the state untouched,
/// when every stream has been started.
fn start_stream(
    seeds: &[[u8; 32]],
    cells: usize,
    cols: usize,
    next: &mut usize,
    state: &mut State1600,
) -> Option<Stream> {
    let number = *next;
    if number == seeds.len() * cells {
        return None;
    }
    *next += 1;
    let rho = &seeds[number / cells];
    let cell = number % cells;
    let (row, col) = (cell / cols, cell % cols);
    *state = State1600::default();
    for (word, bytes) in state.iter_mut().zip(rho.as_chunks::<8>().0) {
        *word = u64::from_le_bytes(*bytes);
    }
    // SHAKE128(rho || byte(col) || byte(row)): the 34-byte input and suffix
    // fit in one 168-byte rate block. Each lane is an independent ordinary
    // SHAKE stream, with unchanged framing.
    state[(MATRIX_SEED_BYTES - 2) / 8] = u64::from(col as u8)
        | (u64::from(row as u8) << 8)
        | (u64::from(SHAKE_SUFFIX) << (8 * (MATRIX_SEED_BYTES % 8)));
    state[SHAKE128_RATE_BYTES / 8 - 1] = 1 << 63;
    Some(Stream { number, filled: 0 })
}

/// Preserve per-stream rejection order, including arbitrarily many refills.
///
/// `words` holds one rate block as the sponge state does: byte `i` of the
/// block is byte `i % 8` of word `i / 8`, lowest first. Candidate `j` is the
/// bytes `3 j` to `3 j + 2`, so three words hold eight candidates at fixed
/// places. When a whole block fits, write directly into the polynomial.
/// A shorter tail needs a buffer because the block may contain more
/// accepted coefficients than the tail can hold.
fn append_ntt_words(poly: &mut Coefficients, filled: &mut usize, words: &[u64; RATE_WORDS]) {
    let tail = &mut poly[*filled..];
    if let Some(dst) = tail.first_chunk_mut::<BLOCK_CANDIDATES>() {
        *filled += write_ntt_block(dst, words);
    } else {
        let mut accepted = [0_i32; BLOCK_CANDIDATES];
        let take = write_ntt_block(&mut accepted, words).min(tail.len());
        tail[..take].copy_from_slice(&accepted[..take]);
        *filled += take;
    }
}

/// Write accepted candidates in stream order, leaving the rest of the
/// destination untouched even if the last candidate is rejected.
fn write_ntt_block(accepted: &mut [i32; BLOCK_CANDIDATES], words: &[u64; RATE_WORDS]) -> usize {
    const MASK: u64 = (1 << 23) - 1;
    let mut count = 0;
    // `RATE_WORDS` is a multiple of three, so the chunks are the whole block.
    for &[a, b, c] in words.as_chunks::<3>().0 {
        let candidates = [
            a,
            a >> 24,
            (a >> 48) | (b << 16),
            b >> 8,
            b >> 32,
            (b >> 56) | (c << 8),
            c >> 16,
            c >> 40,
        ]
        .map(|candidate| (candidate & MASK) as u32);
        // `count` is at most the number of candidates read before these
        // eight, so every write below stays inside the buffer.
        let passing: usize = candidates
            .iter()
            .map(|&value| usize::from(value < crate::params::Q))
            .sum();
        if passing == candidates.len() {
            accepted[count..count + passing].copy_from_slice(&candidates.map(|value| value as i32));
            count += passing;
        } else {
            for value in candidates {
                if value < crate::params::Q {
                    accepted[count] = value as i32;
                    count += 1;
                }
            }
        }
    }
    count
}

/// The walk over the bytes of one rate block, candidate by candidate: the
/// rule that `append_ntt_words` is compared with.
#[cfg(any(test, feature = "test-utils"))]
pub fn append_ntt_block(poly: &mut Poly, filled: &mut usize, block: &[u8; SHAKE128_RATE_BYTES]) {
    for bytes in block.as_chunks::<3>().0 {
        if *filled == crate::params::RING_DEGREE {
            break;
        }
        if let Some(value) = uniform_residue([bytes[0], bytes[1], bytes[2]]) {
            poly.c[*filled] = value as i32;
            *filled += 1;
        }
    }
}

/// The rejection rule of `RejNTTPoly` (FIPS 204, `CoeffFromThreeBytes`):
/// the candidate is `b0 + 2^8 b1 + 2^16 (b2 mod 128)`, an integer of 23 bits,
/// and it is accepted when it is below `q`. For uniform bytes an accepted
/// candidate is uniform in `[0, q)`.
#[inline]
#[must_use]
pub fn uniform_residue(bytes: [u8; 3]) -> Option<u32> {
    let value = u32::from_le_bytes([bytes[0], bytes[1], bytes[2] & 0x7f, 0]);
    (value < crate::params::Q).then_some(value)
}

/// `ExpandS(rho')`: secrets `s1` (length `l`) and `s2` (length `k`)
/// with coefficients in `[-eta, eta]`;
/// `s[r] = RejBoundedPoly(rho' || IntegerToBytes(r, 2))`.
#[cfg(feature = "signing")]
pub fn expand_s(params: &Params, rho_prime: &[u8; 64]) -> (PolyVec, PolyVec) {
    let sample = |r: usize| {
        let nonce = (r as u16).to_le_bytes();
        let mut xof = H256::new().absorb(rho_prime).absorb(&nonce).finalize();
        Poly::rej_eta(params.eta, &mut xof)
    };
    let s1 = PolyVec {
        v: (0..params.l).map(sample).collect(),
    };
    let s2 = PolyVec {
        v: (params.l..params.l + params.k).map(sample).collect(),
    };
    (s1, s2)
}

/// `ExpandMask(rho'', kappa)`: the masking vector `y` of length `l`
/// with coefficients in `[-gamma1 + 1, gamma1]`;
/// `y[r] = BitUnpack(SHAKE256(rho'' || IntegerToBytes(kappa + r, 2)))`.
#[cfg(feature = "signing")]
pub fn expand_mask(params: &Params, rho_pp: &[u8; 64], kappa: u16) -> crate::Result<PolyVec> {
    kappa
        .checked_add(params.l as u16 - 1)
        .ok_or(crate::Error::SigningExhausted)?;
    let bits = params.z_bits() as usize;
    let nbytes = 32 * bits;
    let mut buf = zeroize::Zeroizing::new(vec![0u8; nbytes]);
    let v = (0..params.l)
        .map(|r| {
            let nonce = (kappa + r as u16).to_le_bytes();
            let mut xof = H256::new().absorb(rho_pp).absorb(&nonce).finalize();
            xof.read(&mut buf);
            Poly::unpack_gamma1(params, &buf)
        })
        .collect();
    Ok(PolyVec { v })
}

/// `SampleInBall(c_tilde)`: the sparse challenge polynomial.
pub fn sample_in_ball(params: &Params, c_tilde: &[u8]) -> Poly {
    debug_assert_eq!(c_tilde.len(), params.c_tilde_bytes);
    let mut xof = H256::new().absorb(c_tilde).finalize();
    Poly::sample_in_ball(params.tau, &mut xof)
}

/// Append accepted coefficients from one SHAKE128 block. The caller supplies
/// the number of filled coefficients, at most the ring degree.
#[cfg(target_arch = "x86_64")]
pub fn append_rate(poly: &mut Coefficients, filled: &mut usize, words: &[u64; RATE_WORDS]) {
    append_ntt_words(poly, filled, words);
}

#[cfg(test)]
mod tests;
