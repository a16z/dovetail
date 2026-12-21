//! Runtime dispatch for parallel Keccak-f1600. `RustCrypto` supplies the scalar and
//! `ARMv8` SHA3 backends. AVX2 and AVX-512 process four and eight states per thread.
//! Unsafe code stays in x86-64 and `AArch64` modules behind safe batching interfaces.
#![deny(clippy::undocumented_unsafe_blocks)]
#![warn(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#![warn(clippy::many_single_char_names, clippy::missing_errors_doc)]
#![allow(clippy::similar_names)] // Parallel states use matching lane names.

use std::sync::OnceLock;

pub use hybrid_array::{typenum::Unsigned, Array};
pub use keccak::{Backend, BackendClosure, ParState1600, State1600};

pub mod trace;

/// SHAKE128's byte-oriented sponge rate.
pub const SHAKE128_RATE_BYTES: usize = 168;

/// SHAKE256's byte-oriented sponge rate.
pub const SHAKE256_RATE_BYTES: usize = 136;
/// Number of 64-bit words in a SHAKE256 rate block.
pub const RATE_WORDS: usize = SHAKE256_RATE_BYTES / 8;
/// Length of the protocol-neutral batched SHAKE256 output.
pub const SHAKE256_OUTPUT_64_BYTES: usize = 64;
/// Dovetail's fixed public-record binding output length.
pub const PARALLEL_HASH256_OUTPUT_BYTES: usize = 32;
/// Output length of [`parallel_hash256_root_64`].
pub const PARALLEL_HASH256_WIDE_OUTPUT_BYTES: usize = 64;

/// FIPS 202 SHAKE domain-separation suffix.
pub const SHAKE_SUFFIX: u8 = 0x1f;
const CSHAKE_SUFFIX: u8 = 0x04;
const PARALLEL_HASH_FUNCTION_NAME: &[u8] = b"ParallelHash";

#[cfg(test)]
thread_local! {
    /// Keccak-f[1600] calls of the scalar cSHAKE256 on this thread.
    static SCALAR_PERMUTATIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// One Keccak-f[1600] call of the scalar cSHAKE256, counted for the tests.
#[cfg(test)]
fn count_scalar_permutation() {
    SCALAR_PERMUTATIONS.with(|count| count.set(count.get() + 1));
}

/// Scalar streaming cSHAKE256 with a nonempty customization string.
///
/// Cloning an absorbed state lets streams that share a prefix absorb it once.
#[derive(Clone)]
pub struct CShake256 {
    state: State1600,
    position: usize,
    keccak: keccak::Keccak,
}

impl CShake256 {
    /// Initialize cSHAKE256 with a function name and nonempty customization.
    #[must_use]
    pub fn new(function_name: &[u8], customization: &[u8]) -> Self {
        assert_ne!(customization, []);
        Self::from_prefix(function_name, customization)
    }

    fn from_prefix(function_name: &[u8], customization: &[u8]) -> Self {
        debug_assert!(!function_name.is_empty() || !customization.is_empty());
        let mut hasher = Self {
            state: State1600::default(),
            position: 0,
            keccak: keccak::Keccak::new(),
        };
        cshake_prefix(function_name, customization, |bytes| hasher.update(bytes));
        hasher
    }

    /// Absorb the next input segment.
    #[inline]
    pub fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            let length = input.len().min(SHAKE256_RATE_BYTES - self.position);
            xor_rate_bytes_at(&mut self.state, self.position, &input[..length]);
            self.position += length;
            input = &input[length..];
            if self.position == SHAKE256_RATE_BYTES {
                self.keccak
                    .with_f1600(|permutation| permutation(&mut self.state));
                #[cfg(test)]
                count_scalar_permutation();
                self.position = 0;
            }
        }
    }

    /// Finalize the input and obtain a reader for the cSHAKE256 output stream.
    #[inline]
    #[must_use]
    pub fn finalize_xof(mut self) -> CShake256Reader {
        pad_absorbed(&mut self.state, self.position, CSHAKE_SUFFIX);
        CShake256Reader {
            state: self.state,
            position: SHAKE256_RATE_BYTES,
            keccak: self.keccak,
        }
    }
}

/// Reader for a finalized scalar cSHAKE256 output stream.
pub struct CShake256Reader {
    state: State1600,
    position: usize,
    keccak: keccak::Keccak,
}

impl CShake256Reader {
    /// Fill the buffer with the next bytes of the output stream.
    #[inline]
    pub fn read(&mut self, mut output: &mut [u8]) {
        while !output.is_empty() {
            if self.position == SHAKE256_RATE_BYTES {
                self.keccak
                    .with_f1600(|permutation| permutation(&mut self.state));
                #[cfg(test)]
                count_scalar_permutation();
                self.position = 0;
            }
            let length = output.len().min(SHAKE256_RATE_BYTES - self.position);
            let block = rate_bytes(&self.state);
            output[..length].copy_from_slice(&block[self.position..self.position + length]);
            self.position += length;
            output = &mut output[length..];
        }
    }
}

impl CShake256 {
    /// Squeeze one output stream per suffix, each equal to cloning `self`,
    /// absorbing that suffix and reading from [`Self::finalize_xof`].
    ///
    /// `consume(index, block)` receives the rate blocks of stream `index` in
    /// order until it returns `false`. Streams run in backend-width groups, so
    /// their permutations share vector lanes; each group permutes until every
    /// stream in it is satisfied.
    pub fn squeeze_forks<T: AsRef<[u8]>>(
        &self,
        suffixes: &[T],
        consume: impl FnMut(usize, &[u8; SHAKE256_RATE_BYTES]) -> bool,
    ) {
        with_backend(CShakeForks {
            base: self,
            suffixes,
            consume,
        });
    }
}

struct CShakeForks<'a, T, C> {
    base: &'a CShake256,
    suffixes: &'a [T],
    consume: C,
}

impl<T, C> BackendClosure for CShakeForks<'_, T, C>
where
    T: AsRef<[u8]>,
    C: FnMut(usize, &[u8; SHAKE256_RATE_BYTES]) -> bool,
{
    fn call_once<B: Backend>(mut self) {
        let width = B::ParSize1600::USIZE;
        let scalar_permutation = B::get_f1600();
        let mut states = ParState1600::<B>::default();
        for (group, suffixes) in self.suffixes.chunks(width).enumerate() {
            // Unused lanes of the tail group repeat its last stream.
            for (lane, state) in states.iter_mut().enumerate() {
                *state = self.base.state;
                let mut position = self.base.position;
                let mut input = suffixes[lane.min(suffixes.len() - 1)].as_ref();
                while !input.is_empty() {
                    let length = input.len().min(SHAKE256_RATE_BYTES - position);
                    xor_rate_bytes_at(state, position, &input[..length]);
                    position += length;
                    input = &input[length..];
                    if position == SHAKE256_RATE_BYTES {
                        scalar_permutation(state);
                        position = 0;
                    }
                }
                pad_absorbed(state, position, CSHAKE_SUFFIX);
            }
            let mut active = Array::<bool, B::ParSize1600>::from_fn(|lane| lane < suffixes.len());
            while active.contains(&true) {
                B::get_par_f1600()(&mut states);
                for (lane, (state, active)) in states.iter().zip(&mut active).enumerate() {
                    if *active {
                        *active = (self.consume)(group * width + lane, &rate_bytes(state));
                    }
                }
            }
        }
    }
}

/// One 512-bit block digest for the `ParallelHash256` root encoding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ParallelHash256ChainingValue([u8; SHAKE256_OUTPUT_64_BYTES]);

impl ParallelHash256ChainingValue {
    /// Borrow the 512-bit chaining value.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; SHAKE256_OUTPUT_64_BYTES] {
        &self.0
    }
}

/// Absorbed states for independent SHAKE256 streams on one backend group.
///
/// The constructor accepts exactly the active backend width. Each call to
/// [`Self::squeeze_block`] advances every independent stream by one SHAKE256
/// rate block without creating threads.
pub struct Shake256StateBatch<B: Backend> {
    states: ParState1600<B>,
}

impl<B: Backend> Default for Shake256StateBatch<B> {
    /// Every lane holds the all-zero state, the initial sponge state.
    fn default() -> Self {
        Self {
            states: ParState1600::<B>::default(),
        }
    }
}

impl<B: Backend> Shake256StateBatch<B> {
    /// Absorb and finalize one independent SHAKE256 input per backend lane.
    #[must_use]
    pub fn new(inputs: &[&[u8]]) -> Self {
        assert_eq!(
            inputs.len(),
            B::ParSize1600::USIZE,
            "SHAKE256 batch must match the backend width"
        );
        let mut batch = Self::default();
        absorb_parallel::<B, _>(
            &mut batch.states,
            Array::<_, B::ParSize1600>::from_fn(|lane| SliceCursor(inputs[lane])),
            SHAKE_SUFFIX,
        );
        batch
    }

    /// Absorb and finalize one segmented SHAKE256 input per backend lane.
    ///
    /// Segments are logically concatenated without allocating or materializing
    /// the complete input. Full rate blocks common to every lane still use the
    /// data-parallel permutation; divergent full blocks use the backend's
    /// scalar permutation exactly as [`Self::new`] does.
    #[must_use]
    pub fn new_segmented<const SEGMENTS: usize>(inputs: &[[&[u8]; SEGMENTS]]) -> Self {
        let mut batch = Self::default();
        batch.absorb_segmented(inputs);
        batch
    }

    /// Restart every lane with one segmented SHAKE256 input, in place.
    ///
    /// The result equals [`Self::new_segmented`] on the same inputs; reusing
    /// one batch avoids moving the backend-width state.
    pub fn absorb_segmented<const SEGMENTS: usize>(&mut self, inputs: &[[&[u8]; SEGMENTS]]) {
        assert_eq!(
            inputs.len(),
            B::ParSize1600::USIZE,
            "SHAKE256 batch must match the backend width"
        );
        absorb_parallel::<B, _>(
            &mut self.states,
            Array::<_, B::ParSize1600>::from_fn(|lane| SegmentedCursor::new(inputs[lane])),
            SHAKE_SUFFIX,
        );
    }

    /// Squeeze the next SHAKE256 rate block from every lane.
    pub fn squeeze_block(&mut self) -> Array<[u8; SHAKE256_RATE_BYTES], B::ParSize1600> {
        self.permute();
        Array::from_fn(|lane| rate_bytes(&self.states[lane]))
    }

    /// Advance every lane by one SHAKE256 rate block in place; read the new
    /// blocks with [`Self::rate_words`].
    #[inline]
    pub fn permute(&mut self) {
        B::get_par_f1600()(&mut self.states);
    }

    /// The current output block of one lane as little-endian state words.
    #[inline]
    #[must_use]
    pub fn rate_words(&self, lane: usize) -> &[u64; RATE_WORDS] {
        self.states[lane][..RATE_WORDS]
            .try_into()
            .expect("the rate is a prefix of the state")
    }
}

/// Hash independent byte strings to 64-byte SHAKE256 outputs.
///
/// Full backend-width groups share one data-parallel Keccak-f1600 schedule.
/// A final partial group uses the selected backend's scalar permutation.
#[must_use]
pub fn shake256_64_batch(inputs: &[&[u8]]) -> Vec<[u8; SHAKE256_OUTPUT_64_BYTES]> {
    let mut outputs = vec![[0_u8; SHAKE256_OUTPUT_64_BYTES]; inputs.len()];
    shake256_64_batch_into(inputs, &mut outputs);
    outputs
}

/// Write independent 64-byte SHAKE256 outputs into an existing buffer.
/// The output must have one entry for each input. No hash state is retained.
pub fn shake256_64_batch_into(inputs: &[&[u8]], outputs: &mut [[u8; SHAKE256_OUTPUT_64_BYTES]]) {
    assert_eq!(inputs.len(), outputs.len(), "one SHAKE256 output per input");
    shake256_64_batch_with(
        inputs,
        |input| input,
        |index, output| {
            outputs[index] = *output;
        },
    );
}

/// Run independent SHAKE256 streams through the backend lanes.
///
/// Stream `index` absorbs the concatenation of `input(index)`, then passes
/// its output blocks, as little-endian rate words, to
/// `consume(index, lane, words)` until that returns `false`. A lane whose
/// stream is satisfied takes the next stream before the next permutation, so
/// streams that need different numbers of blocks do not wait for each other.
/// Streams therefore finish in an unspecified order. At most one stream runs
/// on a lane at a time, and lanes are numbered below
/// [`backend_parallel_width`], so callers can keep scratch per lane.
pub fn shake256_streams<'a, const SEGMENTS: usize>(
    count: usize,
    input: impl Fn(usize) -> [&'a [u8]; SEGMENTS],
    consume: impl FnMut(usize, usize, &[u64; RATE_WORDS]) -> bool,
) {
    with_backend(Shake256Streams {
        count,
        input,
        consume,
    });
}

struct Shake256Streams<I, C> {
    count: usize,
    input: I,
    consume: C,
}

struct StreamLane<'a, const SEGMENTS: usize> {
    index: usize,
    cursor: SegmentedCursor<'a, SEGMENTS>,
    squeezing: bool,
}

impl<'a, I, C, const SEGMENTS: usize> BackendClosure for Shake256Streams<I, C>
where
    I: Fn(usize) -> [&'a [u8]; SEGMENTS],
    C: FnMut(usize, usize, &[u64; RATE_WORDS]) -> bool,
{
    fn call_once<B: Backend>(mut self) {
        let mut next = 0;
        let start = |next: &mut usize| {
            (*next < self.count).then(|| {
                let lane = StreamLane {
                    index: *next,
                    cursor: SegmentedCursor::new((self.input)(*next)),
                    squeezing: false,
                };
                *next += 1;
                lane
            })
        };
        let mut states = ParState1600::<B>::default();
        let mut lanes = Array::<_, B::ParSize1600>::from_fn(|_| start(&mut next));
        loop {
            let mut active = false;
            for (lane, state) in lanes.iter_mut().zip(states.iter_mut()) {
                let Some(lane) = lane else { continue };
                active = true;
                if lane.squeezing {
                    continue;
                }
                let length = lane.cursor.remaining();
                if length >= SHAKE256_RATE_BYTES {
                    lane.cursor.absorb_next(state, SHAKE256_RATE_BYTES);
                } else {
                    lane.cursor.absorb_next(state, length);
                    pad_absorbed(state, length, SHAKE_SUFFIX);
                    lane.squeezing = true;
                }
            }
            if !active {
                return;
            }
            B::get_par_f1600()(&mut states);
            for (number, (lane, state)) in lanes.iter_mut().zip(states.iter_mut()).enumerate() {
                let Some(stream) = lane else { continue };
                let words = state[..RATE_WORDS]
                    .try_into()
                    .expect("the rate is a prefix of the state");
                if stream.squeezing && !(self.consume)(stream.index, number, words) {
                    *state = State1600::default();
                    *lane = start(&mut next);
                }
            }
        }
    }
}

/// Hash `bytes(&inputs[i])` for every `i` to a 64-byte SHAKE256 output and
/// pass `(i, output)` to `write`, in input order.
///
/// This is [`shake256_64_batch`] without the input-slice and output buffers,
/// for callers that store each output in their own type.
pub fn shake256_64_batch_with<T>(
    inputs: &[T],
    bytes: impl Fn(&T) -> &[u8],
    write: impl FnMut(usize, &[u8; SHAKE256_OUTPUT_64_BYTES]),
) {
    with_backend(Shake256Outputs64 {
        inputs,
        bytes,
        write,
    });
}

struct Shake256Outputs64<'a, T, I, W> {
    inputs: &'a [T],
    bytes: I,
    write: W,
}

impl<T, I, W> BackendClosure for Shake256Outputs64<'_, T, I, W>
where
    I: Fn(&T) -> &[u8],
    W: FnMut(usize, &[u8; SHAKE256_OUTPUT_64_BYTES]),
{
    fn call_once<B: Backend>(mut self) {
        let width = B::ParSize1600::USIZE;
        let full_len = self.inputs.len() / width * width;
        let mut batch = Shake256StateBatch::<B>::default();
        for (group, inputs) in self.inputs[..full_len].chunks_exact(width).enumerate() {
            absorb_parallel::<B, _>(
                &mut batch.states,
                Array::<_, B::ParSize1600>::from_fn(|lane| {
                    SliceCursor((self.bytes)(&inputs[lane]))
                }),
                SHAKE_SUFFIX,
            );
            batch.permute();
            for (lane, state) in batch.states.iter().enumerate() {
                let mut output = [0_u8; SHAKE256_OUTPUT_64_BYTES];
                for (chunk, word) in output.as_chunks_mut::<8>().0.iter_mut().zip(state) {
                    chunk.copy_from_slice(&word.to_le_bytes());
                }
                (self.write)(group * width + lane, &output);
            }
        }
        for (index, input) in self.inputs.iter().enumerate().skip(full_len) {
            (self.write)(index, &shake256_64_scalar::<B>((self.bytes)(input)));
        }
    }
}

impl<B: Backend> Shake256StateBatch<B> {
    /// Squeeze the first 64 output bytes of every lane into `outputs`.
    fn squeeze_64_into(&mut self, outputs: &mut [[u8; SHAKE256_OUTPUT_64_BYTES]]) {
        debug_assert_eq!(outputs.len(), B::ParSize1600::USIZE);
        self.permute();
        for (state, output) in self.states.iter().zip(outputs) {
            for (chunk, word) in output.as_chunks_mut::<8>().0.iter_mut().zip(state) {
                chunk.copy_from_slice(&word.to_le_bytes());
            }
        }
    }
}

fn shake256_64_scalar<B: Backend>(input: &[u8]) -> [u8; SHAKE256_OUTPUT_64_BYTES] {
    let mut state = State1600::default();
    let permutation = B::get_f1600();
    let (chunks, tail) = input.as_chunks::<SHAKE256_RATE_BYTES>();
    for block in chunks {
        xor_rate_bytes(&mut state, block);
        permutation(&mut state);
    }
    pad(&mut state, tail, SHAKE_SUFFIX);
    permutation(&mut state);
    let rate = rate_bytes(&state);
    rate[..SHAKE256_OUTPUT_64_BYTES]
        .try_into()
        .expect("fixed 64-byte SHAKE256 output")
}

/// Hash independent `ParallelHash256` input blocks to typed chaining values.
#[must_use]
pub fn parallel_hash256_chaining_values(blocks: &[&[u8]]) -> Vec<ParallelHash256ChainingValue> {
    shake256_64_batch(blocks)
        .into_iter()
        .map(ParallelHash256ChainingValue)
        .collect()
}

/// Hash tree leaves with a distinct cSHAKE256 function name and customization.
///
/// The customization must be nonempty; the function name may be empty.
/// Unlike the standardized `ParallelHash256` leaves, these hashes occupy a
/// different sponge domain from plain SHAKE256.
/// Combining them with [`parallel_hash256_root`] defines a customized tree hash,
/// not NIST `ParallelHash256`.
#[must_use]
pub fn customized_chaining_values(
    blocks: &[&[u8]],
    function_name: &[u8],
    customization: &[u8],
) -> Vec<ParallelHash256ChainingValue> {
    assert_ne!(customization, []);
    let mut prefix = Vec::new();
    cshake_prefix(function_name, customization, |bytes| {
        prefix.extend_from_slice(bytes);
    });
    let mut outputs = vec![[0; SHAKE256_OUTPUT_64_BYTES]; blocks.len()];
    with_backend(CustomizedOutputs64 {
        inputs: blocks,
        prefix: &prefix,
        outputs: &mut outputs,
    });
    outputs
        .into_iter()
        .map(ParallelHash256ChainingValue)
        .collect()
}

struct CustomizedOutputs64<'a, 'input> {
    inputs: &'a [&'input [u8]],
    prefix: &'a [u8],
    outputs: &'a mut [[u8; SHAKE256_OUTPUT_64_BYTES]],
}

impl BackendClosure for CustomizedOutputs64<'_, '_> {
    fn call_once<B: Backend>(self) {
        let width = B::ParSize1600::USIZE;
        let mut batch = Shake256StateBatch::<B>::default();
        for (inputs, outputs) in self
            .inputs
            .chunks(width)
            .zip(self.outputs.chunks_mut(width))
        {
            // Duplicate the last input only in unused lanes of the tail group.
            let segments = Array::<_, B::ParSize1600>::from_fn(|lane| {
                [self.prefix, inputs[lane.min(inputs.len() - 1)]]
            });
            absorb_parallel::<B, _>(
                &mut batch.states,
                Array::from_fn(|lane| SegmentedCursor::new(segments[lane])),
                CSHAKE_SUFFIX,
            );
            if outputs.len() == width {
                batch.squeeze_64_into(outputs);
            } else {
                let mut lanes =
                    Array::<_, B::ParSize1600>::from_fn(|_| [0; SHAKE256_OUTPUT_64_BYTES]);
                batch.squeeze_64_into(&mut lanes);
                outputs.copy_from_slice(&lanes[..outputs.len()]);
            }
        }
    }
}

/// Finish `ParallelHash256` from its ordered 512-bit block chaining values.
///
/// This is the root encoding from NIST SP 800-185 section 6.3 with a fixed
/// 256-bit output:
/// `left_encode(B) || CV[0] || ... || CV[n-1] || right_encode(n) ||
/// right_encode(256)`, finalized by cSHAKE256 with function name
/// `ParallelHash` and the supplied customization string.
/// It implements standard `ParallelHash256` only when the chaining values
/// are produced by [`parallel_hash256_chaining_values`].
#[must_use]
pub fn parallel_hash256_root(
    chaining_values: &[ParallelHash256ChainingValue],
    block_size: usize,
    customization: &[u8],
) -> [u8; PARALLEL_HASH256_OUTPUT_BYTES] {
    parallel_hash256_root_bytes::<PARALLEL_HASH256_OUTPUT_BYTES>(
        chaining_values,
        block_size,
        customization,
    )
}

/// Finish `ParallelHash256` with a 512-bit output.
///
/// The encoding is that of [`parallel_hash256_root`] with `right_encode(512)`
/// as its last field, so the two roots of one list of chaining values are
/// outputs of cSHAKE256 on different inputs: this root is not the 256-bit root
/// with more output behind it. Both trailers have three bytes and both outputs are
/// read from the first rate block: this root takes the Keccak permutations of the 256-bit one.
#[must_use]
pub fn parallel_hash256_root_64(
    chaining_values: &[ParallelHash256ChainingValue],
    block_size: usize,
    customization: &[u8],
) -> [u8; PARALLEL_HASH256_WIDE_OUTPUT_BYTES] {
    parallel_hash256_root_bytes::<PARALLEL_HASH256_WIDE_OUTPUT_BYTES>(
        chaining_values,
        block_size,
        customization,
    )
}

fn parallel_hash256_root_bytes<const OUTPUT_BYTES: usize>(
    chaining_values: &[ParallelHash256ChainingValue],
    block_size: usize,
    customization: &[u8],
) -> [u8; OUTPUT_BYTES] {
    assert!(block_size > 0, "ParallelHash256 block size must be nonzero");
    assert!(
        OUTPUT_BYTES <= SHAKE256_RATE_BYTES,
        "the one-block ParallelHash256 root supports at most 136 output bytes"
    );
    let mut encoded = Vec::with_capacity(9 + chaining_values.len() * SHAKE256_OUTPUT_64_BYTES + 18);
    append_left_encode(&mut encoded, block_size as u64);
    for chaining_value in chaining_values {
        encoded.extend_from_slice(chaining_value.as_bytes());
    }
    append_right_encode(&mut encoded, chaining_values.len() as u64);
    append_right_encode(&mut encoded, (OUTPUT_BYTES * 8) as u64);
    cshake256::<OUTPUT_BYTES>(&encoded, PARALLEL_HASH_FUNCTION_NAME, customization)
}

fn cshake256<const OUTPUT_BYTES: usize>(
    input: &[u8],
    function_name: &[u8],
    customization: &[u8],
) -> [u8; OUTPUT_BYTES] {
    let mut hasher = CShake256::from_prefix(function_name, customization);
    hasher.update(input);
    let mut output = [0_u8; OUTPUT_BYTES];
    hasher.finalize_xof().read(&mut output);
    output
}

fn cshake_prefix(function_name: &[u8], customization: &[u8], mut absorb: impl FnMut(&[u8])) {
    let mut length = 0;
    for value in [SHAKE256_RATE_BYTES as u64, (function_name.len() as u64) * 8] {
        let (encoded, encoded_len) = left_encode(value);
        absorb(&encoded[..encoded_len]);
        length += encoded_len;
    }
    absorb(function_name);
    length += function_name.len();
    let (encoded, encoded_len) = left_encode((customization.len() as u64) * 8);
    absorb(&encoded[..encoded_len]);
    absorb(customization);
    length += encoded_len + customization.len();
    let padding = (SHAKE256_RATE_BYTES - length % SHAKE256_RATE_BYTES) % SHAKE256_RATE_BYTES;
    absorb(&[0_u8; SHAKE256_RATE_BYTES][..padding]);
}

fn left_encode(value: u64) -> ([u8; 9], usize) {
    let bytes = value.to_be_bytes();
    let first = bytes
        .iter()
        .position(|&byte| byte != 0)
        .unwrap_or(bytes.len() - 1);
    let length = bytes.len() - first;
    let mut encoded = [0_u8; 9];
    encoded[0] = u8::try_from(length).expect("u64 encoding length fits one byte");
    encoded[1..=length].copy_from_slice(&bytes[first..]);
    (encoded, length + 1)
}

fn append_left_encode(output: &mut Vec<u8>, value: u64) {
    let (encoded, length) = left_encode(value);
    output.extend_from_slice(&encoded[..length]);
}

fn append_right_encode(output: &mut Vec<u8>, value: u64) {
    let encoded = value.to_be_bytes();
    let first = encoded
        .iter()
        .position(|&byte| byte != 0)
        .unwrap_or(encoded.len() - 1);
    let length = encoded.len() - first;
    output.extend_from_slice(&encoded[first..]);
    output.push(u8::try_from(length).expect("u64 encoding length fits one byte"));
}

trait AbsorbCursor {
    fn remaining(&self) -> usize;
    fn absorb_next(&mut self, state: &mut State1600, length: usize);
}

struct SliceCursor<'a>(&'a [u8]);

impl AbsorbCursor for SliceCursor<'_> {
    fn remaining(&self) -> usize {
        self.0.len()
    }

    // Called from generic batch code that is instantiated in downstream crates.
    #[inline]
    fn absorb_next(&mut self, state: &mut State1600, length: usize) {
        let (next, remaining) = self.0.split_at(length);
        xor_rate_bytes(state, next);
        self.0 = remaining;
    }
}

struct SegmentedCursor<'a, const SEGMENTS: usize> {
    segments: [&'a [u8]; SEGMENTS],
    segment: usize,
    offset: usize,
    remaining: usize,
}

impl<'a, const SEGMENTS: usize> SegmentedCursor<'a, SEGMENTS> {
    fn new(segments: [&'a [u8]; SEGMENTS]) -> Self {
        let remaining = segments
            .iter()
            .try_fold(0_usize, |total, segment| total.checked_add(segment.len()))
            .expect("segmented SHAKE256 input length overflow");
        Self {
            segments,
            segment: 0,
            offset: 0,
            remaining,
        }
    }
}

impl<const SEGMENTS: usize> AbsorbCursor for SegmentedCursor<'_, SEGMENTS> {
    fn remaining(&self) -> usize {
        self.remaining
    }

    fn absorb_next(&mut self, state: &mut State1600, length: usize) {
        assert!(
            length <= self.remaining,
            "segmented SHAKE256 input is too short"
        );
        let mut written = 0;
        while written < length {
            let segment = self.segments[self.segment];
            let available = &segment[self.offset..];
            let copied = available.len().min(length - written);
            xor_rate_bytes_at(state, written, &available[..copied]);
            written += copied;
            self.offset += copied;
            if self.offset == segment.len() {
                self.segment += 1;
                self.offset = 0;
            }
        }
        self.remaining -= length;
    }
}

/// Reset `states` and absorb and pad one input per lane, in place.
fn absorb_parallel<B: Backend, C: AbsorbCursor>(
    states: &mut ParState1600<B>,
    mut inputs: Array<C, B::ParSize1600>,
    suffix: u8,
) {
    for state in states.iter_mut() {
        *state = State1600::default();
    }
    let full_blocks =
        Array::<_, B::ParSize1600>::from_fn(|lane| inputs[lane].remaining() / SHAKE256_RATE_BYTES);
    let common_blocks = full_blocks.iter().copied().min().unwrap_or(0);

    for _ in 0..common_blocks {
        for (state, input) in states.iter_mut().zip(&mut inputs) {
            input.absorb_next(state, SHAKE256_RATE_BYTES);
        }
        B::get_par_f1600()(states);
    }

    let scalar_permutation = B::get_f1600();
    for ((state, input), &block_count) in states.iter_mut().zip(&mut inputs).zip(&full_blocks) {
        for _ in common_blocks..block_count {
            input.absorb_next(state, SHAKE256_RATE_BYTES);
            scalar_permutation(state);
        }
        let tail_len = input.remaining();
        input.absorb_next(state, tail_len);
        pad_absorbed(state, tail_len, suffix);
    }
}

fn pad(state: &mut State1600, tail: &[u8], suffix: u8) {
    debug_assert!(tail.len() < SHAKE256_RATE_BYTES);
    xor_rate_bytes(state, tail);
    pad_absorbed(state, tail.len(), suffix);
}

fn pad_absorbed(state: &mut State1600, position: usize, suffix: u8) {
    debug_assert!(position < SHAKE256_RATE_BYTES);
    state[position / 8] ^= u64::from(suffix) << (8 * (position % 8));
    state[SHAKE256_RATE_BYTES / 8 - 1] ^= 1_u64 << 63;
}

// Called from generic batch code that is instantiated in downstream crates.
#[inline]
fn xor_rate_bytes(state: &mut State1600, bytes: &[u8]) {
    xor_rate_bytes_at(state, 0, bytes);
}

/// XOR `bytes` into the rate at byte `position`: whole little-endian words
/// where the position is word-aligned, single bytes at the unaligned ends.
#[inline]
fn xor_rate_bytes_at(state: &mut State1600, mut position: usize, mut bytes: &[u8]) {
    debug_assert!(position + bytes.len() <= SHAKE256_RATE_BYTES);
    while !position.is_multiple_of(8) {
        let Some((&byte, rest)) = bytes.split_first() else {
            return;
        };
        state[position / 8] ^= u64::from(byte) << (8 * (position % 8));
        position += 1;
        bytes = rest;
    }
    let (words, tail) = bytes.as_chunks::<8>();
    for (word, &chunk) in state[position / 8..].iter_mut().zip(words) {
        *word ^= u64::from_le_bytes(chunk);
    }
    let word = (position + bytes.len() - tail.len()) / 8;
    for (offset, &byte) in tail.iter().enumerate() {
        state[word] ^= u64::from(byte) << (8 * offset);
    }
}

// Called from generic batch code that is instantiated in downstream crates.
#[inline]
fn rate_bytes(state: &State1600) -> [u8; SHAKE256_RATE_BYTES] {
    let mut bytes = [0_u8; SHAKE256_RATE_BYTES];
    for (chunk, word) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(state) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    bytes
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod x86;

#[cfg(all(
    target_arch = "aarch64",
    any(target_vendor = "apple", feature = "test-hooks")
))]
#[allow(unsafe_code)]
mod aarch64;

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[allow(unsafe_code)]
mod keccak_x2_sha3_aarch64;

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub use keccak_x2_sha3_aarch64::{InterleavedStatePair, Sha3Token, StatePair};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SelectedBackend {
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(all(
        target_arch = "aarch64",
        any(target_vendor = "apple", feature = "test-hooks")
    ))]
    Hybrid,
    Platform,
}

#[cfg(feature = "test-hooks")]
fn backend_override(name: &str, strict: bool) -> Option<SelectedBackend> {
    match name {
        "platform" => Some(SelectedBackend::Platform),
        #[cfg(target_arch = "aarch64")]
        "hybrid" if aarch64::supported() => Some(SelectedBackend::Hybrid),
        #[cfg(target_arch = "x86_64")]
        "avx512" if std::is_x86_feature_detected!("avx512f") => Some(SelectedBackend::Avx512),
        #[cfg(target_arch = "x86_64")]
        "avx2" if std::is_x86_feature_detected!("avx2") => Some(SelectedBackend::Avx2),
        _ if strict && name != "auto" => {
            panic!("DOVETAIL_KECCAK_BACKEND={name}: unknown or unsupported backend")
        }
        _ => None,
    }
}

#[inline]
fn selected_backend() -> SelectedBackend {
    static SELECTED: OnceLock<SelectedBackend> = OnceLock::new();
    *SELECTED.get_or_init(|| {
        #[cfg(feature = "test-hooks")]
        if let Some(backend) = std::env::var_os("DOVETAIL_KECCAK_BACKEND")
            .and_then(|name| backend_override(&name.to_string_lossy(), cfg!(test)))
        {
            return backend;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f") {
                return SelectedBackend::Avx512;
            }
            if std::is_x86_feature_detected!("avx2") {
                return SelectedBackend::Avx2;
            }
        }
        // The hybrid kernel is measured faster than the two-state SHA3
        // kernel on Apple cores only; other AArch64 cores keep RustCrypto's.
        #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
        {
            if aarch64::supported() {
                return SelectedBackend::Hybrid;
            }
        }
        SelectedBackend::Platform
    })
}

/// Execute a closure with the fastest runtime-safe Keccak backend.
///
/// This performs data parallelism only: AVX2 handles four independent states
/// per permutation, AVX-512 handles eight, and the `AArch64` hybrid handles
/// three (two in SHA3 vector lanes, one in general-purpose registers),
/// without creating threads. The hybrid is the default on Apple `AArch64`
/// cores with SHA3.
/// With the `test-hooks` feature,
/// `DOVETAIL_KECCAK_BACKEND=platform|hybrid|avx2|avx512` can pin a backend for
/// tests and benchmarks. `platform` uses `RustCrypto` dispatch, including
/// x86-64 SIMD and `AArch64` SHA3 where available. Unknown or unsupported
/// overrides fall back to automatic detection except in this crate's unit
/// tests, where they panic.
/// This crate ignores the separate `DOVETAIL_SIMD_BACKEND` setting.
#[inline]
pub fn with_backend(closure: impl BackendClosure) {
    match selected_backend() {
        #[cfg(target_arch = "x86_64")]
        SelectedBackend::Avx512 => closure.call_once::<x86::Avx512Backend>(),
        #[cfg(target_arch = "x86_64")]
        SelectedBackend::Avx2 => closure.call_once::<x86::Avx2Backend>(),
        #[cfg(all(
            target_arch = "aarch64",
            any(target_vendor = "apple", feature = "test-hooks")
        ))]
        SelectedBackend::Hybrid => closure.call_once::<aarch64::HybridBackend>(),
        SelectedBackend::Platform => keccak::Keccak::new().with_backend(closure),
    }
}

/// Name of the backend selected for this process.
#[must_use]
pub fn backend_name() -> &'static str {
    match selected_backend() {
        #[cfg(target_arch = "x86_64")]
        SelectedBackend::Avx512 => "avx512",
        #[cfg(target_arch = "x86_64")]
        SelectedBackend::Avx2 => "avx2",
        #[cfg(all(
            target_arch = "aarch64",
            any(target_vendor = "apple", feature = "test-hooks")
        ))]
        SelectedBackend::Hybrid => "hybrid",
        SelectedBackend::Platform => "platform",
    }
}

/// Number of independent Keccak-f1600 states processed by the active backend.
#[must_use]
pub fn backend_parallel_width() -> usize {
    struct Width<'a>(&'a mut usize);

    impl BackendClosure for Width<'_> {
        fn call_once<B: Backend>(self) {
            *self.0 = B::ParSize1600::USIZE;
        }
    }

    let mut width = 0;
    with_backend(Width(&mut width));
    width
}

#[cfg(target_arch = "x86_64")]
pub use x86::perkey::{KeyBatch, ScalarBackend};

#[cfg(test)]
mod tests;
