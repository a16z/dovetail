//! Private bounded sampler witness; no hash recomputation or public seed mode.
use super::invalid;
use super::layout::{
    A_ACCEPT, A_AUX, A_CHALLENGE, A_DRAW, A_LAST, B_POSITION, B_SIGN, B_TIME, B_V, CAP, FIRST,
    STEPS, TAU,
};
use akita_error::AkitaError;
/// One record's derivation witness.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SamplerTrace {
    /// Draw bytes `d_k`, `k < CAP` (bytes 8.. of the sampler output).
    pub draws: [u8; 128],
    /// Sign bits `sigma_t` for `t < tau` (bit `t` of the first 8 bytes).
    signs: [bool; 39],
    /// The raw first eight output bytes (bits `tau..64` are unused by the
    /// sampler but the content still carries them).
    sign_word: u64,
    /// `accept_k`: draw `k` was accepted (`d_k <= idx_k` while not done).
    pub accept: [bool; 128],
    /// `idx_k`: the position being filled when draw `k` is examined
    /// (`256 - tau + count_k`), capped at 256 once done.
    pub idx: [u16; 128],
    /// `count_k`: accepted draws before draw `k`.
    pub count: [u8; 128],
    /// Accepted draw of step `t`: `j_t`.
    pub j: [u8; 39],
    /// Value read at `j_t` before step `t` writes its sign there.
    pub v: [i8; 39],
    /// Written sign `s_t = 1 - 2 sigma_t`.
    s: [i8; 39],
    /// The challenge.
    pub c: [i8; 256],
}
/// The sign word, its bits and the written signs are read-only, so they agree
/// with each other. The other public fields, including `c`, remain writable and
/// are not checked against them here.
impl SamplerTrace {
    #[must_use]
    pub const fn signs(&self) -> &[bool; 39] {
        &self.signs
    }
    #[must_use]
    pub const fn sign_word(&self) -> u64 {
        self.sign_word
    }
    #[must_use]
    pub const fn s(&self) -> &[i8; 39] {
        &self.s
    }
}

/// Replay the sampler on its 136 output bytes. Errors if the cap is
/// exceeded (the record trace already excludes such signatures).
pub fn derive(bytes: &[u8]) -> Result<SamplerTrace, AkitaError> {
    if bytes.len() < 8 + CAP {
        return Err(invalid("sampler output shorter than the descriptor"));
    }
    let sign_word = u64::from_le_bytes(bytes[..8].try_into().unwrap());
    let mut trace = SamplerTrace {
        draws: bytes[8..8 + CAP].try_into().unwrap(),
        signs: [false; TAU],
        sign_word,
        accept: [false; CAP],
        idx: [0; CAP],
        count: [0; CAP],
        j: [0; TAU],
        v: [0; TAU],
        s: [0; TAU],
        c: [0; 256],
    };
    for t in 0..TAU {
        trace.signs[t] = sign_word >> t & 1 == 1;
        trace.s[t] = 1 - 2 * i8::from(trace.signs[t]);
    }
    // Rejection scan.
    let mut count = 0usize;
    for k in 0..CAP {
        trace.count[k] = count as u8;
        let done = count == TAU;
        trace.idx[k] = if done {
            256
        } else {
            (256 - TAU + count) as u16
        };
        let accept = !done && u16::from(trace.draws[k]) <= trace.idx[k];
        trace.accept[k] = accept;
        if accept {
            trace.j[count] = trace.draws[k];
            count += 1;
        }
    }
    if count != TAU {
        return Err(invalid("sampler cap exceeded"));
    }
    // Fisher-Yates: step `t` moves the content of its position into cell
    // `217 + t` and writes its sign at the position.
    for t in 0..TAU {
        let j = usize::from(trace.j[t]);
        trace.v[t] = trace.c[j];
        trace.c[256 - TAU + t] = trace.v[t];
        trace.c[j] = trace.s[t];
    }
    Ok(trace)
}

/// The times of the memory identity: step `t` moves the content of its
/// position `J_t` into cell `217 + t` at time `t`, reads `J_t`, and writes
/// the sign there at time `t + 1`. Returns the time each step reads, which is
/// the time of the latest write to its position (`t` itself when the position
/// is the cell the step has just filled), and the time of the latest write to
/// every cell, zero for a cell never written.
fn memory_times(trace: &SamplerTrace) -> ([u8; TAU], [u8; 256]) {
    let mut read = [0; TAU];
    let mut last = [0; 256];
    for t in 0..TAU {
        let j = usize::from(trace.j[t]);
        last[256 - TAU + t] = t as u8;
        read[t] = last[j];
        last[j] = (t + 1) as u8;
    }
    (read, last)
}

/// Write one record's cells of the memory identity into its two zeroed
/// table blocks. Table A: the challenge plus one, the last-write
/// time, the accept bit, the auxiliary byte `g` and the candidate byte. Table
/// B: the sign, the value read plus one, the time read and the position.
///
/// `g` makes (Z2) and (Z3) hold with a byte: the slack `217 + n - d` of an
/// accepted candidate, the excess `d - 218 - n` of a candidate rejected
/// before the end, zero after the end. On the padding steps the position and
/// the time read are zero and the value read plus one is one, as (Z6), (Z7)
/// and (Z8) require. Every other cell is left zero.
///
/// The cells are of any one integer type that holds `[-256, 472]`, the
/// values the fields of a trace can give by their types alone: a challenge
/// plus one and a value read plus one lie in `[-127, 128]`, `g` in
/// `[-256, 472]` and every other cell in `[0, 255]`. A trace of [`derive`]
/// gives cells in `[0, 255]`.
///
/// # Panics
///
/// Panics for a cell type that does not hold a value written.
pub(super) fn write_columns<T>(a: &mut [T], b: &mut [T], trace: &SamplerTrace)
where
    T: TryFrom<i64>,
    T::Error: core::fmt::Debug,
{
    let cell = |value: i64| T::try_from(value).expect("a sampler cell lies in [-256, 472]");
    let (read, last) = memory_times(trace);
    for x in 0..256 {
        a[A_CHALLENGE + x] = cell(i64::from(trace.c[x]) + 1);
        a[A_LAST + x] = cell(i64::from(last[x]));
    }
    let end = i64::try_from(TAU).expect("fixed weight fits i64");
    for k in 0..CAP {
        let accept = trace.accept[k];
        let count = i64::from(trace.count[k]);
        let d = i64::from(trace.draws[k]);
        a[A_ACCEPT + k] = cell(i64::from(accept));
        a[A_DRAW + k] = cell(d);
        a[A_AUX + k] = cell(if accept {
            FIRST + count - d
        } else if count < end {
            d - FIRST - 1 - count
        } else {
            0
        });
    }
    for t in 0..STEPS {
        b[B_SIGN + t] = cell(i64::from(trace.sign_word >> t & 1 != 0));
        b[B_V + t] = cell(1);
    }
    for t in 0..TAU {
        b[B_V + t] = cell(i64::from(trace.v[t]) + 1);
        b[B_TIME + t] = cell(i64::from(read[t]));
        b[B_POSITION + t] = cell(i64::from(trace.j[t]));
    }
}

#[cfg(test)]
mod tests {
    use super::super::layout::OUTPUT_BYTES;
    use super::*;
    fn reference(bytes: &[u8; OUTPUT_BYTES]) -> [i8; 256] {
        let mut result = [0; 256];
        let mut k = 8;
        let mut signs = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        for i in 217..256 {
            while usize::from(bytes[k]) > i {
                k += 1;
            }
            let j = usize::from(bytes[k]);
            k += 1;
            result[i] = result[j];
            result[j] = 1 - 2 * (signs & 1) as i8;
            signs >>= 1;
        }
        result
    }
    #[test]
    fn every_accept_boundary_and_done_transition_matches_research_scan() {
        for count in 0..39 {
            for rejected in [false, true] {
                if count == 38 && rejected {
                    continue;
                }
                let mut bytes = [0; OUTPUT_BYTES];
                bytes[8 + count] = (217 + count + usize::from(rejected)) as u8;
                let t = derive(&bytes).unwrap();
                assert_eq!(t.count[count], count as u8);
                assert_eq!(t.accept[count], !rejected);
                assert_eq!(t.c, reference(&bytes));
                assert_eq!(t.accept.iter().filter(|&&x| x).count(), 39);
                for k in 0..128 {
                    if t.count[k] == 39 {
                        assert!(!t.accept[k]);
                        assert_eq!(t.idx[k], 256);
                    }
                }
            }
        }
    }
    #[test]
    fn cap_128_is_a_descriptor_failure_and_never_truncated_success() {
        let mut bytes = [255; OUTPUT_BYTES];
        bytes[8 + 89..].fill(0);
        let t = derive(&bytes).unwrap();
        assert!(t.accept[127]);
        assert_eq!(t.c, reference(&bytes));
        bytes[8 + 89] = 255;
        assert!(derive(&bytes).is_err());
        assert!(derive(&bytes[..135]).is_err());
    }
    /// The memory identity (Mem) on the replayed times: the 217 initial
    /// triples, the moves and the sign writes are, as a multiset, the reads
    /// and the final cells. Then the written columns: the cells of every
    /// sub-column, the padding steps and the unused cells.
    #[test]
    fn signs_moves_and_times_match_the_memory_multiset_and_the_written_columns() {
        for self_swap in [false, true] {
            for sign_byte in [0, 0xaa, 0xff] {
                let mut bytes = [0; OUTPUT_BYTES];
                bytes[..8].fill(sign_byte);
                if self_swap {
                    for i in 0..39 {
                        bytes[8 + i] = (217 + i) as u8;
                    }
                }
                let t = derive(&bytes).unwrap();
                assert_eq!(t.c, reference(&bytes));
                let (read, last) = memory_times(&t);
                let mut written = Vec::new();
                let mut reads = Vec::new();
                for x in 0..217u8 {
                    written.push((x, 0, 0));
                }
                for (step, &at) in read.iter().enumerate() {
                    let time = step as u8;
                    let j = t.j[step];
                    assert!(at <= time);
                    written.push((217 + time, t.v[step], time));
                    written.push((j, t.s[step], time + 1));
                    reads.push((j, t.v[step], at));
                }
                for (x, &time) in last.iter().enumerate() {
                    reads.push((x as u8, t.c[x], time));
                }
                written.sort_unstable();
                reads.sort_unstable();
                assert_eq!(written, reads);
                let mut a = [0; 1024];
                let mut b = [0; 1024];
                write_columns(&mut a, &mut b, &t);
                for x in 0..256 {
                    assert_eq!(a[A_CHALLENGE + x], i64::from(t.c[x]) + 1);
                    assert_eq!(a[A_LAST + x], i64::from(last[x]));
                }
                for k in 0..CAP {
                    assert_eq!(a[A_ACCEPT + k], i64::from(t.accept[k]));
                    assert_eq!(a[A_DRAW + k], i64::from(t.draws[k]));
                    assert!((0..256).contains(&a[A_AUX + k]));
                }
                for step in 0..STEPS {
                    assert_eq!(b[B_SIGN + step], i64::from(sign_byte >> (step % 8) & 1));
                    let live = step < TAU;
                    assert_eq!(
                        b[B_V + step],
                        if live { i64::from(t.v[step]) + 1 } else { 1 }
                    );
                    assert_eq!(
                        b[B_TIME + step],
                        if live { i64::from(read[step]) } else { 0 }
                    );
                    assert_eq!(
                        b[B_POSITION + step],
                        if live { i64::from(t.j[step]) } else { 0 }
                    );
                }
                assert!(a[768..896].iter().chain(&b[256..]).all(|&x| x == 0));
            }
        }
    }
    /// The writer in cells of 16 bits writes the values of the writer in
    /// 64-bit cells: for a trace of [`derive`], whose cells are bytes, and
    /// for a trace whose fields are set to give both ends of the interval
    /// `[-256, 472]` in the auxiliary cells and both ends of `[-127, 128]`
    /// in the challenge cells and in the values read.
    #[test]
    fn columns_in_cells_of_16_bits_hold_the_values_of_the_columns_in_64_bit_cells() {
        let both = |trace: &SamplerTrace| {
            let (mut a, mut b) = ([0_i64; 1024], [0_i64; 1024]);
            write_columns(&mut a, &mut b, trace);
            let (mut short_a, mut short_b) = ([0_i16; 1024], [0_i16; 1024]);
            write_columns(&mut short_a, &mut short_b, trace);
            assert!(short_a.iter().map(|&cell| i64::from(cell)).eq(a));
            assert!(short_b.iter().map(|&cell| i64::from(cell)).eq(b));
            (a, b)
        };
        let mut bytes = [0; OUTPUT_BYTES];
        bytes[..8].fill(0xaa);
        let mut trace = derive(&bytes).unwrap();
        let (a, b) = both(&trace);
        assert!(a.iter().chain(&b).all(|cell| (0..256).contains(cell)));
        // An accepted candidate 0 after 255 acceptances, a candidate 0
        // rejected after 38, and both ends of a challenge and of a value read.
        (trace.accept[0], trace.count[0], trace.draws[0]) = (true, 255, 0);
        (trace.accept[1], trace.count[1], trace.draws[1]) = (false, 38, 0);
        (trace.c[3], trace.c[4]) = (i8::MAX, i8::MIN);
        (trace.v[0], trace.v[1]) = (i8::MAX, i8::MIN);
        trace.j[2] = 255;
        let (a, b) = both(&trace);
        assert_eq!([a[A_AUX], a[A_AUX + 1]], [472, -256]);
        assert_eq!([a[A_CHALLENGE + 3], a[A_CHALLENGE + 4]], [128, -127]);
        assert_eq!([b[B_V], b[B_V + 1]], [128, -127]);
        assert_eq!(b[B_POSITION + 2], 255);
    }
}
