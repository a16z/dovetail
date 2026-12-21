//! Pairwise Hamming distances for 512-bit streaming vectors. One panel
//! holds 16 slices, with the same 32-bit word from each in a single vector.

use super::PackedBits;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

const LANES: usize = 16;
const COLS: usize = 4 * LANES;
const WORDS: usize = 1024;
type Vector = [u32; LANES];
type Tile = [[u32; COLS]; LANES];
type Counts = (Vec<u64>, Vec<u64>);

// The C ABI enters with streaming mode off. Refuse a live or dormant ZA
// before touching it. SMSTART and SMSTOP clear vector registers, including
// the callee-saved low halves of v8-v15. This leaf makes no calls in SM.
// x0 points to one strip, x1 to four strip pointers, and x3 to 16 rows of
// 64 u32 results. Each strip must hold at least x2 vectors. The loop reads
// before decrementing x2, so the caller must pass a positive count.
core::arch::global_asm!(
    r#"
    .arch armv9-a+sme2
    .text
    .globl _dovetail_hamming_bmopa
    .private_extern _dovetail_hamming_bmopa
    .p2align 4
_dovetail_hamming_bmopa:
    mrs x9, SVCR
    cbnz x9, 9f
    rdsvl x9, #1
    cmp x9, #64
    b.ne 9f
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    ldp x4, x5, [x1]
    ldp x6, x7, [x1, #16]
    smstart
    zero {za}
    ptrue p0.b
    mov x8, #0
    .p2align 4
2:
    ld1w {z0.s}, p0/z, [x0, x8, lsl #2]
    ld1w {z1.s}, p0/z, [x4, x8, lsl #2]
    ld1w {z2.s}, p0/z, [x5, x8, lsl #2]
    ld1w {z3.s}, p0/z, [x6, x8, lsl #2]
    ld1w {z4.s}, p0/z, [x7, x8, lsl #2]
    bmopa za0.s, p0/m, p0/m, z0.s, z1.s
    bmopa za1.s, p0/m, p0/m, z0.s, z2.s
    bmopa za2.s, p0/m, p0/m, z0.s, z3.s
    bmopa za3.s, p0/m, p0/m, z0.s, z4.s
    add x8, x8, #16
    subs x2, x2, #1
    b.ne 2b
    mov w12, #0
3:
    st1w {za0h.s[w12, 0]}, p0, [x3]
    add x3, x3, #64
    st1w {za1h.s[w12, 0]}, p0, [x3]
    add x3, x3, #64
    st1w {za2h.s[w12, 0]}, p0, [x3]
    add x3, x3, #64
    st1w {za3h.s[w12, 0]}, p0, [x3]
    add x3, x3, #64
    add w12, w12, #1
    cmp w12, #16
    b.ne 3b
    smstop
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
    mov w0, #1
    ret
9:
    mov w0, #0
    ret
"#,
    options(raw)
);

unsafe extern "C" {
    fn dovetail_hamming_bmopa(
        left: *const Vector,
        right: *const [*const Vector; 4],
        vectors: usize,
        output: *mut Tile,
    ) -> u32;
}

// Pack a bounded word range at a time. The zero lane after the final
// listed slice turns the last column of distances into popcounts.
fn pack(
    bits: &PackedBits,
    words: usize,
    list: &[usize],
    start: usize,
    packed: &mut [Vector],
    strip_vectors: usize,
) {
    let live = &bits.words()[..bits.live_words()];
    for (strip, rows) in packed
        .chunks_exact_mut(strip_vectors)
        .zip(list.chunks(LANES))
    {
        // Finish a 4 KiB section before moving on, so successive lanes
        // update cache lines still resident in L1.
        let len = WORDS.min(words - start);
        for (chunk, vectors) in strip[..2 * len].chunks_mut(64).enumerate() {
            for (lane, &index) in rows.iter().enumerate() {
                let first = (index * words + start + chunk * 32).min(live.len());
                let count = (live.len() - first).min(vectors.len() / 2);
                let pairs = vectors.as_chunks_mut::<2>().0;
                for (pair, &word) in pairs.iter_mut().zip(&live[first..first + count]) {
                    pair[0][lane] = word as u32;
                    pair[1][lane] = (word >> 32) as u32;
                }
                for pair in &mut pairs[count..] {
                    pair[0][lane] = 0;
                    pair[1][lane] = 0;
                }
            }
        }
    }
}

pub(super) fn distances(bits: &PackedBits, words: usize, list: &[usize]) -> Option<Counts> {
    let tasks = words.div_ceil(WORDS);
    let workers = crate::sme2::bmopa_workers(tasks)?;
    let blocks = list.len();
    let strips = (blocks + 1).div_ceil(LANES);
    // Keep the stride fixed across tasks, including a short final task,
    // so the unused lanes stay zero when a worker reuses its buffer.
    let strip_vectors = 2 * words.min(WORDS);
    let empty = || -> Counts { (vec![0; blocks * blocks], vec![0; blocks]) };
    let run = |worker: usize| {
        let (mut pairs, mut pops) = empty();
        let mut packed = vec![[0; LANES]; strips * strip_vectors];
        let mut tile = [[0; COLS]; LANES];
        for task in (worker..tasks).step_by(workers) {
            let start = task * WORDS;
            let len = (words - start).min(WORDS);
            pack(bits, words, list, start, &mut packed, strip_vectors);
            let strip = |i: usize| packed[i * strip_vectors..][..2 * len].as_ptr();
            for first in (0..blocks).step_by(LANES) {
                for col in (first..=blocks).step_by(COLS) {
                    // Reuse the final strip for columns outside the matrix.
                    let right: [*const Vector; 4] =
                        std::array::from_fn(|i| strip((col / LANES + i).min(strips - 1)));
                    // SAFETY: bmopa_workers checked SME2 and SME_BI32I32.
                    // The leaf checks this thread's streaming vector length
                    // and SM/ZA state. Every task starts before the input
                    // ends, so len is in 1..=WORDS. Each strip holds at least
                    // 2*len vectors aligned for u32. The exclusive output
                    // holds 16*64 u32s.
                    let ok = unsafe {
                        dovetail_hamming_bmopa(
                            strip(first / LANES),
                            &raw const right,
                            2 * len,
                            &raw mut tile,
                        )
                    };
                    if ok == 0 {
                        return None;
                    }
                    // BMOPA counts matching bits, at most WORDS * 64.
                    let width = (64 * len) as u32;
                    for (i, row) in tile.iter().enumerate().take(blocks - first) {
                        let u = first + i;
                        let end = (col + COLS).min(blocks);
                        for v in col.max(u + 1)..end {
                            pairs[u * blocks + v] += u64::from(width - row[v - col]);
                        }
                        if blocks - col < COLS {
                            pops[u] += u64::from(width - row[blocks - col]);
                        }
                    }
                }
            }
        }
        Some((pairs, pops))
    };
    #[cfg(feature = "parallel")]
    if workers > 1 {
        return (0..workers).into_par_iter().map(run).try_reduce(
            empty,
            |(mut a, mut p), (b, q)| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
                for (x, y) in p.iter_mut().zip(q) {
                    *x += y;
                }
                Some((a, p))
            },
        );
    }
    run(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires macOS BMOPA with 64-byte SVL and inactive SM and ZA on every worker"]
    fn bmopa_matches_scalar_for_partial_strips_and_word_ranges() {
        #[cfg(feature = "parallel")]
        for workers in [1, 2, 3] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            pool.install(|| crate::sme2::with_worker_limit(workers, || check_bmopa(workers)));
        }
        #[cfg(not(feature = "parallel"))]
        crate::sme2::with_worker_limit(1, || check_bmopa(1));
    }

    fn check_bmopa(workers: usize) {
        let width = 2 * WORDS + 3;
        assert_eq!(
            crate::sme2::bmopa_workers(width.div_ceil(WORDS)),
            Some(workers),
            "BMOPA unavailable or worker count capped"
        );
        if workers == 1 {
            check_width(33);
        }
        check_width(width);
    }

    fn check_width(width: usize) {
        let mut data = vec![0; 84 * width];
        let live = 81 * width - 17;
        let mut state = 777_u64;
        for (i, word) in data[..live].iter_mut().enumerate() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *word = match i / width {
                0 => u64::MAX,
                1 => 0,
                _ => state,
            };
        }
        let bits = PackedBits::from_words_zero_above(data, 84 * width * 64, live).unwrap();
        let mut list = vec![80, 83, 0, 1, 80];
        list.extend((2..78).rev());
        for count in [2, 15, 16, 17, 63, 64, 65, list.len()] {
            let indices = &list[..count];
            let (pairs, pops) = distances(&bits, width, indices)
                .expect("a worker declined BMOPA: check thread SVL and SM/ZA state");
            for (i, &a) in indices.iter().enumerate() {
                let row = super::super::block(&bits, a, width);
                let pop: u64 = row.iter().map(|w| u64::from(w.count_ones())).sum();
                assert_eq!(pops[i], pop, "count={count}, i={i}");
                for (j, &b) in indices.iter().enumerate() {
                    let expected: u64 = if i < j {
                        row.iter()
                            .zip(super::super::block(&bits, b, width))
                            .map(|(x, y)| u64::from((x ^ y).count_ones()))
                            .sum()
                    } else {
                        0
                    };
                    assert_eq!(
                        pairs[i * count + j],
                        expected,
                        "count={count}, i={i}, j={j}"
                    );
                }
            }
        }
    }
}
