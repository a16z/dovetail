use super::super::{
    embed_portable, extend, mixed_slot, products_portable, skip_row_portable, SkipAcc, BLOCK_WORDS,
    FIELD_WORDS, MIXED, MIXED_PADDED, PACKS,
};
use super::{avx2, avx512, pclmul, select, Level, LEVEL_VARIABLE};
use crate::primitives::test_rng::Rng;

type Embed = unsafe fn(&[u64; BLOCK_WORDS]) -> [u32; PACKS];
type Products = unsafe fn(&[u32; PACKS], &[u32; PACKS], &[u32; PACKS]) -> [u64; PACKS];
type SkipRow = unsafe fn(&mut SkipAcc, &[[u32; MIXED_PADDED]; 5], [&[u64; FIELD_WORDS]; 5]);

/// The kernels of each level but the portable one.
fn kernels() -> [(Level, Embed, Products, SkipRow); 3] {
    [
        (
            Level::Pclmul,
            pclmul::embed,
            pclmul::products,
            pclmul::skip_row,
        ),
        (Level::Avx2, avx2::embed, avx2::products, avx2::skip_row),
        (
            Level::Avx512,
            avx512::embed,
            avx512::products,
            avx512::skip_row,
        ),
    ]
}

/// Zero, all ones, every single bit of a block position, two alternating patterns, then
/// random words.
fn word_cases(seed: u64) -> Vec<[u64; BLOCK_WORDS]> {
    let mut rng = Rng::new(seed);
    let mut cases = vec![
        [0u64; BLOCK_WORDS],
        [u64::MAX; BLOCK_WORDS],
        [1u64; BLOCK_WORDS],
        [0x5555_5555_5555_5555; BLOCK_WORDS],
        [0xaaaa_aaaa_aaaa_aaaa; BLOCK_WORDS],
    ];
    for bit in 0..64 * BLOCK_WORDS {
        let mut words = [0u64; BLOCK_WORDS];
        words[bit / 64] = 1 << (bit % 64);
        cases.push(words);
    }
    for _ in 0..64 {
        cases.push(std::array::from_fn(|_| rng.next_u64()));
    }
    cases
}

/// Whether `embed` agrees with the portable embedding on every case.
fn embed_agrees(embed: Embed) -> bool {
    word_cases(7741).iter().all(|words| {
        // SAFETY: the callers pass kernels of levels this CPU supports.
        let got = unsafe { embed(words) };
        got == embed_portable(words)
    })
}

/// Packs that are no embedding: every bit of a `u32` in use. The first case is all ones.
fn raw_packs<const N: usize>(rng: &mut Rng, case: usize) -> [u32; N] {
    if case == 0 {
        [u32::MAX; N]
    } else {
        std::array::from_fn(|_| rng.next_u64() as u32)
    }
}

/// Report agreement separately for embedded and raw packs, in that order.
fn products_agree(products: Products) -> [bool; 2] {
    let cases = word_cases(7742);
    let mut rng = Rng::new(7745);
    let embedded = (0..cases.len()).all(|i| {
        let [a, b, c] = [0, 1, 2].map(|k| embed_portable(&cases[(i + 7 * k) % cases.len()]));
        // SAFETY: the callers pass kernels of levels this CPU supports.
        let got = unsafe { products(&a, &b, &c) };
        got == products_portable(&a, &b, &c)
    });
    let raw = (0..128).all(|case| {
        let [a, b, c]: [[u32; PACKS]; 3] = std::array::from_fn(|_| raw_packs(&mut rng, case));
        // SAFETY: the callers pass kernels of levels this CPU supports.
        let got = unsafe { products(&a, &b, &c) };
        got == products_portable(&a, &b, &c)
    });
    [embedded, raw]
}

/// The weights of one row, by class: zero, all ones, each of the four edge bits alone (the
/// low and the top bit of the first and of the second word), five different edge weights
/// in one row, and random ones.
fn weight_cases(rng: &mut Rng, class: usize) -> [[u64; FIELD_WORDS]; 5] {
    match class % 8 {
        0 => [[0; FIELD_WORDS]; 5],
        1 => [[u64::MAX; FIELD_WORDS]; 5],
        2 => [[1, 0]; 5],
        3 => [[0, 1 << 63]; 5],
        4 => [[1 << 63, 0]; 5],
        5 => [[0, 1]; 5],
        6 => [
            [0, 0],
            [u64::MAX, u64::MAX],
            [1, 0],
            [0, 1 << 63],
            [1 << 63, 1],
        ],
        _ => std::array::from_fn(|_| std::array::from_fn(|_| rng.next_u64())),
    }
}

/// Whether `skip_row` leaves what the portable one leaves in both words of every padded
/// slot, over two different rows added to the same accumulator, for every class of
/// [`weight_cases`]. Report embedded and raw rows separately, in that order.
fn skip_rows_agree(skip_row: SkipRow) -> [bool; 2] {
    let mut rng = Rng::new(7743);
    let cases = word_cases(7744);
    let agree = |pair: &[[[u32; MIXED_PADDED]; 5]; 2], class: usize, rng: &mut Rng| {
        let (mut fast, mut slow) = (SkipAcc::new(), SkipAcc::new());
        pair.iter().enumerate().all(|(pass, row)| {
            let weights = weight_cases(rng, class + pass);
            let row_weights = std::array::from_fn(|x| &weights[x]);
            // SAFETY: the callers pass kernels of levels this CPU supports.
            unsafe { skip_row(&mut fast, row, row_weights) };
            skip_row_portable(&mut slow, row, row_weights);
            (0..MIXED_PADDED).all(|slot| fast.get(slot) == slow.get(slot))
        })
    };
    let embedded = (0..cases.len()).step_by(3).all(|i| {
        let pair: [[[u32; MIXED_PADDED]; 5]; 2] = std::array::from_fn(|pass| {
            std::array::from_fn(|k| {
                let mut out = [0u32; MIXED_PADDED];
                extend(
                    &embed_portable(&cases[(i + 5 * pass + 11 * k) % cases.len()]),
                    &mut out,
                );
                out
            })
        });
        agree(&pair, i / 3, &mut rng)
    });
    let raw = (0..64).all(|case| {
        let pair: [[[u32; MIXED_PADDED]; 5]; 2] =
            std::array::from_fn(|pass| std::array::from_fn(|_| raw_packs(&mut rng, case + pass)));
        agree(&pair, case + 1, &mut rng)
    });
    [embedded, raw]
}

#[test]
fn kernels_of_every_supported_level_match_the_portable_ones() {
    let mut checked = 0;
    for (level, embed, products, skip_row) in kernels() {
        if !level.supported() {
            eprintln!("x86_rt: level {} not supported by this CPU", level.name());
            continue;
        }
        let name = level.name();
        assert!(embed_agrees(embed), "embed at {name}");
        assert_eq!(products_agree(products), [true; 2], "products at {name}");
        assert_eq!(skip_rows_agree(skip_row), [true; 2], "skip_row at {name}");
        checked += 1;
    }
    eprintln!("x86_rt: {checked} levels checked against the portable kernels");
    super::check_level_count(checked, 3);
}

/// The portable skip row is not vacuous on the cases: some slot is nonzero.
#[test]
fn the_skip_row_cases_reach_nonzero_sums() {
    let cases = word_cases(7744);
    let row: [[u32; MIXED_PADDED]; 5] = std::array::from_fn(|k| {
        let mut out = [0u32; MIXED_PADDED];
        extend(&embed_portable(&cases[100 + k]), &mut out);
        out
    });
    let weights = [[3u64, 5]; 5];
    let mut acc = SkipAcc::new();
    skip_row_portable(&mut acc, &row, std::array::from_fn(|x| &weights[x]));
    assert!((0..MIXED_PADDED).any(|slot| acc.get(slot) != [0; FIELD_WORDS]));
}

/// A kernel that is wrong in one bit: the last embedding of a block position.
unsafe fn wrong_embed(words: &[u64; BLOCK_WORDS]) -> [u32; PACKS] {
    let mut out = embed_portable(words);
    out[PACKS - 1] ^= 1 << 23;
    out
}

/// A kernel that is wrong in one bit: the last product, and only when it is not zero.
unsafe fn wrong_products(a: &[u32; PACKS], b: &[u32; PACKS], c: &[u32; PACKS]) -> [u64; PACKS] {
    let mut out = products_portable(a, b, c);
    if out[PACKS - 1] != 0 {
        out[PACKS - 1] ^= 1 << 46;
    }
    out
}

/// The last slot the prover reads: the last output of a block position's second group.
const LAST_READ: usize = mixed_slot(1, MIXED - 1);
const _: () = assert!(LAST_READ < MIXED_PADDED - 1);

/// Flip the top bit of the second word of `slot`, where [`SkipAcc::get`] reads it.
fn flip(acc: &mut SkipAcc, slot: usize) {
    acc.0[FIELD_WORDS - 1][2 * (slot / 8) + slot % 2].0[(slot % 8) / 2] ^= 1 << 127;
}

/// A kernel that is wrong in one bit: the top bit of the second word of the last slot the
/// prover reads.
unsafe fn wrong_skip_row(
    acc: &mut SkipAcc,
    e: &[[u32; MIXED_PADDED]; 5],
    weights: [&[u64; FIELD_WORDS]; 5],
) {
    skip_row_portable(acc, e, weights);
    flip(acc, LAST_READ);
}

/// A kernel that is wrong in one bit: the top bit of the second word of the last padded
/// slot, which the prover does not read.
unsafe fn wrong_skip_row_padding(
    acc: &mut SkipAcc,
    e: &[[u32; MIXED_PADDED]; 5],
    weights: [&[u64; FIELD_WORDS]; 5],
) {
    skip_row_portable(acc, e, weights);
    flip(acc, MIXED_PADDED - 1);
}

/// The controls of the comparison above: it fails for a kernel wrong in one bit, and it
/// passes for the portable kernels themselves.
#[test]
fn a_kernel_wrong_in_one_bit_fails_the_comparison() {
    unsafe fn right_embed(words: &[u64; BLOCK_WORDS]) -> [u32; PACKS] {
        embed_portable(words)
    }
    unsafe fn right_products(a: &[u32; PACKS], b: &[u32; PACKS], c: &[u32; PACKS]) -> [u64; PACKS] {
        products_portable(a, b, c)
    }
    unsafe fn right_skip_row(
        acc: &mut SkipAcc,
        e: &[[u32; MIXED_PADDED]; 5],
        weights: [&[u64; FIELD_WORDS]; 5],
    ) {
        skip_row_portable(acc, e, weights);
    }
    assert!(embed_agrees(right_embed));
    assert_eq!(products_agree(right_products), [true; 2]);
    assert_eq!(skip_rows_agree(right_skip_row), [true; 2]);
    assert!(!embed_agrees(wrong_embed));
    // Each half must detect the fault even when the other half already failed.
    assert_eq!(products_agree(wrong_products), [false; 2]);
    assert_eq!(skip_rows_agree(wrong_skip_row), [false; 2]);
    assert_eq!(skip_rows_agree(wrong_skip_row_padding), [false; 2]);
    // Each wrong kernel differs from the portable one in the slot it names and in no other:
    // the first in a slot the prover reads, the second in a padding slot.
    let row = [[u32::MAX; MIXED_PADDED]; 5];
    let weights = [[3u64, 5]; 5];
    let row_weights = std::array::from_fn(|x| &weights[x]);
    let mut right = SkipAcc::new();
    skip_row_portable(&mut right, &row, row_weights);
    for (wrong, at) in [
        (wrong_skip_row as SkipRow, LAST_READ),
        (wrong_skip_row_padding as SkipRow, MIXED_PADDED - 1),
    ] {
        let mut acc = SkipAcc::new();
        // SAFETY: both functions are the portable kernel and a flip of one bit.
        unsafe { wrong(&mut acc, &row, row_weights) };
        let differing: Vec<usize> = (0..MIXED_PADDED)
            .filter(|&slot| acc.get(slot) != right.get(slot))
            .collect();
        assert_eq!(differing, [at]);
    }
}

#[test]
#[should_panic(expected = "DOVETAIL_KECCAK_GKR_KERNELS=nonsense")]
fn unknown_override_panics_in_tests() {
    super::level_for(Some("nonsense"), true);
}

#[test]
fn selection_takes_the_best_supported_level_and_refuses_a_forced_one_it_lacks() {
    let up_to = |top: Level| move |level: Level| (level as usize) <= (top as usize);
    for top in Level::ALL {
        assert_eq!(select(None, up_to(top)), Ok(top));
        for forced in Level::ALL {
            let got = select(Some(forced.name()), up_to(top));
            if (forced as usize) <= (top as usize) {
                assert_eq!(got, Ok(forced));
            } else {
                let error = got.unwrap_err();
                assert!(error.contains(LEVEL_VARIABLE) && error.contains(forced.name()));
            }
        }
    }
    // A CPU with AVX-512 but without GFNI or VPCLMULQDQ does not reach the wide level.
    assert_eq!(
        select(None, |level| level != Level::Avx512),
        Ok(Level::Avx2)
    );
    // AVX2 without a carry-less multiply leaves the portable level only.
    assert_eq!(
        select(None, |level| level == Level::Portable),
        Ok(Level::Portable)
    );
    for name in ["", "AVX2", "avx-512", "native", "auto", "portable "] {
        let fallback = super::level_for(Some(name), false);
        assert_eq!(Ok(fallback), select(None, Level::supported));
        assert!(select(Some(name), |_| true).is_err(), "{name:?}");
    }
    assert!(Level::Portable.supported());
    assert!(select(None, Level::supported).is_ok());
}
