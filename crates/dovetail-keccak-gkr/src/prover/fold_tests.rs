use super::*;
use crate::primitives::test_rng::Rng;

/// The fold of every pair of rows of `src`, with the sums over every pair written.
fn fold_every_row(
    round: &Round,
    src: &[u64],
    dst: &mut [u64],
    rho: F,
    eq: &[F],
    one: One,
) -> (F, F, F) {
    let rows = src.len() / (2 * ROW);
    if rows == 1 {
        let (dst0, dst1) = dst[..ROW].split_at_mut(BITS);
        let (lo0, lo1) = src[..ROW].split_at(BITS);
        let (hi0, hi1) = src[ROW..2 * ROW].split_at(BITS);
        std_gf128::fold_row_planes((dst0, dst1), (lo0, lo1), (hi0, hi1), rho, BITS);
        return (F::ZERO, F::ZERO, F::ZERO);
    }
    let mut sums = RoundSums::default();
    for (t, pair) in dst.as_chunks_mut::<{ 2 * ROW }>().0.iter_mut().enumerate() {
        for (half, out) in pair.as_chunks_mut::<ROW>().0.iter_mut().enumerate() {
            let quad = &src[(4 * t + 2 * half) * ROW..][..2 * ROW];
            let (dst0, dst1) = out.split_at_mut(BITS);
            let (lo0, lo1) = quad[..ROW].split_at(BITS);
            let (hi0, hi1) = quad[ROW..2 * ROW].split_at(BITS);
            std_gf128::fold_row_planes((dst0, dst1), (lo0, lo1), (hi0, hi1), rho, BITS);
        }
        round.add_pair(&mut sums, &pair[..], eq[t], one);
    }
    round.finish(&sums)
}

fn random_words(rng: &mut Rng, n: usize) -> Vec<u64> {
    (0..n).map(|_| rng.next_u64()).collect()
}

#[test]
fn rows_read_are_whole_tasks_at_least_one_and_within_the_table() {
    for (data, rows, expected) in [
        (0, 2, 2),
        (1, 2, 2),
        (2, 2, 2),
        (0, 4, 4),
        (0, 1024, 4),
        (1, 1024, 4),
        (4, 1024, 4),
        (5, 1024, 8),
        (14, 16, 16),
        (896, 1024, 896),
        (898, 1024, 900),
        (1022, 1024, 1024),
        (1024, 1024, 1024),
    ] {
        assert_eq!(read_rows(data, rows), expected, "{data} of {rows}");
    }
}

/// A table whose rows from `data` on hold no data is folded down to one row twice: by
/// [`Round::fold`], on tables whose rows past those it reads hold arbitrary words, and by
/// the fold of every row, on tables whose rows without data are all zero. The round values
/// of every fold and every row that may hold data must agree, and so must the last row.
#[test]
fn folds_of_the_rows_read_match_folds_of_every_row() {
    let mut rng = Rng::new(2903);
    let s = rng.ext();
    let claim = Claim {
        value: F::ZERO,
        mu: [F::ZERO; crate::rmfe::PACK],
        point: vec![],
        weights: rng.ext_vec(BITS),
    };
    let round = Round::new(&claim, s, rng.ext());
    for total in [2usize, 4, 8, 16, 32] {
        let mut counts = vec![0, 1, 2, 3, 5, 6, 7, 14, total - 2, total - 1, total];
        counts.retain(|&data| data <= total);
        for (case, &first) in counts.iter().enumerate() {
            let one = [One::Direct, One::Derived][case % 2];
            let context = format!("{first} rows with data of {total}");
            // The rows with data, then zero rows as far as the fold reads, then arbitrary
            // words; the reference table has zero rows after its data.
            let mut src = random_words(&mut rng, total * ROW);
            src[first * ROW..read_rows(first, total) * ROW].fill(0);
            let mut every = src.clone();
            every[first * ROW..].fill(0);
            let (mut data, mut rows) = (first, total);
            while rows > 1 {
                let rho = rng.ext();
                let eq = rng.ext_vec((rows / 4).max(1));
                let mut dst = random_words(&mut rng, rows / 2 * ROW);
                let mut every_dst = random_words(&mut rng, rows / 2 * ROW);
                let (values, folded) = round.fold(&src, &mut dst, data, rho, &eq, one);
                let expected = fold_every_row(&round, &every, &mut every_dst, rho, &eq, one);
                assert_eq!(values, expected, "{context}, {rows} rows");
                if rows > 2 {
                    assert!(
                        folded >= data.div_ceil(2) && folded <= rows / 2,
                        "{context}"
                    );
                    let read = read_rows(folded, rows / 2);
                    assert_eq!(dst[..folded * ROW], every_dst[..folded * ROW], "{context}");
                    assert!(dst[folded * ROW..read * ROW].iter().all(|&word| word == 0));
                    assert!(every_dst[folded * ROW..].iter().all(|&word| word == 0));
                } else {
                    assert_eq!(dst, every_dst, "{context}");
                }
                (src, every, data, rows) = (dst, every_dst, folded, rows / 2);
            }
        }
    }
}

#[test]
fn read_rows4_covers_whole_16_row_tasks_within_the_table() {
    for (data, rows, expected) in [
        (0, 4, 4),
        (4, 4, 4),
        (0, 8, 8),
        (4, 8, 8),
        (0, 64, 16),
        (4, 64, 16),
        (16, 64, 16),
        (17, 64, 32),
        (60, 64, 64),
        (64, 64, 64),
    ] {
        assert_eq!(read_rows4(data, rows), expected, "{data} of {rows}");
    }
}

#[test]
fn fold4_on_partial_tables_matches_folding_every_row() {
    let mut rng = Rng::new(2909);
    let s = rng.ext();
    let claim = Claim {
        value: F::ZERO,
        mu: [F::ZERO; crate::rmfe::PACK],
        point: vec![],
        weights: rng.ext_vec(BITS),
    };
    let round = Round::new(&claim, s, rng.ext());
    for total in [4usize, 8, 16, 32, 64] {
        let mut counts = vec![0, 4, 8, 12, 16, 20, total - 4, total];
        counts.retain(|&data| data <= total);
        for (case, &first) in counts.iter().enumerate() {
            let need_fourth = case % 2 == 0;
            let one = [One::Direct, One::Derived][case % 2];
            let context = format!("{first} rows with data of {total}");
            let mut src = random_words(&mut rng, total * ROW);
            src[first * ROW..read_rows4(first, total) * ROW].fill(0);
            let mut every = src.clone();
            every[first * ROW..].fill(0);
            let (mut data, mut rows) = (first, total);
            while rows >= 4 {
                let rho0 = rng.ext();
                let rho1 = rng.ext();
                let w = [
                    rho0 * (F::ONE + rho1),
                    (F::ONE + rho0) * rho1,
                    rho0 * rho1,
                ];
                let next_rows = rows / 4;
                let eq = rng.ext_vec((next_rows / 4).max(1));
                let mut dst = random_words(&mut rng, next_rows * ROW);
                let mut every_dst = random_words(&mut rng, next_rows * ROW);
                let (out, folded) = round.fold4(&src, &mut dst, data, w, &eq, need_fourth, one);
                let (expected, _) =
                    round.fold4(&every, &mut every_dst, rows, w, &eq, need_fourth, one);
                match (out, expected) {
                    (Fold4Out::Quad(a), Fold4Out::Quad(b)) => assert_eq!(a, b, "{context}, {rows}"),
                    (Fold4Out::Pair(a), Fold4Out::Pair(b)) => assert_eq!(a, b, "{context}, {rows}"),
                    (Fold4Out::Final, Fold4Out::Final) => {}
                    _ => panic!("mismatched Fold4Out variant for {context}, {rows}"),
                }
                if next_rows >= 4 {
                    let read = read_rows4(folded, next_rows);
                    assert_eq!(dst[..folded * ROW], every_dst[..folded * ROW], "{context}");
                    assert!(dst[folded * ROW..read * ROW].iter().all(|&word| word == 0));
                    assert!(every_dst[folded * ROW..].iter().all(|&word| word == 0));
                } else {
                    assert_eq!(dst, every_dst, "{context}");
                }
                (src, every, data, rows) = (dst, every_dst, folded, next_rows);
            }
        }
    }
}
