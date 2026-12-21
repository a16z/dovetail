// SPDX-License-Identifier: MIT OR Apache-2.0
//! Population counts for a baseline x86-64 prover.

use super::{row_counts_portable, LIFT_TERMS};
use dovetail_keccak_gkr::x86_counts::RowCounter;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::sync::OnceLock;

const VARIABLE: &str = "DOVETAIL_PARITY_KERNELS";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Level {
    Portable,
    Popcnt,
    Avx2,
    Avx512,
}

impl Level {
    const ALL: [Self; 4] = [Self::Portable, Self::Popcnt, Self::Avx2, Self::Avx512];

    fn name(self) -> &'static str {
        match self {
            Self::Portable => "portable",
            Self::Popcnt => "popcnt",
            Self::Avx2 => "avx2",
            Self::Avx512 => "avx512",
        }
    }

    fn kernel(self) -> Option<RowCounter> {
        match self {
            Self::Portable => Some(RowCounter::portable(row_counts_portable)),
            Self::Popcnt => RowCounter::popcnt(),
            Self::Avx2 => RowCounter::avx2(),
            Self::Avx512 => RowCounter::avx512(),
        }
    }
}

fn select(forced: Option<&str>, supported: impl Fn(Level) -> bool) -> Result<Level, String> {
    let Some(name) = forced else {
        return Ok(Level::ALL
            .into_iter()
            .rev()
            .find(|&level| supported(level))
            .unwrap_or(Level::Portable));
    };
    let Some(level) = Level::ALL.into_iter().find(|level| level.name() == name) else {
        return Err(format!(
            "{VARIABLE}={name}: expected portable, popcnt, avx2 or avx512"
        ));
    };
    if !supported(level) {
        return Err(format!("{VARIABLE}={name}: unsupported on this CPU"));
    }
    Ok(level)
}

fn level_for(forced: Option<&str>, strict: bool) -> Level {
    let supported = |level: Level| level.kernel().is_some();
    match select(forced, supported) {
        Ok(level) => level,
        Err(error) if strict => panic!("{error}"),
        Err(_) => select(None, supported).unwrap_or(Level::Portable),
    }
}

fn counter() -> RowCounter {
    static KERNEL: OnceLock<RowCounter> = OnceLock::new();
    *KERNEL.get_or_init(|| {
        let value = std::env::var_os(VARIABLE);
        let forced = value.as_deref().map(std::ffi::OsStr::to_string_lossy);
        let level = level_for(forced.as_deref(), cfg!(test));
        level.kernel().expect("checked row counter")
    })
}

pub(super) fn fill_rows(bits: &[u64], row_words: usize, masks: &[u64], counts: &mut [u32]) {
    const ROW_BATCH: usize = 4;
    if bits.is_empty() || row_words == 0 {
        counts.fill(0);
        return;
    }
    let kernel = counter();
    #[cfg(feature = "parallel")]
    counts
        .par_chunks_mut(ROW_BATCH * LIFT_TERMS)
        .zip(bits.par_chunks(ROW_BATCH * row_words))
        .for_each(|(out, rows)| kernel.count_batch(rows, row_words, masks, out, LIFT_TERMS));
    #[cfg(not(feature = "parallel"))]
    counts
        .chunks_mut(ROW_BATCH * LIFT_TERMS)
        .zip(bits.chunks(ROW_BATCH * row_words))
        .for_each(|(out, rows)| kernel.count_batch(rows, row_words, masks, out, LIFT_TERMS));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "DOVETAIL_PARITY_KERNELS=nonsense")]
    fn unknown_override_panics_in_tests() {
        level_for(Some("nonsense"), true);
    }

    #[test]
    fn selection_checks_forced_and_partial_sets() {
        for bits in 0u8..8 {
            let supported =
                |level: Level| level == Level::Portable || (bits << 1) & (1 << level as u8) != 0;
            let expected = if bits & 4 != 0 {
                Level::Avx512
            } else if bits & 2 != 0 {
                Level::Avx2
            } else if bits & 1 != 0 {
                Level::Popcnt
            } else {
                Level::Portable
            };
            assert_eq!(select(None, supported), Ok(expected));
            for level in Level::ALL {
                let result = select(Some(level.name()), supported);
                if supported(level) {
                    assert_eq!(result, Ok(level));
                } else {
                    let error = result.unwrap_err();
                    assert!(error.contains(VARIABLE) && error.contains(level.name()));
                }
            }
        }
        for name in ["", "native", "POPCNT", "avx-512", "pclmul", "avx2 "] {
            let fallback = level_for(Some(name), false);
            assert_eq!(Ok(fallback), select(None, |l| l.kernel().is_some()));
            assert!(select(Some(name), |_| true).is_err());
        }
    }

    fn agrees(kernel: RowCounter) -> bool {
        let mut state = 0xa173_274e_f05b_c821_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for n in [
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            15,
            16,
            17,
            31,
            32,
            63,
            64,
            123,
            124,
            125,
            128,
            247,
            248,
            249,
            512,
            513,
            1 << 18,
        ] {
            let m = if n > 513 { 3 } else { LIFT_TERMS };
            // One offset word, complete masks and (when possible) a partial mask.
            let mut masks = vec![0; 1 + m * n + (n - 1)];
            for (i, mask) in masks[1..].chunks_exact_mut(n).enumerate() {
                for word in mask {
                    *word = match i {
                        0 => 0,
                        1 => u64::MAX,
                        2 => 0xaaaa_aaaa_aaaa_aaaa,
                        3 => 1 << 63,
                        _ => next(),
                    };
                }
            }
            let mut words = vec![0; n + 1];
            for case in 0..5 {
                for (j, word) in words[1..].iter_mut().enumerate() {
                    *word = match case {
                        0 => 0,
                        1 => u64::MAX,
                        2 => 0x5555_5555_5555_5555,
                        3 => u64::from(j == n - 1) << 63,
                        _ => next(),
                    };
                }
                let mut expected = vec![u32::MAX; m + 1];
                let mut got = expected.clone();
                row_counts_portable(&words[1..], &masks[1..], &mut expected);
                kernel.count(&words[1..], &masks[1..], &mut got);
                if got != expected {
                    return false;
                }
            }
        }
        true
    }

    #[test]
    fn every_supported_counter_matches_and_an_omitted_tail_fails() {
        fn missed_tail(row: &[u64], masks: &[u64], out: &mut [u32]) {
            row_counts_portable(row, masks, out);
            if row.len() == 125 && row[124] >> 63 != 0 {
                out[1] -= 1;
            }
        }
        assert!(!agrees(RowCounter::portable(missed_tail)));
        let mut checked = 0;
        for level in Level::ALL.into_iter().skip(1) {
            if let Some(kernel) = level.kernel() {
                assert!(agrees(kernel), "{}", level.name());
                checked += 1;
            } else {
                eprintln!("unsupported parity level {}", level.name());
            }
        }
        eprintln!("parity: {checked} levels checked");
        match std::env::var("DOVETAIL_REQUIRE_X86_LEVELS").as_deref() {
            Ok("1") => assert_eq!(checked, 3, "a required parity level did not run"),
            Ok("0") | Err(std::env::VarError::NotPresent) => {}
            _ => panic!("DOVETAIL_REQUIRE_X86_LEVELS must be 0, 1 or unset"),
        }
    }

    #[test]
    fn process_fill_keeps_row_order_and_the_unwritten_suffix() {
        let masks: Vec<_> = (0..9 * LIFT_TERMS).map(|i| 1u64 << (i % 64)).collect();
        let bits: Vec<_> = (0..45).map(|i| 1u64 << (i % 64)).collect();
        for rows in [0, 1, 2, 3, 5] {
            let mut got = vec![0; 6 * LIFT_TERMS];
            let mut expected = got.clone();
            for (row, out) in bits[..9 * rows]
                .as_chunks::<9>()
                .0
                .iter()
                .zip(expected.as_chunks_mut::<LIFT_TERMS>().0)
            {
                row_counts_portable(row, &masks, out);
            }
            fill_rows(&bits[..9 * rows], 9, &masks, &mut got[..rows * LIFT_TERMS]);
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn count_batch_matches_portable_across_row_and_mask_edges() {
        let mut state = 0x3c6e_f372_fe94_f82b_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut checked = 0;
        for level in Level::ALL {
            let Some(kernel) = level.kernel() else {
                continue;
            };
            checked += 1;
            for &row_words in &[1, 3, 4, 15, 16, 63, 64, 65] {
                for &num_rows in &[0, 1, 3, 4, 5, 15, 16, 17] {
                    let bits: Vec<u64> = (0..num_rows * row_words).map(|_| next()).collect();
                    for &num_masks in &[0, 1, 3, 4, 5, 15, 16, 17, LIFT_TERMS] {
                        if row_words > 16 && num_masks > 5 && num_masks < LIFT_TERMS {
                            continue;
                        }
                        let masks: Vec<u64> = (0..num_masks * row_words).map(|_| next()).collect();
                        let mut expected = vec![0_u32; num_rows * num_masks];
                        for r in 0..num_rows {
                            let row = &bits[r * row_words..(r + 1) * row_words];
                            row_counts_portable(
                                row,
                                &masks,
                                &mut expected[r * num_masks..(r + 1) * num_masks],
                            );
                        }
                        let mut got = vec![u32::MAX; num_rows * num_masks];
                        kernel.count_batch(&bits, row_words, &masks, &mut got, num_masks);
                        assert_eq!(
                            got,
                            expected,
                            "level={} row_words={row_words} num_rows={num_rows} num_masks={num_masks}",
                            level.name()
                        );
                    }
                }
            }
        }
        if matches!(
            std::env::var("DOVETAIL_REQUIRE_X86_LEVELS").as_deref(),
            Ok("1")
        ) {
            assert_eq!(checked, 4, "all 4 x86 levels should run batch parity");
        }
    }
}
