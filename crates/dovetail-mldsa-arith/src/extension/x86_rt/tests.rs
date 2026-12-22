use super::super::{
    inner_product, multiplication_matrix, pair_sums, scale_plane_slices, BaseGroupedSumTask,
    BaseGroupedTask, Ext6, FoldSumTask, FoldTask, FoldedValues, Planes, DEGREE,
};
use super::{at, process, select, Checked, Level, LEVEL_VARIABLE};
use dovetail_mldsa::params::Q;
use std::panic::{catch_unwind, AssertUnwindSafe};

struct Lcg(u64);

impl Lcg {
    fn word(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 11
    }

    /// A residue of a class: zero, the largest, or any.
    fn residue(&mut self, class: usize) -> u32 {
        match class {
            0 => 0,
            1 => Q - 1,
            _ => (self.word() % u64::from(Q)) as u32,
        }
    }

    fn element(&mut self, class: usize) -> Ext6 {
        Ext6(core::array::from_fn(|_| self.residue(class)))
    }

    fn table(&mut self, len: usize, class: usize) -> Planes {
        let elements: Vec<Ext6> = (0..len).map(|_| self.element(class)).collect();
        Planes::from_elements(&elements)
    }
}

fn elements(table: &Planes) -> Vec<Ext6> {
    (0..table.len()).map(|index| table.get(index)).collect()
}

fn add(left: [Ext6; 2], right: [Ext6; 2]) -> [Ext6; 2] {
    [left[0] + right[0], left[1] + right[1]]
}

/// The levels this CPU can run. With `DOVETAIL_REQUIRE_X86_LEVELS=1` a level
/// that cannot run is a failure and not a skip.
fn levels(test: &str) -> Vec<Checked> {
    let found: Vec<Checked> = Level::ALL.into_iter().filter_map(Checked::new).collect();
    println!(
        "x86_rt: tables of elements, {test}: {} levels checked of {}",
        found.len(),
        Level::ALL.len()
    );
    match std::env::var("DOVETAIL_REQUIRE_X86_LEVELS").as_deref() {
        Ok("1") => {
            assert_eq!(
                found.len(),
                Level::ALL.len(),
                "a required x86 level did not run"
            );
        }
        Ok("0") | Err(std::env::VarError::NotPresent) => {}
        _ => panic!("DOVETAIL_REQUIRE_X86_LEVELS must be 0, 1 or unset"),
    }
    found
}

#[test]
fn the_sums_at_every_supported_level_are_the_parents_sums() {
    type PairSums = fn(Checked, &Planes, &Planes, usize, usize) -> [Ext6; 2];

    fn wrong_pair_sums(
        checked: Checked,
        weights: &Planes,
        values: &Planes,
        start: usize,
        end: usize,
    ) -> [Ext6; 2] {
        let mut sums = at::pair_sums(checked, weights, values, start, end);
        // Zero weights give two zeros. Flip one bit of the leading coefficient.
        sums[1].0[DEGREE - 1] ^= 1;
        sums
    }

    let mut lcg = Lcg(0x2930_0001);
    for checked in levels("sums") {
        for class in 0..4 {
            for len in [0_usize, 2, 4, 6, 254, 256, 258, 510, 512, 514, 1030, 2052] {
                let weights = lcg.table(len, class);
                let values = lcg.table(len, class.max(1));
                let half = len / 2;
                let ranges = [
                    (0, half),
                    (0, half / 2),
                    (half / 2, half),
                    (half.min(1), half),
                    (half, half),
                ];
                for (start, end) in ranges {
                    let want = pair_sums(&weights, &values, start, end);
                    let agrees = |kernel: PairSums| {
                        let got = kernel(checked, &weights, &values, start, end);
                        got == want
                    };
                    assert!(
                        agrees(at::pair_sums),
                        "pair sums, {checked:?}, class {class}, {len} cells, {start}..{end}"
                    );
                    if class == 0 && start < end {
                        assert!(!agrees(wrong_pair_sums), "missed a bit at {checked:?}");
                    }
                }
            }
            for len in [0_usize, 1, 3, 255, 256, 257, 513, 1030] {
                let weights = lcg.table(len, class);
                let values = lcg.table(len, class.max(1));
                assert_eq!(
                    at::inner_product(checked, &weights, &values),
                    inner_product(&weights, &values),
                    "inner product, {checked:?}, class {class}, {len} cells"
                );
            }
        }
        // The comparison can fail: other pairs give other sums.
        let weights = lcg.table(1030, 2);
        let values = lcg.table(1030, 2);
        assert_ne!(
            at::pair_sums(checked, &weights, &values, 0, 514),
            pair_sums(&weights, &values, 0, 515)
        );
    }
}

#[test]
fn the_scaling_at_every_supported_level_is_the_parents_scaling() {
    let mut lcg = Lcg(0x2930_0002);
    for checked in levels("scaling") {
        for class in 0..4 {
            for len in [0_usize, 1, 3, 255, 256, 257, 1000] {
                let table = lcg.table(len, class);
                let factor = lcg.element(class.max(1));
                let src: [&[u32]; DEGREE] = core::array::from_fn(|k| &table.planes[k][..]);
                let mut want = Planes::zeroed(len);
                let mut got = Planes::zeroed(len);
                let mut dst = want.planes.each_mut().map(|plane| &mut plane[..]);
                scale_plane_slices(&src, factor, &mut dst);
                let mut dst = got.planes.each_mut().map(|plane| &mut plane[..]);
                at::scale_plane_slices(checked, &src, factor, &mut dst);
                assert_eq!(
                    elements(&got),
                    elements(&want),
                    "scaling, {checked:?}, class {class}, {len} cells"
                );
                if len == 1000 && class >= 1 {
                    // The comparison can fail: another factor gives other words.
                    let mut dst = got.planes.each_mut().map(|plane| &mut plane[..]);
                    at::scale_plane_slices(checked, &src, factor + Ext6::ONE, &mut dst);
                    assert_ne!(elements(&got), elements(&want));
                }
            }
        }
    }
}

fn panics(run: impl FnOnce()) -> bool {
    catch_unwind(AssertUnwindSafe(run)).is_err()
}

/// Six planes of 256 words, plane `short` of them with `cut` words fewer.
/// The words cut off stay in the allocation behind the plane, so a kernel
/// that runs past the plane changes them and does not fault.
fn cut_planes(planes: &mut [[u32; 256]; DEGREE], short: usize, cut: usize) -> [&mut [u32]; DEGREE] {
    let mut index = 0..;
    planes.each_mut().map(|plane| {
        let len = if index.next() == Some(short) {
            256 - cut
        } else {
            256
        };
        &mut plane[..len]
    })
}

#[test]
fn a_short_plane_panics_before_any_write_at_every_supported_level() {
    use super::{PreparedLambda, MODULE_K, RING_DEGREE, WIDE_FOLD};
    /// More than every plane: none is short.
    const NONE: usize = DEGREE;
    let factor = Ext6([3, 1, 4, 1, 5, 9]);
    let polys = [[[1_u32; RING_DEGREE]; MODULE_K]; WIDE_FOLD];
    let lambda = PreparedLambda::new(MODULE_K, &vec![Ext6::ONE; MODULE_K * RING_DEGREE]);
    let lam_fold: [PreparedLambda; WIDE_FOLD] = core::array::from_fn(|_| lambda.scaled(Ext6::ONE));
    for checked in levels("short planes") {
        let scale = |short_src: usize, short_dst: usize, cut: usize| {
            let (mut src, mut dst) = ([[7_u32; 256]; DEGREE], [[Q; 256]; DEGREE]);
            let source = cut_planes(&mut src, short_src, cut).map(|plane| &*plane);
            let mut out = cut_planes(&mut dst, short_dst, cut);
            let refused = panics(|| at::scale_plane_slices(checked, &source, factor, &mut out));
            (refused, dst == [[Q; 256]; DEGREE])
        };
        let fold = |short: usize, cut: usize| {
            let mut dst = [[Q; 256]; DEGREE];
            let mut out = cut_planes(&mut dst, short, cut);
            let refused = panics(|| {
                at::fold_block_wide(checked, &polys, &lam_fold, factor, false, &mut out);
            });
            (refused, dst == [[Q; 256]; DEGREE])
        };
        assert_eq!(scale(NONE, NONE, 0), (false, false), "{checked:?}");
        assert_eq!(fold(NONE, 0), (false, false), "{checked:?}");
        for short in 0..DEGREE {
            for cut in [1, 8, 255, 256] {
                let label = format!("{checked:?}, plane {short} without {cut} words");
                assert_eq!(scale(short, NONE, cut), (true, true), "source, {label}");
                assert_eq!(scale(NONE, short, cut), (true, true), "output, {label}");
                assert_eq!(fold(short, cut), (true, true), "fold of a block, {label}");
            }
        }
    }
}

#[test]
fn a_short_source_of_a_fold_task_panics_at_every_supported_level() {
    const STRIDE: usize = 32;
    const M: usize = 2;
    let weights = [Ext6::ONE; M];
    let base = [1_u32; 2 * M * STRIDE];
    for checked in levels("short sources") {
        let grouped = |cut: usize| {
            let mut out = [[0_u32; 2 * STRIDE]; DEGREE];
            panics(|| {
                let task = BaseGroupedTask {
                    src: &base[cut..],
                    out: out.each_mut().map(|plane| &mut plane[..]),
                    stride: STRIDE,
                    weights,
                };
                at::grouped_task(checked, task);
            })
        };
        let grouped_sum = |cut_lo: usize, cut_hi: usize| {
            let mut out = [[[0_u32; 2 * STRIDE]; DEGREE]; 2];
            let table = [1_u32; 2 * STRIDE];
            panics(|| {
                let [out_lo, out_hi] = &mut out;
                let task = BaseGroupedSumTask {
                    src_lo: &base[cut_lo..],
                    src_hi: &base[cut_hi..],
                    out_lo: out_lo.each_mut().map(|plane| &mut plane[..]),
                    out_hi: out_hi.each_mut().map(|plane| &mut plane[..]),
                    w_lo: [&table; DEGREE],
                    w_hi: [&table; DEGREE],
                    stride: STRIDE,
                    weights,
                };
                let _ = at::grouped_sum_task(checked, task);
            })
        };
        // The cut sources of a fold of residues: a low one, a high one, and
        // one plane of the output.
        let residues = |cuts: [usize; 3]| {
            let mut lower = [[[1_u32; STRIDE]; DEGREE]; 2];
            let mut out = [[[0_u32; STRIDE]; DEGREE]; 2];
            let upper = [1_u32; STRIDE];
            panics(|| {
                let mut out = out
                    .each_mut()
                    .map(|planes| planes.each_mut().map(|plane| &mut plane[..]));
                let last = core::mem::take(&mut out[1][DEGREE - 1]);
                out[1][DEGREE - 1] = &mut last[cuts[2]..];
                let task = FoldSumTask {
                    weights: lower
                        .each_mut()
                        .map(|planes| planes.each_mut().map(|plane| (&mut plane[..], &upper[..]))),
                    values: FoldedValues::Base {
                        low: [&upper, &upper[cuts[0]..]],
                        high: [&upper, &upper[cuts[1]..]],
                        out,
                        challenge: Ext6::ONE,
                    },
                    matrix: multiplication_matrix(Ext6::ONE),
                };
                let _ = at::fold_sum_task(checked, task);
            })
        };
        assert!(!grouped(0) && !grouped_sum(0, 0) && !residues([0; 3]));
        for cut in [1, 8, STRIDE] {
            assert!(grouped(cut), "{checked:?} without {cut} words");
            assert!(grouped_sum(cut, 0), "{checked:?} without {cut} low words");
            assert!(grouped_sum(0, cut), "{checked:?} without {cut} high words");
            for source in 0..3 {
                let mut cuts = [0; 3];
                cuts[source] = cut;
                assert!(residues(cuts), "{checked:?}, cuts {cuts:?}");
            }
        }
    }
}

#[test]
fn the_folds_at_every_supported_level_are_the_parents_folds() {
    let mut lcg = Lcg(0x2930_0003);
    for checked in levels("folds") {
        for class in 0..4 {
            for len in [2_usize, 4, 6, 510, 512, 514, 1028] {
                for cells in [1_usize, 3, 256, 257, 4096] {
                    let table = lcg.table(len, class);
                    let challenge = lcg.element(class.max(1));
                    let (mut want, mut got) = (table.clone(), table.clone());
                    want.fold_with(challenge, cells, |tasks| {
                        tasks.into_iter().for_each(FoldTask::run);
                    });
                    got.fold_with(challenge, cells, |tasks| {
                        for task in tasks {
                            at::fold_task(checked, task);
                        }
                    });
                    assert_eq!(
                        elements(&got),
                        elements(&want),
                        "fold, {checked:?}, class {class}, {len} cells in tasks of {cells}"
                    );
                }
            }
        }
        // The comparison can fail: another challenge gives another table.
        let table = lcg.table(514, 2);
        let challenge = lcg.element(2);
        let (mut want, mut got) = (table.clone(), table);
        want.fold_with(challenge, 256, |tasks| {
            tasks.into_iter().for_each(FoldTask::run);
        });
        got.fold_with(challenge + Ext6::ONE, 256, |tasks| {
            for task in tasks {
                at::fold_task(checked, task);
            }
        });
        assert_ne!(elements(&got), elements(&want));
    }
}

#[test]
fn the_folds_with_sums_at_every_supported_level_are_the_parents() {
    let mut lcg = Lcg(0x2930_0004);
    for checked in levels("folds with sums") {
        for class in 0..4 {
            for len in [4_usize, 8, 508, 512, 516, 1032, 2056] {
                for cells in [1_usize, 3, 128, 129, 256, 300] {
                    let weights = lcg.table(len, class);
                    let values = lcg.table(len, class.max(1));
                    let challenge = lcg.element(class.max(1));
                    let (mut w0, mut v0) = (weights.clone(), values.clone());
                    let (mut w1, mut v1) = (weights.clone(), values.clone());
                    let want = w0.fold_sum_with(&mut v0, challenge, cells, |tasks| {
                        tasks
                            .into_iter()
                            .map(FoldSumTask::run)
                            .fold([Ext6::ZERO; 2], add)
                    });
                    let got = w1.fold_sum_with(&mut v1, challenge, cells, |tasks| {
                        tasks
                            .into_iter()
                            .map(|task| at::fold_sum_task(checked, task))
                            .fold([Ext6::ZERO; 2], add)
                    });
                    let label =
                        format!("{checked:?}, class {class}, {len} cells in tasks of {cells}");
                    assert_eq!(got, want, "sums of a fold, {label}");
                    assert_eq!(elements(&w1), elements(&w0), "weights, {label}");
                    assert_eq!(elements(&v1), elements(&v0), "values, {label}");

                    let base: Vec<u32> = (0..len).map(|_| lcg.residue(class)).collect();
                    let (mut w0, mut w1) = (weights.clone(), weights);
                    let (out0, want) = w0.fold_sum_base_with(&base, challenge, cells, |tasks| {
                        tasks
                            .into_iter()
                            .map(FoldSumTask::run)
                            .fold([Ext6::ZERO; 2], add)
                    });
                    let (out1, got) = w1.fold_sum_base_with(&base, challenge, cells, |tasks| {
                        tasks
                            .into_iter()
                            .map(|task| at::fold_sum_task(checked, task))
                            .fold([Ext6::ZERO; 2], add)
                    });
                    assert_eq!(got, want, "sums of a fold of residues, {label}");
                    assert_eq!(elements(&w1), elements(&w0), "weights, {label}");
                    assert_eq!(elements(&out1), elements(&out0), "folded, {label}");
                }
            }
        }
    }
}

fn grouped<const M: usize>(checked: Checked, lcg: &mut Lcg, class: usize) {
    for stride in [1_usize, 255, 256, 300] {
        for blocks in [1_usize, 2, 6] {
            let base: Vec<u32> = (0..M * blocks * stride)
                .map(|_| lcg.residue(class))
                .collect();
            let factors: [Ext6; M] = core::array::from_fn(|_| lcg.element(class.max(1)));
            let label = format!("{checked:?}, class {class}, M {M}, {blocks} of {stride}");
            let want = Planes::folded_base_grouped(&base, stride, factors, 512, |tasks| {
                tasks.into_iter().for_each(BaseGroupedTask::run);
            });
            let got = Planes::folded_base_grouped(&base, stride, factors, 512, |tasks| {
                for task in tasks {
                    at::grouped_task(checked, task);
                }
            });
            assert_eq!(elements(&got), elements(&want), "grouped fold, {label}");
            if blocks >= 2 {
                let weights = lcg.table(blocks * stride, class.max(1));
                let (table0, want) = Planes::fold_base_grouped_sum_with(
                    &weights,
                    &base,
                    stride,
                    factors,
                    512,
                    |tasks| {
                        tasks
                            .into_iter()
                            .map(BaseGroupedSumTask::run)
                            .fold([Ext6::ZERO; 2], add)
                    },
                );
                let (table1, got) = Planes::fold_base_grouped_sum_with(
                    &weights,
                    &base,
                    stride,
                    factors,
                    512,
                    |tasks| {
                        tasks
                            .into_iter()
                            .map(|task| at::grouped_sum_task(checked, task))
                            .fold([Ext6::ZERO; 2], add)
                    },
                );
                assert_eq!(got, want, "sums of a grouped fold, {label}");
                assert_eq!(elements(&table1), elements(&table0), "table, {label}");
            }
        }
    }
}

#[test]
fn the_grouped_folds_at_every_supported_level_are_the_parents() {
    let mut lcg = Lcg(0x2930_0005);
    for checked in levels("grouped folds") {
        for class in 0..4 {
            grouped::<1>(checked, &mut lcg, class);
            grouped::<3>(checked, &mut lcg, class);
            grouped::<4>(checked, &mut lcg, class);
        }
    }
}

/// The value at `x` of the cubic with these coefficients, modulo `q`.
fn cubic(coefficients: [u32; 4], x: u64) -> u32 {
    let q = u64::from(Q);
    let mut value = 0_u64;
    for coefficient in coefficients.into_iter().rev() {
        value = (value * x + u64::from(coefficient)) % q;
    }
    value as u32
}

#[test]
fn the_differences_of_the_wide_round_step_a_cubic_at_every_supported_level() {
    use super::{RING_DEGREE, WIDE_FOLD};
    let mut lcg = Lcg(0x2930_0006);
    for checked in levels("backward differences") {
        for class in 0..4 {
            let cubics: Vec<[u32; 4]> = (0..RING_DEGREE)
                .map(|_| core::array::from_fn(|_| lcg.residue(class)))
                .collect();
            let mut table = [[0_u32; RING_DEGREE]; WIDE_FOLD];
            for (x, row) in table.iter_mut().enumerate() {
                for (word, &coefficients) in row.iter_mut().zip(&cubics) {
                    *word = cubic(coefficients, x as u64);
                }
            }
            at::init_backward_diffs(checked, &mut table);
            for x in 4_u64..12 {
                at::step_backward_diffs(checked, &mut table);
                let want: Vec<u32> = cubics.iter().map(|&c| cubic(c, x)).collect();
                assert_eq!(
                    table[WIDE_FOLD - 1].as_slice(),
                    want.as_slice(),
                    "the value at {x}, {checked:?}, class {class}"
                );
                if class >= 2 {
                    // The comparison can fail: the value at another point differs.
                    let other: Vec<u32> = cubics.iter().map(|&c| cubic(c, x + 1)).collect();
                    assert_ne!(table[WIDE_FOLD - 1].as_slice(), other.as_slice());
                }
            }
        }
    }
}

#[test]
fn the_fold_of_a_block_of_the_wide_round_agrees_at_every_supported_level() {
    use super::{PreparedLambda, MODULE_K, RING_DEGREE, WIDE_FOLD};
    let mut lcg = Lcg(0x2930_0007);
    let reference = Checked::new(Level::Portable).expect("the portable level");
    for checked in levels("fold of a block") {
        for class in 0..5 {
            let lambda: Vec<Ext6> = (0..MODULE_K * RING_DEGREE)
                .map(|_| lcg.element(class.clamp(1, 2)))
                .collect();
            let prepared = PreparedLambda::new(MODULE_K, &lambda);
            let lam_fold: [PreparedLambda; WIDE_FOLD] =
                core::array::from_fn(|_| prepared.scaled(lcg.element(class.clamp(1, 2))));
            // Class 4: every word at the bound the fold admits, below `2^24`.
            let polys: [[[u32; RING_DEGREE]; MODULE_K]; WIDE_FOLD] = core::array::from_fn(|_| {
                core::array::from_fn(|_| {
                    core::array::from_fn(|_| {
                        if class == 4 {
                            (1_u32 << 24) - 1
                        } else {
                            lcg.residue(class)
                        }
                    })
                })
            });
            for negate in [false, true] {
                let scale = lcg.element(class.clamp(1, 2));
                let mut want = Planes::zeroed(RING_DEGREE);
                let mut got = Planes::zeroed(RING_DEGREE);
                let mut dst = want.planes.each_mut().map(|plane| &mut plane[..]);
                at::fold_block_wide(reference, &polys, &lam_fold, scale, negate, &mut dst);
                let mut dst = got.planes.each_mut().map(|plane| &mut plane[..]);
                at::fold_block_wide(checked, &polys, &lam_fold, scale, negate, &mut dst);
                assert_eq!(
                    elements(&got),
                    elements(&want),
                    "fold of a block, {checked:?}, class {class}, negate {negate}"
                );
                if class >= 1 {
                    // The comparison can fail: the other sign gives other words.
                    let mut dst = got.planes.each_mut().map(|plane| &mut plane[..]);
                    at::fold_block_wide(checked, &polys, &lam_fold, scale, !negate, &mut dst);
                    assert_ne!(elements(&got), elements(&want));
                }
            }
        }
    }
}

#[test]
#[should_panic(expected = "DOVETAIL_MLDSA_NATIVE_KERNELS=nonsense")]
fn unknown_override_panics_in_tests() {
    super::level_for(Some("nonsense"), true);
}

#[test]
fn a_selection_is_the_best_supported_level_or_the_forced_one() {
    assert_eq!(select(None, |_| true), Ok(Level::Avx512));
    assert_eq!(
        select(None, |level| level != Level::Avx512),
        Ok(Level::Avx2)
    );
    assert_eq!(
        select(None, |level| level == Level::Portable),
        Ok(Level::Portable)
    );
    assert_eq!(select(None, |_| false), Ok(Level::Portable));
    for level in Level::ALL {
        assert_eq!(select(Some(level.name()), |_| true), Ok(level));
        if level != Level::Portable {
            let refused = select(Some(level.name()), |asked| asked == Level::Portable);
            assert!(refused.is_err_and(|text| {
                text.contains(LEVEL_VARIABLE) && text.contains("lacks a feature")
            }));
        }
    }
    for name in ["", "AVX512", "avx-512", "pclmul", "bogus", "portable "] {
        let fallback = super::level_for(Some(name), false);
        assert_eq!(Ok(fallback), select(None, Level::supported));
        let refused = select(Some(name), |_| true);
        assert!(refused
            .is_err_and(|text| { text.contains(LEVEL_VARIABLE) && text.contains("not one of") }));
    }
}

#[test]
fn the_level_of_the_process_is_the_selection_and_is_supported() {
    let forced = std::env::var(LEVEL_VARIABLE).ok();
    let level = process().level();
    assert_eq!(Ok(level), select(forced.as_deref(), Level::supported));
    assert!(level.supported());
    assert_eq!(Checked::new(level), Some(process()));
    println!("x86_rt: tables of elements, process level {}", level.name());
}
