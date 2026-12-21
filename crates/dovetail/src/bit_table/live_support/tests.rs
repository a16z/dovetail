use super::super::{
    claims,
    layout::{self, mldsa44},
};
use super::super::{claims::eq_table_lsb, layout::HashSchedule, set_roster::set_roster};
use super::*;
use core::ops::Range;
use dovetail_mldsa::ParameterSet;
use dovetail_proof::field::{Ext2, Fp};
use jolt_field::{One, Ring, Zero};

const FAMILIES: [F1Family; 5] = [
    F1Family::Response,
    F1Family::Low,
    F1Family::Sign,
    F1Family::Hint,
    F1Family::Tuple,
];

// Six cuts delimit the five F1 spans.
// The F2 prefix has k * high_planes slices, with 256 packed bits per slice.
struct Expected {
    cuts: [usize; 6],
    f2_end: usize,
    late: usize,
}

fn expected(set: ParameterSet) -> Expected {
    match set {
        ParameterSet::MlDsa44 => Expected {
            cuts: [117, 189, 257, 261, 265, 269],
            f2_end: 24,
            late: 282,
        },
        ParameterSet::MlDsa65 => Expected {
            cuts: [130, 230, 338, 344, 350, 356],
            f2_end: 24,
            late: 382,
        },
        ParameterSet::MlDsa87 => Expected {
            cuts: [164, 304, 448, 456, 464, 472],
            f2_end: 32,
            late: 498,
        },
    }
}

fn f1_slices(r: &SetRoster, family: F1Family) -> impl Iterator<Item = usize> + '_ {
    (0..r.f1_modules(family))
        .flat_map(move |j| (0..r.f1_planes(family)).map(move |p| r.f1_slice(family, j, p)))
}

fn f2_cells(r: &SetRoster) -> impl Iterator<Item = (usize, usize)> + '_ {
    (0..r.f2_modules()).flat_map(move |j| {
        (0..RING_COEFFICIENTS)
            .flat_map(move |i| (0..r.high_planes).map(move |p| r.f2_cell(j, i, p)))
    })
}

fn first_foreign(mut slices: impl Iterator<Item = usize>, allowed: Range<usize>) -> Option<usize> {
    slices.find(|s| !allowed.contains(s))
}

fn first_late(r: &SetRoster) -> Option<usize> {
    FAMILIES
        .into_iter()
        .flat_map(|family| f1_slices(r, family))
        .chain(f2_cells(r).map(|(s, _)| s))
        .find(|&s| r.is_late(s))
}

type Visit = (WeightRow, usize, (usize, usize));

fn visited(support: &LiveAddresses<impl ParamSet>, family: WeightFamily) -> Vec<Visit> {
    let mut visits = Vec::new();
    support.visit(family, |row, index, cell| visits.push((row, index, cell)));

    let cells = visits.iter().map(|v| v.2);
    let flat = cells.clone().map(|(s, i)| 256 * s + i).max().unwrap();
    let coefficient = cells.map(|(_, i)| i).max().unwrap();
    assert_eq!(
        support.maxima(family),
        AddressMaxima {
            slice: flat / 256,
            coefficient,
            flat_cell: flat,
        }
    );
    visits
}

fn f1_oracle(base: usize, modules: usize, planes: usize) -> Vec<Visit> {
    let mut want = Vec::new();
    for module in 0..modules {
        for plane in 0..planes {
            let slice = base + module * planes + plane;
            for i in 0..256 {
                want.push((WeightRow::ModulePlane(module, plane), i, (slice, i)));
            }
        }
    }
    want
}

fn f2_oracle(modules: usize, planes: usize) -> Vec<Visit> {
    // Read physical hash bits in order and decode their logical owners.
    (0..modules * 256 * planes)
        .map(|flat| {
            let coeff = flat / planes;
            let row = WeightRow::HighCoefficient(coeff / 256, coeff % 256);
            (row, flat % planes, (flat / 256, flat % 256))
        })
        .collect()
}

fn check_modules(
    support: &LiveAddresses<impl ParamSet>,
    bases: [usize; 5],
    columns: usize,
    rows: usize,
    planes: [usize; 3],
) {
    let [z, low, high] = planes;
    let shapes = [(columns, z), (rows, low), (rows, 1), (rows, 1), (rows, 1)];
    for ((family, base), (modules, bits)) in FAMILIES.into_iter().zip(bases).zip(shapes) {
        let actual = visited(support, WeightFamily::F1(family));
        assert_eq!(actual, f1_oracle(base, modules, bits), "{family:?}");
    }
    assert_eq!(visited(support, WeightFamily::F2), f2_oracle(rows, high));
}

fn hints_oracle(base: usize, rows: usize) -> Vec<Visit> {
    (0..rows)
        .flat_map(|j| {
            let row = WeightRow::HintModule(j);
            (0..256).map(move |i| (row, i, (base + j, i)))
        })
        .collect()
}

// Each malformed roster must panic independently for each marker.
macro_rules! bounds_tests {
    ($module:ident, $marker:ty) => {
        mod $module {
            use super::*;

            #[test]
            #[should_panic(expected = "early family reaches late pair")]
            fn bounds_reject_slack_on_quotient() {
                let mut support = LiveAddresses::<$marker>::LAYOUT;
                support.roster.slack = support.roster.quotient;
                check_weight_bounds(&support);
            }

            #[test]
            #[should_panic(expected = "early family reaches late pair")]
            fn bounds_reject_wrap_on_residue() {
                let mut support = LiveAddresses::<$marker>::LAYOUT;
                support.roster.wrap = support.roster.residue;
                check_weight_bounds(&support);
            }

            #[test]
            #[should_panic(expected = "empty weight family")]
            fn bounds_reject_empty_response() {
                let mut support = LiveAddresses::<$marker>::LAYOUT;
                support.roster.l = 0;
                check_weight_bounds(&support);
            }

            #[test]
            #[should_panic(expected = "misplaced late pair")]
            fn bounds_reject_shifted_late_pair() {
                let mut support = LiveAddresses::<$marker>::LAYOUT;
                support.roster.quotient += 2;
                support.roster.residue += 2;
                support.roster.used += 2;
                check_weight_bounds(&support);
            }
        }
    };
}

bounds_tests!(bounds_44, MlDsa44);
bounds_tests!(bounds_65, MlDsa65);
bounds_tests!(bounds_87, MlDsa87);

#[test]
fn f6_counts_only_live_hint_modules() {
    fn check<P: ParamSet>(base: usize, k: usize) {
        let actual = visited(&LiveAddresses::<P>::LAYOUT, WeightFamily::F6Hints);
        let want = hints_oracle(base, k);
        assert_eq!(actual, want);
        let mut roster = P::ROSTER;
        roster.k += 1;
        let extra = visited(
            &LiveAddresses::<P> {
                roster,
                ..LiveAddresses::LAYOUT
            },
            WeightFamily::F6Hints,
        );
        assert_ne!(extra, want);
        assert_eq!(extra[want.len()].2, (base + k, 0));
    }
    check::<MlDsa44>(261, 4);
    check::<MlDsa65>(344, 6);
    check::<MlDsa87>(456, 8);
}

#[test]
fn f8_visits_last_hash_slice_fillers() {
    fn check<P: ParamSet>(slice: usize, first_filler: usize) {
        assert_eq!(P::ROSTER.hash_bits, 256 * slice + first_filler);
        let mut fillers = Vec::new();
        LiveAddresses::<P>::LAYOUT.visit(WeightFamily::F8, |_, _, (s, i)| {
            if s == slice && i >= first_filler {
                fillers.push(i);
            }
        });
        assert!(fillers.into_iter().eq(first_filler..256));
    }
    check::<MlDsa44>(116, 192);
    check::<MlDsa65>(129, 192);
    check::<MlDsa87>(163, 64);
}

#[test]
fn f3_has_no_address_at_264_and_511() {
    fn check<P: ParamSet>(count: usize, last: (usize, usize)) {
        // Accept follows six counter bits in SAMPLER_COLUMN_ROSTER.
        let mut slots = [None; 512];
        LiveAddresses::<P>::LAYOUT.visit(WeightFamily::F3, |row, slot, cell| {
            if row == WeightRow::SamplerColumn(6) {
                assert!(slots[slot].replace(cell).is_none());
            }
        });
        assert!(slots[..count].iter().all(Option::is_some));
        assert_eq!(slots[count - 1], Some(last));
        assert!(slots[count..].iter().all(Option::is_none));
        assert_eq!((slots[264], slots[511]), (None, None));
    }
    check::<MlDsa44>(128, (272, 127));
    check::<MlDsa65>(264, (379, 55));
    check::<MlDsa87>(264, (495, 55));
}

#[test]
fn sampler_tail_bits_have_no_f3_address() {
    fn check<P: ParamSet>(last: usize, payload: usize) {
        let mut counts = [0; 256];
        LiveAddresses::<P>::LAYOUT.visit(WeightFamily::F3, |_, _, (slice, bit)| {
            if slice == last {
                counts[bit] += 1;
            }
        });
        assert!(counts[..payload].iter().all(|&count| count == 1));
        assert!(counts[payload..].iter().all(|&count| count == 0));
    }
    check::<MlDsa44>(280, 128);
    check::<MlDsa65>(379, 184);
    check::<MlDsa87>(495, 184);
}

#[test]
fn f1_f2_live_roster_support() {
    check_modules(
        &LiveAddresses::<MlDsa44>::LAYOUT,
        [117, 189, 257, 261, 265],
        4,
        4,
        [18, 17, 6],
    );
    check_modules(
        &LiveAddresses::<MlDsa65>::LAYOUT,
        [130, 230, 338, 344, 350],
        5,
        6,
        [20, 18, 4],
    );
    check_modules(
        &LiveAddresses::<MlDsa87>::LAYOUT,
        [164, 304, 448, 456, 464],
        7,
        8,
        [20, 18, 4],
    );

    for set in ParameterSet::ALL {
        let r = set_roster(set, HashSchedule::Rounds12);
        let want = expected(set);
        for (family, cuts) in FAMILIES.into_iter().zip(want.cuts.windows(2)) {
            let span = cuts[0]..cuts[1];
            let modules = if family == F1Family::Response {
                set.params().l()
            } else {
                set.params().k()
            };
            assert_eq!(r.f1_modules(family), modules);
            assert_eq!(r.f1_planes(family), span.len() / modules);
            assert_eq!(first_foreign(f1_slices(&r, family), span.clone()), None);
            // In module-major, plane-minor order, visit every slice exactly once.
            assert!(f1_slices(&r, family).eq(span), "{set:?} {family:?}");
        }
        assert_eq!(r.f2_modules(), set.params().k());
        assert_eq!(r.high_planes, want.f2_end / set.params().k());
        let packed = (0..want.f2_end).flat_map(|s| (0..256).map(move |i| (s, i)));
        assert!(f2_cells(&r).eq(packed), "{set:?} packed high bits");
        assert_eq!(
            first_foreign(f2_cells(&r).map(|(s, _)| s), 0..want.f2_end),
            None
        );
        for s in 0..r.cube {
            assert_eq!(r.is_late(s), (want.late..want.late + 2).contains(&s));
        }
        assert_eq!(first_late(&r), None);
    }
}

#[test]
fn visitor_detects_changed_module_bounds() {
    check_changed_bounds::<MlDsa65>();
    check_changed_bounds::<MlDsa87>();
}

fn check_changed_bounds<P: ParamSet>() {
    let live = P::ROSTER;
    let check_rows = |roster, bases: [usize; 4], rows| {
        let support = LiveAddresses::<P> {
            roster,
            ..LiveAddresses::LAYOUT
        };
        let row_families = FAMILIES[1..].iter().zip(bases);
        for ((&family, base), planes) in row_families.zip([18, 1, 1, 1]) {
            let actual = visited(&support, WeightFamily::F1(family));
            assert_ne!(actual, f1_oracle(base, rows, planes), "{family:?}");
        }
        assert_ne!(visited(&support, WeightFamily::F2), f2_oracle(rows, 4));
        let hints = visited(&support, WeightFamily::F6Hints);
        assert_ne!(hints, hints_oracle(bases[2], rows));
    };
    let response = WeightFamily::F1(F1Family::Response);
    match P::SET {
        ParameterSet::MlDsa65 => {
            let mut swapped = live;
            std::mem::swap(&mut swapped.l, &mut swapped.k);
            let actual = visited(
                &LiveAddresses::<P> {
                    roster: swapped,
                    ..LiveAddresses::LAYOUT
                },
                response,
            );
            assert_ne!(actual, f1_oracle(130, 5, 20));
            let bases = [230, 338, 344, 350];
            check_rows(swapped, bases, 6);
            let mut padded = live;
            padded.k = live.padded_blocks;
            check_rows(padded, bases, 6);
        }
        ParameterSet::MlDsa87 => {
            let mut short = live;
            short.k -= 1;
            check_rows(short, [304, 448, 456, 464], 8);
            let mut padded = live;
            padded.l = live.padded_blocks;
            let actual = visited(
                &LiveAddresses::<P> {
                    roster: padded,
                    ..LiveAddresses::LAYOUT
                },
                response,
            );
            assert_ne!(actual, f1_oracle(164, 7, 20));
        }
        ParameterSet::MlDsa44 => unreachable!(),
    }
}

#[test]
fn addresses_agree_with_44_layout() {
    let rounds = HashSchedule::Rounds12;
    let old = rounds.layout_for::<MlDsa44>();
    let r = set_roster(ParameterSet::MlDsa44, rounds);
    for family in FAMILIES {
        let (modules, planes) = match family {
            F1Family::Response => (mldsa44::MODULE_L, mldsa44::Z_BITS),
            F1Family::Low => (mldsa44::MODULE_K, mldsa44::L_BITS),
            _ => (mldsa44::MODULE_K, 1),
        };
        assert_eq!(r.f1_modules(family), modules);
        assert_eq!(r.f1_planes(family), planes);
        for j in 0..modules {
            for p in 0..planes {
                let slice = match family {
                    F1Family::Response => old.z_slice(j, p),
                    F1Family::Low => old.l_slice(j, p),
                    F1Family::Sign => old.off_s() + j,
                    F1Family::Hint => old.off_h() + j,
                    F1Family::Tuple => old.off_e() + j,
                };
                assert_eq!(r.f1_slice(family, j, p), slice);
            }
        }
    }
    assert_eq!(r.f2_modules(), mldsa44::MODULE_K);
    assert_eq!(r.high_planes, mldsa44::W1_BITS_PER_COEFF);
    for j in 0..mldsa44::MODULE_K {
        for ic in 0..RING_COEFFICIENTS {
            for h in 0..mldsa44::W1_BITS_PER_COEFF {
                // claims.rs:216-219,517-520,702-707 inline this expression.
                let base = mldsa44::W1_BITS_PER_COEFF * (RING_COEFFICIENTS * j + ic);
                let (s, i) = r.f2_cell(j, ic, h);
                assert_eq!(s * RING_COEFFICIENTS + i, base + h);
                assert!(i < RING_COEFFICIENTS);
            }
        }
    }
}

fn check_visits(
    support: &LiveAddresses<impl ParamSet>,
    family: WeightFamily,
    mut want: impl Iterator<Item = Visit>,
) {
    let actual = visited(support, family);
    for (n, cell) in actual.into_iter().enumerate() {
        assert_eq!(Some(cell), want.next(), "{family:?}, visit {n}");
    }
    assert_eq!(want.next(), None, "{family:?} ended early");
}

fn check_sampler(
    support: &LiveAddresses<impl ParamSet>,
    base: usize,
    columns: usize,
    draws: usize,
) {
    let want = (0..columns).flat_map(|column| {
        (0..draws).map(move |slot| {
            let (s, i) = if draws == 128 {
                let flat = draws * column + slot;
                (base + flat / 256, flat % 256)
            } else if slot < 256 {
                (base + column, slot)
            } else {
                (base + 23, 8 * column + (slot - 256))
            };
            (WeightRow::SamplerColumn(column), slot, (s, i))
        })
    });
    check_visits(support, WeightFamily::F3, want);
}

fn check_stream(
    support: &LiveAddresses<impl ParamSet>,
    signs: Range<usize>,
    draws: impl Iterator<Item = usize>,
) {
    let want = draws.enumerate().map(|(n, flat)| {
        let cell = (flat / 256, flat % 256);
        (WeightRow::DrawByte(n / 8), n % 8, cell)
    });
    check_visits(support, WeightFamily::F4, want);
    let want = signs
        .enumerate()
        .map(|(u, flat)| (WeightRow::Single, u, (flat / 256, flat % 256)));
    check_visits(support, WeightFamily::F5, want);
}

fn check_slack_late_bridge(
    support: &LiveAddresses<impl ParamSet>,
    slack: (usize, usize),
    late: [(usize, usize); 2],
    rows: usize,
    protocol_hash_slices: Option<usize>,
) {
    let (slice, bits) = slack;
    let want = (0..bits).map(|bit| (WeightRow::Single, bit, (slice, bit)));
    check_visits(support, WeightFamily::F6Slack, want);
    for (family, (s, digits)) in [
        (WeightFamily::F7Quotient, late[0]),
        (WeightFamily::F7Residue, late[1]),
        (WeightFamily::ResidueTie, late[1]),
    ] {
        if family == WeightFamily::ResidueTie && protocol_hash_slices.is_none() {
            continue;
        }
        let want = (0..rows * digits).map(|i| {
            let row = WeightRow::LateRow(i / digits);
            (row, i % digits, (s, i))
        });
        check_visits(support, family, want);
    }
    let Some(hash_slices) = protocol_hash_slices else {
        return;
    };
    let want = (0..hash_slices).flat_map(|s| {
        let row = WeightRow::HashSlice(s);
        (0..256).map(move |i| (row, i, (s, i)))
    });
    check_visits(support, WeightFamily::F8, want);
}

#[test]
fn wide_sampler_hash_and_late_addresses() {
    check_wide::<MlDsa65>();
    check_wide::<MlDsa87>();
}

fn check_wide<P: ParamSet>() {
    let support = &LiveAddresses::<P>::LAYOUT;
    let (sampler, signs, first, second, slack, late, hash) = match P::SET {
        ParameterSet::MlDsa65 => (
            356,
            30_016..30_065,
            30_080..31_104,
            6144..7232,
            (380, 6),
            [(382, 35), (383, 23)],
            130,
        ),
        ParameterSet::MlDsa87 => (
            472,
            38_592..38_652,
            38_656..39_680,
            8192..9280,
            (496, 7),
            [(498, 35), (499, 23)],
            164,
        ),
        ParameterSet::MlDsa44 => unreachable!(),
    };
    check_sampler(support, sampler, 23, 264);
    check_stream(support, signs, first.chain(second));
    check_slack_late_bridge(support, slack, late, 6, Some(hash));
    check_claim_support(support, &P::LAYOUT);
}

fn check_scatter<P: ParamSet>(
    support: &LiveAddresses<P>,
    layout: &layout::TableLayout<P>,
    points: &claims::LinearPoints,
    family: WeightFamily,
    indices: Range<usize>,
) {
    use WeightFamily as F;

    let mut owners = vec![None; layout.cube_slices * RING_COEFFICIENTS];
    support.visit(family, |row, index, (s, i)| {
        let offset = match row {
            WeightRow::HighCoefficient(..) | WeightRow::DrawByte(_) => index,
            WeightRow::SamplerColumn(col) => col,
            _ => 0,
        };
        let claim = indices.start + offset;
        assert!(indices.contains(&claim));
        assert!(owners[s * RING_COEFFICIENTS + i].replace(claim).is_none());
    });
    for claim in indices {
        let dense = claims::scatter_for_support_test(points, layout, claim);
        // At record zero all three record factors are one. Cross-check the
        // first live cell of each isolated claim with the Boolean-cell helper.
        let first = owners.iter().position(|&owner| owner == Some(claim));
        let first = first.expect("claim has visitor cells");
        let slice = first / RING_COEFFICIENTS;
        let i = first % RING_COEFFICIENTS;
        let log = claims::BRIDGE_LOW_RECORD_BITS;
        let individual = claims::eval_individual_weights_at_cell(layout, log, points, slice, 0, i);
        let weight_at = |cell: usize| dense.iter().map(|g| g[cell]).sum::<Ext2>();
        assert_eq!(individual.unwrap().as_ref()[claim], weight_at(first));

        for (cell, owner) in owners.iter().enumerate() {
            let s = cell / RING_COEFFICIENTS;
            // F6 and F7 each have one claim for two disjoint components.
            // Assign unexpected slices to the complement so no leak is discarded.
            let component = match family {
                F::F6Hints => s != layout.off_misc,
                F::F6Slack => s == layout.off_misc,
                F::F7Quotient => s != layout.v_res_slice(),
                F::F7Residue | F::ResidueTie => s == layout.v_res_slice(),
                _ => true,
            };
            assert_eq!(
                component && weight_at(cell) != Ext2::zero(),
                *owner == Some(claim),
                "{family:?}, claim {claim}, cell {cell}"
            );
        }
    }
}

fn check_bridge_support<P: ParamSet>(
    support: &LiveAddresses<P>,
    layout: &layout::TableLayout<P>,
    points: &claims::LinearPoints,
) {
    let log = claims::BRIDGE_LOW_RECORD_BITS;
    let records = 1 << log;
    let words = vec![0; layout.total_words(records)];
    let standalone = claims::SliceSummaries::unmasked(layout, records, &words, points).unwrap();
    for s in [0, layout.h_slices - 1, layout.h_slices] {
        let i = RING_COEFFICIENTS - 1;
        let each = claims::eval_individual_weights_at_cell(layout, log, points, s, 0, i).unwrap();
        // The individual wide weights already mask the padded hash suffix.
        let expected = if P::SET != ParameterSet::MlDsa44 && s >= layout.h_slices {
            Ext2::zero()
        } else {
            standalone.bridge_weight_at_record_zero(s, i)
        };
        assert_eq!(each.as_ref()[P::F8_INDEX], expected);
    }
    // Check nonvanishing of the actual bridge factors on the full padded
    // H cube at record zero, including the response slices in that cube.
    let padded_slices = 1 << layout.h_cube_slice_bits;
    for s in 0..layout.cube_slices {
        for i in 0..RING_COEFFICIENTS {
            let nonzero = standalone.bridge_weight_at_record_zero(s, i) != Ext2::zero();
            assert_eq!(nonzero, s < padded_slices, "standalone F8 at ({s}, {i})");
        }
    }
    let masked = claims::SliceSummaries::compute_h_masked(layout, records, &words, points).unwrap();
    let mut seen = vec![false; layout.cube_slices * RING_COEFFICIENTS];
    support.visit(WeightFamily::F8, |_, _, (s, i)| {
        seen[s * RING_COEFFICIENTS + i] = true;
    });
    for (cell, visited) in seen.into_iter().enumerate() {
        let value =
            masked.bridge_weight_at_record_zero(cell / RING_COEFFICIENTS, cell % RING_COEFFICIENTS);
        assert_eq!(visited, value != Ext2::zero(), "masked F8 cell {cell}");
    }
}

fn check_claim_support<P: ParamSet>(support: &LiveAddresses<P>, layout: &layout::TableLayout<P>) {
    use dovetail_proof::field::Gf128;
    use WeightFamily as F;

    // Boolean committed cells, record zero. The non-Boolean equality
    // challenges give factors 2 or -1 at every module, slot and bit index.
    // The digit weights, q and all row scales are nonzero in the prime field.
    let two = Ext2::from_u64(2);
    let log = claims::BRIDGE_LOW_RECORD_BITS;
    let (module_bits, slot_bits) = crate::bit_table::test_layout::point_widths::<P>();
    let points = claims::LinearPoints {
        r_i: vec![two; layout::COEFF_BITS],
        r_j: vec![two; module_bits],
        r_t: vec![Ext2::zero(); log],
        r_s_tau: vec![two; slot_bits],
        r_s_t: vec![Ext2::zero(); log],
        rho: vec![Ext2::zero(); log],
        rho_r: [Ext2::one(); layout::QUOTIENT_ROWS],
        r_e: vec![two; claims::SIGN_INDEX_BITS],
        r_h: (0..claims::BRIDGE_FIRST_BITS + layout.h_cube_slice_bits)
            .map(|i| Gf128::new(2 + i as u64, 1))
            .collect(),
        xi: Ext2::new(Fp::from_u64(89), Fp::one()),
    };
    let check = |family, indices| check_scatter(support, layout, &points, family, indices);
    for (offset, family) in FAMILIES.into_iter().enumerate() {
        let claim = claims::F1_OFFSET + offset;
        check(F::F1(family), claim..claim + 1);
    }
    check(F::F2, claims::F2_OFFSET..P::F3_OFFSET);
    check(F::F3, P::F3_OFFSET..P::F4_OFFSET);
    check(F::F4, P::F4_OFFSET..P::F5_INDEX);
    check(F::F5, P::F5_INDEX..P::F6_INDEX);
    for family in [F::F6Hints, F::F6Slack] {
        check(family, P::F6_INDEX..P::F7_INDEX);
    }
    for family in [F::F7Quotient, F::F7Residue] {
        check(family, P::F7_INDEX..P::F8_INDEX);
    }
    // The individual weight helper exposes F7 residue cells. The six protocol
    // tie weights in bit_test_stage.rs have the same addresses, with other scalars.
    check(F::ResidueTie, P::F7_INDEX..P::F8_INDEX);
    check_bridge_support(support, layout, &points);
}

/// Check both the padded H cube and the whole-slice protocol mask.
#[test]
fn visitor_matches_44_claim_support_and_12_round_masked_f8() {
    let support = &LiveAddresses::<MlDsa44>::LAYOUT;
    let old = &mldsa44::LAYOUT_ROUNDS_12;
    let bases = [old.off_z, old.off_l, old.off_s(), old.off_h(), old.off_e()];
    check_modules(
        support,
        bases,
        mldsa44::MODULE_L,
        mldsa44::MODULE_K,
        [mldsa44::Z_BITS, mldsa44::L_BITS, mldsa44::W1_BITS_PER_COEFF],
    );
    check_sampler(
        support,
        old.off_sampler,
        layout::SAMPLER_COLUMNS,
        mldsa44::SAMPLER_SLOTS,
    );
    let signs = mldsa44::SIGN_BITS_OFFSET..mldsa44::SIGN_BITS_OFFSET + mldsa44::TAU_C;
    let draw_base = mldsa44::DRAW_BYTES_OFFSET;
    let draws = draw_base..draw_base + 8 * mldsa44::SAMPLER_SLOTS;
    check_stream(support, signs, draws);
    let hints = hints_oracle(old.off_h(), mldsa44::MODULE_K);
    assert_eq!(visited(support, WeightFamily::F6Hints), hints);
    let late = [
        (old.v_slice, layout::V_BITS_PER_ROW),
        (old.v_res_slice(), layout::V_RESIDUE_BITS),
    ];
    check_slack_late_bridge(
        support,
        (old.off_misc, mldsa44::SLACK_BIT_WEIGHTS.len()),
        late,
        layout::QUOTIENT_ROWS,
        Some(old.h_slices),
    );
    check_claim_support(support, old);
}

// Evaluate the equality polynomial at each Boolean index directly. The input
// to the helper uses the separate table expansion from claims.rs:103-115.
fn direct_mass(point: &[Ext2], modules: usize) -> Ext2 {
    let mut sum = Ext2::zero();
    for j in 0..modules {
        let weight = point
            .iter()
            .enumerate()
            .fold(Ext2::one(), |acc, (bit, &coord)| {
                if (j >> bit) & 1 == 0 {
                    acc * (Ext2::one() - coord)
                } else {
                    acc * coord
                }
            });
        sum += weight;
    }
    sum
}

#[test]
fn mass_retains_the_padded_cube_selectors() {
    for set in ParameterSet::ALL {
        let r = set_roster(set, HashSchedule::Rounds12);
        let (l, k, padded, bits) = match set {
            ParameterSet::MlDsa44 => (4, 4, 4, 2),
            ParameterSet::MlDsa65 => (5, 6, 8, 3),
            ParameterSet::MlDsa87 => (7, 8, 8, 3),
        };
        let check = |point: &[Ext2]| {
            let eq = eq_table_lsb(point);
            let got = r.live_module_masses(&eq);
            assert_eq!(got, (direct_mass(point, l), direct_mass(point, k)));
            assert_eq!(direct_mass(point, padded), Ext2::one());
            let full = SetRoster {
                l: padded,
                k: padded,
                ..r
            };
            assert_eq!(full.live_module_masses(&eq), (Ext2::one(), Ext2::one()));
            got
        };
        for j in 0..padded {
            let point: Vec<_> = (0..bits)
                .map(|bit| Ext2::from_u64(((j >> bit) & 1) as u64))
                .collect();
            let indicator = |bound: usize| if j < bound { Ext2::one() } else { Ext2::zero() };
            assert_eq!(check(&point), (indicator(l), indicator(k)));
        }
        for seed in 0..20_u64 {
            let point: Vec<_> = (0..bits)
                .map(|bit| {
                    let n = 2 + 3 * seed + bit;
                    Ext2::new(Fp::from_u64(n), Fp::from_u64(n + 1))
                })
                .collect();
            let (response, rows) = check(&point);
            if l < k {
                // The extra row has a nonzero selector at every chosen point.
                assert_ne!(response, rows);
            }
        }
    }
}

#[test]
fn padded_bounds_spill_into_foreign_early_slices() {
    for set in [ParameterSet::MlDsa65, ParameterSet::MlDsa87] {
        let live = set_roster(set, HashSchedule::Rounds12);
        // Keep all slice bases fixed. Change only the two loop limits.
        let wide = SetRoster {
            l: live.padded_blocks,
            k: live.padded_blocks,
            ..live
        };
        let spill = |family, span| first_foreign(f1_slices(&wide, family), span);
        if set == ParameterSet::MlDsa65 {
            assert_eq!(spill(F1Family::Response, 130..230), Some(230));
            assert_eq!(spill(F1Family::Low, 230..338), Some(338));
            assert_eq!(wide.f1_slice(F1Family::Low, 7, 17), 373);
            assert_eq!(spill(F1Family::Sign, 338..344), Some(344));
            assert_eq!(spill(F1Family::Hint, 344..350), Some(350));
            assert_eq!(spill(F1Family::Tuple, 350..356), Some(356));
            assert_eq!(
                first_foreign(f2_cells(&wide).map(|(s, _)| s), 0..24),
                Some(24)
            );
        } else {
            assert_eq!(spill(F1Family::Response, 164..304), Some(304));
            assert_eq!(wide.f1_slice(F1Family::Response, 7, 19), 323);
            assert_eq!(spill(F1Family::Low, 304..448), None);
            assert_eq!(first_foreign(f2_cells(&wide).map(|(s, _)| s), 0..32), None);
        }
        assert_eq!(first_late(&wide), None);
    }
}

#[test]
fn row_count_as_response_bound_spills_at_65() {
    let live = set_roster(ParameterSet::MlDsa65, HashSchedule::Rounds12);
    assert_eq!((live.l, live.k), (5, 6));
    let wrong = SetRoster { l: live.k, ..live };
    let spill = |r: &SetRoster| first_foreign(f1_slices(r, F1Family::Response), 130..230);
    assert_eq!(spill(&wrong), Some(230));
    assert_eq!(spill(&live), None);
}

#[test]
fn late_exclusion_detects_each_injected_address() {
    for set in ParameterSet::ALL {
        let live = set_roster(set, HashSchedule::Rounds12);
        let late = expected(set).late;
        for slice in [late, late + 1] {
            let wrong = SetRoster {
                wrap: slice,
                ..live
            };
            assert_eq!(first_late(&wrong), Some(slice));
        }
        assert_eq!(first_late(&live), None);
    }
}
