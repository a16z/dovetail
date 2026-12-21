#[cfg(feature = "prover")]
use super::test_support::{fill_round_batch, pinned_radius, CELLS};
#[cfg(feature = "prover")]
use super::ColumnWeights;
use super::{Ext2, Fp};
#[cfg(feature = "prover")]
use crate::params::ParamSet;
#[cfg(feature = "prover")]
use crate::protocol::OwnedWitness as Batch;
use dovetail_mldsa_arith::extension::Ext6;
use jolt_field::{ExtField, Ring};

pub(super) fn lift(value: i64) -> Ext2 {
    Ext2::lift_base(Fp::from_i64(value))
}

#[cfg(feature = "prover")]
pub(super) fn zero_batch(records: usize) -> Batch {
    zero_batch_with_stride(records, CELLS)
}

#[cfg(feature = "prover")]
fn zero_batch_with_stride(records: usize, stride: usize) -> Batch {
    let cells = records * stride;
    Batch {
        z: vec![0; cells],
        low: vec![0; cells],
        sign: vec![0; cells],
        step: vec![0; cells],
        wrap: vec![0; cells],
        high: vec![0; cells],
        challenge: vec![0; records * 256],
    }
}

pub(super) fn weights_input() -> Vec<Ext6> {
    (0_u64..2048)
        .map(|i| {
            let block = 1 + i / 256;
            Ext6::reduced([1, 2, 3, 4, 5, 6].map(|word| block * word))
        })
        .collect()
}

pub(super) fn full_coordinate_dot(terms: impl Iterator<Item = (Ext2, i32)>) -> Ext2 {
    let mut sums = [0_i128; 2];
    for (weight, scalar) in terms {
        let coords = [weight.c0(), weight.c1()];
        for (sum, coord) in sums.iter_mut().zip(coords) {
            *sum += i128::from(coord.to_canonical_u64()) * i128::from(scalar);
        }
    }
    let [lo, hi] = sums.map(|sum| {
        let reduced = sum.rem_euclid(i128::from(dovetail_proof::field::MODULUS));
        Fp::from_u64(u64::try_from(reduced).expect("canonical coordinate below 2^64"))
    });
    Ext2::new(lo, hi)
}

#[cfg(feature = "prover")]
pub(super) fn dense_tuple_leaves<P: ParamSet>(batch: &Batch, eq: &[Ext2]) -> [Ext2; 9] {
    let params = P::SET.params();
    let radius = pinned_radius::<P>();
    core::array::from_fn(|leaf| {
        full_coordinate_dot(eq.iter().enumerate().map(|(i, &weight)| {
            let block = i / 256;
            let scalar = match leaf {
                0 if block < params.l() => batch.z[i] + radius,
                0 => 0,
                _ if block >= params.k() => 0,
                1 => batch.low[i],
                2 => i32::from(batch.sign[i]),
                3 => i32::from(batch.step[i] != 0),
                4 => i32::from(batch.wrap[i] != 0),
                _ => i32::from((batch.high[i] >> (leaf - 5)) & 1),
            };
            (weight, scalar)
        }))
    })
}

pub(super) fn extension(value: usize) -> Ext2 {
    let word = u64::try_from(value).expect("fixture index fits u64");
    Ext2::new(Fp::from_u64(word + 2), Fp::from_u64(word + 7))
}

#[cfg(feature = "prover")]
pub(super) fn round_batch<P: ParamSet>(records: usize) -> Batch {
    let mut batch = zero_batch_with_stride(records, P::CELLS_PER_RECORD);
    fill_round_batch::<P>(&mut batch);
    batch
}

#[cfg(feature = "prover")]
pub(super) fn dense_vertex<P: ParamSet>(
    batch: &Batch,
    t: usize,
    i: usize,
    weights: [Ext2; 3],
) -> [Ext2; 12] {
    let params = P::SET.params();
    let at = 2048 * t + i;
    let mut row = [lift(0); 12];
    if i < params.l() * 256 {
        row[0] = lift(i64::from(batch.z[at]));
    }
    if i < params.k() * 256 {
        row[1] = lift(i64::from(batch.low[at]));
        row[2] = lift(i64::from(batch.sign[at]));
        row[3] = lift(i64::from(batch.step[at] != 0));
        row[4] = lift(i64::from(batch.wrap[at] != 0));
        for bit in 0..4 {
            row[5 + bit] = lift(i64::from((batch.high[at] >> bit) & 1));
        }
    }
    row[9..].copy_from_slice(&weights);
    row
}

#[cfg(feature = "prover")]
pub(super) fn dense_pair<const N: usize>(
    left: &[Ext2; N],
    right: &[Ext2; N],
    x: Ext2,
) -> [Ext2; N] {
    core::array::from_fn(|j| (lift(1) - x) * left[j] + x * right[j])
}

pub(super) fn dense_high(bits: &[Ext2]) -> Ext2 {
    bits.iter()
        .rev()
        .fold(lift(0), |high, &bit| lift(2) * high + bit)
}

pub(super) fn dense_gates(sign: Ext2, hint: Ext2, wrap: Ext2, high: Ext2) -> [Ext2; 2] {
    let down = hint * (lift(1) - sign);
    let step = hint * (lift(2) * sign - lift(1));
    [
        lift(523_776) * step + wrap * (lift(1) - lift(2) * down),
        wrap * (high - lift(15) * down),
    ]
}

pub(super) fn dense_scalar(row: &[Ext2; 12], sigma: Ext2, mix: Ext2) -> Ext2 {
    let high = dense_high(&row[5..9]);
    let [correction, gate] = dense_gates(row[2], row[3], row[4], high);
    let y = lift(523_776) * high + lift(261_888) * row[2] + row[1] - correction;
    row[9] * row[0] + row[10] * y + mix * row[11] * sigma * gate
}

#[cfg(feature = "prover")]
fn dense_endpoints(cube: &[[Ext2; 12]], rho: &[Ext2], eta: &[Ext2], sigma: Ext2) -> Vec<[Ext2; 2]> {
    let width = cube.len() / rho.len();
    (0..width)
        .map(|i| {
            let mut result = [lift(0); 2];
            for (t, row) in cube.chunks_exact(width).enumerate() {
                let v = &row[i];
                let [corr, gate] = dense_gates(v[2], v[3], v[4], dense_high(&v[5..9]));
                result[0] += rho[t] * corr;
                result[1] += eta[t] * sigma * gate;
            }
            result
        })
        .collect()
}

#[cfg(feature = "prover")]
fn compare_round(
    values: [Ext2; 4],
    cube: &mut Vec<[Ext2; 12]>,
    claim: &mut Ext2,
    bind: Ext2,
    sigma: Ext2,
    mix: Ext2,
    first_wire: Option<&[u8]>,
) {
    use jolt_field::Field;

    let evaluate = |x| {
        cube.as_chunks::<2>()
            .0
            .iter()
            .map(|pair| dense_scalar(&dense_pair(&pair[0], &pair[1], x), sigma, mix))
            .sum::<Ext2>()
    };
    let nodes = [0, 1, 2, 3, 4].map(lift);
    let next_dense = evaluate(bind);
    let samples = nodes.map(evaluate);
    assert_eq!(samples[0] + samples[1], *claim);
    let [p0, p2, p3, p4] = values;
    let coeff = super::interpolate_deg4([p0, *claim - p0, p2, p3, p4]);
    // Products of j-k over the other four nodes.
    let denominators = [24, -6, 4, -6, 24].map(Fp::from_i64);
    let mut expected = [lift(0); 5];
    for (j, denominator) in denominators.into_iter().enumerate() {
        let mut basis = [lift(1), lift(0), lift(0), lift(0), lift(0)];
        for (k, &other) in nodes.iter().enumerate() {
            if j != k {
                for degree in (1..5).rev() {
                    basis[degree] = basis[degree - 1] - other * basis[degree];
                }
                basis[0] *= lift(0) - other;
            }
        }
        let inverse = denominator.inverse().expect("distinct nodes zero to four");
        let scale = samples[j].mul_base(inverse);
        for (dst, term) in expected.iter_mut().zip(basis) {
            *dst += scale * term;
        }
    }
    if let Some(wire) = first_wire {
        let [c0, _, c2, c3, c4] = expected;
        let encoded = [c0, c2, c3, c4].map(super::encode_ext2);
        let coefficients = encoded.as_flattened();
        assert_eq!(wire.get(..coefficients.len()), Some(coefficients));
    }
    assert_eq!(values, [samples[0], samples[2], samples[3], samples[4]]);
    for j in [0, 2, 3, 4] {
        assert_eq!(coeff[j], expected[j]);
    }
    *claim = coeff.iter().rev().fold(lift(0), |acc, &c| c + bind * acc);
    assert_eq!(*claim, next_dense);
    *cube = cube
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| dense_pair(&p[0], &p[1], bind))
        .collect();
}

#[cfg(feature = "prover")]
#[derive(Debug, PartialEq, Eq)]
pub(super) struct RoundTrace {
    pub(super) rounds: Vec<(Vec<u8>, Ext2, Ext2)>,
    arithmetic_claim: Ext2,
    sampled: Ext2,
    f1: [Ext2; 5],
    f2: [Ext2; 4],
}

#[cfg(feature = "prover")]
pub(super) fn check_round_trace<P: ParamSet>(
    records: usize,
    batch: &Batch,
) -> Result<RoundTrace, super::AkitaError> {
    use crate::bit_table::claims::eq_table_lsb;
    use dovetail_proof::transcript::new_prover_channel;

    let witness = batch.as_ref();
    witness.validate_shape::<P>(records, CELLS)?;
    let bits = P::CELL_VARIABLES;
    let depth = usize::try_from(records.ilog2()).expect("at most five record bits");
    let mut point = Vec::with_capacity(bits + depth);
    let tau: Vec<_> = (0..bits + depth).map(|j| extension(j + 23)).collect();
    let rho_point: Vec<_> = (bits..bits + depth)
        .map(|j| extension(j) + lift(3))
        .collect();
    let rho = eq_table_lsb(&rho_point);
    let eta = eq_table_lsb(&tau[bits..]);
    let equality = eq_table_lsb(&tau[..bits]);
    let sigma = extension(41);
    let mix = extension(59);
    let params = P::SET.params();
    let mut slots = weights_input();
    for block in slots.as_chunks_mut::<256>().0 {
        block[1] = Ext6::ONE;
    }
    let scales = [Ext6::from_base(2), Ext6::from_base(3)];
    let columns = ColumnWeights::for_params(params, &slots, scales);
    let rho_r = core::array::from_fn(|u| extension(41 + u));
    let public = |i: usize, lifted: bool| {
        rho_r
            .iter()
            .enumerate()
            .map(|(u, &weight)| {
                let plane = if lifted {
                    columns.lifted(u)
                } else {
                    columns.response(u)
                };
                weight * lift(i64::from(plane[i]))
            })
            .sum::<Ext2>()
    };
    let mut wz: Vec<_> = (0..2048).map(|i| public(i, false)).collect();
    let mut wy: Vec<_> = (0..2048).map(|i| public(i, true)).collect();
    let [mut za, mut ya] = super::try_compute_z_and_y_lin_agg::<P, CELLS>(records, &rho, &witness)?;
    let mut cube = Vec::new();
    for t in 0..records {
        for i in 0..2048 {
            let weights = [rho[t] * wz[i], rho[t] * wy[i], eta[t] * equality[i]];
            cube.push(dense_vertex::<P>(batch, t, i, weights));
        }
    }
    let mut claim: Ext2 = cube.iter().map(|v| dense_scalar(v, sigma, mix)).sum();
    let quartets = super::quartet_terms::<P>(&witness, &rho, &eta, sigma);
    let mut weighted_y: [super::QuartetCubic; 4] = Default::default();
    let mut weighted_u = super::QuartetCubic::default();
    let suffix = eq_table_lsb(&tau[2..bits]);
    for (q, term) in quartets.iter().enumerate() {
        for (corner, moment) in weighted_y.iter_mut().enumerate() {
            moment.add_mapped(&term.correction, |v| wy[4 * q + corner] * v);
        }
        weighted_u.add_mapped(&term.usehint, |v| suffix[q] * v);
    }
    let early = |x, y| {
        let weights = super::quartet_weights(x, y);
        let correction = weighted_y
            .iter()
            .zip(weights)
            .map(|(m, w)| w * m.eval(&weights))
            .sum::<Ext2>();
        (correction, weighted_u.eval(&weights))
    };
    let mut previous = Vec::new();
    let mut slab: Vec<super::FoldedWitness<6>> = Vec::new();
    let mut eq_bound = lift(1);
    let mut channel = new_prover_channel(b"wide-linear-trace", &[]).expect("trace channel");
    dovetail_proof::work::bind_schedule(&mut *channel).expect("arithmetic work schedule");
    let mut rounds = Vec::new();
    let mut send = |round, values, mut running| {
        let start = channel.narg_string().len();
        let bind = super::send_arithmetic_round(&mut channel, round, values, &mut running)
            .expect("component round");
        (channel.narg_string()[start..].to_vec(), bind, running)
    };
    for round in 0..bits {
        let factors = super::eq_round_factor_0234(eq_bound * mix, tau[round]);
        let prefix = eq_table_lsb(&point[..round]);
        let rest = eq_table_lsb(&tau[round + 1..bits]);
        let mut tails = None;
        let nonlinear = if round < 2 {
            let xs = [0, 2, 3, 4].map(lift);
            core::array::from_fn(|j| {
                let (corr, gate) = if round == 0 {
                    let (c0, u0) = early(xs[j], lift(0));
                    let (c1, u1) = early(xs[j], lift(1));
                    (c0 + c1, (lift(1) - tau[1]) * u0 + tau[1] * u1)
                } else {
                    early(point[0], xs[j])
                };
                factors[j] * gate - corr
            })
        } else {
            assert_eq!(previous, dense_endpoints(&cube, &rho, &eta, sigma));
            let pairs = rest.len();
            let cubics = match round {
                2 => super::raw_round::<P, 4>(&witness, &prefix, pairs, &rho, &eta, sigma),
                3 => super::raw_round::<P, 8>(&witness, &prefix, pairs, &rho, &eta, sigma),
                4 => super::raw_round::<P, 16>(&witness, &prefix, pairs, &rho, &eta, sigma),
                5 => super::raw_round::<P, 32>(&witness, &prefix, pairs, &rho, &eta, sigma),
                _ => {
                    if round == 6 {
                        let limbs = super::LimbWeights::from_slice(&prefix);
                        let luts = super::build_octet_luts(&prefix);
                        slab = (0..records * 2048)
                            .step_by(super::TILE_CELLS)
                            .map(|b| super::fold_raw_tile::<P, _>(&witness, b, &limbs, &luts))
                            .collect();
                    }
                    assert_eq!(slab.len(), 2 * pairs * records);
                    (0..records)
                        .map(|t| {
                            let first = t * 2 * pairs;
                            let children = |_, p: usize| {
                                let i = first + 2 * p;
                                (slab[i], slab[i + 1])
                            };
                            super::eval_slab_tile::<P, _>(
                                pairs,
                                &rho[t..=t],
                                &eta[t..=t],
                                sigma,
                                children,
                            )
                        })
                        .reduce(super::SuffixCubics::merge)
                        .expect("at least one record")
                }
            };
            let message = cubics.message(&previous, &wy, &rest, &factors);
            tails = Some(cubics);
            message
        };
        let z = super::eval_deg2_inner(&wz, &za);
        let y = super::eval_deg2_inner(&wy, &ya);
        let values = core::array::from_fn(|i| z[i] + y[i] + nonlinear[i]);
        let (wire, r, running) = send(round, values, claim);
        point.push(r);
        let first_wire = (round == 0).then_some(wire.as_slice());
        compare_round(values, &mut cube, &mut claim, r, sigma, mix, first_wire);
        rounds.push((wire, r, running));
        assert_eq!(claim, running);
        if round == 1 {
            let weights = super::quartet_weights(point[0], r);
            previous = quartets
                .iter()
                .map(|q| [q.correction.eval(&weights), q.usehint.eval(&weights)])
                .collect();
        }
        if let Some(tails) = tails {
            previous = tails.bind(&previous, r);
            assert_eq!(previous, dense_endpoints(&cube, &rho, &eta, sigma));
        }
        if round >= 6 {
            slab = slab
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| super::bind_witness_pair(p[0], p[1], r))
                .collect();
        }
        for table in [&mut wz, &mut wy, &mut za, &mut ya] {
            *table = table
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| p[0] + r * (p[1] - p[0]))
                .collect();
        }
        eq_bound *= (lift(1) - tau[round]) * (lift(1) - r) + tau[round] * r;
    }
    let eq = eq_table_lsb(&point[..bits]);
    let pack = |t: usize, z, low| {
        let weights = [rho[t] * wz[0], rho[t] * wy[0], mix * eta[t] * eq_bound];
        super::RecordRow::<8>::pack(z, low, slab[t], weights)
    };
    let mut rows =
        super::try_build_record_rows::<P, CELLS, 8>(records, &eq, &batch.z, &batch.low, pack)?;
    for round in bits..bits + depth {
        let mut values = [lift(0); 4];
        for pair in rows.as_chunks::<2>().0 {
            super::accum_pair_deg4_0234::<P, _>(&mut values, &pair[0], &pair[1], sigma);
        }
        let (wire, r, running) = send(round, values, claim);
        point.push(r);
        compare_round(values, &mut cube, &mut claim, r, sigma, mix, None);
        rounds.push((wire, r, running));
        assert_eq!(claim, running);
        rows = rows
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| {
                let mut left = pair[0];
                left.bind(pair[1], r);
                left
            })
            .collect();
    }
    let eq_t = eq_table_lsb(&point[bits..]);
    let r_j = &point[8..bits];
    let (f1, f2) = rows[0].terminal_leaves_for::<P, CELLS, 4>(&batch.high, &eq, &eq_t, r_j);
    let mass: Ext2 = eq[..params.l() * 256].iter().copied().sum();
    assert_eq!(
        f1[0],
        cube[0][0] + lift(i64::from(pinned_radius::<P>())) * mass
    );
    assert_eq!(f1[1..], cube[0][1..5]);
    assert_eq!(f2[..], cube[0][5..9]);
    assert_eq!(claim, dense_scalar(&cube[0], sigma, mix));
    let sampled = super::eval_sampler_w_c(&columns, &rho_point, &rho_r, &point[1..9], &tau[bits..]);
    let pending = super::PendingArithmeticCheck {
        output: super::ArithmeticStageOutput {
            rho: rho_point,
            rho_r,
            tau_f7: lift(0),
            s_c: lift(0),
            r_i: point[..8].to_vec(),
            r_j: r_j.to_vec(),
            r_t: point[bits..].to_vec(),
            f1_leaves: f1,
            f2_leaves: f2,
        },
        terminal: dovetail_verifier::arithmetic::ArithmeticTerminal {
            running_claim: claim,
            r_uh: tau,
            varsigma: sigma,
            alpha_uh: mix,
        },
    };
    super::finish_verify_arithmetic_for::<P, 4>(&pending, &columns)?;
    Ok(RoundTrace {
        rounds,
        arithmetic_claim: claim,
        sampled,
        f1,
        f2,
    })
}

#[cfg(feature = "prover")]
pub(super) fn poison_round_padding<P: ParamSet>(batch: &mut Batch) {
    let params = P::SET.params();
    if params.k() == 8 {
        // ML-DSA-87 has no dead tuple row. Only response block seven is dead.
        for record in batch.z.as_chunks_mut::<2048>().0 {
            record[256 * params.l()..].fill(i32::MIN);
        }
    } else {
        for plane in [
            &mut batch.sign,
            &mut batch.step,
            &mut batch.wrap,
            &mut batch.high,
        ] {
            for record in plane.as_chunks_mut::<2048>().0 {
                record[256 * params.k()..].fill(-1);
            }
        }
    }
}
