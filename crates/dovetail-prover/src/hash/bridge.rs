//! Contract the packed source, prove the binary batch and lift the result to F8.
#![allow(
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines
)]

use akita_error::AkitaError;
use dovetail_keccak_gkr::{Unreduced, F as Gf128};
use dovetail_proof::{
    binary_to_prime_lift::Shape,
    field::Ext2,
    transcript::{
        bind_draw_list, challenge_binary_prebound, exchange_bytes, ProverSession, WorkChannel,
        DRAW_KIND_BINARY,
    },
    work::WorkClass,
};
use dovetail_proof_prover::binary_to_prime_lift::ProverTables;
use dovetail_protocol::hash::{
    batch_site, bridge_shape_for, permute_hash_point_to_table, BridgeResult, ExtractedBinaryClaims,
    SHARED_BIT_VARS,
};
use dovetail_types::{bit_table::layout::RECORD_WORDS, ParamSet};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

// Preserve the original module target for existing tracing filters.
pub(super) const TRACE_TARGET: &str = "dovetail::protocol::hash_stage::prover_bridge";

fn eq_table_gf128(point: &[Gf128]) -> Vec<Gf128> {
    let mut table = vec![Gf128::ZERO; 1 << point.len()];
    fill_scaled_eq(&mut table, point, Gf128::ONE);
    table
}

fn fill_scaled_eq(table: &mut [Gf128], point: &[Gf128], scale: Gf128) {
    table[0] = scale;
    for (i, &r) in point.iter().enumerate() {
        let (lo, hi) = table.split_at_mut(1 << i);
        for (left, right) in lo.iter_mut().zip(hi) {
            *right = *left * r;
            // In characteristic two, v * (1 - r) = v + v * r.
            *left += *right;
        }
    }
}

fn build_collapse_luts(shared: &[Gf128]) -> Vec<[Gf128; 256]> {
    let eq_p = eq_table_gf128(shared);
    // Precompute 16 byte lookup tables (64 KiB total, L1-resident).
    let mut luts = vec![[Gf128::ZERO; 256]; 16];
    for byte_idx in 0..16 {
        let base = byte_idx * 8;
        let lut = &mut luts[byte_idx];
        for b in 0..8 {
            let weight = eq_p[base + b];
            let step = 1_usize << b;
            for i in 0..step {
                lut[i + step] = lut[i] + weight;
            }
        }
    }
    luts
}

#[inline]
fn collapse_word(word: Gf128, luts: &[[Gf128; 256]]) -> Gf128 {
    let mut value = Gf128::ZERO;
    for (table, byte) in luts.iter().zip(word.to_le_bytes()) {
        value += table[usize::from(byte)];
    }
    value
}

// Cache the collapsed words in place for the second scan.
fn contract_source(
    words: &mut [Gf128],
    shared: &[Gf128],
    hi_tbls: &[Vec<Gf128>],
    init_lo_len: usize,
) -> Vec<Vec<Unreduced>> {
    let n_groups = hi_tbls.len();
    let luts = build_collapse_luts(shared);
    let fold_rec = |mut acc: Vec<Vec<Unreduced>>, (h, rec): (usize, &mut [Gf128])| {
        if n_groups == 1 {
            let weight = hi_tbls[0][h];
            for (slot, word) in acc[0].iter_mut().zip(rec) {
                if *word != Gf128::ZERO {
                    *word = collapse_word(*word, &luts);
                    slot.add_product(weight, *word);
                }
            }
        } else if n_groups == 2 {
            let h0 = hi_tbls[0][h];
            let h1 = hi_tbls[1][h];
            let (a0, rest) = acc.split_at_mut(1);
            let a0 = &mut a0[0];
            let a1 = &mut rest[0];
            for (l, w) in rec.iter_mut().enumerate() {
                if *w != Gf128::ZERO {
                    let g0 = collapse_word(*w, &luts);
                    *w = g0;
                    a0[l].add_product(h0, g0);
                    a1[l].add_product(h1, g0);
                }
            }
        } else {
            for (l, w) in rec.iter_mut().enumerate() {
                if *w != Gf128::ZERO {
                    let g0 = collapse_word(*w, &luts);
                    *w = g0;
                    for g in 0..n_groups {
                        acc[g][l].add_product(hi_tbls[g][h], g0);
                    }
                }
            }
        }
        acc
    };
    #[cfg(feature = "parallel")]
    {
        words
            .par_chunks_exact_mut(init_lo_len)
            .enumerate()
            .with_min_len(64)
            .fold(
                || vec![vec![Unreduced::ZERO; init_lo_len]; n_groups],
                fold_rec,
            )
            .reduce(
                || vec![vec![Unreduced::ZERO; init_lo_len]; n_groups],
                |mut left, right| {
                    for (lg, rg) in left.iter_mut().zip(&right) {
                        for (a, &b) in lg.iter_mut().zip(rg) {
                            *a ^= b;
                        }
                    }
                    left
                },
            )
    }
    #[cfg(not(feature = "parallel"))]
    {
        words
            .chunks_exact_mut(init_lo_len)
            .enumerate()
            .fold(vec![vec![Unreduced::ZERO; init_lo_len]; n_groups], fold_rec)
    }
}

// Each pair of rows contributes low[word] * high[record] to the batch weight.
fn batch_weights(
    items: &[(Vec<Gf128>, Gf128)],
    scalars: &[Gf128],
    split: usize,
) -> (Vec<Vec<Gf128>>, Vec<Vec<Gf128>>) {
    debug_assert_eq!(items.len(), scalars.len());
    debug_assert!(items.first().is_some_and(|(point, _)| point.len() >= split));
    debug_assert!(items.iter().all(|(pt, _)| pt.len() == items[0].0.len()));
    let (word, record) = items[0].0.split_at(split);
    // The hash reduction uses one word point. Factor out its equality
    // polynomial and sum the scaled record weights before scanning the source.
    if items[1..].iter().all(|(pt, _)| &pt[..split] == word) {
        let mut combined = vec![Gf128::ZERO; 1 << record.len()];
        fill_scaled_eq(&mut combined, record, scalars[0]);
        let mut scratch = vec![Gf128::ZERO; combined.len()];
        for ((pt, _), &scale) in items[1..].iter().zip(&scalars[1..]) {
            fill_scaled_eq(&mut scratch, &pt[split..], scale);
            for (slot, &v) in combined.iter_mut().zip(&scratch) {
                *slot += v;
            }
        }
        return (vec![eq_table_gf128(word)], vec![combined]);
    }

    // The adapter also accepts distinct word points. In that case group by record.
    let init_lo_len = 1 << split;
    let mut hi_groups: Vec<(&[Gf128], Vec<usize>)> = Vec::new();
    for (k, (pt, _)) in items.iter().enumerate() {
        let hi_pt = &pt[split..];
        if let Some((_, members)) = hi_groups.iter_mut().find(|(p, _)| *p == hi_pt) {
            members.push(k);
        } else {
            hi_groups.push((hi_pt, vec![k]));
        }
    }
    let n_groups = hi_groups.len();
    let mut w_lo: Vec<Vec<Gf128>> = Vec::with_capacity(n_groups);
    let mut hi_tbls: Vec<Vec<Gf128>> = Vec::with_capacity(n_groups);
    for (hi_pt, members) in &hi_groups {
        let mut combined_lo = vec![Gf128::ZERO; init_lo_len];
        for &k in members {
            let sc = scalars[k];
            let eq_lo = eq_table_gf128(&items[k].0[..split]);
            for (slot, &v) in combined_lo.iter_mut().zip(&eq_lo) {
                *slot += sc * v;
            }
        }
        w_lo.push(combined_lo);
        hi_tbls.push(eq_table_gf128(hi_pt));
    }

    (w_lo, hi_tbls)
}

/// Batch the ordered claims with their transcript scalars. The source is consumed
/// so its storage can hold the evaluations at the shared bit point.
/// The claims must come from the same profile as the source, with one scalar
/// per claim. The word rounds use the aggregate session's message writer.
pub(super) fn prove_batch<P: ParamSet>(
    channel: &mut ProverSession,
    (shared, items): ExtractedBinaryClaims,
    mut words: Vec<Gf128>,
    log_records: usize,
    scalars: &[Gf128],
    send_word_round: impl Fn(&mut ProverSession, usize, &mut [u8; 32]) -> Result<(), AkitaError>,
) -> Result<(Vec<Gf128>, Gf128), AkitaError> {
    let total_vars = P::HASH_RECORD_VARIABLES + log_records;
    let mut running = Gf128::ZERO;
    for (&s, (_, val)) in scalars.iter().zip(&items) {
        running += s * *val;
    }

    let rounds = total_vars - SHARED_BIT_VARS;
    let split = P::HASH_RECORD_VARIABLES - SHARED_BIT_VARS;
    let init_lo_len = P::HASH_SOURCE_GF128_WORDS;

    // The hash adapter checks the claim points and bind_source checks the packed source.
    debug_assert_eq!(shared.len(), SHARED_BIT_VARS);
    debug_assert_eq!(items.first().map(|(pt, _)| pt.len()), Some(rounds));
    debug_assert_eq!(init_lo_len, 1 << split);
    debug_assert_eq!(words.len(), init_lo_len << log_records);

    let (mut w_lo, hi_tbls) = batch_weights(&items, scalars, split);
    let n_groups = hi_tbls.len();

    // Pass 1: contract the source words against each distinct `hi` table into
    // `h_acc[g][0..init_lo_len]`.
    let products = contract_source(&mut words, &shared, &hi_tbls, init_lo_len);

    // Carry-less addition is XOR. There is no integer carry or bound
    // on the number of terms in these double-width accumulators.
    let mut h_acc: Vec<Vec<Gf128>> = products
        .into_iter()
        .map(|row| row.into_iter().map(Unreduced::reduce).collect())
        .collect();

    // Rounds 0..split run entirely on the L1-resident `h_acc` and `w_lo` tables.
    let mut r_batch = Vec::with_capacity(rounds);
    for round in 0..split {
        let half = w_lo[0].len() / 2;
        let (mut c0, mut c2) = (Gf128::ZERO, Gf128::ZERO);
        for g in 0..n_groups {
            let hg = &h_acc[g];
            let wg = &w_lo[g];
            for i in 0..half {
                let g0 = hg[2 * i];
                let g1 = hg[2 * i + 1];
                let w0 = wg[2 * i];
                let w1 = wg[2 * i + 1];
                c0 += g0 * w0;
                c2 += (g1 + g0) * (w1 + w0);
            }
        }
        let mut msg = [0_u8; 32];
        msg[..16].copy_from_slice(&c0.to_le_bytes());
        msg[16..].copy_from_slice(&c2.to_le_bytes());
        send_word_round(channel, round, &mut msg)?;
        let site = batch_site(1, round as u32);
        bind_draw_list(channel, [(site, DRAW_KIND_BINARY)])?;
        channel.work(WorkClass::HashBatchRound.bits())?;
        let r = challenge_binary_prebound(channel, site)?;
        let c1 = running + c2;
        running = c0 + r * (c1 + r * c2);
        r_batch.push(r);
        for g in 0..n_groups {
            let hg = &mut h_acc[g];
            let wg = &mut w_lo[g];
            for i in 0..half {
                let g0 = hg[2 * i];
                hg[i] = g0 + r * (hg[2 * i + 1] + g0);
                let w0 = wg[2 * i];
                wg[i] = w0 + r * (wg[2 * i + 1] + w0);
            }
            hg.truncate(half);
            wg.truncate(half);
        }
    }

    // Pass 2 reads the shared-point evaluations cached in the consumed source buffer.
    let eq_r_lo = eq_table_gf128(&r_batch);
    let collapse_hi_rec = |rec: &[Gf128]| -> Gf128 {
        let mut acc = Unreduced::ZERO;
        for (w, &eq_l) in rec.iter().zip(&eq_r_lo) {
            if *w != Gf128::ZERO {
                acc.add_product(*w, eq_l);
            }
        }
        acc.reduce()
    };
    // Both contractions depend on the low rounds. The high weights
    // do not read the source, and its second scan needs no weights.
    let parent = tracing::Span::current();
    let (mut w_table, mut g_table) = dovetail_proof::parallel::join(
        || {
            let _weights = tracing::info_span!(
                target: TRACE_TARGET,
                parent: &parent,
                "dovetail.stage2_binary_batch.high_weights"
            )
            .entered();
            let mut tables = hi_tbls.into_iter().zip(&w_lo);
            let (mut weights, first) = tables.next().expect("validated nonempty claims");
            for w in &mut weights {
                *w = first[0] * *w;
            }
            for (table, low) in tables {
                for (w, hi) in weights.iter_mut().zip(table) {
                    *w += low[0] * hi;
                }
            }
            weights
        },
        || {
            let _scan = tracing::info_span!(
                target: TRACE_TARGET,
                parent: &parent,
                "dovetail.stage2_binary_batch.collapse_high"
            )
            .entered();
            #[cfg(feature = "parallel")]
            let records = words.par_chunks_exact(init_lo_len);
            #[cfg(not(feature = "parallel"))]
            let records = words.chunks_exact(init_lo_len);
            records.map(collapse_hi_rec).collect::<Vec<Gf128>>()
        },
    );
    // Pass 2 was the last reader of the cached source words.
    // Reclaim them during the serial high-variable rounds.
    let ((), folded) = dovetail_proof::parallel::prepare_while(
        || {
            let _release = tracing::info_span!(
                target: TRACE_TARGET,
                parent: &parent,
                "dovetail.release.hash_source"
            )
            .entered();
            drop(words);
        },
        || {
            let _fold = tracing::info_span!(
                target: TRACE_TARGET,
                "dovetail.stage2_binary_batch.high_rounds"
            )
            .entered();
            for round in split..rounds {
                let half = g_table.len() / 2;
                let (mut c0, mut c2) = (Gf128::ZERO, Gf128::ZERO);
                for i in 0..half {
                    let g0 = g_table[2 * i];
                    let g1 = g_table[2 * i + 1];
                    let w0 = w_table[2 * i];
                    let w1 = w_table[2 * i + 1];
                    c0 += g0 * w0;
                    c2 += (g1 + g0) * (w1 + w0);
                }
                let mut msg = [0_u8; 32];
                msg[..16].copy_from_slice(&c0.to_le_bytes());
                msg[16..].copy_from_slice(&c2.to_le_bytes());
                exchange_bytes(channel, &mut msg)?;

                let site = batch_site(1, round as u32);
                bind_draw_list(channel, [(site, DRAW_KIND_BINARY)])?;
                channel.work(WorkClass::HashBatchRound.bits())?;
                let r = challenge_binary_prebound(channel, site)?;
                let c1 = running + c2;
                running = c0 + r * (c1 + r * c2);
                r_batch.push(r);

                for i in 0..half {
                    let g0 = g_table[2 * i];
                    g_table[i] = g0 + r * (g_table[2 * i + 1] + g0);
                    let w0 = w_table[2 * i];
                    w_table[i] = w0 + r * (w_table[2 * i + 1] + w0);
                }
                g_table.truncate(half);
                w_table.truncate(half);
            }

            let v_h = g_table[0];
            let mut vh_bytes = v_h.to_le_bytes();
            exchange_bytes(channel, &mut vh_bytes)?;
            debug_assert_eq!(v_h * w_table[0], running);

            let mut r_hash = Vec::with_capacity(total_vars);
            r_hash.extend_from_slice(&shared);
            r_hash.extend_from_slice(&r_batch);
            Ok::<_, AkitaError>((permute_hash_point_to_table::<P>(&r_hash, log_records), v_h))
        },
    );
    folded
}

/// Evaluate the lift only after the session has bound its coefficients.
pub(super) fn prove_lift<P: ParamSet>(
    r_h_table: Vec<Gf128>,
    table_words: &[u64],
    log_records: usize,
    bridge_point: impl FnOnce(Shape, &[u64]) -> Result<Ext2, AkitaError>,
) -> Result<BridgeResult, AkitaError> {
    // 3. The H polynomial extends by zero after its final live slice.
    let _parity_span = tracing::info_span!(
        target: TRACE_TARGET,
        "dovetail.stage3_lift"
    )
    .entered();
    let shape = bridge_shape_for::<P>(log_records)?;
    let tables = ProverTables::new(shape, &r_h_table)
        .map_err(|e| AkitaError::InvalidInput(e.to_string()))?;
    let slice_words = RECORD_WORDS << log_records;
    let live = table_words
        .get(..P::HASH_SLICES * slice_words)
        .ok_or(AkitaError::InvalidProof)?;
    let coeffs = tables
        .coefficients_live_prefix(live)
        .map_err(|e| AkitaError::InvalidInput(e.to_string()))?;

    let xi = bridge_point(shape, &coeffs)?;

    let mut f8_target = <Ext2 as jolt_field::Zero>::zero();
    for &c in coeffs.iter().rev() {
        f8_target = f8_target * xi
            + <Ext2 as jolt_field::ExtField<dovetail_proof::field::Fp>>::lift_base(
                <dovetail_proof::field::Fp as jolt_field::Ring>::from_u64(c),
            );
    }

    Ok(BridgeResult {
        r_h_table,
        xi,
        f8_target,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_weights_match_direct_multilinear_evaluation() {
        let f = |i| Gf128::new(i, i + 17);
        let scalars = [f(7), f(8), f(9)];
        let mut items = vec![
            (vec![f(1), f(2), f(3), f(4)], Gf128::ZERO),
            (vec![f(1), f(2), f(5), f(6)], Gf128::ZERO),
            (vec![f(1), f(2), f(3), f(4)], Gf128::ZERO),
        ];
        for groups in [1, 2] {
            let (low, high) = batch_weights(&items, &scalars, 2);
            assert_eq!(low.len(), groups);
            assert_eq!(high.len(), groups);
            for index in 0_usize..16 {
                let expected: Gf128 = items
                    .iter()
                    .zip(scalars)
                    .map(|((pt, _), scale)| {
                        pt.iter().enumerate().fold(scale, |v, (bit, &r)| {
                            v * if index & (1 << bit) == 0 {
                                Gf128::ONE + r
                            } else {
                                r
                            }
                        })
                    })
                    .sum();
                let actual: Gf128 = low
                    .iter()
                    .zip(&high)
                    .map(|(lo, hi)| lo[index & 3] * hi[index >> 2])
                    .sum();
                assert_eq!(actual, expected);
            }
            items[2].0[1] = f(10);
        }
    }

    #[test]
    fn cached_source_words_match_bitwise_contractions() {
        let mut seed = 0xf32e_aa18_9624_0399_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let shared: Vec<_> = (0..SHARED_BIT_VARS)
            .map(|_| Gf128::new(next(), next()))
            .collect();
        let eq = eq_table_gf128(&shared);
        let luts = build_collapse_luts(&shared);
        let mut expected = Gf128::ZERO;
        let mut actual = Unreduced::ZERO;
        for i in 0..512 {
            let w = match i % 4 {
                0 => Gf128::ZERO,
                1 => Gf128::new(1 << (i % 64), 0),
                _ => Gf128::new(next(), next()),
            };
            let eval: Gf128 = eq
                .iter()
                .enumerate()
                .filter(|(j, _)| (w.limbs()[j / 64] >> (j % 64)) & 1 != 0)
                .map(|(_, &v)| v)
                .sum();
            let cached = collapse_word(w, &luts);
            assert_eq!(cached, eval);
            let weight = Gf128::new(next(), next());
            expected += weight * eval;
            actual.add_product(weight, cached);
        }
        assert_eq!(actual.reduce(), expected);
    }
}
