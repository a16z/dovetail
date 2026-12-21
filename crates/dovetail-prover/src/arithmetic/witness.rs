use super::{ArithmeticHooks, HintColumns};
use akita_error::AkitaError;
use dovetail_mldsa_arith::quotient_bridge::{split as split_quotient_residue, ColumnWeights};
use dovetail_proof::field::{Ext2, Fp};
use dovetail_protocol::arithmetic::validate_columns;
use dovetail_types::{
    bit_table::layout::{
        QUOTIENT_ROWS as LIVE_ROWS, RECORD_WORDS, RING_COEFFICIENTS, V_BITS_PER_ROW, V_HALF_SHIFT,
        V_RESIDUE_BITS, V_RESIDUE_HALF_SHIFT,
    },
    ParamSet,
};
use jolt_field::{ExtField, Ring, Unreduced, Zero};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

const TRACE_TARGET: &str = "dovetail::protocol::arithmetic_stage::witness";

/// Pack six 35-bit signed offset-binary quotients `V_{t, 0..6}` into 4 `u64` words.
pub fn pack_v_quot_record(vs: &[i64; LIVE_ROWS]) -> Result<[u64; RECORD_WORDS], AkitaError> {
    let mut words = [0_u64; RECORD_WORDS];
    for (r, &v) in vs.iter().enumerate() {
        let shifted = v
            .checked_add(V_HALF_SHIFT)
            .ok_or(AkitaError::InvalidProof)?;
        let enc = u64::try_from(shifted).map_err(|_| AkitaError::InvalidProof)?;
        if enc >= (1_u64 << V_BITS_PER_ROW) {
            return Err(AkitaError::InvalidProof);
        }
        let bit_off = r * V_BITS_PER_ROW;
        let w0 = bit_off / 64;
        let sh = bit_off % 64;
        words[w0] |= enc << sh;
        if sh + V_BITS_PER_ROW > 64 {
            words[w0 + 1] |= enc >> (64 - sh);
        }
    }
    Ok(words)
}

/// Pack six 23-bit signed offset-binary residues `v_{t, 0..6}` into 4 `u64` words.
pub fn pack_v_res_record(vs: &[i32; LIVE_ROWS]) -> Result<[u64; RECORD_WORDS], AkitaError> {
    let mut words = [0_u64; RECORD_WORDS];
    for (r, &v) in vs.iter().enumerate() {
        let shifted = i64::from(v)
            .checked_add(V_RESIDUE_HALF_SHIFT)
            .ok_or(AkitaError::InvalidProof)?;
        let enc = u64::try_from(shifted).map_err(|_| AkitaError::InvalidProof)?;
        if enc >= (1_u64 << V_RESIDUE_BITS) {
            return Err(AkitaError::InvalidProof);
        }
        let bit_off = r * V_RESIDUE_BITS;
        let w0 = bit_off / 64;
        let sh = bit_off % 64;
        words[w0] |= enc << sh;
        if sh + V_RESIDUE_BITS > 64 {
            words[w0 + 1] |= enc >> (64 - sh);
        }
    }
    Ok(words)
}

// Only live prefixes are copied. All physical readers see decoded zero on the suffix.
#[derive(Debug, PartialEq, Eq)]
pub struct ProjectedRecord<const C: usize> {
    pub z: [i32; C],
    pub low: [i32; C],
    pub sign: [i8; C],
    pub step: [i8; C],
    pub wrap: [i8; C],
    pub high: [i8; C],
}

// Only the live prefix is lifted. A padded zero tuple would otherwise
// contribute the constant offset 1 - gamma2.
fn lift_rows<P: ParamSet, const C: usize, const G: i32>(
    low: &[i32],
    sign: &[i8],
    step: &[i8],
    wrap: &[i8],
    high: &[i8],
) -> [i32; C] {
    const {
        assert!(C == P::CELLS_PER_RECORD && G == P::GAMMA2_I32);
    }
    let mut lifted = [0; C];
    for (i, cell) in lifted[..P::LIVE_ROW_CELLS].iter_mut().enumerate() {
        *cell = dovetail_mldsa::hint_tuple::HintTuple {
            low: low[i],
            sign: i32::from(sign[i]),
            step: i32::from(step[i]),
            wrap: i32::from(wrap[i]),
            high: i32::from(high[i]),
        }
        .lift_for::<G>();
    }
    lifted
}

impl<const C: usize> ProjectedRecord<C> {
    pub fn lifted<P: ParamSet, const G: i32>(&self) -> [i32; C] {
        lift_rows::<P, C, G>(&self.low, &self.sign, &self.step, &self.wrap, &self.high)
    }
}

pub fn record_bias_field(bias: u128) -> Ext2 {
    let bias = u64::try_from(bias).expect("response bias fits u64");
    Ext2::lift_base(Fp::from_u64(bias))
}

// Two canonical coordinates, at most 256 products of <2^64 by <2^24 per tile.
pub fn reduce_tile([a, b]: [u128; 2]) -> Ext2 {
    Ext2::new(Fp::from_u128(a), Fp::from_u128(b))
}

impl<const C: usize> ProjectedRecord<C> {
    pub fn accumulate_tile<P: ParamSet>(
        &self,
        bias: u128,
        weight: Ext2,
        z_acc: &mut [[u128; 2]],
        y_acc: &mut [[u128; 2]],
    ) {
        let bias = i32::try_from(bias).expect("bias fits i32");
        let a = u128::from(weight.c0().to_canonical_u64());
        let b = u128::from(weight.c1().to_canonical_u64());
        for (sum, &z) in z_acc.iter_mut().zip(&self.z) {
            let scalar = u64::try_from(z + bias).expect("biased response is nonnegative");
            sum[0] += a * u128::from(scalar);
            sum[1] += b * u128::from(scalar);
        }
        let live = &mut y_acc[..P::LIVE_ROW_CELLS];
        for (i, sum) in live.iter_mut().enumerate() {
            let high = u64::try_from(self.high[i]).expect("projected four-bit high");
            let low = u64::try_from(self.low[i]).expect("projected nonnegative low");
            let scalar = P::GAMMA2 * (2 * high + u64::from(self.sign[i] != 0)) + low;
            sum[0] += a * u128::from(scalar);
            sum[1] += b * u128::from(scalar);
        }
    }
}

/// Maximum number of records between reductions of the integer accumulators.
pub const TILE_RECS: usize = 256;

/// Aggregate a dense tile using the full low encoding and split weight limbs.
fn dense_tile<P: ParamSet, const C: usize>(
    start: usize,
    weights: &[Ext2],
    z: &[i32],
    low: &[i32],
    hints: super::HintColumns<'_>,
    bias: u128,
) -> [Vec<Ext2>; 2] {
    assert!(weights.len() <= TILE_RECS);
    let bias_field = record_bias_field(bias);
    let bias = bias as i64;
    let bias_i32 = bias as i32;
    let gamma2_u64 = P::GAMMA2;
    let alpha_u64 = 2 * P::GAMMA2;
    let mut z_acc = vec![<Ext2 as Unreduced>::SmallProduct::zero(); C];
    let mut y_acc = vec![<Ext2 as Unreduced>::SmallProduct::zero(); C];
    let mut tile_eq_sum = Ext2::zero();
    for (t, &er) in weights.iter().enumerate() {
        tile_eq_sum += er;
        let rec_off = (start + t) * C;
        let z_rec = &z[rec_off..rec_off + C];
        let l_rec = &low[rec_off..rec_off + C];
        let s_rec = &hints.sign[rec_off..rec_off + C];
        let h_rec = &hints.high[rec_off..rec_off + C];
        for idx in 0..C {
            debug_assert!(z_rec[idx] >= -bias_i32 && z_rec[idx] <= bias_i32);
            debug_assert!(l_rec[idx] >= 0 && l_rec[idx] < (1 << 22));
            let z_biased = (i64::from(z_rec[idx]) + bias) as u64;
            z_acc[idx] += er.mul_u64_unreduced(z_biased);
            let y_lin = alpha_u64 * u64::from((h_rec[idx] as u8) & P::HIGH_MASK_U8)
                + gamma2_u64 * u64::from(s_rec[idx] != 0)
                + (l_rec[idx] as u64);
            y_acc[idx] += er.mul_u64_unreduced(y_lin);
        }
    }
    let tile_z_bias = tile_eq_sum * bias_field;
    let mut z_out = Vec::with_capacity(C);
    let mut y_out = Vec::with_capacity(C);
    for idx in 0..C {
        z_out.push(<Ext2 as Unreduced>::reduce_small_product(z_acc[idx]) - tile_z_bias);
        y_out.push(<Ext2 as Unreduced>::reduce_small_product(y_acc[idx]));
    }
    [z_out, y_out]
}

/// Consume checked records lazily so each worker only holds one projected record.
fn projected_tile<P: ParamSet, const C: usize>(
    weights: &[Ext2],
    records: impl ExactSizeIterator<Item = Result<ProjectedRecord<C>, AkitaError>>,
    bias: u128,
) -> Result<[Vec<Ext2>; 2], AkitaError> {
    assert!(weights.len() <= TILE_RECS);
    assert_eq!(records.len(), weights.len());
    let zero = [0_u128; 2];
    let mut z = vec![zero; C];
    let mut y = vec![zero; C];
    for (&weight, record) in weights.iter().zip(records) {
        record?.accumulate_tile::<P>(bias, weight, &mut z, &mut y);
    }
    let bias = record_bias_field(bias) * weights.iter().copied().sum::<Ext2>();
    let reduce = reduce_tile;
    Ok([
        z.into_iter().map(|v| reduce(v) - bias).collect(),
        y.into_iter().map(reduce).collect(),
    ])
}

// Dense records use twice gamma1 to cover the full encoded response.
// The padded fold checks the live response radius before accumulating.
pub(super) const fn record_bias<P: ParamSet>() -> u128 {
    (P::SET.params().gamma1() as u128) << (P::L == P::BLOCKS) as usize
}

/// Borrow the physical planes without repacking the native witness.
#[derive(Clone, Copy)]
pub struct ArithmeticWitness<'a> {
    pub z: &'a [i32],
    pub low: &'a [i32],
    pub hints: HintColumns<'a>,
    pub challenge: &'a [i8],
}

pub type QuotientAndResidueSlices = (Vec<i64>, Vec<i32>, Vec<u64>);

type RecordQuotientPack = (
    [i64; LIVE_ROWS],
    [i32; LIVE_ROWS],
    [u64; RECORD_WORDS],
    [u64; RECORD_WORDS],
);

/// Compute the 6 integer quotients `V_{t, r}` and centered residues `v_{t, r}`
/// per record from the key-independent `ColumnWeights`, and pack them into the
/// two late `V` slices (`2 * 4 * N` packed `u64` words: slice 0 = 35-bit `V`,
/// slice 1 = 23-bit `v`).
pub fn compute_slices_for<'a, P: ParamSet, const C: usize, const G: i32>(
    col_weights: &ColumnWeights,
    records: usize,
    witness: impl Into<ArithmeticWitness<'a>>,
    hooks: impl ArithmeticHooks,
) -> Result<QuotientAndResidueSlices, AkitaError> {
    let _span =
        tracing::info_span!(target: TRACE_TARGET, "dovetail.stage4_module_congruence.compute_v")
            .entered();
    let witness = witness.into();
    const {
        assert!(C == P::CELLS_PER_RECORD && G == P::GAMMA2_I32);
    }
    if P::L < P::BLOCKS {
        validate_columns::<P>(records, col_weights)?;
        witness.validate_shape::<P>(records, col_weights.cells())?;
    }

    let compute_rec = |t: usize| -> Result<RecordQuotientPack, AkitaError> {
        // Dense records already occupy the whole cube. Only padded records
        // need a checked copy with zeroed suffixes before the integer dot.
        let projected;
        let (z_rec, y_lift) = if P::L < P::BLOCKS {
            projected = witness.project_with::<P, C>(t, hooks)?;
            (projected.z.as_slice(), projected.lifted::<P, G>())
        } else {
            let range = t * C..(t + 1) * C;
            let lifted = lift_rows::<P, C, G>(
                &witness.low[range.clone()],
                &witness.hints.sign[range.clone()],
                &witness.hints.step[range.clone()],
                &witness.hints.wrap[range.clone()],
                &witness.hints.high[range.clone()],
            );
            (&witness.z[range], lifted)
        };
        let c_rec = &witness.challenge[t * RING_COEFFICIENTS..(t + 1) * RING_COEFFICIENTS];
        let mut c_i32 = [0_i32; RING_COEFFICIENTS];
        for idx in 0..RING_COEFFICIENTS {
            c_i32[idx] = i32::from(c_rec[idx]);
        }

        let ints = col_weights.record_integers(z_rec, &y_lift, &c_i32);
        let mut quots = [0_i64; LIVE_ROWS];
        let mut ress = [0_i32; LIVE_ROWS];
        for r in 0..LIVE_ROWS {
            let (res, quot) = split_quotient_residue(ints[r]);
            ress[r] = res;
            quots[r] = quot;
        }
        let q_words = pack_v_quot_record(&quots)?;
        let r_words = pack_v_res_record(&ress)?;
        Ok((quots, ress, q_words, r_words))
    };

    #[cfg(feature = "parallel")]
    let per_rec: Vec<_> = (0..records)
        .into_par_iter()
        .map(compute_rec)
        .collect::<Result<_, _>>()?;
    #[cfg(not(feature = "parallel"))]
    let per_rec: Vec<_> = (0..records).map(compute_rec).collect::<Result<_, _>>()?;

    let slice_words = records * RECORD_WORDS;
    let mut v_quots = Vec::with_capacity(records * LIVE_ROWS);
    let mut v_res = Vec::with_capacity(records * LIVE_ROWS);
    let mut v_words = vec![0_u64; 2 * slice_words];
    let (q_slice, r_slice) = v_words.split_at_mut(slice_words);
    for (t, (quots, ress, qw, rw)) in per_rec.into_iter().enumerate() {
        v_quots.extend_from_slice(&quots);
        v_res.extend_from_slice(&ress);
        q_slice[t * RECORD_WORDS..(t + 1) * RECORD_WORDS].copy_from_slice(&qw);
        r_slice[t * RECORD_WORDS..(t + 1) * RECORD_WORDS].copy_from_slice(&rw);
    }
    Ok((v_quots, v_res, v_words))
}

impl ArithmeticWitness<'_> {
    pub fn validate_shape<P: ParamSet>(
        &self,
        records: usize,
        cells: usize,
    ) -> Result<(), AkitaError> {
        if !records.is_power_of_two() {
            return Err(AkitaError::InvalidProof);
        }
        self.validate_pitches::<P>(records, cells)
    }

    pub fn validate_pitches<P: ParamSet>(
        &self,
        records: usize,
        cells: usize,
    ) -> Result<(), AkitaError> {
        let (main, sampled) = Self::physical_pitches::<P>(records, cells)?;
        self.validate_lengths(main, sampled)?;
        if !self.challenge.iter().all(|c| (-1..=1).contains(c)) {
            return Err(AkitaError::InvalidProof);
        }
        Ok(())
    }

    pub fn validate_lengths(&self, main: usize, sampled: usize) -> Result<(), AkitaError> {
        let lengths = [
            self.z.len(),
            self.low.len(),
            self.hints.sign.len(),
            self.hints.step.len(),
            self.hints.wrap.len(),
            self.hints.high.len(),
        ];
        if lengths != [main; 6] || self.challenge.len() != sampled {
            return Err(AkitaError::InvalidProof);
        }
        Ok(())
    }

    pub fn physical_pitches<P: ParamSet>(
        records: usize,
        cells: usize,
    ) -> Result<(usize, usize), AkitaError> {
        if records == 0 || records > dovetail_types::MAX_RECORDS || cells != P::CELLS_PER_RECORD {
            return Err(AkitaError::InvalidProof);
        }
        let main = records.checked_mul(cells).ok_or(AkitaError::InvalidProof)?;
        let sampled = records
            .checked_mul(RING_COEFFICIENTS)
            .ok_or(AkitaError::InvalidProof)?;
        Ok((main, sampled))
    }

    // The caller has checked every pitch and enumerates t within the batch.
    pub fn project_with<P: ParamSet, const C: usize>(
        &self,
        t: usize,
        hooks: impl ArithmeticHooks,
    ) -> Result<ProjectedRecord<C>, AkitaError> {
        const {
            assert!(C == P::CELLS_PER_RECORD);
        }
        let base = t * C;
        let columns = P::L * RING_COEFFICIENTS;
        let rows = P::LIVE_ROW_CELLS;
        let mut out = ProjectedRecord {
            z: [0; C],
            low: [0; C],
            sign: [0; C],
            step: [0; C],
            wrap: [0; C],
            high: [0; C],
        };
        let z = &self.z[base..base + columns];
        let radius = P::Z_SHIFT_I32;
        if !z.iter().all(|v| (-radius..=radius).contains(v)) {
            return Err(AkitaError::InvalidProof);
        }
        out.z[..columns].copy_from_slice(z);
        let top = i8::try_from(P::TOP_HIGH_PART).expect("four-bit high fits i8");
        for idx in 0..rows {
            let src = base + idx;
            let (low, sign, step, wrap, high) = (
                self.low[src],
                self.hints.sign[src],
                self.hints.step[src],
                self.hints.wrap[src],
                self.hints.high[src],
            );
            if !(0..P::GAMMA2_I32).contains(&low)
                || !(0..=top).contains(&high)
                || !(0..=1).contains(&sign)
                || !hooks.valid_step(step, sign)
                || (wrap != 0 && wrap != if step == -1 { -1 } else { 1 })
            {
                return Err(AkitaError::InvalidProof);
            }
            out.low[idx] = low;
            out.sign[idx] = sign;
            out.step[idx] = step;
            out.wrap[idx] = wrap;
            out.high[idx] = high;
        }
        Ok(out)
    }
}

/// Sum responses and linear lifts against the record weights. Each tile
/// removes the response bias scaled by its own weight sum.
pub fn aggregate<'a, P: ParamSet, const C: usize>(
    records: usize,
    eq_rho: &[Ext2],
    witness: impl Into<ArithmeticWitness<'a>>,
    hooks: impl ArithmeticHooks,
) -> Result<[Vec<Ext2>; 2], AkitaError> {
    const {
        assert!(C == P::CELLS_PER_RECORD);
        let bias = record_bias::<P>();
        let y_max = 2 * (P::HIGH_MASK_U8 as u128 + 1) * P::GAMMA2 as u128 - 1;
        assert!(bias > P::Z_SHIFT as u128 && 2 * bias <= 1 << 20);
        assert!(y_max < 1 << 24);
        assert!(TILE_RECS as u128 * u64::MAX as u128 * (1 << 24) < u128::MAX);
        if P::L == P::BLOCKS {
            // Dense records use unreduced 32-bit weight limbs and the full low encoding.
            assert!(P::LIVE_ROW_CELLS == C && bias > P::Z_SHIFT as u128 + 1);
            assert!(2 * bias < 1 << 20 && P::HIGH_MASK_U8 == 63);
            let max_y = (2 * P::HIGH_MASK_U8 as u128 + 1) * P::GAMMA2 as u128 + ((1 << 22) - 1);
            assert!(max_y < 1 << 24);
            let mass = TILE_RECS as u128 * u32::MAX as u128;
            assert!(mass * max_y <= u64::MAX as u128);
            assert!(mass * (2 * bias) <= u64::MAX as u128);
        }
    };
    let witness = witness.into();
    let bias = record_bias::<P>();
    // Padded records arrive with checked pitches and ternary challenges.
    // The equality weights are local to this reduction.
    if eq_rho.len() != records {
        return Err(AkitaError::InvalidProof);
    }

    let tile = |(index, weights): (usize, &[Ext2])| -> Result<_, AkitaError> {
        let start = index * TILE_RECS;

        if P::L == P::BLOCKS {
            return Ok(dense_tile::<P, C>(
                start,
                weights,
                witness.z,
                witness.low,
                witness.hints,
                bias,
            ));
        }
        let projected =
            (start..start + weights.len()).map(|t| witness.project_with::<P, C>(t, hooks));
        projected_tile::<P, C>(weights, projected, bias)
    };
    let empty = || core::array::from_fn(|_| vec![Ext2::zero(); C]);
    let join = |mut left: [Vec<Ext2>; 2], right: [Vec<Ext2>; 2]| {
        for (dst, src) in left.iter_mut().zip(right) {
            for (a, b) in dst.iter_mut().zip(src) {
                *a += b;
            }
        }
        left
    };

    #[cfg(feature = "parallel")]
    let totals = eq_rho
        .par_chunks(TILE_RECS)
        .enumerate()
        .map(tile)
        .try_reduce(empty, |a, b| Ok(join(a, b)));
    #[cfg(not(feature = "parallel"))]
    let totals = eq_rho
        .chunks(TILE_RECS)
        .enumerate()
        .map(tile)
        .try_fold(empty(), |a, b| b.map(|b| join(a, b)));
    totals
}
