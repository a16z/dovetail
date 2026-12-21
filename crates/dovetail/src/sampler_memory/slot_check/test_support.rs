#[cfg(feature = "parallel")]
use super::tile_size_for;
use super::{
    ext_i64, slot_masks, Ext2, One, ParamSet, PieceLayout, PieceLinear, SlotCheckKernelFor,
    Stage2Challenges, Zero, COL_ACCEPT, COL_BYTE, COL_COUNTER, COL_PRODUCTS, COL_SIGN, COL_SLACK,
    COL_V_MINUS, COL_V_PLUS,
};
use crate::sampler_memory::{
    field_ops::{eq_point, lt_point},
    live_weights::{live_eq_weight, live_strict_prefix},
    witness::DenseWitness,
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Evaluate the batched Stage-2 summand at the terminal point `(r_s_slot, r_s_record)`
/// from the `layout.total_columns()` column openings `x`.
#[must_use]
pub fn evaluate_stage2_summand<P: ParamSet>(
    layout: &PieceLayout,
    x: &[Ext2],
    ch: &Stage2Challenges,
    r_s_slot: &[Ext2],
    r_s_record: &[Ext2],
) -> Ext2 {
    debug_assert_eq!(x.len(), layout.total_columns());
    let one = Ext2::one();
    let weighted6 = |first: usize| -> Ext2 {
        (0..6).fold(Ext2::zero(), |sum, h| {
            sum + x[first + h] * ext_i64(1_i64 << h)
        })
    };

    let counter = weighted6(COL_COUNTER);
    let slack = weighted6(COL_SLACK);
    let b_lo = weighted6(COL_BYTE);

    let all = layout
        .counter_pieces()
        .iter()
        .fold(one, |prod, piece| prod * x[piece.top_prod_col()]);
    let active = one - all;
    let accept = x[COL_ACCEPT];
    let read_val = x[COL_V_PLUS] - x[COL_V_MINUS];
    let signed = one - x[COL_SIGN] - x[COL_SIGN];
    let z_hi = x[layout.z_hi_col()];

    let byte_eq = layout.byte_pieces().iter().fold(one, |prod, &piece| {
        prod * PieceLinear::from_point(piece, &ch.r_a, false).eval(x)
    });
    let top_addr = ch.r_a[6] * ch.r_a[7];
    let target_eq = layout
        .counter_pieces()
        .iter()
        .fold(top_addr, |prod, &piece| {
            prod * PieceLinear::from_point(piece, &ch.r_a, true).eval(x)
        });
    let label_eq = layout.counter_pieces().iter().fold(one, |prod, &piece| {
        prod * PieceLinear::from_point(piece, &ch.r_e, false).eval(x)
    });

    let eq_r_t = eq_point(&ch.r_t, r_s_record);
    let eq_r_c_rec = eq_point(&ch.r_c_record, r_s_record);
    let eq_r_c_cell = live_eq_weight(P::LIVE_DRAWS, &ch.r_c_slot, r_s_slot) * eq_r_c_rec;

    let addr_term =
        ch.alpha_addr * eq_point(&ch.r_prime_slot, r_s_slot) * eq_r_t * accept * byte_eq;
    let mem_term = eq_r_t
        * (ch.beta_val * lt_point(r_s_slot, &ch.r_prime_slot) + ch.beta_final)
        * accept
        * (target_eq * read_val + byte_eq * (signed - read_val));
    let last_step = {
        let counter = i64::try_from(P::TAU - 1).expect("active counter below 63");
        ext_i64(counter)
    };
    let sixty_four = ext_i64(64);
    let sixty_three = ext_i64(63);
    let c1_term = {
        let prefix = live_strict_prefix(P::LIVE_DRAWS, r_s_slot, &ch.r_c_slot);
        let local = eq_r_c_cell * (counter - sixty_four * all - last_step);
        ch.alpha_c1 * (local + eq_r_c_rec * prefix * accept)
    };
    let c2_term = ch.alpha_c2
        * eq_r_c_cell
        * (slack - z_hi * active * (sixty_three - b_lo - counter) - sixty_four * (active - accept));
    let sign_term = ch.alpha_sign * eq_point(&ch.rho, r_s_record) * accept * signed * label_eq;
    let read_term = ch.alpha_read
        * eq_point(&ch.r_read_slot, r_s_slot)
        * eq_point(&ch.r_read_record, r_s_record)
        * read_val;

    let mut prod_inner = Ext2::zero();
    for (rule, &gamma) in layout.product_rules().iter().zip(&ch.gamma_prod) {
        prod_inner += gamma * (x[rule.product] - x[rule.left] * x[rule.right]);
    }
    let prod_term = eq_r_c_cell * prod_inner;

    addr_term + mem_term + c1_term + c2_term + sign_term + read_term + prod_term
}

fn pack_slots<P: ParamSet, const SEED: usize>(
    witness: &DenseWitness<P, SEED>,
    inactive_mask: u64,
    inactive_val: u64,
) -> Vec<u64> {
    let total_cols = witness.layout.total_columns();
    let rules = witness.layout.product_rules();
    let col_slices: Vec<&[u8]> = witness.bits[..total_cols]
        .iter()
        .map(Vec::as_slice)
        .collect();
    let mut packed = vec![0_u64; P::LIVE_DRAWS * witness.records];
    let fill_rec = |(t, dst): (usize, &mut [u64])| {
        let base = P::LIVE_DRAWS * t;
        let mut c = 0_usize;
        while c + 4 <= total_cols {
            let s0 = &col_slices[c][base..base + P::LIVE_DRAWS];
            let s1 = &col_slices[c + 1][base..base + P::LIVE_DRAWS];
            let s2 = &col_slices[c + 2][base..base + P::LIVE_DRAWS];
            let s3 = &col_slices[c + 3][base..base + P::LIVE_DRAWS];
            for i in 0..P::LIVE_DRAWS {
                dst[i] |= (u64::from(s0[i] != 0) << c)
                    | (u64::from(s1[i] != 0) << (c + 1))
                    | (u64::from(s2[i] != 0) << (c + 2))
                    | (u64::from(s3[i] != 0) << (c + 3));
            }
            c += 4;
        }
        while c < total_cols {
            let src = &col_slices[c][base..base + P::LIVE_DRAWS];
            for (slot_word, &b) in dst.iter_mut().zip(src) {
                *slot_word |= u64::from(b != 0) << c;
            }
            c += 1;
        }
        for slot_word in dst.iter_mut() {
            let w = *slot_word;
            let mut bad = 0_u64;
            for rule in rules {
                bad |= (w >> rule.product) ^ ((w >> rule.left) & (w >> rule.right));
            }
            let flags = (u64::from((bad & 1) == 0) << 63)
                | (u64::from((w & inactive_mask) == inactive_val) << 62);
            *slot_word = w | flags;
        }
    };
    #[cfg(feature = "parallel")]
    packed
        .par_chunks_exact_mut(P::LIVE_DRAWS)
        .enumerate()
        .with_min_len(tile_size_for(witness.records))
        .for_each(fill_rec);
    #[cfg(not(feature = "parallel"))]
    packed
        .chunks_exact_mut(P::LIVE_DRAWS)
        .enumerate()
        .for_each(fill_rec);
    packed
}

fn inactive_slot_pattern(layout: &PieceLayout) -> (u64, u64) {
    let mut counter_prod_mask = 0_u64;
    let first_counter_prod = COL_PRODUCTS + layout.num_byte_products();
    for c in first_counter_prod..layout.total_columns() {
        counter_prod_mask |= 1_u64 << c;
    }
    let ibar_mask = 0x3F_u64 << COL_COUNTER;
    let zero_mask = (1_u64 << COL_ACCEPT)
        | (1_u64 << COL_V_PLUS)
        | (1_u64 << COL_V_MINUS)
        | (1_u64 << COL_SIGN)
        | (0x3F_u64 << COL_SLACK);
    let mask = ibar_mask | zero_mask | counter_prod_mask;
    let val = ibar_mask | counter_prod_mask;
    (mask, val)
}

pub(in crate::sampler_memory) fn pack_witness<P: ParamSet, const SEED: usize>(
    witness: &DenseWitness<P, SEED>,
) -> (Vec<u64>, Vec<u64>) {
    let (mask, val) = inactive_slot_pattern(&witness.layout);
    let packed = pack_slots(witness, mask, val);
    let masks = slot_masks::<P>(&packed, witness.layout.total_columns());
    (packed, masks)
}

pub(in crate::sampler_memory) trait FromDenseWitness<P: ParamSet> {
    /// Construct a parallel Stage-2 prover kernel.
    #[must_use]
    fn new<const SEED: usize>(
        witness: &DenseWitness<P, SEED>,
        ch: &Stage2Challenges,
        input_claim: Ext2,
    ) -> Self;
}

impl<P: ParamSet> FromDenseWitness<P> for SlotCheckKernelFor<P> {
    fn new<const SEED: usize>(
        witness: &DenseWitness<P, SEED>,
        ch: &Stage2Challenges,
        input_claim: Ext2,
    ) -> Self {
        let layout = witness.layout.clone();
        let (mask, val) = inactive_slot_pattern(&layout);
        let packed = pack_slots(witness, mask, val);
        Self::from_packed(packed, Vec::new(), layout, ch, input_claim)
    }
}
