//! Stage-2 slot sum-check and product-bit zero-checks (parallel over records,
//! sparse slot structure, packed 64-bit slots, and one-hot piece lookup tables).
//!
//! Batches over seven or nine slot bits followed by the record bits.
//!
//! 1. **Address**: `alpha_addr * eq((r_t, r'_tau), (t, tau)) * acc * eq_piece(r_a, b)`
//!    -> target `ra'(r_a, r_t, r'_tau)`
//! 2. **Memory**: `eq(r_t, t) * (beta_V * LT(tau, r'_tau) + beta_F) * acc *
//!    (eq_piece(r_a, 255 - ibar) * v + eq_piece(r_a, b) * (sigma' - v))`
//!    -> target `beta_V * Val(r') + beta_F * c_hat(r_a, r_t)`
//! 3. **C1 (counter)**: `alpha_c1 * (eq(r_C, (t, tau)) * (ibar - 64 * all - (tau - 1))
//!    + eq(r_{C,t}, t) * LT(tau, r_{C,tau}) * acc)`
//!    -> target `0`
//! 4. **C2 (acceptance)**: `alpha_c2 * eq(r_C, (t, tau)) *
//!    (slk - z_hi * (1 - all) * (63 - b_lo - ibar) - 64 * (1 - all - acc))`
//!    -> target `0`
//! 5. **Sign & completion**: `alpha_sign * eq(rho, t) * acc * sigma' * eq_piece(r_e, ibar)`
//!    -> target `s'`
//! 6. **Read value**: `alpha_read * eq(r_R, (t, tau)) * (v+ - v-)`
//!    -> target `v_R`
//! 7. **Product-bit zero-checks** (`m = 0..P`):
//!    `gamma_m * eq(r_C, (t, tau)) * (p_m - u_m * v_m)`
//!    -> target `0`

use super::field_ops::{
    eq_table_into, fold_in_place, lt_table_into, scale_i64, Eval6, Eval8, MemorySum,
    ProductSum as Ext2Prod,
};
use super::parallel::{for_each_tile_with_scratches, tile_size_for, worker_count};
use super::slot::{
    bounded_polynomial, fold_mask, mul_pieces, strict_suffix, PieceLinear, Round0ByteLut,
};
use super::{compact_records, MAX_SLOTS};
use crate::sampler::{
    layout::{self, PieceLayout, MAX_STAGE2_DEGREE, MAX_TOTAL_COLUMNS},
    slot_masks, Stage2Challenges, FLAG_HONEST_PRODS, FLAG_INACTIVE,
};
use akita_error::AkitaError;
use dovetail_proof::{
    field::{Ext2, Fp},
    sumcheck::{SumcheckKernel, UnivariatePoly},
};
use dovetail_protocol::{
    claims::eq_table_lsb as eq_table,
    sampler::{
        field_ops::ext_i64,
        layout::{
            has_padding, COL_ACCEPT, COL_BYTE, COL_COUNTER, COL_PRODUCTS, COL_SIGN, COL_SLACK,
            COL_V_MINUS, COL_V_PLUS,
        },
    },
};
use dovetail_types::{MlDsa87, ParamSet};
use jolt_field::{Fold, One, Ring, Unreduced, Zero};

mod first_rounds;
mod kernel;
mod packed_rounds;
mod record_rounds;
#[cfg(feature = "test-support")]
mod test_support;

const WEIGHT_ADDRESS: usize = 0;
const WEIGHT_MEMORY: usize = 1;
const WEIGHT_CELL: usize = 2;
const WEIGHT_PREFIX: usize = 3;
const WEIGHT_SIGN: usize = 4;
const WEIGHT_READ: usize = 5;
const NUM_WEIGHTS: usize = 6;

const MAX_PRODUCTS: usize = 16;
const MAX_BYTE_PRODUCTS: usize = 9;

/// Pre-allocated factored `(slot, record)` weight folded in place (zero allocation).
struct FactoredWeight {
    slot: [Ext2; MAX_SLOTS],
    slot_len: usize,
    record: Vec<Ext2>,
    record_len: usize,
}

impl FactoredWeight {
    fn from_slot_and_record<P: ParamSet>(slot: [Ext2; MAX_SLOTS], record: Vec<Ext2>) -> Self {
        let record_len = record.len();
        Self {
            slot,
            slot_len: P::SAMPLER_SLOTS_PADDED,
            record,
            record_len,
        }
    }

    #[inline]
    fn record_pair(&self, pair: usize) -> (Ext2, Ext2) {
        let lo = self.record[2 * pair];
        (lo, self.record[2 * pair + 1] - lo)
    }

    fn bind(&mut self, r: Ext2) {
        if self.slot_len > 1 {
            self.slot_len = fold_in_place(&mut self.slot[..self.slot_len], r);
            if self.slot_len == 1 {
                let last = self.slot[0];
                for val in &mut self.record[..self.record_len] {
                    *val *= last;
                }
                self.slot[0] = Ext2::one();
            }
        } else {
            self.record_len = fold_in_place(&mut self.record[..self.record_len], r);
        }
    }
}

/// Heap-resident per-worker accumulator for round 0 (degree-separated).
struct Round0Acc {
    c1_const: [Ext2; MAX_SLOTS / 2],
    c1_lin: [[Ext2; 2]; MAX_SLOTS / 2],
    c2_quad: [Ext2; MAX_SLOTS / 2],
    c1: [[Ext2; 4]; MAX_SLOTS / 2],
    c2: [[Ext2; 6]; MAX_SLOTS / 2],
    prefix: [[Ext2; 2]; MAX_SLOTS / 2],
    read: [[Ext2; 2]; MAX_SLOTS / 2],
    addr: [Eval6; MAX_SLOTS / 2],
    mem: [Eval6; MAX_SLOTS / 2],
    mem_lead: [Ext2; MAX_SLOTS / 2],
    sign_cls: [[Ext2; 3]; MlDsa87::R0_COUNTER_CLASSES],
    sign_fallback: Eval6,
    prod_quad: [[Ext2; MAX_SLOTS / 2]; MAX_PRODUCTS],
    prod_fallback: [[Ext2; 3]; MAX_SLOTS / 2],
}

impl Round0Acc {
    fn zero() -> Self {
        Self {
            c1_const: [Ext2::zero(); MAX_SLOTS / 2],
            c1_lin: [[Ext2::zero(); 2]; MAX_SLOTS / 2],
            c2_quad: [Ext2::zero(); MAX_SLOTS / 2],
            c1: [[Ext2::zero(); 4]; MAX_SLOTS / 2],
            c2: [[Ext2::zero(); 6]; MAX_SLOTS / 2],
            prefix: [[Ext2::zero(); 2]; MAX_SLOTS / 2],
            read: [[Ext2::zero(); 2]; MAX_SLOTS / 2],
            addr: [Eval6::zero(); MAX_SLOTS / 2],
            mem: [Eval6::zero(); MAX_SLOTS / 2],
            mem_lead: [Ext2::zero(); MAX_SLOTS / 2],
            sign_cls: [[Ext2::zero(); 3]; MlDsa87::R0_COUNTER_CLASSES],
            sign_fallback: Eval6::zero(),
            prod_quad: [[Ext2::zero(); MAX_SLOTS / 2]; MAX_PRODUCTS],
            prod_fallback: [[Ext2::zero(); 3]; MAX_SLOTS / 2],
        }
    }

    fn merge_from<P: ParamSet>(&mut self, other: &Self) {
        for q in 0..P::SAMPLER_SLOTS_PADDED / 2 {
            self.c1_const[q] += other.c1_const[q];
            self.c1_lin[q][0] += other.c1_lin[q][0];
            self.c1_lin[q][1] += other.c1_lin[q][1];
            self.c2_quad[q] += other.c2_quad[q];
            self.mem_lead[q] += other.mem_lead[q];
            self.addr[q] += other.addr[q];
            self.mem[q] += other.mem[q];
            for x in 0..2 {
                self.prefix[q][x] += other.prefix[q][x];
                self.read[q][x] += other.read[q][x];
            }
            for x in 0..3 {
                self.prod_fallback[q][x] += other.prod_fallback[q][x];
            }
            for x in 0..4 {
                self.c1[q][x] += other.c1[q][x];
            }
            for x in 0..6 {
                self.c2[q][x] += other.c2[q][x];
            }
        }
        for cls in 0..P::R0_COUNTER_CLASSES {
            for k in 0..3 {
                self.sign_cls[cls][k] += other.sign_cls[cls][k];
            }
        }
        self.sign_fallback += other.sign_fallback;
        for m in 0..MAX_PRODUCTS {
            for q in 0..P::SAMPLER_SLOTS_PADDED / 2 {
                self.prod_quad[m][q] += other.prod_quad[m][q];
            }
        }
    }
}

/// Heap-resident per-worker accumulator for slot rounds after round 0, with room
/// for `Q` complete pairs. Each term is accumulated only up to its true inner degree:
/// `prefix`/`read` degree 1 (2 pts), `prod` degree 2 (3 coeffs), `c1` degree 3
/// (4 pts), `c2`/`addr`/`sign` degree 5 (6 pts), and `mem` degree 6 (6 pts +
/// leading `X^6` coefficient). Because `WEIGHT_SIGN.slot` is identically `1`,
/// `sign_acc` is summed across all `q`.
struct SmallRoundAcc<const Q: usize> {
    c1_inactive: [Ext2; Q],
    c1_lin: [[Ext2; 2]; Q],
    c2_quad: [[Ext2; 3]; Q],
    // Wide product accumulators can make this array hundreds of KiB.
    // Allocate it directly on the heap, even during worker initialization.
    inactive_prod: Vec<[[Ext2Prod; 3]; Q]>,
    prod_acc: [[Ext2Prod; 3]; Q],
    prefix_acc: [[Ext2; 2]; Q],
    read_acc: [[Ext2; 2]; Q],
    c1_acc: [[Ext2; 4]; Q],
    c2_acc: [[Ext2; 6]; Q],
    addr_acc: [Eval6; Q],
    mem_acc: [MemorySum; Q],
    mem_lead: [Ext2; Q],
    sign_acc: Eval6,
    // The pair crossing the end of a wide row already includes its slot weights.
    tail: Eval8,
}

impl<const Q: usize> SmallRoundAcc<Q> {
    fn zero() -> Self {
        Self {
            c1_inactive: [Ext2::zero(); Q],
            c1_lin: [[Ext2::zero(); 2]; Q],
            c2_quad: [[Ext2::zero(); 3]; Q],
            inactive_prod: vec![[[Ext2Prod::zero(); 3]; Q]; MAX_BYTE_PRODUCTS],
            prod_acc: [[Ext2Prod::zero(); 3]; Q],
            prefix_acc: [[Ext2::zero(); 2]; Q],
            read_acc: [[Ext2::zero(); 2]; Q],
            c1_acc: [[Ext2::zero(); 4]; Q],
            c2_acc: [[Ext2::zero(); 6]; Q],
            addr_acc: [Eval6::zero(); Q],
            mem_acc: [MemorySum::zero(); Q],
            mem_lead: [Ext2::zero(); Q],
            sign_acc: Eval6::zero(),
            tail: Eval8::zero(),
        }
    }

    fn merge_from(&mut self, other: &Self, pairs: usize) {
        for q in 0..pairs {
            self.c1_inactive[q] += other.c1_inactive[q];
            self.c1_lin[q][0] += other.c1_lin[q][0];
            self.c1_lin[q][1] += other.c1_lin[q][1];
            self.c2_quad[q][0] += other.c2_quad[q][0];
            self.c2_quad[q][1] += other.c2_quad[q][1];
            self.c2_quad[q][2] += other.c2_quad[q][2];
            self.mem_lead[q] += other.mem_lead[q];
            self.addr_acc[q] += other.addr_acc[q];
            self.mem_acc[q] += other.mem_acc[q];
            for k in 0..2 {
                self.prefix_acc[q][k] += other.prefix_acc[q][k];
                self.read_acc[q][k] += other.read_acc[q][k];
            }
            for k in 0..3 {
                self.prod_acc[q][k] += other.prod_acc[q][k];
            }
            for x in 0..4 {
                self.c1_acc[q][x] += other.c1_acc[q][x];
            }
            for x in 0..6 {
                self.c2_acc[q][x] += other.c2_acc[q][x];
            }
        }
        self.sign_acc += other.sign_acc;
        self.tail += other.tail;
        for m in 0..MAX_BYTE_PRODUCTS {
            for q in 0..pairs {
                for k in 0..3 {
                    self.inactive_prod[m][q][k] += other.inactive_prod[m][q][k];
                }
            }
        }
    }
}

/// Zero-multiplication honest product-bit basis accumulator for round 1,
/// paired with degree-2 sign accumulators grouped by the monotonic
/// 4-slot counter trajectories `(c0, d1, d2, d3)`.
struct Round1ProdBasis {
    basis: [[[Ext2; 5]; MAX_SLOTS / 4]; MAX_PRODUCTS],
    sign_cls: [[Ext2; 3]; MlDsa87::R1_COUNTER_CLASSES],
}

impl Round1ProdBasis {
    fn zero() -> Self {
        Self {
            basis: [[[Ext2::zero(); 5]; MAX_SLOTS / 4]; MAX_PRODUCTS],
            sign_cls: [[Ext2::zero(); 3]; MlDsa87::R1_COUNTER_CLASSES],
        }
    }

    fn merge_from<P: ParamSet>(&mut self, other: &Self) {
        for m in 0..MAX_PRODUCTS {
            for q in 0..P::SAMPLER_SLOTS_PADDED / 4 {
                for k in 0..5 {
                    self.basis[m][q][k] += other.basis[m][q][k];
                }
            }
        }
        for cls in 0..P::R1_COUNTER_CLASSES {
            for k in 0..3 {
                self.sign_cls[cls][k] += other.sign_cls[cls][k];
            }
        }
    }
}

type Round1Acc = SmallRoundAcc<{ MAX_SLOTS / 4 }>;
type Round2Acc = SmallRoundAcc<{ MAX_SLOTS / 8 }>;
type Round3Acc = SmallRoundAcc<{ MAX_SLOTS / 16 }>;

/// Inputs to the degree-separated slot-round inner evaluator shared by rounds 1..6.
struct SlotPairLines {
    counter_line: Ext2,
    counter_d: Ext2,
    slack_line: Ext2,
    slack_line_d: Ext2,
    margin: Ext2,
    margin_d: Ext2,
    z_hi: Ext2,
    z_hi_d: Ext2,
    acc: Ext2,
    acc_d: Ext2,
    read_v: Ext2,
    read_v_d: Ext2,
    signed: Ext2,
    signed_d: Ext2,
    signed_less_read: Ext2,
    signed_less_read_d: Ext2,
    top_prod_val: [Ext2; 4],
    top_prod_step: [Ext2; 4],
    bp_val: [Ext2; 4],
    bp_step: [Ext2; 4],
    tp_val: [Ext2; 4],
    tp_step: [Ext2; 4],
    lp_val: [Ext2; 4],
    lp_step: [Ext2; 4],
    live: bool,
    has_read: bool,
}

/// Read-only view of the kernel tables and constants during `round_polynomial`.
struct SlotCheckStateFor<P: ParamSet> {
    marker: core::marker::PhantomData<fn() -> P>,
    records: usize,
    layout: PieceLayout,
    total_cols: usize,
    degree: usize,
    packed: Vec<u64>,
    // After slot round 3, one mask per column plus the inactive mask per half.
    // Wide records have five such groups, with eight valid lanes in the fifth.
    masks: Vec<u64>,
    tables: Vec<Ext2>,
    active_records: usize,
    weights: [FactoredWeight; NUM_WEIGHTS],
    byte_pieces: Vec<PieceLinear>,
    target_pieces: Vec<PieceLinear>,
    label_pieces: Vec<PieceLinear>,
    alpha_c1: Ext2,
    alpha_c2: Ext2,
    gamma_prod: Vec<Ext2>,
}

/// Parallel Stage-2 prover kernel.
pub struct SlotCheckKernelFor<P: ParamSet> {
    state: SlotCheckStateFor<P>,
    num_rounds: usize,
    input_claim: Ext2,
    bound_slot: [Ext2; MlDsa87::SAMPLER_SLOT_BITS],
    bound_slot_len: usize,
    pending_evals: Option<[Ext2; MAX_STAGE2_DEGREE + 1]>,
    bound_count: usize,
}

#[cfg(feature = "test-support")]
impl<P: ParamSet> SlotCheckStateFor<P> {
    // Only a compact row is addressable. A partial or wholly absent half
    // contributes no column mass, regardless of the neighboring record.
    fn project_half(&self, row: &[u64], start: usize, basis: &[Ext2], out: &mut [Ext2]) {
        for (&word, &weight) in row.get(start..).unwrap_or_default().iter().zip(basis) {
            for (c, value) in out[..self.total_cols].iter_mut().enumerate() {
                if word & (1 << c) != 0 {
                    *value += weight;
                }
            }
        }
    }

    fn weighted_value(&self, x: &[Ext2], w: &[Ext2; NUM_WEIGHTS]) -> Ext2 {
        let piece_product =
            |pieces: &[PieceLinear]| pieces.iter().fold(Ext2::one(), |prod, p| prod * p.eval(x));
        let inactive = self
            .layout
            .counter_pieces()
            .iter()
            .fold(Ext2::one(), |prod, p| prod * x[p.top_prod_col()]);
        let mut residual = Ext2::zero();
        for (p, &gamma) in self.layout.product_rules().iter().zip(&self.gamma_prod) {
            residual += gamma * (x[p.product] - x[p.left] * x[p.right]);
        }
        dovetail_protocol::sampler::Products {
            inactive,
            high_byte: x[self.layout.z_hi_col()],
            byte: piece_product(&self.byte_pieces),
            target: piece_product(&self.target_pieces),
            label: piece_product(&self.label_pieces),
            residual,
        }
        .weighted_value::<P>(x, w, self.alpha_c1, self.alpha_c2)
    }

    fn add_pair(
        &self,
        lo: &[Ext2],
        hi: &[Ext2],
        weights: [(Ext2, Ext2); NUM_WEIGHTS],
        sums: &mut [Ext2],
    ) {
        let mut x = [Ext2::zero(); MAX_TOTAL_COLUMNS];
        x[..self.total_cols].copy_from_slice(lo);
        let mut w = weights.map(|(value, _)| value);
        for sum in sums {
            *sum += self.weighted_value(&x, &w);
            for (c, dst) in x[..self.total_cols].iter_mut().enumerate() {
                *dst += hi[c] - lo[c];
            }
            for (dst, (_, delta)) in w.iter_mut().zip(&weights) {
                *dst += *delta;
            }
        }
    }
}
