use super::{basis, ext_i64, point, Ext2, One, Zero};
use crate::params::ParamSet;
use crate::sampler_memory::{
    fixed_slot_terminal,
    layout::{PieceLayout, PieceSpec},
    slot_check::{
        evaluate_stage2_summand, pack_witness, FromDenseWitness, SlotCheckKernelFor,
        Stage2Challenges,
    },
    witness::DenseWitness,
};
use dovetail_proof::sumcheck::SumcheckKernel;
use jolt_field::Field;

pub(super) fn prepared<P: ParamSet, const SEED: usize>(
    layout: PieceLayout,
) -> DenseWitness<P, SEED> {
    let tau = P::TAU;
    let mut a = vec![0_i16; 4096];
    let mut b = vec![0_i16; 4096];
    for t in 0..2 {
        let base = 2048 * t;
        let mut memory = [0_i16; 256];
        let mut step = 0;
        for s in 0..264 {
            let accept = if t == 0 {
                s < tau
            } else {
                !(tau - 2..262).contains(&s)
            };
            let byte = if accept { 3 + t } else { 255 };
            a[base + 1536 + s] = i16::try_from(byte).expect("one draw byte");
            a[base + 512 + s] = i16::from(accept);
            if accept {
                let negative = step + 1 < tau && !(step + t).is_multiple_of(2);
                b[base + step] = i16::from(negative);
                b[base + 192 + step] = a[base + 1536 + s];
                b[base + 64 + step] = memory[byte] + 1;
                memory[256 - tau + step] = memory[byte];
                memory[byte] = if negative { -1 } else { 1 };
                step += 1;
            }
        }
        assert_eq!(step, tau);
        for (dst, value) in a[base..base + 256].iter_mut().zip(memory) {
            *dst = value + 1;
        }
    }
    let seeds = vec![[0; SEED]; 2];
    DenseWitness::<P, SEED>::from_sampler_tables((&a, &b), seeds, layout)
        .expect("two completed prepared records")
}

pub(super) fn challenges(layout: &PieceLayout) -> Stage2Challenges {
    let scalars = point(7, 50);
    Stage2Challenges {
        r_a: point(8, 1),
        r_prime_slot: point(9, 10),
        r_t: point(1, 20),
        r_read_slot: point(9, 21),
        r_read_record: point(1, 30),
        rho: point(1, 31),
        r_e: point(6, 32),
        r_c_slot: point(9, 40),
        r_c_record: point(1, 49),
        alpha_addr: scalars[0],
        alpha_c1: scalars[1],
        alpha_c2: scalars[2],
        alpha_sign: scalars[3],
        alpha_read: scalars[4],
        beta_val: scalars[5],
        beta_final: scalars[6],
        gamma_prod: point(layout.num_products(), 60),
    }
}

// Expand each equality factor as (1-r) + (2r-1)b. Each subset
// monomial is a committed column, even for inconsistent products.
struct Piece(Vec<(Ext2, Option<usize>)>);

impl Piece {
    fn new(p: &PieceSpec, r: &[Ext2], complement: bool) -> Self {
        let terms = (0..1 << p.width)
            .map(|subset: usize| {
                let mut coeff = Ext2::one();
                for j in 0..p.width {
                    let bit = r[p.bit_offset + j];
                    let bit = if complement { Ext2::one() - bit } else { bit };
                    coeff *= if subset & (1 << j) == 0 {
                        Ext2::one() - bit
                    } else {
                        bit + bit - Ext2::one()
                    };
                }
                let col = match subset {
                    0 => None,
                    1 => Some(p.bit_col_start),
                    2 => Some(p.bit_col_start + 1),
                    4 => Some(p.bit_col_start + 2),
                    3 => Some(p.prod_cols[0]),
                    5 => Some(p.prod_cols[1]),
                    6 => Some(p.prod_cols[2]),
                    7 => Some(p.prod_cols[3]),
                    _ => unreachable!(),
                };
                (coeff, col)
            })
            .collect();
        Self(terms)
    }

    fn at(&self, x: &[Ext2]) -> Ext2 {
        self.0.iter().fold(Ext2::zero(), |sum, &(coeff, col)| {
            sum + coeff * col.map_or_else(Ext2::one, |c| x[c])
        })
    }
}

// Like PlainSlotCheckKernel in reference.rs, bind a full table for
// each column. Store the six weights densely too, independent of the
// kernel's factored folds, packed addresses and suffix recurrence.
struct Dense<'a> {
    last_label: Ext2,
    layout: &'a PieceLayout,
    ch: &'a Stage2Challenges,
    rows: Vec<Vec<Ext2>>,
    byte: Vec<Piece>,
    target: Vec<Piece>,
    label: Vec<Piece>,
}

impl<'a> Dense<'a> {
    fn new<P: ParamSet, const SEED: usize>(
        w: &'a DenseWitness<P, SEED>,
        ch: &'a Stage2Challenges,
    ) -> Self {
        let prime: Vec<_> = (0..512).map(|s| basis(&ch.r_prime_slot, s)).collect();
        let cell: Vec<_> = (0..264).map(|s| basis(&ch.r_c_slot, s)).collect();
        let mut rows = Vec::with_capacity(1024);
        for t in 0..2 {
            for s in 0..512 {
                let mut x = vec![Ext2::zero(); w.layout.total_columns()];
                if s < 264 {
                    for (value, col) in x.iter_mut().zip(&w.bits) {
                        *value = ext_i64(i64::from(col[264 * t + s]));
                    }
                }
                let suffix =
                    |weights: &[Ext2]| weights.iter().skip(s + 1).fold(Ext2::zero(), |a, &b| a + b);
                let rt = basis(&ch.r_t, t);
                let ct = basis(&ch.r_c_record, t);
                x.extend([
                    ch.alpha_addr * rt * prime[s],
                    rt * (ch.beta_val * suffix(&prime) + ch.beta_final),
                    ct * cell.get(s).copied().unwrap_or_else(Ext2::zero),
                    ch.alpha_c1 * ct * suffix(&cell),
                    ch.alpha_sign * basis(&ch.rho, t),
                    ch.alpha_read * basis(&ch.r_read_slot, s) * basis(&ch.r_read_record, t),
                ]);
                rows.push(x);
            }
        }
        let pieces = |specs: &[PieceSpec], r: &[Ext2], comp| {
            specs.iter().map(|p| Piece::new(p, r, comp)).collect()
        };
        Self {
            last_label: ext_i64(i64::try_from(P::TAU - 1).expect("six-bit label")),
            layout: &w.layout,
            ch,
            rows,
            byte: pieces(w.layout.byte_pieces(), &ch.r_a, false),
            target: pieces(w.layout.counter_pieces(), &ch.r_a, true),
            label: pieces(w.layout.counter_pieces(), &ch.r_e, false),
        }
    }

    fn value(&self, row: &[Ext2]) -> Ext2 {
        let (x, w) = row.split_at(self.layout.total_columns());
        let six = |base: usize| (0..6).fold(Ext2::zero(), |v, j| v + ext_i64(1 << j) * x[base + j]);
        let eval = |pieces: &[Piece]| pieces.iter().fold(Ext2::one(), |a, p| a * p.at(x));
        let byte = eval(&self.byte);
        let target = self.ch.r_a[6] * self.ch.r_a[7] * eval(&self.target);
        let inactive = self
            .layout
            .counter_pieces()
            .iter()
            .fold(Ext2::one(), |v, p| v * x[p.top_prod_col()]);
        let active = Ext2::one() - inactive;
        let a = x[6];
        let v = x[7] - x[8];
        let sign = Ext2::one() - ext_i64(2) * x[9];
        let counter = six(0) - self.last_label - ext_i64(64) * inactive;
        let compare = six(10) + ext_i64(64) * (a - active)
            - x[self.layout.z_hi_col()] * active * (ext_i64(63) - six(16) - six(0));
        let mut value = w[0] * a * byte + w[1] * a * (target * v + byte * (sign - v));
        value += self.ch.alpha_c1 * w[2] * counter + w[3] * a;
        value += self.ch.alpha_c2 * w[2] * compare;
        value += w[4] * a * sign * eval(&self.label) + w[5] * v;
        for (p, gamma) in self.layout.product_rules().iter().zip(&self.ch.gamma_prod) {
            value += *gamma * w[2] * (x[p.product] - x[p.left] * x[p.right]);
        }
        value
    }

    fn at(&self, r: Ext2) -> Vec<Vec<Ext2>> {
        self.rows
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| {
                pair[0]
                    .iter()
                    .zip(&pair[1])
                    .map(|(&a, &b)| (Ext2::one() - r) * a + r * b)
                    .collect()
            })
            .collect()
    }

    fn sum(&self, rows: &[Vec<Ext2>]) -> Ext2 {
        rows.iter()
            .fold(Ext2::zero(), |sum, row| sum + self.value(row))
    }

    // Lagrange coefficients from the dense reference at every node.
    fn coefficients(&self) -> Vec<Ext2> {
        let d = self.layout.stage2_degree();
        let nodes: Vec<_> = (0..=d)
            .map(|i| ext_i64(i64::try_from(i).expect("degree at most seven")))
            .collect();
        let mut coeffs = vec![Ext2::zero(); d + 1];
        for (i, &node) in nodes.iter().enumerate() {
            let mut poly = vec![Ext2::one()];
            let mut denom = Ext2::one();
            for (j, &other) in nodes.iter().enumerate() {
                if j != i {
                    denom *= node - other;
                    poly.push(Ext2::zero());
                    for k in (1..poly.len()).rev() {
                        poly[k] = poly[k - 1] - other * poly[k];
                    }
                    poly[0] *= -other;
                }
            }
            let inv = denom.inverse().expect("distinct nodes");
            let weight = self.sum(&self.at(node)) * inv;
            for (out, c) in coeffs.iter_mut().zip(poly) {
                *out += c * weight;
            }
        }
        coeffs
    }
}

fn fixed<P: ParamSet>(x: &[Ext2], ch: &Stage2Challenges, y: &[Ext2], z: &[Ext2]) -> Ext2 {
    fixed_slot_terminal::<P>(
        x.try_into().expect("31 fixed leaves"),
        &ch.r_a,
        &ch.r_prime_slot,
        &ch.r_t,
        &ch.r_read_slot,
        &ch.r_read_record,
        &ch.rho,
        &ch.r_e,
        &ch.r_c_slot,
        &ch.r_c_record,
        ch.alpha_addr,
        ch.alpha_c1,
        ch.alpha_c2,
        ch.alpha_sign,
        ch.alpha_read,
        ch.beta_val,
        ch.beta_final,
        ch.gamma_prod
            .as_slice()
            .try_into()
            .expect("seven product weights"),
        y,
        z,
    )
}

pub(super) fn run<P: ParamSet, const SEED: usize>(
    w: &DenseWitness<P, SEED>,
    ch: &Stage2Challenges,
    y: &[Ext2],
    z: Ext2,
) -> (Ext2, Ext2) {
    let mut dense = Dense::new(w, ch);
    let initial = dense.sum(&dense.rows);
    let mut kernel = if w.layout.total_columns() == 31 {
        let (words, masks) = pack_witness(w);
        SlotCheckKernelFor::<P>::from_packed(words, masks, w.layout.clone(), ch, initial)
    } else {
        SlotCheckKernelFor::<P>::new(w, ch, initial)
    };
    assert_eq!(kernel.num_rounds(), 10);
    assert_eq!(kernel.degree_bound(), w.layout.stage2_degree());
    let mut claim = kernel.input_claim();
    for (round, &r) in y.iter().chain([&z]).enumerate() {
        assert!(kernel.leaves().is_none());
        let poly = kernel
            .round_polynomial(round, claim)
            .expect("prepared round");
        let mut actual = poly.coefficients().to_vec();
        assert!(actual.len() <= kernel.degree_bound() + 1);
        actual.resize(kernel.degree_bound() + 1, Ext2::zero());
        assert_eq!(actual, dense.coefficients(), "round {round}");
        let endpoints = poly.evaluate(Ext2::zero()) + poly.evaluate(Ext2::one());
        assert_eq!(endpoints, claim);
        dense.rows = dense.at(r);
        claim = dense.sum(&dense.rows);
        assert_eq!(poly.evaluate(r), claim, "bind {round}");
        kernel.bind_challenge(round, r).expect("ordered bind");
        kernel.assert_folded_rows(&dense.rows);
    }
    kernel.finish().expect("ten binds");
    let leaves = kernel.leaves().expect("terminal openings");
    assert_eq!(leaves, dense.rows[0][..w.layout.total_columns()]);
    let standalone = evaluate_stage2_summand::<P>(&w.layout, &leaves, ch, y, &[z]);
    assert_eq!(standalone, claim);
    if leaves.len() == 31 {
        assert_eq!(fixed::<P>(&leaves, ch, y, &[z]), claim);
    }
    (initial, standalone)
}

pub(super) fn isolated(sign: bool) -> Stage2Challenges {
    let mut ch = challenges(&PieceLayout::two_bit());
    ch.alpha_addr = Ext2::zero();
    ch.alpha_c1 = ext_i64(i64::from(!sign));
    ch.alpha_c2 = Ext2::zero();
    ch.alpha_sign = ext_i64(i64::from(sign));
    ch.alpha_read = Ext2::zero();
    ch.beta_val = Ext2::zero();
    ch.beta_final = Ext2::zero();
    ch.gamma_prod.fill(Ext2::zero());
    ch.r_c_slot = super::vertex(9, 263);
    ch.r_c_record = super::vertex(1, 0);
    ch.rho = super::vertex(1, 1);
    ch.r_e = super::vertex(6, 0);
    ch
}
