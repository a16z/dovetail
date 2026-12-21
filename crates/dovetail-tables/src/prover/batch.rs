//! Secret table construction from the landed native witness/statement crates.
//!
//! Each coefficient of the approximate commitment and its hint bit give the
//! cells `(L, s, delta, e)` of the signed hint tuple, and each record's hint
//! count gives its slack. This checks shape and source windows and that the
//! tuple's high part is the recovered one. The aggregate prover handles
//! the module congruence. The sampler columns are zero until
//! [`Batch::with_sampler`] attaches the private derivation tables.
use crate::relation::RowPublic;
use crate::witness::RowWitness;
use crate::{
    batch_layout::{BatchLayout, Column, RING},
    challenge::derive::{layout::A_CHALLENGE, prover::SamplerTables},
    profile::LaneProfile,
    prover::quotient::QuotientWitness,
    public::{PublicError, PublicTables},
};
use dovetail_mldsa::{
    bounded::{BoundedVerifyingKey, PreparedRecord},
    hint_tuple::hint_tuple_for,
    ParameterSet, Poly,
};
use dovetail_proof::cells::SignedCells;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::sync::Arc;

/// A cell of an integer table that a reduction of the lane reads as a 64-bit
/// integer: a signed 64-bit cell, or a narrower signed cell of a table whose
/// values fit it.
pub use dovetail_proof::cells::SignedCell as Cell;

mod error;
pub use error::BatchError;

/// Prover-owned main columns and uncommitted working inputs.
#[derive(Debug)]
pub struct Batch {
    layout: BatchLayout,
    /// The columns of 64-bit cells, by column index. The response, the
    /// shifted low part, the columns `s`, `delta` and `e` and the two
    /// sampler columns have no cell here: `words`, `tuple` and `sampler`
    /// hold them.
    columns: [Arc<Vec<i64>>; COLUMNS],
    /// The sampler columns A and B, in cells of 16 bits.
    sampler: [Arc<Vec<i16>>; SAMPLER_COLUMNS],
    /// The response and the shifted low part, in cells of 32 bits.
    words: [Vec<i32>; WORD_COLUMNS],
    /// `s`, `delta` and `e`, in this order, one table per column, in cells
    /// of one byte. The allocation is shared with whoever
    /// [`Self::shared_cells`] lent it to, so a cell is changed through
    /// `Arc::make_mut` alone, which changes a copy while another holder
    /// lives.
    tuple: Arc<Vec<Vec<i8>>>,
    public: PublicTables,
    /// The private challenge, in cells of one byte.
    challenge: Vec<i8>,
    /// The recovered high part, in cells of one byte.
    w1_prime: Vec<i8>,
}
impl Batch {
    /// Reject the count, profile, module shapes and source windows. Every
    /// supplied row is live; no records are padded.
    pub fn from_rows(
        profile: LaneProfile,
        rows: &[(&RowPublic, &RowWitness)],
    ) -> Result<Self, BatchError> {
        if rows.len() != profile.batch_size() {
            return Err(BatchError::Shape);
        }
        let mut builder = BatchBuilder::new(profile);
        let targets = builder.rows();
        #[cfg(feature = "parallel")]
        let records = targets.into_par_iter().zip(rows.par_iter());
        #[cfg(not(feature = "parallel"))]
        let records = targets.into_iter().zip(rows);
        let checks = records
            .map(|(target, &(public, witness))| target.write(public, witness))
            .collect();
        builder.finish(checks, || {
            let public_rows = rows.iter().map(|(public, _)| *public).collect::<Vec<_>>();
            PublicTables::from_rows(profile, &public_rows)
        })
    }
    /// Share the immutable sampler tables. Only A's challenge cells are checked
    /// against each record's private challenge as `c + 1`. This does not
    /// authenticate signature identity or the sampler's hash input; content
    /// authentication remains a separate proof obligation.
    /// No other column changes. On error, the consumed batch is dropped.
    pub fn with_sampler(mut self, sampler: &SamplerTables) -> Result<Self, BatchError> {
        let row_cells = self.layout.row_cells();
        if sampler.profile() != self.profile()
            || sampler.a().len() != self.layout.cells()
            || sampler.b().len() != self.layout.cells()
        {
            return Err(BatchError::Sampler);
        }
        #[cfg(feature = "parallel")]
        let records = sampler
            .a()
            .par_chunks_exact(row_cells)
            .zip(self.challenge.par_chunks_exact(RING));
        #[cfg(not(feature = "parallel"))]
        let mut records = sampler
            .a()
            .chunks_exact(row_cells)
            .zip(self.challenge.as_chunks::<RING>().0);
        let encodes_challenge = records.all(|(a, c)| {
            a[A_CHALLENGE..A_CHALLENGE + RING]
                .iter()
                .zip(c)
                .all(|(&a, &c)| i64::from(a) == i64::from(c) + 1)
        });
        if !encodes_challenge {
            return Err(BatchError::Sampler);
        }
        self.sampler = sampler.shared_columns();
        Ok(self)
    }
    /// Replace a semantic cell before commitment in malicious-witness tests.
    /// A cell of `s`, `delta` or `e` is changed in a copy of the three
    /// tables while a holder of [`Self::shared_cells`] lives: that holder
    /// keeps the tables of before the change.
    ///
    /// # Panics
    ///
    /// Panics outside a rejection scope, for a value of `s`, `delta` or `e`
    /// that does not fit the one byte of a cell of these columns, for a
    /// value of the response or of the shifted low part that does not fit
    /// the 32 bits of a cell of these columns, and for a value of a sampler
    /// column that does not fit the 16 bits of a cell of these columns.
    #[cfg(feature = "test-hooks")]
    pub fn rejection_cell(&mut self, column: Column, cell: usize, value: i64) {
        assert!(dovetail_proof::rejection::active());
        if let Some(slot) = tuple_slot(column) {
            Arc::make_mut(&mut self.tuple)[slot][cell] = rejection_byte(value);
        } else if let Some(slot) = word_slot(column) {
            self.words[slot][cell] = rejection_word(value);
        } else if let Some(slot) = sampler_slot(column) {
            Arc::make_mut(&mut self.sampler[slot])[cell] = rejection_short(value);
        } else {
            Arc::make_mut(&mut self.columns[column.index()])[cell] = value;
        }
    }

    /// Trusted layout chosen before table construction.
    #[must_use]
    pub const fn layout(&self) -> BatchLayout {
        self.layout
    }
    /// Profile selecting this batch's source contracts and catalogs.
    #[must_use]
    pub const fn profile(&self) -> LaneProfile {
        self.layout.profile()
    }
    /// Borrow one immutable column of 64-bit cells by its stable identity:
    /// the slack. The cells of 32 bits of the response and of the shifted
    /// low part are lent by [`Self::words`], the cells of one byte of `s`,
    /// `delta` and `e` by [`Self::tuple`] and [`Self::cells`], and the cells
    /// of 16 bits of the sampler columns by [`Self::sampler`] and
    /// [`Self::cells`].
    ///
    /// # Panics
    ///
    /// Panics for the response, the shifted low part, `s`, `delta`, `e` and
    /// the two sampler columns.
    #[must_use]
    pub fn column(&self, column: Column) -> &[i64] {
        assert!(
            sampler_slot(column).is_none(),
            "{} is held in cells of 16 bits",
            column.name()
        );
        assert!(
            word_slot(column).is_none(),
            "{} is held in cells of 32 bits",
            column.name()
        );
        assert!(
            tuple_slot(column).is_none(),
            "{} is held in cells of one byte",
            column.name()
        );
        &self.columns[column.index()]
    }
    /// The response and the shifted low part, in this order, in the cells
    /// of 32 bits the batch holds them in: one cell per coefficient of
    /// every module index. The cells are the canonical allocations.
    #[must_use]
    pub fn words(&self) -> [&[i32]; WORD_COLUMNS] {
        self.words.each_ref().map(Vec::as_slice)
    }
    /// The sampler columns A and B, in this order, in the cells of 16 bits
    /// the batch holds them in: zero unless [`Self::with_sampler`] replaced
    /// them, and then the allocations of the sampler tables themselves.
    #[must_use]
    pub fn sampler(&self) -> [&[i16]; SAMPLER_COLUMNS] {
        self.sampler.each_ref().map(|table| table.as_slice())
    }
    /// The cells of one immutable column by its stable identity, in the
    /// width the batch holds them in: any column but the response and the
    /// shifted low part, whose cells of 32 bits [`Self::words`] lends. The
    /// slack has one cell per record and every other column one per
    /// coefficient of every module index. The sampler columns are zero unless
    /// [`Self::with_sampler`] replaced them. The cells are the canonical
    /// allocations, including the shared sampler columns.
    ///
    /// # Panics
    ///
    /// Panics for the response and the shifted low part.
    #[must_use]
    pub fn cells(&self, column: Column) -> SignedCells<'_> {
        assert!(
            word_slot(column).is_none(),
            "{} is held in cells of 32 bits",
            column.name()
        );
        if let Some(slot) = tuple_slot(column) {
            SignedCells::Narrow(&self.tuple[slot])
        } else if let Some(slot) = sampler_slot(column) {
            SignedCells::Short(&self.sampler[slot])
        } else {
            SignedCells::Wide(&self.columns[column.index()])
        }
    }
    /// Every main column but the response and the shifted low part, in
    /// index order, each as [`Self::cells`] lends it.
    #[must_use]
    pub fn columns(&self) -> [SignedCells<'_>; LENT_COLUMNS] {
        LENT.map(|column| self.cells(column))
    }
    /// The tables of `columns`, one per column in their order, in the shared
    /// allocation the batch holds them in: for `s`, `delta` and `e` in this
    /// order, the three tables that [`Self::cells`] lends for them. `None`
    /// for any other list of columns. A clone of the result keeps the three
    /// tables alive after the batch is released, and reads the cells of the
    /// time of the clone.
    #[must_use]
    pub fn shared_cells(&self, columns: &[Column]) -> Option<&Arc<Vec<Vec<i8>>>> {
        columns
            .iter()
            .map(|&column| tuple_slot(column))
            .eq((0..TUPLE_COLUMNS).map(Some))
            .then_some(&self.tuple)
    }
    /// The cells of `s`, `delta` and `e`, in this order.
    fn signed_tuple(&self) -> [&[i8]; TUPLE_COLUMNS] {
        std::array::from_fn(|slot| self.tuple[slot].as_slice())
    }
    /// The tables `(s, delta, e, w1)` that the zero-check of the signed
    /// tuple reads, in its order: three committed columns and the recovered
    /// high part.
    #[must_use]
    pub fn tuple(&self) -> [&[i8]; 4] {
        let high = self.w1_prime.as_slice();
        let [sign, step, wrap] = self.signed_tuple();
        [sign, step, wrap, high]
    }
    /// The cells that the quotient per row reads: the response, the private
    /// challenge, the tuple's columns and the recovered high part.
    #[must_use]
    pub fn quotient_witness(&self) -> QuotientWitness<'_, i8, i32, i8> {
        let challenge = self.challenge.as_slice();
        let [response, low] = self.words();
        let [sign, step, wrap] = self.signed_tuple();
        QuotientWitness {
            response,
            challenge,
            sign,
            low,
            step,
            wrap,
            high: &self.w1_prime,
        }
    }
    /// Transfer the challenge used by the quotient to its final reader.
    /// The returned job owns the other columns and frees them when run.
    pub fn into_quotient_challenge(mut self) -> (Vec<i8>, impl FnOnce() + Send) {
        let challenge = std::mem::take(&mut self.challenge);
        (challenge, move || drop(self))
    }

    /// The public tables of the batch's keys; the verifier derives its own.
    #[must_use]
    pub const fn public(&self) -> &PublicTables {
        &self.public
    }
    /// Private challenge working table, row/coefficient order, in the cells
    /// of one byte the batch holds it in; the sampler reduction authenticates
    /// it.
    #[must_use]
    pub fn challenge(&self) -> &[i8] {
        &self.challenge
    }
    /// Recovered high parts in coefficient order.
    #[must_use]
    pub fn w1_prime(&self) -> &[i8] {
        &self.w1_prime
    }
}

/// Main columns of [`Column`].
const COLUMNS: usize = Column::ALL.len();
/// Witness columns of [`Column`], in index order, before the sampler slots.
const WITNESS_COLUMNS: usize = Column::SamplerA.index();
/// The columns `s`, `delta` and `e` of the signed tuple, which the batch
/// holds in cells of one byte.
const TUPLE_COLUMNS: usize = 3;
/// The response and the shifted low part, which the batch holds in cells
/// of 32 bits.
const WORD_COLUMNS: usize = 2;
/// The sampler columns A and B, which the batch holds in cells of 16 bits.
const SAMPLER_COLUMNS: usize = 2;
/// The witness column of 64-bit cells: the slack.
const WIDE_COLUMNS: usize = WITNESS_COLUMNS - WORD_COLUMNS - TUPLE_COLUMNS;
/// Main columns that [`Batch::cells`] lends: every column but the response
/// and the shifted low part.
const LENT_COLUMNS: usize = COLUMNS - WORD_COLUMNS;
/// The columns that [`Batch::cells`] lends, in index order.
const LENT: [Column; LENT_COLUMNS] = [
    Column::S,
    Column::Delta,
    Column::E,
    Column::Slack,
    Column::SamplerA,
    Column::SamplerB,
];

/// The place of a column among the columns `s`, `delta` and `e`, in this
/// order; `None` for any other column.
const fn tuple_slot(column: Column) -> Option<usize> {
    match column {
        Column::S => Some(0),
        Column::Delta => Some(1),
        Column::E => Some(2),
        Column::Z | Column::L | Column::Slack | Column::SamplerA | Column::SamplerB => None,
    }
}

/// The place of a column among the response and the shifted low part, in
/// this order; `None` for any other column.
const fn word_slot(column: Column) -> Option<usize> {
    match column {
        Column::Z => Some(0),
        Column::L => Some(1),
        Column::S
        | Column::Delta
        | Column::E
        | Column::Slack
        | Column::SamplerA
        | Column::SamplerB => None,
    }
}

/// The place of a column among the sampler columns A and B, in this order;
/// `None` for any other column.
const fn sampler_slot(column: Column) -> Option<usize> {
    match column {
        Column::SamplerA => Some(0),
        Column::SamplerB => Some(1),
        Column::Z | Column::L | Column::S | Column::Delta | Column::E | Column::Slack => None,
    }
}

/// A cell of `s`, `delta`, `e`, of the high part or of the challenge as one
/// byte. The tuple recipe gives `s` in `{0, 1}`, `delta` and `e` in
/// `{-1, 0, 1}` and a high part in `[0, 44)`, and the row check admits a
/// high part of the public row in `[0, 44)` only and a challenge of the
/// public row in `{-1, 0, 1}` only.
fn tuple_byte(cell: i32) -> i8 {
    i8::try_from(cell).expect("a cell of the signed tuple fits one byte")
}

/// The value that a rejection test writes into a cell of one byte.
#[cfg(feature = "test-hooks")]
fn rejection_byte(value: i64) -> i8 {
    i8::try_from(value).expect("a rejection value of a tuple cell fits one byte")
}

/// The value that a rejection test writes into a cell of 32 bits.
#[cfg(feature = "test-hooks")]
fn rejection_word(value: i64) -> i32 {
    i32::try_from(value).expect("a rejection value of a cell of 32 bits fits it")
}

/// The value that a rejection test writes into a cell of 16 bits.
#[cfg(feature = "test-hooks")]
fn rejection_short(value: i64) -> i16 {
    i16::try_from(value).expect("a rejection value of a sampler cell fits 16 bits")
}

/// Main columns under construction. The columns start as zero and each record
/// owns one disjoint row of every witness column, so records can be written
/// in any order and from any thread, each cell once. The sampler columns are
/// made at [`BatchBuilder::finish`], as zero.
#[derive(Debug)]
pub struct BatchBuilder {
    layout: BatchLayout,
    /// The columns of 64-bit cells, by column index; the response, the
    /// shifted low part, `s`, `delta`, `e` and the sampler columns have no
    /// cell here.
    columns: [Vec<i64>; COLUMNS],
    /// The response and the shifted low part, in cells of 32 bits.
    words: [Vec<i32>; WORD_COLUMNS],
    /// `s`, `delta` and `e`, in cells of one byte.
    tuple: [Vec<i8>; TUPLE_COLUMNS],
    /// The private challenge, in cells of one byte.
    challenge: Vec<i8>,
    w1_prime: Vec<i8>,
}
impl BatchBuilder {
    #[must_use]
    pub fn new(profile: LaneProfile) -> Self {
        let layout = BatchLayout::new(profile);
        Self {
            layout,
            columns: Column::ALL.map(|column| {
                if word_slot(column).is_some()
                    || tuple_slot(column).is_some()
                    || sampler_slot(column).is_some()
                {
                    Vec::new()
                } else {
                    vec![0; layout.column_cells(column)]
                }
            }),
            words: std::array::from_fn(|_| vec![0; layout.cells()]),
            tuple: std::array::from_fn(|_| vec![0; layout.cells()]),
            challenge: vec![0; layout.rows() * RING],
            w1_prime: vec![0; layout.cells()],
        }
    }

    /// One writer per record, in record order.
    pub fn rows(&mut self) -> Vec<BatchRow<'_>> {
        let layout = self.layout;
        let cells = layout.row_cells();
        let mut columns: Vec<_> = self.columns[..WITNESS_COLUMNS]
            .iter_mut()
            .zip(Column::ALL)
            .filter(|(_, column)| word_slot(*column).is_none() && tuple_slot(*column).is_none())
            .map(|(table, column)| table.chunks_exact_mut(layout.record_cells(column)))
            .collect();
        let mut words: Vec<_> = self
            .words
            .iter_mut()
            .map(|table| table.chunks_exact_mut(cells))
            .collect();
        let mut tuple: Vec<_> = self
            .tuple
            .iter_mut()
            .map(|table| table.chunks_exact_mut(cells))
            .collect();
        let mut challenge = self.challenge.as_chunks_mut::<RING>().0.iter_mut();
        let mut w1_prime = self.w1_prime.chunks_exact_mut(cells);
        (0..self.layout.rows())
            .map(|_| BatchRow {
                set: layout.profile().parameter_set(),
                columns: std::array::from_fn(|column| {
                    columns[column].next().expect("one block per record")
                }),
                words: std::array::from_fn(|column| {
                    words[column].next().expect("one block per record")
                }),
                tuple: std::array::from_fn(|column| {
                    tuple[column].next().expect("one block per record")
                }),
                challenge: challenge.next().expect("one block per record"),
                w1_prime: w1_prime.next().expect("one block per record"),
            })
            .collect()
    }

    /// Report the first failed row verdict in record order, then build the
    /// public tables. `checks` holds each [`BatchRow`] verdict in record order.
    /// Only the number of verdicts is
    /// checked: the caller writes every row of [`Self::rows`] and passes those
    /// verdicts. A row dropped without a write keeps zero cells that no check
    /// saw, and a verdict of another builder in its place is not detected.
    /// A row whose write failed may hold some of its cells; its verdict
    /// refuses the batch here, so no table with such a row is returned.
    pub fn finish(
        self,
        checks: Vec<RowCheck>,
        public: impl FnOnce() -> Result<PublicTables, PublicError>,
    ) -> Result<Batch, BatchError> {
        if checks.len() != self.layout.rows() {
            return Err(BatchError::Shape);
        }
        for RowCheck(check) in checks {
            check?;
        }
        let public = public().map_err(BatchError::Public)?;
        // Equal padded dimensions do not distinguish ML-DSA-65 from ML-DSA-87.
        if public.layout().profile().parameter_set() != self.layout.profile().parameter_set() {
            return Err(BatchError::Shape);
        }
        Ok(Batch {
            layout: self.layout,
            columns: self.columns.map(Arc::new),
            sampler: [Column::SamplerA, Column::SamplerB]
                .map(|column| Arc::new(vec![0; self.layout.column_cells(column)])),
            words: self.words,
            // The three tables move into the shared allocation; no cell is
            // copied.
            tuple: Arc::new(Vec::from(self.tuple)),
            public,
            challenge: self.challenge,
            w1_prime: self.w1_prime,
        })
    }
}

/// One record's cells in every witness column and in both working tables.
#[derive(Debug)]
pub struct BatchRow<'a> {
    // ML-DSA-65 and ML-DSA-87 have the same padded stride.
    set: ParameterSet,
    /// The slack.
    columns: [&'a mut [i64]; WIDE_COLUMNS],
    /// The response and the shifted low part.
    words: [&'a mut [i32]; WORD_COLUMNS],
    /// `s`, `delta` and `e`.
    tuple: [&'a mut [i8]; TUPLE_COLUMNS],
    challenge: &'a mut [i8],
    w1_prime: &'a mut [i8],
}
impl BatchRow<'_> {
    /// Check one row and write its cells: the response, the tuple
    /// `(L, s, delta, e)` of every coefficient of the approximate commitment
    /// with its hint bit, the record's slack, the challenge and the recovered
    /// high part. A coefficient whose tuple has another high part than the
    /// public row fails the row. Modules beyond the row's own keep their zero
    /// cells.
    pub fn write(self, public: &RowPublic, witness: &RowWitness) -> RowCheck {
        let set = self.set;
        self.write_for(set, public, witness)
    }

    pub(crate) fn write_for(
        self,
        set: ParameterSet,
        public: &RowPublic,
        witness: &RowWitness,
    ) -> RowCheck {
        if self.set != set || public.key.parameter_set() != set {
            return RowCheck(Err(BatchError::Shape));
        }
        if let Err(error) = validate_row(public, witness) {
            return RowCheck(Err(error));
        }
        RowCheck(self.write_cells(
            &public.c,
            [
                &witness.z,
                &witness.w_approx,
                &witness.hints,
                &public.w1_prime,
            ],
            |poly| poly,
        ))
    }

    /// Admit the verified record under its native key before writing any cells.
    /// Native verification already bounded the response and decoded the hints.
    /// The approximate commitment is the canonical residue of `A z - c t1 2^d`.
    /// Its integer lift satisfies the product bound, so the quotient stage can
    /// check the module congruence without a coefficient-domain key here.
    pub fn write_prepared(
        self,
        key: &BoundedVerifyingKey,
        record: &PreparedRecord,
    ) -> crate::witness::Result<RowCheck> {
        crate::witness::admit_native(key, record, record.sampler().draw_ends())?;
        if self.set != record.parameter_set() {
            return Ok(RowCheck(Err(BatchError::Shape)));
        }
        // Only native preparation constructs these immutable vectors. It fixes
        // their dimensions, checks the response bound and decodes canonical
        // hints. SampleInBall and UseHint establish the public value windows.
        let sig = record.verified();
        Ok(RowCheck(self.write_cells(
            sig.challenge().coeffs(),
            [
                sig.z().polys(),
                sig.w_approx().polys(),
                sig.hints().polys(),
                sig.w1_prime().polys(),
            ],
            Poly::coeffs,
        )))
    }

    // Both sources lend fixed-size coefficient blocks. Only live blocks are
    // written, leaving the builder's module padding zero.
    fn write_cells<P>(
        self,
        challenge: &[i32; RING],
        [response, w_approx, hints, high]: [&[P]; 4],
        coeffs: impl Fn(&P) -> &[i32; RING] + Copy,
    ) -> Result<(), BatchError> {
        const NARROW: i32 = ParameterSet::MlDsa44.params().gamma2().cast_signed();
        const WIDE: i32 = ParameterSet::MlDsa65.params().gamma2().cast_signed();
        const {
            assert!(WIDE == ParameterSet::MlDsa87.params().gamma2().cast_signed());
        }
        let stride = crate::batch_layout::padded_dimension(self.set.params()) * RING;
        if self.words[0].len() != stride {
            return Err(BatchError::Shape);
        }
        let [slack] = self.columns;
        let [slack] = slack else {
            return Err(BatchError::Shape);
        };
        let [z, low] = self.words;
        copy_polys(z, response.iter().map(coeffs));
        let coefficients = w_approx
            .iter()
            .flat_map(coeffs)
            .zip(hints.iter().flat_map(coeffs))
            .zip(high.iter().flat_map(coeffs));
        let weight = match self.set {
            ParameterSet::MlDsa44 => write_tuples::<NARROW>(low, self.tuple, coefficients),
            ParameterSet::MlDsa65 | ParameterSet::MlDsa87 => {
                write_tuples::<WIDE>(low, self.tuple, coefficients)
            }
        }?;
        *slack = i64::from(self.set.params().omega()) - weight;
        for (target, &source) in self.w1_prime.iter_mut().zip(high.iter().flat_map(coeffs)) {
            *target = tuple_byte(source);
        }
        for (target, &source) in self.challenge.iter_mut().zip(challenge) {
            *target = tuple_byte(source);
        }
        Ok(())
    }
}

// Count hints while deriving the tuple so prepared records need no weight pass.
fn write_tuples<'a, const G2: i32>(
    low: &mut [i32],
    [sign, step, wrap]: [&mut [i8]; TUPLE_COLUMNS],
    coefficients: impl Iterator<Item = ((&'a i32, &'a i32), &'a i32)>,
) -> Result<i64, BatchError> {
    let cells = low.iter_mut().zip(sign).zip(step.iter_mut().zip(wrap));
    let mut weight = 0;
    for (((low, sign), (step, wrap)), ((&w, &hint), &high)) in cells.zip(coefficients) {
        let tuple = hint_tuple_for::<G2>(w, hint).map_err(|_| BatchError::Window(Column::L))?;
        if tuple.high != high {
            return Err(BatchError::HighPart);
        }
        weight += i64::from(hint);
        *low = tuple.low;
        *sign = tuple_byte(tuple.sign);
        *step = tuple_byte(tuple.step);
        *wrap = tuple_byte(tuple.wrap);
    }
    Ok(weight)
}

fn copy_polys<'a>(target: &mut [i32], polys: impl IntoIterator<Item = &'a [i32; RING]>) {
    for (block, source) in target.as_chunks_mut::<RING>().0.iter_mut().zip(polys) {
        block.copy_from_slice(source);
    }
}

/// Verdict of one [`BatchRow`] write. A verdict names neither its builder
/// nor its record: [`BatchBuilder::finish`] relies on its caller to pass the
/// verdicts of its own rows in record order.
#[derive(Debug)]
#[must_use]
pub struct RowCheck(Result<(), BatchError>);

/// The checks of a row that read no tuple: shapes, the public row, the
/// window of the response, the hint bits and the hint weight. Returns the
/// record's slack, omega minus its hint count.
fn validate_row(public: &RowPublic, witness: &RowWitness) -> Result<i64, BatchError> {
    let p = public.key.parameter_set().params();
    let RowWitness {
        z: response,
        w_approx,
        hints,
        ..
    } = witness;
    if response.len() != p.l() || hints.len() != p.k() || w_approx.len() != p.k() {
        return Err(BatchError::Shape);
    }
    public
        .validate()
        .map_err(|e| BatchError::Public(PublicError::Statement(e)))?;
    let limit = (p.gamma1() - p.beta() - 1).cast_signed();
    if response
        .iter()
        .flatten()
        .any(|&z| !(-limit..=limit).contains(&z))
    {
        return Err(BatchError::Window(Column::Z));
    }
    // Raw callers get bit errors before weight errors, and both before
    // any tuple is written, even when several inputs are invalid.
    let mut slack = i64::from(p.omega());
    for &hint in hints.iter().flatten() {
        if !(0..=1).contains(&hint) {
            return Err(BatchError::Window(Column::Delta));
        }
        slack -= i64::from(hint);
    }
    if slack < 0 {
        return Err(BatchError::HintWeight);
    }
    Ok(slack)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod fixture_tests;
