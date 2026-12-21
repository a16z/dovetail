//! Integer sampler tables built from validated records or byte streams.
use super::{
    invalid,
    layout::{SamplerLayout, OUTPUT_BYTES},
    trace,
};
use crate::profile::LaneProfile;
use akita_error::AkitaError;
use dovetail_mldsa::{
    bounded::{PreparedBatch, PreparedRecord},
    ParameterSet,
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::sync::Arc;

#[cfg(feature = "test-hooks")]
pub(crate) mod rejection_support;

/// The two sampler tables of a batch, one layout-sized row per record, in cells
/// of 16 bits: the writer of a record's cells from its trace writes no
/// other value than one of `[-256, 472]`, and every reader takes a cell as
/// a 64-bit integer.
pub struct SamplerTables {
    profile: LaneProfile,
    a: Arc<Vec<i16>>,
    b: Arc<Vec<i16>>,
}

/// Sampler tables under construction. Both tables start as zero and each
/// record owns one disjoint row of each, so records can be written in any
/// order and from any thread, each cell once.
pub struct SamplerBuilder {
    profile: LaneProfile,
    a: Vec<i16>,
    b: Vec<i16>,
}
impl SamplerBuilder {
    #[must_use]
    pub fn new(profile: LaneProfile) -> Self {
        let layout = SamplerLayout::for_set(profile.descriptor().parameter_set());
        let cells = profile.batch_size() * layout.cells_per_table();
        Self {
            profile,
            a: vec![0; cells],
            b: vec![0; cells],
        }
    }

    /// One writer per record, in record order.
    pub fn rows(&mut self) -> Vec<SamplerRow<'_>> {
        let set = self.profile.descriptor().parameter_set();
        let stride = SamplerLayout::for_set(set).cells_per_table();
        self.a
            .chunks_exact_mut(stride)
            .zip(self.b.chunks_exact_mut(stride))
            .map(|(a, b)| SamplerRow { set, a, b })
            .collect()
    }

    /// Report the first failed record in record order. `checks` holds the
    /// result of every record's [`SamplerRow::write`], in record order.
    pub fn finish(self, checks: Vec<Result<(), AkitaError>>) -> Result<SamplerTables, AkitaError> {
        if checks.len() != self.profile.batch_size() {
            return Err(invalid("sampler record count"));
        }
        for check in checks {
            check?;
        }
        Ok(SamplerTables {
            profile: self.profile,
            a: Arc::new(self.a),
            b: Arc::new(self.b),
        })
    }
}

/// One record's cells in both sampler tables.
pub struct SamplerRow<'a> {
    set: ParameterSet,
    a: &'a mut [i16],
    b: &'a mut [i16],
}
impl SamplerRow<'_> {
    /// Derive the record's trace from its native sampler output, cross-check
    /// its accepted draw ends and final challenge against the native record,
    /// and write its cells.
    pub fn write(self, record: &PreparedRecord) -> Result<(), AkitaError> {
        if record.parameter_set() != self.set {
            return Err(invalid("sampler native record profile"));
        }
        if self.set != ParameterSet::MlDsa44 {
            let layout = SamplerLayout::for_set(self.set);
            return self.write_prepared(layout, record);
        }
        let output = record
            .hash_trace()
            .sample_in_ball()
            .output()
            .get(..OUTPUT_BYTES)
            .ok_or_else(|| invalid("short native sampler output"))?;
        let trace = trace::derive(output)?;
        let ends = trace
            .accept
            .iter()
            .enumerate()
            .filter(|(_, a)| **a)
            .map(|(k, _)| (9 + k) as u16)
            .collect::<Vec<_>>();
        if ends != record.sampler().draw_ends()
            || trace
                .c
                .iter()
                .zip(record.verified().challenge().coeffs())
                .any(|(&a, &b)| i32::from(a) != b)
        {
            return Err(invalid("native sampler trace mismatch"));
        }
        trace::write_columns(self.a, self.b, &trace);
        Ok(())
    }
}
impl SamplerTables {
    /// Release the two independent sampler columns on the current pool.
    pub fn release(self) {
        dovetail_proof::parallel::join(move || drop(self.a), move || drop(self.b));
    }

    /// Prepare single-block sampler tables from the hash witness.
    pub fn from_outputs(
        profile: LaneProfile,
        outputs: &[[u8; OUTPUT_BYTES]],
    ) -> Result<Self, AkitaError> {
        if profile.descriptor().parameter_set() != ParameterSet::MlDsa44 {
            return Err(invalid("one-block sampler output profile"));
        }
        if outputs.len() != profile.batch_size() {
            return Err(invalid("sampler record count"));
        }
        let mut a = vec![0; outputs.len() * 1024];
        let mut b = vec![0; a.len()];
        #[cfg(feature = "parallel")]
        let records = a
            .par_chunks_mut(1024)
            .zip(b.par_chunks_mut(1024))
            .zip(outputs);
        #[cfg(not(feature = "parallel"))]
        let records = a
            .as_chunks_mut::<1024>()
            .0
            .iter_mut()
            .zip(b.as_chunks_mut::<1024>().0)
            .zip(outputs);
        let results: Vec<Result<(), AkitaError>> = records
            .map(|((a, b), output)| {
                trace::write_columns(a, b, &trace::derive(output)?);
                Ok(())
            })
            .collect();
        for result in results {
            result?;
        }
        Ok(Self {
            profile,
            a: Arc::new(a),
            b: Arc::new(b),
        })
    }
    /// Consume the landed native trace and cross-check its accepted draw ends
    /// and final challenge; descriptor cap exhaustion remains an error.
    pub fn from_prepared(profile: LaneProfile, batch: &PreparedBatch) -> Result<Self, AkitaError> {
        if batch.parameter_set() != profile.descriptor().parameter_set()
            || batch.records().len() != profile.batch_size()
        {
            return Err(invalid("sampler native batch profile"));
        }
        let mut builder = SamplerBuilder::new(profile);
        let rows = builder.rows();
        #[cfg(feature = "parallel")]
        let records = rows.into_par_iter().zip(batch.records());
        #[cfg(not(feature = "parallel"))]
        let records = rows.into_iter().zip(batch.records());
        let checks = records.map(|(row, record)| row.write(record)).collect();
        builder.finish(checks)
    }

    #[must_use]
    pub fn a(&self) -> &[i16] {
        &self.a
    }
    #[must_use]
    pub fn b(&self) -> &[i16] {
        &self.b
    }
    /// Share the immutable payloads without moving or copying their cells.
    pub(crate) fn shared_columns(&self) -> [Arc<Vec<i16>>; 2] {
        [Arc::clone(&self.a), Arc::clone(&self.b)]
    }
    #[must_use]
    pub const fn profile(&self) -> LaneProfile {
        self.profile
    }
}
#[cfg(test)]
impl SamplerTables {
    /// Derive both columns from complete, chronological SHAKE output records.
    #[inline]
    pub(super) fn from_selected_outputs(
        profile: LaneProfile,
        blocks: usize,
        outputs: &[impl AsRef<[u8]>],
    ) -> Result<Self, AkitaError> {
        let layout = SamplerLayout::production(profile.descriptor().parameter_set(), blocks)
            .ok_or_else(|| invalid("sampler squeeze count"))?;
        if outputs.len() != profile.batch_size() {
            return Err(invalid("sampler record count"));
        }
        let mut builder = SamplerBuilder::new(profile);
        let checks = builder
            .rows()
            .into_iter()
            .zip(outputs)
            .map(|(mut row, output)| row.write_output(layout, output.as_ref()))
            .collect();
        builder.finish(checks)
    }
}

impl SamplerRow<'_> {
    fn write_prepared(
        mut self,
        layout: SamplerLayout,
        record: &PreparedRecord,
    ) -> Result<(), AkitaError> {
        self.write_output(layout, record.hash_trace().sample_in_ball().output())?;
        let ends = self.a[SamplerLayout::A_ACCEPT..][..layout.cap()]
            .iter()
            .enumerate()
            .filter(|(_, accept)| **accept == 1)
            .map(|(k, _)| u16::try_from(9 + k).expect("draw end is at most 272"));
        let challenge = self.a[SamplerLayout::A_CHALLENGE..][..256]
            .iter()
            .map(|&cell| i32::from(cell) - 1);
        if ends.ne(record.sampler().draw_ends().iter().copied())
            || challenge.ne(record.verified().challenge().coeffs().iter().copied())
        {
            return Err(invalid("native sampler trace mismatch"));
        }
        Ok(())
    }

    /// Fill a fresh row directly in the biased representation of the tables.
    #[inline]
    fn write_output(&mut self, layout: SamplerLayout, output: &[u8]) -> Result<(), AkitaError> {
        if output.len() != layout.output_bytes() {
            return Err(invalid("sampler output length"));
        }
        let (signs, draws) = output.split_at(SamplerLayout::SIGN_BYTES);
        let sign_word = u64::from_le_bytes(signs.try_into().expect("sign word is eight bytes"));
        let tau = layout.tau();
        let first = 256 - tau;
        let aux = layout.a_aux();
        let draw = layout.a_draw();
        let value = layout.b_v();
        let time = layout.b_time();
        let position = layout.b_position();
        self.a[SamplerLayout::A_CHALLENGE..][..256].fill(1);
        self.b[value..][..layout.steps()].fill(1);
        let sign_cells = &mut self.b[SamplerLayout::B_SIGN..][..layout.steps()];
        for (t, sign) in sign_cells.iter_mut().enumerate() {
            *sign = i16::from((sign_word >> t) & 1 != 0);
        }
        let mut step = 0;
        for (k, &byte) in draws.iter().enumerate() {
            self.a[draw + k] = i16::from(byte);
            if step == tau {
                continue;
            }
            let target = first + step;
            let j = usize::from(byte);
            if j > target {
                self.a[aux + k] = i16::try_from(j - target - 1).expect("reject slack fits a byte");
                continue;
            }
            self.a[SamplerLayout::A_ACCEPT + k] = 1;
            self.a[aux + k] = i16::try_from(target - j).expect("accept slack fits a byte");
            self.b[position + step] = i16::from(byte);
            let old = self.a[SamplerLayout::A_CHALLENGE + j];
            self.b[value + step] = old;
            self.a[SamplerLayout::A_CHALLENGE + target] = old;
            self.a[SamplerLayout::A_CHALLENGE + j] = 2 - 2 * self.b[SamplerLayout::B_SIGN + step];
            let stamp = i16::try_from(step).expect("accepted step is below 60");
            self.a[SamplerLayout::A_LAST + target] = stamp;
            self.b[time + step] = self.a[SamplerLayout::A_LAST + j];
            self.a[SamplerLayout::A_LAST + j] = stamp + 1;
            step += 1;
        }
        if step != tau {
            return Err(invalid("sampler cap exceeded"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dovetail_mldsa::{bounded::BoundedVerifyingKey, scheme};

    /// Varied sampler outputs whose rejection scan completes.
    pub(super) fn varied_outputs(n: usize, mut state: u64) -> Vec<[u8; OUTPUT_BYTES]> {
        let mut outputs = Vec::new();
        while outputs.len() < n {
            let mut out = [0u8; OUTPUT_BYTES];
            for byte in &mut out {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                *byte = (state >> 56) as u8;
            }
            if trace::derive(&out).is_ok() {
                outputs.push(out);
            }
        }
        outputs
    }

    #[test]
    fn selected_native_batches_bind_the_profile_and_written_rows() {
        for (set, other) in [
            (ParameterSet::MlDsa65, ParameterSet::MlDsa87),
            (ParameterSet::MlDsa87, ParameterSet::MlDsa65),
        ] {
            let profile = LaneProfile::new(set, 256).unwrap();
            let (pk, sk) = scheme::keygen_internal(set, &[71; 32]);
            let message = b"two-block sampler";
            let sig = scheme::sign(set, &sk, message, b"", &[0; 32]).unwrap();
            let key = BoundedVerifyingKey::new(set, &pk).unwrap();
            let records = (0..256)
                .map(|_| key.prepare(message, &sig).unwrap())
                .collect();
            let batch = PreparedBatch::new(set, records).unwrap();
            let tables = SamplerTables::from_prepared(profile, &batch).unwrap();
            let outputs: Vec<_> = batch
                .records()
                .iter()
                .map(|record| record.hash_trace().sample_in_ball().output())
                .collect();
            let direct = SamplerTables::from_selected_outputs(profile, 2, &outputs).unwrap();
            assert_eq!(tables.a(), direct.a());
            assert_eq!(tables.b(), direct.b());
            let wrong = LaneProfile::new(other, 256).unwrap();
            assert!(SamplerTables::from_prepared(wrong, &batch).is_err());
            for foreign in ParameterSet::ALL
                .into_iter()
                .filter(|&foreign| foreign != set)
            {
                let mut builder = SamplerBuilder::new(LaneProfile::new(foreign, 256).unwrap());
                assert!(builder.rows().remove(0).write(&batch.records()[0]).is_err());
            }
        }
    }
}

#[cfg(test)]
mod one_block_tests {
    use super::tests::varied_outputs;
    use super::*;
    use dovetail_mldsa::{bounded::BoundedVerifyingKey, scheme, ParameterSet};
    fn profile() -> LaneProfile {
        LaneProfile::new(ParameterSet::MlDsa44, 256).unwrap()
    }
    #[test]
    fn prepared_native_trace_matches_all_sampler_table_cells() {
        let set = ParameterSet::MlDsa44;
        let (pk, sk) = scheme::keygen_internal(set, &[71; 32]);
        let sig = scheme::sign(set, &sk, b"sampler port", b"", &[0; 32]).unwrap();
        let key = BoundedVerifyingKey::new(set, &pk).unwrap();
        let batch = PreparedBatch::new(
            set,
            (0..256)
                .map(|_| key.prepare(b"sampler port", &sig).unwrap())
                .collect(),
        )
        .unwrap();
        let tables = SamplerTables::from_prepared(profile(), &batch).unwrap();
        let outputs = batch
            .records()
            .iter()
            .map(|record| {
                record.hash_trace().sample_in_ball().output()[..OUTPUT_BYTES]
                    .try_into()
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let direct = SamplerTables::from_outputs(profile(), &outputs).unwrap();
        assert_eq!(tables.a(), direct.a());
        assert_eq!(tables.b(), direct.b());
        for (row, record) in batch.records().iter().enumerate() {
            let trace = trace::derive(record.hash_trace().sample_in_ball().output()).unwrap();
            let mut a = [0_i16; 1024];
            let mut b = [0_i16; 1024];
            trace::write_columns(&mut a, &mut b, &trace);
            assert_eq!(&tables.a[row * 1024..(row + 1) * 1024], &a);
            assert_eq!(&tables.b[row * 1024..(row + 1) * 1024], &b);
        }
    }
    #[test]
    fn finish_reports_the_verdict_count_then_the_failed_record_of_the_lowest_index() {
        // Pins: verdict count, then the failed verdict of the lowest record index.
        let finish = |count: usize, failed: &[(usize, &str)]| {
            let checks = (0..count)
                .map(|record| {
                    failed
                        .iter()
                        .find(|(index, _)| *index == record)
                        .map_or(Ok(()), |(_, message)| Err(invalid(message)))
                })
                .collect();
            SamplerBuilder::new(profile())
                .finish(checks)
                .err()
                .map(|error| error.to_string())
        };
        let message = |text: &str| Some(invalid(text).to_string());
        let count = message("sampler record count");
        assert_eq!(finish(256, &[]), None);
        assert_eq!(finish(256, &[(7, "y"), (3, "x")]), message("x"));
        assert_eq!(finish(256, &[(7, "x"), (3, "y")]), message("y"));
        assert_eq!(finish(255, &[(3, "x")]), count);
        assert_eq!(finish(257, &[(3, "x")]), count);
    }

    #[test]
    fn selected_one_block_rows_match_the_legacy_tables() {
        let profile = profile();
        let outputs = varied_outputs(profile.batch_size(), 97);
        let legacy = SamplerTables::from_outputs(profile, &outputs).unwrap();
        let selected = SamplerTables::from_selected_outputs(profile, 1, &outputs).unwrap();
        assert_eq!(legacy.a(), selected.a());
        assert_eq!(legacy.b(), selected.b());
    }
}
