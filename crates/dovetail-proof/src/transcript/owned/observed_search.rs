use super::{work_check_passes, ProverSession};
use crate::work::census::{CandidateTrace, Recorder};

pub(super) struct CandidateCensus {
    pub(super) asked: u32,
    pub(super) start: usize,
    recorder: Option<Recorder>,
    trace: Option<CandidateTrace>,
    fail_work: bool,
}

impl ProverSession {
    // Invalid calls and zero-bit work never start a candidate trace.
    pub(super) fn candidate_census(
        &self,
        asked: u32,
        max_candidates: u32,
    ) -> (u32, CandidateCensus, impl Fn(&[u8], u32) -> bool) {
        let bits = self.census.as_ref().map_or(asked, |c| c.exponent(asked));
        let start = self.native.narg_string().len();
        let recorder = self.census.as_ref().filter(|_| {
            bits > 0
                && bits <= u32::from(akita_transcript::MAX_GRINDING_BITS)
                && max_candidates != 0
        });
        let fail_work = recorder.is_some_and(Recorder::should_fail_prover_work);
        let census = CandidateCensus {
            asked,
            start,
            recorder: recorder.cloned(),
            trace: recorder
                .filter(|c| c.tracing_candidates())
                .map(|_| CandidateTrace::default()),
            fail_work,
        };
        (bits, census, move |bytes, bits| {
            work_check_passes(bytes, bits) != fail_work
        })
    }
}

impl CandidateCensus {
    pub(super) fn try_candidate(&mut self, candidate: u32, check: [u8; 8], bits: u32) -> bool {
        let passed = u64::from_le_bytes(check).trailing_zeros() >= bits;
        if let Some(tr) = &mut self.trace {
            tr.attempts.push((candidate, passed));
        }
        passed != self.fail_work
    }

    pub(super) fn commit(&mut self, session: &ProverSession, candidate: u32) {
        if let Some(tr) = &mut self.trace {
            tr.committed = Some(candidate);
        }
        session.note_work_candidate(self.asked, true, self.start);
    }
}

impl Drop for CandidateCensus {
    fn drop(&mut self) {
        if let (Some(recorder), Some(tr)) = (&self.recorder, self.trace.take()) {
            recorder.record_candidates(tr);
        }
    }
}
