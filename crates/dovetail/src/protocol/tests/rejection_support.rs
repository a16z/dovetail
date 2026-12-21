use super::{ProofEnvelope, RejectionRows, P};
use akita_transcript::ProtocolSiteId;
use dovetail_proof::work::census;

pub(super) fn nonce_slice(stream: &[u8], offset: usize) -> &[u8] {
    let mut end = offset;
    while stream[end] >= 128 {
        end += 1;
    }
    &stream[offset..=end]
}

pub(super) fn overlong_of(canonical: &[u8]) -> Vec<u8> {
    let mut out = canonical.to_vec();
    let last = out.last_mut().expect("nonempty canonical LEB128");
    *last |= 0x80;
    out.push(0x00);
    out
}

pub(super) fn first_census_diff(a: &[census::Event], b: &[census::Event]) -> usize {
    a.iter()
        .zip(b)
        .position(|(x, y)| x != y)
        .unwrap_or_else(|| a.len().min(b.len()))
}

impl RejectionRows<'_> {
    pub(super) fn reframe(&self, stream: &[u8]) -> Vec<u8> {
        let Self {
            records,
            control_root,
            control_manifest,
            control_body,
            ..
        } = *self;
        ProofEnvelope::encode_for::<P>(
            records,
            &control_root,
            &control_manifest,
            &control_body.hash,
            stream,
        )
        .expect("reframe stream")
    }

    pub(super) fn with_nonce(&self, stream: &[u8], offset: usize, replacement: &[u8]) -> Vec<u8> {
        let end = offset + nonce_slice(stream, offset).len();
        let mut out = stream.to_vec();
        out.splice(offset..end, replacement.iter().copied());
        self.reframe(&out)
    }

    pub(super) fn work_step_by_site(
        &self,
        site: ProtocolSiteId,
        kind: u8,
        expected_bits: u32,
    ) -> usize {
        let control_verify_census = self.control_verify_census;
        let honest_work_steps = self.honest_work_steps;
        let mut payload = [0_u8; 33];
        payload[..32].copy_from_slice(&site.to_bytes());
        payload[32] = kind;
        let found: Vec<usize> = honest_work_steps
            .iter()
            .enumerate()
            .filter_map(|(step, &(at, bits, _, _))| {
                if at >= 5
                    && matches!(
                        (&control_verify_census[at - 2], &control_verify_census[at - 1]),
                        (
                            census::Event::Public { head: lbl, .. },
                            census::Event::Public { len: 33, head: pl }
                        ) if lbl.as_slice() == b"dovetail/challenge/v1" && pl.as_slice() == payload
                    )
                {
                    assert_eq!(bits, expected_bits, "work bits for site {site:?}");
                    Some(step)
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(found.len(), 1, "expected unique work step for {site:?}");
        found[0]
    }

    pub(super) fn work_step_by_round(&self, site: ProtocolSiteId, expected_bits: u32) -> usize {
        let control_verify_census = self.control_verify_census;
        let honest_work_steps = self.honest_work_steps;
        let expected = census::Event::Round(site.to_bytes());
        let found: Vec<usize> = honest_work_steps
            .iter()
            .enumerate()
            .filter_map(|(step, &(at, bits, _, _))| {
                if control_verify_census.get(at + 1) == Some(&expected) {
                    assert_eq!(bits, expected_bits, "work bits for round {site:?}");
                    Some(step)
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(
            found.len(),
            1,
            "expected unique round work step for {site:?}"
        );
        found[0]
    }
}
