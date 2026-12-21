//! Transcript operations for the bound hash relation.

use super::{AkitaError, Gf128, HashAdapter, ParamSet, ProtocolSiteId};
use dovetail_keccak_gkr::{Challenger, Draw};
use dovetail_proof::{
    transcript::{
        absorb_event, bind_draw_list, challenge_binary, challenge_binary_prebound, BinaryChannel,
        DRAW_KIND_BINARY,
    },
    work::WorkClass,
};

pub const HASH_FIELD_LABEL: &[u8] = b"dovetail/mldsa/hash/field/v1";
pub const HASH_TAG_LABEL: &[u8] = b"dovetail/mldsa/hash/label/v1";

#[must_use]
pub fn hash_draw_site(ordinal: u32) -> ProtocolSiteId {
    ProtocolSiteId {
        family: 0x4348_4153, // "CHAS"
        round: ordinal,
        ..ProtocolSiteId::default()
    }
}

pub const PENDING_FIELDS_CAP: usize = 16 * 1024;

/// Reservation at the physical draw boundary. The adapter supplies a site
/// ordinal, while this counter advances only after the channel returns a draw.
#[derive(Clone, Copy)]
pub struct HashSites {
    pub consumed: u32,
    pub end: u32,
    pub total: u32,
}

impl HashSites {
    pub fn draw<C: BinaryChannel + ?Sized>(
        &mut self,
        channel: &mut C,
        ordinal: u32,
    ) -> Result<Gf128, AkitaError> {
        if ordinal != self.consumed || ordinal >= self.end {
            return Err(AkitaError::InvalidProof);
        }
        let value = challenge_binary(channel, hash_draw_site(ordinal))?;
        self.consumed += 1;
        Ok(value)
    }

    pub fn draw_worked<C: BinaryChannel + ?Sized>(
        &mut self,
        channel: &mut C,
        ordinal: u32,
        bits: u32,
    ) -> Result<Gf128, AkitaError> {
        if ordinal != self.consumed || ordinal >= self.end {
            return Err(AkitaError::InvalidProof);
        }
        let site = hash_draw_site(ordinal);
        bind_draw_list(channel, [(site, DRAW_KIND_BINARY)])?;
        channel.work(bits)?;
        let value = challenge_binary_prebound(channel, site)?;
        self.consumed += 1;
        Ok(value)
    }

    fn complete(&self) -> bool {
        self.consumed == self.end
    }
}

// Independent physical quotas. Wide dense phases also draw 16
// coordinates and a scalar for the unused tail before the first round.
#[must_use]
pub fn scheduled_draws<P: ParamSet>(log_records: u8) -> [u32; 2] {
    use dovetail_mldsa::ParameterSet;
    let log_records = u32::from(log_records);
    match P::SET {
        ParameterSet::MlDsa44 => [13 * log_records + 193, 8 + 15],
        ParameterSet::MlDsa65 => [13 * log_records + 206, 8 + 17 + 16],
        ParameterSet::MlDsa87 => [13 * log_records + 214, 10 + 17 + 16],
    }
}

// Preserve the channel name used by the prover session contract.
pub use ChannelChallenger as HashChannel;

/// Buffers observations and enforces both phases of the hash draw schedule.
///
/// Consecutive `observe` / `observe_slice` field elements are buffered in a
/// fixed-capacity L1-sized buffer and flushed as `BinaryChannel::absorb_events`
/// runs before every label, challenge draw, completion, or buffer fill,
/// emitting the exact same transcript bytes without reallocating a multi-MiB
/// staging vector.
pub struct ChannelChallenger<'a, C: BinaryChannel + ?Sized> {
    channel: &'a mut C,
    next_draw: u32,
    adapter_end: u32,
    dense_draws: u32,
    dense_started: bool,
    dense_label: &'static [u8],
    sites: HashSites,
    pending_fields: Vec<u8>,
    error: Option<AkitaError>,
}

impl<'a, C: BinaryChannel + ?Sized> ChannelChallenger<'a, C> {
    pub fn new<P: HashAdapter>(
        channel: &'a mut C,
        profile: P::Profile,
    ) -> Result<Self, AkitaError> {
        let requested = P::draw_counts(profile);
        let log_records =
            u8::try_from(P::log_records(profile)).map_err(|_| AkitaError::InvalidProof)?;
        let scheduled = scheduled_draws::<P>(log_records);
        Self::reserved(channel, requested, scheduled, P::DENSE_LABEL)
    }

    /// Reserve the adapter and physical quotas independently. Neither phase
    /// can extend its ordinal range past the end of the combined reservation.
    pub fn reserved(
        channel: &'a mut C,
        requested: [u32; 2],
        scheduled: [u32; 2],
        dense_label: &'static [u8],
    ) -> Result<Self, AkitaError> {
        if requested != scheduled {
            return Err(AkitaError::InvalidProof);
        }
        let total = scheduled[0]
            .checked_add(scheduled[1])
            .ok_or(AkitaError::InvalidProof)?;
        Ok(Self {
            channel,
            next_draw: 0,
            adapter_end: requested[0],
            dense_draws: requested[1],
            dense_started: false,
            dense_label,
            sites: HashSites {
                consumed: 0,
                end: scheduled[0],
                total,
            },
            pending_fields: Vec::with_capacity(PENDING_FIELDS_CAP),
            error: None,
        })
    }

    #[must_use]
    pub fn dense_label(&self) -> &'static [u8] {
        self.dense_label
    }

    /// Current adapter boundary and the number of draws in the dense phase.
    #[must_use]
    pub fn adapter_limits(&self) -> [u32; 2] {
        [self.adapter_end, self.dense_draws]
    }

    #[must_use]
    pub fn sites(&self) -> HashSites {
        self.sites
    }

    fn flush_pending(&mut self) {
        if self.error.is_some() || self.pending_fields.is_empty() {
            return;
        }
        if let Err(err) = self
            .channel
            .absorb_events(HASH_FIELD_LABEL, &self.pending_fields, 16)
        {
            self.error = Some(err);
        }
        self.pending_fields.clear();
    }

    /// Resolve the work class only for an accepted ordinal, before any
    /// channel operation for that draw can fail.
    pub fn draw(&mut self, class: impl FnOnce() -> Option<WorkClass>) -> Gf128 {
        self.flush_pending();
        if self.error.is_some() {
            return Gf128::ZERO;
        }
        let ord = self.next_draw;
        if ord >= self.adapter_end {
            self.error = Some(AkitaError::InvalidProof);
            return Gf128::ZERO;
        }
        self.next_draw += 1;
        let drawn = match class() {
            Some(cls) => self.sites.draw_worked(self.channel, ord, cls.bits()),
            None => self.sites.draw(self.channel, ord),
        };
        match drawn {
            Ok(v) => v,
            Err(err) => {
                self.error = Some(err);
                Gf128::ZERO
            }
        }
    }

    pub fn finish(mut self, completed: bool) -> Result<(), AkitaError> {
        self.flush_pending();
        match self.error {
            Some(err) => Err(err),
            None if completed
                && (!self.dense_started
                    || self.next_draw != self.adapter_end
                    || !self.sites.complete()) =>
            {
                Err(AkitaError::InvalidProof)
            }
            None => Ok(()),
        }
    }

    pub fn observe_label(&mut self, label: &[u8]) {
        self.flush_pending();
        if self.error.is_none() && label == self.dense_label {
            if self.dense_started || self.next_draw != self.adapter_end || !self.sites.complete() {
                self.error = Some(AkitaError::InvalidProof);
                return;
            }
            self.dense_started = true;
            self.adapter_end += self.dense_draws;
            self.sites.end = self.sites.total;
        }
        if self.error.is_none() {
            if let Err(err) = absorb_event(self.channel, HASH_TAG_LABEL, label) {
                self.error = Some(err);
            }
        }
    }

    pub fn observe(&mut self, value: Gf128) {
        if self.error.is_none() {
            self.pending_fields.extend_from_slice(&value.to_le_bytes());
            if self.pending_fields.len() >= PENDING_FIELDS_CAP {
                self.flush_pending();
            }
        }
    }

    pub fn observe_slice(&mut self, values: &[Gf128]) {
        if self.error.is_some() || values.is_empty() {
            return;
        }
        for &v in values {
            self.pending_fields.extend_from_slice(&v.to_le_bytes());
            if self.pending_fields.len() >= PENDING_FIELDS_CAP {
                self.flush_pending();
                if self.error.is_some() {
                    return;
                }
            }
        }
    }
}

#[must_use]
pub const fn hash_work_class(draw: Draw) -> WorkClass {
    match draw {
        Draw::ProductPoint => WorkClass::HashProductPoint,
        Draw::LayerRound => WorkClass::HashLayerRound,
        Draw::LayerBatch => WorkClass::HashLayerBatch,
        Draw::SlotRound => WorkClass::HashClosingRound,
        Draw::ReductionRound => WorkClass::HashReductionRound,
        Draw::LaneStart => WorkClass::HashLaneStart,
    }
}

impl<C: BinaryChannel + ?Sized> Challenger for ChannelChallenger<'_, C> {
    fn observe_label(&mut self, label: &[u8]) {
        Self::observe_label(self, label);
    }

    fn observe(&mut self, value: Gf128) {
        Self::observe(self, value);
    }

    fn observe_slice(&mut self, values: &[Gf128]) {
        Self::observe_slice(self, values);
    }

    fn sample(&mut self) -> Gf128 {
        self.draw(|| None)
    }

    fn sample_at(&mut self, draw: Draw) -> Gf128 {
        self.draw(|| Some(hash_work_class(draw)))
    }
}

#[test]
fn worked_draws_select_their_protocol_classes() {
    // Pin the v1 schedule IDs. Several classes share an exponent, so
    // comparing work bits alone would miss swaps.
    let draws = [
        Draw::LaneStart,
        Draw::ProductPoint,
        Draw::LayerRound,
        Draw::LayerBatch,
        Draw::SlotRound,
        Draw::ReductionRound,
    ];
    assert_eq!(
        draws.map(|draw| hash_work_class(draw) as u8),
        [37, 25, 26, 27, 28, 29]
    );
}
