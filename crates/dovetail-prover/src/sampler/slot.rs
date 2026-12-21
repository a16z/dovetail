//! Slot and product-bit challenges following the sign claim.
use akita_error::AkitaError;
use akita_transcript::ProtocolSiteId;
use dovetail_proof::{
    field::Ext2,
    transcript::{bind_draw_list, challenge_extension_prebound, ProverSession, WorkChannel},
    work::WorkClass,
};
use dovetail_protocol::sampler::{draw_point, draw_site, NUM_PRODUCTS};

/// Challenges and batching scalars for Stage 2.
#[derive(Clone, Debug)]
pub struct Stage2Challenges {
    /// Read-check address point `r_a` (8 coordinates).
    pub r_a: Vec<Ext2>,
    /// Read-check slot point `r'_tau` (7 or 9 coordinates).
    pub r_prime_slot: Vec<Ext2>,
    /// Read-check record point `r_t` (`n` coordinates).
    pub r_t: Vec<Ext2>,
    /// Read-value point `(r_{R,tau}, r_{R,t})`.
    pub r_read_slot: Vec<Ext2>,
    pub r_read_record: Vec<Ext2>,
    /// Shared record point `rho` for the sign read (`n` coordinates).
    pub rho: Vec<Ext2>,
    /// Sign label point `r_e` (6 coordinates).
    pub r_e: Vec<Ext2>,
    /// Shared slot point `(r_{C,tau}, r_{C,t})` for C1, C2, and product checks.
    pub r_c_slot: Vec<Ext2>,
    pub r_c_record: Vec<Ext2>,
    /// Independent scalars for address, C1, C2, sign, and read terms.
    pub alpha_addr: Ext2,
    pub alpha_c1: Ext2,
    pub alpha_c2: Ext2,
    pub alpha_sign: Ext2,
    pub alpha_read: Ext2,
    /// Independent scalars for `Val(r')` and `c_hat(r_a, r_t)`.
    pub beta_val: Ext2,
    pub beta_final: Ext2,
    /// Independent scalars for the `P` product-bit zero-checks.
    pub gamma_prod: Vec<Ext2>,
}

impl Stage2Challenges {
    /// Reuse the read points as the slot kernel's equality points.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        channel: &mut ProverSession,
        r_a: Vec<Ext2>,
        r_prime_slot: Vec<Ext2>,
        r_t: Vec<Ext2>,
        r_read_slot: Vec<Ext2>,
        r_read_record: Vec<Ext2>,
        rho: &[Ext2],
        r_e: Vec<Ext2>,
        mixer_sites: impl Iterator<Item = (ProtocolSiteId, u8)>,
    ) -> Result<Self, AkitaError> {
        let r_c_slot = draw_point(channel, 2, 2, r_read_slot.len(), WorkClass::SamplerPoint)?;
        let r_c_record = draw_point(channel, 2, 3, r_read_record.len(), WorkClass::SamplerPoint)?;

        bind_draw_list(channel, mixer_sites)?;
        channel.work(WorkClass::SamplerGamma.bits())?;
        let alpha_addr = challenge_extension_prebound(channel, draw_site(2, 4, 0))?;
        let alpha_c1 = challenge_extension_prebound(channel, draw_site(2, 4, 1))?;
        let alpha_c2 = challenge_extension_prebound(channel, draw_site(2, 4, 2))?;
        let alpha_sign = challenge_extension_prebound(channel, draw_site(2, 4, 3))?;
        let alpha_read = challenge_extension_prebound(channel, draw_site(2, 4, 4))?;
        let beta_val = challenge_extension_prebound(channel, draw_site(2, 4, 5))?;
        let beta_final = challenge_extension_prebound(channel, draw_site(2, 4, 6))?;
        let gamma_prod = draw_point(channel, 2, 5, NUM_PRODUCTS, WorkClass::SamplerGamma)?;

        Ok(Self {
            r_a,
            r_prime_slot,
            r_t,
            r_read_slot,
            r_read_record,
            rho: rho.to_vec(),
            r_e,
            r_c_slot,
            r_c_record,
            alpha_addr,
            alpha_c1,
            alpha_c2,
            alpha_sign,
            alpha_read,
            beta_val,
            beta_final,
            gamma_prod,
        })
    }

    /// Counter, acceptance and product constraints contribute zero.
    #[must_use]
    pub fn target(
        &self,
        ra_eval: Ext2,
        val_eval: Ext2,
        c_eval: Ext2,
        s_prime: Ext2,
        v_r: Ext2,
    ) -> Ext2 {
        self.alpha_addr * ra_eval
            + self.beta_val * val_eval
            + self.beta_final * c_eval
            + self.alpha_sign * s_prime
            + self.alpha_read * v_r
    }
}
