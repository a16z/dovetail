//! Internal Dovetail v1 stage contracts shared by both pipelines.
//! Channel-specific proof I/O and witness construction live with their callers.

#![forbid(unsafe_code)]

pub mod arithmetic;
pub mod bit_test;
pub mod claims;
pub mod hash;
pub mod native;
pub mod sampler;

use akita_error::AkitaError;
use akita_transcript::ProtocolSiteId;
use dovetail_proof::{
    field::Ext2,
    transcript::{bind_draw_list, challenge_extension_prebound, WorkChannel, DRAW_KIND_EXTENSION},
    work::WorkClass,
};

// Each coordinate binds a separate site and work step. Batching these sites
// would change the arithmetic and sampler transcripts.
fn draw_coordinates(
    channel: &mut (impl WorkChannel + ?Sized),
    len: usize,
    class: WorkClass,
    site_for: impl Fn(u32) -> ProtocolSiteId,
) -> Result<Vec<Ext2>, AkitaError> {
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let site = site_for(i as u32);
        bind_draw_list(channel, [(site, DRAW_KIND_EXTENSION)])?;
        channel.work(class.bits())?;
        out.push(challenge_extension_prebound(channel, site)?);
    }
    Ok(out)
}
