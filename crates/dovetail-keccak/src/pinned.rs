//! The choice of a backend by `DOVETAIL_KECCAK_BACKEND`.

use super::SelectedBackend;
use std::sync::OnceLock;

/// The backend with this name if the CPU has it. A bad name panics when
/// `strict` holds.
pub(super) fn parse(name: &str, strict: bool) -> Option<SelectedBackend> {
    match name {
        "platform" => Some(SelectedBackend::Platform),
        #[cfg(target_arch = "aarch64")]
        "hybrid" if super::aarch64::supported() => Some(SelectedBackend::Hybrid),
        #[cfg(target_arch = "x86_64")]
        "avx512" if std::is_x86_feature_detected!("avx512f") => Some(SelectedBackend::Avx512),
        #[cfg(target_arch = "x86_64")]
        "avx2" if std::is_x86_feature_detected!("avx2") => Some(SelectedBackend::Avx2),
        _ if strict && name != "auto" => {
            panic!("DOVETAIL_KECCAK_BACKEND={name}: unknown or unsupported backend")
        }
        _ => None,
    }
}

/// The backend that `DOVETAIL_KECCAK_BACKEND` pins for this process, if any.
pub(super) fn backend() -> Option<SelectedBackend> {
    static PINNED: OnceLock<Option<SelectedBackend>> = OnceLock::new();
    *PINNED.get_or_init(|| {
        std::env::var_os("DOVETAIL_KECCAK_BACKEND")
            .and_then(|name| parse(&name.to_string_lossy(), cfg!(test)))
    })
}
