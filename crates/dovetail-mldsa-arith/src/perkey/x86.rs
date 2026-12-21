//! The selected kernel expands the matrix, decodes `t1` and computes both
//! dot products. At every level, `key_hashes_into` computes `tr` separately
//! through `dovetail_keccak::shake256_64_batch_into`.
//!
//! Group adjacent matrix entries of one key. Keep the same group of
//! weight planes live across a tile and combine partial groups across keys.

use super::{
    init_matrix_entry_state, pk_split, rho_to_words, Coefficients, Error, Ext6, Result,
    SharedVectors, State1600, DEGREE, MATRIX_BLOCKS_PER_ENTRY, RATE_WORDS, RING_DEGREE,
    STREAM_TILE,
};
use dovetail_keccak::{KeyBatch, ScalarBackend};
use dovetail_mldsa::primitives::append_rate;
use std::sync::OnceLock;

const VARIABLE: &str = "DOVETAIL_MLDSA_PERKEY_KERNELS";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Level {
    Portable,
    Avx2,
    Avx512,
}

#[derive(Clone, Copy)]
enum Kernel {
    Portable,
    Four(KeyBatch<4>),
    Eight(KeyBatch<8>),
}

impl Level {
    const ALL: [Self; 3] = [Self::Portable, Self::Avx2, Self::Avx512];

    fn name(self) -> &'static str {
        match self {
            Self::Portable => "portable",
            Self::Avx2 => "avx2",
            Self::Avx512 => "avx512",
        }
    }

    fn kernel(self) -> Option<Kernel> {
        match self {
            Self::Portable => Some(Kernel::Portable),
            Self::Avx2 => KeyBatch::<4>::detect().map(Kernel::Four),
            Self::Avx512 => KeyBatch::<8>::detect().map(Kernel::Eight),
        }
    }
}

fn select(
    forced: Option<&str>,
    supported: impl Fn(Level) -> bool,
) -> std::result::Result<Level, String> {
    let Some(name) = forced else {
        return Ok(Level::ALL
            .into_iter()
            .rev()
            .find(|&level| supported(level))
            .unwrap_or(Level::Portable));
    };
    let Some(level) = Level::ALL.into_iter().find(|level| level.name() == name) else {
        return Err(format!(
            "{VARIABLE}={name}: expected portable, avx2 or avx512"
        ));
    };
    if !supported(level) {
        return Err(format!("{VARIABLE}={name}: unsupported on this CPU"));
    }
    Ok(level)
}

fn level_for(forced: Option<&str>, strict: bool) -> Level {
    let supported = |level: Level| level.kernel().is_some();
    crate::kernel_level(
        VARIABLE,
        forced,
        strict,
        |name| select(name, supported),
        Level::Portable,
    )
}

fn process() -> Kernel {
    static KERNEL: OnceLock<Kernel> = OnceLock::new();
    *KERNEL.get_or_init(|| {
        let level = level_for(None, cfg!(test));
        level.kernel().expect("checked verifier kernel")
    })
}

pub(super) fn evaluate(
    shared: &SharedVectors,
    keys: &[&[u8]],
    out: &mut [[Ext6; 2]],
) -> Result<()> {
    match process() {
        Kernel::Portable => shared.eval_keys_batch_on::<ScalarBackend>(keys, out),
        Kernel::Four(k) => eval(k, shared, keys, out, |s, b| k.squeeze(s, b)),
        Kernel::Eight(k) => eval(k, shared, keys, out, |s, b| k.squeeze(s, b)),
    }
}

type Block<const N: usize> = [[u64; RATE_WORDS]; N];

/// A short stream continues from its own fifth state. Complete and spare
/// lanes can be permuted too, but never consume the extra rate.
pub(super) fn fill<const N: usize>(
    states: &mut [State1600; N],
    polys: &mut [Coefficients; N],
    active: usize,
    squeeze: &mut impl FnMut(&mut [State1600; N], &mut [Block<N>]),
) -> Result<[bool; N]> {
    let mut blocks = [[[0; RATE_WORDS]; N]; MATRIX_BLOCKS_PER_ENTRY];
    squeeze(states, &mut blocks);
    let mut continued = [false; N];
    let mut filled = [0; N];
    for lane in 0..active {
        for block in &blocks {
            append_rate(&mut polys[lane], &mut filled[lane], &block[lane]);
        }
        continued[lane] = filled[lane] < RING_DEGREE;
    }
    if continued.contains(&true) {
        squeeze(states, &mut blocks[..1]);
        for lane in 0..active {
            if continued[lane] {
                append_rate(&mut polys[lane], &mut filled[lane], &blocks[0][lane]);
                if filled[lane] < RING_DEGREE {
                    return Err(Error::MatrixCapacity);
                }
            }
        }
    }
    Ok(continued)
}

// Only tests substitute a scripted stream. Production always passes the kernel's squeeze.
pub(super) fn eval<const N: usize>(
    kernel: KeyBatch<N>,
    shared: &SharedVectors,
    keys: &[&[u8]],
    out: &mut [[Ext6; 2]],
    mut squeeze: impl FnMut(&mut [State1600; N], &mut [Block<N>]),
) -> Result<()> {
    assert_eq!(keys.len(), out.len(), "output length matches key count");
    let mut polys = [[0; RING_DEGREE]; N];
    let cols = shared.params.l();
    let cells = shared.matrix_entries();
    for (tile, dst) in keys.chunks(STREAM_TILE).zip(out.chunks_mut(STREAM_TILE)) {
        let mut seeds = [[0; 4]; STREAM_TILE];
        for (seed, &key) in seeds.iter_mut().zip(tile) {
            *seed = rho_to_words(&pk_split(shared.params, key)?.0);
        }
        let mut used = [false; STREAM_TILE];
        let mut sums = [[0; DEGREE]; STREAM_TILE];
        for base in (0..cells).step_by(N) {
            // A strip is tile.len() runs of span consecutive entries.
            // The 30-entry parameter set can end with a short run.
            let span = N.min(cells - base);
            let streams = tile.len() * span;
            for start in (0..streams).step_by(N) {
                let active = N.min(streams - start);
                let slot = |lane: usize| {
                    if span == N {
                        (start / N, base + lane)
                    } else {
                        ((start + lane) / span, base + (start + lane) % span)
                    }
                };
                let mut states = [[0; 25]; N];
                for (lane, state) in states[..active].iter_mut().enumerate() {
                    let (key, entry) = slot(lane);
                    init_matrix_entry_state(state, &seeds[key], entry / cols, entry % cols);
                }
                let continued = fill(&mut states, &mut polys, active, &mut squeeze)?;
                for lane in 0..active {
                    let (key, entry) = slot(lane);
                    if continued[lane] {
                        if used[key] {
                            return Err(Error::MatrixCapacity);
                        }
                        used[key] = true;
                    }
                    kernel.dot_matrix(&polys[lane], shared.phi_entry(entry), &mut sums[key]);
                }
            }
        }
        for ((output, key), sum) in dst.iter_mut().zip(tile).zip(sums) {
            let mut t1 = [0; DEGREE];
            // pk_split checked exactly one 320-byte polynomial per row.
            for (packed, weights) in key[32..].as_chunks::<320>().0.iter().zip(&shared.psi) {
                kernel.dot_packed(packed, weights, &mut t1);
            }
            *output = [Ext6::reduced(sum), Ext6::reduced(t1)];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_checks_forced_and_partial_sets() {
        for mask in 0_usize..4 {
            let supported = |level| match level {
                Level::Portable => true,
                Level::Avx2 => mask & 1 != 0,
                Level::Avx512 => mask & 2 != 0,
            };
            let expected = [Level::Portable, Level::Avx2, Level::Avx512, Level::Avx512];
            assert_eq!(select(None, supported), Ok(expected[mask]));
            for level in Level::ALL {
                let choice = select(Some(level.name()), supported);
                if supported(level) {
                    assert_eq!(choice, Ok(level));
                } else {
                    let error = choice.unwrap_err();
                    assert!(error.contains(VARIABLE) && error.contains(level.name()));
                }
            }
        }
        for name in ["", "native", "AVX2", "avx-512", "avx2 ", "pclmul"] {
            let fallback = level_for(Some(name), false);
            assert_eq!(Ok(fallback), select(None, |l| l.kernel().is_some()));
            assert!(select(Some(name), |_| true).is_err());
        }
    }

    #[test]
    #[should_panic(
        expected = "DOVETAIL_MLDSA_PERKEY_KERNELS=nonsense: expected portable, avx2 or avx512"
    )]
    fn unknown_forced_kernel_panics() {
        level_for(Some("nonsense"), true);
    }

    #[test]
    fn process_runs_the_requested_or_best_supported_level() {
        let actual = match process() {
            Kernel::Portable => Level::Portable,
            Kernel::Four(_) => Level::Avx2,
            Kernel::Eight(_) => Level::Avx512,
        };
        let best = if !std::is_x86_feature_detected!("avx2") {
            Level::Portable
        } else if std::is_x86_feature_detected!("avx512f") {
            Level::Avx512
        } else {
            Level::Avx2
        };
        let forced = std::env::var(VARIABLE).ok();
        assert_eq!(actual.name(), forced.as_deref().unwrap_or(best.name()));
        if std::env::var("DOVETAIL_REQUIRE_X86_LEVELS").as_deref() == Ok("1") {
            assert!(Level::ALL.iter().all(|l| l.kernel().is_some()));
        }
    }
}
