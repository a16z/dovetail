//! `SampleInBall` uses fixed integer caps. The tests estimate the tail offline.

use dovetail_mldsa::ParameterSet;

/// Sign bytes preceding rejection draws.
pub const SIGN_BYTES: u32 = 8;

/// Frozen rejection-draw caps, excluding the eight sign bytes.
#[must_use]
pub const fn default_cap(set: ParameterSet) -> u32 {
    match set {
        ParameterSet::MlDsa44 => 128,
        ParameterSet::MlDsa65 | ParameterSet::MlDsa87 => 264,
    }
}

/// Squeezed bytes including signs. u64 avoids overflow for every u32 cap.
#[must_use]
pub const fn squeezed_bytes(cap: u32) -> u64 {
    SIGN_BYTES as u64 + cap as u64
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use dovetail_mldsa::params::RING_DEGREE;

    /// Aggregate failure target exponent.
    pub(crate) const AGGREGATE_TAIL_LOG2: u32 = 128;

    fn distribution(set: ParameterSet, max: usize) -> (Vec<f64>, f64) {
        let mut dist = vec![0.0; max + 1];
        let mut next = vec![0.0; max + 1];
        dist[0] = 1.0;
        let mut overflow = 0.0;
        for i in (RING_DEGREE as u32 - set.params().tau())..RING_DEGREE as u32 {
            let success = f64::from(i + 1) / f64::from(RING_DEGREE as u32);
            let fail = 1.0 - success;
            next[0] = 0.0;
            for d in 1..=max {
                next[d] = fail * next[d - 1] + success * dist[d - 1];
            }
            overflow += dist.iter().fold(0.0, |past, mass| fail * past + mass);
            std::mem::swap(&mut dist, &mut next);
        }
        (dist, overflow)
    }

    /// Estimate `log2 Pr[draws > cap]` by a positive-term recurrence over independent
    /// geometric waiting times with success probabilities (i+1)/256.
    /// Caps above 4096 return negative infinity after floating-point underflow.
    /// This function must not decide verifier acceptance.
    #[must_use]
    pub(crate) fn tail_log2(set: ParameterSet, cap: u32) -> f64 {
        distribution(set, cap.min(4096) as usize).1.log2()
    }

    /// Offline minimum cap meeting the estimated union bound. Unsupported batch
    /// exponents or an unattained target return an error.
    pub(crate) fn min_cap(set: ParameterSet, max_batch_log2: u32) -> Result<u32, &'static str> {
        if max_batch_log2 > crate::relation::descriptor::MAX_BATCH_LOG2 {
            return Err("unsupported batch exponent");
        }
        let target = -(f64::from(AGGREGATE_TAIL_LOG2) + f64::from(max_batch_log2));
        let mut lo = set.params().tau();
        let mut hi = 512;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if tail_log2(set, mid) <= target {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        if tail_log2(set, lo) <= target {
            Ok(lo)
        } else {
            Err("sampler target not attained")
        }
    }

    #[test]
    fn caps_and_distribution() {
        for set in ParameterSet::ALL {
            assert!(
                tail_log2(set, default_cap(set))
                    <= -f64::from(
                        AGGREGATE_TAIL_LOG2 + crate::relation::descriptor::MAX_BATCH_LOG2
                    )
            );
            let cap = min_cap(set, crate::relation::descriptor::MAX_BATCH_LOG2).unwrap();
            assert!(cap <= default_cap(set));
            assert!(
                tail_log2(set, cap)
                    <= -f64::from(
                        AGGREGATE_TAIL_LOG2 + crate::relation::descriptor::MAX_BATCH_LOG2
                    )
            );
            assert!(
                tail_log2(set, cap - 1)
                    > -f64::from(AGGREGATE_TAIL_LOG2 + crate::relation::descriptor::MAX_BATCH_LOG2)
            );
            let (dist, tail) = distribution(set, 512);
            assert!((dist.iter().sum::<f64>() + tail - 1.0).abs() < 1e-9);
            assert!(dist[..set.params().tau() as usize]
                .iter()
                .all(|&x| x == 0.0));
        }
    }
}
