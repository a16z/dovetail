use super::*;

const Q: u32 = 8_380_417;
const MAX: u32 = (1 << 23) - 1;
const SUFFIX: u64 = 0x1f_0000;
struct Prefix {
    seed: [u64; 4],
    state: [u64; 25],
    accepted: Vec<i32>,
    saw_boundaries: bool,
}

fn reference(counter: u64) -> Prefix {
    let seed = [counter, 0, 0, 0];
    let mut state = [0; 25];
    state[..4].copy_from_slice(&seed);
    state[4] = SUFFIX;
    state[20] = 1 << 63;
    let mut accepted = Vec::new();
    let mut saw_boundaries = false;
    for _ in 0..5 {
        keccak_f1600_spec(&mut state);
        let bytes: Vec<u8> = state[..21].iter().flat_map(|w| w.to_le_bytes()).collect();
        for (group, b) in bytes.as_chunks::<12>().0.iter().enumerate() {
            let repeated = u32::from_le_bytes([b[0], b[0], b[0], 0]);
            let high = if group % 2 == 1 { b[11] & 0x80 } else { 0 };
            let last = u32::from_le_bytes([b[9], b[10], b[11] & 0x7f, high]);
            saw_boundaries |= b[0] == 0xff && accepted.len() < 256;
            for v in [repeated & (Q - 1), repeated & Q, repeated & MAX, last] {
                if v < Q && accepted.len() < 256 {
                    accepted.push(v.cast_signed());
                }
            }
        }
    }
    Prefix {
        seed,
        state,
        accepted,
        saw_boundaries,
    }
}

/// Use the production fused body with test-only gather tables. A matching
/// byte 0xff presents Q-1, Q and 2^23-1 side by side. Keeping one extra
/// high bit in every eighth candidate makes a six-block fixture searchable.
#[test]
fn fused_short_lane_exports_the_fifth_state() {
    let Some(token) = require_or_skip_sha3("fused_short_lane_exports_the_fifth_state") else {
        return;
    };
    let tables = ExpandInRegTables {
        rc: ROUND_CONSTANTS,
        idx_lo: [0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 9, 10, 11, 255],
        idx_hi: [4, 4, 4, 255, 4, 4, 4, 255, 4, 4, 4, 255, 13, 14, 15, 15],
        mask: [Q - 1, Q, MAX, MAX | (1 << 31)],
    };
    let mut short = None;
    let mut full = None;
    for counter in 0..4096 {
        let fixture = reference(counter);
        if fixture.accepted.len() == 256 {
            full = Some(fixture);
        } else if fixture.saw_boundaries {
            short = Some(fixture);
        }
        if short.is_some() && full.is_some() {
            break;
        }
    }
    let short = short.expect("conditioned short stream with all three boundaries");
    let full = full.expect("conditioned full stream");
    for pair in [[&short, &full], [&full, &short]] {
        // One full eight-candidate store of canary space on either side.
        let mut out = [[-1_i32; 8 + 256 + 8]; 2];
        let [a, b] = &mut out;
        let mut overflow = InterleavedStatePair([u64::MAX; 50]);
        // SAFETY: the token witnesses SHA3. Each disjoint destination has
        // space for 256 i32s. The typed tables and state have ABI alignment.
        let packed = unsafe {
            keccak_f1600_x2_expand_5blocks_inreg_sha3(
                pair[0].seed.as_ptr(),
                pair[1].seed.as_ptr(),
                SUFFIX,
                SUFFIX,
                a[8..264].as_mut_ptr(),
                b[8..264].as_mut_ptr(),
                &raw mut overflow.0,
                &raw const tables,
            )
        };
        for (lane, fixture) in pair.iter().enumerate() {
            let n = fixture.accepted.len();
            assert_eq!((packed >> (32 * lane)) & 0xffff_ffff, n as u64);
            assert!(out[lane][..8].iter().all(|&v| v == -1));
            assert_eq!(&out[lane][8..8 + n], fixture.accepted.as_slice());
            assert!(out[lane][8 + n..].iter().all(|&v| v == -1));
            for (word, &value) in fixture.state.iter().enumerate() {
                assert_eq!(overflow.0[2 * word + lane], value);
            }
        }
        token.permute_pair_interleaved(&mut overflow);
        for (lane, fixture) in pair.iter().enumerate() {
            let mut sixth = fixture.state;
            keccak_f1600_spec(&mut sixth);
            let bytes: Vec<u8> = sixth[..21].iter().flat_map(|w| w.to_le_bytes()).collect();
            let valid = bytes
                .as_chunks::<3>()
                .0
                .iter()
                .filter(|b| u32::from_le_bytes([b[0], b[1], b[2] & 0x7f, 0]) < Q)
                .count();
            assert!(
                fixture.accepted.len() + valid >= 256,
                "six ordinary blocks suffice after conditioning the prefix"
            );
            for (word, &value) in sixth.iter().enumerate() {
                assert_eq!(overflow.0[2 * word + lane], value);
            }
        }
    }
}

#[test]
fn fused_dot_prev_short_lane_exports_the_fifth_state_and_dots_prev() {
    let Some(_token) =
        require_or_skip_sha3("fused_dot_prev_short_lane_exports_the_fifth_state_and_dots_prev")
    else {
        return;
    };
    let tables = ExpandInRegTables {
        rc: ROUND_CONSTANTS,
        idx_lo: [0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 9, 10, 11, 255],
        idx_hi: [4, 4, 4, 255, 4, 4, 4, 255, 4, 4, 4, 255, 13, 14, 15, 15],
        mask: [Q - 1, Q, MAX, MAX | (1 << 31)],
    };
    let mut short = None;
    let mut full = None;
    for counter in 0..4096 {
        let fixture = reference(counter);
        if fixture.accepted.len() == 256 {
            full = Some(fixture);
        } else if fixture.saw_boundaries {
            short = Some(fixture);
        }
        if short.is_some() && full.is_some() {
            break;
        }
    }
    let short = short.expect("conditioned short stream");
    let full = full.expect("conditioned full stream");
    let prev_polys = [[(Q - 1).cast_signed(); 256]; 2];
    let prev_weights = [[[Q - 1; 6]; 256]; 2];
    let init_sums = [11_u64, 22, 33, 44, 55, 66];
    let delta = u64::try_from(Sha3Token::PIPELINED_DOT_COEFFS).expect("476 fits u64")
        * u64::from(Q - 1)
        * u64::from(Q - 1);
    let want_sums = init_sums.map(|s| s + delta);
    for pair in [[&short, &full], [&full, &short]] {
        let mut out = [[-1_i32; 8 + 256 + 8]; 2];
        let [a, b] = &mut out;
        let mut overflow = InterleavedStatePair([u64::MAX; 50]);
        let mut sums = init_sums;
        let ctx = ExpandDotPrevCtx {
            overflow_state: &raw mut overflow.0,
            prev_polys: prev_polys.as_ptr().cast::<i32>(),
            prev_weights: prev_weights.as_ptr().cast::<u32>(),
            prev_sums: sums.as_mut_ptr(),
        };
        // SAFETY: `_token` witnesses SHA3; destination buffers hold 256
        // `i32`s each and `ctx` pointers match the assembly contract.
        let packed = unsafe {
            keccak_f1600_x2_expand_5blocks_dot_prev_inreg_sha3(
                pair[0].seed.as_ptr(),
                pair[1].seed.as_ptr(),
                SUFFIX,
                SUFFIX,
                a[8..264].as_mut_ptr(),
                b[8..264].as_mut_ptr(),
                &raw const ctx,
                &raw const tables,
            )
        };
        assert_eq!(sums, want_sums);
        for (lane, fixture) in pair.iter().enumerate() {
            let n = fixture.accepted.len();
            assert_eq!((packed >> (32 * lane)) & 0xffff_ffff, n as u64);
            assert!(out[lane][..8].iter().all(|&v| v == -1));
            assert_eq!(&out[lane][8..8 + n], fixture.accepted.as_slice());
            assert!(out[lane][8 + n..].iter().all(|&v| v == -1));
            for (word, &value) in fixture.state.iter().enumerate() {
                assert_eq!(overflow.0[2 * word + lane], value);
            }
        }
    }
}

// The native test crate cannot call private Keccak test code.
// Transfer the actual assembly outputs and an independent sixth
// state without exposing conditioned tables in the library API.
fn write_refill_case(
    file: &mut std::fs::File,
    packed: u64,
    overflow: &InterleavedStatePair,
    out: &[[i32; 8 + 256 + 8]; 2],
    pair: [&Prefix; 2],
) {
    use std::io::Write;

    let mut bytes = packed.to_le_bytes().to_vec();
    for word in overflow.0 {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    for (poly, fixture) in out.iter().zip(pair) {
        for c in &poly[8..264] {
            bytes.extend_from_slice(&c.to_le_bytes());
        }
        let mut sixth = fixture.state;
        keccak_f1600_spec(&mut sixth);
        for word in sixth {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
    }
    file.write_all(&bytes).expect("write conditioned pair");
}

#[test]
fn fused_dot_prev_t1_short_lane_exports_fifth_state_and_dots_both() {
    let Some(_token) =
        require_or_skip_sha3("fused_dot_prev_t1_short_lane_exports_fifth_state_and_dots_both")
    else {
        return;
    };
    let tables = ExpandInRegTables {
        rc: ROUND_CONSTANTS,
        idx_lo: [0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 9, 10, 11, 255],
        idx_hi: [4, 4, 4, 255, 4, 4, 4, 255, 4, 4, 4, 255, 13, 14, 15, 15],
        mask: [Q - 1, Q, MAX, MAX | (1 << 31)],
    };
    let mut short = None;
    let mut full = None;
    for counter in 0..4096 {
        let fixture = reference(counter);
        if fixture.accepted.len() == 256 {
            full = Some(fixture);
        } else if fixture.saw_boundaries {
            short = Some(fixture);
        }
        if short.is_some() && full.is_some() {
            break;
        }
    }
    let short = short.expect("conditioned short stream");
    let full = full.expect("conditioned full stream");
    let prev_polys = [[(Q - 1).cast_signed(); 256]; 2];
    let prev_weights = [[[Q - 1; 6]; 256]; 2];
    let t1_packed = [0xff_u8; 160];
    let t1_weights = [[Q - 1; 6]; 128];
    let init_z = [11_u64, 22, 33, 44, 55, 66];
    let init_c = [101_u64, 202, 303, 404, 505, 606];
    let delta_z = 512_u64 * u64::from(Q - 1) * u64::from(Q - 1);
    let delta_c = 128_u64 * 1_023_u64 * u64::from(Q - 1);
    let want_z = init_z.map(|s| s + delta_z);
    let want_c = init_c.map(|s| s + delta_c);
    let mut export = std::env::var_os("DOVETAIL_FUSED_REFILL_EXPORT")
        .map(|path| std::fs::File::create_new(path).expect("fresh refill fixture"));
    for pair in [[&short, &full], [&full, &short]] {
        let mut out = [[-1_i32; 8 + 256 + 8]; 2];
        let [a, b] = &mut out;
        let mut overflow = InterleavedStatePair([u64::MAX; 50]);
        for (lane, fixture) in pair.iter().enumerate() {
            overflow.0[48 + lane] = !fixture.state[24];
        }
        let mut sums_z = init_z;
        let mut sums_c = init_c;
        let ctx = ExpandDotPrevT1Ctx {
            overflow_state: &raw mut overflow.0,
            prev_polys: prev_polys.as_ptr().cast::<i32>(),
            prev_weights: prev_weights.as_ptr().cast::<u32>(),
            prev_sums: sums_z.as_mut_ptr(),
            t1_packed: t1_packed.as_ptr(),
            t1_weights: t1_weights.as_ptr().cast::<u32>(),
            t1_sums: sums_c.as_mut_ptr(),
        };
        // SAFETY: `_token` witnesses SHA3; destination buffers hold 256
        // `i32`s each and `ctx` pointers match the assembly contract.
        let packed = unsafe {
            keccak_f1600_x2_expand_5blocks_dot_prev_and_t1_inreg_sha3(
                pair[0].seed.as_ptr(),
                pair[1].seed.as_ptr(),
                SUFFIX,
                SUFFIX,
                a[8..264].as_mut_ptr(),
                b[8..264].as_mut_ptr(),
                &raw const ctx,
                &raw const tables,
            )
        };
        assert_eq!(sums_z, want_z);
        assert_eq!(sums_c, want_c);
        for (lane, fixture) in pair.iter().enumerate() {
            let n = fixture.accepted.len();
            let count = (packed >> (32 * lane)) & 0xffff_ffff;
            assert_eq!(count, n as u64, "conditioned lane {lane} fill");
            assert!(out[lane][..8].iter().all(|&v| v == -1));
            assert_eq!(&out[lane][8..8 + n], fixture.accepted.as_slice());
            assert!(out[lane][8 + n..].iter().all(|&v| v == -1));
            for (word, &value) in fixture.state.iter().enumerate() {
                assert_eq!(
                    overflow.0[2 * word + lane],
                    value,
                    "lane {lane} word {word}"
                );
            }
        }
        if let Some(file) = &mut export {
            write_refill_case(file, packed, &overflow, &out, pair);
        }
    }
}
