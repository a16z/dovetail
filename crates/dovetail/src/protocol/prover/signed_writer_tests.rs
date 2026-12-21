use super::*;
use crate::bit_table::{test_layout, witness};
use crate::input::{RecordRowsFor, RecordSet};
use crate::params::{MlDsa65, MlDsa87};
use crate::sampler_memory::witness::PackedWitness;
use crate::statement::{PublicRecordFor, StatementFor};
use dovetail_commitment::mldsa::{aggregate::range_bits::BitRule, mldsa65, mldsa87};
use dovetail_mldsa::scheme;

#[test]
fn signed_plural_writers_match_singular_slices_and_literal_cells() {
    // Use the commitment rules independently of the writer's range_families_for.
    check::<MlDsa65>(
        mldsa65::SELECTED_RESPONSE,
        mldsa65::SELECTED_LOW,
        mldsa65::SELECTED_SLACK,
    );
    check::<MlDsa87>(
        mldsa87::SELECTED_RESPONSE,
        mldsa87::SELECTED_LOW,
        mldsa87::SELECTED_SLACK,
    );
}

fn check<P: RecordSet>(response_rule: BitRule, low_rule: BitRule, slack_rule: BitRule) {
    let keys = [41, 42].map(|tag| scheme::keygen_internal(P::SET, &[tag; 32]));
    let mut public = Vec::new();
    let mut signatures = Vec::new();
    for i in 0..256_u32 {
        let (pk, sk) = &keys[i as usize % 2];
        let msg = i.to_le_bytes();
        public.push(PublicRecordFor::<P>::new(pk, &msg).unwrap());
        signatures.push(scheme::sign(P::SET, sk, &msg, b"", &[0; 32]).unwrap());
    }
    let statement = StatementFor::<P>::new(public).unwrap();
    let keys: Vec<_> = statement
        .records()
        .iter()
        .map(|r| r.public_key().as_ref())
        .collect();
    let sigs: Vec<_> = signatures.iter().map(Vec::as_slice).collect();
    let lane = LaneProfile::new(P::SET, 256).unwrap();
    let messages: Vec<_> = statement
        .records()
        .iter()
        .map(PublicRecordFor::message)
        .collect();
    let pass = RecordRowsFor::<P>::write_slices(&messages, &sigs, lane, &keys, None).unwrap();
    let ((batch, sampler), source) = pass
        .rows
        .unwrap()
        .prepare_protocol_with(pass.keys.tables(), |b, s| Ok((b, s)), Ok)
        .unwrap();
    let words = P::hash_words(&source);
    assert_eq!(words.len(), 256 * 512);
    let [z, low] = batch.words();
    let [sign, step, wrap, high] = batch.tuple();
    let slack = batch.column(Column::Slack);
    let expected = test_layout::wide_layout::<P>();
    let [z0, low0, sign0, _, _, sam0, slack0, _, v0, ..] = expected.ends;
    let (k, l, h_bits) = (expected.k, expected.l, expected.hash_bits);

    // Use prefixes of one admitted batch to include a one-row final tile.
    for n in [65, 256] {
        let stride = 4 * n;
        let a = &sampler.a()[..2048 * n];
        let b = &sampler.b()[..2048 * n];
        let hash = &words[..512 * n];
        let mut sw = PackedWitness::<P>::from_sampler_tables(&(a, b), n).unwrap();
        let packed = witness::build_sampler_columns_for::<P>(a, b, hash, n).unwrap();
        assert_eq!(sw.masks.len(), 160 * n);
        assert_eq!(sw.slots.len(), 264 * n);
        let mut g = vec![0; v0 * stride];
        let [h, zr, lr, uh, sam, misc] = early_regions::<P>(&mut g, n);
        h.fill(u64::MAX);
        fill_hash_slices::<P>(h, hash, n);
        witness::verify_hash_w1_matches_high_for::<P>(h, &high[..2048 * n], n).unwrap();
        let mut single = vec![0; stride];
        for (s, slice) in h.chunks_exact(stride).enumerate() {
            witness::fill_hash_slice_for::<P>(&mut single, s, hash);
            assert_eq!(slice, single.as_slice(), "H slice {s}");
        }
        fill_range_module_slices::<P, FAMILY_RESPONSE>(zr, z, n).unwrap();
        fill_range_module_slices::<P, FAMILY_LOW>(lr, low, n).unwrap();
        fill_usehint_and_slack_slices::<P>(uh, misc, sign, step, wrap, slack, n).unwrap();

        // Check both a fresh write and a rewrite with dirty tail and unused lanes.
        fill_sampler_slices::<P>(sam, &sw.masks, n);
        let fresh = sam.to_vec();
        sam.fill(u64::MAX);
        for row in sw.masks.as_chunks_mut::<160>().0 {
            for word in &mut row[128..] {
                *word |= !255_u64;
            }
        }
        fill_sampler_slices::<P>(sam, &sw.masks, n);
        assert_eq!(&*sam, fresh.as_slice());
        for (s, slice) in sam.chunks_exact(stride).enumerate() {
            single.fill(u64::MAX);
            witness::fill_sampler_slice_for::<P>(sam0 + s, &mut single, &packed);
            assert_eq!(slice, single.as_slice(), "sampler slice {s}");
        }

        // Enumerate the physical destination of each bit without layout helpers.
        let mut expected = vec![0_u64; g.len()];
        for t in 0..n {
            let mut put = |s: usize, bit: usize, value: u64| {
                expected[s * stride + 4 * t + bit / 64] |= (value & 1) << (bit % 64);
            };
            for q in 0..h_bits {
                let x = hash[512 * t + q / 128].limbs()[q % 128 / 64];
                put(q / 256, q % 256, x >> (q % 64));
            }
            for (col, rule, count, bits, start) in
                [(z, response_rule, l, 20, z0), (low, low_rule, k, 18, low0)]
            {
                for i in 0..256 * count {
                    let x = rule.encode(i64::from(col[t * 2048 + i])).unwrap();
                    for bit in 0..bits {
                        put(start + i / 256 * bits + bit, i % 256, u64::from(x >> bit));
                    }
                }
            }
            for i in 0..256 * k {
                let src = t * 2048 + i;
                let s = sign0 + i / 256;
                put(s, i % 256, u64::from(sign[src] == 1));
                put(s + k, i % 256, u64::from(step[src] != 0));
                put(s + 2 * k, i % 256, u64::from(wrap[src] != 0));
            }
            for draw in 0..264 {
                let slot = sw.slots[t * 264 + draw];
                for col in 0..23 {
                    let value = slot >> if col < 16 { col } else { col + 8 };
                    if draw < 256 {
                        put(sam0 + col, draw, value);
                    } else {
                        put(sam0 + 23, 8 * col + draw - 256, value);
                    }
                }
            }
            expected[slack0 * stride + 4 * t] = u64::from(slack_rule.encode(slack[t]).unwrap());
        }
        for (i, (&actual, &want)) in g.iter().zip(&expected).enumerate() {
            assert_eq!(
                actual,
                want,
                "{n} records, slice {}, word {}",
                i / stride,
                i % stride
            );
        }
    }
}
