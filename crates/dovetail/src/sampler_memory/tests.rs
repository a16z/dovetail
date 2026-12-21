//! Compare the packed sampler with the independently stored column bits.
use super::field_ops::{eq_table, scale_i64};
use super::layout::{
    PieceLayout, COL_ACCEPT, COL_BYTE, COL_COUNTER, COL_SIGN, COL_V_MINUS, COL_V_PLUS,
};
use super::{witness::DenseWitness, Shape};
use crate::params::{MlDsa44, ParamSet};
use crate::statement::{PublicRecordFor, StatementFor};
use dovetail_mldsa::{scheme, ParameterSet};
use dovetail_proof::field::Ext2;
use jolt_field::Zero;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::sync::OnceLock;

const TEST_RECORDS: usize = 256;
const TEST_KEYS: usize = 16;

struct Fixture {
    statement: StatementFor<MlDsa44>,
    signatures: Vec<Vec<u8>>,
}

fn build_fixture(records: usize) -> Fixture {
    let set = ParameterSet::MlDsa44;
    let pairs: Vec<_> = (0..TEST_KEYS)
        .map(|k| {
            let mut seed = [0_u8; 32];
            seed[0] = (k as u8).wrapping_add(11);
            seed[1] = 0x5A;
            scheme::keygen_internal(set, &seed)
        })
        .collect();
    let mut pub_records = Vec::with_capacity(records);
    let mut signatures = Vec::with_capacity(records);
    for rec in 0..records {
        let key_idx = rec % TEST_KEYS;
        let msg = format!("sampler-memory-test-record-{rec}");
        let mut rnd = [0_u8; 32];
        rnd[0] = (rec & 0xFF) as u8;
        rnd[1] = (rec >> 8) as u8;
        let sig = scheme::sign(set, &pairs[key_idx].1, msg.as_bytes(), b"", &rnd)
            .expect("deterministic ML-DSA-44 signing succeeds");
        pub_records.push(
            PublicRecordFor::<MlDsa44>::new(&pairs[key_idx].0, msg.as_bytes())
                .expect("valid ML-DSA-44 public record"),
        );
        signatures.push(sig);
    }
    let statement = StatementFor::<MlDsa44>::new(pub_records).expect("valid test statement");
    Fixture {
        statement,
        signatures,
    }
}

fn fixture() -> &'static Fixture {
    static FIXTURE: OnceLock<Fixture> = OnceLock::new();
    FIXTURE.get_or_init(|| build_fixture(TEST_RECORDS))
}

type Columns44 = DenseWitness<MlDsa44, { MlDsa44::SEED_BYTES }>;

/// Evaluate the final memory `c_hat(r_a, r_t)` produced by replaying the
/// committed bit columns of `witness`.
#[must_use]
fn replay_final_memory_eval(witness: &Columns44, r_a: &[Ext2], r_t: &[Ext2]) -> Ext2 {
    let eq_a = eq_table(r_a);
    let eq_t = eq_table(r_t);
    let acc_col = &witness.bits[COL_ACCEPT];
    let one_rec = |(t, &wt): (usize, &Ext2)| -> Ext2 {
        let base = MlDsa44::LIVE_DRAWS * t;
        let mut inner = Ext2::zero();
        for s in 0..MlDsa44::LIVE_DRAWS {
            let cell = base + s;
            if acc_col[cell] == 0 {
                continue;
            }
            let byte = read_byte(witness, cell);
            let target = 255 - read_counter(witness, cell);
            let v = read_v(witness, cell);
            let signed = 1 - 2 * i64::from(witness.bits[COL_SIGN][cell]);
            inner += scale_i64(eq_a[target], v) + scale_i64(eq_a[byte], signed - v);
        }
        wt * inner
    };
    #[cfg(feature = "parallel")]
    {
        eq_t.par_iter()
            .enumerate()
            .map(one_rec)
            .reduce(Ext2::zero, |a, b| a + b)
    }
    #[cfg(not(feature = "parallel"))]
    {
        eq_t.iter()
            .enumerate()
            .map(one_rec)
            .fold(Ext2::zero(), |a, b| a + b)
    }
}

#[inline]
fn read_byte(witness: &Columns44, cell: usize) -> usize {
    let mut value = 0_usize;
    for k in 0..8 {
        value |= usize::from(witness.bits[COL_BYTE + k][cell] != 0) << k;
    }
    value
}

#[inline]
fn read_counter(witness: &Columns44, cell: usize) -> usize {
    let mut value = 0_usize;
    for h in 0..6 {
        value |= usize::from(witness.bits[COL_COUNTER + h][cell] != 0) << h;
    }
    value
}

#[inline]
fn read_v(witness: &Columns44, cell: usize) -> i64 {
    i64::from(witness.bits[COL_V_PLUS][cell]) - i64::from(witness.bits[COL_V_MINUS][cell])
}

fn last_inactive_slot(witness: &Columns44, record: usize) -> usize {
    let base = MlDsa44::SLOTS * record;
    let slot = MlDsa44::SLOTS - 1;
    let counter: usize = (0..6)
        .map(|h| usize::from(witness.bits[COL_COUNTER + h][base + slot]) << h)
        .sum();
    assert_eq!(
        witness.bits[COL_ACCEPT][base + slot],
        0,
        "slot 127 should be inactive"
    );
    assert_eq!(counter, 63, "slot 127 should have counter == 63");
    slot
}

#[test]
fn packed_witness_matches_column_bits_masks_claim_and_signs() {
    use super::read_check::{read_value_claim, ReadCheckKernelFor};
    use super::slot_check::{FLAG_HONEST_PRODS, FLAG_INACTIVE};
    use super::witness::{PackedWitness, RefreshSlotMasks};
    use dovetail_proof::{field::Fp, sumcheck::SumcheckKernel};
    use dovetail_tables::profile::LaneProfile;
    use jolt_field::Ring;

    let f = fixture();
    let signatures: Vec<_> = f.signatures.iter().map(Vec::as_slice).collect();
    let keys: Vec<_> = f
        .statement
        .records()
        .iter()
        .map(|r| r.public_key().as_slice())
        .collect();
    let lane = LaneProfile::new(ParameterSet::MlDsa44, TEST_RECORDS).unwrap();
    let messages: Vec<_> = f
        .statement
        .records()
        .iter()
        .map(PublicRecordFor::message)
        .collect();
    let pass = crate::input::RecordRowsFor::<MlDsa44>::write_slices(
        &messages,
        &signatures,
        lane,
        &keys,
        None,
    )
    .unwrap();
    let (tables, ()) = pass
        .rows
        .unwrap()
        .prepare_protocol_with(pass.keys.tables(), |_, sampler| Ok(sampler), |_| Ok(()))
        .unwrap();
    let columns = Columns44::from_sampler_tables(
        &tables,
        vec![[0; MlDsa44::SEED_BYTES]; TEST_RECORDS],
        PieceLayout::two_bit(),
    )
    .unwrap();
    let mut packed = PackedWitness::<MlDsa44>::from_sampler_tables(&tables, TEST_RECORDS).unwrap();
    let ncols = columns.layout.total_columns();
    let stride = ncols + 1;
    for (i, &word) in packed.slots.iter().enumerate() {
        let mut expected = FLAG_HONEST_PRODS;
        for (c, col) in columns.bits.iter().enumerate() {
            expected |= u64::from(col[i]) << c;
            assert_eq!(
                (packed.masks[i / 64 * stride + c] >> (i % 64)) & 1,
                u64::from(col[i])
            );
        }
        for rule in columns.layout.product_rules() {
            let product = (word >> rule.left) & (word >> rule.right) & 1;
            assert_eq!((word >> rule.product) & 1, product);
        }
        if expected & 63 == 63 {
            expected |= FLAG_INACTIVE;
        }
        assert_eq!(word, expected);
        assert_eq!(
            (packed.masks[i / 64 * stride + ncols] >> (i % 64)) & 1,
            u64::from(expected & FLAG_INACTIVE != 0)
        );
    }

    let coord = |i: usize| {
        Ext2::new(
            Fp::from_u64((i + 13) as u64),
            Fp::from_u64((i * 7 + 1) as u64),
        )
    };
    let rho: Vec<_> = (0..TEST_RECORDS.ilog2() as usize).map(coord).collect();
    let re: Vec<_> = (22..28).map(coord).collect();
    assert_eq!(
        packed.sign_target(&rho, &re).0,
        columns.sign_target(&rho, &re)
    );
    let slot: Vec<_> = (41..48).map(coord).collect();
    let mut columns = columns;
    // Include a read at a rejected slot independently of the accepted trace.
    let cell = last_inactive_slot(&columns, 0);
    columns.bits[COL_V_PLUS][cell] = 1;
    packed.slots[cell] |= 1 << COL_V_PLUS;
    packed.refresh_slot_masks(cell);
    let read =
        ReadCheckKernelFor::<MlDsa44>::from_packed(&packed.slots, &packed.masks, &slot, &rho);
    let address: Vec<_> = (51..59).map(coord).collect();
    assert_eq!(
        read.final_memory_eval(&address, &rho),
        replay_final_memory_eval(&columns, &address, &rho)
    );
    assert_eq!(read.input_claim(), read_value_claim(&columns, &slot, &rho));
}
