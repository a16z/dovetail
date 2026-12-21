#![cfg(feature = "prover")]
use crate::support::{self, Fixture};
use dovetail_mldsa::ParameterSet;
use dovetail_tables::{
    batch_layout::{BatchLayout, Column, RING},
    profile::LaneProfile,
    prover::batch::{Batch, BatchError},
    public::{PublicError, PublicTables, RecordKeys},
};
use sha2::{Digest, Sha256};

fn profile() -> LaneProfile {
    LaneProfile::new(ParameterSet::MlDsa44, 256).unwrap()
}
fn hash(bytes: &[u8]) -> String {
    use core::fmt::Write;
    Sha256::digest(bytes)
        .iter()
        .fold(String::new(), |mut out, b| {
            write!(&mut out, "{b:02x}").unwrap();
            out
        })
}

/// Position of a table in the fixture's canonical table order.
fn table(name: &str) -> usize {
    support::TABLES
        .iter()
        .position(|table| *table == name)
        .unwrap()
}

/// The fixture's rows give the batch its response, and the sign bit and the
/// hint of the witness rows are the stage's `s` and `delta^2`: the sign of
/// the low part of `Decompose` is the tuple's sign at every residue, the
/// corner included, and a hint is the square of its step.
#[test]
fn signed_batch_gives_the_response_the_sign_and_the_hints_of_the_stage() {
    let fixture = Fixture::native();
    let encoded = fixture.encode();
    assert_eq!(Fixture::decode(&encoded).unwrap(), fixture);
    let rows = (0..256)
        .map(|i| {
            let row = &fixture.rows[i % fixture.rows.len()];
            (&row.0, &row.1)
        })
        .collect::<Vec<_>>();
    let batch = Batch::from_rows(profile(), &rows).unwrap();
    assert_eq!(batch.layout().num_vars(), 18);
    let blocks = |column: Column, name: &str, map: fn(i64) -> i64| {
        let expected = &fixture.tables[table(name)];
        let cells: Vec<i64> = batch.cells(column).values().collect();
        for block in cells.chunks_exact(expected.len()) {
            assert!(
                block.iter().copied().map(map).eq(expected.iter().copied()),
                "{}",
                column.name()
            );
        }
    };
    let [response, _] = batch.words();
    let expected = &fixture.tables[table("z")];
    for block in response.chunks_exact(expected.len()) {
        assert!(
            block
                .iter()
                .copied()
                .map(i64::from)
                .eq(expected.iter().copied()),
            "z"
        );
    }
    blocks(Column::S, "s", |cell| cell);
    blocks(Column::Delta, "hints", |cell| cell * cell);
    for table in batch.sampler() {
        assert!(table.iter().all(|x| *x == 0));
    }
    for (row, (public, _)) in rows.iter().enumerate() {
        let layout = batch.layout();
        for i in 0..4 {
            let base = layout.index(row, i, 0).unwrap();
            assert_eq!(
                batch.public().t1_shifted().unwrap()[base..base + RING],
                public.key.t1_shifted()[i]
            );
            for j in 0..4 {
                let start = layout.matrix_index(row, i, j, 0).unwrap();
                assert_eq!(
                    batch.public().a().unwrap()[start..start + RING],
                    public.key.a()[i][j]
                );
            }
        }
        let challenge = batch.challenge()[row * RING..(row + 1) * RING].iter();
        let wide = challenge.map(|&cell| i32::from(cell));
        assert!(wide.eq(public.c.iter().copied()));
    }
    let s0_receipt: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/research-44-four-rows.receipt.json")).unwrap();
    assert_eq!(s0_receipt["fixture_sha256"], hash(&encoded));
}

/// Both ends of the response window pass and one step outside fails; a
/// batch of another record count and a row with a missing polynomial are
/// refused by shape.
#[test]
fn boundary_responses_and_shape_rejections() {
    let fixture = Fixture::native();
    let (public, mut witness) = fixture.rows[0].clone();
    let p = ParameterSet::MlDsa44.params();
    let z_limit = i32::try_from(p.gamma1() - p.beta() - 1).unwrap();
    witness.z[0][0] = -z_limit;
    witness.z[0][1] = z_limit;
    let batch = Batch::from_rows(profile(), &[(&public, &witness); 256]).unwrap();
    assert_eq!(batch.words()[0][..2], [-z_limit, z_limit]);
    let mut bad = witness.clone();
    bad.z[0][0] = z_limit + 1;
    assert_eq!(
        Batch::from_rows(profile(), &[(&public, &bad); 256]).unwrap_err(),
        BatchError::Window(Column::Z)
    );
    assert_eq!(
        Batch::from_rows(profile(), &[(&public, &witness)]).unwrap_err(),
        BatchError::Shape
    );
    witness.z.pop();
    assert_eq!(
        Batch::from_rows(profile(), &[(&public, &witness); 256]).unwrap_err(),
        BatchError::Shape
    );
    assert!(LaneProfile::new(ParameterSet::MlDsa44, 4).is_err());
    assert!(LaneProfile::new(ParameterSet::MlDsa44, 32769).is_err());
}

#[test]
fn verifier_recomputes_every_key_even_at_zero_weight() {
    let fixture = Fixture::native();
    let mut keys = vec![fixture.pk.as_slice(); 256];
    // All-zero weights select no rows. They do not enter admission at all.
    let zero_weights = [0; 256];
    keys[zero_weights.len() - 1] = &fixture.pk[..fixture.pk.len() - 1];
    assert!(matches!(
        RecordKeys::for_verifier(profile(), &keys),
        Err(PublicError::Native(_))
    ));
    keys[255] = &fixture.pk;
    let admitted = RecordKeys::for_verifier(profile(), &keys).unwrap();
    let recomputed = admitted.tables();
    let rows = vec![&fixture.rows[0].0; 256];
    let from_rows = PublicTables::from_rows(profile(), &rows).unwrap();
    // The verifier's tables hold the key hash of every record and no cell.
    assert!(recomputed.a().is_none());
    assert!(recomputed.t1_shifted().is_none());
    assert_eq!(recomputed.key_hashes().map(<[_]>::len), Some(256));
    assert_eq!(recomputed.layout(), from_rows.layout());
    assert_eq!(recomputed.layout(), BatchLayout::new(profile()));
    assert_eq!(
        RecordKeys::for_verifier(profile(), &keys[..255]).err(),
        Some(PublicError::Shape)
    );
}
