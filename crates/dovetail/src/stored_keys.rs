pub(crate) use dovetail_prover::stored_keys::write_for;
pub use dovetail_prover::stored_keys::{StoredKeys, StoredKeysError};

#[test]
fn stored_entries_follow_first_occurrence_for_both_views() {
    use crate::params::{MlDsa44, MlDsa65, MlDsa87, ParamSet};
    use crate::StatementViewFor;
    use crate::{BinaryStatementFor, PublicRecordFor, StatementFor};

    fn check<P: ParamSet>(
        width: usize,
        write: impl Fn(StatementViewFor<'_, P>, &mut Vec<u8>) -> Result<usize, StoredKeysError>,
    ) {
        let records = (0..256)
            .map(|i| {
                let tag = if i == 2 { 1 } else { 2 };
                PublicRecordFor::<P>::new(&vec![tag; P::SET.params().public_key_bytes()], b"")
                    .unwrap()
            })
            .collect();
        let statement = StatementFor::new(records).unwrap();
        let bytes = statement.encode();
        let indexed = BinaryStatementFor::<P>::decode(&bytes).unwrap();
        let mut owned = Vec::new();
        let mut binary = Vec::new();
        assert_eq!(
            write(StatementViewFor::Records(&statement), &mut owned),
            Ok(2)
        );
        assert_eq!(
            write(StatementViewFor::Binary(&indexed), &mut binary),
            Ok(2)
        );
        assert_eq!(owned, binary);
        assert_eq!(owned.len(), 32 + 2 * width);
        for (entry, i) in owned[32..].chunks_exact(width).zip([0, 2]) {
            assert!(entry.starts_with(statement.records()[i].public_key().as_ref()));
        }
    }

    check::<MlDsa44>(21_872, |view, out| {
        crate::mldsa44::stored_keys::write(view, out)
    });
    check::<MlDsa65>(38_910, |view, out| {
        crate::mldsa65::stored_keys::write(view, out)
    });
    check::<MlDsa87>(68_248, |view, out| {
        crate::mldsa87::stored_keys::write(view, out)
    });
}
