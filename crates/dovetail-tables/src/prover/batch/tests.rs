use super::*;
/// Every value that the tuple recipe and the row check leave for a cell
/// of `s`, `delta`, `e`, of the high part or of the challenge is kept by
/// its cell of one byte, and so is each end of one byte.
#[test]
fn a_cell_of_one_byte_keeps_every_value_of_the_tuple_and_of_the_high_part() {
    for cell in (-1..44).chain([i32::from(i8::MIN), i32::from(i8::MAX)]) {
        assert_eq!(i32::from(tuple_byte(cell)), cell);
    }
}

/// A value outside one byte is refused and never wrapped.
#[test]
#[should_panic(expected = "fits one byte")]
fn a_cell_of_one_byte_refuses_a_value_outside_one_byte() {
    let _ = tuple_byte(i32::from(i8::MAX) + 1);
}

#[test]
fn module_padding_and_coefficient_blocks_are_zero() {
    let mut target = vec![0; 4 * RING];
    let mut source = vec![[0; RING]; 3];
    source[0][0] = -130_993;
    source[2][RING - 1] = 130_993;
    copy_polys(&mut target, &source);
    assert_eq!(target[0], -130_993);
    assert_eq!(target[3 * RING - 1], 130_993);
    assert!(target[3 * RING..].iter().all(|x| *x == 0));
    assert!(target[1..3 * RING - 1].iter().all(|x| *x == 0));
}

mod set_writer_tests {
    use super::*;

    fn check_wrong_set(batch: &mut BatchBuilder, public: &RowPublic, witness: &RowWitness) {
        let set = public.key.parameter_set();
        for other in ParameterSet::ALL.into_iter().filter(|&other| other != set) {
            let mut foreign = BatchBuilder::new(LaneProfile::for_set_test(other));
            assert_eq!(
                foreign.rows().remove(0).write_for(set, public, witness).0,
                Err(BatchError::Shape)
            );
            assert_eq!(
                foreign.rows().remove(0).write_for(other, public, witness).0,
                Err(BatchError::Shape)
            );
            assert_eq!(
                batch.rows().remove(0).write_for(other, public, witness).0,
                Err(BatchError::Shape)
            );
            assert_eq!(
                foreign.rows().remove(0).write(public, witness).0,
                Err(BatchError::Shape)
            );
        }
    }

    fn raw_row(
        set: ParameterSet,
        c: &[i32; RING],
        high: crate::relation::Coefficients,
    ) -> (RowPublic, RowWitness) {
        let p = set.params();
        let key = crate::relation::KeyPublic::new(
            set,
            vec![vec![[0; RING]; p.l()]; p.k()],
            vec![[0; RING]; p.k()],
        )
        .unwrap();
        let public = RowPublic {
            key: Arc::new(key),
            c: *c,
            w1_prime: high,
        };
        // The batch writer derives its cells without reading these auxiliary tables.
        let tables = RowWitness {
            v: vec![],
            r0: vec![],
            r1: vec![],
            e: vec![],
            s: vec![],
            u: vec![],
            z: vec![[0; RING]; p.l()],
            w_approx: vec![[0; RING]; p.k()],
            hints: vec![[0; RING]; p.k()],
        };
        (public, tables)
    }

    #[test]
    fn raw_writer_checks_weight_and_writes_the_last_live_cells_and_padding() {
        for (set, stride, end, z_end) in [
            (ParameterSet::MlDsa44, 4 * RING, 4 * RING, 4 * RING),
            (ParameterSet::MlDsa65, 8 * RING, 6 * RING, 5 * RING),
            (ParameterSet::MlDsa87, 8 * RING, 8 * RING, 7 * RING),
        ] {
            let profile = LaneProfile::for_set_test(set);
            let p = set.params();
            let mut c = [0; RING];
            c[..p.tau() as usize].fill(-1);
            let mut high = vec![[0; RING]; p.k()];
            let last = p.k() - 1;
            high[last][RING - 1] = p.high_bits_modulus().cast_signed() - 1;
            let (public, mut tables) = raw_row(set, &c, high);
            tables.w_approx[0][0] = 1;
            // A hint on zero steps down and wraps to the largest high part.
            tables.hints[last][RING - 1] = 1;
            let bound = (p.gamma1() - p.beta() - 1).cast_signed();
            tables.z[p.l() - 1][RING - 1] = -bound;
            let write = |builder: &mut BatchBuilder, tables: &RowWitness| {
                builder.rows().remove(0).write_for(set, &public, tables).0
            };
            let mut builder = BatchBuilder::new(profile);
            assert_eq!(write(&mut builder, &tables), Ok(()));
            assert_eq!(builder.layout.row_cells(), stride);
            assert_eq!(
                builder.columns[Column::Slack.index()][0],
                i64::from(p.omega()) - 1
            );
            assert_eq!(builder.words[0][z_end - 1], -bound);
            assert!(builder.words[0][z_end..stride].iter().all(|&x| x == 0));
            assert_eq!(builder.tuple[0][0], 1);
            assert_eq!(builder.words[1][0], 0);
            assert!(builder.words[1][1..end]
                .iter()
                .all(|&x| x == p.gamma2().cast_signed() - 1));
            assert!(builder.words[1][end..stride].iter().all(|&x| x == 0));
            assert_eq!(builder.tuple[1][end - 1], -1);
            assert_eq!(builder.tuple[2][end - 1], -1);
            for column in &builder.tuple {
                assert!(column[end..stride].iter().all(|&x| x == 0));
            }
            assert_eq!(
                i32::from(builder.w1_prime[end - 1]),
                public.w1_prime[last][RING - 1]
            );
            assert!(builder.w1_prime[end..stride].iter().all(|&x| x == 0));
            assert!(builder.challenge[..RING]
                .iter()
                .zip(c)
                .all(|(&x, y)| i32::from(x) == y));

            check_wrong_set(&mut builder, &public, &tables);
            {
                let mut via_profile = BatchBuilder::new(profile);
                assert_eq!(
                    via_profile.rows().remove(0).write(&public, &tables).0,
                    Ok(())
                );
                assert_eq!(via_profile.columns, builder.columns);
                assert_eq!(via_profile.words, builder.words);
                assert_eq!(via_profile.tuple, builder.tuple);
                assert_eq!(via_profile.w1_prime, builder.w1_prime);
                assert_eq!(via_profile.challenge, builder.challenge);
            }
            if set == ParameterSet::MlDsa44 {
                assert_eq!(validate_row(&public, &tables), Ok(79));
            } else {
                let mut narrow =
                    BatchBuilder::new(LaneProfile::for_set_test(ParameterSet::MlDsa44));
                assert_eq!(write(&mut narrow, &tables), Err(BatchError::Shape));
            }
            // One hint at the last cell plus omega hints at the start.
            tables.hints[0][..p.omega() as usize].fill(1);
            let refused = write(&mut builder, &tables);
            assert_eq!(refused, Err(BatchError::HintWeight));
            assert_eq!(validate_row(&public, &tables), Err(BatchError::HintWeight));
            assert_eq!(builder.rows().remove(0).write(&public, &tables).0, refused);
            // A malformed bit takes precedence over excess weight, which in
            // turn takes precedence over tuple errors.
            tables.w_approx[0][0] = -1;
            assert_eq!(write(&mut builder, &tables), Err(BatchError::HintWeight));
            tables.hints[last][RING - 1] = 2;
            assert_eq!(
                write(&mut builder, &tables),
                Err(BatchError::Window(Column::Delta))
            );
            tables.z[0][0] = i32::MAX;
            assert_eq!(
                write(&mut builder, &tables),
                Err(BatchError::Window(Column::Z))
            );
            tables.z.push([0; RING]);
            assert_eq!(write(&mut builder, &tables), Err(BatchError::Shape));
        }
    }
}

#[test]
fn prepared_writer_matches_checked_rows_and_rejects_foreign_keys_and_builders() {
    use crate::witness::{row_from_prepared, Error, Part, ProverKey};
    use dovetail_mldsa::scheme;

    for set in ParameterSet::ALL {
        let (pk, sk) = scheme::keygen_internal(set, &[13; 32]);
        let native = BoundedVerifyingKey::new(set, &pk).unwrap();
        let signature = scheme::sign(set, &sk, b"batch", b"", &[9; 32]).unwrap();
        let record = native.prepare(b"batch", &signature).unwrap();
        let key = ProverKey::new(Arc::new(crate::relation::key_public(
            native.verifying_key(),
        )));
        let (public, witness) = row_from_prepared(&key, &record).unwrap();
        let profile = LaneProfile::for_set_test(set);
        let mut checked = BatchBuilder::new(profile);
        checked
            .rows()
            .remove(0)
            .write_for(set, &public, &witness)
            .0
            .unwrap();

        let mut direct = BatchBuilder::new(profile);
        let (wrong_pk, _) = scheme::keygen_internal(set, &[14; 32]);
        let wrong = BoundedVerifyingKey::new(set, &wrong_pk).unwrap();
        assert_eq!(
            direct
                .rows()
                .remove(1)
                .write_prepared(&wrong, &record)
                .unwrap_err(),
            Error::Relation(Part::Key)
        );
        direct
            .rows()
            .remove(0)
            .write_prepared(&native, &record)
            .unwrap()
            .0
            .unwrap();
        assert_eq!(direct.columns, checked.columns);
        assert_eq!(direct.words, checked.words);
        assert_eq!(direct.tuple, checked.tuple);
        assert_eq!(direct.w1_prime, checked.w1_prime);
        assert_eq!(direct.challenge, checked.challenge);

        let other = if set == ParameterSet::MlDsa65 {
            ParameterSet::MlDsa87
        } else {
            ParameterSet::MlDsa65
        };
        let foreign_profile = LaneProfile::for_set_test(other);
        let foreign_keys = vec![0; other.params().public_key_bytes()];
        let keys = vec![foreign_keys.as_slice(); foreign_profile.batch_size()];
        let admitted = crate::public::RecordKeys::for_verifier(foreign_profile, &keys).unwrap();
        let checks = checked
            .rows()
            .into_iter()
            .map(|row| row.write(&public, &witness))
            .collect();
        assert!(matches!(
            checked.finish(checks, || Ok(admitted.tables().clone())),
            Err(BatchError::Shape)
        ));

        let mut foreign = BatchBuilder::new(foreign_profile);
        assert_eq!(
            foreign
                .rows()
                .remove(0)
                .write_prepared(&native, &record)
                .unwrap()
                .0,
            Err(BatchError::Shape)
        );
    }
}
