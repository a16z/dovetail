use super::{
    equality_table, lagrange_grid, monomial_slots, project_slots, tagged_keys, Ext6, ParamSet,
    RectangularBatch, DEGREE, Q, RING_DEGREE,
};

pub(super) fn check_dead_backing<P: ParamSet, const K: usize, const CELLS: usize>() {
    let mut batch = RectangularBatch::new::<P>();
    let packed = tagged_keys::<P>();
    let top = Ext6::ONE;
    let tail = Ext6::ZERO;
    let clean = batch.run::<P, K, CELLS>(top, tail, &packed);
    let p = P::SET.params();
    let cells = clean.diagnostics.coefficients.len();
    assert_eq!(cells, 2048);
    let columns = p.l() * RING_DEGREE;
    let rows = p.k() * RING_DEGREE;
    let (zh, ch, _) = &clean.diagnostics.transformed;
    let slots = monomial_slots();
    for (rec, z) in zh.chunks_exact(cells).enumerate() {
        let word = u32::try_from((rec + 1) * p.l()).expect("response tag at most 56");
        let last = Ext6::from_base(slots[255]).mul_base(word);
        assert_eq!(z[columns - 1], last.words()[0]);
        assert!(z[columns..].iter().all(|&v| v == 0));
    }
    assert_eq!(ch.len(), batch.owners.len() * RING_DEGREE);
    for (rec, block) in ch.as_chunks::<RING_DEGREE>().0.iter().enumerate() {
        for (&actual, &word) in block.iter().zip(&slots) {
            let expected = if rec % 2 == 0 { Q - word } else { word };
            assert_eq!(actual, expected);
        }
    }
    assert_ne!(clean.diagnostics.coefficients[rows - 1], [0; DEGREE]);
    assert!(clean.diagnostics.coefficients[rows..]
        .iter()
        .all(|v| *v == [0; DEGREE]));
    let ends = [columns, rows, 256, columns, rows, 256];
    for (table, end) in clean.diagnostics.tables.iter().zip(ends) {
        assert_eq!(table.len(), if end == 256 { RING_DEGREE } else { cells });
        assert!(table[end..].iter().all(|&v| v == Ext6::ZERO));
    }
    for z in batch.response.chunks_exact_mut(cells) {
        z[columns..].fill(73);
    }
    assert_eq!(batch.run::<P, K, CELLS>(top, tail, &packed), clean);
    for z in batch.response.chunks_exact_mut(cells) {
        z[columns..].fill(0);
    }
    let original = batch.low.clone();
    for row in batch.low.chunks_exact_mut(cells) {
        row[rows..].fill(79);
    }
    for row in batch.parts.chunks_exact_mut(cells) {
        row[rows..].fill(7);
    }
    // Eight rows fill the 87 record. Still poison the backing beyond the batch.
    batch.low.extend([79; RING_DEGREE]);
    batch.parts.extend([7; RING_DEGREE]);
    assert_eq!(batch.run::<P, K, CELLS>(top, tail, &packed), clean);
    batch.low = original;
    batch.parts.truncate(batch.low.len());
    batch.parts.fill(0);
    batch.challenge[batch.owners.len() * RING_DEGREE..].fill(83);
    assert_eq!(batch.run::<P, K, CELLS>(top, tail, &packed), clean);
}

pub(super) fn check_first_reduction<P: ParamSet, const K: usize, const CELLS: usize>() {
    use dovetail_mldsa_arith::quotient_bridge::{
        centred, clear_quotients, combined, factor_lifts, split, ColumnWeights,
    };

    let batch = RectangularBatch::new::<P>();
    let tail = Ext6::reduced([2, 3, 4, 5, 6, 7]);
    let built = batch.run::<P, K, CELLS>(Ext6::ONE, tail, &tagged_keys::<P>());
    let low = equality_table(&batch.low_point);
    let cells = low.len();
    let p = P::SET.params();
    let weights = ColumnWeights::for_params(p, &low, batch.pair);
    for coord in 0..DEGREE {
        let sampled: Vec<_> = weights.sampled_padded(coord).collect();
        assert_eq!(sampled.len(), cells);
        assert_eq!(&sampled[..RING_DEGREE], weights.sampled(coord));
        assert!(sampled[RING_DEGREE..].iter().all(|&w| w == 0));
    }
    let slots = monomial_slots();
    let projections: Vec<_> = low
        .as_chunks::<RING_DEGREE>()
        .0
        .iter()
        .map(|b| project_slots(b, &slots))
        .collect();
    let mut sums = [0_i128; DEGREE];
    for rec in 0..batch.owners.len() {
        let z = &batch.response[rec * cells..][..cells];
        let mut lifted = vec![0; cells];
        let c = &batch.challenge[rec * RING_DEGREE..][..RING_DEGREE];
        let sampled: Vec<_> = c.iter().copied().map(i32::from).collect();
        let mut expected = [0_i64; DEGREE];
        let mut add = |element: Ext6, value: i32| {
            for (sum, word) in expected.iter_mut().zip(element.words()) {
                *sum += i64::from(centred(word)) * i64::from(value);
            }
        };
        let polys = z.as_chunks::<RING_DEGREE>().0.iter();
        for (&block, poly) in projections.iter().take(p.l()).zip(polys) {
            add(block, poly[255]);
        }
        for (a, &block) in projections.iter().take(p.k()).enumerate() {
            let end = (a + 1) * RING_DEGREE - 1;
            lifted[end] = -i32::try_from((rec + 2) * (a + 1)).expect("lifted tag at most 72");
            add(batch.pair[0] * block, lifted[end]);
        }
        add(batch.pair[1] * projections[0], sampled[255]);
        let actual = weights.record_integers(z, &lifted, &sampled);
        assert_eq!(actual, expected);
        let residues = core::array::from_fn(|t| {
            let (r, quotient) = split(actual[t]);
            let modulus = i64::from(Q);
            let half = modulus / 2;
            let residue = (expected[t] + half).rem_euclid(modulus) - half;
            assert_eq!(i64::from(r), residue);
            assert_eq!(quotient, (expected[t] - residue) / modulus);
            r
        });
        let factor = match rec {
            1 => Ext6::ONE - tail,
            5 => tail,
            _ => Ext6::ZERO,
        };
        let addends = combined(&factor_lifts(factor), &residues);
        for (sum, addend) in sums.iter_mut().zip(addends) {
            *sum += i128::from(addend);
        }
    }
    let [z, y, c] = built.terminal;
    assert_ne!(c, Ext6::ZERO);
    assert_eq!(built.target, z + batch.pair[0] * y + batch.pair[1] * c);
    let quotients = clear_quotients(&sums, built.target).expect("six exact divisions");
    for ((sum, word), quotient) in sums.into_iter().zip(built.target.words()).zip(quotients) {
        assert_eq!(sum, i128::from(word) + i128::from(Q) * i128::from(quotient));
    }
}

fn enumerated_key<P: ParamSet>(batch: &RectangularBatch, owner: usize) -> (Vec<Ext6>, Vec<Ext6>) {
    let p = P::SET.params();
    let mut response = vec![Ext6::ZERO; P::CELLS_PER_RECORD];
    let mut sampled = vec![Ext6::ZERO; RING_DEGREE];
    let base = owner * (p.k() * p.l() + p.k());
    let mut ordinal = u32::try_from(base).expect("key base at most 128");
    for row in batch.lambda.as_chunks::<RING_DEGREE>().0 {
        for column in response
            .as_chunks_mut::<RING_DEGREE>()
            .0
            .iter_mut()
            .take(p.l())
        {
            ordinal += 1;
            for (value, &lambda) in column.iter_mut().zip(row) {
                *value = *value + lambda.mul_base(ordinal);
            }
        }
    }
    for row in batch.lambda.as_chunks::<RING_DEGREE>().0 {
        ordinal += 1;
        for (value, &lambda) in sampled.iter_mut().zip(row) {
            *value = *value - lambda.mul_base(ordinal);
        }
    }
    (response, sampled)
}

pub(super) fn check_compact_enumeration<P: ParamSet, const K: usize, const CELLS: usize>() {
    let batch = RectangularBatch::new::<P>();
    let built = batch.run::<P, K, CELLS>(Ext6::ONE, Ext6::ZERO, &tagged_keys::<P>());
    let keys: Vec<_> = (0..3)
        .map(|owner| enumerated_key::<P>(&batch, owner))
        .collect();
    let rho = Ext6::from_base(3);
    let scales = [Ext6::ONE - rho, rho];
    let (wz, wc) = &keys[batch.owners[1]];
    for (&actual, &word) in built.diagnostics.tables[0].iter().zip(wz) {
        assert_eq!(actual, scales[0] * word);
    }
    for (&actual, &word) in built.diagnostics.tables[2].iter().zip(wc) {
        assert_eq!(actual, scales[0] * word);
    }

    let (response, challenge, lifted) = &built.diagnostics.transformed;
    let cells = P::CELLS_PER_RECORD;
    for (point, &actual) in built.diagnostics.off_grid.iter().enumerate() {
        let grid = u32::try_from(4 + point).expect("off-grid point at most six");
        let lag = lagrange_grid(Ext6::from_base(grid));
        let mut expected = Ext6::ZERO;
        for (q, &scale) in scales.iter().enumerate() {
            for (i, &li) in lag.iter().enumerate() {
                let rec = q * lag.len() + i;
                let (matrix, vector) = &keys[batch.owners[rec]];
                let mut dot = -lifted[rec];
                for (j, &lj) in lag.iter().enumerate() {
                    let src = q * lag.len() + j;
                    let az = project_slots(matrix, &response[src * cells..][..cells]);
                    let poly = &challenge[src * RING_DEGREE..][..RING_DEGREE];
                    let tc = project_slots(vector, poly);
                    dot = dot + lj * (az + tc);
                }
                expected = expected + scale * li * dot;
            }
        }
        assert_eq!(actual, expected);
    }
    let [wz, wy, wc] = built.diagnostics.factors;
    let [z, y, c] = built.terminal;
    assert_eq!(built.last_claim, wz * z + wy * y + wc * c);
}
