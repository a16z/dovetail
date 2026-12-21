use super::{
    add_base_products, add_products, difference, head, Ext6, Lazy, Planes, BLOCK, DEGREE, PRODUCT,
};

/// The two inner sums of one pair of rows of a table `values` whose weight
/// is a product of a factor per row and the shared table `shared` over the
/// cells of a row: `sum_v shared_v f_(low,v)` and
/// `sum_v shared_v (f_(high,v) - f_(low,v))`, with `low` and `high` the
/// first cells of the two rows. 72 products of words a cell of a row.
#[must_use]
pub fn row_sums(shared: &Planes, values: &Planes, low: usize, high: usize) -> [Ext6; 2] {
    let row = shared.len;
    assert!(
        low + row <= values.len && high + row <= values.len,
        "rows of a table"
    );
    let (mut constant, mut step) = (Lazy::new(), Lazy::new());
    let mut steps = [[0_u32; BLOCK]; DEGREE];
    let mut at = 0;
    while at < row {
        let count = BLOCK.min(row - at);
        let weights = shared.range(at, at + count);
        let f0 = values.range(low + at, low + at + count);
        let f1 = values.range(high + at, high + at + count);
        let mut sums = [0_u64; PRODUCT];
        add_products(weights, f0, &mut sums);
        constant.absorb(&sums);
        for k in 0..DEGREE {
            difference(f1[k], f0[k], &mut steps[k]);
        }
        let mut sums = [0_u64; PRODUCT];
        add_products(weights, head(&steps, count), &mut sums);
        step.absorb(&sums);
        at += count;
    }
    [constant.finish(), step.finish()]
}

/// [`row_sums`] for values in the base field, residues below `q`: twelve
/// products of words a cell of a row.
#[must_use]
pub fn row_sums_base(shared: &Planes, values: &[u32], low: usize, high: usize) -> [Ext6; 2] {
    let row = shared.len;
    assert!(
        low + row <= values.len() && high + row <= values.len(),
        "rows of a table"
    );
    let (mut constant, mut step) = (Lazy::new(), Lazy::new());
    let mut steps = [0_u32; BLOCK];
    let mut at = 0;
    while at < row {
        let count = BLOCK.min(row - at);
        let weights = shared.range(at, at + count);
        let f0 = &values[low + at..low + at + count];
        let f1 = &values[high + at..high + at + count];
        let mut sums = [0_u64; PRODUCT];
        add_base_products(weights, f0, &mut sums);
        constant.absorb(&sums);
        difference(f1, f0, &mut steps);
        let mut sums = [0_u64; PRODUCT];
        add_base_products(weights, &steps[..count], &mut sums);
        step.absorb(&sums);
        at += count;
    }
    [constant.finish(), step.finish()]
}
