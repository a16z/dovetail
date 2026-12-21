use super::Ext6;

/// The table over the cube of `factors.len()` coordinates whose entry at an
/// index is the product, over the coordinates, of the first element of the
/// pair where the bit of the index is zero and of the second where it is
/// one. The first coordinate is the top bit of the index.
#[must_use]
pub fn product_table(factors: &[(Ext6, Ext6)]) -> Vec<Ext6> {
    let mut table = vec![Ext6::ONE];
    for &(zero, one) in factors {
        let mut next = Vec::with_capacity(2 * table.len());
        for &entry in &table {
            next.push(entry * zero);
            next.push(entry * one);
        }
        table = next;
    }
    table
}

/// The equality weights of a point: entry `i` is `eq(point, i)`, the first
/// coordinate on the top bit of `i`.
#[must_use]
pub fn equality_table(point: &[Ext6]) -> Vec<Ext6> {
    let factors: Vec<(Ext6, Ext6)> = point
        .iter()
        .map(|&coordinate| (Ext6::ONE - coordinate, coordinate))
        .collect();
    product_table(&factors)
}

/// The products `eq(left, i) eq(right, i)` over the cube of two points of
/// one length, the first coordinate on the top bit of `i`. Coordinates
/// beyond the shorter point are not read.
#[must_use]
pub fn joint_table(left: &[Ext6], right: &[Ext6]) -> Vec<Ext6> {
    let factors: Vec<(Ext6, Ext6)> = left
        .iter()
        .zip(right)
        .map(|(&x, &y)| ((Ext6::ONE - x) * (Ext6::ONE - y), x * y))
        .collect();
    product_table(&factors)
}
