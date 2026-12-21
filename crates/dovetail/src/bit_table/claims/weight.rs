use super::{Ext2, LinearPoints, ParamSet, TableLayout, COEFF_BITS};
use dovetail_verifier::bit_test::{linear_weight_parts, LinearWeightParts};

/// Evaluate the verifier's batched linear weight `Lambda_{F1..F8}(r*)` at `binding_point`.
pub fn eval_linear_weight_at_point<P: ParamSet>(
    layout: &TableLayout<P>,
    log_records: usize,
    points: &LinearPoints,
    beta: &P::Linear<Ext2>,
    binding_point: &[Ext2],
) -> Result<Ext2, String> {
    let LinearWeightParts {
        subtotal,
        bridge,
        r_slice,
        r_t,
        r_i,
        ..
    } = linear_weight_parts(layout, log_records, points, beta, binding_point)?;
    let mut point_h = Vec::with_capacity(COEFF_BITS + log_records + layout.h_cube_slice_bits);
    point_h.extend_from_slice(&r_i);
    point_h.extend_from_slice(&r_t);
    point_h.extend_from_slice(&r_slice[..layout.h_cube_slice_bits]);
    let upper = &r_slice[layout.h_cube_slice_bits..];
    let f8_val = bridge
        .extension(&point_h, upper)
        .map_err(|e| format!("bridge extension error: {e}"))?;
    Ok(subtotal + beta.as_ref()[P::F8_INDEX] * f8_val)
}
