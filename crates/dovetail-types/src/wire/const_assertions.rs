use super::ParameterSet;

// The tag of the session statement is the parameter-set byte of the shared
// 28-byte header, for every set.
#[cfg(test)]
const _: () = {
    let mut i = 0;
    while i < ParameterSet::ALL.len() {
        assert!(
            crate::binding::parameter_set_tag(ParameterSet::ALL[i])
                == crate::codec::parameter_set_byte(ParameterSet::ALL[i])
        );
        i += 1;
    }
};

// The slice counts that the opening profile is planned for are those of the
// legacy bit-table layout.
#[cfg(test)]
const _: () = {
    use crate::bit_table::layout::{
        CUBE_SLICES_ROUNDS_12, LAYOUT_ROUNDS_12, LIVE_SLICES_ROUNDS_12, V_SLICES,
    };
    use dovetail_commitment::mldsa::mldsa44::protocol::{
        CUBE_SLICES, G_LIVE_SLICES, V_LIVE_SLICES, V_SLICE,
    };
    assert!(G_LIVE_SLICES == LAYOUT_ROUNDS_12.v_slice);
    assert!(V_SLICE == LAYOUT_ROUNDS_12.v_slice);
    assert!(V_LIVE_SLICES == V_SLICES);
    assert!(G_LIVE_SLICES + V_LIVE_SLICES == LIVE_SLICES_ROUNDS_12);
    assert!(CUBE_SLICES == CUBE_SLICES_ROUNDS_12);
    assert!(CUBE_SLICES == LAYOUT_ROUNDS_12.cube_slices);
};
