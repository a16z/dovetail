use super::{early_key_buffer, packed_key_bytes, packing_destinations};

#[test]
fn large_key_batches_defer_packing() {
    let stride = packed_key_bytes(dovetail_mldsa::ParameterSet::MlDsa87);
    assert!(early_key_buffer(32768, stride).is_none());
    assert_eq!(early_key_buffer(2, stride).unwrap().len(), 2 * stride);
}

#[test]
fn only_first_records_receive_packing_slots() {
    let mut packed = [0; 6];
    let slots = packing_destinations(&[0, 0, 1, 0, 2, 1], &mut packed, 2);
    assert_eq!(slots.len(), 6);
    for (slot, tag) in slots
        .into_iter()
        .zip([Some(1), None, Some(2), None, Some(3), None])
    {
        assert_eq!(slot.is_some(), tag.is_some());
        if let (Some(dst), Some(value)) = (slot, tag) {
            dst.fill(value);
        }
    }
    assert_eq!(packed, [1, 1, 2, 2, 3, 3]);
}
