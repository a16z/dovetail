use super::{verify_hash_w1_matches_high_for, verify_usehint_cells};
use crate::params::{MlDsa44, MlDsa65, MlDsa87, ParamSet};

#[test]
fn replay_zero_draws_in_every_layout() {
    use dovetail_proof::field::Gf128;

    fn check<P: ParamSet>(cells: usize, hash_words: usize, tau: usize, accept_slice: usize) {
        // Every draw reads position zero. The first read sees zero and the
        // others displace +1 into the final tau - 1 challenge positions.
        let mut a = vec![0_i16; cells];
        let mut b = vec![0_i16; cells];
        a[..256].fill(1);
        a[0] = 2;
        a[257 - tau..256].fill(2);
        a[512..512 + tau].fill(1);
        b[64] = 1;
        b[65..64 + tau].fill(2);
        let hash = vec![Gf128::new(0, 0); hash_words];
        let packed = super::build_sampler_columns_for::<P>(&a, &b, &hash, 1).unwrap();
        let mut dst = [u64::MAX; 4];
        super::fill_sampler_slice_for::<P>(accept_slice, &mut dst, &packed);
        let accepted = (1_u64 << tau) - 1;
        // In a paired slice the upper half contains the read-plus column.
        let plus = if tau == 39 { accepted - 1 } else { 0 };
        assert_eq!(dst, [accepted, 0, plus, 0]);
    }
    check::<MlDsa44>(1024, 256, 39, 272);
    check::<MlDsa65>(2048, 512, 49, 362);
    check::<MlDsa87>(2048, 512, 60, 478);
}

#[test]
fn unpaired_column_clears_the_upper_half() {
    let mut packed = [0_u64; 46];
    packed[44..].copy_from_slice(&[1, 1 << 63]);
    let mut dst = [u64::MAX; 4];
    super::fill_sampler_slice_for::<MlDsa44>(280, &mut dst, &packed);
    assert_eq!(dst, [1, 1 << 63, 0, 0]);
}

#[test]
fn six_bit_high_crosses_a_word_boundary() {
    use dovetail_proof::field::Gf128;
    let zeros = [0_i8; 1024];
    let mut high = zeros;
    let mut hash = [Gf128::new(0, 0); 256];
    let mut words = [0_u64; 96];
    // Coefficient ten starts at bit 60. The high part 43 is 0b101011.
    high[10] = 43;
    hash[0] = Gf128::new(11 << 60, 2);
    super::fill_hash_slice_for::<MlDsa44>(&mut words[..4], 0, &hash);
    assert!(verify_hash_w1_matches_high_for::<MlDsa44>(&words, &high, 1).is_ok());
    assert!(verify_usehint_cells::<MlDsa44>(&zeros, &zeros, &zeros, &high).is_ok());
    high[10] = 44;
    assert!(verify_usehint_cells::<MlDsa44>(&zeros, &zeros, &zeros, &high).is_err());
    assert!(verify_hash_w1_matches_high_for::<MlDsa44>(&words, &high, 1).is_err());
}
