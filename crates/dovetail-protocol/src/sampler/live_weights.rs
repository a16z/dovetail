//! Stage 2 weights restricted to the first `n` destinations.
//! Coordinates start at the low bit. Each weight takes one pass and constant space.

use dovetail_proof::field::Ext2;
use jolt_field::{One, Zero};

// Use the inclusive bound so the full cube also fits in the point width.
fn last_live(width: usize, n: usize) -> usize {
    let last = n.checked_sub(1).expect("at least one live draw");
    assert!(last.bit_width() as usize <= width);
    last
}

/// Sum of products of the two equality bases at the same live destination.
#[must_use]
pub fn live_eq_weight(n: usize, r: &[Ext2], x: &[Ext2]) -> Ext2 {
    assert_eq!(r.len(), x.len());
    let one = Ext2::one();
    let mut last = last_live(x.len(), n);
    let (mut live, mut full) = (one, one);
    // Extend the live interval by one high bit at a time. If the bound bit
    // is one, all low bits are allowed in half zero. Their total product
    // weight is `full`, which need not be one.
    for (&a, &b) in r.iter().zip(x) {
        let zero = (one - a) * (one - b);
        let high = a * b;
        live = if last & 1 == 0 {
            zero * live
        } else {
            zero * full + high * live
        };
        full *= zero + high;
        last >>= 1;
    }
    live
}

/// Multilinear weight for a source strictly before a live destination.
#[must_use]
pub fn live_strict_prefix(n: usize, y: &[Ext2], c: &[Ext2]) -> Ext2 {
    assert_eq!(y.len(), c.len());
    let one = Ext2::one();
    let mut last = last_live(c.len(), n);
    let mut mass = one;
    let (mut live, mut full) = (Ext2::zero(), Ext2::zero());
    for (&source, &dest) in y.iter().zip(c) {
        let both_zero = (one - source) * (one - dest);
        let both_one = source * dest;
        let ordered = (one - source) * dest;
        // Equal high bits defer strict order to the low bits. With bound
        // bit one, destination half zero is full. In half one, a source
        // in half zero precedes every live low destination (mass).
        if last & 1 == 0 {
            live *= both_zero;
            mass *= one - dest;
        } else {
            live = both_zero * full + ordered * mass + both_one * live;
            mass = (one - dest) + dest * mass;
        }
        full = ordered + (both_zero + both_one) * full;
        last >>= 1;
    }
    live
}
