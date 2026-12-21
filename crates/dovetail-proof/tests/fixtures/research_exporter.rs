use jolt_field::{Ext2, Field, Prime64Offset59 as F, Ring};
use std::io::Write;
type E = Ext2<F>;
const P: u64 = u64::MAX - 58;
const INPUTS: [[u64; 4]; 8] = [
    [0, 0, 0, 0], [1, 0, 0, 1], [P - 1, 0, 1, 0],
    [P - 1, P - 2, P - 3, P - 4], [59, 2, P / 2, 7],
    [0x0123456789abcdef, 0xfedcba9876543210, 0xdeadbeef01234567, 0x1234567890abcdef],
    [2, 1, 3, 1], [P - 2, 1, P - 7, 3],
];
fn push_fp(out: &mut Vec<u8>, value: F) { out.extend(value.to_canonical_u64().to_le_bytes()); }
fn push_ext(out: &mut Vec<u8>, value: E) { push_fp(out, value.c0()); push_fp(out, value.c1()); }
fn main() {
    let mut frame = b"MLDSAFA\0".to_vec();
    frame.extend(1_u64.to_le_bytes()); frame.extend(0_u64.to_le_bytes());
    frame.extend((INPUTS.len() as u64).to_le_bytes());
    for [a, b, c, d] in INPUTS {
        for limb in [a,b,c,d] { frame.extend(limb.to_le_bytes()); }
        let (a,b,c,d) = (F::from_u64(a),F::from_u64(b),F::from_u64(c),F::from_u64(d));
        for value in [a+c,a-c,a*c,a.inverse().unwrap_or(F::from_u64(0))] { push_fp(&mut frame,value); }
        let (x,y) = (E::new(a,b),E::new(c,d));
        let r = E::new(F::from_u64(2), F::from_u64(7));
        for value in [x+y,x-y,x*y,x.inverse().unwrap_or(E::from_u64(0)),x+r*(y-x)] { push_ext(&mut frame,value); }
    }
    let length = frame.len() as u64; frame[16..24].copy_from_slice(&length.to_le_bytes());
    std::fs::File::create(std::env::args().nth(1).unwrap()).unwrap().write_all(&frame).unwrap();
}
