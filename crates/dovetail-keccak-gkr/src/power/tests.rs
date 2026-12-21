// Adapted from leanEthereum/leanVM at 5bd58de3; includes dd51f0f5.
// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use crate::primitives::test_rng::Rng;

#[test]
fn arithmetic_matches_the_standard_basis() {
    let mut rng = Rng::new(41);
    let field = PowerField::new(rng.ext()).unwrap();
    for width in [1, 2, 3, 16, 64] {
        for _ in 0..3 {
            let elements = |rng: &mut Rng| -> (Vec<F>, Vec<u64>) {
                let values = rng.ext_vec(width);
                let mut row = vec![0u64; FIELD_WORDS * width];
                for (j, &v) in values.iter().enumerate() {
                    set(&mut row, width, j, &field.encode(v));
                }
                (values, row)
            };
            let ((a0, ra0), (a1, ra1), (b0, rb0), (b1, rb1)) = (
                elements(&mut rng),
                elements(&mut rng),
                elements(&mut rng),
                elements(&mut rng),
            );
            assert_eq!(
                field.to_field(
                    &field.mul(&get(&ra0, width, 3 % width), &get(&rb0, width, 5 % width))
                ),
                a0[3 % width] * b0[5 % width]
            );

            let (zero, infinity) = PowerField::dot_pair([&ra0, &ra1], [&rb0, &rb1], width);
            assert_eq!(
                (zero, infinity),
                dot_pair_portable([&ra0, &ra1], [&rb0, &rb1], width)
            );
            assert!(zero.iter().chain(&infinity).any(|&x| x != 0));
            let expected = (0..width).fold(F::ZERO, |acc, j| acc + a0[j] * b0[j]);
            assert_eq!(field.to_field(&field.reduce(&zero)), expected);
            let expected =
                (0..width).fold(F::ZERO, |acc, j| acc + (a0[j] + a1[j]) * (b0[j] + b1[j]));
            assert_eq!(field.to_field(&field.reduce(&infinity)), expected);

            let challenge = rng.ext();
            let (mut fast, mut slow) = (
                vec![0u64; FIELD_WORDS * width],
                vec![0u64; FIELD_WORDS * width],
            );
            field.fold_row(&mut fast, &ra0, &ra1, &field.encode(challenge), width);
            field.fold_row_portable(&mut slow, &ra0, &ra1, &field.encode(challenge), width);
            assert!(slow.iter().any(|&x| x != 0));
            assert_eq!(fast, slow);
            for j in 0..width {
                assert_eq!(
                    field.to_field(&get(&fast, width, j)),
                    a0[j] + challenge * (a0[j] + a1[j])
                );
            }
            let wide: Vec<u64> = (0..(FIELD_WORDS + 1) * width)
                .map(|_| rng.next_u64())
                .collect();
            field.reduce_row(&mut fast, &wide, width);
            field.reduce_row_portable(&mut slow, &wide, width);
            assert!(slow.iter().any(|&x| x != 0));
            assert_eq!(fast, slow);
            for j in 0..width {
                assert_eq!(
                    get(&fast, width, j),
                    field.reduce(&[wide[j], wide[width + j], wide[2 * width + j], 0])
                );
            }
            field.mul_row(&mut fast, &ra0, &rb0, &rb1, width);
            field.mul_row_portable(&mut slow, &ra0, &rb0, &rb1, width);
            assert!(slow.iter().any(|&x| x != 0));
            assert_eq!(fast, slow);
            for j in 0..width {
                assert_eq!(field.to_field(&get(&fast, width, j)), a0[j] * b0[j] + b1[j]);
            }
        }
    }
}

#[test]
fn chi_lane_dots_and_reduce6_match_standard_basis() {
    let mut rng = Rng::new(47);
    let field = PowerField::new(rng.ext()).unwrap();
    let kappa_f = rng.ext();
    let kappa = field.encode(kappa_f);
    for width in [1, 2, 3, 16, 64] {
        let gen = |rng: &mut Rng| -> (Vec<F>, Vec<u64>, Vec<u64>) {
            let vals = rng.ext_vec(width);
            let (mut lo, mut hi) = (vec![0u64; width], vec![0u64; width]);
            for (j, &v) in vals.iter().enumerate() {
                let e = field.encode(v);
                lo[j] = e[0];
                hi[j] = e[1];
            }
            (vals, lo, hi)
        };
        let (wf, w0, w1) = gen(&mut rng);
        let (cf, c0, c1) = gen(&mut rng);
        let (a0f, a00, a01) = gen(&mut rng);
        let (a1f, a10, a11) = gen(&mut rng);
        let (b0f, b00, b01) = gen(&mut rng);
        let (b1f, b10, b11) = gen(&mut rng);

        for direct in [false, true] {
            let (mut z, mut i, mut e) = ([0u64; 6], [0u64; 6], [0u64; 6]);
            let (mut zp, mut ip, mut ep) = ([0u64; 6], [0u64; 6], [0u64; 6]);
            PowerField::chi_lane_dots(
                &mut z,
                &mut i,
                &mut e,
                (&w0, &w1),
                (&c0, &c1),
                (&a00, &a01),
                (&a10, &a11),
                (&b00, &b01),
                (&b10, &b11),
                &kappa,
                width,
                direct,
            );
            chi_lane_dots_portable(
                &mut zp,
                &mut ip,
                &mut ep,
                (&w0, &w1),
                (&c0, &c1),
                (&a00, &a01),
                (&a10, &a11),
                (&b00, &b01),
                (&b10, &b11),
                &kappa,
                width,
                direct,
            );
            assert_eq!((z, i, e), (zp, ip, ep), "width={width} direct={direct}");

            let exp_z = (0..width).fold(F::ZERO, |acc, j| {
                acc + (wf[j] * (a0f[j] + kappa_f) + cf[j]) * b0f[j]
            });
            let exp_i = (0..width).fold(F::ZERO, |acc, j| {
                acc + wf[j] * (a0f[j] + a1f[j]) * (b0f[j] + b1f[j])
            });
            let exp_e = if direct {
                (0..width).fold(F::ZERO, |acc, j| {
                    acc + (wf[j] * (a1f[j] + kappa_f) + cf[j]) * b1f[j]
                })
            } else {
                F::ZERO
            };
            assert_eq!(field.to_field(&field.reduce6(&z)), exp_z);
            assert_eq!(field.to_field(&field.reduce6(&i)), exp_i);
            assert_eq!(field.to_field(&field.reduce6(&e)), exp_e);
        }
    }
}
