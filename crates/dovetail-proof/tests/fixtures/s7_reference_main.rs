// Deterministic harness for the byte-identical extracted reference kernels.
// This file supplies inputs, batching and framing; closure arithmetic above it
// is extracted verbatim by s7_export_research.py, with hashes in the receipt.
use std::io::Write;

fn ext(a: u64, b: u64) -> E { E::new(F::from_u64(a), F::from_u64(b)) }
fn push_u64(out: &mut Vec<u8>, value: usize) { out.extend((value as u64).to_le_bytes()); }
fn push_fp(out: &mut Vec<u8>, value: F) { out.extend(value.to_canonical_u64().to_le_bytes()); }
fn push_ext(out: &mut Vec<u8>, value: E) { push_fp(out,value.c0()); push_fp(out,value.c1()); }
fn coefficient_eval(c: &[E], r: E) -> E { c.iter().rev().fold(E::zero(), |a,&v| a*r+v) }

fn main() {
    let dimensions = [1usize, 3, 2];
    let slots = [3usize, 2, 2];
    let tables: Vec<Vec<Vec<F>>> = dimensions.iter().zip(slots).enumerate().map(|(g,(&nv,n))| {
        (0..n).map(|s| (0..1<<nv).map(|i| {
            // Structural zero tails exercise the reference live-prefix kernel.
            if (g == 1 && s == 1 && i > 4) || (g == 2 && s == 1) { F::zero() }
            else { F::from_u64(101*(g as u64+1)+17*s as u64+3*i as u64+(i*i) as u64) }
        }).collect()).collect()
    }).collect();
    let point = vec![ext(2,3),ext(5,7),ext(11,13)];
    let specifications = [
        vec![(0,vec![E::zero()],0), (1,vec![E::zero()],0), (0,vec![ext(3,5)],1)],
        vec![(0,point.clone(),0), (1,point.clone(),2), (0,vec![E::one(),E::zero(),ext(7,11)],1)],
        vec![(0,vec![ext(13,17),E::one()],2)],
    ];
    let gammas = vec![vec![ext(2,3),E::zero(),ext(5,7)],vec![ext(11,13),ext(17,19),ext(23,29)],vec![ext(31,37)]];
    let betas = [ext(41,43),ext(47,53),ext(59,61)];
    let challenges = [E::one(),E::zero(),ext(7,11)];
    let groups: Vec<_> = specifications.iter().enumerate().map(|(g,claims)| FusedGroupClaims {
        tag: (g+1) as u64,
        oracle_count: slots[g],
        claims: claims.iter().map(|(s,p,m)| {
            let value = lane::values(&tables[g][*s],p,*m);
            let weights = fused_tensor_weights(p,*m);
            assert_eq!(value,tables[g][*s].iter().zip(weights).map(|(&v,w)| E::lift_base(v)*w).sum());
            FusedClaim { oracle:*s, point:p.clone(), monomial_prefix:*m, value }
        }).collect(),
    }).collect();
    let borrowed: Vec<Vec<&[F]>> = tables.iter().map(|g|g.iter().map(Vec::as_slice).collect()).collect();
    let mut provers: Vec<_> = groups.iter().enumerate().map(|(g,group)| {
        FusedGroupProver::<F,E>::new(g,group,&borrowed[g],&gammas[g],3).unwrap()
    }).collect();
    let mut claims: Vec<E> = provers.iter().map(SumcheckInstanceProver::input_claim).collect();
    let initial: E = claims.iter().zip(betas).map(|(&v,b)|v*b).sum();
    // The independent historical lane kernel keeps one scaled table per claim.
    let mut historical_tables: Vec<Vec<Vec<E>>> = groups.iter().enumerate().map(|(g,group)| {
        group.claims.iter().zip(&gammas[g]).map(|(c,&gamma)| tables[g][c.oracle].iter().map(|&v| E::lift_base(v)*gamma).collect()).collect()
    }).collect();
    let mut historical_weights: Vec<Vec<TensorWeights<E>>> = groups.iter().map(|group| group.claims.iter().map(|c| TensorWeights::build(&c.point,c.monomial_prefix)).collect()).collect();
    let mut embedded_rounds = Vec::new();
    let mut fused_rounds = Vec::new();
    for (round,&challenge) in challenges.iter().enumerate() {
        let mut fused = [E::zero();3];
        let mut group_rounds = Vec::new();
        for g in 0..groups.len() {
            let poly = provers[g].compute_round_univariate(round,claims[g]);
            let coefficients: [E;3] = std::array::from_fn(|i| poly.coeffs.get(i).copied().unwrap_or(E::zero()));
            assert_eq!(coefficients[0]+coefficient_eval(&coefficients,E::one()),claims[g]);
            if round < dimensions[g] {
                let grid = lane::grid(&historical_tables[g],&historical_weights[g]);
                for (x,value) in grid.into_iter().enumerate() {
                    assert_eq!(mul_pow_2(value,3-dimensions[g]),coefficient_eval(&coefficients,E::from_u64(x as u64)));
                }
                for t in &mut historical_tables[g] { fold_in_place(t,challenge); }
                for w in &mut historical_weights[g] { w.fold(challenge); }
            }
            for i in 0..3 { fused[i] += betas[g]*coefficients[i]; }
            claims[g] = coefficient_eval(&coefficients,challenge);
            provers[g].ingest_challenge(round,challenge);
            group_rounds.push(coefficients);
        }
        embedded_rounds.push(group_rounds);
        fused_rounds.push(fused);
    }
    let terminals: Vec<Vec<E>> = provers.iter().map(|p| {
        assert!(p.terminal_claims_are_consistent()); p.terminal_openings().unwrap()
    }).collect();
    for g in 0..groups.len() {
        for (s,&value) in terminals[g].iter().enumerate() {
            assert_eq!(value,lane::values(&tables[g][s],&challenges[..dimensions[g]],0));
        }
    }
    let mut out = b"AERIES7\0".to_vec();
    push_u64(&mut out,1); push_u64(&mut out,0); push_u64(&mut out,groups.len());
    for g in 0..groups.len() {
        push_u64(&mut out,groups[g].tag as usize);
        push_u64(&mut out,dimensions[g]); push_u64(&mut out,slots[g]);
        for table in &tables[g] { for &v in table { push_fp(&mut out,v); } }
        push_u64(&mut out,groups[g].claims.len());
        for (c,&gamma) in groups[g].claims.iter().zip(&gammas[g]) {
            push_u64(&mut out,c.oracle); push_u64(&mut out,c.monomial_prefix);
            for &p in &c.point { push_ext(&mut out,p); }
            push_ext(&mut out,c.value); push_ext(&mut out,gamma);
        }
        push_ext(&mut out,betas[g]);
        for &v in &terminals[g] { push_ext(&mut out,v); }
    }
    push_u64(&mut out,3); push_ext(&mut out,initial);
    for round in 0..3 {
        push_ext(&mut out,challenges[round]);
        for coefficients in &embedded_rounds[round] { for &v in coefficients { push_ext(&mut out,v); } }
        for &v in &fused_rounds[round] { push_ext(&mut out,v); }
    }
    let length = out.len() as u64; out[16..24].copy_from_slice(&length.to_le_bytes());
    std::fs::File::create(std::env::args().nth(1).unwrap()).unwrap().write_all(&out).unwrap();
}
