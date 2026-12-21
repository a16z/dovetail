//! Test-only canonical fixture v1. No production witness or wire API.
use crate::relation::{key_public, sampler::default_cap, KeyPublic, RowPublic, P64};
use crate::witness::{check_row, row_from_prepared, ProverKey, RowWitness};
use dovetail_mldsa::{bounded::BoundedVerifyingKey, scheme, ParameterSet};
use std::sync::Arc;

pub const MAX_BYTES: usize = 4 * 1024 * 1024;
const MAGIC: &[u8; 8] = b"MLDSAFX\0";
pub const COLUMNS: [&str; 9] = ["z", "w_approx", "hints", "v", "r0", "r1", "e", "s", "u"];
pub const TABLES: [&str; 9] = ["z", "r0", "r1", "e", "s", "u", "v_lo", "v_hi", "hints"];
// Inclusive source bounds, part of the v1 schema, not supplied by the producer.
const BOUNDS: [(i64, i64); 9] = [
    (-130_993, 130_993),
    (0, 8_380_416),
    (0, 1),
    (-4_295_000_063, 4_295_000_063),
    (-95_232, 95_232),
    (0, 43),
    (0, 1),
    (0, 1),
    (-44, 44),
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fixture {
    pub pk: Vec<u8>,
    pub key: Arc<KeyPublic>,
    pub rows: Vec<(RowPublic, RowWitness)>,
    pub messages: Vec<Vec<u8>>,
    pub signatures: Vec<Vec<u8>>,
    pub row_bounds: Vec<[(i64, i64); 9]>,
    pub layout: [u64; 3],
    pub tables: Vec<Vec<i64>>,
    pub points: Vec<Vec<u64>>,
    // Point-major then canonical table order.
    pub claims: Vec<u64>,
}

fn columns(w: &RowWitness) -> Vec<Vec<i64>> {
    vec![
        flat(&w.z),
        flat(&w.w_approx),
        flat(&w.hints),
        w.v.iter().flatten().copied().collect(),
        flat(&w.r0),
        flat(&w.r1),
        flat(&w.e),
        flat(&w.s),
        flat(&w.u),
    ]
}
fn flat(v: &[[i32; 256]]) -> Vec<i64> {
    v.iter().flatten().map(|&x| i64::from(x)).collect()
}
fn polys(v: &[i64]) -> Vec<[i32; 256]> {
    v.as_chunks::<256>()
        .0
        .iter()
        .map(|p| std::array::from_fn(|i| p[i] as i32))
        .collect()
}
pub fn tables(rows: &[(RowPublic, RowWitness)]) -> Vec<Vec<i64>> {
    let mut result = vec![Vec::new(); 9];
    for (_, w) in rows {
        let c = columns(w);
        for (out, index) in result.iter_mut().zip([0, 4, 5, 6, 7, 8, 3, 3, 2]) {
            out.extend_from_slice(&c[index]);
        }
    }
    for v in &mut result[6] {
        *v = v.rem_euclid(32_768);
    }
    for v in &mut result[7] {
        *v = v.div_euclid(32_768);
    }
    result
}
fn add(a: u64, b: u64) -> u64 {
    ((u128::from(a) + u128::from(b)) % P64) as u64
}
fn mul(a: u64, b: u64) -> u64 {
    (u128::from(a) * u128::from(b) % P64) as u64
}
fn embed(x: i64) -> u64 {
    i128::from(x).rem_euclid(P64.cast_signed()) as u64
}
pub fn evaluate(table: &[i64], point: &[u64]) -> u64 {
    assert_eq!(table.len(), 1 << point.len());
    let mut v: Vec<_> = table.iter().copied().map(embed).collect();
    for &r in point {
        let one_minus = add(1, (P64 as u64) - r);
        v = v
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| add(mul(p[0], one_minus), mul(p[1], r)))
            .collect();
    }
    v[0]
}
impl Fixture {
    pub fn native() -> Self {
        let set = ParameterSet::MlDsa44;
        let (pk, sk) = scheme::keygen_internal(set, &[41; 32]);
        let native = BoundedVerifyingKey::new(set, &pk).unwrap();
        let key = Arc::new(key_public(native.verifying_key()));
        let prover = ProverKey::new(Arc::clone(&key));
        let mut rows = Vec::new();
        let mut messages = Vec::new();
        let mut signatures = Vec::new();
        for i in 0..4 {
            let message = format!("aerie/mldsa-lane/s0/row/{i}").into_bytes();
            let signature = scheme::sign(set, &sk, &message, b"", &[i; 32]).unwrap();
            let record = native.prepare(&message, &signature).unwrap();
            let row = row_from_prepared(&prover, &record).unwrap();
            check_row(&prover, &row.0, &row.1, 7).unwrap();
            rows.push(row);
            messages.push(message);
            signatures.push(signature);
        }
        let tables = tables(&rows);
        let n = tables[0].len().ilog2() as usize;
        // Explicit tape: cube endpoints, mixed cube, singular eq(2,1/3),
        // and reproducible non-Boolean coordinates (test data only).
        let inv3 = ((P64 + 1) / 3) as u64;
        let mut state = 0x53_30_44_u64;
        let random = (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state % (P64 as u64 - 2) + 2
            })
            .collect();
        let points = vec![
            vec![0; n],
            vec![1; n],
            (0..n).map(|i| (i % 2) as u64).collect(),
            vec![inv3; n],
            random,
        ];
        let claims = points
            .iter()
            .flat_map(|p| tables.iter().map(move |t| evaluate(t, p)))
            .collect();
        Self {
            row_bounds: vec![BOUNDS; rows.len()],
            layout: [8, 2, u64::from(rows.len().ilog2())],
            pk,
            key,
            rows,
            messages,
            signatures,
            tables,
            points,
            claims,
        }
    }
    pub fn encode(&self) -> Vec<u8> {
        let mut b = MAGIC.to_vec();
        put(&mut b, 1);
        put(&mut b, 0);
        put(&mut b, 44);
        put(&mut b, u64::from(default_cap(ParameterSet::MlDsa44)));
        put(&mut b, self.rows.len() as u64);
        bytes(&mut b, &self.pk);
        // Public coefficient tables are recorded explicitly as well as the key.
        for a in self.key.a() {
            values(&mut b, &flat(a));
        }
        values(&mut b, &flat(self.key.t1_shifted()));
        for (i, (p, w)) in self.rows.iter().enumerate() {
            bytes(&mut b, &self.messages[i]);
            bytes(&mut b, &self.signatures[i]);
            values(&mut b, &p.c.map(i64::from));
            values(&mut b, &flat(&p.w1_prime));
            for (v, (lo, hi)) in columns(w).iter().zip(self.row_bounds[i]) {
                put(&mut b, lo as u64);
                put(&mut b, hi as u64);
                values(&mut b, v);
            }
        }
        // Layout: coefficient bits first, then module bits, then row bits; no padding for 44.
        for word in self.layout {
            put(&mut b, word);
        }
        for t in &self.tables {
            values(&mut b, t);
        }
        put(&mut b, self.points.len() as u64);
        for p in &self.points {
            put(&mut b, p.len() as u64);
            for &x in p {
                put(&mut b, x);
            }
        }
        put(&mut b, self.claims.len() as u64);
        for &x in &self.claims {
            put(&mut b, x);
        }
        let len = b.len() as u64;
        b[16..24].copy_from_slice(&len.to_le_bytes());
        b
    }
    pub fn decode(b: &[u8]) -> Result<Self, &'static str> {
        if b.len() > MAX_BYTES || b.len() < 48 {
            return Err("size");
        }
        let mut r = Reader(b);
        if r.take(8)? != MAGIC || r.word()? != 1 {
            return Err("version");
        }
        if r.word()? != b.len() as u64 {
            return Err("length");
        }
        if r.word()? != 44 || r.word()? != u64::from(default_cap(ParameterSet::MlDsa44)) {
            return Err("parameter/descriptor");
        }
        let n = usize::try_from(r.word()?).map_err(|_| "rows")?;
        if !(1..=16).contains(&n) || !n.is_power_of_two() {
            return Err("rows");
        }
        let pk = r.bytes(1312, 1312)?;
        let native = BoundedVerifyingKey::new(ParameterSet::MlDsa44, &pk).map_err(|_| "key")?;
        let key = Arc::new(key_public(native.verifying_key()));
        for a in key.a() {
            if r.values(1024, -4_190_208, 4_190_208)? != flat(a) {
                return Err("matrix");
            }
        }
        if r.values(1024, 0, 8_380_416)? != flat(key.t1_shifted()) {
            return Err("t1");
        }
        let prover = ProverKey::new(Arc::clone(&key));
        let mut rows = Vec::new();
        let mut messages = Vec::new();
        let mut signatures = Vec::new();
        for _ in 0..n {
            messages.push(r.bytes(0, 4096)?);
            signatures.push(r.bytes(2420, 2420)?);
            let public = r.public(&key)?;
            let witness = r.witness()?;
            check_row(&prover, &public, &witness, 7).map_err(|_| "witness")?;
            let record = native
                .prepare(messages.last().unwrap(), signatures.last().unwrap())
                .map_err(|_| "signature")?;
            let native_row = row_from_prepared(&prover, &record).map_err(|_| "native row")?;
            if native_row != (public.clone(), witness.clone()) {
                return Err("native witness");
            }
            rows.push((public, witness));
        }
        let layout = [r.word()?, r.word()?, r.word()?];
        if layout != [8, 2, u64::from(n.ilog2())] {
            return Err("layout");
        }
        let expected = tables(&rows);
        let mut tables = Vec::new();
        for t in expected {
            let got = r.values(n * 1024, -4_295_000_063, 4_295_000_063)?;
            if got != t {
                return Err("table");
            }
            tables.push(got);
        }
        let count = r.word()?;
        if !(1..=16).contains(&count) {
            return Err("points");
        }
        let dimension = (n * 1024).ilog2() as usize;
        let mut points = Vec::new();
        for _ in 0..count {
            points.push(r.point(dimension)?);
        }
        if r.word()? != count * 9 {
            return Err("claims");
        }
        let mut claims = Vec::new();
        for p in &points {
            for t in &tables {
                let v = r.field()?;
                if v != evaluate(t, p) {
                    return Err("evaluation");
                }
                claims.push(v);
            }
        }
        if !r.0.is_empty() {
            return Err("trailing");
        }
        Ok(Self {
            row_bounds: vec![BOUNDS; n],
            layout,
            pk,
            key,
            rows,
            messages,
            signatures,
            tables,
            points,
            claims,
        })
    }
}
fn put(b: &mut Vec<u8>, x: u64) {
    b.extend_from_slice(&x.to_le_bytes());
}
fn bytes(b: &mut Vec<u8>, v: &[u8]) {
    put(b, v.len() as u64);
    b.extend_from_slice(v);
}
fn values(b: &mut Vec<u8>, v: &[i64]) {
    put(b, v.len() as u64);
    for &x in v {
        put(b, x as u64);
    }
}
struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn public(&mut self, key: &Arc<KeyPublic>) -> Result<RowPublic, &'static str> {
        let c = self.values(256, -1, 1)?;
        let w1 = self.values(1024, 0, 43)?;
        let public = RowPublic {
            key: Arc::clone(key),
            c: std::array::from_fn(|i| c[i] as i32),
            w1_prime: polys(&w1),
        };
        public.validate().map_err(|_| "public")?;
        Ok(public)
    }
    fn witness(&mut self) -> Result<RowWitness, &'static str> {
        let mut cols = Vec::new();
        for (lo, hi) in BOUNDS {
            if self.word()?.cast_signed() != lo || self.word()?.cast_signed() != hi {
                return Err("bound");
            }
            cols.push(self.values(1024, lo, hi)?);
        }
        Ok(RowWitness {
            z: polys(&cols[0]),
            w_approx: polys(&cols[1]),
            hints: polys(&cols[2]),
            v: cols[3]
                .as_chunks::<256>()
                .0
                .iter()
                .map(|p| std::array::from_fn(|i| p[i]))
                .collect(),
            r0: polys(&cols[4]),
            r1: polys(&cols[5]),
            e: polys(&cols[6]),
            s: polys(&cols[7]),
            u: polys(&cols[8]),
        })
    }
    fn point(&mut self, dimension: usize) -> Result<Vec<u64>, &'static str> {
        if self.word()? != dimension as u64 {
            return Err("dimension");
        }
        (0..dimension).map(|_| self.field()).collect()
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], &'static str> {
        if n > self.0.len() {
            return Err("truncated");
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    fn word(&mut self) -> Result<u64, &'static str> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn field(&mut self) -> Result<u64, &'static str> {
        let x = self.word()?;
        if u128::from(x) >= P64 {
            return Err("field");
        }
        Ok(x)
    }
    fn bytes(&mut self, min: usize, max: usize) -> Result<Vec<u8>, &'static str> {
        let n = self.word()?;
        if n < min as u64 || n > max as u64 {
            return Err("bytes");
        }
        Ok(self.take(n as usize)?.to_vec())
    }
    fn values(&mut self, n: usize, lo: i64, hi: i64) -> Result<Vec<i64>, &'static str> {
        if self.word()? != n as u64 {
            return Err("values length");
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let x = self.word()?.cast_signed();
            if !(lo..=hi).contains(&x) {
                return Err("value");
            }
            out.push(x);
        }
        Ok(out)
    }
}
