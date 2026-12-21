//! Compact independent research closure vectors, exported by executed Rust kernels.
#![forbid(unsafe_code)]

use dovetail_proof::field::{decode_ext2, decode_fp, Ext2, Fp};
use jolt_field::{ExtField, One, Zero};

const FRAME: &[u8] = include_bytes!("fixtures/s7-closure.fixture");
const VARIABLES: [usize; 3] = [1, 3, 2];
const SLOTS: [usize; 3] = [3, 2, 2];
const CLAIMS: [usize; 3] = [3, 3, 1];

#[derive(Debug, PartialEq)]
struct Claim {
    slot: usize,
    prefix: usize,
    point: Vec<Ext2>,
    value: Ext2,
    gamma: Ext2,
}
#[derive(Debug, PartialEq)]
struct Group {
    tag: u32,
    variables: usize,
    tables: Vec<Vec<Fp>>,
    claims: Vec<Claim>,
    beta: Ext2,
    terminals: Vec<Ext2>,
}
#[derive(Debug, PartialEq)]
struct Round {
    challenge: Ext2,
    groups: Vec<[Ext2; 3]>,
    fused: [Ext2; 3],
}
#[derive(Debug, PartialEq)]
struct Fixture {
    groups: Vec<Group>,
    initial: Ext2,
    rounds: Vec<Round>,
}

struct Decoder<'a> {
    remaining: &'a [u8],
}
impl Decoder<'_> {
    fn take(&mut self, length: usize) -> Result<&[u8], &'static str> {
        let (head, tail) = self.remaining.split_at_checked(length).ok_or("truncated")?;
        self.remaining = tail;
        Ok(head)
    }
    fn integer(&mut self) -> Result<usize, &'static str> {
        usize::try_from(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
            .map_err(|_| "integer")
    }
    fn count(&mut self, expected: usize) -> Result<(), &'static str> {
        if self.integer()? != expected {
            return Err("count");
        }
        Ok(())
    }
    fn base(&mut self) -> Result<Fp, &'static str> {
        decode_fp(self.take(8)?).map_err(|_| "canonical")
    }
    fn extension(&mut self) -> Result<Ext2, &'static str> {
        decode_ext2(self.take(16)?).map_err(|_| "canonical")
    }
    fn coefficients(&mut self) -> Result<[Ext2; 3], &'static str> {
        Ok([self.extension()?, self.extension()?, self.extension()?])
    }
}

fn decode(frame: &[u8]) -> Result<Fixture, &'static str> {
    // The fixture has a fixed, compact shape. No file count can allocate an
    // attacker-selected length; all counts are checked before allocation.
    if frame.len() != FRAME.len() {
        return Err("length");
    }
    let mut d = Decoder { remaining: frame };
    if d.take(8)? != b"AERIES7\0" {
        return Err("magic");
    }
    d.count(1)?;
    d.count(frame.len())?;
    d.count(3)?;
    let mut groups = Vec::new();
    for g in 0..3 {
        d.count(g + 1)?;
        d.count(VARIABLES[g])?;
        d.count(SLOTS[g])?;
        let tables = (0..SLOTS[g])
            .map(|_| (0..1 << VARIABLES[g]).map(|_| d.base()).collect())
            .collect::<Result<Vec<Vec<_>>, _>>()?;
        d.count(CLAIMS[g])?;
        let mut claims = Vec::new();
        for _ in 0..CLAIMS[g] {
            let slot = d.integer()?;
            let prefix = d.integer()?;
            if slot >= SLOTS[g] || prefix > VARIABLES[g] {
                return Err("claim shape");
            }
            let point = (0..VARIABLES[g])
                .map(|_| d.extension())
                .collect::<Result<Vec<_>, _>>()?;
            claims.push(Claim {
                slot,
                prefix,
                point,
                value: d.extension()?,
                gamma: d.extension()?,
            });
        }
        let beta = d.extension()?;
        let terminals = (0..SLOTS[g])
            .map(|_| d.extension())
            .collect::<Result<Vec<_>, _>>()?;
        groups.push(Group {
            tag: u32::try_from(g + 1).unwrap(),
            variables: VARIABLES[g],
            tables,
            claims,
            beta,
            terminals,
        });
    }
    d.count(3)?;
    let initial = d.extension()?;
    let mut rounds = Vec::new();
    for _ in 0..3 {
        let challenge = d.extension()?;
        let groups = (0..3)
            .map(|_| d.coefficients())
            .collect::<Result<Vec<_>, _>>()?;
        let fused = d.coefficients()?;
        rounds.push(Round {
            challenge,
            groups,
            fused,
        });
    }
    if !d.remaining.is_empty() {
        return Err("trailing");
    }
    Ok(Fixture {
        groups,
        initial,
        rounds,
    })
}

fn evaluate(table: &[Fp], point: &[Ext2], prefix: usize) -> Ext2 {
    table
        .iter()
        .enumerate()
        .map(|(index, &value)| {
            point
                .iter()
                .enumerate()
                .fold(Ext2::lift_base(value), |acc, (variable, &r)| {
                    acc * if index >> variable & 1 == 1 {
                        r
                    } else if variable < prefix {
                        Ext2::one()
                    } else {
                        Ext2::one() - r
                    }
                })
        })
        .sum()
}
fn polynomial(coefficients: [Ext2; 3], challenge: Ext2) -> Ext2 {
    coefficients[0] + challenge * (coefficients[1] + challenge * coefficients[2])
}
fn scale(mut value: Ext2, exponent: usize) -> Ext2 {
    for _ in 0..exponent {
        value += value;
    }
    value
}

#[test]
fn exported_claim_values_embedded_rounds_and_all_terminals_are_consistent() {
    let fixture = decode(FRAME).unwrap();
    let point: Vec<_> = fixture.rounds.iter().map(|r| r.challenge).collect();
    let mut group_claims: Vec<Ext2> = fixture
        .groups
        .iter()
        .map(|g| {
            for c in &g.claims {
                assert_eq!(evaluate(&g.tables[c.slot], &c.point, c.prefix), c.value);
            }
            for (table, &terminal) in g.tables.iter().zip(&g.terminals) {
                assert_eq!(evaluate(table, &point[..g.variables], 0), terminal);
            }
            scale(
                g.claims.iter().map(|c| c.gamma * c.value).sum(),
                3 - g.variables,
            )
        })
        .collect();
    let mut running = fixture.initial;
    assert_eq!(
        running,
        fixture
            .groups
            .iter()
            .zip(&group_claims)
            .map(|(g, &claim)| g.beta * claim)
            .sum()
    );
    for (round, reference) in fixture.rounds.iter().enumerate() {
        let mut fused = [Ext2::zero(); 3];
        for (g, &coefficients) in reference.groups.iter().enumerate() {
            assert_eq!(
                coefficients[0] + polynomial(coefficients, Ext2::one()),
                group_claims[g]
            );
            if round >= fixture.groups[g].variables {
                assert_eq!(coefficients[1..], [Ext2::zero(); 2]);
            }
            group_claims[g] = polynomial(coefficients, reference.challenge);
            for (actual, expected) in fused.iter_mut().zip(coefficients) {
                *actual += fixture.groups[g].beta * expected;
            }
        }
        assert_eq!(fused, reference.fused);
        assert_eq!(running, fused[0] + polynomial(fused, Ext2::one()));
        running = polynomial(fused, reference.challenge);
    }
    // The zero-coefficient claim and unused slots remain in the fixture/output.
    assert_eq!(fixture.groups[0].claims[1].gamma, Ext2::zero());
    assert_eq!(fixture.groups[0].terminals.len(), 3);
    assert_eq!(fixture.groups[2].terminals[1], Ext2::zero());
}

#[test]
fn reference_frame_rejects_truncation_bad_counts_and_noncanonical_limbs() {
    for length in 0..FRAME.len() {
        assert!(decode(&FRAME[..length]).is_err());
    }
    let mut bad = FRAME.to_vec();
    bad.push(0);
    assert_eq!(decode(&bad), Err("length"));
    for offset in [8, 16, 24, 32, 40, 48] {
        let mut bad = FRAME.to_vec();
        bad[offset] ^= 1;
        assert_eq!(decode(&bad), Err("count"));
    }
    let mut bad = FRAME.to_vec();
    bad[56..64].copy_from_slice(&(u64::MAX - 58).to_le_bytes());
    assert_eq!(decode(&bad), Err("canonical"));
    // First claim starts after three two-cell base tables and claim count.
    for offset in [112, 120] {
        let mut bad = FRAME.to_vec();
        bad[offset..offset + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert_eq!(decode(&bad), Err("claim shape"));
    }
    let mut bad = FRAME.to_vec();
    bad[128..136].copy_from_slice(&(u64::MAX - 58).to_le_bytes());
    assert_eq!(decode(&bad), Err("canonical"));
}

#[test]
fn receipt_recomputes_local_hashes_and_records_exact_external_kernel_slices() {
    use sha2::{Digest, Sha256};
    fn digest(bytes: &[u8]) -> String {
        use std::fmt::Write;
        Sha256::digest(bytes)
            .iter()
            .fold(String::new(), |mut out, byte| {
                write!(out, "{byte:02x}").unwrap();
                out
            })
    }
    let receipt: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/s7-closure.receipt.json")).unwrap();
    assert_eq!(receipt["fixture_sha256"], digest(FRAME));
    assert_eq!(receipt["fixture_bytes"], FRAME.len());
    assert_eq!(receipt["fixture_version"], 1);
    assert_eq!(receipt["receipt_version"], 1);
    assert_eq!(receipt["source_unchanged_after_run"], true);
    assert_eq!(
        receipt["exporter_sha256"],
        digest(include_bytes!("fixtures/s7_reference_main.rs"))
    );
    assert_eq!(
        receipt["runner_sha256"],
        digest(include_bytes!("fixtures/s7_export_research.py"))
    );
    // External sources are intentionally absent at test time. Their source,
    // line-range and hash metadata are syntax-checked, not reauthenticated.
    for key in [
        "research_tree_id",
        "research_frozen_revision",
        "research_jolt_revision",
        "field_source_sha256",
        "compiled_source_sha256",
        "harness_overlay_sha256",
    ] {
        let value = receipt[key].as_str().unwrap();
        assert_eq!(value.len(), if key.ends_with("sha256") { 64 } else { 40 });
        assert!(value.bytes().all(|c| c.is_ascii_hexdigit()));
    }
    let slices = receipt["compiled_source_slices"].as_array().unwrap();
    assert_eq!(slices.len(), 7);
    for slice in slices {
        assert_eq!(
            std::path::Path::new(slice["source"].as_str().unwrap()).extension(),
            Some(std::ffi::OsStr::new("rs"))
        );
        assert!(slice["first_line"].as_u64().unwrap() <= slice["last_line"].as_u64().unwrap());
        let hash = slice["sha256"].as_str().unwrap();
        assert_eq!(hash.len(), 64);
        assert!(hash.bytes().all(|c| c.is_ascii_hexdigit()));
    }
}
