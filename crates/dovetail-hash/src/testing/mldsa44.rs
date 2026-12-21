use super::super::source::{RecordInput, W1_BYTES};
use crate::layout::{BITS, CUT, MU_BYTES, SAMPLER_CUT, SEED, STATE_BITS, STREAM, USEFUL, W1_BITS};
use crate::reference::{pad_shake256, shake256, splitmix, RATE_BYTES};
use dovetail_keccak_gkr::chain::reference::{Chain, State};
use dovetail_keccak_gkr::chain::{
    prove_chain, verify_chain, ChainClaims, ChainShape, ChainWitness, SEED_LANES, STREAM_LANES,
};
use dovetail_keccak_gkr::{Challenger, TestChallenger, F};

const LANES: usize = STATE_BITS / 64;

/// One record: its public `mu`, its `w1` encoding and its chain of eight permutations.
pub(crate) struct Record {
    pub(crate) mu: [u8; MU_BYTES],
    pub(crate) w1: [u8; W1_BYTES],
    pub(crate) chain: Chain,
}

impl Record {
    /// One random record: the padded message `mu || w1` cut into rate blocks, chained.
    pub(crate) fn random(seed: &mut u64) -> Self {
        let mu: [u8; MU_BYTES] = std::array::from_fn(|_| splitmix(seed) as u8);
        let w1: [u8; W1_BYTES] = std::array::from_fn(|_| splitmix(seed) as u8);
        let padded = pad_shake256(&[mu.as_slice(), w1.as_slice()].concat());
        let blocks: [State; 7] = std::array::from_fn(|k| {
            std::array::from_fn(|lane| {
                if lane < RATE_BYTES / 8 {
                    let at = RATE_BYTES * k + 8 * lane;
                    u64::from_le_bytes(padded[at..at + 8].try_into().unwrap())
                } else {
                    0
                }
            })
        });
        // SHAKE-256 of the 32-byte seed: domain byte at byte 32, final bit at byte 135.
        let mut pad = [0u64; 25];
        pad[4] = 0x1f;
        pad[16] = 0x80 << 56;
        Self {
            mu,
            w1,
            chain: Chain::run(&blocks, SEED_LANES, &pad),
        }
    }

    /// The record's row of the layout, 64 coordinates to a word.
    pub(crate) fn row(&self) -> Vec<u64> {
        let mut row = vec![0u64; BITS / 64];
        for (word, bytes) in row[..W1_BITS / 64]
            .iter_mut()
            .zip(self.w1.as_chunks::<8>().0)
        {
            *word = u64::from_le_bytes(*bytes);
        }
        row[STREAM / 64..][..STREAM_LANES].copy_from_slice(&self.chain.outputs[7][..STREAM_LANES]);
        row[SEED / 64..][..SEED_LANES].copy_from_slice(&self.chain.outputs[6][..SEED_LANES]);
        for (c, cut) in self.chain.cuts.iter().enumerate() {
            row[(CUT + c * STATE_BITS) / 64..][..LANES].copy_from_slice(cut);
        }
        row[SAMPLER_CUT / 64..][..LANES].copy_from_slice(&self.chain.sampler_cut);
        row
    }

    /// The record as the source builder takes it.
    pub(crate) fn input(&self) -> RecordInput {
        let edges: Vec<_> = self
            .chain
            .inputs
            .iter()
            .copied()
            .zip(self.chain.outputs)
            .collect();
        RecordInput::new(self.mu, self.w1, &edges).unwrap()
    }
}

/// `n` random records.
pub(crate) fn records(n: usize, seed: u64) -> Vec<Record> {
    let mut seed = seed;
    (0..n).map(|_| Record::random(&mut seed)).collect()
}

/// The packed source of `n` random records.
pub(crate) fn source(n: usize, seed: u64) -> super::super::PreparedSource {
    let inputs: Vec<RecordInput> = records(n, seed).iter().map(Record::input).collect();
    super::signed::source_of(&inputs)
}

/// The smallest admitted source: 64 records.
pub(crate) fn native_source() -> super::super::PreparedSource {
    source(64, 0x5eed)
}

/// A chain reduction proved and verified on random records, with the rows they commit.
pub(crate) struct Run {
    pub(crate) mus: Vec<[u8; MU_BYTES]>,
    pub(crate) rows: Vec<Vec<u64>>,
    pub(crate) claims: ChainClaims,
}

impl Run {
    pub(crate) fn new(n: usize, seed: u64) -> Self {
        let records = records(n, seed);
        let mus: Vec<[u8; MU_BYTES]> = records.iter().map(|record| record.mu).collect();
        let rows: Vec<Vec<u64>> = records.iter().map(Record::row).collect();
        let inputs: Vec<State> = records
            .iter()
            .flat_map(|record| record.chain.inputs)
            .collect();
        let shape = ChainShape::new(n.ilog2() as usize).unwrap();
        let witness = ChainWitness::generate(shape, &inputs).unwrap();
        // The row digest stands for the commitment and the public statement.
        let mut ch = TestChallenger::new(b"layout-test");
        for row in &rows {
            ch.observe(F::new(row[0], row[USEFUL / 64 - 1]));
        }
        let instance: Vec<F> = (0..shape.n_log()).map(|_| ch.sample()).collect();
        let (messages, _) = prove_chain(&mut ch.clone(), &witness, &instance).unwrap();
        let claims = verify_chain(&mut ch, shape, &instance, &messages).unwrap();
        Self { mus, rows, claims }
    }
}

#[test]
fn the_reference_chain_is_shake256_of_mu_and_w1() {
    let mut seed = 7;
    for _ in 0..3 {
        let record = Record::random(&mut seed);
        let message = [record.mu.as_slice(), record.w1.as_slice()].concat();
        let digest = shake256(&message, 32);
        let row = record.row();
        let bytes = |from: usize, len: usize| -> Vec<u8> {
            (0..len)
                .map(|i| (row[(from + 8 * i) / 64] >> ((from + 8 * i) % 64)) as u8)
                .collect()
        };
        // The committed seed is the challenge hash; the committed stream is the first
        // squeeze block of SHAKE-256 on that seed; `w1` sits where the message has it.
        assert_eq!(bytes(SEED, 32), digest);
        assert_eq!(bytes(STREAM, RATE_BYTES), shake256(&digest, RATE_BYTES));
        assert_eq!(bytes(0, W1_BYTES), record.w1);
    }
}
