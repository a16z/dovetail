//! JSON is a strict transport to the aggregate's canonical binary statement.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::fmt;

use super::{PublicRecord, Statement, MAX_STATEMENT_BYTES, PUBLIC_KEY_BYTES, SELECTED_SET};
use dovetail_mldsa::{bounded::BoundedVerifyingKey, ParameterSet};
use dovetail_types::{MAX_MESSAGE_BYTES, MAX_RECORDS, MAX_TOTAL_MESSAGE_BYTES};
use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};

use crate::CliError;

/// Fixed raw JSON cap: hex payload plus per-entry syntax and whitespace budget.
/// This is a transport cap, not a new statement or profile parameter.
pub const MAX_PUBLIC_JSON_BYTES: usize =
    2 * (MAX_RECORDS * PUBLIC_KEY_BYTES + MAX_TOTAL_MESSAGE_BYTES) + 128 * MAX_RECORDS + 4096;

pub use crate::options::PublicEncoding;

/// Fixed limits inherited from the production aggregate format.
/// No caller can increase the limits or select a different proof predicate.
#[derive(Clone, Copy, Debug)]
pub struct DecodeLimits {
    binary_bytes: usize,
    json_bytes: usize,
}

impl Default for DecodeLimits {
    fn default() -> Self {
        Self {
            binary_bytes: MAX_STATEMENT_BYTES,
            json_bytes: MAX_PUBLIC_JSON_BYTES,
        }
    }
}

impl DecodeLimits {
    /// Maximum raw public file size for the selected transport.
    #[must_use]
    pub const fn public_bytes(&self, encoding: PublicEncoding) -> usize {
        match encoding {
            PublicEncoding::Binary => self.binary_bytes,
            PublicEncoding::Json => self.json_bytes,
        }
    }
}

/// Decode a complete public file and check canonical keys and the matrix cap.
/// Neither successful parsing nor public matrix admission verifies a signature.
///
/// The calling thread checks the matrix cap of the distinct keys, one key
/// after another, in every build: this function uses no pool.
pub fn decode_public(
    bytes: &[u8],
    encoding: PublicEncoding,
    limits: &DecodeLimits,
) -> Result<Statement, CliError> {
    let statement = decode_unadmitted(bytes, encoding, limits, Statement::decode)?;
    admit_each(&statement, &admit_key)?;
    Ok(statement)
}

/// The input that outlives verification. Binary rows refer
/// to the file allocation. JSON hex has to be decoded into canonical bytes.
pub(crate) enum VerifierInput {
    Binary(super::BinaryStatement<'static>),
    Json(Statement),
}

impl VerifierInput {
    pub(crate) fn decode_on(
        pool: &rayon::ThreadPool,
        bytes: Vec<u8>,
        encoding: PublicEncoding,
        limits: &DecodeLimits,
    ) -> Result<Self, CliError> {
        if bytes.len() > limits.public_bytes(encoding) {
            return Err(CliError::Resource);
        }
        let mismatch = || crate::io::selected::mismatch(SELECTED_SET);
        match encoding {
            PublicEncoding::Binary => pool
                .install(|| super::BinaryStatement::decode_for_verification(bytes))
                .map(Self::Binary)
                .map_err(|error| match error {
                    dovetail_types::Error::ParameterSet => mismatch(),
                    _ => CliError::public(error),
                }),
            PublicEncoding::Json => pool
                .install(|| decode_json_for(&bytes, super::wire::installed_sizes(), mismatch))
                .map(Self::Json),
        }
    }

    pub(crate) fn view(&self) -> super::StatementView<'_> {
        use super::StatementView;
        match self {
            Self::Binary(statement) => StatementView::Binary(statement),
            Self::Json(statement) => StatementView::Records(statement),
        }
    }
}

/// The statement of a complete public file, decoded inside `pool`, with no
/// key of it checked against the matrix cap. With `parallel-verifier` one
/// worker scans a binary file and all workers build its records; without it,
/// and for a JSON file, one worker decodes alone. For a file that
/// [`decode_public`] decodes the statement is the same, and for a file that
/// it refuses before it reads a key the error is the same.
///
/// `expand-keys` admits each distinct key during expansion. The verifier
/// uses [`VerifierInput::decode_on`] to restrict counts to installed layouts.
#[cfg(any(test, feature = "prover"))]
pub(crate) fn decode_public_on(
    pool: &rayon::ThreadPool,
    bytes: &[u8],
    encoding: PublicEncoding,
    limits: &DecodeLimits,
) -> Result<Statement, CliError> {
    #[cfg(feature = "parallel-verifier")]
    let binary = Statement::decode_on_pool;
    #[cfg(not(feature = "parallel-verifier"))]
    let binary = Statement::decode;
    // The decoder of the aggregate crate that runs on a pool is called from a
    // worker of `pool`: any other caller would start Rayon's global pool.
    pool.install(|| decode_unadmitted(bytes, encoding, limits, binary))
}

/// The statement of a public file within the size limit of its transport.
/// No key of it has been through the matrix cap. `binary` is the aggregate
/// crate's decoder of the binary encoding, on the caller or on a pool: both
/// return the same statement or the same error for every input.
fn decode_unadmitted(
    bytes: &[u8],
    encoding: PublicEncoding,
    limits: &DecodeLimits,
    binary: impl FnOnce(&[u8]) -> Result<Statement, dovetail_types::Error>,
) -> Result<Statement, CliError> {
    if bytes.len() > limits.public_bytes(encoding) {
        return Err(CliError::Resource);
    }
    match encoding {
        PublicEncoding::Binary => binary(bytes).map_err(CliError::public),
        PublicEncoding::Json => decode_json(bytes),
    }
}

/// The matrix cap of one canonical key. The expansion is dropped here:
/// admission has no output besides its verdict.
fn admit_key(key: &[u8]) -> Result<(), CliError> {
    BoundedVerifyingKey::new(SELECTED_SET, key).map_err(|_| CliError::InvalidInput)?;
    Ok(())
}

/// The distinct keys of the statement.
fn distinct_keys(statement: &Statement) -> BTreeSet<&[u8; PUBLIC_KEY_BYTES]> {
    // The set borrows keys for one admission only; no persistent public/witness
    // cache. Repeated rows remain in the statement with their original multiplicity.
    statement
        .records()
        .iter()
        .map(PublicRecord::public_key)
        .collect()
}

/// Apply `admit` once to every distinct key of the statement, on the calling
/// thread, and return the error of the first refused key in the order of the
/// set. The check is an argument so that a test can refuse keys and count
/// calls: no key that [`admit_key`] refuses is known.
fn admit_each(
    statement: &Statement,
    admit: &impl Fn(&[u8]) -> Result<(), CliError>,
) -> Result<(), CliError> {
    let keys = distinct_keys(statement);
    keys.iter().try_for_each(|key| admit(key.as_slice()))
}

/// Always return the aggregate's canonical binary encoding, including for JSON input.
#[must_use]
pub fn encode_public(statement: &Statement) -> Vec<u8> {
    statement.encode()
}

// Derived struct deserialization rejects duplicate fields as well as unknown
// fields. Do not deserialize through serde_json::Value, which loses duplicates.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct JsonPublic<'a> {
    #[serde(borrow)]
    schema: Cow<'a, str>,
    #[serde(borrow)]
    parameter_set: Cow<'a, str>,
    #[serde(borrow)]
    mode: Cow<'a, str>,
    #[serde(borrow)]
    context_hex: Cow<'a, str>,
    records: usize,
    #[serde(borrow, deserialize_with = "entries")]
    entries: Vec<JsonEntry<'a>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct JsonEntry<'a> {
    #[serde(borrow)]
    public_key_hex: Cow<'a, str>,
    #[serde(borrow)]
    message_hex: Cow<'a, str>,
}

// Serde's derived structs also accept positional arrays. The transport requires
// objects, so force map deserialization at both object levels.
struct Object<T>(T);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Object<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ObjectVisitor<T>(std::marker::PhantomData<T>);

        impl<'de, T: Deserialize<'de>> Visitor<'de> for ObjectVisitor<T> {
            type Value = Object<T>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a public transport object")
            }

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                T::deserialize(de::value::MapAccessDeserializer::new(map)).map(Object)
            }
        }

        deserializer.deserialize_map(ObjectVisitor(std::marker::PhantomData))
    }
}

fn entries<'de: 'a, 'a, D>(deserializer: D) -> Result<Vec<JsonEntry<'a>>, D::Error>
where
    D: Deserializer<'de>,
{
    struct Entries;

    impl<'de> Visitor<'de> for Entries {
        type Value = Vec<JsonEntry<'de>>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(formatter, "at most {MAX_RECORDS} ordered public entries")
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: SeqAccess<'de>,
        {
            let mut result = Vec::new();
            while let Some(Object(entry)) = seq.next_element::<Object<JsonEntry<'de>>>()? {
                if result.len() == MAX_RECORDS {
                    return Err(de::Error::custom("too many public entries"));
                }
                result.push(entry);
            }
            Ok(result)
        }
    }

    deserializer.deserialize_seq(Entries)
}

fn decode_json(bytes: &[u8]) -> Result<Statement, CliError> {
    decode_json_for(
        bytes,
        dovetail_commitment::mldsa::aggregate::AggregateSize::RECORD_COUNTS,
        || CliError::UnsupportedProfile,
    )
}

fn decode_json_for(
    bytes: &[u8],
    allowed_records: &[usize],
    mismatch: impl FnOnce() -> CliError,
) -> Result<Statement, CliError> {
    // from_slice also checks EOF. Escaped strings are bounded by the raw file
    // cap; ordinary hex strings borrow the input during the framing scan.
    let Object(input): Object<JsonPublic<'_>> =
        serde_json::from_slice(bytes).map_err(|_| CliError::Encoding)?;
    if input.schema != "dovetail-public-v1" || input.mode != "pure" || !input.context_hex.is_empty()
    {
        return Err(CliError::Encoding);
    }
    if input.parameter_set != SELECTED_SET.name() {
        return Err(mismatch());
    }
    if !allowed_records.contains(&input.records) {
        return Err(CliError::UnsupportedProfile);
    }
    if input.entries.len() != input.records {
        return Err(CliError::InvalidInput);
    }
    // Check every decoded length, hex digit and total before allocating owned
    // records or performing native public work. The fixed count bounds keys.
    let mut total = 0_usize;
    for entry in &input.entries {
        if hex_length(&entry.public_key_hex, PUBLIC_KEY_BYTES)? != PUBLIC_KEY_BYTES {
            return Err(CliError::InvalidInput);
        }
        let length = hex_length(&entry.message_hex, MAX_MESSAGE_BYTES)?;
        total = total.checked_add(length).ok_or(CliError::Resource)?;
        if total > MAX_TOTAL_MESSAGE_BYTES {
            return Err(CliError::Resource);
        }
    }
    let mut records = Vec::new();
    records
        .try_reserve_exact(input.records)
        .map_err(|_| CliError::Resource)?;
    for entry in input.entries {
        let key = decode_hex(&entry.public_key_hex)?;
        let message = decode_hex(&entry.message_hex)?;
        records.push(PublicRecord::new(&key, &message).map_err(CliError::public)?);
    }
    Statement::new(records).map_err(CliError::public)
}

fn hex_length(text: &str, max: usize) -> Result<usize, CliError> {
    if !text.len().is_multiple_of(2) {
        return Err(CliError::Encoding);
    }
    let length = text.len() / 2;
    if length > max {
        return Err(CliError::Resource);
    }
    if !text
        .bytes()
        .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(CliError::Encoding);
    }
    Ok(length)
}

fn decode_hex(text: &str) -> Result<Vec<u8>, CliError> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(text.len() / 2)
        .map_err(|_| CliError::Resource)?;
    for pair in text.as_bytes().as_chunks::<2>().0 {
        bytes.push((nibble(pair[0]) << 4) | nibble(pair[1]));
    }
    Ok(bytes)
}

// Called only after the complete hex scan, never on unchecked user bytes.
fn nibble(byte: u8) -> u8 {
    if byte.is_ascii_digit() {
        byte - b'0'
    } else {
        byte - b'a' + 10
    }
}

/// Fixed raw JSON transport cap for `set`: hex payload plus per-entry syntax
/// and whitespace budget.
#[inline]
#[must_use]
pub const fn max_public_json_bytes(set: ParameterSet) -> usize {
    2 * (MAX_RECORDS * dovetail_types::public_key_bytes(set) + MAX_TOTAL_MESSAGE_BYTES)
        + 128 * MAX_RECORDS
        + 4096
}

const _: () = assert!(MAX_PUBLIC_JSON_BYTES == max_public_json_bytes(SELECTED_SET));

#[cfg(test)]
#[test]
fn wide_binary_and_json_bind_the_selected_public_key() {
    use super::BinaryStatement;
    use dovetail_mldsa::scheme;
    use std::fmt::Write as _;

    let set = SELECTED_SET;
    let (key, _) = scheme::keygen_internal(set, &[41; 32]);
    let record = PublicRecord::new(&key, b"m").unwrap();
    let statement = Statement::new(vec![record; 256]).unwrap();
    let binary = statement.encode();
    BinaryStatement::decode(binary.clone()).unwrap();
    let mut hex = String::with_capacity(2 * key.len());
    for byte in &key {
        write!(hex, "{byte:02x}").unwrap();
    }
    let entry = serde_json::json!({"public_key_hex": hex, "message_hex": "6d"});
    let mut json = serde_json::json!({
        "schema": "dovetail-public-v1", "parameter_set": set.name(), "mode": "pure",
        "context_hex": "", "records": 256, "entries": vec![entry; 256],
    });
    let limits = DecodeLimits::default();
    let decode = |value: &serde_json::Value| {
        let bytes = serde_json::to_vec(value).unwrap();
        decode_public(&bytes, PublicEncoding::Json, &limits)
    };
    assert_eq!(decode(&json).unwrap().encode(), binary);
    let other = if set == ParameterSet::MlDsa65 {
        ParameterSet::MlDsa87
    } else {
        ParameterSet::MlDsa65
    };
    json["parameter_set"] = other.name().into();
    assert_eq!(decode(&json).err(), Some(CliError::UnsupportedProfile));
    let mut crossed = binary;
    crossed[dovetail_types::codec::PARAMETER_SET_OFFSET] =
        dovetail_types::codec::parameter_set_byte(other);
    assert_eq!(
        BinaryStatement::decode(crossed).err(),
        Some(dovetail_types::Error::ParameterSet)
    );
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    const RECORDS: usize = 256;
    const DISTINCT: usize = 200;

    /// A canonical key that carries its index in its first eight bytes.
    fn key(index: usize) -> [u8; PUBLIC_KEY_BYTES] {
        let mut key = [0; PUBLIC_KEY_BYTES];
        key[..8].copy_from_slice(&u64::try_from(index).unwrap().to_le_bytes());
        key
    }

    fn index(key: &[u8]) -> usize {
        let prefix = u64::from_le_bytes(key[..8].try_into().unwrap());
        usize::try_from(prefix).unwrap()
    }

    /// `RECORDS` records over `DISTINCT` keys: the first 56 keys have two
    /// records each, the others one.
    fn statement() -> Statement {
        let records = (0..RECORDS)
            .map(|record| PublicRecord::new(&key(record % DISTINCT), b"").unwrap())
            .collect();
        Statement::new(records).unwrap()
    }

    fn pool_of(workers: usize) -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
    }

    /// The JSON transport of `statement` without white space: lowercase hex,
    /// entries in the order of the records.
    fn json_text(statement: &Statement) -> String {
        fn hex(bytes: &[u8]) -> String {
            use std::fmt::Write as _;

            let mut text = String::with_capacity(2 * bytes.len());
            for byte in bytes {
                write!(text, "{byte:02x}").unwrap();
            }
            text
        }

        let entries: Vec<_> = statement
            .records()
            .iter()
            .map(|record| {
                serde_json::json!({
                    "public_key_hex": hex(record.public_key()),
                    "message_hex": hex(record.message()),
                })
            })
            .collect();
        let file = serde_json::json!({
            "schema": "dovetail-public-v1",
            "parameter_set": SELECTED_SET.name(),
            "mode": "pure",
            "context_hex": "",
            "records": statement.records().len(),
            "entries": entries,
        });
        file.to_string()
    }

    /// The sets of refused keys that the scripted admissions go through.
    const CASES: [&[usize]; 4] = [&[], &[137], &[0], &[3, 56, 199]];

    // No key that the native check refuses is known: the matrix cap is
    // exceeded with negligible probability over the seed. The refusals are
    // therefore those of a scripted check, which also counts its calls.
    struct Script {
        refused: &'static [usize],
        calls: Vec<AtomicUsize>,
    }

    impl Script {
        fn new(refused: &'static [usize]) -> Self {
            let calls = (0..DISTINCT).map(|_| AtomicUsize::new(0)).collect();
            Self { refused, calls }
        }

        fn admit(&self, key: &[u8]) -> Result<(), CliError> {
            assert_eq!(key.len(), PUBLIC_KEY_BYTES);
            let key = index(key);
            self.calls[key].fetch_add(1, Ordering::Relaxed);
            if self.refused.contains(&key) {
                Err(CliError::InvalidInput)
            } else {
                Ok(())
            }
        }

        /// Check the result of an admission that made its calls to this script.
        fn assert_verdict(&self, result: &Result<(), CliError>) {
            let refused = self.refused;
            let count = |key: usize| self.calls[key].load(Ordering::Relaxed);
            // A key of two records is checked once, like a key of one record.
            assert!((0..DISTINCT).all(|key| count(key) <= 1), "{refused:?}");
            if refused.is_empty() {
                assert_eq!(*result, Ok(()));
                assert!((0..DISTINCT).all(|key| count(key) == 1));
            } else {
                // One refused key or several: the same error.
                assert_eq!(*result, Err(CliError::InvalidInput), "{refused:?}");
                assert!(refused.iter().any(|&key| count(key) == 1), "{refused:?}");
            }
        }
    }

    #[test]
    fn every_distinct_key_is_checked_once_and_any_refusal_is_one_error() {
        let statement = statement();
        for refused in CASES {
            let script = Script::new(refused);
            let admit = |key: &[u8]| script.admit(key);
            script.assert_verdict(&admit_each(&statement, &admit));
        }
    }

    /// The decode inside a pool: the statement is the one decoded without a
    /// pool, for a binary file and for JSON files. Without `parallel-verifier`
    /// one worker of the pool decodes.
    #[test]
    fn decoding_on_a_pool_returns_the_statement_decoded_without_one() {
        let statement = statement();
        let bytes = statement.encode();
        let binary = PublicEncoding::Binary;
        let limits = DecodeLimits::default();
        let decoded = decode_public(&bytes, binary, &limits).unwrap();
        assert_eq!(decoded, statement);
        for workers in [1, 2, 32] {
            let decoded = decode_public_on(&pool_of(workers), &bytes, binary, &limits).unwrap();
            assert_eq!(decoded, statement);
        }
        // The JSON transport of the same statement, bare and inside white
        // space, and that of a statement whose first message has three bytes.
        let json = PublicEncoding::Json;
        let text = json_text(&statement);
        let spaced = format!(" {text}\n\t ");
        let longer = text.replacen("\"message_hex\":\"\"", "\"message_hex\":\"00ff80\"", 1);
        assert_ne!(longer, text);
        for (case, same) in [(&text, true), (&spaced, true), (&longer, false)] {
            let expected = decode_public(case.as_bytes(), json, &limits).unwrap();
            assert_eq!(expected == statement, same);
            for workers in [1, 2, 32] {
                let pool = pool_of(workers);
                let decoded = decode_public_on(&pool, case.as_bytes(), json, &limits);
                assert_eq!(decoded.as_ref(), Ok(&expected));
            }
        }
    }

    /// Malformed JSON files: the pool gives the error of the decode without
    /// one. A worker of the pool decodes.
    #[test]
    fn decoding_json_on_a_pool_refuses_what_the_decode_without_one_refuses() {
        let statement = statement();
        let text = json_text(&statement);
        let json = PublicEncoding::Json;
        let limits = DecodeLimits::default();
        // No bytes, the binary encoding, a cut before the last brace, a byte
        // after it, and a field that the transport does not have.
        let mut cases = vec![vec![], statement.encode()];
        cases.push(text.as_bytes()[..text.len() - 1].to_vec());
        cases.push(format!("{text}x").into_bytes());
        cases.push(text.replacen('{', "{\"extra\":0,", 1).into_bytes());
        // Another schema, parameter set and record count; a count that is
        // supported and is not the number of entries.
        // In the first entry: a key one byte short, a message of half a
        // byte, and a message in uppercase hex.
        for (from, to) in [
            ("dovetail-public-v1", "dovetail-public-v2"),
            (
                SELECTED_SET.name(),
                if SELECTED_SET == ParameterSet::MlDsa44 {
                    "ML-DSA-65"
                } else {
                    "ML-DSA-44"
                },
            ),
            ("\"records\":256", "\"records\":257"),
            ("\"records\":256", "\"records\":1024"),
            ("\"public_key_hex\":\"00", "\"public_key_hex\":\""),
            ("\"message_hex\":\"\"", "\"message_hex\":\"0\""),
            ("\"message_hex\":\"\"", "\"message_hex\":\"AB\""),
        ] {
            let altered = text.replacen(from, to, 1);
            assert_ne!(altered, text, "{from}");
            cases.push(altered.into_bytes());
        }
        // One byte above the size limit of the transport.
        cases.push(vec![b' '; limits.public_bytes(json) + 1]);
        for workers in [1, 2, 32] {
            let pool = pool_of(workers);
            for case in &cases {
                let expected = decode_public(case, json, &limits);
                assert!(expected.is_err());
                assert_eq!(decode_public_on(&pool, case, json, &limits), expected);
            }
        }
    }

    /// Malformed binary files: the pool gives the error of the decode
    /// without one. With `parallel-verifier` the pool's workers decode.
    #[test]
    fn decoding_on_a_pool_refuses_what_the_decode_without_one_refuses() {
        let bytes = statement().encode();
        let binary = PublicEncoding::Binary;
        let limits = DecodeLimits::default();
        let mut cases = vec![vec![], bytes[..27].to_vec(), bytes[..28].to_vec()];
        // Cuts inside the first key, the last key and the last length.
        for cut in [29, bytes.len() - 5, bytes.len() - 1] {
            cases.push(bytes[..cut].to_vec());
        }
        let mut trailing = bytes.clone();
        trailing.push(0);
        cases.push(trailing);
        // Magic, parameter set, flags and count.
        for index in [0, 20, 23, 24] {
            let mut altered = bytes.clone();
            altered[index] ^= 1;
            cases.push(altered);
        }
        // A declared message length above the limit, in the first record
        // and in the last one.
        for at in [28 + PUBLIC_KEY_BYTES, bytes.len() - 4] {
            let mut long = bytes.clone();
            long[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
            cases.push(long);
        }
        // One byte above the size limit of the transport.
        cases.push(vec![0; limits.public_bytes(binary) + 1]);
        for workers in [1, 2, 32] {
            let pool = pool_of(workers);
            for case in &cases {
                let expected = decode_public(case, binary, &limits);
                assert!(expected.is_err());
                assert_eq!(decode_public_on(&pool, case, binary, &limits), expected);
            }
        }
    }

    #[test]
    fn the_native_check_admits_a_key_and_refuses_another_length() {
        assert_eq!(admit_key(&[0; PUBLIC_KEY_BYTES]), Ok(()));
        assert_eq!(
            admit_key(&[0; PUBLIC_KEY_BYTES - 1]),
            Err(CliError::InvalidInput)
        );
    }

    #[test]
    fn max_public_json_bytes_matches_fips204_for_all_sets() {
        for (set, _, _, pk, _) in crate::fips204_lengths() {
            let expected_cap = match set {
                ParameterSet::MlDsa44 => 213_913_600,
                ParameterSet::MlDsa65 => 297_799_680,
                ParameterSet::MlDsa87 => 381_685_760,
            };
            let derived =
                2 * (MAX_RECORDS * pk + MAX_TOTAL_MESSAGE_BYTES) + 128 * MAX_RECORDS + 4096;
            assert_eq!(derived, expected_cap, "{set:?}");
            assert_eq!(max_public_json_bytes(set), derived, "{set:?}");
        }
        assert_eq!(max_public_json_bytes(SELECTED_SET), MAX_PUBLIC_JSON_BYTES);
    }

    #[test]
    fn json_requires_the_selected_fips204_name() {
        let mut input = serde_json::json!({
            "schema": "dovetail-public-v1", "mode": "pure", "context_hex": "",
            "parameter_set": "", "records": RECORDS, "entries": [],
        });
        let mut check = |name: &str, expected| {
            input["parameter_set"] = name.into();
            let bytes = serde_json::to_vec(&input).unwrap();
            assert_eq!(decode_json(&bytes).err(), Some(expected), "{name:?}");
        };
        assert_eq!(ParameterSet::ALL.len(), 3);
        for (set, name) in [
            (ParameterSet::MlDsa44, "ML-DSA-44"),
            (ParameterSet::MlDsa65, "ML-DSA-65"),
            (ParameterSet::MlDsa87, "ML-DSA-87"),
        ] {
            assert_eq!(set.name(), name);
            // Only the selected name reaches the entry count check.
            if set == SELECTED_SET {
                check(name, CliError::InvalidInput);
            } else {
                check(name, CliError::UnsupportedProfile);
            }
        }
        for other in [
            "",
            " ML-DSA-44",
            "ML-DSA-44 ",
            "ML-DSA-44\0",
            "ML-DSA-65 ",
            "ML-DSA-87\n",
            "ml-dsa-44",
            "ml-dsa-65",
            "ml-dsa-87",
            "ML_DSA_44",
            "ML-DSA-45",
            "ML-DSA-128",
            "44",
            "65",
            "87",
        ] {
            check(other, CliError::UnsupportedProfile);
        }
    }

    #[test]
    fn public_transports_check_exact_counts_before_reading_rows() {
        let pool = pool_of(1);
        let limits = DecodeLimits::default();
        let sizes = super::super::wire::installed_sizes();
        assert_eq!(
            sizes,
            dovetail_commitment::mldsa::aggregate::AggregateSize::RECORD_COUNTS
        );
        assert_eq!(sizes.len(), 9);
        for power in 8..=16 {
            let records = 1_usize << power;
            let header = dovetail_types::codec::encode_header_for(
                dovetail_types::STATEMENT_MAGIC,
                SELECTED_SET,
                records,
            )
            .unwrap();
            for count in [records - 1, records, records + 1] {
                let supported = count == records;
                assert_eq!(super::super::wire::supported_records(count), supported);
                // Missing rows distinguish a supported count from a header rejection.
                let mut binary = header.to_vec();
                binary[24..28].copy_from_slice(&u32::try_from(count).unwrap().to_le_bytes());
                let json = serde_json::to_vec(&serde_json::json!({
                    "schema": "dovetail-public-v1",
                    "parameter_set": SELECTED_SET.name(),
                    "mode": "pure",
                    "context_hex": "",
                    "records": count,
                    "entries": [],
                }))
                .unwrap();
                for (encoding, bytes, missing_rows) in [
                    (PublicEncoding::Binary, binary, CliError::Encoding),
                    (PublicEncoding::Json, json, CliError::InvalidInput),
                ] {
                    let expected = Some(if supported {
                        missing_rows
                    } else {
                        CliError::UnsupportedProfile
                    });
                    assert_eq!(
                        decode_public(&bytes, encoding, &limits).err(),
                        expected,
                        "{encoding:?} {count}"
                    );
                    assert_eq!(
                        VerifierInput::decode_on(&pool, bytes, encoding, &limits).err(),
                        expected,
                        "{encoding:?} {count}"
                    );
                }
            }
        }
    }

    #[test]
    fn protocol_indexes_complete_statements_at_newly_installed_counts() {
        let pool = pool_of(1);
        let limits = DecodeLimits::default();
        for count in [8_192, 16_384] {
            let mut binary = dovetail_types::codec::encode_header_for(
                dovetail_types::STATEMENT_MAGIC,
                SELECTED_SET,
                count,
            )
            .unwrap()
            .to_vec();
            binary.resize(binary.len() + count * (PUBLIC_KEY_BYTES + 4), 0);
            let decoded = decode_public(&binary, PublicEncoding::Binary, &limits).unwrap();
            assert_eq!(decoded.records().len(), count);
            let indexed =
                VerifierInput::decode_on(&pool, binary, PublicEncoding::Binary, &limits).unwrap();
            assert_eq!(indexed.view().record_count(), count);
        }
    }

    #[test]
    fn protocol_decode_accepts_installed_count_in_binary_and_json() {
        let pool = pool_of(1);
        let limits = DecodeLimits::default();
        assert!(super::super::wire::installed_sizes().contains(&RECORDS));
        let statement = statement();
        let binary =
            VerifierInput::decode_on(&pool, statement.encode(), PublicEncoding::Binary, &limits)
                .unwrap();
        assert_eq!(binary.view().record_count(), RECORDS);
        let json = VerifierInput::decode_on(
            &pool,
            json_text(&statement).into_bytes(),
            PublicEncoding::Json,
            &limits,
        )
        .unwrap();
        assert_eq!(json.view().record_count(), RECORDS);
    }
}
