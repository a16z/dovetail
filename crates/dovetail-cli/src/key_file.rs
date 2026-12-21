//! The prover's file of stored key expansions: the command `expand-keys`,
//! which makes it from the key bytes of a statement, and the read-only view
//! through which `prove --key-file` reads it.
//!
//! The file belongs to the prover alone. `verify` has no argument that
//! names one, and the verifier derives every key from the public statement.
//! The prover checks the entry's key bytes against the statement and its
//! stored hash against `SHAKE256(pk, 64)`. If either check fails, the prover
//! expands the key from the statement.

use std::fs::File;
use std::path::Path;

use super::{StatementView, SELECTED_SET};
use dovetail_prover::stored_keys::{self, StoredKeys, StoredKeysError};
use dovetail_types::MAX_RECORDS;

use crate::CliError;

pub use crate::options::{ExpandKeysArgs, KeySource};

/// The failure of a key file that is not one, or of a key set that has no
/// file: the category, and in the chain the cause in words.
pub(crate) fn refusal(error: StoredKeysError) -> CliError {
    let classification = match error {
        StoredKeysError::Key(_) => CliError::InvalidInput,
        StoredKeysError::Io(_) => CliError::Io,
        StoredKeysError::Header
        | StoredKeysError::Version
        | StoredKeysError::EntryLength
        | StoredKeysError::Length => CliError::Encoding,
    };
    CliError::ResearchFailure {
        chain: vec![classification.name().to_owned(), error.to_string()],
        classification: Box::new(classification),
    }
}

/// The command `expand-keys`: expand every distinct key of the statement on
/// the worker pool and write the file of stored keys to a new path. A
/// failure removes the unfinished file. The result names the number of
/// entries and the length of the file.
pub fn run_expand_keys(args: &ExpandKeysArgs) -> Result<serde_json::Value, CliError> {
    use super::public::{DecodeLimits, PublicEncoding};

    let started = std::time::Instant::now();
    let pool = crate::thread_pool(args.threads)?;
    let entries = match &args.source {
        KeySource::Public(path) => {
            let limits = DecodeLimits::default();
            let encoding = PublicEncoding::Binary;
            let bytes = crate::io::read_file(path, limits.public_bytes(encoding))?;
            let statement = super::public::decode_public_on(&pool, &bytes, encoding, &limits)?;
            write_new(&pool, (&statement).into(), &args.out)?
        }
        KeySource::Input(path) => {
            let bytes = crate::io::read_file(path, super::input::MAX_SIGNED_INPUT_BYTES)?;
            // The decoder runs on a worker of the pool, as in `prove`.
            let input = pool.install(|| super::input::BorrowedSignedInput::decode(&bytes))?;
            write_new(&pool, input.statement(), &args.out)?
        }
    };
    let entry_bytes = StoredKeys::entry_bytes(SELECTED_SET);
    Ok(serde_json::json!({
        "parameter_set": SELECTED_SET.name(),
        "rayon_threads": pool.current_num_threads(),
        "distinct_keys": entries,
        "entries": entries,
        "entry_bytes": entry_bytes,
        "file_bytes": StoredKeys::HEADER_BYTES as u64 + entries as u64 * entry_bytes as u64,
        "seconds": started.elapsed().as_secs_f64(),
    }))
}

/// Write the stored keys of `statement` to `out`, which must not exist, and
/// return the number of entries. The file is synced before the return.
fn write_new(
    pool: &rayon::ThreadPool,
    statement: StatementView<'_>,
    out: &Path,
) -> Result<usize, CliError> {
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(out)
        .map_err(|_| CliError::Io)?;
    let written = write_synced(pool, statement, file);
    if written.is_err() {
        // The path was created above, so the unfinished file is this
        // command's own.
        let _ = std::fs::remove_file(out);
    }
    written
}

/// Write the stored keys of `statement` to `file` and sync it.
fn write_synced(
    pool: &rayon::ThreadPool,
    statement: StatementView<'_>,
    file: File,
) -> Result<usize, CliError> {
    let mut writer = std::io::BufWriter::with_capacity(1 << 20, file);
    let entries = pool
        .install(|| stored_keys::write_for(statement, &mut writer))
        .map_err(refusal)?;
    let file = writer.into_inner().map_err(|_| CliError::Io)?;
    file.sync_all().map_err(|_| CliError::Io)?;
    Ok(entries)
}

/// The largest stored-key file the prover can read as one byte slice.
const MAX_KEY_FILE_BYTES: usize = max_key_file_bytes(SELECTED_SET);

/// The bytes of a key file for the length of one proof: a private read-only
/// mapping on Unix, so that only the entries that the prover reads are
/// paged in and no entry is copied to the heap as a file, and the whole
/// file in memory elsewhere.
pub(crate) struct KeyFile {
    #[cfg(unix)]
    map: Option<Map>,
    #[cfg(not(unix))]
    bytes: Vec<u8>,
}

impl KeyFile {
    /// Open the regular file at `path`. Nothing of its content is checked
    /// here.
    #[cfg(unix)]
    pub(crate) fn open(path: &Path) -> Result<Self, CliError> {
        let file = File::open(path).map_err(|_| CliError::Io)?;
        let metadata = file.metadata().map_err(|_| CliError::Io)?;
        if !metadata.is_file() {
            return Err(CliError::Io);
        }
        let length = usize::try_from(metadata.len()).map_err(|_| CliError::Resource)?;
        if length > MAX_KEY_FILE_BYTES {
            return Err(CliError::Resource);
        }
        // The kernel refuses a mapping of no byte; an empty file has none.
        let map = if length == 0 {
            None
        } else {
            Some(Map::of(&file, length)?)
        };
        Ok(Self { map })
    }

    #[cfg(not(unix))]
    pub(crate) fn open(path: &Path) -> Result<Self, CliError> {
        crate::io::read_file(path, MAX_KEY_FILE_BYTES).map(|bytes| Self { bytes })
    }

    /// The complete bytes of the file.
    pub(crate) fn bytes(&self) -> &[u8] {
        #[cfg(unix)]
        {
            self.map.as_ref().map(Map::bytes).unwrap_or_default()
        }
        #[cfg(not(unix))]
        {
            &self.bytes
        }
    }
}

/// A private read-only mapping of a whole file.
#[cfg(unix)]
struct Map {
    pointer: std::ptr::NonNull<u8>,
    length: usize,
}

// The crate denies unsafe code. The three calls below are the mapping, its
// view as bytes and its release.
#[cfg(unix)]
#[allow(unsafe_code)]
impl Map {
    /// Map the first `length` bytes of `file`, a regular file of at least
    /// that length; `length` is not zero.
    fn of(file: &File, length: usize) -> Result<Self, CliError> {
        use std::os::fd::AsRawFd;

        // SAFETY: the kernel chooses the address of a new mapping, so no
        // memory of this process is replaced. The descriptor is open for
        // the call and the mapping does not need it afterwards. The result
        // is checked before any use.
        let pointer = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                length,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if pointer == libc::MAP_FAILED {
            return Err(CliError::Io);
        }
        std::ptr::NonNull::new(pointer.cast::<u8>())
            .map(|pointer| Self { pointer, length })
            .ok_or(CliError::Io)
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: the mapping holds `length` readable bytes from `pointer`
        // until `drop` releases it, and the slice borrows `self`. The bytes
        // stay what they are only while no process truncates or rewrites
        // the file under the mapping: the caller of `prove --key-file`
        // answers for that, as for every file that a proof reads in place.
        unsafe { std::slice::from_raw_parts(self.pointer.as_ptr(), self.length) }
    }
}

#[cfg(unix)]
#[allow(unsafe_code)]
impl Drop for Map {
    fn drop(&mut self) {
        // SAFETY: `pointer` and `length` are those of the mapping made in
        // `of`, which nothing else releases, and no slice of it outlives
        // `self`.
        let _ = unsafe { libc::munmap(self.pointer.as_ptr().cast(), self.length) };
    }
}

/// Allow one entry per record, capped at the largest file that fits in
/// a single byte slice. The full ML-DSA-87 file exceeds 4 GiB at 65,536 keys.
#[inline]
#[must_use]
pub const fn max_key_file_bytes(set: dovetail_mldsa::ParameterSet) -> usize {
    let entry = StoredKeys::entry_bytes(set);
    let capacity = (isize::MAX as usize - StoredKeys::HEADER_BYTES) / entry;
    let entries = if MAX_RECORDS > capacity {
        capacity
    } else {
        MAX_RECORDS
    };
    StoredKeys::HEADER_BYTES + entries * entry
}

const _: () = assert!(MAX_KEY_FILE_BYTES <= isize::MAX as usize);

#[cfg(test)]
mod tests {
    use super::*;

    /// A mapped file gives the bytes that were written, an empty file gives
    /// none, and a directory or a missing path is an input/output error.
    #[test]
    fn a_key_file_is_read_as_its_bytes() {
        let root = std::env::temp_dir().join(format!(
            "dovetail-key-file-test-{SELECTED_SET:?}-{}",
            std::process::id()
        ));
        std::fs::create_dir(&root).unwrap();
        let path = root.join("keys.bin");
        let bytes: Vec<u8> = (0..70_000_u32)
            .map(|index| index.to_le_bytes()[0])
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(KeyFile::open(&path).unwrap().bytes(), bytes);
        std::fs::write(&path, b"").unwrap();
        assert_eq!(KeyFile::open(&path).unwrap().bytes().len(), 0);
        assert!(matches!(KeyFile::open(&root), Err(CliError::Io)));
        assert!(matches!(
            KeyFile::open(&root.join("absent")),
            Err(CliError::Io)
        ));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_refused_key_file_names_its_cause() {
        for (error, category) in [
            (StoredKeysError::Header, CliError::Encoding),
            (StoredKeysError::Version, CliError::Encoding),
            (StoredKeysError::EntryLength, CliError::Encoding),
            (StoredKeysError::Length, CliError::Encoding),
            (
                StoredKeysError::Io(std::io::ErrorKind::WriteZero),
                CliError::Io,
            ),
        ] {
            let CliError::ResearchFailure {
                classification,
                chain,
            } = refusal(error)
            else {
                panic!("a refusal with its cause");
            };
            assert_eq!(*classification, category);
            assert_eq!(chain, [category.name().to_owned(), error.to_string()]);
        }
    }
}

#[cfg(test)]
#[test]
fn max_key_file_bytes_matches_independent_sizes_for_all_sets() {
    use dovetail_mldsa::ParameterSet;

    for (set, k, l, pk, _) in crate::fips204_lengths() {
        let expected = match set {
            ParameterSet::MlDsa44 => 1_433_403_424_u64,
            ParameterSet::MlDsa65 => 2_550_005_792,
            ParameterSet::MlDsa87 => 4_472_700_960,
        };
        let entry = pk + k * l + 64 + (k * l + k) * (256 * 4);
        assert_eq!(StoredKeys::entry_bytes(set), entry, "{set:?}");
        assert_eq!(32 + MAX_RECORDS as u64 * entry as u64, expected, "{set:?}");
        let limit = max_key_file_bytes(set) as u64;
        if isize::try_from(expected).is_ok() {
            assert_eq!(limit, expected, "{set:?}");
        } else {
            assert!(isize::try_from(limit).is_ok());
            assert!(isize::try_from(limit + entry as u64).is_err());
            assert_eq!((limit - 32) % entry as u64, 0);
        }
    }
    #[cfg(feature = "prover")]
    assert_eq!(max_key_file_bytes(SELECTED_SET), MAX_KEY_FILE_BYTES);
}
