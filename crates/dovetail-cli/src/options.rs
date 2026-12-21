//! File names and resource limits are independent of the parameter set.
use crate::CliError;
use std::path::{Path, PathBuf};

fn check_records(records: usize) -> Result<(), CliError> {
    if dovetail_commitment::mldsa::aggregate::AggregateSize::RECORD_COUNTS.contains(&records) {
        Ok(())
    } else {
        Err(CliError::UnsupportedProfile)
    }
}

/// Explicit transport selection; no private input or proof auto-detection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublicEncoding {
    Binary,
    Json,
}

/// Exactly two public inputs and an asserted fixed record count.
#[derive(Debug)]
pub struct VerifyArgs {
    pub(crate) proof: PathBuf,
    pub(crate) public: PathBuf,
    pub(crate) records: usize,
    pub(crate) encoding: PublicEncoding,
    pub(crate) threads: usize,
    pub(crate) setup_apart: bool,
}

impl VerifyArgs {
    /// Select a count that the parser supports. Whether a layout is
    /// installed for it is decided when the verifier loads the layout.
    pub fn new(
        proof: PathBuf,
        public: PathBuf,
        records: usize,
        encoding: PublicEncoding,
    ) -> Result<Self, CliError> {
        check_records(records)?;
        if proof.as_os_str().is_empty() || public.as_os_str().is_empty() {
            return Err(CliError::Usage);
        }
        Ok(Self {
            proof,
            public,
            records,
            encoding,
            threads: 1,
            setup_apart: false,
        })
    }

    /// Match the prover's worker bounds without enabling its implementation.
    pub fn with_threads(mut self, threads: usize) -> Result<Self, CliError> {
        if threads == 0 || (!cfg!(feature = "parallel-verifier") && threads != 1) {
            return Err(CliError::Usage);
        }
        if threads > 1024 {
            return Err(CliError::Resource);
        }
        self.threads = threads;
        Ok(self)
    }

    #[must_use]
    pub const fn threads(&self) -> usize {
        self.threads
    }

    /// Build the opening's setup before the verify timer starts and report
    /// its time and size apart.
    pub fn with_setup_apart(mut self, apart: bool) -> Result<Self, CliError> {
        self.setup_apart = apart;
        Ok(self)
    }

    /// Whether the opening's setup is built before the verify timer.
    #[must_use]
    pub const fn setup_apart(&self) -> bool {
        self.setup_apart
    }

    #[must_use]
    pub fn proof(&self) -> &Path {
        &self.proof
    }

    #[must_use]
    pub fn public(&self) -> &Path {
        &self.public
    }

    #[must_use]
    pub const fn records(&self) -> usize {
        self.records
    }

    #[must_use]
    pub const fn encoding(&self) -> PublicEncoding {
        self.encoding
    }
}

/// Where `expand-keys` reads the key bytes: a public statement in the binary
/// encoding, or a signed input, of which the statement alone is read.
#[cfg(feature = "prover")]
#[derive(Debug)]
pub enum KeySource {
    Public(PathBuf),
    Input(PathBuf),
}

/// The source of the keys, the new file and the worker count.
#[cfg(feature = "prover")]
#[derive(Debug)]
pub struct ExpandKeysArgs {
    pub(crate) source: KeySource,
    pub(crate) out: PathBuf,
    pub(crate) threads: usize,
}

#[cfg(feature = "prover")]
impl ExpandKeysArgs {
    pub fn new(source: KeySource, out: PathBuf, threads: usize) -> Result<Self, CliError> {
        let (KeySource::Public(path) | KeySource::Input(path)) = &source;
        if path.as_os_str().is_empty()
            || out.as_os_str().is_empty()
            || threads == 0
            || (!cfg!(feature = "parallel") && threads != 1)
        {
            return Err(CliError::Usage);
        }
        if threads > 1024 {
            return Err(CliError::Resource);
        }
        Ok(Self {
            source,
            out,
            threads,
        })
    }

    #[must_use]
    pub const fn source(&self) -> &KeySource {
        &self.source
    }

    #[must_use]
    pub fn out(&self) -> &Path {
        &self.out
    }

    #[must_use]
    pub const fn threads(&self) -> usize {
        self.threads
    }
}

/// Input/output paths, an exact record assertion, the execution worker count
/// and, if the prover is to read stored key expansions, their file.
#[cfg(feature = "prover")]
#[derive(Debug)]
pub struct ProveArgs {
    pub(crate) input: PathBuf,
    pub(crate) out: PathBuf,
    pub(crate) records: usize,
    pub(crate) threads: usize,
    pub(crate) key_file: Option<PathBuf>,
}

#[cfg(feature = "prover")]
impl ProveArgs {
    pub fn new(
        input: PathBuf,
        out: PathBuf,
        records: usize,
        threads: usize,
    ) -> Result<Self, CliError> {
        check_records(records)?;
        if input.as_os_str().is_empty()
            || out.as_os_str().is_empty()
            || out.file_name().is_none()
            || threads == 0
            || (!cfg!(feature = "parallel") && threads != 1)
        {
            return Err(CliError::Usage);
        }
        if threads > 1024 {
            return Err(CliError::Resource);
        }
        Ok(Self {
            input,
            out,
            records,
            threads,
            key_file: None,
        })
    }

    /// These arguments with a file of stored key expansions, which
    /// `expand-keys` writes. The file selects where the prover takes the
    /// expansion of a key from and changes no byte of the proof.
    pub fn with_key_file(mut self, key_file: PathBuf) -> Result<Self, CliError> {
        if key_file.as_os_str().is_empty() {
            return Err(CliError::Usage);
        }
        self.key_file = Some(key_file);
        Ok(self)
    }

    #[must_use]
    pub fn key_file(&self) -> Option<&Path> {
        self.key_file.as_deref()
    }

    #[must_use]
    pub fn input(&self) -> &Path {
        &self.input
    }

    #[must_use]
    pub fn out(&self) -> &Path {
        &self.out
    }

    #[must_use]
    pub const fn records(&self) -> usize {
        self.records
    }

    #[must_use]
    pub const fn threads(&self) -> usize {
        self.threads
    }
}
