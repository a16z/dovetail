use std::fs::File;
use std::io::Read;
use std::path::Path;

use crate::CliError;

pub(crate) mod selected {
    use super::{open, read_bounded, CliError, Path, Read};
    use crate::options::PublicEncoding;
    use dovetail_mldsa::ParameterSet;
    use dovetail_types::{
        codec::{parameter_set_from_byte, HEADER_BYTES, PARAMETER_SET_OFFSET},
        statement, STATEMENT_MAGIC,
    };

    #[derive(Clone, Copy)]
    pub(crate) enum Transport {
        #[cfg(feature = "prover")]
        Signed,
        Public(PublicEncoding),
    }

    #[derive(serde::Deserialize)]
    struct JsonSet {
        parameter_set: String,
    }

    pub(crate) fn mismatch(expected: ParameterSet) -> CliError {
        CliError::ResearchFailure {
            classification: Box::new(CliError::UnsupportedProfile),
            chain: vec![
                "ParameterSetMismatch".to_owned(),
                format!("expected {}", expected.name()),
            ],
        }
    }

    // This hint only improves the error reported for a foreign frame. The
    // canonical decoders check the actual header and all payload lengths.
    fn binary_set(bytes: &[u8], transport: Transport) -> Option<ParameterSet> {
        let statement = match transport {
            #[cfg(feature = "prover")]
            Transport::Signed => {
                bytes.strip_prefix(statement::INPUT_MAGIC)?;
                bytes.get(statement::INPUT_HEADER_BYTES..)?
            }
            Transport::Public(_) => bytes,
        };
        statement.strip_prefix(STATEMENT_MAGIC)?;
        parameter_set_from_byte(*statement.get(PARAMETER_SET_OFFSET)?).ok()
    }

    pub(crate) fn read(
        expected: ParameterSet,
        path: &Path,
        cap: usize,
        transport: Transport,
    ) -> Result<Vec<u8>, CliError> {
        let file = open(path).map_err(|_| CliError::Io)?;
        let metadata = file.metadata().map_err(|_| CliError::Io)?;
        if !metadata.is_file() {
            return Err(CliError::Io);
        }
        let size = usize::try_from(metadata.len()).map_err(|_| CliError::Resource)?;
        let json = matches!(transport, Transport::Public(PublicEncoding::Json));
        if size > cap {
            // A full 87 file can exceed the 65 cap. Diagnose it without admitting the
            // larger file or allocating a second statement. JSON fields may be reordered.
            if json {
                let limit = crate::mldsa87::public::max_public_json_bytes(
                    dovetail_mldsa::ParameterSet::MlDsa87,
                );
                if size <= limit {
                    let reader = std::io::BufReader::new(file.take(limit as u64 + 1));
                    if let Ok(tag) = serde_json::from_reader::<_, JsonSet>(reader) {
                        if tag.parameter_set != expected.name() {
                            return Err(mismatch(expected));
                        }
                    }
                }
            } else {
                let mut prefix = [0; statement::INPUT_HEADER_BYTES + HEADER_BYTES];
                let mut file = file;
                if file.read_exact(&mut prefix).is_ok()
                    && binary_set(&prefix, transport).is_some_and(|set| set != expected)
                {
                    return Err(mismatch(expected));
                }
            }
            return Err(CliError::Resource);
        }
        let bytes = read_bounded(file, cap, size)?;
        // Signed frames use a set-dependent signature stride. Report the
        // wrong set before that stride can cause a misleading length error.
        // Public documents are decoded once before the proof file is opened.
        #[cfg(feature = "prover")]
        if matches!(transport, Transport::Signed)
            && binary_set(&bytes, transport).is_some_and(|set| set != expected)
        {
            return Err(mismatch(expected));
        }
        Ok(bytes)
    }
}

pub(crate) fn read_file(path: &Path, cap: usize) -> Result<Vec<u8>, CliError> {
    let file = open(path).map_err(|_| CliError::Io)?;
    let metadata = file.metadata().map_err(|_| CliError::Io)?;
    if !metadata.is_file() {
        return Err(CliError::Io);
    }
    if metadata.len() > u64::try_from(cap).map_err(|_| CliError::Resource)? {
        return Err(CliError::Resource);
    }
    // Metadata is only an early rejection and a size to reserve. A growing
    // file cannot bypass the cap.
    let expected = usize::try_from(metadata.len()).map_err(|_| CliError::Resource)?;
    read_bounded(file, cap, expected)
}

#[cfg(unix)]
fn open(path: &Path) -> std::io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;

    // A substituted FIFO must not block before the regular-file check. These
    // flags do not change reads from regular files and do not claim isolation.
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK | libc::O_NOCTTY)
        .open(path)
}

#[cfg(not(unix))]
fn open(path: &Path) -> std::io::Result<File> {
    File::open(path)
}

/// Everything `reader` holds, when that is at most `cap` bytes. `expected`
/// is the size the caller expects, reserved once so that the bytes are read
/// into their place; it bounds nothing, and a reader that holds more or
/// fewer bytes is read to its end all the same.
fn read_bounded(reader: impl Read, cap: usize, expected: usize) -> Result<Vec<u8>, CliError> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(expected.min(cap))
        .map_err(|_| CliError::Resource)?;
    // Read at most one byte past the cap to distinguish EOF from overflow.
    let limit = u64::try_from(cap).map_or(u64::MAX, |cap| cap.saturating_add(1));
    // The library retries an interrupted read and reports a failed
    // reservation as an error of its own kind.
    match reader.take(limit).read_to_end(&mut bytes) {
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::OutOfMemory => {
            return Err(CliError::Resource)
        }
        Err(_) => return Err(CliError::Io),
    }
    if bytes.len() > cap {
        return Err(CliError::Resource);
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn actual_reads_enforce_inclusive_cap_without_trusting_metadata() {
        // The expected size is a reservation alone: smaller, exact, larger
        // and far above the cap, it changes no result.
        for expected in [0, 3, 4, 8193, usize::MAX] {
            assert_eq!(read_bounded(&b""[..], 0, expected), Ok(vec![]));
            assert_eq!(
                read_bounded(&b"a"[..], 0, expected),
                Err(CliError::Resource)
            );
            assert_eq!(read_bounded(&b"abc"[..], 3, expected), Ok(b"abc".to_vec()));
            assert_eq!(
                read_bounded(&b"abcd"[..], 3, expected),
                Err(CliError::Resource)
            );
            let bytes = vec![0; 8193];
            assert_eq!(
                read_bounded(bytes.as_slice(), 8192, expected),
                Err(CliError::Resource)
            );
            assert_eq!(
                read_bounded(bytes.as_slice(), 8193, expected),
                Ok(bytes.clone())
            );
        }
    }

    /// A reader that is interrupted before every read that succeeds is read
    /// to its end.
    #[test]
    fn interrupted_reads_are_retried() {
        struct Interrupted<'a>(&'a [u8], bool);
        impl Read for Interrupted<'_> {
            fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
                self.1 = !self.1;
                if self.1 {
                    return Err(std::io::ErrorKind::Interrupted.into());
                }
                let length = buffer.len().min(self.0.len()).min(2);
                buffer[..length].copy_from_slice(&self.0[..length]);
                self.0 = &self.0[length..];
                Ok(length)
            }
        }
        assert_eq!(
            read_bounded(Interrupted(b"abcde", false), 5, 5),
            Ok(b"abcde".to_vec())
        );
        assert_eq!(
            read_bounded(Interrupted(b"abcdef", false), 5, 5),
            Err(CliError::Resource)
        );
    }

    #[test]
    fn read_failures_are_io_errors() {
        struct Broken;
        impl Read for Broken {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("failed read"))
            }
        }
        assert_eq!(read_bounded(Broken, 8, 8), Err(CliError::Io));
    }
}
