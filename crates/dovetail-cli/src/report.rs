//! Bounded summaries, validated in memory before any output is published.

use std::io::Write;

use serde::Serialize;

use crate::CliError;

// Reserve one byte for the CLI newline within the 1 MiB output ceiling.
const MAX_JSON_BYTES: usize = 1024 * 1024 - 1;

pub(crate) fn write_json(report: &impl Serialize, writer: impl Write) -> Result<(), CliError> {
    let bytes = json(report)?;
    let mut writer = writer;
    writer
        .write_all(bytes.as_bytes())
        .map_err(|_| CliError::Io)?;
    writer.flush().map_err(|_| CliError::Io)
}

pub(crate) fn json(report: &impl Serialize) -> Result<String, CliError> {
    json_bounded(report, MAX_JSON_BYTES)
}

fn json_bounded(report: &impl Serialize, limit: usize) -> Result<String, CliError> {
    let mut writer = BoundedJson {
        bytes: Vec::new(),
        limit,
        failure: None,
    };
    if serde_json::to_writer(&mut writer, report).is_err() {
        return Err(writer.failure.unwrap_or(CliError::Receipt));
    }
    String::from_utf8(writer.bytes).map_err(|_| CliError::Receipt)
}

struct BoundedJson {
    bytes: Vec<u8>,
    limit: usize,
    failure: Option<CliError>,
}

impl Write for BoundedJson {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if bytes.len() > self.limit - self.bytes.len() {
            self.failure = Some(CliError::SummaryLimit);
            return Err(std::io::Error::other("JSON summary exceeds byte limit"));
        }
        if bytes.len() > self.bytes.capacity() - self.bytes.len() {
            let additional = bytes.len().max(4096).min(self.limit - self.bytes.len());
            if self.bytes.try_reserve_exact(additional).is_err() {
                self.failure = Some(CliError::Resource);
                return Err(std::io::Error::other("JSON receipt allocation failed"));
            }
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn in_memory_receipt_has_an_inclusive_byte_limit() {
        assert_eq!(json_bounded(&[0, 255], 7).unwrap(), "[0,255]");
        assert_eq!(json_bounded(&[0, 255], 6), Err(CliError::SummaryLimit));
        assert_eq!(json_bounded(&(), 0), Err(CliError::SummaryLimit));
    }

    #[test]
    fn oversized_summary_never_writes_a_partial_receipt() {
        let report = "x".repeat(MAX_JSON_BYTES);
        let mut output = Vec::new();
        assert_eq!(
            write_json(&report, &mut output),
            Err(CliError::SummaryLimit)
        );
        assert_eq!(output.len(), 0);
        assert_eq!(json(&report), Err(CliError::SummaryLimit));
    }

    #[test]
    fn streaming_reports_write_and_flush_failures() {
        struct Broken(bool);
        impl Write for Broken {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                if self.0 {
                    Ok(bytes.len())
                } else {
                    Err(std::io::Error::other("write failed"))
                }
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Err(std::io::Error::other("flush failed"))
            }
        }
        for flush_only in [false, true] {
            assert_eq!(write_json(&[0, 255], Broken(flush_only)), Err(CliError::Io));
        }
    }
}
