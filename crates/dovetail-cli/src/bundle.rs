//! New-directory publication. Failed staging directories are retained as evidence.
//! File contents are synced before rename; parent-directory crash durability is
//! not guaranteed. The caller must control the output parent directory.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::CliError;

pub(crate) struct Bundle {
    parent: File,
    destination: PathBuf,
    staging: PathBuf,
    published: bool,
}

impl Bundle {
    pub fn check_destination(destination: &Path) -> Result<(), CliError> {
        match fs::symlink_metadata(destination) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            _ => return Err(CliError::Io),
        }
        if !parent_path(destination).is_dir() {
            return Err(CliError::Io);
        }
        Ok(())
    }

    pub fn reserve(destination: &Path) -> Result<Self, CliError> {
        static NEXT: AtomicU64 = AtomicU64::new(0);

        Self::reserve_with_counter(destination, &NEXT)
    }

    fn reserve_with_counter(destination: &Path, next: &AtomicU64) -> Result<Self, CliError> {
        Self::check_destination(destination)?;
        let parent_path = parent_path(destination)
            .canonicalize()
            .map_err(|_| CliError::Io)?;
        let parent = File::open(&parent_path).map_err(|_| CliError::Io)?;
        let destination_name = destination.file_name().ok_or(CliError::Io)?;
        let destination = parent_path.join(destination_name);
        for _ in 0..128 {
            let sequence = next.fetch_add(1, Ordering::Relaxed);
            let staging_name = format!(".dovetail-incomplete-{}-{sequence}", std::process::id());
            // Skip ASCII case aliases before creating anything, even on a
            // case-sensitive filesystem. Staging names are always ASCII.
            if staging_name
                .as_bytes()
                .eq_ignore_ascii_case(destination_name.as_encoded_bytes())
            {
                continue;
            }
            let staging = parent_path.join(staging_name);
            let mut builder = fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            match builder.create(&staging) {
                Ok(()) => {
                    return Ok(Self {
                        parent,
                        destination,
                        staging,
                        published: false,
                    });
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(_) => return Err(CliError::Io),
            }
        }
        Err(CliError::Io)
    }

    pub fn write(&self, name: &str, bytes: &[u8]) -> Result<(), CliError> {
        if !matches!(name, "proof.bin" | "public.bin" | "result.json") {
            return Err(CliError::Io);
        }
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(self.staging.join(name))
            .map_err(|_| CliError::Io)?;
        file.write_all(bytes).map_err(|_| CliError::Io)?;
        file.sync_all().map_err(|_| CliError::Io)
    }

    pub fn write_report(&self, report: &impl serde::Serialize) -> Result<(), CliError> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(self.staging.join("result.json"))
            .map_err(|_| CliError::Io)?;
        crate::report::write_json(report, &mut file)?;
        file.sync_all().map_err(|_| CliError::Io)
    }

    pub fn publish(mut self) -> Result<(), CliError> {
        for name in ["proof.bin", "public.bin", "result.json"] {
            let metadata =
                fs::symlink_metadata(self.staging.join(name)).map_err(|_| CliError::Io)?;
            if !metadata.is_file() {
                return Err(CliError::Io);
            }
        }
        File::open(&self.staging)
            .and_then(|directory| directory.sync_all())
            .map_err(|_| CliError::Io)?;
        rename_new(&self.parent, &self.staging, &self.destination).map_err(|_| CliError::Io)?;
        self.published = true;
        Ok(())
    }
}

impl Drop for Bundle {
    fn drop(&mut self) {
        if !self.published {
            // A handled failure must not leave a reusable success receipt in
            // retained staging. A crash or cleanup I/O failure can still leave
            // files there; the incomplete directory is never a published bundle.
            let _ = fs::remove_file(self.staging.join("result.json"));
        }
    }
}

fn parent_path(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

// std::fs::rename can replace an existing empty directory on Unix. This sole
// unsafe boundary uses the kernel's no-replace operation, including race checks.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[allow(unsafe_code)]
fn rename_new(parent: &File, source: &Path, destination: &Path) -> std::io::Result<()> {
    use std::ffi::CString;
    use std::os::fd::AsRawFd;
    use std::os::unix::ffi::OsStrExt;

    #[cfg(target_os = "linux")]
    use libc::{renameat2 as rename_exclusive, RENAME_NOREPLACE as RENAME_EXCLUSIVE};
    #[cfg(target_os = "macos")]
    use libc::{renameatx_np as rename_exclusive, RENAME_EXCL as RENAME_EXCLUSIVE};

    let name = |path: &Path| {
        let name = path
            .file_name()
            .ok_or_else(|| std::io::Error::other("missing bundle name"))?;
        CString::new(name.as_bytes()).map_err(std::io::Error::other)
    };
    let source = name(source)?;
    let destination = name(destination)?;
    // SAFETY: parent remains open throughout the call; the two C strings are
    // live, NUL-terminated single path components. Neither renameat2 nor
    // renameatx_np retains pointers or writes Rust memory; both report failure
    // through errno.
    let result = unsafe {
        rename_exclusive(
            parent.as_raw_fd(),
            source.as_ptr(),
            parent.as_raw_fd(),
            destination.as_ptr(),
            RENAME_EXCLUSIVE,
        )
    };
    if result == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn rename_new(_parent: &File, _source: &Path, _destination: &Path) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "atomic no-replace bundle publication requires Linux or macOS",
    ))
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
mod tests {
    use super::*;

    struct Root(PathBuf);

    impl Root {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "dovetail-bundle-test-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for Root {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    fn assert_complete(destination: &Path) {
        let mut files: Vec<_> = fs::read_dir(destination)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        files.sort_unstable();
        assert_eq!(files, ["proof.bin", "public.bin", "result.json"]);
    }

    fn fill(bundle: &Bundle) {
        // Filesystem test payloads only; no production proof/result is constructed.
        for name in ["proof.bin", "public.bin"] {
            bundle.write(name, b"filesystem test").unwrap();
        }
        bundle.write_report(&"filesystem test").unwrap();
    }

    #[test]
    fn complete_bundle_is_published_together_and_cannot_be_overwritten() {
        let root = Root::new();
        let destination = root.0.join("out");
        let bundle = Bundle::reserve(&destination).unwrap();
        fill(&bundle);
        let staging = bundle.staging.clone();
        assert!(!destination.exists());
        bundle.publish().unwrap();
        assert!(!staging.exists());
        assert_complete(&destination);
        assert!(Bundle::reserve(&destination).is_err());
        assert_eq!(
            fs::read(destination.join("proof.bin")).unwrap(),
            b"filesystem test"
        );
    }

    #[test]
    fn destination_matching_a_staging_candidate_remains_unpublished_until_complete() {
        let root = Root::new();
        let destination = root
            .0
            .join(format!(".dovetail-incomplete-{}-0", std::process::id()));
        let bundle = Bundle::reserve_with_counter(&destination, &AtomicU64::new(0)).unwrap();
        assert_ne!(bundle.staging, destination);
        fill(&bundle);
        assert!(!destination.exists());
        bundle.publish().unwrap();
        assert_complete(&destination);
    }

    #[test]
    fn case_alias_of_a_staging_candidate_is_skipped_before_creation() {
        let root = Root::new();
        let candidate_name = format!(".dovetail-incomplete-{}-0", std::process::id());
        let candidate = root.0.join(&candidate_name);
        let destination = root.0.join(candidate_name.to_ascii_uppercase());
        // Probe the actual names in this parent, then remove the probe before
        // reservation. Neither the OS nor temp_dir implies case sensitivity.
        fs::create_dir(&candidate).unwrap();
        let case_insensitive = match fs::symlink_metadata(&destination) {
            Ok(metadata) => {
                assert!(metadata.is_dir());
                true
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
            Err(error) => panic!("case-sensitivity probe failed: {error}"),
        };
        fs::remove_dir(&candidate).unwrap();

        let next = AtomicU64::new(0);
        let bundle = Bundle::reserve_with_counter(&destination, &next).unwrap();
        assert!(!destination.exists());
        // This name-level rule must hold on case-sensitive filesystems too.
        assert!(!bundle
            .staging
            .file_name()
            .unwrap()
            .as_encoded_bytes()
            .eq_ignore_ascii_case(destination.file_name().unwrap().as_encoded_bytes()));
        assert_eq!(next.load(Ordering::Relaxed), 2);
        assert!(!candidate.exists());
        fill(&bundle);
        assert!(!destination.exists());
        bundle.publish().unwrap();
        assert_complete(&destination);
        assert_eq!(candidate.exists(), case_insensitive);
    }

    #[test]
    fn publication_races_refuse_empty_directories_files_and_dangling_symlinks() {
        let root = Root::new();
        for kind in 0..3 {
            let destination = root.0.join(format!("out-{kind}"));
            let bundle = Bundle::reserve(&destination).unwrap();
            fill(&bundle);
            let staging = bundle.staging.clone();
            match kind {
                0 => fs::create_dir(&destination).unwrap(),
                1 => fs::write(&destination, b"existing").unwrap(),
                _ => std::os::unix::fs::symlink("absent", &destination).unwrap(),
            }
            let error = rename_new(&bundle.parent, &staging, &destination).unwrap_err();
            assert_eq!(error.raw_os_error(), Some(libc::EEXIST));
            assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
            assert_eq!(bundle.publish(), Err(CliError::Io));
            assert!(staging.is_dir());
            assert!(!staging.join("result.json").exists());
            assert!(Bundle::check_destination(&destination).is_err());
            match kind {
                0 => assert_eq!(fs::read_dir(&destination).unwrap().count(), 0),
                1 => assert_eq!(fs::read(&destination).unwrap(), b"existing"),
                _ => assert_eq!(fs::read_link(&destination).unwrap(), Path::new("absent")),
            }
        }
    }

    #[test]
    fn partial_bundle_and_duplicate_file_never_publish() {
        let root = Root::new();
        let destination = root.0.join("out");
        let bundle = Bundle::reserve(&destination).unwrap();
        bundle.write("proof.bin", b"filesystem test").unwrap();
        assert_eq!(bundle.write("proof.bin", b"replacement"), Err(CliError::Io));
        assert_eq!(bundle.write("../escape", b"bad"), Err(CliError::Io));
        let staging = bundle.staging.clone();
        assert_eq!(bundle.publish(), Err(CliError::Io));
        assert!(!destination.exists());
        assert!(staging.is_dir());
    }

    #[test]
    fn two_completed_writers_publish_exactly_one_bundle() {
        let root = Root::new();
        let destination = root.0.join("out");
        let first = Bundle::reserve(&destination).unwrap();
        let second = Bundle::reserve(&destination).unwrap();
        fill(&first);
        fill(&second);
        let first_staging = first.staging.clone();
        let second_staging = second.staging.clone();
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        let other_barrier = std::sync::Arc::clone(&barrier);
        let worker = std::thread::spawn(move || {
            other_barrier.wait();
            first.publish()
        });
        barrier.wait();
        let second_result = second.publish();
        let first_result = worker.join().unwrap();
        assert_ne!(first_result.is_ok(), second_result.is_ok());
        assert_eq!(first_staging.exists(), first_result.is_err());
        assert_eq!(second_staging.exists(), second_result.is_err());
        assert!(!first_staging.join("result.json").exists());
        assert!(!second_staging.join("result.json").exists());
        assert_complete(&destination);
    }
}
