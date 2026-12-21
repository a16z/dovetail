#![deny(clippy::undocumented_unsafe_blocks)]
#![warn(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#![warn(clippy::many_single_char_names)]

use std::io::Write;
use std::process::ExitCode;

use dovetail_cli::args::{invocation, Command, USAGE};
use dovetail_cli::CliError;

#[cfg(target_os = "linux")]
mod huge_pages;
#[cfg(target_os = "linux")]
mod report;

#[cfg(feature = "trace")]
fn install_trace(
    #[cfg(target_os = "linux")] observer: huge_pages::Observer,
) -> Result<Option<tracing_chrome::FlushGuard>, CliError> {
    use tracing_subscriber::layer::SubscriberExt;
    use tracing_subscriber::util::SubscriberInitExt;

    let Some(path) = std::env::var_os("DOVETAIL_CHROME_TRACE") else {
        #[cfg(target_os = "linux")]
        observer.install();
        return Ok(None);
    };
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|_| CliError::Io)?;
    let (layer, guard) = tracing_chrome::ChromeLayerBuilder::new()
        .writer(file)
        .include_args(true)
        .build();
    let subscriber = tracing_subscriber::registry()
        .with(tracing_subscriber::EnvFilter::new("trace"))
        .with(layer);
    #[cfg(target_os = "linux")]
    let subscriber = subscriber.with(observer);
    subscriber.try_init().map_err(|_| CliError::Resource)?;
    Ok(Some(guard))
}

fn run() -> Result<ExitCode, CliError> {
    #[cfg(target_os = "linux")]
    let observer = huge_pages::Observer::default();
    #[cfg(all(target_os = "linux", not(feature = "trace")))]
    observer.clone().install();
    // Flush only after the command and its receipt are complete.
    #[cfg(feature = "trace")]
    let _trace_guard = install_trace(
        #[cfg(target_os = "linux")]
        observer.clone(),
    )?;
    let (set, command) = invocation(std::env::args_os().skip(1))?;
    #[cfg(target_os = "linux")]
    let mut huge_pages = huge_pages::Run::new(observer);
    let result = execute(
        set,
        &command,
        #[cfg(target_os = "linux")]
        &mut huge_pages,
    );
    #[cfg(target_os = "linux")]
    if !matches!(command, Command::Help) {
        // The Linux summary already contains the command's error, if any.
        huge_pages.finish(result.as_ref().err());
        return Ok(match result {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => ExitCode::from(error.exit_code()),
        });
    }
    result.map(|()| ExitCode::SUCCESS)
}

fn execute(
    set: dovetail_mldsa::ParameterSet,
    command: &Command,
    #[cfg(target_os = "linux")] huge_pages: &mut huge_pages::Run,
) -> Result<(), CliError> {
    use dovetail_mldsa::ParameterSet;
    macro_rules! run {
        ($module:ident) => {{
            use dovetail_cli::$module as commands;
            match command {
                #[cfg(feature = "prover")]
                Command::Prove(args) => {
                    let report = commands::prove::run_prove_with_receipt(
                        args,
                        #[cfg(target_os = "linux")]
                        || huge_pages.receipt_field().map(Some),
                    )?;
                    report.write_json(std::io::stdout().lock())
                }
                #[cfg(feature = "prover")]
                Command::ExpandKeys(args) => {
                    let report = commands::key_file::run_expand_keys(args)?;
                    serde_json::to_writer(std::io::stdout().lock(), &report)
                        .map_err(|_| CliError::Io)
                }
                Command::Verify(args) => {
                    let (report, held) = commands::verify::run_verify(args)?;
                    #[cfg(target_os = "linux")]
                    let written = huge_pages.write_receipt(&report);
                    #[cfg(not(target_os = "linux"))]
                    let written = serde_json::to_writer(std::io::stdout().lock(), &report)
                        .map_err(|_| CliError::Io);
                    held.leave();
                    written
                }
                Command::Help => {
                    let mut output = std::io::stdout().lock();
                    writeln!(output, "{USAGE}").map_err(|_| CliError::Io)
                }
            }
        }};
    }
    match set {
        ParameterSet::MlDsa44 => run!(mldsa44),
        ParameterSet::MlDsa65 => run!(mldsa65),
        ParameterSet::MlDsa87 => run!(mldsa87),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(error) => {
            // A broken stderr never changes the original failure category.
            let _ = error.write_json(std::io::stderr().lock());
            ExitCode::from(error.exit_code())
        }
    }
}
