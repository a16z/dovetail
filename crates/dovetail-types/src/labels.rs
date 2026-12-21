//! Set-specific Dovetail v1 transcript events shared by prover and verifier.

use dovetail_mldsa::ParameterSet;

macro_rules! event {
    ($name:ident, $purpose:literal) => {
        #[must_use]
        pub const fn $name(set: ParameterSet) -> &'static [u8] {
            match set {
                ParameterSet::MlDsa44 => concat!("dovetail/mldsa44/", $purpose, "/v1"),
                ParameterSet::MlDsa65 => concat!("dovetail/mldsa65/", $purpose, "/v1"),
                ParameterSet::MlDsa87 => concat!("dovetail/mldsa87/", $purpose, "/v1"),
            }
            .as_bytes()
        }
    };
}

event!(commit_g_label, "commit-g");
event!(commit_v_label, "commit-v");
event!(arithmetic_start_label, "linear/start");
event!(arithmetic_leaves_label, "linear/leaves");
event!(native_draw_label, "quotient/challenges");
event!(native_terminal_label, "quotient/terminal");
event!(native_pair_label, "quotient/mix");
event!(clear_quotients_label, "quotient/clear");
event!(bit_test_header_label, "bit-test/header");
event!(projection_seed_label, "bit-test/projection-seed");
event!(projection_output_label, "bit-test/projection-output");
event!(bit_test_scalars_label, "bit-test/scalars");
event!(bit_test_terminal_label, "bit-test/terminal");
event!(sampler_read_label, "sampler/read");
event!(sampler_slot_label, "sampler/slot");

#[cfg(test)]
mod test_support;
