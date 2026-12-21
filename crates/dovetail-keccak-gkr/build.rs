// The NEON kernels read packed words in little-endian byte order. Select the
// matching accumulator layouts and lookup tables from the same target facts.
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(aarch64_neon_le)");
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64")
        && std::env::var("CARGO_CFG_TARGET_ENDIAN").as_deref() == Ok("little")
        && std::env::var("CARGO_CFG_TARGET_FEATURE")
            .is_ok_and(|features| features.split(',').any(|f| f == "neon"))
    {
        println!("cargo::rustc-cfg=aarch64_neon_le");
    }
}
