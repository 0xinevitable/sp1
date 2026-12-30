/// Based on architecture & feature configurations, choose between
/// native executor and portable executor.
#[allow(clippy::print_stdout)]
pub fn detect_executor() {
    assert!(std::env::var("OUT_DIR").is_ok(), "detect_executor is not run inside build script!");

    // Build scripts run on the host, which can differ from the execution target.
    let native = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux")
        && std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64")
        && std::env::var("CARGO_CFG_TARGET_ENDIAN").as_deref() == Ok("little");
    if native {
        println!("cargo:rustc-cfg=sp1_native_executor_available");
    }
    if native && !cfg!(any(feature = "profiling", feature = "mprotect")) {
        println!("cargo:rustc-cfg=sp1_use_native_executor");
    } else {
        println!("cargo:rustc-cfg=sp1_use_portable_executor");
    }
}
