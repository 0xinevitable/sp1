fn main() {
    // Build scripts execute on the host, but the JIT is compiled for the target.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux")
        && std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64")
        && std::env::var("CARGO_CFG_TARGET_ENDIAN").as_deref() == Ok("little")
    {
        println!("cargo:rustc-cfg=sp1_native_executor_available");
    }
}
