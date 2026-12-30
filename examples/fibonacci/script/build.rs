fn main() {
    println!("cargo:rerun-if-env-changed=SP1_USE_BUNDLED_FIBONACCI");
    if std::env::var("SP1_USE_BUNDLED_FIBONACCI").as_deref() == Ok("1") {
        // The performance suite ships a precompiled guest. No host-specific
        // guest compiler is needed for the CUDA smoke test.
        let elf = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../sp1-gpu/crates/prover_components/programs/fibonacci/riscv64im-succinct-zkvm-elf");
        assert!(elf.is_file(), "missing bundled Fibonacci guest");
        println!("cargo:rerun-if-changed={}", elf.display());
        println!("cargo:rustc-env=SP1_ELF_fibonacci-program={}", elf.display());
    } else {
        sp1_build::build_program("../program");
    }
}
