# Experimental low-memory CUDA profile (v6.10.0)

This branch tests a smaller core proving workload on consumer GPUs. **No successful
8 GiB proof has been demonstrated.** The profile changes resource use, not the
verifier or its checks. Leave `SP1_GPU_MEMORY_PROFILE` unset for upstream behavior.

With `SP1_GPU_MEMORY_PROFILE=low`, the server accepts devices reporting more
than 7 GiB total (nominal 8 GiB class), overrides full-size shards, uses a
64 Mi-element core split threshold and a 2^21 cycle allocation estimate,
recomputes the first GKR layer and drops LDEs. Expect more shards and extra
computation. This is not a VRAM cap. Recursion, shrink and wrap still use
upstream allocations. Initialization snapshots do not measure peak usage.

## Reproduce on a dedicated Linux x86-64 CUDA host

Use a fresh test account with the SP1 toolchain, CUDA 12.8, Rust, Go, CMake,
a C++ compiler and protoc. Stop any existing server for that account first.
Run from the repository root. Architecture 89 is for Ada; adjust for your GPU.

```sh
CUDA_ARCHS=89 cargo build --locked --release --bin sp1-gpu-server
mkdir -p ~/.sp1/bin
install -m 0755 target/release/sp1-gpu-server ~/.sp1/bin/sp1-gpu-server
export SP1_GPU_MEMORY_PROFILE=low SP1_PROVER=cuda RUST_LOG=info
cargo run --release --manifest-path examples/fibonacci/script/Cargo.toml \
  --features sp1-sdk/cuda,sp1-sdk/native-gnark --bin groth16_bn254
```

In another terminal, sample device usage during setup and proving:

```sh
nvidia-smi --query-gpu=timestamp,name,memory.total,memory.used,utilization.gpu --format=csv -lms 200
```

Confirm the experimental warning and core, recursion, shrink and wrap log
entries. If they are missing, check the installed server version and process
before interpreting results. Record the first failure, peak sampled memory,
elapsed time and the example's verification result. Admission or successful
setup alone does not count as a verified proof. For a baseline on a supported
GPU, restart the server with the profile unset and repeat the same example.
