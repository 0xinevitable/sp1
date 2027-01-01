# Native Windows CUDA experiment (SP1 6.10.0)

This is a development branch. A successful Windows Rust check does **not** establish
that the CUDA server links, that a proof verifies, or that a particular GPU fits.
The low profile is experimental. No driver or system settings are changed by the script.

## Host memory on an 8 GiB Ada GPU

For the bundled Fibonacci benchmark on a 32 GiB Windows host, use these
process-local settings before starting the script or the prebuilt pair:

```powershell
$env:SP1_GPU_TRACE_BUFFERS = '2'
$env:SP1_WORKER_NUM_CORE_WORKERS = '1'
$env:SP1_WORKER_NUM_RECURSION_EXECUTOR_WORKERS = '1'
$env:SP1_WORKER_NUM_RECURSION_PROVER_WORKERS = '1'
$env:RAYON_NUM_THREADS = '3'
$env:TOKIO_WORKER_THREADS = '3'
$env:GOMEMLIMIT = '8GiB'
$env:GOMAXPROCS = '6'
```

Two buffers per stage verified the example and request about 2.40 GiB of
pinned trace storage instead of 4.80 GiB. One buffer failed during GPU setup
in our tests. The Go limit is soft and applies only to the Go runtime.
Windows may use shared memory in addition to dedicated VRAM; this is not a
total RAM limit. Monitor system memory during the final proof step.

## Build on a development host

Use a short checkout path and an x64 Visual Studio 2022 Developer PowerShell.
Install the C++ tools and Windows SDK, Rust stable (MSVC), Ninja, CMake, CUDA
Toolkit 12.8, Go 1.24+, LLVM/libclang, protoc and a separate LLVM-MinGW UCRT
toolchain for cgo. Keep MinGW off the MSVC PATH. Set CUDA_PATH and LIBCLANG_PATH
to the toolkit root and LLVM bin directory respectively.

Run in a fresh PowerShell process (the script sets process environment variables):

```powershell
$env:SP1_GNARK_FFI_GO_ENVS = 'CC=C:\llvm-mingw\bin\x86_64-w64-mingw32-clang.exe'
$env:CUDA_ARCHS = '89' # Ada
pwsh -File sp1-gpu/scripts/windows-smoke.ps1 -BuildOnly
```

Omit -BuildOnly on the GPU host to build and run the bundled Fibonacci guest.
The example uses the existing GPU performance fixture, not a newly compiled guest.
The SDK verifies the Groth16 proof before saving it. On first use, SP1 may
download proving artifacts. Use an account with writable storage.

## Run a prebuilt pair

Keep sp1-gpu-server.exe, groth16_bn254.exe and sp1gnark.dll from the same
target/windows/release directory together. The Windows host needs a compatible
NVIDIA driver, MSVC runtime and any additional DLLs reported by dumpbin /dependents.
From that directory, in a writable test location:

```powershell
$env:SP1_LOCAL_GPU_SERVER = (Resolve-Path ./sp1-gpu-server.exe).Path
$env:SP1_GPU_MEMORY_PROFILE = 'low'
$env:SP1_PROVER = 'cuda'
$env:CUDA_VISIBLE_DEVICES = '0'
$env:RUST_LOG = 'info'
./groth16_bn254.exe
if ($LASTEXITCODE -ne 0) { throw 'Proof run failed' }
```

Require fresh verification output, not just a pre-existing proof file.
The portable executor replaces Linux's JIT. Communication uses a local named
pipe restricted to the user and SYSTEM, with a server process ID check.

## Prior work

Adapted the Windows gnark DLL bridge and MSVC compatibility changes from
[Max Sanchez's port](https://github.com/hemilabs/sp1/commit/91e80334103f28a8073889c2c55a2f71cf2babcc)
and pipe security from [Hemi Labs](https://github.com/hemilabs/sp1/blob/c5de571e0f6cfe50dbbdd8921f558bdb19b38711/crates/cuda/src/transport.rs)
under the [MIT license](../LICENSE-MIT). Their [11 GB test](https://github.com/hemilabs/sp1/pull/26)
is a different version and hardware configuration, not a result for this branch.

## Windows GNU client-only check

The Rust client and pipe test also work without the server toolchain. With
LLVM-MinGW and a self-contained GNU Rust toolchain, if the test process fails
before listing tests, relink the test with Rust's bundled LLD:

```powershell
cargo rustc --locked -p sp1-cuda --lib --profile test -- -C linker=rust-lld.exe -C linker-flavor=ld.lld
```

Run the resulting sp1_cuda test executable with the filter
`windows_pipe::tests`. This checks the local pipe, not the MSVC CUDA build.

## Experimental 6 GiB target (CUDA 12.8 or newer)

Add these settings to the two-buffer profile above, **before starting the server**:

```powershell
$env:SP1_GPU_6G = '1'
$env:SP1_GPU_CPU_OFFLOAD = '1'
$env:SP1_GPU_PROFILE = '1'
```

- The server creates a device pool with a 5 GiB maximum and a zero release
  threshold. This leaves a nominal 1 GiB allowance for context and other
  allocations. The pool does not control driver, library, WDDM or other
  process memory. Measure the process tree separately. The target describes
  memory usage on an 8 GiB-class device, not support for a 6 GiB device.
- Core shards use CUDA with a 64 Mi-element threshold. Set
  `SP1_GPU_CORE_MIELEMENTS` to 32–128 for experiments. The program and fixed
  tables must fit in each shard. Larger thresholds can reduce the number of
  Normalize invocations but require more workspace. Normalization,
  reduction, shrink and wrap use the existing CPU provers. The final gnark
  stage still needs host RAM. This trades speed for device memory.
  To compare with CUDA recursion under the **same** pool limit, set
  `SP1_GPU_RECURSION=1`. It also puts shrink and wrap on CUDA with GKR
  recomputation and LDE dropping. The fixed traces may not fit: on failure,
  remove that override and return to CPU recursion.
- CPU offload stores the reusable preprocessed codeword on the host,
  restores it for opening queries and defers the main codeword rebuild.
  It does not change the verifier. Copies and re-encoding take time.
- Profiling emits process-local IDs to stderr. Capture one server execution
  per file and run `python sp1-gpu/scripts/shard-profile.py stderr.log --summary`.
  Omit `--summary` for individual phase durations. Interrupted shards are
  listed separately. Wall times include waiting. Core normalize_wait overlaps
  recursion_normalize with the same ID; permit time is not GPU kernel time.
  The shrink_wrap and groth16 rows are final stages, not extra core shards.
  Do not sum rows to obtain end-to-end time.

Use the server's SP1_GPU_BUDGET and SP1_GPU_BACKEND startup lines to confirm
the selected backend. The example verifies the proof before saving it. An
allocation error, interrupted run, or profiler event alone is not a verified proof.

### Single-run check on an RTX 4060 (8 GiB), Windows 10

With the flags above, CPU recursion, 10 Rayon threads, 32 Mi elements and
cached circuits, the bundled Fibonacci example verified a Groth16 proof in
481.75 seconds including startup. The process tree peaked at 1,496 MiB
dedicated and 340 MiB shared GPU memory (sampled separately). Physical RAM
usage across the machine peaked at 31.68 GiB of 31.72 GiB. Leave host
memory headroom; the GPU pool limit does not bound the CPU working set.

| Phase | Measured time |
| --- | ---: |
| Core proving, two shards | 0.467 s |
| CPU normalization, two shards | 41.611 s |
| Reduction | 16.891 s |
| Shrink | 7.970 s |
| Wrap setup | 58.859 s |
| Wrap | 226.106 s |
| Groth16 generation and verification | 100.152 s |

The 3-thread hybrid trial reached the 600 s limit. The original eager-key CUDA recursion
comparison hit the 5 GiB allocation limit during setup. These measurements
are from individual runs, not guarantees for other guests or systems.

### Isolate a single Normalize proof

Build `cargo build --release --locked -p sp1-gpu-perf --bin normalize-bench`.
Use the same bounded settings above, `RAYON_NUM_THREADS=10` and
`SP1_GPU_RECURSION=1`. For each trial, use a fresh process with one of
`SP1_GPU_POOL_MIB=5120` (default), `5376`, or `5632`. Larger pools leave less
room for allocations outside the pool. Keep a separate process-tree VRAM
guard and a finite timeout. A pool limit alone cannot enforce a process cap.

```powershell
$env:SP1_GPU_POOL_MIB = '5120'
$env:SP1_GPU_ALLOC_TRACE = '1'
./target/release/normalize-bench.exe > gpu.out 2> gpu.err
python sp1-gpu/scripts/normalize-report.py gpu.out gpu.err
./target/release/normalize-bench.exe --cpu > cpu.out 2> cpu.err
python sp1-gpu/scripts/normalize-report.py cpu.out cpu.err
```

Both modes generate the first core proof on CUDA for the same bundled guest
and input, verify it, then build one Normalize proof. The CPU mode changes
only Normalize. The verification-key membership check and independent proof
verification must pass before the success line appears. A verified single
shard is not a complete Groth16 proof. Compare setup-and-prove durations
separately from preparation and verification. Check exit status as well.

Allocation tracing reports pool counters, not total device usage. It incurs
overhead. The bounded allocator waits for queued frees and trims the current
pool once after an allocation failure, then retries the original request.
The bounded CUDA recursion server also builds compose and deferred keys
on demand rather than retaining every arity at startup.

### On-demand keys: initial measurements

RTX 4060 8 GiB, Windows, CUDA 12.8, 10 Rayon threads, two host buffers,
64 Mi-element threshold, CPU codeword offload and GPU recursion enabled.
One fresh process per row, allocation tracing on for standalone runs.
Both the core and Normalize proofs verified in each trial.

| Normalize backend | Pool MiB | Setup + prove | Verify | Peak dedicated MiB | Peak shared MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| CUDA | 5120 | 0.791 s | 0.033 s | 2073 | 1092 |
| CUDA | 5376 | 0.799 s | 0.036 s | 2073 | 1092 |
| CUDA | 5632 | 0.803 s | 0.032 s | 2073 | 1092 |
| CPU | 5120 | 20.261 s | 0.034 s | 1656 | 596 |

The smallest passing pool (5120 MiB) was also tested with
`SP1_GPU_CORE_MIELEMENTS=128`: the standalone CUDA Normalize trial verified in
0.785 s (setup + prove), peaking at 2105 MiB dedicated. Across the standalone
GPU allocation traces, each trial logged 9,388 pool allocations (45 at least
64 MiB, largest 832 MiB) with zero pool-pressure retries.

Using the 5120 MiB pool with allocation tracing disabled, the complete bundled
Fibonacci example verified at both core shard thresholds (single runs; memory
peaks sampled separately):

| Core threshold | Total elapsed | Proof interval | Peak dedicated MiB | Peak shared MiB | Peak system MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 Mi elements | 122.06 s | 114.18 s | 3294 | 2528 | 31499 |
| 128 Mi elements | 119.94 s | 112.07 s | 3263 | 3040 | 32471 |

The three 64 Mi standalone GPU timings differ by only 12 ms; this is not
evidence of a speed advantage for a particular pool size. These trials do not
isolate the effects of the allocator retry or caching changes individually.
