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

Install the SP1 toolchain, CUDA 12.8, Rust, Go, CMake, a C++ compiler and
protoc. From the repository root, for an Ada GPU on device 0:

```sh
CUDA_ARCHS=89 bash sp1-gpu/scripts/low-memory-smoke.sh
```

The script selects the locally built server with `SP1_LOCAL_GPU_SERVER`
(an absolute executable path), leaving any SDK-managed installation alone.
The low profile sets the CUDA pool release threshold to zero, so unused
pages can be returned at synchronization points. This can cost throughput.

The printed temporary directory contains a 200 ms GPU usage sample log,
the example output and, on success, the verified Fibonacci proof. The runner
requires the experimental profile log and successful SDK verification.
Review core, recursion, shrink and wrap setup messages alongside the samples.
Device usage includes other applications; short peaks may be missed.
