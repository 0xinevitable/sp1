#!/usr/bin/env bash
# Build the local GPU server and verify the stock Fibonacci Groth16 example.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ $(uname -sm) != "Linux x86_64" ]]; then
    echo "Requires Linux x86_64 with CUDA" >&2
    exit 1
fi
for tool in nvidia-smi nvcc cargo go protoc cmake; do
    command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }
done
if [[ -e /tmp/sp1-cuda-0.sock ]]; then
    echo "Device 0 socket already exists; check for a running server first" >&2
    exit 1
fi
nvidia-smi -i 0 --query-gpu=name,memory.free,memory.total --format=csv
out=$(mktemp -d /tmp/sp1-low.XXXXXXXX)
echo "Artifacts: $out"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"
export CUDA_VISIBLE_DEVICES=0
cargo build --release --locked --bin sp1-gpu-server
cargo build --release --manifest-path examples/fibonacci/script/Cargo.toml \
    --features sp1-sdk/cuda,sp1-sdk/native-gnark --bin groth16_bn254
export SP1_LOCAL_GPU_SERVER="$(realpath "$CARGO_TARGET_DIR/release/sp1-gpu-server")"
example=$(realpath "$CARGO_TARGET_DIR/release/groth16_bn254")
export SP1_GPU_MEMORY_PROFILE=low SP1_PROVER=cuda RUST_LOG=info
cd "$out"
nvidia-smi -i 0 --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -lms 200 >gpu.csv &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
"$example" 2>&1 | tee proof.log
grep -Fq 'Experimental low-memory CUDA profile' proof.log
grep -Fq 'successfully generated and verified proof' proof.log
test -s fibonacci-groth16.bin
echo "Verified CUDA proof: $out/fibonacci-groth16.bin"
