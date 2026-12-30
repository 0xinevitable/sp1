use std::sync::Arc;

use sp1_core_machine::riscv::RiscvAir;
use sp1_gpu_cudart::{cuda_memory_info, TaskScope};

use sp1_core_executor::{SP1CoreOpts, ELEMENT_THRESHOLD};
use sp1_gpu_shard_prover::CudaShardProver;
use sp1_hypercube::{prover::ProverSemaphore, InnerSC, Machine, MachineVerifier};
use sp1_primitives::{SP1Field, SP1GlobalContext};
use sp1_prover::{
    worker::SP1WorkerBuilder, CompressAir, ReadyWrapProverBuilder, SP1ProverComponents,
    CORE_LOG_STACKING_HEIGHT,
};

pub const RECURSION_TRACE_ALLOCATION: usize = 1 << 27;
pub const SHRINK_TRACE_ALLOCATION: usize = 1 << 25;

/// Taken from "Total number of Cells" when generating traces for wrap. Plus an extra 5%.
pub const WRAP_TRACE_ALLOCATION: usize = 85_376_340;

use crate::{
    new_cuda_prover, CudaProverCoreComponents, CudaProverRecursionComponents,
    SP1CudaProverComponents,
};

/// Each setup or proving call borrows one pinned buffer before it takes the GPU
/// permit. No call borrows a second one, so a single buffer serializes tracegen
/// per stage without changing the proof or shortening the buffer lifetime.
fn trace_buffer_count() -> usize {
    match std::env::var("SP1_GPU_TRACE_BUFFERS") {
        Err(std::env::VarError::NotPresent) => 4,
        Ok(value) => value
            .parse::<usize>()
            .ok()
            .filter(|n| (1..=4).contains(n))
            .expect("SP1_GPU_TRACE_BUFFERS must be an integer from 1 to 4"),
        Err(_) => panic!("invalid SP1_GPU_TRACE_BUFFERS encoding"),
    }
}

pub fn local_gpu_opts() -> SP1CoreOpts {
    let mut opts = SP1CoreOpts::default();

    let profile = std::env::var_os("SP1_GPU_MEMORY_PROFILE");
    let profile = profile.as_deref().map(|v| v.to_str().expect("invalid GPU profile encoding"));
    let (free, total) = cuda_memory_info().expect("query CUDA memory");
    let bounded = std::env::var("SP1_GPU_6G").as_deref() == Ok("1");
    let profile = if bounded { Some("low") } else { profile };
    let mut plan = crate::memory::plan(total, opts.full_size_shards, ELEMENT_THRESHOLD, profile)
        .unwrap_or_else(|reason| panic!("{reason} (CUDA total: {} MiB)", total >> 20));
    if bounded {
        // A large guest can require more than 32 Mi elements for its program
        // columns alone. Preserve the low profile's 64 Mi default.
        if let Ok(value) = std::env::var("SP1_GPU_CORE_MIELEMENTS") {
            let elements_mi = value
                .parse::<u64>()
                .ok()
                .filter(|v| (32..=128).contains(v))
                .expect("SP1_GPU_CORE_MIELEMENTS must be between 32 and 128");
            plan.elements = elements_mi << 20;
        }
        eprintln!("SP1_GPU_SHARD elements={} cycle_estimate={}", plan.elements, plan.shard_size);
    }
    if profile == Some("low") {
        tracing::warn!(
            free_mib = free >> 20,
            total_mib = total >> 20,
            "Experimental low-memory CUDA profile; proof generation may run out of memory"
        );
        opts.full_size_shards = false;
    }
    tracing::debug!(?plan, "CUDA core memory plan");
    opts.shard_size = plan.shard_size;
    opts.sharding_threshold.element_threshold = plan.elements;
    opts.global_dependencies_opt = true;
    opts.recompute_gkr_trace = plan.recompute;
    opts.drop_ldes = plan.drop_ldes;

    opts
}

/// Create a [SP1CudaProverWorkerBuilder] with a default machine.
pub async fn cuda_worker_builder(scope: TaskScope) -> SP1WorkerBuilder<SP1CudaProverComponents> {
    cuda_worker_builder_with_machine(scope, RiscvAir::machine()).await
}

pub async fn core_prover_and_verifier(
    scope: TaskScope,
    machine: Machine<SP1Field, RiscvAir<SP1Field>>,
) -> (
    CudaShardProver<SP1GlobalContext, CudaProverCoreComponents>,
    MachineVerifier<SP1GlobalContext, InnerSC<RiscvAir<SP1Field>>>,
) {
    let opts = local_gpu_opts();
    let num_elts =
        opts.sharding_threshold.element_threshold as usize + (1 << CORE_LOG_STACKING_HEIGHT);
    let core_verifier = SP1CudaProverComponents::core_verifier(machine);
    (
        new_cuda_prover(
            &core_verifier,
            num_elts,
            trace_buffer_count(),
            opts.recompute_gkr_trace,
            opts.drop_ldes,
            scope,
        )
        .await,
        core_verifier,
    )
}

pub async fn recursion_prover_and_verifier(
    scope: TaskScope,
) -> (
    CudaShardProver<SP1GlobalContext, CudaProverRecursionComponents>,
    MachineVerifier<SP1GlobalContext, InnerSC<CompressAir<SP1Field>>>,
) {
    let compact = std::env::var("SP1_GPU_6G").as_deref() == Ok("1");
    let recursion_verifier = SP1CudaProverComponents::compress_verifier();
    (
        new_cuda_prover(
            &recursion_verifier,
            RECURSION_TRACE_ALLOCATION,
            trace_buffer_count(),
            compact,
            compact,
            scope,
        )
        .await,
        recursion_verifier,
    )
}

fn log_cuda_memory(stage: &'static str) {
    if std::env::var_os("SP1_GPU_MEMORY_PROFILE").as_deref() == Some(std::ffi::OsStr::new("low")) {
        if let Ok((free, total)) = cuda_memory_info() {
            tracing::info!(stage, free_mib = free >> 20, total_mib = total >> 20, "CUDA memory");
        }
    }
}

/// Same as [`cuda_worker_builder`] but with a custom machine.
pub async fn cuda_worker_builder_with_machine(
    scope: TaskScope,
    machine: Machine<SP1Field, RiscvAir<SP1Field>>,
) -> SP1WorkerBuilder<SP1CudaProverComponents> {
    // Create a prover permits, assuming a single proof happens at a time.
    let prover_permits = ProverSemaphore::new(1);

    // Get the core options.
    let opts = local_gpu_opts();

    let core_prover = Arc::new(core_prover_and_verifier(scope.clone(), machine.clone()).await.0);
    log_cuda_memory("core");

    let buffers = trace_buffer_count();
    tracing::info!(buffers, "Pinned host trace buffers per CUDA prover");
    let recursion_prover = Arc::new(recursion_prover_and_verifier(scope.clone()).await.0);
    log_cuda_memory("recursion");

    let compact = std::env::var("SP1_GPU_6G").as_deref() == Ok("1");
    let shrink_verifier = SP1CudaProverComponents::shrink_verifier();
    let shrink_prover = Arc::new(
        new_cuda_prover(
            &shrink_verifier,
            SHRINK_TRACE_ALLOCATION,
            buffers,
            compact,
            compact,
            scope.clone(),
        )
        .await,
    );
    log_cuda_memory("shrink");

    let wrap_verifier = SP1CudaProverComponents::wrap_verifier();
    let wrap_prover = Arc::new(
        new_cuda_prover(
            &wrap_verifier,
            WRAP_TRACE_ALLOCATION,
            buffers,
            compact,
            compact,
            scope.clone(),
        )
        .await,
    );
    log_cuda_memory("wrap");

    let base_builder = SP1WorkerBuilder::new_with_machine(machine)
        .with_core_opts(opts)
        .with_core_air_prover(core_prover, prover_permits.clone())
        .with_compress_air_prover(recursion_prover, prover_permits.clone())
        .with_shrink_air_prover(shrink_prover, prover_permits.clone())
        .with_wrap_air_prover(ReadyWrapProverBuilder::new(wrap_prover), prover_permits);

    #[cfg(feature = "experimental")]
    {
        if cfg!(feature = "mprotect") {
            return base_builder.without_vk_verification();
        }
        if let Ok(setting) = std::env::var("WITHOUT_VK_VERIFICATION") {
            if setting == "1" || setting == "true" {
                return base_builder.without_vk_verification();
            }
        }
    }
    base_builder
}

/// GPU core shards only: the larger, fixed-size recursive traces never enter VRAM.
pub struct HybridComponents;

impl SP1ProverComponents for HybridComponents {
    type CoreProver = <SP1CudaProverComponents as SP1ProverComponents>::CoreProver;
    type RecursionProver =
        <sp1_prover::CpuSP1ProverComponents as SP1ProverComponents>::RecursionProver;
    type WrapProver = <sp1_prover::CpuSP1ProverComponents as SP1ProverComponents>::WrapProver;
    type WrapProverBuilder = ReadyWrapProverBuilder<Self>;
}

pub async fn hybrid_worker_builder(
    scope: TaskScope,
    machine: Machine<SP1Field, RiscvAir<SP1Field>>,
) -> SP1WorkerBuilder<HybridComponents> {
    use sp1_hypercube::prover::CpuShardProver;
    let opts = local_gpu_opts();
    let core = core_prover_and_verifier(scope, machine.clone()).await.0;
    let compress =
        CpuShardProver::new(HybridComponents::compress_verifier().shard_verifier().clone());
    let shrink = CpuShardProver::new(HybridComponents::shrink_verifier().shard_verifier().clone());
    let wrap = CpuShardProver::new(HybridComponents::wrap_verifier().shard_verifier().clone());
    let cpu = ProverSemaphore::new(1);
    eprintln!("SP1_GPU_BACKEND core=cuda recursion=cpu shrink=cpu wrap=cpu");
    SP1WorkerBuilder::<HybridComponents>::new_with_machine(machine)
        .with_core_opts(opts)
        .with_core_air_prover(Arc::new(core), ProverSemaphore::new(1))
        .with_compress_air_prover(Arc::new(compress), cpu.clone())
        .with_shrink_air_prover(Arc::new(shrink), cpu.clone())
        .with_wrap_air_prover(ReadyWrapProverBuilder::new(Arc::new(wrap)), cpu)
}
