//! One verified Fibonacci core shard and its Normalize proof, without shrink or wrap.
use std::{sync::Arc, time::Instant};

use clap::Parser;
use slop_algebra::AbstractField;
use sp1_core_executor::Program;
use sp1_core_machine::{io::SP1Stdin, riscv::RiscvAir, utils::generate_records};
use sp1_gpu_perf::FIBONACCI_ELF;
use sp1_gpu_prover::{core_prover_and_verifier, local_gpu_opts, recursion_prover_and_verifier};
use sp1_hypercube::{
    air::PROOF_NONCE_NUM_WORDS,
    inner_perm,
    prover::{shape_from_record, simple_prover, AirProver, ProverSemaphore},
    MachineProof, SP1PcsProofInner, SP1VerifyingKey, DIGEST_SIZE,
};
use sp1_primitives::{SP1ExtensionField, SP1Field, SP1GlobalContext};
use sp1_prover::{
    recursion::{recursive_verifier, RecursionVks},
    shapes::{SP1RecursionProofShape, DEFAULT_ARITY},
    worker::get_normalize_program,
    CpuSP1ProverComponents, SP1ProverComponents,
};
use sp1_recursion_circuit::{machine::SP1NormalizeWitnessValues, witness::Witnessable};
use sp1_recursion_compiler::config::InnerConfig;
use sp1_recursion_executor::Executor;

#[derive(Parser)]
struct Args {
    /// Run Normalize on CPU instead of CUDA. Core proving always uses CUDA.
    #[arg(long)]
    cpu: bool,
}

#[tokio::main]
#[allow(clippy::print_stdout)]
async fn main() {
    let args = Args::parse();
    assert_eq!(std::env::var("SP1_GPU_6G").as_deref(), Ok("1"), "set SP1_GPU_6G=1");
    sp1_gpu_cudart::install_bounded_pool();
    sp1_gpu_cudart::TaskPoolBuilder::new()
        .mem_release_threshold(0)
        .build_global()
        .expect("create bounded task pool");
    sp1_gpu_cudart::spawn(move |scope| async move {
        let backend = if args.cpu { "cpu" } else { "cuda" };
        let program = Arc::new(Program::from(FIBONACCI_ELF).expect("invalid Fibonacci ELF"));
        let mut stdin = SP1Stdin::new();
        stdin.write(&500u32);
        let (records, cycles) = generate_records::<SP1Field>(
            program.clone(), stdin, local_gpu_opts(), [0; PROOF_NONCE_NUM_WORDS],
        )
        .expect("Fibonacci execution failed");
        println!("normalize_backend={backend} cycles={cycles} records={} selected=0", records.len());
        let record = records.into_iter().next().expect("missing Fibonacci shard");
        let machine = RiscvAir::machine();
        let permits = ProverSemaphore::new(1);
        let (core, verifier) = core_prover_and_verifier(scope.clone(), machine.clone()).await;
        let shape = shape_from_record(&verifier, &record).expect("missing core shape");
        let start = Instant::now();
        let (vk, proof, _) = core.setup_and_prove_shard(program, record, None, permits.clone()).await;
        drop(core);
        let core_seconds = start.elapsed().as_secs_f64();
        let proof = MachineProof { shard_proofs: vec![proof] };
        verifier.verify(&vk, &proof).expect("invalid core proof");
        println!("core_verified=true core_seconds={core_seconds:.3}");

        let keys = RecursionVks::new(None, DEFAULT_ARITY, true);
        let start = Instant::now();
        let normalize = get_normalize_program(
            SP1VerifyingKey { vk: vk.clone() },
            &verifier,
            &recursive_verifier::<SP1GlobalContext, _, InnerConfig>(verifier.shard_verifier()),
            &shape,
            &SP1RecursionProofShape::retrieve_or_compute_reduce_shape(machine, DEFAULT_ARITY),
            None,
        );
        let mut record = {
            let witness: SP1NormalizeWitnessValues<SP1GlobalContext, SP1PcsProofInner> =
                SP1NormalizeWitnessValues {
                    vk,
                    shard_proofs: proof.shard_proofs,
                    // This benchmark verifies a single shard, not a complete reduction.
                    is_complete: false,
                    vk_root: keys.root(),
                    reconstruct_deferred_digest: [SP1Field::zero(); DIGEST_SIZE],
                    num_deferred_proofs: SP1Field::zero(),
                };
            let mut stream = Vec::new();
            Witnessable::<InnerConfig>::write(&witness, &mut stream);
            let mut executor = Executor::<SP1Field, SP1ExtensionField, _>::new(
                normalize.clone(), inner_perm(),
            );
            executor.witness_stream = stream.into();
            executor.run().expect("Normalize execution failed");
            executor.record
        };
        let verifier = CpuSP1ProverComponents::compress_verifier();
        verifier.machine().generate_dependencies(std::iter::once(&mut record), None);
        println!("normalize_prepare_seconds={:.3}", start.elapsed().as_secs_f64());

        let start = Instant::now();
        let (vk, proof) = if args.cpu {
            let prover = simple_prover(verifier.shard_verifier().clone());
            prover.setup_and_prove_shard(normalize, None, record).await
        } else {
            let (prover, _) = recursion_prover_and_verifier(scope).await;
            let (vk, proof, _) = prover.setup_and_prove_shard(normalize, record, None, permits).await;
            (vk, proof)
        };
        let seconds = start.elapsed().as_secs_f64();
        let verify_start = Instant::now();
        assert!(keys.contains(&vk), "unrecognized Normalize verification key");
        verifier.verify(&vk, &MachineProof { shard_proofs: vec![proof] })
            .expect("invalid Normalize proof");
        println!(
            "normalize_verified=true backend={backend} setup_and_prove_seconds={seconds:.3} verify_seconds={:.3}",
            verify_start.elapsed().as_secs_f64()
        );
    }).await.expect("CUDA task failed");
}
