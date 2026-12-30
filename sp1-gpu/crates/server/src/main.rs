#[cfg(not(target_env = "msvc"))]
use tikv_jemallocator::Jemalloc;

#[cfg(not(target_env = "msvc"))]
#[global_allocator]
static GLOBAL: Jemalloc = Jemalloc;

use clap::Parser;
use server::Server;
use sp1_gpu_cudart::run_in_place;

mod server;

#[derive(Debug, Parser)]
struct Args {
    #[clap(long)]
    version: bool,
}

#[tokio::main]
#[allow(clippy::print_stdout)]
async fn main() {
    tracing_subscriber::fmt::init();

    let args = Args::parse();

    if args.version {
        println!("{}", sp1_primitives::SP1_CRATE_VERSION);
        return;
    }

    let cuda_device_id = std::env::var("CUDA_VISIBLE_DEVICES")
        .expect("CUDA_VISIBLE_DEVICES must be set")
        .parse()
        .expect("Expected only one CUDA device as a u32");

    let bounded = std::env::var("SP1_GPU_6G").as_deref() == Ok("1");
    if bounded {
        // Reserve 1 GiB for the CUDA context, libraries and non-pool allocations.
        const LIMIT: usize = 5 << 30;
        // SAFETY: one server owns one visible device; no workers have started.
        unsafe {
            sp1_gpu_cudart::CudaError::result_from_ffi(
                sp1_gpu_cudart::sys::runtime::cuda_install_bounded_pool(LIMIT),
            )
            .expect("install bounded CUDA memory pool");
        }
        eprintln!("SP1_GPU_BUDGET pool_mib=5120 target_mib=6144");
    }
    if bounded || std::env::var("SP1_GPU_MEMORY_PROFILE").as_deref() == Ok("low") {
        // Let CUDA return unused pool pages at synchronization points. This is not
        // a hard limit on live allocations.
        sp1_gpu_cudart::TaskPoolBuilder::new()
            .mem_release_threshold(0)
            .build_global()
            .expect("initialize low-memory CUDA pool");
    }

    let server = Server { cuda_device_id };

    if let Err(e) = run_in_place(|scope| server.run(scope)).await.await {
        eprintln!("Error running server: {e}");
    }
}
