use std::{
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, OnceLock,
    },
    time::{Duration, Instant},
};

use crate::worker::TaskMetadata;

#[derive(Debug, Clone, Default)]
pub struct ProverMetrics {
    permit_ms: Arc<AtomicU64>,
    profile: Option<(u64, Instant)>,
}

impl ProverMetrics {
    pub fn new() -> Self {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        let enabled =
            ENABLED.get_or_init(|| std::env::var("SP1_GPU_PROFILE").as_deref() == Ok("1"));
        let profile = enabled.then(|| (NEXT_ID.fetch_add(1, Ordering::Relaxed), Instant::now()));
        Self { profile, ..Self::default() }
    }

    /// Normalization reuses the core shard ID and permit counter, but has its own queue.
    pub(super) fn requeue(&mut self) {
        if let Some((_, queued)) = &mut self.profile {
            *queued = Instant::now();
        }
    }

    pub(super) fn start(&self, stage: &'static str) -> ShardProfile {
        let mut profile = ShardProfile(self.profile.map(|(id, queued)| ProfileState {
            id,
            stage,
            queued,
            last: queued,
            phase: "queue",
        }));
        profile.phase("prepare");
        profile
    }

    pub fn gpu_ms(&self) -> u64 {
        self.permit_ms.load(Ordering::Relaxed)
    }

    pub fn increment_permit_time(&self, time: Duration) {
        let ms = time.as_millis() as u64;
        self.permit_ms.fetch_add(ms, Ordering::Relaxed);
    }

    pub fn to_metadata(&self) -> TaskMetadata {
        let gpu_ms = self.permit_ms.load(Ordering::Relaxed);
        TaskMetadata { gpu_ms: Some(gpu_ms) }
    }
}

/// Wall-clock intervals. Permit time includes host work and is not kernel time.
/// Process-local IDs avoid printing artifact IDs, program inputs or proof data.
pub(super) struct ShardProfile(Option<ProfileState>);

struct ProfileState {
    id: u64,
    stage: &'static str,
    queued: Instant,
    last: Instant,
    phase: &'static str,
}

impl ShardProfile {
    pub(super) fn phase(&mut self, next: &'static str) {
        if let Some(state) = &mut self.0 {
            state.log(next, 0);
        }
    }

    pub(super) fn finish(mut self, permit_ms: u64) {
        if let Some(mut state) = self.0.take() {
            state.log("end", permit_ms);
        }
    }
}

impl Drop for ShardProfile {
    fn drop(&mut self) {
        self.phase("aborted");
    }
}

impl ProfileState {
    fn log(&mut self, next: &'static str, permit_ms: u64) {
        use std::io::Write;
        let now = Instant::now();
        // Keep diagnostics independent of the tracing filter and tolerate closed stderr.
        let _ =
            writeln!(std::io::stderr().lock(),
            "SP1_GPU_PROFILE id={} stage={} phase={} elapsed_ms={} wall_ms={} next={} permit_ms={}",
            self.id, self.stage, self.phase, now.duration_since(self.last).as_millis(),
            now.duration_since(self.queued).as_millis(), next, permit_ms);
        self.phase = next;
        self.last = now;
    }
}
