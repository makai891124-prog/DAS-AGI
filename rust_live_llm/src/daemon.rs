//! 24-Hour Autonomous Continuous Running & Self-Update Consolidation Daemon.
//!
//! Runs continuously as a background Tokio loop:
//! - Replays stored user feedback samples prioritized by surprise/loss (Titans principle).
//! - Applies Lean-verified gated consolidation updates (`autonomous_24h_monotone_safety`).
//! - Persists JSONL telemetry (`state/daemon_telemetry.jsonl`) for 24-hour unattended operation.

use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::Mutex;
use tokio::time::{sleep, Duration};

use crate::online_ttt::FastWeightAdapter;
use crate::qwen_dynamic::DynamicQwen2Model;
use tokenizers::Tokenizer;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DaemonStatus {
    pub running: bool,
    pub interval_secs: u64,
    pub started_at: String,
    pub uptime_secs: u64,
    pub total_cycles: u64,
    pub consolidated_updates: u64,
    pub last_cycle_at: Option<String>,
    pub last_cycle_summary: String,
}

pub struct SharedEngine {
    pub model: DynamicQwen2Model,
    pub tokenizer: Tokenizer,
    pub adapter: FastWeightAdapter,
    pub total_tokens_generated: u64,
    pub last_tok_per_sec: f64,
}

pub struct AutonomousDaemon {
    pub enabled: Arc<AtomicBool>,
    pub interval_secs: Arc<AtomicU64>,
    pub total_cycles: Arc<AtomicU64>,
    pub consolidated_updates: Arc<AtomicU64>,
    pub started_unix: i64,
    pub started_at: String,
    pub last_cycle_at: Arc<Mutex<Option<String>>>,
    pub last_cycle_summary: Arc<Mutex<String>>,
    pub state_dir: PathBuf,
}

impl AutonomousDaemon {
    pub fn new(state_dir: PathBuf, interval_secs: u64, enabled: bool) -> Self {
        let now = Utc::now();
        Self {
            enabled: Arc::new(AtomicBool::new(enabled)),
            interval_secs: Arc::new(AtomicU64::new(interval_secs.max(5))),
            total_cycles: Arc::new(AtomicU64::new(0)),
            consolidated_updates: Arc::new(AtomicU64::new(0)),
            started_unix: now.timestamp(),
            started_at: now.to_rfc3339(),
            last_cycle_at: Arc::new(Mutex::new(None)),
            last_cycle_summary: Arc::new(Mutex::new("idle (awaiting feedback or cycle)".into())),
            state_dir,
        }
    }

    pub async fn status(&self) -> DaemonStatus {
        let now = Utc::now().timestamp();
        DaemonStatus {
            running: self.enabled.load(Ordering::Relaxed),
            interval_secs: self.interval_secs.load(Ordering::Relaxed),
            started_at: self.started_at.clone(),
            uptime_secs: (now - self.started_unix).max(0) as u64,
            total_cycles: self.total_cycles.load(Ordering::Relaxed),
            consolidated_updates: self.consolidated_updates.load(Ordering::Relaxed),
            last_cycle_at: self.last_cycle_at.lock().await.clone(),
            last_cycle_summary: self.last_cycle_summary.lock().await.clone(),
        }
    }

    /// Execute one gated consolidation cycle over the persisted feedback replay buffer.
    pub async fn run_one_cycle(&self, engine_lock: &Arc<Mutex<SharedEngine>>) -> String {
        let cycle_id = self.total_cycles.fetch_add(1, Ordering::Relaxed) + 1;
        let summary = {
            let mut eng = engine_lock.lock().await;
            let journal = eng.adapter.load_feedback_journal();
            let accepted_samples: Vec<_> = journal.into_iter().filter(|s| s.rating > 0).collect();

            if accepted_samples.is_empty() {
                format!(
                    "cycle #{cycle_id}: self-audit OK | quat_defect={:.2e} | fast_norm={:.3} | replay_buf=0",
                    eng.model.quat_mem.current_max_defect(),
                    eng.adapter.fast_norm()
                )
            } else {
                // Genuine Titans-style surprise-prioritized replay: pick entry with HIGHEST initial surprise (`loss_before`)!
                let sample = accepted_samples
                    .iter()
                    .max_by(|a, b| a.loss_before.partial_cmp(&b.loss_before).unwrap_or(std::cmp::Ordering::Equal))
                    .unwrap()
                    .clone();
                let prompt_fmt = format!(
                    "<|im_start|>system\nYou are a helpful local assistant with live adaptive weights.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                    sample.prompt
                );
                let p_enc = eng.tokenizer.encode(prompt_fmt, false);
                let t_enc = eng.tokenizer.encode(sample.target_response.clone(), false);
                match (p_enc, t_enc) {
                    (Ok(pe), Ok(te)) if !pe.get_ids().is_empty() && !te.get_ids().is_empty() => {
                        let p_ids = pe.get_ids().to_vec();
                        let t_ids: Vec<u32> = te.get_ids().iter().take(32).copied().collect();
                        match eng.model.extract_ttt_training_steps(&p_ids, &t_ids, 64) {
                            Ok(steps) => match eng.adapter.live_rewrite(
                                &steps,
                                1,
                                0.08,
                                4,
                                &format!("daemon_cycle_{cycle_id}"),
                            ) {
                                Ok(out) => {
                                    if out.accepted {
                                        self.consolidated_updates.fetch_add(1, Ordering::Relaxed);
                                    }
                                    format!(
                                        "cycle #{cycle_id}: replayed '{}' | loss {:.4} -> {:.4} | accepted={} | fast_norm={:.3}",
                                        sample.prompt.chars().take(28).collect::<String>(),
                                        out.loss_before,
                                        out.loss_after,
                                        out.accepted,
                                        out.fast_weight_norm
                                    )
                                }
                                Err(e) => format!("cycle #{cycle_id}: rewrite err: {e}"),
                            },
                            Err(e) => format!("cycle #{cycle_id}: forward err: {e}"),
                        }
                    }
                    _ => format!("cycle #{cycle_id}: tokenizer skipped empty sample"),
                }
            }
        };

        let ts = Utc::now().to_rfc3339();
        *self.last_cycle_at.lock().await = Some(ts.clone());
        *self.last_cycle_summary.lock().await = summary.clone();
        let _ = fs::create_dir_all(&self.state_dir);
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.state_dir.join("daemon_telemetry.jsonl"))
        {
            let _ = writeln!(
                f,
                "{}",
                serde_json::json!({
                    "timestamp": ts,
                    "cycle": cycle_id,
                    "summary": summary,
                })
            );
        }
        summary
    }

    #[allow(dead_code)]
    pub fn spawn(self: Arc<Self>, engine_lock: Arc<Mutex<SharedEngine>>) {
        tokio::spawn(async move {
            loop {
                let secs = self.interval_secs.load(Ordering::Relaxed).max(5);
                sleep(Duration::from_secs(secs)).await;
                if self.enabled.load(Ordering::Relaxed) {
                    let _ = self.run_one_cycle(&engine_lock).await;
                }
            }
        });
    }
}
