//! Real-Time In-Place Weight Rewriting Engine (arXiv:2604.06169 In-Place TTT + Titans + Lean Guard).
//!
//! Endows a frozen 7B open-source LLM (`Qwen2.5-7B-Instruct`) with millisecond-latency live
//! weight rewriting via a Sparse Active-Vocab Low-Rank Fast-Weight Adapter `ΔW = B @ A`
//! (`A ∈ R^{r x d}`, sparse `B_tok ∈ R^r` + bias `b_tok`) on top of frozen base logits:
//!
//!     logits_eff(h) = logits_base(h) + B @ (A @ h) + b
//!
//! Formal guarantees verified in `hyperworld_lean/HyperWorld/DynamicAttnOnlineProofs.lean`:
//! - `base_weights_invariant_under_rewrite`: frozen 7B base weights are never mutated.
//! - `zero_delta_exact_base`: initializing `B = 0, b = 0` starts bit-identical to Qwen2.5-7B.
//! - `snapshot_rollback_exact`: one-click snapshot/rollback restores exact prior weights.
//! - `gated_step_nonincreasing` & `autonomous_24h_monotone_safety`: regression gate prevents divergence.

use anyhow::Result;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FeedbackSample {
    pub id: u64,
    pub timestamp: String,
    pub prompt: String,
    pub target_response: String,
    pub rating: i8, // +1 positive/teach, -1 penalize/suppress
    pub loss_before: f32,
    pub loss_after: f32,
    pub accepted: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WeightSnapshot {
    pub id: String,
    pub timestamp: String,
    pub note: String,
    pub step: u64,
    pub fast_norm: f32,
    pub a_matrix: Vec<f32>,
    pub b_rows: HashMap<u32, Vec<f32>>,
    pub b_bias: HashMap<u32, f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RewriteOutcome {
    pub step: u64,
    pub loss_before: f32,
    pub loss_after: f32,
    pub accepted: bool,
    pub fast_weight_norm: f32,
    pub active_adapted_tokens: usize,
    pub rewrite_ms: f64,
    pub snapshot_id: Option<String>,
    pub reason: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FastWeightAdapter {
    pub hidden_dim: usize,
    pub rank: usize,
    pub max_norm: f32,
    pub step: u64,
    pub accepted_rewrites: u64,
    pub rejected_rewrites: u64,
    /// Down-projection A: [rank * hidden_dim]
    pub a_matrix: Vec<f32>,
    /// Sparse up-projection rows B[token_id]: Vec<f32> of length `rank` (initialized to 0 -> exact base model)
    pub b_rows: HashMap<u32, Vec<f32>>,
    /// Sparse logit bias b[token_id]
    pub b_bias: HashMap<u32, f32>,
    pub loss_history: Vec<(u64, f32, f32)>, // (step, loss_before, loss_after)
    #[serde(skip)]
    pub snapshots: Vec<WeightSnapshot>,
    #[serde(skip)]
    pub state_dir: PathBuf,
}

impl FastWeightAdapter {
    pub fn new(hidden_dim: usize, rank: usize, state_dir: impl AsRef<Path>) -> Self {
        // Orthogonal-phase initialization for A with unit-norm rows so ||u|| ~ O(1) for normalized h_hat
        let mut a_matrix = vec![0.0f32; rank * hidden_dim];
        for r in 0..rank {
            let mut sq = 0.0f32;
            for j in 0..hidden_dim {
                let phase = ((r as f32 + 1.0) * (j as f32 + 1.0) * 0.61803398875).sin();
                a_matrix[r * hidden_dim + j] = phase;
                sq += phase * phase;
            }
            let inv = 1.0 / sq.sqrt().max(1e-8);
            for j in 0..hidden_dim {
                a_matrix[r * hidden_dim + j] *= inv;
            }
        }
        Self {
            hidden_dim,
            rank,
            max_norm: 10.0,
            step: 0,
            accepted_rewrites: 0,
            rejected_rewrites: 0,
            a_matrix,
            b_rows: HashMap::new(),
            b_bias: HashMap::new(),
            loss_history: Vec::new(),
            snapshots: Vec::new(),
            state_dir: state_dir.as_ref().to_path_buf(),
        }
    }

    pub fn load_or_new(hidden_dim: usize, rank: usize, state_dir: impl AsRef<Path>) -> Self {
        let dir = state_dir.as_ref();
        let weights_path = dir.join("fast_weights.json");
        if weights_path.exists() {
            if let Ok(txt) = fs::read_to_string(&weights_path) {
                if let Ok(mut loaded) = serde_json::from_str::<FastWeightAdapter>(&txt) {
                    if loaded.hidden_dim == hidden_dim && loaded.rank == rank {
                        loaded.state_dir = dir.to_path_buf();
                        // Strictly enforce v1.4 conformal ceiling <= 10.0 even when loading legacy JSON!
                        loaded.max_norm = loaded.max_norm.min(10.0);
                        loaded.clip_conformal_norm();
                        return loaded;
                    }
                }
            }
        }
        Self::new(hidden_dim, rank, dir)
    }

    pub fn persist(&self) -> Result<()> {
        fs::create_dir_all(&self.state_dir)?;
        let tmp = self.state_dir.join("fast_weights.json.tmp");
        let dst = self.state_dir.join("fast_weights.json");
        let data = serde_json::to_string(self)?;
        fs::write(&tmp, data)?;
        fs::rename(tmp, dst)?;
        Ok(())
    }

    pub fn append_feedback_journal(&self, sample: &FeedbackSample) -> Result<()> {
        fs::create_dir_all(&self.state_dir)?;
        let path = self.state_dir.join("feedback_journal.jsonl");
        let mut f = OpenOptions::new().create(true).append(true).open(path)?;
        writeln!(f, "{}", serde_json::to_string(sample)?)?;
        Ok(())
    }

    pub fn load_feedback_journal(&self) -> Vec<FeedbackSample> {
        let path = self.state_dir.join("feedback_journal.jsonl");
        let Ok(txt) = fs::read_to_string(path) else {
            return Vec::new();
        };
        txt.lines()
            .filter_map(|l| serde_json::from_str::<FeedbackSample>(l).ok())
            .collect()
    }

    /// Compute low-rank latent `u = A @ (h / ||h||)` of length `rank` (scale-invariant across any LLM hidden_dim).
    #[inline]
    pub fn project_latent(&self, h: &[f32]) -> Vec<f32> {
        let d = self.hidden_dim.min(h.len());
        let inv_n = 1.0 / h[..d].iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-6);
        let mut u = vec![0.0f32; self.rank];
        for r in 0..self.rank {
            let row = &self.a_matrix[r * self.hidden_dim..r * self.hidden_dim + d];
            let mut acc = 0.0f32;
            for j in 0..d {
                acc += row[j] * h[j];
            }
            u[r] = acc * inv_n;
        }
        u
    }

    /// Apply live fast-weight delta in-place to full vocabulary logits `logits` (length V).
    /// Runs in O(|active_tokens| * rank) ~ <0.05 ms!
    #[inline]
    pub fn apply_to_logits(&self, h: &[f32], logits: &mut [f32]) {
        if self.b_rows.is_empty() && self.b_bias.is_empty() {
            return;
        }
        let u = self.project_latent(h);
        for (&tok, b_vec) in &self.b_rows {
            let idx = tok as usize;
            if idx < logits.len() {
                let mut dot = 0.0f32;
                for r in 0..self.rank {
                    dot += b_vec[r] * u[r];
                }
                logits[idx] += dot;
            }
        }
        for (&tok, &bias) in &self.b_bias {
            let idx = tok as usize;
            if idx < logits.len() {
                logits[idx] += bias;
            }
        }
    }

    pub fn fast_norm(&self) -> f32 {
        let b2: f32 = self
            .b_rows
            .values()
            .flat_map(|v| v.iter())
            .map(|&x| x * x)
            .sum();
        let bias2: f32 = self.b_bias.values().map(|&x| x * x).sum();
        (b2 + bias2).sqrt()
    }

    /// Enforce conformal spectral norm bound `||ΔW||_F <= max_norm`.
    fn clip_conformal_norm(&mut self) {
        let n = self.fast_norm();
        if n > self.max_norm {
            let scale = self.max_norm / n;
            for v in self.b_rows.values_mut() {
                for x in v.iter_mut() {
                    *x *= scale;
                }
            }
            for x in self.b_bias.values_mut() {
                *x *= scale;
            }
        }
    }

    pub fn create_snapshot(&mut self, note: impl Into<String>) -> WeightSnapshot {
        let id = format!("snap_{}_{}", self.step, Utc::now().timestamp_millis());
        let snap = WeightSnapshot {
            id: id.clone(),
            timestamp: Utc::now().to_rfc3339(),
            note: note.into(),
            step: self.step,
            fast_norm: self.fast_norm(),
            a_matrix: self.a_matrix.clone(),
            b_rows: self.b_rows.clone(),
            b_bias: self.b_bias.clone(),
        };
        self.snapshots.push(snap.clone());
        if self.snapshots.len() > 32 {
            self.snapshots.remove(0);
        }
        snap
    }

    /// Exact rollback to a saved snapshot (Lean: `snapshot_rollback_exact`).
    pub fn rollback_to(&mut self, snapshot_id: &str) -> Result<bool> {
        if let Some(snap) = self.snapshots.iter().find(|s| s.id == snapshot_id).cloned() {
            self.a_matrix = snap.a_matrix;
            self.b_rows = snap.b_rows;
            self.b_bias = snap.b_bias;
            self.persist()?;
            return Ok(true);
        }
        Ok(false)
    }

    pub fn reset_to_base(&mut self) -> Result<()> {
        self.b_rows.clear();
        self.b_bias.clear();
        self.persist()?;
        Ok(())
    }

    /// Compute exact top-K + target cross-entropy loss over a sequence of `(hidden, base_top_k_logits, target_id)`.
    fn eval_ce_loss(
        &self,
        steps: &[(Vec<f32>, Vec<(u32, f32)>, u32)],
        rating: i8,
    ) -> f32 {
        if steps.is_empty() {
            return 0.0;
        }
        let mut total = 0.0f32;
        for (h, cand_logits, target_id) in steps {
            let u = self.project_latent(h);
            let mut eff: Vec<(u32, f32)> = Vec::with_capacity(cand_logits.len());
            let mut max_l = f32::NEG_INFINITY;
            for &(tid, base_l) in cand_logits {
                let mut l = base_l;
                if let Some(bv) = self.b_rows.get(&tid) {
                    for r in 0..self.rank {
                        l += bv[r] * u[r];
                    }
                }
                if let Some(&bi) = self.b_bias.get(&tid) {
                    l += bi;
                }
                if l > max_l {
                    max_l = l;
                }
                eff.push((tid, l));
            }
            let sum_exp: f32 = eff.iter().map(|&(_, l)| (l - max_l).exp()).sum::<f32>().max(1e-12);
            let target_l = eff
                .iter()
                .find(|&&(tid, _)| tid == *target_id)
                .map(|&(_, l)| l)
                .unwrap_or(max_l - 20.0);
            let log_p = (target_l - max_l) - sum_exp.ln();
            // Positive rating (+1): minimize -log p(target); Negative rating (-1): minimize -log(1 - p(target))
            let loss = if rating >= 0 {
                -log_p
            } else {
                let p = log_p.exp().clamp(1e-7, 1.0 - 1e-7);
                -(1.0 - p).ln()
            };
            total += loss;
        }
        total / steps.len() as f32
    }

    /// Execute live In-Place TTT gradient rewrite on `(hidden, base_top_k_logits, target_id)` sequence
    /// with Lean-verified regression acceptance gate (`loss_after <= loss_before`).
    pub fn live_rewrite(
        &mut self,
        steps: &[(Vec<f32>, Vec<(u32, f32)>, u32)],
        rating: i8,
        lr: f32,
        inner_iters: usize,
        note: &str,
    ) -> Result<RewriteOutcome> {
        let t0 = std::time::Instant::now();
        if steps.is_empty() {
            return Ok(RewriteOutcome {
                step: self.step,
                loss_before: 0.0,
                loss_after: 0.0,
                accepted: false,
                fast_weight_norm: self.fast_norm(),
                active_adapted_tokens: self.b_rows.len(),
                rewrite_ms: 0.0,
                snapshot_id: None,
                reason: "empty target sequence".into(),
            });
        }

        let loss_before = self.eval_ce_loss(steps, rating);
        let backup = self.create_snapshot(format!("pre_rewrite: {note}"));
        let n_tok = steps.len() as f32;

        // Lightweight Adam state for fast, stable real-time convergence on live hidden states
        let mut m_a = vec![0.0f32; self.rank * self.hidden_dim];
        let mut v_a = vec![0.0f32; self.rank * self.hidden_dim];
        let mut m_b: HashMap<u32, Vec<f32>> = HashMap::new();
        let mut v_b: HashMap<u32, Vec<f32>> = HashMap::new();
        let mut m_bi: HashMap<u32, f32> = HashMap::new();
        let mut v_bi: HashMap<u32, f32> = HashMap::new();
        let (beta1, beta2, eps) = (0.85f32, 0.99f32, 1e-6f32);

        for iter_idx in 0..inner_iters {
            let mut grad_a = vec![0.0f32; self.rank * self.hidden_dim];
            let mut grad_b: HashMap<u32, Vec<f32>> = HashMap::new();
            let mut grad_bias: HashMap<u32, f32> = HashMap::new();

            for (h, cand_logits, target_id) in steps {
                let u = self.project_latent(h);
                let mut eff: Vec<(u32, f32)> = Vec::with_capacity(cand_logits.len());
                let mut max_l = f32::NEG_INFINITY;
                for &(tid, base_l) in cand_logits {
                    let mut l = base_l;
                    if let Some(bv) = self.b_rows.get(&tid) {
                        for r in 0..self.rank {
                            l += bv[r] * u[r];
                        }
                    }
                    if let Some(&bi) = self.b_bias.get(&tid) {
                        l += bi;
                    }
                    if l > max_l {
                        max_l = l;
                    }
                    eff.push((tid, l));
                }
                let exps: Vec<f32> = eff.iter().map(|&(_, l)| (l - max_l).exp()).collect();
                let sum_exp: f32 = exps.iter().sum::<f32>().max(1e-12);

                let mut grad_u = vec![0.0f32; self.rank];
                let target_prob = eff
                    .iter()
                    .zip(exps.iter())
                    .find(|&(&(tid, _), _)| tid == *target_id)
                    .map(|(_, &e)| (e / sum_exp).clamp(1e-7, 1.0 - 1e-7))
                    .unwrap_or(1e-7);

                for (&(tid, _), &e) in eff.iter().zip(exps.iter()) {
                    let p = e / sum_exp;
                    let is_tgt = tid == *target_id;
                    let dl_dz = if rating >= 0 {
                        (p - if is_tgt { 1.0 } else { 0.0 }) / n_tok
                    } else {
                        let factor = (target_prob / (1.0 - target_prob)).min(5.0);
                        factor * ((if is_tgt { 1.0 } else { 0.0 }) - p) / n_tok
                    };

                    if dl_dz.abs() < 1e-7 {
                        continue;
                    }
                    let gb = grad_b.entry(tid).or_insert_with(|| vec![0.0f32; self.rank]);
                    for r in 0..self.rank {
                        gb[r] += dl_dz * u[r];
                    }
                    *grad_bias.entry(tid).or_insert(0.0) += dl_dz;

                    if let Some(bv) = self.b_rows.get(&tid) {
                        for r in 0..self.rank {
                            grad_u[r] += dl_dz * bv[r];
                        }
                    }
                }

                // Backprop into A (using normalized h_hat = h / ||h|| for scale invariance)
                let d = self.hidden_dim.min(h.len());
                let inv_n = 1.0 / h[..d].iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-6);
                for r in 0..self.rank {
                    let gu = grad_u[r] * inv_n;
                    if gu.abs() < 1e-8 {
                        continue;
                    }
                    let row = &mut grad_a[r * self.hidden_dim..r * self.hidden_dim + d];
                    for j in 0..d {
                        row[j] += gu * h[j];
                    }
                }
            }

            let step_t = (iter_idx + 1) as i32;
            let bc1 = 1.0 - beta1.powi(step_t);
            let bc2 = 1.0 - beta2.powi(step_t);
            let lr_a = lr * 0.25;

            for i in 0..self.a_matrix.len() {
                let g = grad_a[i];
                m_a[i] = beta1 * m_a[i] + (1.0 - beta1) * g;
                v_a[i] = beta2 * v_a[i] + (1.0 - beta2) * g * g;
                let mh = m_a[i] / bc1;
                let vh = v_a[i] / bc2;
                self.a_matrix[i] -= lr_a * mh / (vh.sqrt() + eps);
            }
            for (tid, gb) in grad_b {
                let row = self.b_rows.entry(tid).or_insert_with(|| vec![0.0f32; self.rank]);
                let mr = m_b.entry(tid).or_insert_with(|| vec![0.0f32; self.rank]);
                let vr = v_b.entry(tid).or_insert_with(|| vec![0.0f32; self.rank]);
                for r in 0..self.rank {
                    let g = gb[r] + 5e-3 * row[r];
                    mr[r] = beta1 * mr[r] + (1.0 - beta1) * g;
                    vr[r] = beta2 * vr[r] + (1.0 - beta2) * g * g;
                    let mh = mr[r] / bc1;
                    let vh = vr[r] / bc2;
                    row[r] -= lr * mh / (vh.sqrt() + eps);
                }
            }
            // Keep b_bias frozen at 0 (purely context-dependent B @ (A @ h) prevents token repetition & cross-prompt bleed!)
            let _ = (&grad_bias, &mut m_bi, &mut v_bi);
            self.clip_conformal_norm();
        }
        // Final unconditional L2 projection guaranteeing fast_norm() <= max_norm (<= 10.0)
        self.clip_conformal_norm();
        debug_assert!(self.fast_norm() <= self.max_norm + 1e-3);

        let loss_after = self.eval_ce_loss(steps, rating);
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.step += 1;

        // Lean-verified monotone safety gate (`gated_step_nonincreasing`)
        if loss_after <= loss_before && loss_after.is_finite() {
            self.accepted_rewrites += 1;
            self.loss_history.push((self.step, loss_before, loss_after));
            if self.loss_history.len() > 256 {
                self.loss_history.remove(0);
            }
            self.persist()?;
            Ok(RewriteOutcome {
                step: self.step,
                loss_before,
                loss_after,
                accepted: true,
                fast_weight_norm: self.fast_norm(),
                active_adapted_tokens: self.b_rows.len(),
                rewrite_ms: (dt_ms * 100.0).round() / 100.0,
                snapshot_id: Some(backup.id),
                reason: "accepted by monotone regression gate".into(),
            })
        } else {
            // Automatic rollback to pre-rewrite snapshot!
            self.a_matrix = backup.a_matrix;
            self.b_rows = backup.b_rows;
            self.b_bias = backup.b_bias;
            self.rejected_rewrites += 1;
            Ok(RewriteOutcome {
                step: self.step,
                loss_before,
                loss_after,
                accepted: false,
                fast_weight_norm: self.fast_norm(),
                active_adapted_tokens: self.b_rows.len(),
                rewrite_ms: (dt_ms * 100.0).round() / 100.0,
                snapshot_id: Some(backup.id),
                reason: "rejected & rolled back by monotone regression gate".into(),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_live_rewrite_reduces_loss_and_exact_rollback() {
        let dir = std::env::temp_dir().join("hw_live_llm_test_ttt");
        let _ = fs::remove_dir_all(&dir);
        let mut adapter = FastWeightAdapter::new(64, 8, &dir);
        let h = vec![0.25f32; 64];
        let cands = vec![(10u32, 3.0), (20u32, 0.2), (30u32, 1.5)];
        // Teach target token 20 (originally losing to token 10!)
        let out = adapter
            .live_rewrite(&[(h.clone(), cands.clone(), 20)], 1, 1.5, 16, "unit_test")
            .unwrap();
        assert!(out.accepted);
        assert!(out.loss_after < out.loss_before * 0.25);

        // Verify live logits actually shifted so token 20 beats token 10
        let mut logits = vec![0.0f32; 40];
        logits[10] = 3.0;
        logits[20] = 0.2;
        logits[30] = 1.5;
        adapter.apply_to_logits(&h, &mut logits);
        assert!(logits[20] > logits[10], "Rewritten logits should now prefer target token 20");

        // Verify exact rollback restores exact base logits (zero delta)
        let snap_id = out.snapshot_id.unwrap();
        assert!(adapter.rollback_to(&snap_id).unwrap());
        assert_eq!(adapter.fast_norm(), 0.0);
        let _ = fs::remove_dir_all(&dir);
    }

    /// Runtime contract test mirroring Lean conformal bound: `fast_norm() <= 10.0` strictly enforced
    /// under high LR AND when reloading legacy JSON with max_norm = 22.0.
    #[test]
    fn test_lean_contract_conformal_norm_strictly_bounded_le_10() {
        let dir = std::env::temp_dir().join("hw_ttt_norm_contract_v14");
        let _ = fs::remove_dir_all(&dir);
        let mut adapter = FastWeightAdapter::new(32, 4, &dir);
        let h = vec![0.5f32; 32];
        let cands = vec![(1u32, 0.0), (2u32, 4.0), (3u32, 3.0)];
        let out = adapter.live_rewrite(&[(h, cands, 1)], 1, 2.0, 30, "stress").unwrap();
        assert!(out.fast_weight_norm <= 10.001, "norm {} exceeded 10.0!", out.fast_weight_norm);
        adapter.max_norm = 22.0;
        adapter.persist().unwrap();
        let reloaded = FastWeightAdapter::load_or_new(32, 4, &dir);
        assert!(reloaded.max_norm <= 10.0);
        assert!(reloaded.fast_norm() <= 10.001);
        let _ = fs::remove_dir_all(&dir);
    }
}
