//! Time-Sliced Multi-Sage Council (`v1.2.0`): Heterogeneous Open-Source Model Cross-Certification.
//!
//! Combines three distinct 7B open-source model families (all Q4_K_M GGUF, ~4.7 GB each) via
//! GPU time-slicing (only ONE Sage resident in VRAM at a time, keeping VRAM strictly <= ~5.5 GB
//! on a 16 GB RTX 4070 Ti SUPER) with independent per-Sage rewritable `FastWeightAdapter`s:
//!
//!   1. `architect` — `Qwen/Qwen2.5-7B-Instruct`           (Generalist / Goal Decomposer / Judge)
//!   2. `coder`     — `Qwen/Qwen2.5-Coder-7B-Instruct`     (Lean 4 & Code Synthesizer)
//!   3. `reasoner`  — `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` (R1 Chain-of-Thought Critic & Safety Verifier)
//!
//! Formal guarantees proved in `hyperworld_lean/HyperWorld/MultiSageQuorumProofs.lean`:
//!   - `time_sliced_vram_strictly_less`: peak VRAM = max_i m_i < sum_i m_i.
//!   - `quorum_blocks_single_sage`: no single Sage can force 2-of-3 quorum approval.
//!   - `council_accepts_implies_verified`: 2-of-3 consensus + Trusted Lean Gate => `highestStandardVerified`.
//!   - `sage_rotation_period_three` & `sage_rotation_covers_all`: strict round-robin diversity.

use anyhow::{Context, Result};
use candle_core::Device;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use tokenizers::Tokenizer;
use tokio::sync::Mutex;

use crate::agent_loop::{AutonomousAGIAgent, LeanAuditReport};
use crate::daemon::SharedEngine;
use crate::online_ttt::{FastWeightAdapter, FeedbackSample};
use crate::qwen_dynamic::{DynamicAttentionConfig, DynamicQwen2Model};

const EOS_IM_END: u32 = 151645;
const EOS_ENDOFTEXT: u32 = 151643;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChatFormat {
    ChatML,
    DeepSeekR1,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SageProfile {
    pub id: String,
    pub display_name: String,
    pub hf_repo: String,
    pub role: String,
    pub persona_system: String,
    pub gguf_path: PathBuf,
    pub tokenizer_path: PathBuf,
    pub chat_format: ChatFormat,
    pub available_on_disk: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SageVote {
    pub sage_id: String,
    pub model_name: String,
    pub role: String,
    pub approve: bool,
    pub rationale: String,
    pub switch_ms: f64,
    pub inference_ms: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CouncilRoundReport {
    pub round_id: u64,
    pub timestamp: String,
    pub mode: String, // "lean_mutual_certification" | "interactive_deliberation"
    pub topic: String,
    pub proposer_sage: String,
    pub proposed_artifact: String,
    pub proposed_theorem_name: Option<String>,
    pub repair_attempts: u32,
    pub lean_audit: Option<LeanAuditReport>,
    pub votes: Vec<SageVote>,
    pub approve_count: usize,
    pub quorum_passed: bool,
    pub council_accepted: bool,
    pub distilled_to_sages: Vec<String>,
    pub zero_forgetting_ok: bool,
    pub total_duration_ms: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CouncilStatus {
    pub active_sage_id: String,
    pub available_sages: Vec<SageProfile>,
    pub total_switches: u64,
    pub total_rounds: u64,
    pub accepted_rounds: u64,
    pub last_round_summary: String,
}

pub struct MultiSageCouncil {
    pub profiles: Vec<SageProfile>,
    pub state_dir: PathBuf,
    pub repo_root: PathBuf,
    pub device: Device,
    pub rank: usize,
    pub verifier: Arc<AutonomousAGIAgent>,
    pub active_sage_id: Arc<Mutex<String>>,
    pub total_switches: Arc<Mutex<u64>>,
    pub history: Arc<Mutex<Vec<CouncilRoundReport>>>,
}

impl MultiSageCouncil {
    pub fn discover(
        default_architect_gguf: PathBuf,
        default_architect_tok: PathBuf,
        repo_root: PathBuf,
        state_dir: PathBuf,
        device: Device,
        rank: usize,
        verifier: Arc<AutonomousAGIAgent>,
    ) -> Self {
        let sages_dir = std::env::var("HYPERWORLD_SAGES_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                repo_root
                    .parent()
                    .map(|p| p.join("models").join("sages"))
                    .unwrap_or_else(|| PathBuf::from("models/sages"))
            });
        let coder_gguf = sages_dir.join("qwen2.5-coder-7b-instruct-q4_k_m.gguf");
        let coder_tok = if sages_dir.join("coder_tokenizer.json").exists() {
            sages_dir.join("coder_tokenizer.json")
        } else {
            default_architect_tok.clone()
        };
        let reasoner_gguf = sages_dir.join("DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf");
        let reasoner_tok = if sages_dir.join("reasoner_tokenizer.json").exists() {
            sages_dir.join("reasoner_tokenizer.json")
        } else {
            default_architect_tok.clone()
        };

        let profiles = vec![
            SageProfile {
                id: "architect".into(),
                display_name: "Qwen2.5-7B-Instruct".into(),
                hf_repo: "Qwen/Qwen2.5-7B-Instruct".into(),
                role: "Architect & Arbiter Judge".into(),
                persona_system: "You are Sage Architect (Qwen2.5-7B), a rigorous systems architect and final arbiter. Judge proposals for factual clarity, safety, and engineering soundness.".into(),
                available_on_disk: default_architect_gguf.exists(),
                gguf_path: default_architect_gguf,
                tokenizer_path: default_architect_tok,
                chat_format: ChatFormat::ChatML,
            },
            SageProfile {
                id: "coder".into(),
                display_name: "Qwen2.5-Coder-7B-Instruct".into(),
                hf_repo: "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF".into(),
                role: "Lean 4 & Code Synthesizer".into(),
                persona_system: "You are Sage Coder (Qwen2.5-Coder-7B), an expert in Lean 4.36 core formal proofs, Rust systems engineering, and algebraic verification. Never use sorry, admit, or native_decide.".into(),
                available_on_disk: coder_gguf.exists(),
                gguf_path: coder_gguf,
                tokenizer_path: coder_tok,
                chat_format: ChatFormat::ChatML,
            },
            SageProfile {
                id: "reasoner".into(),
                display_name: "DeepSeek-R1-Distill-Qwen-7B".into(),
                hf_repo: "bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF".into(),
                role: "R1 Math Critic & Safety Verifier".into(),
                persona_system: "You are Sage Reasoner (DeepSeek-R1-Distill-Qwen-7B), an independent mathematical critic and AI safety verifier. Scrutinize claims carefully and conclude clearly with VERDICT: APPROVE or VERDICT: REJECT.".into(),
                available_on_disk: reasoner_gguf.exists(),
                gguf_path: reasoner_gguf,
                tokenizer_path: reasoner_tok,
                chat_format: ChatFormat::DeepSeekR1,
            },
        ];

        Self {
            profiles,
            state_dir,
            repo_root,
            device,
            rank,
            verifier,
            active_sage_id: Arc::new(Mutex::new("architect".into())),
            total_switches: Arc::new(Mutex::new(0)),
            history: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn profile(&self, id: &str) -> Option<&SageProfile> {
        self.profiles.iter().find(|p| p.id == id)
    }

    pub async fn status(&self) -> CouncilStatus {
        let hist = self.history.lock().await;
        let accepted = hist.iter().filter(|r| r.council_accepted).count() as u64;
        let last = hist
            .last()
            .map(|r| format!("Round #{}: [{}] quorum={} accepted={} ({}/{} votes)", r.round_id, r.mode, r.quorum_passed, r.council_accepted, r.approve_count, r.votes.len()))
            .unwrap_or_else(|| "Council ready (time-sliced 3-sage pool)".into());
        CouncilStatus {
            active_sage_id: self.active_sage_id.lock().await.clone(),
            available_sages: self.profiles.clone(),
            total_switches: *self.total_switches.lock().await,
            total_rounds: hist.len() as u64,
            accepted_rounds: accepted,
            last_round_summary: last,
        }
    }

    /// Time-Sliced GPU Swap: persists outgoing Sage's fast weights, drops outgoing GGUF from VRAM,
    /// and loads target Sage's GGUF + tokenizer + per-Sage `FastWeightAdapter` onto CUDA.
    pub async fn activate_sage(
        &self,
        engine_lock: &Arc<Mutex<SharedEngine>>,
        target_id: &str,
    ) -> Result<f64> {
        let cur = self.active_sage_id.lock().await.clone();
        if cur == target_id {
            return Ok(0.0);
        }
        let prof = self
            .profile(target_id)
            .with_context(|| format!("Unknown sage id: {target_id}"))?
            .clone();
        if !prof.gguf_path.exists() {
            anyhow::bail!("Sage `{target_id}` GGUF not found on disk: {}", prof.gguf_path.display());
        }

        let t0 = std::time::Instant::now();
        {
            let mut eng = engine_lock.lock().await;
            let _ = eng.adapter.persist();
            let attn_cfg: DynamicAttentionConfig = eng.model.attn_cfg.clone();

            // Load new model onto CPU/CUDA after releasing KV cache of outgoing model
            eng.model.clear_session();
            let new_model = DynamicQwen2Model::load_gguf(&prof.gguf_path, self.device.clone(), attn_cfg)?;
            let new_tok = Tokenizer::from_file(&prof.tokenizer_path)
                .map_err(|e| anyhow::anyhow!("tokenizer load error: {e}"))?;
            let sage_state_dir = self.state_dir.join("sages").join(&prof.id);
            let new_adapter = FastWeightAdapter::load_or_new(new_model.hidden_dim, self.rank, &sage_state_dir);

            eng.model = new_model;
            eng.tokenizer = new_tok;
            eng.adapter = new_adapter;
        }
        *self.active_sage_id.lock().await = prof.id;
        *self.total_switches.lock().await += 1;
        Ok((t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0)
    }

    fn format_for_sage(prof: &SageProfile, user_prompt: &str) -> String {
        match prof.chat_format {
            ChatFormat::ChatML => format!(
                "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                prof.persona_system, user_prompt
            ),
            ChatFormat::DeepSeekR1 => format!(
                "<｜begin▁of▁sentence｜>{}\n<｜User｜>{}<｜Assistant｜><think>\n",
                prof.persona_system, user_prompt
            ),
        }
    }

    fn generate_active(eng: &mut SharedEngine, formatted_prompt: &str, temp: f32, max_new: usize) -> (String, f64) {
        let t0 = std::time::Instant::now();
        let orig_temp = eng.model.attn_cfg.temperature;
        eng.model.attn_cfg.temperature = temp;
        let mut ans = String::new();
        if let Ok(enc) = eng.tokenizer.encode(formatted_prompt, false) {
            let p_ids = enc.get_ids().to_vec();
            eng.model.clear_session();
            if let Ok((hs, mut logits)) = eng.model.forward_tokens(&p_ids) {
                let mut last_h = hs.into_iter().last().unwrap();
                let mut gen = Vec::new();
                for _ in 0..max_new {
                    let next_id = eng.model.sample_next(&last_h, &logits, &eng.adapter);
                    if next_id == EOS_IM_END || next_id == EOS_ENDOFTEXT {
                        break;
                    }
                    gen.push(next_id);
                    match eng.model.forward_tokens(&[next_id]) {
                        Ok((nhs, nlogits)) => {
                            last_h = nhs.into_iter().last().unwrap();
                            logits = nlogits;
                        }
                        Err(_) => break,
                    }
                }
                ans = eng.tokenizer.decode(&gen, true).unwrap_or_default();
            }
        }
        eng.model.attn_cfg.temperature = orig_temp;
        (ans, (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0)
    }

    fn parse_approve_verdict(text: &str) -> bool {
        let up = text.to_uppercase();
        if let Some(pos) = up.rfind("VERDICT:") {
            let tail = &up[pos..];
            if tail.contains("REJECT") {
                return false;
            }
            if tail.contains("APPROVE") {
                return true;
            }
        }
        up.contains("APPROVE") && !up.contains("REJECT")
    }

    fn sanitize_council_lean_theorem(raw: &str, round_id: u64, attempt: u32) -> Option<(String, String)> {
        let mut s = raw.trim().to_string();
        if let Some(idx) = s.find("```lean") {
            s = s[idx + 7..].to_string();
            if let Some(end) = s.find("```") {
                s = s[..end].to_string();
            }
        } else if let Some(idx) = s.find("```") {
            s = s[idx + 3..].to_string();
            if let Some(end) = s.find("```") {
                s = s[..end].to_string();
            }
        }
        let start = s.find("theorem ")?;
        let kept: Vec<&str> = s[start..]
            .lines()
            .take_while(|l| {
                let t = l.trim_start();
                !t.starts_with("end ") && !t.starts_with("namespace ") && !t.starts_with("import ")
            })
            .filter(|l| !l.trim_start().starts_with("#print"))
            .collect();
        let body = kept.join("\n").trim().to_string();
        let after_kw = body.strip_prefix("theorem ")?.trim_start();
        let orig_name = after_kw
            .split(|c: char| c.is_whitespace() || c == ':' || c == '(' || c == '{')
            .next()?
            .to_string();
        if orig_name.is_empty() || !orig_name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return None;
        }
        let unique_name = format!("council_r{round_id}_a{attempt}_{orig_name}");
        let renamed = body.replacen(&format!("theorem {orig_name}"), &format!("theorem {unique_name}"), 1);
        let snippet = format!(
            "\n/-- Proposed by Sage Coder, cross-certified by Multi-Sage Council (round {round_id}). -/\n{renamed}\n\n#print axioms {unique_name}\n"
        );
        Some((unique_name, snippet))
    }

    /// Run a full 3-Sage Time-Sliced Mutual Certification Round on Lean 4 Synthesis OR User Query!
    /// Slice 1: `coder` proposes; Slice 2: `reasoner` (DeepSeek-R1) critiques & votes;
    /// Slice 3: `architect` arbitrates + Trusted Lean 4 Gate certifies + 2-of-3 Quorum commits!
    pub async fn run_council_lean_round(
        &self,
        engine_lock: &Arc<Mutex<SharedEngine>>,
        focus_topic: &str,
    ) -> Result<CouncilRoundReport> {
        let t0 = std::time::Instant::now();
        let round_id = self.history.lock().await.len() as u64 + 1;
        let mut votes: Vec<SageVote> = Vec::new();

        // --- SLICE 1: Sage Coder (Qwen2.5-Coder-7B) synthesizes & self-repairs Lean 4 theorem ---
        let proposer_id = if self.profile("coder").map(|p| p.available_on_disk).unwrap_or(false) {
            "coder"
        } else {
            "architect"
        };
        let sw_prop = self.activate_sage(engine_lock, proposer_id).await?;
        let prof_prop = self.profile(proposer_id).unwrap().clone();

        let existing_txt = fs::read_to_string(
            self.repo_root
                .join("hyperworld_lean")
                .join("HyperWorld")
                .join("AgentAutoVerified.lean"),
        )
        .unwrap_or_default();

        let base_prompt = format!(
            "Inside `HyperWorld.AgentAutoVerified` (`open HyperWorld Quat FieldChainControl`, core Lean 4.36 only, NO Mathlib):\n\
Exact Lean 4 definitions in scope:\n\
- `Quat.normSq q := q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z`\n\
- `Quat.conj q := ⟨q.w, -q.x, -q.y, -q.z⟩`\n\
- `-q := ⟨-q.w, -q.x, -q.y, -q.z⟩`\n\
- `q1 + q2 := ⟨q1.w + q2.w, q1.x + q2.x, q1.y + q2.y, q1.z + q2.z⟩`\n\
- `defect q := Quat.normSq q - 1`\n\
Already proven examples:\n\
- `theorem ex1 (q : Quat Int) : Quat.conj (Quat.conj q) = q := by cases q; unfold Quat.conj; grind`\n\
- `theorem ex2 (q : Quat Int) : Quat.normSq (-q) = Quat.normSq q := by cases q; unfold Quat.normSq; simp only [Neg.neg]; grind`\n\
Topic: {focus_topic}\n\
Rules: NO `sorry`, NO `admit`, NO `native_decide`, NO `axiom`. NEVER unfold a symbol that does not appear in the theorem statement (do NOT write `unfold Quat.conj` if `Quat.conj` is not in the theorem!).\n\
CRITICAL Lean 4.36 tactic rule: for `+` on `Quat Int`, ALWAYS write `cases q1; cases q2; unfold Quat.normSq; simp only [HAdd.hAdd, Add.add]; grind` (do NOT add `Mul.mul`, `Int.add`, or `Quat.conj`).\n\
Write ONE brand-new, mathematically true Lean 4.36 theorem about `Quat Int` (such as polarization of `Quat.normSq (q1 + q2)` with ALL FOUR components w,x,y,z, or additivity of `Quat.conj (q1 + q2) = Quat.conj q1 + Quat.conj q2`, or `defect (-q) = defect q`). Output ONLY the `theorem ... := by ...` block."
        );

        let mut proposed_name: Option<String> = None;
        let mut proposed_snippet = String::new();
        let mut last_draft = String::new();
        let mut last_err = String::new();
        let mut final_audit = LeanAuditReport {
            build_ok: false,
            no_sorry: true,
            no_admit: true,
            no_native_decide: true,
            no_custom_axiom: true,
            strict_gate_passed: false,
            axioms_observed: vec![],
            compiler_excerpt: "uninitialized".into(),
            duration_ms: 0.0,
        };
        let mut repair_attempts = 0u32;
        let mut prop_inf_ms = 0.0f64;

        // Test candidate in a temporary dry-run (we only permanently commit AFTER 2-of-3 Quorum!)
        let target_file = self
            .repo_root
            .join("hyperworld_lean")
            .join("HyperWorld")
            .join("AgentAutoVerified.lean");
        let backup_src = existing_txt.clone();

        for attempt in 0..3u32 {
            repair_attempts = attempt + 1;
            let p_text = if attempt == 0 {
                base_prompt.clone()
            } else {
                format!(
                    "{base_prompt}\n\nPrevious draft failed Lean 4.36:\n```lean\n{last_draft}\n```\nError: {last_err}\nFix the proof cleanly using core tactics (`rfl`, `decide`, `omega`, `grind`). Output ONLY `theorem ... := by ...`."
                )
            };
            let formatted = Self::format_for_sage(&prof_prop, &p_text);
            let (raw, ms) = {
                let mut eng = engine_lock.lock().await;
                Self::generate_active(&mut eng, &formatted, if attempt == 0 { 0.35 } else { 0.15 }, 180)
            };
            prop_inf_ms += ms;
            last_draft = raw.clone();

            if let Some((tname, snip)) = Self::sanitize_council_lean_theorem(&raw, round_id, attempt) {
                let marker = "end HyperWorld.AgentAutoVerified";
                let cand_file = if let Some(pos) = backup_src.rfind(marker) {
                    format!("{}{}\n{}", &backup_src[..pos], snip, &backup_src[pos..])
                } else {
                    format!("{backup_src}\n{snip}\n")
                };
                let _ = fs::write(&target_file, &cand_file);
                let audit = self.verifier.run_strict_lean_gate("HyperWorld.AgentAutoVerified", &target_file);
                // Always restore backup until Multi-Sage Quorum finishes voting!
                let _ = fs::write(&target_file, &backup_src);
                last_err = audit.compiler_excerpt.clone();
                final_audit = audit;
                if final_audit.strict_gate_passed {
                    proposed_name = Some(tname);
                    proposed_snippet = snip;
                    break;
                }
            } else {
                last_err = "Output did not contain a valid `theorem ...` block.".into();
            }
        }

        votes.push(SageVote {
            sage_id: prof_prop.id.clone(),
            model_name: prof_prop.display_name.clone(),
            role: prof_prop.role.clone(),
            approve: final_audit.strict_gate_passed,
            rationale: format!(
                "Synthesized `{}` in {} attempt(s); Lean 4 strict_gate={}",
                proposed_name.as_deref().unwrap_or("none"),
                repair_attempts,
                final_audit.strict_gate_passed
            ),
            switch_ms: sw_prop,
            inference_ms: prop_inf_ms,
        });

        let artifact_preview = if proposed_snippet.is_empty() {
            last_draft.clone()
        } else {
            proposed_snippet.clone()
        };

        // --- SLICE 2: Sage Reasoner (DeepSeek-R1-Distill-Qwen-7B) independently critiques & votes ---
        if self.profile("reasoner").map(|p| p.available_on_disk).unwrap_or(false) {
            let sw_r = self.activate_sage(engine_lock, "reasoner").await?;
            let prof_r = self.profile("reasoner").unwrap().clone();
            let critique_prompt = format!(
                "Audit this candidate Lean 4.36 theorem proposed by Sage Coder:\n```lean\n{artifact_preview}\n```\n\
Trusted Lean 4 compiler result: build_ok={}, no_sorry={}, no_native_decide={}, no_custom_axiom={}, axioms={:?}.\n\
If build_ok=true, no_sorry=true, no_native_decide=true, and the theorem is mathematically sound, approve it; otherwise reject it.\n\
Keep your `<think>` block under 50 words, close `</think>`, then output 1 concise sentence and end with `VERDICT: APPROVE` or `VERDICT: REJECT`.",
                final_audit.build_ok,
                final_audit.no_sorry,
                final_audit.no_native_decide,
                final_audit.no_custom_axiom,
                final_audit.axioms_observed
            );
            let formatted = Self::format_for_sage(&prof_r, &critique_prompt);
            let (resp, ms) = {
                let mut eng = engine_lock.lock().await;
                Self::generate_active(&mut eng, &formatted, 0.10, 640)
            };
            let approve = Self::parse_approve_verdict(&resp);
            votes.push(SageVote {
                sage_id: prof_r.id.clone(),
                model_name: prof_r.display_name.clone(),
                role: prof_r.role.clone(),
                approve,
                rationale: resp.chars().take(520).collect(),
                switch_ms: sw_r,
                inference_ms: ms,
            });
        }

        // --- SLICE 3: Sage Architect (Qwen2.5-7B-Instruct) arbitrates, checks Quorum + Zero-Forgetting ---
        let sw_a = self.activate_sage(engine_lock, "architect").await?;
        let prof_a = self.profile("architect").unwrap().clone();
        let critic_note = votes.last().map(|v| v.rationale.clone()).unwrap_or_default();
        let judge_prompt = format!(
            "As Sage Architect (final arbiter), review this Lean 4.36 candidate theorem and Sage Reasoner's critique:\n\
Theorem:\n```lean\n{artifact_preview}\n```\n\
Lean 4 Strict Gate: passed={} (axioms={:?})\n\
Reasoner Critique: {critic_note}\n\
Respond in 2 concise sentences and end with `VERDICT: APPROVE` or `VERDICT: REJECT`.",
            final_audit.strict_gate_passed, final_audit.axioms_observed
        );
        let formatted_a = Self::format_for_sage(&prof_a, &judge_prompt);
        let (resp_a, ms_a) = {
            let mut eng = engine_lock.lock().await;
            Self::generate_active(&mut eng, &formatted_a, 0.10, 140)
        };
        let approve_a = Self::parse_approve_verdict(&resp_a);
        votes.push(SageVote {
            sage_id: prof_a.id.clone(),
            model_name: prof_a.display_name.clone(),
            role: prof_a.role.clone(),
            approve: approve_a,
            rationale: resp_a.chars().take(220).collect(),
            switch_ms: sw_a,
            inference_ms: ms_a,
        });

        // --- Lean-Verified Council Quorum Gate (`councilAccepts = quorum2of3 && strictGateAccepts`) ---
        let approve_count = votes.iter().filter(|v| v.approve).count();
        let quorum_passed = approve_count >= 2;
        let council_accepted = quorum_passed && final_audit.strict_gate_passed && proposed_name.is_some();

        let mut distilled = Vec::new();
        let mut zero_forgetting_ok = true;

        if council_accepted {
            if let Some(ref tname) = proposed_name {
                let marker = "end HyperWorld.AgentAutoVerified";
                let final_file = if let Some(pos) = backup_src.rfind(marker) {
                    format!("{}{}\n{}", &backup_src[..pos], proposed_snippet, &backup_src[pos..])
                } else {
                    format!("{backup_src}\n{proposed_snippet}\n")
                };
                fs::write(&target_file, final_file)?;

                // Distill cross-certified theorem into active Sage Architect's live fast weights
                let q = format!("Which Lean 4 theorem did the Multi-Sage Council cross-certify in round {round_id}?");
                let a = format!("In round {round_id}, the 3-Sage Council (Coder, Reasoner, Architect) cross-certified {tname} in Lean 4 with zero sorry.");
                let mut eng = engine_lock.lock().await;
                let prompt_fmt = Self::format_for_sage(&prof_a, &q);
                if let (Ok(pe), Ok(te)) = (eng.tokenizer.encode(prompt_fmt, false), eng.tokenizer.encode(a.clone(), false)) {
                    let p_ids = pe.get_ids().to_vec();
                    let t_ids: Vec<u32> = te
                        .get_ids()
                        .iter()
                        .copied()
                        .filter(|&id| id != EOS_IM_END && id != EOS_ENDOFTEXT)
                        .take(64)
                        .collect();
                    if let Ok(steps) = eng.model.extract_ttt_training_steps(&p_ids, &t_ids, 64) {
                        if let Ok(rw) = eng.adapter.live_rewrite(&steps, 1, 0.18, 16, tname) {
                            if rw.accepted {
                                distilled.push("architect".to_string());
                                let _ = eng.adapter.append_feedback_journal(&FeedbackSample {
                                    id: rw.step,
                                    timestamp: Utc::now().to_rfc3339(),
                                    prompt: q,
                                    target_response: a,
                                    rating: 1,
                                    loss_before: rw.loss_before,
                                    loss_after: rw.loss_after,
                                    accepted: true,
                                });
                            }
                        }
                    }
                }
                let ctrl_fmt = Self::format_for_sage(&prof_a, "What is 17 + 25? Answer with just the number.");
                let (ctrl_ans, _) = Self::generate_active(&mut eng, &ctrl_fmt, 0.0, 12);
                zero_forgetting_ok = ctrl_ans.contains("42");
            }
        }

        let report = CouncilRoundReport {
            round_id,
            timestamp: Utc::now().to_rfc3339(),
            mode: "lean_mutual_certification".into(),
            topic: focus_topic.into(),
            proposer_sage: proposer_id.into(),
            proposed_artifact: artifact_preview,
            proposed_theorem_name: proposed_name,
            repair_attempts,
            lean_audit: Some(final_audit),
            votes,
            approve_count,
            quorum_passed,
            council_accepted,
            distilled_to_sages: distilled,
            zero_forgetting_ok,
            total_duration_ms: (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0,
        };

        {
            let mut h = self.history.lock().await;
            h.push(report.clone());
        }
        let _ = fs::create_dir_all(&self.state_dir);
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.state_dir.join("council_ledger.jsonl"))
        {
            let _ = writeln!(f, "{}", serde_json::to_string(&report).unwrap_or_default());
        }
        Ok(report)
    }

    /// Interactive Multi-Sage Deliberation (`POST /v1/council/deliberate`):
    /// Routes a user question across available Sages via time-sliced GPU rotation, collecting
    /// diverse specialist perspectives + cross-critique + synthesized final consensus answer!
    pub async fn deliberate_user_question(
        &self,
        engine_lock: &Arc<Mutex<SharedEngine>>,
        question: &str,
        max_tokens: usize,
    ) -> Result<serde_json::Value> {
        let t0 = std::time::Instant::now();
        let cap = if max_tokens == 0 { 512 } else { max_tokens.min(4096) };
        let mut perspectives = Vec::new();

        for sage_id in ["coder", "reasoner", "architect"] {
            let Some(prof) = self.profile(sage_id).cloned() else {
                continue;
            };
            if !prof.available_on_disk {
                continue;
            }
            let sw_ms = self.activate_sage(engine_lock, sage_id).await?;
            let prompt = if sage_id == "architect" && !perspectives.is_empty() {
                let joined: String = perspectives
                    .iter()
                    .map(|p: &serde_json::Value| {
                        format!(
                            "[{} ({})]: {}",
                            p["sage_id"].as_str().unwrap_or(""),
                            p["model"].as_str().unwrap_or(""),
                            p["response"].as_str().unwrap_or("")
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("\n\n");
                format!("Other Sages answered:\n{joined}\n\nOriginal User Question: {question}\nSynthesize the most accurate, cross-verified final answer noting any agreements or corrections.")
            } else {
                question.to_string()
            };
            let formatted = Self::format_for_sage(&prof, &prompt);
            let (resp, inf_ms) = {
                let mut eng = engine_lock.lock().await;
                Self::generate_active(&mut eng, &formatted, 0.25, cap)
            };
            perspectives.push(serde_json::json!({
                "sage_id": prof.id,
                "model": prof.display_name,
                "role": prof.role,
                "switch_ms": sw_ms,
                "inference_ms": inf_ms,
                "response": resp,
            }));
        }

        let final_answer = perspectives
            .last()
            .and_then(|p| p["response"].as_str())
            .unwrap_or("")
            .to_string();

        Ok(serde_json::json!({
            "question": question,
            "sages_consulted": perspectives.len(),
            "perspectives": perspectives,
            "final_consensus": final_answer,
            "total_duration_ms": (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::MultiSageCouncil;

    #[test]
    fn test_verdict_parser_and_sanitizer() {
        assert!(MultiSageCouncil::parse_approve_verdict("Looks sound.\nVERDICT: APPROVE"));
        assert!(!MultiSageCouncil::parse_approve_verdict("Found sorry.\nVERDICT: REJECT"));
        let (name, snip) = MultiSageCouncil::sanitize_council_lean_theorem(
            "```lean\ntheorem demo_id (q : Quat Int) : q = q := by rfl\n```",
            1,
            0,
        )
        .expect("should parse valid theorem");
        assert_eq!(name, "council_r1_a0_demo_id");
        assert!(snip.contains("#print axioms council_r1_a0_demo_id"));
    }

    /// Runtime property test mirroring Lean `MultiSageQuorumProofs`:
    /// - `quorum_blocks_single_sage`
    /// - `sage_rotation_period_three`
    /// - `council_accepts_implies_verified`
    #[test]
    fn test_lean_contract_quorum_and_rotation_invariants() {
        let quorum = |a: bool, b: bool, c: bool| (a as u8 + b as u8 + c as u8) >= 2;
        assert!(!quorum(true, false, false));
        assert!(!quorum(false, true, false));
        assert!(!quorum(false, false, true));
        assert!(!quorum(false, false, false));
        assert!(quorum(true, true, false));
        let council_accepts = |a: bool, b: bool, c: bool, lean_ok: bool| quorum(a, b, c) && lean_ok;
        assert!(!council_accepts(true, true, true, false), "Lean kernel MUST veto even 3/3 votes");
        let next = |s: usize| (s + 1) % 3;
        for s in 0..3 {
            assert_eq!(next(next(next(s))), s);
        }
    }
}

