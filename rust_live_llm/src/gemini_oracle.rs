//! Secure External Google Gemini Frontier Oracle & Local Lean-Verified Distillation (`v1.5.0`).
//!
//! Security guarantees:
//! - API key is NEVER hardcoded in source code, NEVER serialized in telemetry/logs/reports,
//!   and NEVER returned over HTTP. It is loaded strictly from `GEMINI_API_KEY` env var OR
//!   the `.gitignore`d local file `<state_dir>/gemini_api_key.txt`.
//! - Every theorem proposed by the external Gemini Frontier Teacher MUST pass:
//!   1. Semantic statement novelty check (no duplicate propositions under renamed theorems!)
//!   2. Local Trusted Lean 4.36.0 Strict Gate (`0 sorry`, `0 admit`, `0 native_decide`, `0 custom axioms`)
//!   3. Local 7B Sage distillation under strict conformal norm `<= 10.0` + 3-suite anti-collapse gate!

use anyhow::{Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::Mutex;

use crate::agent_loop::{AutonomousAGIAgent, LeanAuditReport};
use crate::daemon::SharedEngine;
use crate::online_ttt::FeedbackSample;
use crate::weight_trainer::{evaluate_fluency_metrics, export_fast_weights_safetensors, HealthGateReport};

const EOS_IM_END: u32 = 151645;
const EOS_ENDOFTEXT: u32 = 151643;
const AISTUDIO_BASE: &str = "https://generativelanguage.googleapis.com/v1beta/models";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OracleStatus {
    pub configured: bool,
    pub provider: String,
    pub default_model: String,
    pub pro_model: String,
    pub total_calls: u64,
    pub verified_theorems_distilled: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GeminiDistillRound {
    pub round_id: u64,
    pub timestamp: String,
    pub gemini_model: String,
    pub topic: String,
    pub theorem_name: Option<String>,
    pub proposed_code: String,
    pub duplicate_rejected: bool,
    pub repair_attempts: u32,
    pub lean_audit: LeanAuditReport,
    pub committed: bool,
    pub local_distill_accepted: bool,
    pub local_fast_norm: f32,
    pub local_health_gate: Option<HealthGateReport>,
    pub total_duration_ms: f64,
}

pub struct GeminiFrontierOracle {
    pub state_dir: PathBuf,
    pub repo_root: PathBuf,
    pub default_model: String,
    pub pro_model: String,
    pub verifier: Arc<AutonomousAGIAgent>,
    pub client: reqwest::Client,
    pub total_calls: AtomicU64,
    pub verified_distilled: AtomicU64,
    pub lean_file_lock: Arc<Mutex<()>>,
}

impl GeminiFrontierOracle {
    pub fn new(repo_root: PathBuf, state_dir: PathBuf, verifier: Arc<AutonomousAGIAgent>) -> Self {
        let default_model = std::env::var("HYPERWORLD_GEMINI_MODEL")
            .unwrap_or_else(|_| "gemini-2.5-flash".to_string());
        let pro_model = std::env::var("HYPERWORLD_GEMINI_PRO_MODEL")
            .unwrap_or_else(|_| "gemini-2.5-pro".to_string());
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(60))
            .build()
            .unwrap_or_default();
        Self {
            state_dir,
            repo_root,
            default_model,
            pro_model,
            verifier,
            client,
            total_calls: AtomicU64::new(0),
            verified_distilled: AtomicU64::new(0),
            lean_file_lock: Arc::new(Mutex::new(())),
        }
    }

    /// Securely load API key from `GEMINI_API_KEY` env or `.gitignore`d `<state_dir>/gemini_api_key.txt`.
    fn load_api_key(&self) -> Option<String> {
        if let Ok(v) = std::env::var("GEMINI_API_KEY") {
            let t = v.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
        let path = self.state_dir.join("gemini_api_key.txt");
        if let Ok(txt) = fs::read_to_string(&path) {
            let t = txt.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
        None
    }

    pub fn status(&self) -> OracleStatus {
        OracleStatus {
            configured: self.load_api_key().is_some(),
            provider: "google-gemini-aistudio".into(),
            default_model: self.default_model.clone(),
            pro_model: self.pro_model.clone(),
            total_calls: self.total_calls.load(Ordering::Relaxed),
            verified_theorems_distilled: self.verified_distilled.load(Ordering::Relaxed),
        }
    }

    /// Call Google AI Studio Gemini `generateContent` REST API (key passed via header, never logged!).
    pub async fn generate_text(
        &self,
        prompt: &str,
        system_instruction: Option<&str>,
        use_pro: bool,
        temperature: f32,
        max_output_tokens: u32,
    ) -> Result<(String, String)> {
        let key = self
            .load_api_key()
            .context("Gemini API key not configured. Place key in GEMINI_API_KEY env or .gitignored live_llm_state/gemini_api_key.txt")?;
        let model = if use_pro {
            self.pro_model.clone()
        } else {
            self.default_model.clone()
        };
        let url = format!("{AISTUDIO_BASE}/{model}:generateContent");
        let mut body = serde_json::json!({
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_output_tokens,
            }
        });
        if let Some(sys) = system_instruction {
            body["systemInstruction"] = serde_json::json!({"parts": [{"text": sys}]});
        }

        self.total_calls.fetch_add(1, Ordering::Relaxed);
        let resp = self
            .client
            .post(&url)
            .header("x-goog-api-key", key)
            .json(&body)
            .send()
            .await
            .with_context(|| format!("HTTP request to Gemini ({model}) failed"))?;

        let status = resp.status();
        let val: serde_json::Value = resp
            .json()
            .await
            .context("failed to parse Gemini JSON response")?;
        if !status.is_success() {
            let msg = val["error"]["message"]
                .as_str()
                .unwrap_or("unknown Gemini API error");
            anyhow::bail!("Gemini API HTTP {status}: {msg}");
        }
        let text = val["candidates"][0]["content"]["parts"]
            .as_array()
            .map(|parts| {
                parts
                    .iter()
                    .filter_map(|p| p["text"].as_str())
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .unwrap_or_default()
            .trim()
            .to_string();
        if text.is_empty() {
            anyhow::bail!("Gemini returned empty candidate text");
        }
        Ok((text, model))
    }

    /// Normalize a Lean theorem proposition (everything between `:` and `:= by`, whitespace-collapsed)
    /// so renaming the same identity (`g61` vs `g71` vs `g73`) is strictly detected as a duplicate!
    pub fn normalize_proposition(code: &str) -> Option<String> {
        let start = code.find("theorem ")?;
        let body = &code[start..];
        let by_idx = body.find(":=")?;
        let header = &body[..by_idx];
        let colon_idx = header.find(':')?;
        let prop = &header[colon_idx + 1..];
        let mut normalized: String = prop
            .chars()
            .filter(|c| !c.is_whitespace() && *c != '(' && *c != ')')
            .collect();
        for ann in [":QuatInt", ":ZSqrt2", ":ZOmega", ":Nat", ":Int"] {
            normalized = normalized.replace(ann, "");
        }
        if normalized.is_empty() {
            None
        } else {
            Some(normalized)
        }
    }

    /// Extract all existing normalized propositions from `AgentAutoVerified.lean`.
    pub fn existing_propositions(file_content: &str) -> Vec<String> {
        let mut props = Vec::new();
        let mut cursor = file_content;
        while let Some(idx) = cursor.find("theorem ") {
            let slice = &cursor[idx..];
            if let Some(norm) = Self::normalize_proposition(slice) {
                props.push(norm);
            }
            cursor = &slice[8..];
        }
        props
    }

    fn sanitize_theorem(raw: &str, round_id: u64, attempt: u32) -> Option<(String, String)> {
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
        let unique_name = format!("gemini_r{round_id}_a{attempt}_{orig_name}");
        let renamed = body.replacen(&format!("theorem {orig_name}"), &format!("theorem {unique_name}"), 1);
        let snippet = format!(
            "\n/-- Synthesized by External Gemini Frontier Oracle, machine-verified locally by Lean 4.36 (round {round_id}). -/\n{renamed}\n\n#print axioms {unique_name}\n"
        );
        Some((unique_name, snippet))
    }

    /// Frontier-to-Local Knowledge Distillation Round:
    ///   1. Gemini Frontier Oracle proposes a non-trivial PARAMETRIC Lean 4.36 theorem (up to 3 self-repair rounds)
    ///   2. Local Semantic Deduplicator rejects any duplicate proposition
    ///   3. Local Trusted Lean 4.36 Strict Gate verifies `0 sorry`, `0 admit`, `0 native_decide`, `0 custom axioms`
    ///   4. Local 7B Qwen2.5-7B distills the verified theorem under `norm <= 10.0` + 3-suite anti-collapse gate!
    pub async fn run_frontier_distill_round(
        &self,
        engine_lock: &Arc<Mutex<SharedEngine>>,
        topic: &str,
        round_id: u64,
        use_pro: bool,
    ) -> Result<GeminiDistillRound> {
        let t0 = std::time::Instant::now();
        let target_file = self
            .repo_root
            .join("hyperworld_lean")
            .join("HyperWorld")
            .join("AgentAutoVerified.lean");
        let _guard = self.lean_file_lock.lock().await;
        let backup_src = fs::read_to_string(&target_file).unwrap_or_default();
        let existing_props = Self::existing_propositions(&backup_src);

        let sys_prompt = "You are a Lean 4.36 core formal verification expert (NO Mathlib). Output ONLY one clean `theorem ... := by ...` block with ZERO `sorry`, ZERO `admit`, ZERO `native_decide`, ZERO `axiom`.";
        let base_prompt = format!(
            "Inside `namespace HyperWorld.AgentAutoVerified` (`open HyperWorld Quat FieldChainControl`, Lean 4.36 core ONLY, NO Mathlib):\n\
Exact available definitions:\n\
- `Quat Int`: `q.w, q.x, q.y, q.z`; ops: `q1 + q2`, `q1 * q2`, `-q`, `Quat.conj q := ⟨q.w, -q.x, -q.y, -q.z⟩`, `Quat.normSq q := q.w*q.w + q.x*q.x + q.y*q.y + q.z*q.z`, `defect q := Quat.normSq q - 1`, `Quat.rotate q v := q * v * Quat.conj q`, `Quat.inner p q := p.w*q.w + p.x*q.x + p.y*q.y + p.z*q.z`.\n\
- `ZSqrt2`: `⟨a, b⟩` (`a b : Int`), `+`, `*`, `-`, `ZSqrt2.zero`, `ZSqrt2.one`, `ZSqrt2.sqrt2`, `ZSqrt2.ofInt`.\n\
- `ZOmega`: `⟨c0, c1, c2, c3⟩` (`Int`), `+`, `*`, `-`, `ZOmega.conj`, `ZOmega.absSqZSqrt2`, `ZOmega.liftZSqrt2`, `ZOmega.omega`, `ZOmega.imagI`, `ZOmega.sqrt2`.\n\
- `LiftStage` (`⟨g⟩`, `g : Nat`) and `chainValuation (v0 : Nat) (stages : List LiftStage) : Nat`.\n\
Lean 4.36 tactic rules:\n\
- For `+`, `-`, `*` on `Quat Int`, `ZSqrt2`, or `ZOmega`, expand with `cases` + `unfold` + `simp only [HAdd.hAdd, Add.add]` / `[HMul.hMul, Mul.mul]` / `[Neg.neg]` + `grind` (NEVER bare `simp`, NEVER unused simp args!).\n\
- Must be a genuinely non-trivial, UNIVERSALLY QUANTIFIED / PARAMETRIC theorem (with free variables like `(q : Quat Int)` or `(a b : ZSqrt2)` or `(z : ZOmega)` or `(v0 : Nat)`), NOT a trivial concrete constant like `i*i = -1`!\n\
Specific mathematical goal for this round:\n{topic}\n\n\
Existing file (DO NOT duplicate any theorem name OR proposition):\n```lean\n{backup_src}\n```\n\
Output ONLY the single `theorem ... := by ...` block."
        );

        let mut used_model = if use_pro { self.pro_model.clone() } else { self.default_model.clone() };
        let mut last_draft = String::new();
        let mut last_err = String::new();
        let mut dup_rejected = false;
        let mut repair_attempts = 0u32;
        let mut committed_name: Option<String> = None;
        let mut committed_snippet = String::new();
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

        for attempt in 0..3u32 {
            repair_attempts = attempt + 1;
            let p_now = if attempt == 0 {
                base_prompt.clone()
            } else {
                format!(
                    "{base_prompt}\n\nYour previous draft failed local Lean 4.36 verification:\n```lean\n{last_draft}\n```\nError: {last_err}\nFix the proof cleanly without sorry/admit/native_decide/unused simp args. Output ONLY `theorem ... := by ...`."
                )
            };
            let (raw, mdl) = self
                .generate_text(&p_now, Some(sys_prompt), use_pro, if attempt == 0 { 0.2 } else { 0.1 }, 512)
                .await?;
            used_model = mdl;
            last_draft = raw.clone();

            if let Some((tname, snip)) = Self::sanitize_theorem(&raw, round_id, attempt) {
                if let Some(norm_prop) = Self::normalize_proposition(&snip) {
                    if existing_props.contains(&norm_prop) {
                        dup_rejected = true;
                        last_err = "Duplicate proposition already present in AgentAutoVerified.lean; propose a strictly NEW mathematical identity!".into();
                        continue;
                    }
                }
                let marker = "end HyperWorld.AgentAutoVerified";
                let cand_file = if let Some(pos) = backup_src.rfind(marker) {
                    format!("{}{}\n{}", &backup_src[..pos], snip, &backup_src[pos..])
                } else {
                    format!("{backup_src}\n{snip}\n")
                };
                fs::write(&target_file, &cand_file)?;
                let audit = self.verifier.run_strict_lean_gate("HyperWorld.AgentAutoVerified", &target_file);
                final_audit = audit.clone();
                if audit.strict_gate_passed {
                    committed_name = Some(tname);
                    committed_snippet = snip;
                    break;
                } else {
                    let _ = fs::write(&target_file, &backup_src);
                    last_err = audit.compiler_excerpt;
                }
            } else {
                last_err = "Output did not contain a valid `theorem ... := by ...` block.".into();
            }
        }

        let committed = committed_name.is_some() && final_audit.strict_gate_passed;
        let mut local_distill_accepted = false;
        let mut local_fast_norm = 0.0f32;
        let mut health_opt: Option<HealthGateReport> = None;

        if committed {
            self.verified_distilled.fetch_add(1, Ordering::Relaxed);
            let tname = committed_name.as_ref().unwrap();
            let q = format!("What parametric Lean 4 theorem did the Gemini Frontier Oracle and local HyperWorld kernel verify in round {round_id}?");
            let a = format!("In round {round_id}, Gemini ({used_model}) and the local Lean 4.36 kernel verified `{tname}` with zero sorry on topic: {topic}.");

            let mut eng = engine_lock.lock().await;
            let p_fmt = format!("<|im_start|>system\nYou are HyperWorld Verified Assistant.<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n");
            if let (Ok(pe), Ok(te)) = (eng.tokenizer.encode(p_fmt, false), eng.tokenizer.encode(a.clone(), false)) {
                let p_ids = pe.get_ids().to_vec();
                let t_ids: Vec<u32> = te
                    .get_ids()
                    .iter()
                    .copied()
                    .filter(|&id| id != EOS_IM_END && id != EOS_ENDOFTEXT)
                    .take(64)
                    .collect();
                if let Ok(steps) = eng.model.extract_ttt_training_steps(&p_ids, &t_ids, 64) {
                    if let Ok(rw) = eng.adapter.live_rewrite(&steps, 1, 0.16, 14, tname) {
                        let snap_id = rw.snapshot_id.clone();
                        if rw.accepted {
                            if let Some(first) = steps.first() {
                                eng.model.quat_mem.update_readout(&first.0, 0.03);
                            }
                            // Run 3-suite anti-collapse health gate on local 7B model!
                            let arith = Self::gen_local_greedy(&mut eng, "What is 17 + 25? Answer with just the number.", 12);
                            let flu = Self::gen_local_greedy(
                                &mut eng,
                                "Explain in two clear sentences what a quaternion is and why it is useful in 3D rotations.",
                                90,
                            );
                            let health = evaluate_fluency_metrics(&arith, &flu);
                            if !health.passed {
                                if let Some(sid) = snap_id {
                                    let _ = eng.adapter.rollback_to(&sid);
                                }
                            } else {
                                local_distill_accepted = true;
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
                            health_opt = Some(health);
                        }
                        local_fast_norm = eng.adapter.fast_norm();
                    }
                }
            }
            let st_dir = self.repo_root.join("weights").join("fast_adapters_safetensors");
            let _ = export_fast_weights_safetensors("architect", &eng.adapter, &eng.model.quat_mem, &st_dir);
        }

        let round = GeminiDistillRound {
            round_id,
            timestamp: Utc::now().to_rfc3339(),
            gemini_model: used_model,
            topic: topic.into(),
            theorem_name: committed_name,
            proposed_code: if committed_snippet.is_empty() { last_draft } else { committed_snippet },
            duplicate_rejected: dup_rejected,
            repair_attempts,
            lean_audit: final_audit,
            committed,
            local_distill_accepted,
            local_fast_norm,
            local_health_gate: health_opt,
            total_duration_ms: (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0,
        };
        let _ = fs::create_dir_all(&self.state_dir);
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.state_dir.join("gemini_distill_ledger.jsonl"))
        {
            let _ = writeln!(f, "{}", serde_json::to_string(&round).unwrap_or_default());
        }
        Ok(round)
    }

    fn gen_local_greedy(eng: &mut SharedEngine, user_prompt: &str, max_new: usize) -> String {
        let orig_t = eng.model.attn_cfg.temperature;
        eng.model.attn_cfg.temperature = 0.0;
        let fmt = format!("<|im_start|>system\nYou are HyperWorld Verified Assistant.<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n");
        let mut ans = String::new();
        if let Ok(enc) = eng.tokenizer.encode(fmt, false) {
            let p_ids = enc.get_ids().to_vec();
            eng.model.clear_session();
            if let Ok((hs, mut logits)) = eng.model.forward_tokens(&p_ids) {
                let mut last_h = hs.into_iter().last().unwrap();
                let mut gen = Vec::new();
                for _ in 0..max_new {
                    let nid = eng.model.sample_next(&last_h, &logits, &eng.adapter);
                    if nid == EOS_IM_END || nid == EOS_ENDOFTEXT {
                        break;
                    }
                    gen.push(nid);
                    match eng.model.forward_tokens(&[nid]) {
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
        eng.model.attn_cfg.temperature = orig_t;
        ans
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_semantic_proposition_deduplicator_catches_renamed_duplicates() {
        let a = "theorem g61 : (⟨0, 1, 0, 0⟩ : Quat Int) * (⟨0, 1, 0, 0⟩ : Quat Int) = ⟨-1, 0, 0, 0⟩ := by decide";
        let b = "theorem g73 : (⟨0, 1, 0, 0⟩ : Quat Int) * ⟨0, 1, 0, 0⟩ = ⟨-1, 0, 0, 0⟩ := by decide";
        let na = GeminiFrontierOracle::normalize_proposition(a).unwrap();
        let nb = GeminiFrontierOracle::normalize_proposition(b).unwrap();
        assert_eq!(na, nb, "Renamed identical Lean propositions MUST normalize equally!");
    }
}
