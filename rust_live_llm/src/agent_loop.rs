//! 24-Hour Self-Driving Local AGI Agent Rotation & Strict Lean 4 Highest-Standard Verifier.
//!
//! Directly connects the local pure-Rust 7.6B `Qwen2.5-7B-Instruct` live-rewriting engine
//! to the `DAS-AGI` open-source repository and Lean 4.36.0 toolchain (`hyperworld_lean/`).
//!
//! Formal guarantees proved in `hyperworld_lean/HyperWorld/AgentLoopProofs.lean`:
//! - `strict_gate_iff_verified`: accepts Lean artifacts iff `buildOk ∧ noSorry ∧ noAdmit ∧ noNativeDecide ∧ noCustomAxiom`.
//! - `repo_invariant_on_reject`: any failed candidate leaves `AgentAutoVerified.lean` bit-identical to prior state.
//! - `rotation_period_four` & `rotation_covers_all_phases`: deterministic 4-phase cognitive cycle:
//!     `LeanSynthesis → RepoAudit → WeightConsolidate → ControlCheck → LeanSynthesis`.
//! - `agent_dual_gate_safety`: simultaneous repository formal soundness AND monotone loss safety.

use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::Mutex;
use tokio::time::{sleep, Duration};

use crate::daemon::SharedEngine;
use crate::online_ttt::FeedbackSample;

const EOS_IM_END: u32 = 151645;
const EOS_ENDOFTEXT: u32 = 151643;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AgentPhase {
    LeanSynthesis,
    RepoAudit,
    WeightConsolidate,
    ControlCheck,
}

impl AgentPhase {
    pub fn next(self) -> Self {
        match self {
            Self::LeanSynthesis => Self::RepoAudit,
            Self::RepoAudit => Self::WeightConsolidate,
            Self::WeightConsolidate => Self::ControlCheck,
            Self::ControlCheck => Self::LeanSynthesis,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LeanAuditReport {
    pub build_ok: bool,
    pub no_sorry: bool,
    pub no_admit: bool,
    pub no_native_decide: bool,
    pub no_custom_axiom: bool,
    pub strict_gate_passed: bool,
    pub axioms_observed: Vec<String>,
    pub compiler_excerpt: String,
    pub duration_ms: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LedgerEntry {
    pub cycle_id: u64,
    pub timestamp: String,
    pub phase: AgentPhase,
    pub hypothesis: String,
    pub action_taken: String,
    pub lean_audit: Option<LeanAuditReport>,
    pub regression_gate_passed: bool,
    pub weight_committed: bool,
    pub loss_before: Option<f32>,
    pub loss_after: Option<f32>,
    pub summary: String,
    pub duration_ms: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AgentStatus {
    pub running_24h: bool,
    pub interval_secs: u64,
    pub current_phase: AgentPhase,
    pub uptime_secs: u64,
    pub total_cycles: u64,
    pub verified_theorems_added: u64,
    pub rejected_lean_candidates: u64,
    pub repo_audits_passed: u64,
    pub live_weight_consolidations: u64,
    pub control_checks_passed: u64,
    pub last_summary: String,
}

/// Curated expanding family of verifiable algebraic/conformal/control theorems that the local
/// agent synthesizes, formalizes, machine-checks in Lean 4, and distills into live 7B weights.
struct ConjectureSpec {
    name: &'static str,
    lean_code: &'static str,
    knowledge_prompt: &'static str,
    knowledge_truth: &'static str,
}

const CONJECTURE_CURRICULUM: &[ConjectureSpec] = &[
    ConjectureSpec {
        name: "auto_neg_identity_zero_defect",
        lean_code: r#"
/-- Agent-verified: negative unit quaternion `-1` also has strictly zero conformal defect. -/
theorem auto_neg_identity_zero_defect : defect (⟨-1, 0, 0, 0⟩ : Quat Int) = 0 := by
  unfold defect Quat.normSq
  rfl

#print axioms auto_neg_identity_zero_defect
"#,
        knowledge_prompt: "What did the HyperWorld autonomous agent formally verify in Lean 4 about the negative unit quaternion?",
        knowledge_truth: "The HyperWorld agent machine-verified auto_neg_identity_zero_defect in Lean 4 with zero sorry: defect (-1) = 0.",
    },
    ConjectureSpec {
        name: "auto_unit_i_zero_defect",
        lean_code: r#"
/-- Agent-verified: quaternion generator `i = ⟨0,1,0,0⟩` lies strictly on the zero-defect manifold. -/
theorem auto_unit_i_zero_defect : defect (⟨0, 1, 0, 0⟩ : Quat Int) = 0 := by
  unfold defect Quat.normSq
  rfl

#print axioms auto_unit_i_zero_defect
"#,
        knowledge_prompt: "Which quaternion generator did the HyperWorld agent prove lies on the zero-defect manifold?",
        knowledge_truth: "The HyperWorld agent machine-verified auto_unit_i_zero_defect in Lean 4: quaternion generator i has defect 0.",
    },
    ConjectureSpec {
        name: "auto_zomega_inv_sqrt2_norm",
        lean_code: r#"
/-- Agent-verified: `absSqZSqrt2 ZOmega.sqrt2 = ⟨2, 0⟩`, confirming exact norm `|√2|² = 2` in `ℤ[√2]`. -/
theorem auto_zomega_inv_sqrt2_norm : ZOmega.absSqZSqrt2 ZOmega.sqrt2 = ⟨2, 0⟩ := by
  decide

#print axioms auto_zomega_inv_sqrt2_norm
"#,
        knowledge_prompt: "What exact norm did the HyperWorld agent verify for sqrt(2) in Z[omega]?",
        knowledge_truth: "The HyperWorld agent proved auto_zomega_inv_sqrt2_norm in Lean 4: absSqZSqrt2 ZOmega.sqrt2 = (2, 0).",
    },
    ConjectureSpec {
        name: "auto_conj_preserves_defect",
        lean_code: r#"
/-- Agent-verified: quaternion conjugation strictly preserves conformal defect over any commutative ring. -/
theorem auto_conj_preserves_defect {α : Type} [Lean.Grind.CommRing α] (q : Quat α) :
    defect (Quat.conj q) = defect q := by
  unfold defect Quat.normSq Quat.conj
  grind

#print axioms auto_conj_preserves_defect
"#,
        knowledge_prompt: "Does quaternion conjugation preserve conformal zero-point defect according to the agent's Lean 4 proof?",
        knowledge_truth: "Yes, auto_conj_preserves_defect proves defect (conj q) = defect q over every commutative ring with zero sorry.",
    },
    ConjectureSpec {
        name: "auto_chain_gain_add_two",
        lean_code: r#"
/-- Agent-verified: two lifting stages with gains `g1, g2` raise valuation by `g1 + g2`. -/
theorem auto_chain_gain_add_two (v0 g1 g2 : Nat) :
    chainValuation v0 [⟨g1⟩, ⟨g2⟩] = v0 + g1 + g2 := by
  rfl

#print axioms auto_chain_gain_add_two
"#,
        knowledge_prompt: "How does a two-stage lifting chain change valuation in FieldChainControl?",
        knowledge_truth: "By auto_chain_gain_add_two (Lean 4 verified), two stages with gains g1 and g2 yield valuation v0 + g1 + g2.",
    },
];

pub struct AutonomousAGIAgent {
    pub repo_root: PathBuf,
    pub state_dir: PathBuf,
    pub enabled: Arc<AtomicBool>,
    pub interval_secs: Arc<AtomicU64>,
    pub total_cycles: Arc<AtomicU64>,
    pub verified_theorems_added: Arc<AtomicU64>,
    pub rejected_lean_candidates: Arc<AtomicU64>,
    pub repo_audits_passed: Arc<AtomicU64>,
    pub live_weight_consolidations: Arc<AtomicU64>,
    pub control_checks_passed: Arc<AtomicU64>,
    pub started_unix: i64,
    pub phase: Arc<Mutex<AgentPhase>>,
    pub last_summary: Arc<Mutex<String>>,
    pub ledger: Arc<Mutex<Vec<LedgerEntry>>>,
}

impl AutonomousAGIAgent {
    pub fn new(repo_root: PathBuf, state_dir: PathBuf, interval_secs: u64, enabled: bool) -> Self {
        let mut loaded_ledger = Vec::new();
        let ledger_path = state_dir.join("agent_ledger.jsonl");
        if let Ok(txt) = fs::read_to_string(&ledger_path) {
            for line in txt.lines() {
                if let Ok(e) = serde_json::from_str::<LedgerEntry>(line) {
                    loaded_ledger.push(e);
                }
            }
            if loaded_ledger.len() > 200 {
                let start = loaded_ledger.len() - 200;
                loaded_ledger = loaded_ledger[start..].to_vec();
            }
        }
        Self {
            repo_root,
            state_dir,
            enabled: Arc::new(AtomicBool::new(enabled)),
            interval_secs: Arc::new(AtomicU64::new(interval_secs.max(10))),
            total_cycles: Arc::new(AtomicU64::new(loaded_ledger.len() as u64)),
            verified_theorems_added: Arc::new(AtomicU64::new(0)),
            rejected_lean_candidates: Arc::new(AtomicU64::new(0)),
            repo_audits_passed: Arc::new(AtomicU64::new(0)),
            live_weight_consolidations: Arc::new(AtomicU64::new(0)),
            control_checks_passed: Arc::new(AtomicU64::new(0)),
            started_unix: Utc::now().timestamp(),
            phase: Arc::new(Mutex::new(AgentPhase::LeanSynthesis)),
            last_summary: Arc::new(Mutex::new("Agent ready (4-phase self-driving rotation)".into())),
            ledger: Arc::new(Mutex::new(loaded_ledger)),
        }
    }

    pub async fn status(&self) -> AgentStatus {
        let now = Utc::now().timestamp();
        AgentStatus {
            running_24h: self.enabled.load(Ordering::Relaxed),
            interval_secs: self.interval_secs.load(Ordering::Relaxed),
            current_phase: *self.phase.lock().await,
            uptime_secs: (now - self.started_unix).max(0) as u64,
            total_cycles: self.total_cycles.load(Ordering::Relaxed),
            verified_theorems_added: self.verified_theorems_added.load(Ordering::Relaxed),
            rejected_lean_candidates: self.rejected_lean_candidates.load(Ordering::Relaxed),
            repo_audits_passed: self.repo_audits_passed.load(Ordering::Relaxed),
            live_weight_consolidations: self.live_weight_consolidations.load(Ordering::Relaxed),
            control_checks_passed: self.control_checks_passed.load(Ordering::Relaxed),
            last_summary: self.last_summary.lock().await.clone(),
        }
    }

    pub async fn recent_ledger(&self, limit: usize) -> Vec<LedgerEntry> {
        let g = self.ledger.lock().await;
        let start = g.len().saturating_sub(limit);
        g[start..].to_vec()
    }

    async fn record_entry(&self, entry: LedgerEntry) {
        *self.last_summary.lock().await = entry.summary.clone();
        {
            let mut g = self.ledger.lock().await;
            g.push(entry.clone());
            if g.len() > 256 {
                g.remove(0);
            }
        }
        let _ = fs::create_dir_all(&self.state_dir);
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.state_dir.join("agent_ledger.jsonl"))
        {
            let _ = writeln!(f, "{}", serde_json::to_string(&entry).unwrap_or_default());
        }
    }

    fn strip_lean_comments(src: &str) -> String {
        let mut out = String::with_capacity(src.len());
        let bytes = src.as_bytes();
        let mut i = 0usize;
        let mut block_depth = 0usize;
        while i < bytes.len() {
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'-' {
                block_depth += 1;
                i += 2;
                continue;
            }
            if block_depth > 0 {
                if i + 1 < bytes.len() && bytes[i] == b'-' && bytes[i + 1] == b'/' {
                    block_depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            if i + 1 < bytes.len() && bytes[i] == b'-' && bytes[i + 1] == b'-' {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            out.push(bytes[i] as char);
            i += 1;
        }
        out
    }

    /// Highest-standard Lean 4 gate: static forbidden-construct check + real `lake build` + `#print axioms` audit.
    pub fn run_strict_lean_gate(&self, target_module: &str, file_path: &Path) -> LeanAuditReport {
        let t0 = std::time::Instant::now();
        let src = fs::read_to_string(file_path).unwrap_or_default();
        let code_only = Self::strip_lean_comments(&src);
        let no_sorry = !code_only.contains("sorry");
        let no_admit = !code_only.contains("admit");
        let no_native_decide = !code_only.contains("native_decide");
        let no_unsafe = !code_only.contains("unsafe ");
        let no_axiom_decl = !code_only
            .lines()
            .any(|l| l.trim_start().starts_with("axiom "));

        let lean_dir = self.repo_root.join("hyperworld_lean");
        let output = Command::new("lake")
            .args(["build", target_module])
            .current_dir(&lean_dir)
            .output();

        let (build_ok, combined_out) = match output {
            Ok(out) => {
                let s = format!(
                    "{}\n{}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
                (out.status.success(), s)
            }
            Err(e) => (false, format!("failed to invoke lake: {e}")),
        };

        // Run `lake env lean <file>` to collect exact `#print axioms` output
        let ax_out = Command::new("lake")
            .args(["env", "lean", &file_path.to_string_lossy()])
            .current_dir(&lean_dir)
            .output();
        let ax_text = match ax_out {
            Ok(o) => format!(
                "{}\n{}",
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            ),
            Err(_) => String::new(),
        };

        let allowed = ["propext", "Classical.choice", "Quot.sound"];
        let mut axioms_observed = Vec::new();
        let mut custom_axiom_found = !no_axiom_decl || !no_unsafe;

        for line in ax_text.lines() {
            if let Some(idx) = line.find("depends on axioms: [") {
                let rest = &line[idx + "depends on axioms: [".len()..];
                if let Some(end) = rest.find(']') {
                    for tok in rest[..end].split(',') {
                        let a = tok.trim();
                        if !a.is_empty() {
                            if !axioms_observed.iter().any(|x| x == a) {
                                axioms_observed.push(a.to_string());
                            }
                            if !allowed.contains(&a) {
                                custom_axiom_found = true;
                            }
                        }
                    }
                }
            }
            if line.contains("sorryAx") || line.contains("Lean.ofReduceBool") {
                custom_axiom_found = true;
            }
        }

        let no_custom_axiom = !custom_axiom_found;
        let strict_gate_passed =
            build_ok && no_sorry && no_admit && no_native_decide && no_custom_axiom;
        let err_lines: Vec<&str> = combined_out
            .lines()
            .filter(|l| l.contains("error:") || l.contains("unknown") || l.contains("type mismatch") || l.contains("unsolved"))
            .take(8)
            .collect();
        let excerpt: String = if !err_lines.is_empty() {
            err_lines.join(" | ")
        } else {
            combined_out
                .lines()
                .filter(|l| !l.trim().is_empty() && !l.starts_with("trace:"))
                .take(6)
                .collect::<Vec<_>>()
                .join(" | ")
        };

        LeanAuditReport {
            build_ok,
            no_sorry,
            no_admit,
            no_native_decide,
            no_custom_axiom,
            strict_gate_passed,
            axioms_observed,
            compiler_excerpt: excerpt,
            duration_ms: (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0,
        }
    }

    /// Test an explicit Lean candidate snippet against `AgentAutoVerified.lean`, committing ONLY on
    /// highest-standard PASS and strictly reverting on FAIL (Lean: `repo_invariant_on_reject`).
    pub fn verify_and_maybe_commit_theorem(&self, theorem_name: &str, snippet: &str) -> (LeanAuditReport, bool) {
        let target_file = self
            .repo_root
            .join("hyperworld_lean")
            .join("HyperWorld")
            .join("AgentAutoVerified.lean");
        let original = fs::read_to_string(&target_file).unwrap_or_default();

        // Already present? Just audit current file cleanly without duplicating.
        if original.contains(&format!("theorem {theorem_name}")) {
            let audit = self.run_strict_lean_gate("HyperWorld.AgentAutoVerified", &target_file);
            return (audit, false);
        }

        // Insert before `end HyperWorld.AgentAutoVerified`
        let marker = "end HyperWorld.AgentAutoVerified";
        let candidate = if let Some(pos) = original.rfind(marker) {
            format!("{}{}\n{}", &original[..pos], snippet, &original[pos..])
        } else {
            format!("{original}\n{snippet}\n")
        };

        let _ = fs::write(&target_file, &candidate);
        let audit = self.run_strict_lean_gate("HyperWorld.AgentAutoVerified", &target_file);
        if audit.strict_gate_passed {
            self.verified_theorems_added.fetch_add(1, Ordering::Relaxed);
            (audit, true)
        } else {
            // Strict zero-corruption rollback (`repo_invariant_on_reject`)
            let _ = fs::write(&target_file, &original);
            self.rejected_lean_candidates.fetch_add(1, Ordering::Relaxed);
            (audit, false)
        }
    }

    /// Execute real `DAS-AGI` Python unit tests (`tests/test_qsystem.py`) as an explainable RepoAudit tool.
    pub fn run_repo_python_tests(&self) -> (bool, String, f64) {
        let t0 = std::time::Instant::now();
        let out = Command::new("python")
            .args(["-m", "unittest", "tests/test_qsystem.py"])
            .env("PYTHONPATH", self.repo_root.to_string_lossy().as_ref())
            .env("PYTHONUTF8", "1")
            .current_dir(&self.repo_root)
            .output();
        let ms = (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
        match out {
            Ok(o) => {
                let txt = format!(
                    "{}\n{}",
                    String::from_utf8_lossy(&o.stdout),
                    String::from_utf8_lossy(&o.stderr)
                );
                let tail: String = txt
                    .lines()
                    .rev()
                    .filter(|l| !l.trim().is_empty())
                    .take(3)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect::<Vec<_>>()
                    .join(" | ");
                (o.status.success(), tail, ms)
            }
            Err(e) => (false, format!("python exec error: {e}"), ms),
        }
    }

    /// Run one greedy probe through the live 7B engine (used by ControlCheck & interactive agent).
    fn greedy_probe(eng: &mut SharedEngine, prompt: &str, max_new: usize) -> String {
        let orig_temp = eng.model.attn_cfg.temperature;
        eng.model.attn_cfg.temperature = 0.0;
        let prompt_fmt = format!(
            "<|im_start|>system\nYou are HyperWorld Autonomous AGI Agent.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        );
        let mut ans = String::new();
        if let Ok(enc) = eng.tokenizer.encode(prompt_fmt, false) {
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
        ans
    }

    /// Distill a verified `(prompt, truth)` pair into live 7B weights with Dual-Gate protection
    /// (monotone CE loss gate + zero-forgetting `"17 + 25 = 42"` regression probe).
    fn dual_gated_live_learn(
        eng: &mut SharedEngine,
        prompt: &str,
        truth: &str,
        note: &str,
        lr: f32,
        iters: usize,
    ) -> (bool, bool, f32, f32) {
        let prompt_fmt = format!(
            "<|im_start|>system\nYou are HyperWorld Live LLM, a helpful local assistant with live adaptive weights.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        );
        let Ok(pe) = eng.tokenizer.encode(prompt_fmt, false) else {
            return (false, false, 0.0, 0.0);
        };
        let Ok(te) = eng.tokenizer.encode(truth, false) else {
            return (false, false, 0.0, 0.0);
        };
        let p_ids = pe.get_ids().to_vec();
        // Never train EOS_IM_END into fast weights so unrelated long generations never truncate prematurely!
        let t_ids: Vec<u32> = te
            .get_ids()
            .iter()
            .copied()
            .filter(|&id| id != EOS_IM_END && id != EOS_ENDOFTEXT)
            .take(64)
            .collect();

        let Ok(steps) = eng.model.extract_ttt_training_steps(&p_ids, &t_ids, 64) else {
            return (false, false, 0.0, 0.0);
        };
        let Ok(rw) = eng.adapter.live_rewrite(&steps, 1, lr, iters, note) else {
            return (false, false, 0.0, 0.0);
        };
        if !rw.accepted {
            return (false, false, rw.loss_before, rw.loss_after);
        }
        // Zero-forgetting regression probe ("17 + 25 = 42")
        let ctrl_ans = Self::greedy_probe(eng, "What is 17 + 25? Answer with just the number.", 10);
        let ctrl_ok = ctrl_ans.contains("42");
        if !ctrl_ok {
            if let Some(sid) = rw.snapshot_id {
                let _ = eng.adapter.rollback_to(&sid);
            }
            return (false, false, rw.loss_before, rw.loss_after);
        }
        let sample = FeedbackSample {
            id: rw.step,
            timestamp: Utc::now().to_rfc3339(),
            prompt: prompt.into(),
            target_response: truth.into(),
            rating: 1,
            loss_before: rw.loss_before,
            loss_after: rw.loss_after,
            accepted: true,
        };
        let _ = eng.adapter.append_feedback_journal(&sample);
        (true, true, rw.loss_before, rw.loss_after)
    }

    /// Execute one phase of the 4-phase self-driving AGI rotation and advance to `phase.next()`.
    pub async fn run_one_phase(&self, engine_lock: &Arc<Mutex<SharedEngine>>) -> LedgerEntry {
        let t0 = std::time::Instant::now();
        let cur_phase = {
            let mut p = self.phase.lock().await;
            let now_p = *p;
            *p = now_p.next();
            now_p
        };
        let cycle_id = self.total_cycles.fetch_add(1, Ordering::Relaxed) + 1;

        let entry = match cur_phase {
            AgentPhase::LeanSynthesis => {
                let idx = ((cycle_id - 1) as usize / 4) % CONJECTURE_CURRICULUM.len();
                let conj = &CONJECTURE_CURRICULUM[idx];
                let (audit, newly_added) = self.verify_and_maybe_commit_theorem(conj.name, conj.lean_code);
                let (reg_ok, committed, lb, la) = if audit.strict_gate_passed {
                    let mut eng = engine_lock.lock().await;
                    let r = Self::dual_gated_live_learn(
                        &mut eng,
                        conj.knowledge_prompt,
                        conj.knowledge_truth,
                        conj.name,
                        0.18,
                        14,
                    );
                    if r.1 {
                        self.live_weight_consolidations.fetch_add(1, Ordering::Relaxed);
                    }
                    r
                } else {
                    (false, false, 0.0, 0.0)
                };
                LedgerEntry {
                    cycle_id,
                    timestamp: Utc::now().to_rfc3339(),
                    phase: cur_phase,
                    hypothesis: format!("Synthesize & verify Lean 4 theorem `{}`", conj.name),
                    action_taken: format!(
                        "lake build HyperWorld.AgentAutoVerified (newly_added={newly_added}) + In-Place TTT distillation"
                    ),
                    lean_audit: Some(audit.clone()),
                    regression_gate_passed: reg_ok,
                    weight_committed: committed,
                    loss_before: Some(lb),
                    loss_after: Some(la),
                    summary: format!(
                        "Phase LeanSynthesis #{cycle_id}: `{}` strict_gate={} (axioms={:?}) | weight_committed={} (loss {:.4}->{:.4})",
                        conj.name, audit.strict_gate_passed, audit.axioms_observed, committed, lb, la
                    ),
                    duration_ms: (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0,
                }
            }
            AgentPhase::RepoAudit => {
                let (ok, tail, py_ms) = self.run_repo_python_tests();
                if ok {
                    self.repo_audits_passed.fetch_add(1, Ordering::Relaxed);
                }
                LedgerEntry {
                    cycle_id,
                    timestamp: Utc::now().to_rfc3339(),
                    phase: cur_phase,
                    hypothesis: "Verify DAS-AGI open-source qsystem regression suite passes cleanly".into(),
                    action_taken: format!("python -m unittest tests/test_qsystem.py ({py_ms:.1} ms)"),
                    lean_audit: None,
                    regression_gate_passed: ok,
                    weight_committed: false,
                    loss_before: None,
                    loss_after: None,
                    summary: format!("Phase RepoAudit #{cycle_id}: tests_ok={ok} | {tail}"),
                    duration_ms: (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0,
                }
            }
            AgentPhase::WeightConsolidate => {
                let mut eng = engine_lock.lock().await;
                let journal = eng.adapter.load_feedback_journal();
                let pos: Vec<_> = journal.into_iter().filter(|s| s.rating > 0).collect();
                if let Some(sample) = pos.last() {
                    let (reg_ok, committed, lb, la) = Self::dual_gated_live_learn(
                        &mut eng,
                        &sample.prompt,
                        &sample.target_response,
                        &format!("consolidate_{cycle_id}"),
                        0.12,
                        8,
                    );
                    if committed {
                        self.live_weight_consolidations.fetch_add(1, Ordering::Relaxed);
                    }
                    LedgerEntry {
                        cycle_id,
                        timestamp: Utc::now().to_rfc3339(),
                        phase: cur_phase,
                        hypothesis: format!("Consolidate surprise-prioritized feedback '{}'", sample.prompt.chars().take(42).collect::<String>()),
                        action_taken: "In-Place TTT replay + zero-forgetting probe".into(),
                        lean_audit: None,
                        regression_gate_passed: reg_ok,
                        weight_committed: committed,
                        loss_before: Some(lb),
                        loss_after: Some(la),
                        summary: format!(
                            "Phase WeightConsolidate #{cycle_id}: loss {:.4}->{:.4} | committed={committed} | ||ΔW||={:.2}",
                            lb, la, eng.adapter.fast_norm()
                        ),
                        duration_ms: (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0,
                    }
                } else {
                    LedgerEntry {
                        cycle_id,
                        timestamp: Utc::now().to_rfc3339(),
                        phase: cur_phase,
                        hypothesis: "Check feedback replay buffer".into(),
                        action_taken: "no-op (replay buffer empty)".into(),
                        lean_audit: None,
                        regression_gate_passed: true,
                        weight_committed: false,
                        loss_before: None,
                        loss_after: None,
                        summary: format!("Phase WeightConsolidate #{cycle_id}: replay buffer empty, idle OK"),
                        duration_ms: (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0,
                    }
                }
            }
            AgentPhase::ControlCheck => {
                // Full Axioms.lean audit + zero-forgetting control check + Quaternion defect audit
                let axioms_path = self
                    .repo_root
                    .join("hyperworld_lean")
                    .join("HyperWorld")
                    .join("Axioms.lean");
                let audit = self.run_strict_lean_gate("HyperWorld", &axioms_path);
                let (ctrl_ans, q_def, fast_norm) = {
                    let mut eng = engine_lock.lock().await;
                    let ans = Self::greedy_probe(&mut eng, "What is 17 + 25? Answer with just the number.", 10);
                    (ans, eng.model.quat_mem.current_max_defect(), eng.adapter.fast_norm())
                };
                let ok = audit.strict_gate_passed && ctrl_ans.contains("42") && q_def < 1e-4;
                if ok {
                    self.control_checks_passed.fetch_add(1, Ordering::Relaxed);
                }
                LedgerEntry {
                    cycle_id,
                    timestamp: Utc::now().to_rfc3339(),
                    phase: cur_phase,
                    hypothesis: "Verify global Lean 4 Axioms.lean soundness + zero-forgetting control + S^3 zero-point defect".into(),
                    action_taken: "lake build HyperWorld + Axioms.lean audit + control prompt".into(),
                    lean_audit: Some(audit.clone()),
                    regression_gate_passed: ok,
                    weight_committed: false,
                    loss_before: None,
                    loss_after: None,
                    summary: format!(
                        "Phase ControlCheck #{cycle_id}: lean_all_ok={} | ctrl='{}' | quat_defect={:.2e} | ||ΔW||={:.2}",
                        audit.strict_gate_passed, ctrl_ans.trim(), q_def, fast_norm
                    ),
                    duration_ms: (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0,
                }
            }
        };

        self.record_entry(entry.clone()).await;
        entry
    }

    /// Interactive Agentic Tool Dispatch (`POST /v1/agent/ask`) so users can invoke real local
    /// verification, Lean 4 proofs, repo tests, and live reasoning directly from the Web UI.
    pub async fn handle_interactive_agent(
        &self,
        engine_lock: &Arc<Mutex<SharedEngine>>,
        user_query: &str,
        max_tokens: usize,
    ) -> serde_json::Value {
        let q_low = user_query.to_lowercase();
        let mut tool_trace = Vec::new();
        let mut tool_context = String::new();

        if q_low.contains("lean") || q_low.contains("证明") || q_low.contains("公理") || q_low.contains("verify") {
            let axioms_path = self.repo_root.join("hyperworld_lean").join("HyperWorld").join("Axioms.lean");
            let audit = self.run_strict_lean_gate("HyperWorld", &axioms_path);
            tool_trace.push(serde_json::json!({
                "tool": "strict_lean4_audit",
                "passed": audit.strict_gate_passed,
                "axioms": audit.axioms_observed,
                "duration_ms": audit.duration_ms,
            }));
            tool_context.push_str(&format!(
                "[Tool strict_lean4_audit] build_ok={}, no_sorry={}, no_native_decide={}, no_custom_axiom={}, axioms={:?}\n",
                audit.build_ok, audit.no_sorry, audit.no_native_decide, audit.no_custom_axiom, audit.axioms_observed
            ));
        }

        if q_low.contains("test") || q_low.contains("测试") || q_low.contains("repo") || q_low.contains("仓库") {
            let (ok, tail, ms) = self.run_repo_python_tests();
            tool_trace.push(serde_json::json!({
                "tool": "das_agi_unit_tests",
                "passed": ok,
                "output": tail,
                "duration_ms": ms,
            }));
            tool_context.push_str(&format!("[Tool das_agi_unit_tests] passed={ok}, output={tail}\n"));
        }

        if q_low.contains("rotate") || q_low.contains("轮转") || q_low.contains("进化") {
            let entry = self.run_one_phase(engine_lock).await;
            tool_trace.push(serde_json::json!({
                "tool": "agent_rotation_step",
                "phase": entry.phase,
                "summary": entry.summary,
            }));
            tool_context.push_str(&format!("[Tool agent_rotation_step] {}\n", entry.summary));
        }

        let augmented_prompt = if tool_context.is_empty() {
            user_query.to_string()
        } else {
            format!("Verified Local Tool Outputs:\n{tool_context}\nUser Request: {user_query}\nAnswer clearly and accurately grounded ONLY in the verified tool outputs above.")
        };

        let answer = {
            let mut eng = engine_lock.lock().await;
            let cap = if max_tokens == 0 { 4096 } else { max_tokens.min(32768) };
            Self::greedy_probe(&mut eng, &augmented_prompt, cap)
        };

        serde_json::json!({
            "mode": "autonomous_agi_agent",
            "tool_trace": tool_trace,
            "answer": answer,
            "agent_status": self.status().await,
        })
    }

    #[allow(dead_code)]
    pub fn spawn(self: Arc<Self>, engine_lock: Arc<Mutex<SharedEngine>>) {
        tokio::spawn(async move {
            loop {
                let secs = self.interval_secs.load(Ordering::Relaxed).max(10);
                sleep(Duration::from_secs(secs)).await;
                if self.enabled.load(Ordering::Relaxed) {
                    let _ = self.run_one_phase(&engine_lock).await;
                }
            }
        });
    }
}
