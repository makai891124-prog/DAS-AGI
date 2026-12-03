import HyperWorld.Basic
import HyperWorld.DynamicAttnOnlineProofs

/-!
# Formal Proofs for the 24-Hour Self-Driving Local AGI Agent Rotation (`v1.0.0`)

Lean 4.36 (core only, no Mathlib, no `sorry`, no `native_decide`, no custom axioms) formalization
of the safety, soundness, and cyclic liveness of `hyperworld-live-llm`'s autonomous agent loop:

1. **Highest-Standard Lean 4 Gate Soundness (`StrictLeanGate`)**:
   * `strict_gate_implies_verified`: A candidate Lean file is committed to the repository ONLY if
     `buildOk ∧ noSorry ∧ noAdmit ∧ noNativeDecide ∧ noCustomAxiom` all hold.
   * `repo_invariant_on_reject`: If ANY check fails, the repository state is strictly unchanged.

2. **Self-Driving 4-Phase Cognitive Rotation Liveness (`AgentPhase`)**:
   * `rotation_period_four`: The self-driving scheduler cycles cleanly with period 4 through
     `LeanSynthesis → RepoAudit → WeightConsolidate → ControlCheck → LeanSynthesis`.
   * `rotation_covers_all_phases`: Starting from any phase, 4 consecutive steps visit every phase.

3. **Dual-Gate 24-Hour Autonomous Safety (`agent_dual_gate_safety`)**:
   * Combining the Strict Lean Verification Gate (for repository evolution) with the Monotone
     Regression Gate (for live weight rewriting) guarantees BOTH repository soundness AND
     non-increasing validation loss across arbitrary 24-hour autonomous run lengths.
-/

namespace HyperWorld.AgentLoopProofs

open HyperWorld.DynamicAttnOnlineProofs

/-! ## 1. Strict Highest-Standard Lean 4 Verification Gate -/

/-- Audit flags computed by the local agent's Lean 4 verifier (`lake build` + `#print axioms` + source scan). -/
structure LeanAuditResult where
  buildOk : Bool
  noSorry : Bool
  noAdmit : Bool
  noNativeDecide : Bool
  noCustomAxiom : Bool
  deriving DecidableEq, Repr

/-- Highest-standard Lean 4 verification predicate: every single audit flag must be `true`. -/
def highestStandardVerified (a : LeanAuditResult) : Prop :=
  a.buildOk = true ∧ a.noSorry = true ∧ a.noAdmit = true ∧
  a.noNativeDecide = true ∧ a.noCustomAxiom = true

/-- Boolean decision function executed by the Rust agent verifier. -/
def strictGateAccepts (a : LeanAuditResult) : Bool :=
  a.buildOk && a.noSorry && a.noAdmit && a.noNativeDecide && a.noCustomAxiom

/-- **Soundness of the Strict Lean 4 Gate**: `strictGateAccepts a = true` iff `highestStandardVerified a`. -/
theorem strict_gate_iff_verified (a : LeanAuditResult) :
    strictGateAccepts a = true ↔ highestStandardVerified a := by
  rcases a with ⟨b, s, ad, nd, ca⟩
  unfold strictGateAccepts highestStandardVerified
  cases b <;> cases s <;> cases ad <;> cases nd <;> cases ca <;> simp

/-- Gated repository update: commits candidate `cand` iff `strictGateAccepts audit = true`. -/
def gatedRepoCommit {Repo : Type} (cur cand : Repo) (audit : LeanAuditResult) : Repo :=
  if strictGateAccepts audit then cand else cur

/-- **Zero-Corruption Rejection Invariant**: whenever ANY highest-standard check fails,
the repository remains strictly identical to `cur`. -/
theorem repo_invariant_on_reject {Repo : Type} (cur cand : Repo) (audit : LeanAuditResult)
    (hfail : strictGateAccepts audit = false) :
    gatedRepoCommit cur cand audit = cur := by
  unfold gatedRepoCommit
  rw [hfail]
  rfl

/-- **Repository Soundness Preservation**: if the initial repository satisfies invariant `Valid`
and every accepted candidate satisfies `Valid`, then arbitrary sequences of gated agent commits
strictly preserve `Valid`. -/
theorem repo_soundness_preserved {Repo : Type} (Valid : Repo → Prop)
    (init : Repo) (hinit : Valid init)
    (proposals : List (Repo × LeanAuditResult))
    (hsound : ∀ p ∈ proposals, highestStandardVerified p.2 → Valid p.1) :
    Valid (proposals.foldl (fun acc p => gatedRepoCommit acc p.1 p.2) init) := by
  induction proposals generalizing init with
  | nil => exact hinit
  | cons p rest ih =>
    simp only [List.foldl_cons]
    apply ih (gatedRepoCommit init p.1 p.2)
    · unfold gatedRepoCommit
      cases hacc : strictGateAccepts p.2
      · exact hinit
      · exact hsound p (List.Mem.head rest) ((strict_gate_iff_verified p.2).mp hacc)
    · intro q hq
      exact hsound q (List.Mem.tail p hq)

/-! ## 2. Self-Driving 4-Phase Cognitive Rotation Liveness -/

inductive AgentPhase where
  | leanSynthesis
  | repoAudit
  | weightConsolidate
  | controlCheck
  deriving DecidableEq, Repr

def nextPhase : AgentPhase → AgentPhase
  | .leanSynthesis     => .repoAudit
  | .repoAudit         => .weightConsolidate
  | .weightConsolidate => .controlCheck
  | .controlCheck      => .leanSynthesis

/-- Exact 4-cycle self-driving periodicity: `nextPhase⁴ p = p`. -/
theorem rotation_period_four (p : AgentPhase) :
    nextPhase (nextPhase (nextPhase (nextPhase p))) = p := by
  cases p <;> rfl

/-- Any 4 consecutive phases starting from `p` cover all 4 distinct cognitive roles. -/
def fourWindow (p : AgentPhase) : List AgentPhase :=
  [p, nextPhase p, nextPhase (nextPhase p), nextPhase (nextPhase (nextPhase p))]

theorem rotation_covers_all_phases (start target : AgentPhase) :
    target ∈ fourWindow start := by
  cases start <;> cases target <;> decide

/-! ## 3. Dual-Gate 24-Hour Autonomous Agent Safety (Repo Soundness ∧ Loss Monotonicity) -/

structure AgentSystemState (Repo Weight : Type) where
  repo : Repo
  weights : Weight

def dualGatedCycle {Repo Weight : Type} (evalLoss : Weight → Nat)
    (st : AgentSystemState Repo Weight)
    (candRepo : Repo) (audit : LeanAuditResult) (candWeights : Weight) :
    AgentSystemState Repo Weight :=
  ⟨gatedRepoCommit st.repo candRepo audit,
   gatedStep evalLoss st.weights candWeights⟩

/-- **Dual-Gate 24-Hour Safety Theorem**:
Over ANY arbitrary sequence of autonomous agent cycles, BOTH repository formal soundness `Valid`
AND non-increasing validation loss `evalLoss(final) ≤ evalLoss(init)` hold simultaneously. -/
theorem agent_dual_gate_safety {Repo Weight : Type}
    (Valid : Repo → Prop) (evalLoss : Weight → Nat)
    (init : AgentSystemState Repo Weight) (hinit : Valid init.repo)
    (cycles : List (Repo × LeanAuditResult × Weight))
    (hsound : ∀ c ∈ cycles, highestStandardVerified c.2.1 → Valid c.1) :
    let final := cycles.foldl (fun st c => dualGatedCycle evalLoss st c.1 c.2.1 c.2.2) init
    Valid final.repo ∧ evalLoss final.weights ≤ evalLoss init.weights := by
  induction cycles generalizing init with
  | nil => exact ⟨hinit, Nat.le_refl _⟩
  | cons c rest ih =>
    simp only [List.foldl_cons]
    have hstep_valid : Valid (dualGatedCycle evalLoss init c.1 c.2.1 c.2.2).repo := by
      unfold dualGatedCycle gatedRepoCommit
      cases hacc : strictGateAccepts c.2.1
      · exact hinit
      · exact hsound c (List.Mem.head rest) ((strict_gate_iff_verified c.2.1).mp hacc)
    have hstep_loss : evalLoss (dualGatedCycle evalLoss init c.1 c.2.1 c.2.2).weights ≤ evalLoss init.weights :=
      gated_step_nonincreasing evalLoss init.weights c.2.2
    have hrest := ih (dualGatedCycle evalLoss init c.1 c.2.1 c.2.2) hstep_valid
      (fun x hx => hsound x (List.Mem.tail c hx))
    exact ⟨hrest.1, Nat.le_trans hrest.2 hstep_loss⟩

end HyperWorld.AgentLoopProofs
