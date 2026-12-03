import HyperWorld.AgentLoopProofs

/-!
# Formal Proofs for the Zero-Human-In-The-Loop Self-Evolving Meta-Agent (`v1.1.0`)

Lean 4.36 (core only, no Mathlib, no `sorry`, no `native_decide`, no custom axioms) formalization
of the Darwin Gödel Machine (arXiv:2505.22954) & Verifier-Grounded Coevolution (arXiv:2607.17352)
invariants powering `rust_live_llm/src/meta_agent.rs`:

1. **DGM Evolutionary Archive Monotonicity (`archive_best_fitness_monotone`)**:
   * Appending any newly evaluated candidate to the archive never decreases `bestFitness`.
2. **Archive Formal Soundness Invariant (`archive_gated_insert_preserves_valid`)**:
   * Under `strictGateAccepts` gated insertion, every node in the archive satisfies `Valid` across
     arbitrary open-ended evolutionary generations.
3. **Bounded Self-Repair Loop Soundness (`repair_loop_preserves_valid`)**:
   * Regardless of how many failed intermediate proof drafts the LLM generates during compiler-error
     self-repair, the repository strictly preserves `Valid`.
4. **Unique Terminal AGI Milestone Stop Soundness (`terminal_goal_iff_all_milestones`)**:
   * The meta-agent stops ONLY when all 5 verifiable AGI milestone gates pass simultaneously.
-/

namespace HyperWorld.MetaAgentArchiveProofs

open HyperWorld.AgentLoopProofs

/-! ## 1. DGM Evolutionary Archive Monotonicity & Soundness -/

structure ArchiveNode (Artifact : Type) where
  artifact : Artifact
  fitness : Nat
  audit : LeanAuditResult
  deriving Repr

/-- Maximum fitness across an evolutionary archive. -/
def bestFitness {A : Type} : List (ArchiveNode A) → Nat
  | [] => 0
  | n :: rest => max n.fitness (bestFitness rest)

/-- **DGM Monotonic Peak Fitness Theorem**: inserting a new node into the archive never lowers
the archive's best recorded fitness. -/
theorem archive_best_fitness_monotone {A : Type} (n : ArchiveNode A) (arc : List (ArchiveNode A)) :
    bestFitness arc ≤ bestFitness (n :: arc) :=
  Nat.le_max_right n.fitness (bestFitness arc)

/-- Gated archive insertion: inserts candidate node iff its Lean audit passes the strict gate. -/
def gatedArchiveInsert {A : Type} (arc : List (ArchiveNode A)) (n : ArchiveNode A) :
    List (ArchiveNode A) :=
  if strictGateAccepts n.audit then n :: arc else arc

/-- **Archive Peak Fitness Monotone Under Gated Evolution**: across arbitrary generations of
gated insertions, `bestFitness` is strictly non-decreasing. -/
theorem archive_gated_evolution_monotone {A : Type}
    (init : List (ArchiveNode A)) (cands : List (ArchiveNode A)) :
    bestFitness init ≤ bestFitness (cands.foldl gatedArchiveInsert init) := by
  induction cands generalizing init with
  | nil => exact Nat.le_refl _
  | cons c rest ih =>
    simp only [List.foldl_cons]
    have hstep : bestFitness init ≤ bestFitness (gatedArchiveInsert init c) := by
      unfold gatedArchiveInsert
      cases strictGateAccepts c.audit
      · exact Nat.le_refl _
      · exact archive_best_fitness_monotone c init
    exact Nat.le_trans hstep (ih (gatedArchiveInsert init c))

/-- Every node in the archive satisfies soundness predicate `Valid`. -/
def archiveAllValid {A : Type} (Valid : A → Prop) (arc : List (ArchiveNode A)) : Prop :=
  ∀ n ∈ arc, Valid n.artifact

/-- **Archive Soundness Preservation**: if every strict-gate-verified candidate satisfies `Valid`,
then arbitrary DGM evolutionary generations preserve `archiveAllValid`. -/
theorem archive_gated_insert_preserves_valid {A : Type} (Valid : A → Prop)
    (init : List (ArchiveNode A)) (hinit : archiveAllValid Valid init)
    (cands : List (ArchiveNode A))
    (hsound : ∀ c ∈ cands, highestStandardVerified c.audit → Valid c.artifact) :
    archiveAllValid Valid (cands.foldl gatedArchiveInsert init) := by
  induction cands generalizing init with
  | nil => exact hinit
  | cons c rest ih =>
    simp only [List.foldl_cons]
    apply ih (gatedArchiveInsert init c)
    · unfold gatedArchiveInsert
      cases hacc : strictGateAccepts c.audit
      · exact hinit
      · intro x hx
        rcases List.mem_cons.mp hx with rfl | hmem
        · exact hsound x (List.Mem.head rest) ((strict_gate_iff_verified x.audit).mp hacc)
        · exact hinit x hmem
    · intro x hx
      exact hsound x (List.Mem.tail c hx)

/-! ## 2. Verifier-Grounded Self-Repair Loop Soundness -/

/-- Bounded compiler-guided repair loop: tries a list of LLM repair drafts in order, committing the
first draft that passes `strictGateAccepts`, otherwise keeping `cur` unchanged. -/
def repairAttempt {Repo : Type} (cur : Repo) : List (Repo × LeanAuditResult) → Repo
  | [] => cur
  | (cand, audit) :: rest =>
    if strictGateAccepts audit then cand else repairAttempt cur rest

/-- **Self-Repair Loop Soundness Theorem**: regardless of how many failed intermediate LLM drafts
occur, `repairAttempt` strictly preserves `Valid` (and reverts to `cur` if all rounds fail). -/
theorem repair_loop_preserves_valid {Repo : Type} (Valid : Repo → Prop)
    (cur : Repo) (hcur : Valid cur) (drafts : List (Repo × LeanAuditResult))
    (hsound : ∀ d ∈ drafts, highestStandardVerified d.2 → Valid d.1) :
    Valid (repairAttempt cur drafts) := by
  induction drafts with
  | nil => exact hcur
  | cons d rest ih =>
    unfold repairAttempt
    cases hacc : strictGateAccepts d.2
    · exact ih (fun x hx => hsound x (List.Mem.tail d hx))
    · exact hsound d (List.Mem.head rest) ((strict_gate_iff_verified d.2).mp hacc)

/-! ## 3. Unique Terminal AGI Milestone Stop Predicate -/

structure AGIMilestoneVector where
  llmInventedLeanOk : Bool
  repoTestsOk : Bool
  zeroForgettingOk : Bool
  archiveImprovedOk : Bool
  selfRecallOk : Bool
  deriving DecidableEq, Repr

def terminalGoalReached (m : AGIMilestoneVector) : Bool :=
  m.llmInventedLeanOk && m.repoTestsOk && m.zeroForgettingOk &&
  m.archiveImprovedOk && m.selfRecallOk

def allMilestonesSatisfied (m : AGIMilestoneVector) : Prop :=
  m.llmInventedLeanOk = true ∧ m.repoTestsOk = true ∧ m.zeroForgettingOk = true ∧
  m.archiveImprovedOk = true ∧ m.selfRecallOk = true

/-- **Terminal AGI Stop Soundness**: the autonomous meta-agent halts ONLY when every single
verifiable milestone gate passes simultaneously. -/
theorem terminal_goal_iff_all_milestones (m : AGIMilestoneVector) :
    terminalGoalReached m = true ↔ allMilestonesSatisfied m := by
  rcases m with ⟨a, b, c, d, e⟩
  unfold terminalGoalReached allMilestonesSatisfied
  cases a <;> cases b <;> cases c <;> cases d <;> cases e <;> simp

end HyperWorld.MetaAgentArchiveProofs
