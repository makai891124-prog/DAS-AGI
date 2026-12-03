import HyperWorld.Basic
import HyperWorld.Tracking
import HyperWorld.FieldChainControl

/-!
# Macro-System Key Proofs: Encoded Clifford+T Unitarity, Cellular Macro-Invariants, and F2 Bus

Lean 4.36 (core only, no Mathlib, no `sorry`, no `native_decide`, no custom axioms) formalization
of the key architectural guarantees of `hyperworld.qsystem`:

1. **Exact 2×2 Unitary Matrix Algebra over `ZOmega` (`Mat2ZOmega`)**:
   * `Mat2ZOmega.mul_assoc`: exact matrix associativity over `ℤ[ω]` ⇒ sequential and `O(log T)`
     parallel tree/prefix scans are mathematically identical.
   * `isScaledUnitary k U`: exact denominator-free unitarity `U† · U = 2^k · I` (equivalent to
     `(U / √2^k)† · (U / √2^k) = I`).
   * `scaledUnitary_mul`: exact closure under matrix multiplication (`k₁ + k₂`).
   * `gate_I/X/Z/H/S/T_unitary`: every generator of the universal 1-qubit Clifford+T set is
     machine-verified unitary.
   * `cliffordT_word_unitary`: **every arbitrary-length Clifford+T circuit** evaluated in the
     encoded ring engine is strictly unitary (`defect = 0` at every depth `T`).

2. **Cellular Macro-System Parallel Invariants (`MacroCells`)**:
   * `macro_zero_defect_preserved`: applying per-cell zero-defect chunk-snapped transitions across
     an `M`-cell macro-state preserves `defect = 0` for every cell at every macro-timestep.
   * `macro_cell_isolation`: updating cell `i`'s input stream leaves every uncoupled cell `j ≠ i`
     strictly invariant (zero cross-cell false positives).

3. **Float-Free `𝔽₂` Global Parity Bus & Symplectic Clifford Engine (`F2Bus`)**:
   * `parityBus_flip_detect`: flipping any single cell's parity bit strictly flips the global bus
     output (100% single-cell parity sensitivity with 0 floating-point operations).
   * `hadamard_symplectic_involutive` & `cnot_symplectic_involutive`: exact involutivity (`H² = I`,
     `CNOT² = I`) of the bit-sliced `𝔽₂` symplectic tableau update rules.
-/

namespace HyperWorld.MacroSystemProofs

open HyperWorld Quat FieldChainControl ZOmega

/-! ## 1. Exact 2×2 Matrices over `ZOmega` (`ℤ[ω]`) -/

/-- Exact 2×2 matrix with entries in `ℤ[ω]`. -/
structure Mat2ZOmega where
  a00 : ZOmega
  a01 : ZOmega
  a10 : ZOmega
  a11 : ZOmega
  deriving DecidableEq, Repr

namespace Mat2ZOmega

theorem ext {A B : Mat2ZOmega} (h00 : A.a00 = B.a00) (h01 : A.a01 = B.a01)
    (h10 : A.a10 = B.a10) (h11 : A.a11 = B.a11) : A = B := by
  cases A; cases B; cases h00; cases h01; cases h10; cases h11; rfl

def id : Mat2ZOmega := ⟨ZOmega.one, ZOmega.zero, ZOmega.zero, ZOmega.one⟩

def scaleInt (s : Int) (A : Mat2ZOmega) : Mat2ZOmega :=
  let zs : ZOmega := ⟨s, 0, 0, 0⟩
  ⟨zs * A.a00, zs * A.a01, zs * A.a10, zs * A.a11⟩

def mul (A B : Mat2ZOmega) : Mat2ZOmega :=
  ⟨A.a00 * B.a00 + A.a01 * B.a10,
   A.a00 * B.a01 + A.a01 * B.a11,
   A.a10 * B.a00 + A.a11 * B.a10,
   A.a10 * B.a01 + A.a11 * B.a11⟩

def dagger (A : Mat2ZOmega) : Mat2ZOmega :=
  ⟨ZOmega.conj A.a00, ZOmega.conj A.a10, ZOmega.conj A.a01, ZOmega.conj A.a11⟩

instance : Mul Mat2ZOmega := ⟨mul⟩

@[simp] theorem mul_a00 (A B : Mat2ZOmega) : (A * B).a00 = A.a00 * B.a00 + A.a01 * B.a10 := rfl
@[simp] theorem mul_a01 (A B : Mat2ZOmega) : (A * B).a01 = A.a00 * B.a01 + A.a01 * B.a11 := rfl
@[simp] theorem mul_a10 (A B : Mat2ZOmega) : (A * B).a10 = A.a10 * B.a00 + A.a11 * B.a10 := rfl
@[simp] theorem mul_a11 (A B : Mat2ZOmega) : (A * B).a11 = A.a10 * B.a01 + A.a11 * B.a11 := rfl
@[simp] theorem dagger_a00 (A : Mat2ZOmega) : (dagger A).a00 = ZOmega.conj A.a00 := rfl
@[simp] theorem dagger_a01 (A : Mat2ZOmega) : (dagger A).a01 = ZOmega.conj A.a10 := rfl
@[simp] theorem dagger_a10 (A : Mat2ZOmega) : (dagger A).a10 = ZOmega.conj A.a01 := rfl
@[simp] theorem dagger_a11 (A : Mat2ZOmega) : (dagger A).a11 = ZOmega.conj A.a11 := rfl

private theorem zomega_add_assoc (x y z : ZOmega) : x + y + z = x + (y + z) := by
  apply ZOmega.ext <;> simp only [ZOmega.add_c0, ZOmega.add_c1, ZOmega.add_c2, ZOmega.add_c3] <;> grind

private theorem zomega_left_distrib (x y z : ZOmega) : x * (y + z) = x * y + x * z := by
  apply ZOmega.ext <;>
    simp only [ZOmega.add_c0, ZOmega.add_c1, ZOmega.add_c2, ZOmega.add_c3,
      ZOmega.mul_c0, ZOmega.mul_c1, ZOmega.mul_c2, ZOmega.mul_c3] <;> grind

private theorem zomega_right_distrib (x y z : ZOmega) : (x + y) * z = x * z + y * z := by
  apply ZOmega.ext <;>
    simp only [ZOmega.add_c0, ZOmega.add_c1, ZOmega.add_c2, ZOmega.add_c3,
      ZOmega.mul_c0, ZOmega.mul_c1, ZOmega.mul_c2, ZOmega.mul_c3] <;> grind

private theorem zomega_conj_add (x y : ZOmega) : ZOmega.conj (x + y) = ZOmega.conj x + ZOmega.conj y := by
  apply ZOmega.ext <;>
    simp only [ZOmega.conj_c0, ZOmega.conj_c1, ZOmega.conj_c2, ZOmega.conj_c3,
      ZOmega.add_c0, ZOmega.add_c1, ZOmega.add_c2, ZOmega.add_c3] <;> grind

private theorem zomega_add_comm (x y : ZOmega) : x + y = y + x := by
  apply ZOmega.ext <;> simp only [ZOmega.add_c0, ZOmega.add_c1, ZOmega.add_c2, ZOmega.add_c3] <;> grind

private theorem zomega_mul_zero (x : ZOmega) : x * ZOmega.zero = ZOmega.zero := by
  apply ZOmega.ext <;> simp only [ZOmega.zero, ZOmega.mul_c0, ZOmega.mul_c1, ZOmega.mul_c2, ZOmega.mul_c3] <;> grind

private theorem zomega_zero_mul (x : ZOmega) : ZOmega.zero * x = ZOmega.zero := by
  apply ZOmega.ext <;> simp only [ZOmega.zero, ZOmega.mul_c0, ZOmega.mul_c1, ZOmega.mul_c2, ZOmega.mul_c3] <;> grind

private theorem zomega_add_zero (x : ZOmega) : x + ZOmega.zero = x := by
  apply ZOmega.ext <;> simp only [ZOmega.zero, ZOmega.add_c0, ZOmega.add_c1, ZOmega.add_c2, ZOmega.add_c3] <;> grind

private theorem zomega_zero_add (x : ZOmega) : ZOmega.zero + x = x := by
  apply ZOmega.ext <;> simp only [ZOmega.zero, ZOmega.add_c0, ZOmega.add_c1, ZOmega.add_c2, ZOmega.add_c3] <;> grind

private theorem zomega_one_mul (x : ZOmega) : ZOmega.one * x = x := by
  apply ZOmega.ext <;> simp only [ZOmega.one, ZOmega.mul_c0, ZOmega.mul_c1, ZOmega.mul_c2, ZOmega.mul_c3] <;> grind

private theorem zomega_mul_one (x : ZOmega) : x * ZOmega.one = x := by
  apply ZOmega.ext <;> simp only [ZOmega.one, ZOmega.mul_c0, ZOmega.mul_c1, ZOmega.mul_c2, ZOmega.mul_c3] <;> grind

private theorem zomega_int_mul (m n : Int) :
    (⟨m, 0, 0, 0⟩ : ZOmega) * ⟨n, 0, 0, 0⟩ = ⟨m * n, 0, 0, 0⟩ := by
  apply ZOmega.ext <;> simp only [ZOmega.mul_c0, ZOmega.mul_c1, ZOmega.mul_c2, ZOmega.mul_c3] <;> grind

private theorem zomega_mul_scale (a s b : ZOmega) : a * (s * b) = s * (a * b) := by
  rw [← ZOmega.mul_assoc, ZOmega.mul_comm a s, ZOmega.mul_assoc]

/-- **Exact Associativity of `Mat2ZOmega`**: guarantees exact equivalence between sequential
circuit execution and `O(log T)` parallel binary-tree / prefix scans in the encoded engine. -/
theorem mul_assoc (A B C : Mat2ZOmega) : A * B * C = A * (B * C) := by
  apply ext
  · simp only [mul_a00, mul_a01, mul_a10, zomega_left_distrib, zomega_right_distrib, ZOmega.mul_assoc]
    rw [zomega_add_assoc, zomega_add_assoc]
    congr 1
    rw [← zomega_add_assoc, zomega_add_comm (A.a01 * (B.a10 * C.a00)), zomega_add_assoc]
  · simp only [mul_a00, mul_a01, mul_a11, zomega_left_distrib, zomega_right_distrib, ZOmega.mul_assoc]
    rw [zomega_add_assoc, zomega_add_assoc]
    congr 1
    rw [← zomega_add_assoc, zomega_add_comm (A.a01 * (B.a10 * C.a01)), zomega_add_assoc]
  · simp only [mul_a00, mul_a10, mul_a11, zomega_left_distrib, zomega_right_distrib, ZOmega.mul_assoc]
    rw [zomega_add_assoc, zomega_add_assoc]
    congr 1
    rw [← zomega_add_assoc, zomega_add_comm (A.a11 * (B.a10 * C.a00)), zomega_add_assoc]
  · simp only [mul_a01, mul_a10, mul_a11, zomega_left_distrib, zomega_right_distrib, ZOmega.mul_assoc]
    rw [zomega_add_assoc, zomega_add_assoc]
    congr 1
    rw [← zomega_add_assoc, zomega_add_comm (A.a11 * (B.a10 * C.a01)), zomega_add_assoc]

/-- Adjoint anti-homomorphism: `(A * B)† = B† * A†`. -/
theorem dagger_mul (A B : Mat2ZOmega) : dagger (A * B) = dagger B * dagger A := by
  apply ext <;>
    simp only [dagger_a00, dagger_a01, dagger_a10, dagger_a11,
      mul_a00, mul_a01, mul_a10, mul_a11, zomega_conj_add, ZOmega.conj_mul, ZOmega.mul_comm]

theorem mul_scaleInt (A : Mat2ZOmega) (s : Int) (B : Mat2ZOmega) :
    A * scaleInt s B = scaleInt s (A * B) := by
  apply ext <;>
    simp only [scaleInt, mul_a00, mul_a01, mul_a10, mul_a11, zomega_left_distrib, zomega_mul_scale]

theorem scaleInt_mul (s : Int) (A B : Mat2ZOmega) :
    scaleInt s A * B = scaleInt s (A * B) := by
  apply ext <;>
    simp only [scaleInt, mul_a00, mul_a01, mul_a10, mul_a11, zomega_left_distrib, ZOmega.mul_assoc]

theorem scaleInt_scaleInt (s t : Int) (A : Mat2ZOmega) :
    scaleInt s (scaleInt t A) = scaleInt (s * t) A := by
  apply ext <;> simp only [scaleInt, ← ZOmega.mul_assoc, zomega_int_mul]

theorem mul_id (A : Mat2ZOmega) : A * id = A := by
  apply ext <;>
    simp only [id, mul_a00, mul_a01, mul_a10, mul_a11,
      zomega_mul_one, zomega_mul_zero, zomega_add_zero, zomega_zero_add]

theorem id_mul (A : Mat2ZOmega) : id * A = A := by
  apply ext <;>
    simp only [id, mul_a00, mul_a01, mul_a10, mul_a11,
      zomega_one_mul, zomega_zero_mul, zomega_add_zero, zomega_zero_add]

/-- Denominator-free exact unitarity: `U† · U = 2^k · I`, representing `(U / √2^k) ∈ U(2)`. -/
def isScaledUnitary (k : Nat) (U : Mat2ZOmega) : Prop :=
  dagger U * U = scaleInt (Int.ofNat (2 ^ k)) id

theorem isScaledUnitary_id : isScaledUnitary 0 id := by
  unfold isScaledUnitary; decide

/-- **Exact Unitary Closure**: multiplying two encoded unitaries preserves exact scaled unitarity
with additive valuation exponent `k1 + k2` (zero conformal distortion). -/
theorem scaledUnitary_mul {k1 k2 : Nat} {U V : Mat2ZOmega}
    (hU : isScaledUnitary k1 U) (hV : isScaledUnitary k2 V) :
    isScaledUnitary (k1 + k2) (U * V) := by
  unfold isScaledUnitary at hU hV ⊢
  rw [dagger_mul, mul_assoc, ← mul_assoc (dagger U) U V, hU, scaleInt_mul, id_mul,
    mul_scaleInt, hV, scaleInt_scaleInt]
  have hpow : Int.ofNat (2 ^ k1) * Int.ofNat (2 ^ k2) = Int.ofNat (2 ^ (k1 + k2)) := by
    rw [Nat.pow_add]
    rfl
  rw [hpow]

/-! ### Universal 1-qubit Clifford+T gate set in `Mat2ZOmega` -/

inductive Gate1Q where
  | I | X | Z | H | S | T
  deriving DecidableEq, Repr

/-- Encoded numerator matrix of each Clifford+T gate (`H` carries valuation exponent `k = 1`, others `k = 0`). -/
def gateMat : Gate1Q → Mat2ZOmega
  | .I => id
  | .X => ⟨ZOmega.zero, ZOmega.one, ZOmega.one, ZOmega.zero⟩
  | .Z => ⟨ZOmega.one, ZOmega.zero, ZOmega.zero, -ZOmega.one⟩
  | .H => ⟨ZOmega.one, ZOmega.one, ZOmega.one, -ZOmega.one⟩
  | .S => ⟨ZOmega.one, ZOmega.zero, ZOmega.zero, ZOmega.imagI⟩
  | .T => ⟨ZOmega.one, ZOmega.zero, ZOmega.zero, ZOmega.omega⟩

/-- Valuation exponent `k` (power of `1/√2`) per gate: `1` for `H`, `0` for all others. -/
def gateVal : Gate1Q → Nat
  | .H => 1
  | _  => 0

theorem gate_unitary (g : Gate1Q) : isScaledUnitary (gateVal g) (gateMat g) := by
  cases g <;> unfold isScaledUnitary <;> decide

/-- Encoded circuit product `U(w) = g_T · ... · g_1` and total valuation exponent `val(w)`. -/
def circuitMat (w : List Gate1Q) : Mat2ZOmega :=
  w.foldl (fun acc g => gateMat g * acc) id

def circuitVal (w : List Gate1Q) : Nat :=
  w.foldl (fun acc g => gateVal g + acc) 0

/-- **Arbitrary-Depth Clifford+T Exact Unitarity Theorem**:
Every finite sequence `w` of universal 1-qubit Clifford+T gates evaluated in the encoded
`Z[ω, 1/√2]` engine is strictly unitary (`U† U = 2^{val(w)} I`) with zero floating-point drift. -/
theorem cliffordT_word_unitary (w : List Gate1Q) :
    isScaledUnitary (circuitVal w) (circuitMat w) := by
  have key : ∀ (l : List Gate1Q) (U : Mat2ZOmega) (k : Nat),
      isScaledUnitary k U →
      isScaledUnitary (l.foldl (fun acc g => gateVal g + acc) k)
        (l.foldl (fun acc g => gateMat g * acc) U) := by
    intro l
    induction l with
    | nil => intro U k hU; exact hU
    | cons g rest ih =>
      intro U k hU
      exact ih (gateMat g * U) (gateVal g + k) (scaledUnitary_mul (gate_unitary g) hU)
  exact key w id 0 isScaledUnitary_id

end Mat2ZOmega

/-! ## 2. Cellular Macro-System Parallel Invariants -/

/-- All cells in an `M`-cell macro-state satisfy the zero-point conformal invariant `defect = 0`. -/
def allZeroDefect {α : Type} [Lean.Grind.CommRing α] (cells : List (Quat α)) : Prop :=
  ∀ q ∈ cells, defect q = 0

/-- Parallel macro-step: each cell evolves via its local chunk transition followed by zero-point snap. -/
def macroStep {α Input : Type} [Lean.Grind.CommRing α]
    (stepCell : Quat α → Input → Quat α)
    (snap : Quat α → Quat α)
    (cells : List (Quat α)) (inputs : List Input) : List (Quat α) :=
  List.zipWith (fun q u => snap (stepCell q u)) cells inputs

/-- **Macro-System Zero-Defect Preservation Theorem**:
If `snap` projects onto the zero-defect manifold, then every cell in the `M`-cell macro-system
remains strictly at `defect = 0` after every parallel macro-step (and hence across arbitrary horizons). -/
theorem macro_zero_defect_preserved {α Input : Type} [Lean.Grind.CommRing α]
    (stepCell : Quat α → Input → Quat α)
    (snap : Quat α → Quat α)
    (hsnap : ∀ q, defect (snap q) = 0)
    (cells : List (Quat α)) (inputs : List Input) :
    allZeroDefect (macroStep stepCell snap cells inputs) := by
  induction cells generalizing inputs with
  | nil =>
    intro q hq
    simp [macroStep] at hq
  | cons c cs ih =>
    cases inputs with
    | nil =>
      intro q hq
      simp [macroStep] at hq
    | cons u us =>
      intro q hq
      simp only [macroStep, List.zipWith_cons_cons, List.mem_cons] at hq
      rcases hq with rfl | hrest
      · exact hsnap (stepCell c u)
      · exact ih us q hrest

/-- **Macro-Cell Isolation Theorem**:
In the parallel intra-cell scan stage, perturbing the input stream at cell `i` leaves every other
cell `j ≠ i` strictly unchanged (guaranteeing 0 cross-cell false positives). -/
theorem macro_cell_isolation {α Input : Type} [Lean.Grind.CommRing α]
    (f : Quat α → Input → Quat α) (cells : List (Quat α))
    (inA inB : List Input) (j : Nat)
    (hj_c : j < cells.length) (hj_a : j < inA.length) (hj_b : j < inB.length)
    (heq : inA[j] = inB[j]) :
    (List.zipWith f cells inA)[j]'(by simp; omega) =
    (List.zipWith f cells inB)[j]'(by simp; omega) := by
  simp only [List.getElem_zipWith, heq]

/-! ## 3. Float-Free `𝔽₂` Global Parity Bus & Symplectic Clifford Involutivity -/

/-- Global XOR parity reduction across `M` cells (0 floating-point operations). -/
def parityBus (bits : List Bool) : Bool :=
  bits.foldl xor false

/-- Flip the `i`-th bit in a list of cell parity bits. -/
def flipAt : Nat → List Bool → List Bool
  | _, [] => []
  | 0, b :: bs => (!b) :: bs
  | n + 1, b :: bs => b :: flipAt n bs

private theorem foldl_xor_not (acc : Bool) (bs : List Bool) :
    bs.foldl xor (!acc) = !(bs.foldl xor acc) := by
  induction bs generalizing acc with
  | nil => rfl
  | cons b rest ih =>
    simp only [List.foldl_cons]
    have h : xor (!acc) b = !(xor acc b) := by cases acc <;> cases b <;> rfl
    rw [h]
    exact ih (xor acc b)

/-- **Global `𝔽₂` Bus Single-Bit Flip Detection Theorem**:
Flipping any single cell's parity bit `i < M` strictly inverts the global `𝔽₂` parity bus output,
guaranteeing 100% global single-bit parity sensitivity with 0 floating-point arithmetic. -/
theorem parityBus_flip_detect (bits : List Bool) (i : Nat) (hi : i < bits.length) :
    parityBus (flipAt i bits) = !(parityBus bits) := by
  unfold parityBus
  have key : ∀ (bs : List Bool) (idx : Nat) (acc : Bool),
      idx < bs.length → (flipAt idx bs).foldl xor acc = !(bs.foldl xor acc) := by
    intro bs
    induction bs with
    | nil => intro idx _ h; cases h
    | cons b rest ih =>
      intro idx acc h
      cases idx with
      | zero =>
        simp only [flipAt, List.foldl_cons]
        have hxor : xor acc (!b) = !(xor acc b) := by cases acc <;> cases b <;> rfl
        rw [hxor]
        exact foldl_xor_not (xor acc b) rest
      | succ k =>
        simp only [flipAt, List.foldl_cons]
        exact ih k (xor acc b) (Nat.lt_of_succ_lt_succ h)
  exact key bits i false hi

/-- Single-row `𝔽₂` symplectic Hadamard update `(x, z, r) ↦ (z, x, r ⊕ (x ∧ z))`. -/
def sympH (s : Bool × Bool × Bool) : Bool × Bool × Bool :=
  (s.2.1, s.1, xor s.2.2 (s.1 && s.2.1))

/-- Single-row `𝔽₂` symplectic CNOT update on `(xc, zc, xt, zt, r)`. -/
def sympCNOT (s : Bool × Bool × Bool × Bool × Bool) : Bool × Bool × Bool × Bool × Bool :=
  let xc := s.1
  let zc := s.2.1
  let xt := s.2.2.1
  let zt := s.2.2.2.1
  let r  := s.2.2.2.2
  (xc, xor zc zt, xor xt xc, zt, xor r (xc && zt && !(xor xt zc)))

/-- Exact reversibility (`H² = I`) of the bit-sliced `𝔽₂` Hadamard tableau rule. -/
theorem hadamard_symplectic_involutive (s : Bool × Bool × Bool) :
    sympH (sympH s) = s := by
  rcases s with ⟨x, z, r⟩
  cases x <;> cases z <;> cases r <;> rfl

/-- Exact reversibility (`CNOT² = I`) of the bit-sliced `𝔽₂` CNOT tableau rule. -/
theorem cnot_symplectic_involutive (s : Bool × Bool × Bool × Bool × Bool) :
    sympCNOT (sympCNOT s) = s := by
  rcases s with ⟨xc, zc, xt, zt, r⟩
  cases xc <;> cases zc <;> cases xt <;> cases zt <;> cases r <;> rfl

end HyperWorld.MacroSystemProofs
