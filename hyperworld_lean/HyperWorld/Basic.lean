/-!
# HyperWorld: exact algebraic facts behind the quaternion / dual-quaternion scan

Everything here is stated over an arbitrary commutative ring in the sense of Lean core's
`Lean.Grind.CommRing` (so in particular over `Int`), never over IEEE floats.
No Mathlib is used; the polynomial identities are discharged by core `grind`'s
commutative-ring normalizer.
-/

namespace HyperWorld

/-! ## 1. Quaternions -/

/-- A quaternion `w + x i + y j + z k` with coefficients in `α`. -/
structure Quat (α : Type) where
  w : α
  x : α
  y : α
  z : α
  deriving Repr

namespace Quat

theorem ext {α : Type} {p q : Quat α} (hw : p.w = q.w) (hx : p.x = q.x) (hy : p.y = q.y)
    (hz : p.z = q.z) : p = q := by
  cases p; cases q; cases hw; cases hx; cases hy; cases hz; rfl

variable {α : Type} [Lean.Grind.CommRing α]

/-- Hamilton product, convention `i * j = k`. -/
def mul (p q : Quat α) : Quat α :=
  ⟨p.w * q.w - p.x * q.x - p.y * q.y - p.z * q.z,
   p.w * q.x + p.x * q.w + p.y * q.z - p.z * q.y,
   p.w * q.y - p.x * q.z + p.y * q.w + p.z * q.x,
   p.w * q.z + p.x * q.y - p.y * q.x + p.z * q.w⟩

instance : Mul (Quat α) := ⟨mul⟩
instance : Add (Quat α) := ⟨fun p q => ⟨p.w + q.w, p.x + q.x, p.y + q.y, p.z + q.z⟩⟩
instance : Neg (Quat α) := ⟨fun q => ⟨-q.w, -q.x, -q.y, -q.z⟩⟩

/-- Quaternion conjugate `w - x i - y j - z k`. -/
def conj (q : Quat α) : Quat α := ⟨q.w, -q.x, -q.y, -q.z⟩

/-- Squared norm `w² + x² + y² + z²`. -/
def normSq (q : Quat α) : α := q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z

@[simp] theorem mul_w (p q : Quat α) :
    (p * q).w = p.w * q.w - p.x * q.x - p.y * q.y - p.z * q.z := rfl
@[simp] theorem mul_x (p q : Quat α) :
    (p * q).x = p.w * q.x + p.x * q.w + p.y * q.z - p.z * q.y := rfl
@[simp] theorem mul_y (p q : Quat α) :
    (p * q).y = p.w * q.y - p.x * q.z + p.y * q.w + p.z * q.x := rfl
@[simp] theorem mul_z (p q : Quat α) :
    (p * q).z = p.w * q.z + p.x * q.y - p.y * q.x + p.z * q.w := rfl
@[simp] theorem add_w (p q : Quat α) : (p + q).w = p.w + q.w := rfl
@[simp] theorem add_x (p q : Quat α) : (p + q).x = p.x + q.x := rfl
@[simp] theorem add_y (p q : Quat α) : (p + q).y = p.y + q.y := rfl
@[simp] theorem add_z (p q : Quat α) : (p + q).z = p.z + q.z := rfl
@[simp] theorem neg_w (q : Quat α) : (-q).w = -q.w := rfl
@[simp] theorem neg_x (q : Quat α) : (-q).x = -q.x := rfl
@[simp] theorem neg_y (q : Quat α) : (-q).y = -q.y := rfl
@[simp] theorem neg_z (q : Quat α) : (-q).z = -q.z := rfl
@[simp] theorem conj_w (q : Quat α) : (conj q).w = q.w := rfl
@[simp] theorem conj_x (q : Quat α) : (conj q).x = -q.x := rfl
@[simp] theorem conj_y (q : Quat α) : (conj q).y = -q.y := rfl
@[simp] theorem conj_z (q : Quat α) : (conj q).z = -q.z := rfl

/-- Sanity check of the convention: `i * j = k`, `j * k = i`, `k * i = j`, `i * i = -1`. -/
theorem basis_mul :
    (⟨0, 1, 0, 0⟩ * ⟨0, 0, 1, 0⟩ : Quat α) = ⟨0, 0, 0, 1⟩ ∧
    (⟨0, 0, 1, 0⟩ * ⟨0, 0, 0, 1⟩ : Quat α) = ⟨0, 1, 0, 0⟩ ∧
    (⟨0, 0, 0, 1⟩ * ⟨0, 1, 0, 0⟩ : Quat α) = ⟨0, 0, 1, 0⟩ ∧
    (⟨0, 1, 0, 0⟩ * ⟨0, 1, 0, 0⟩ : Quat α) = ⟨-1, 0, 0, 0⟩ := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> apply ext <;> simp only [mul_w, mul_x, mul_y, mul_z] <;> grind

/-- Hamilton multiplication is associative over every commutative ring. -/
theorem mul_assoc (p q r : Quat α) : p * q * r = p * (q * r) := by
  apply ext <;> simp only [mul_w, mul_x, mul_y, mul_z] <;> grind

/-- Specialisation of `Quat.mul_assoc` to `Int`. -/
theorem mul_assoc_int (p q r : Quat Int) : p * q * r = p * (q * r) := mul_assoc p q r

/-- Euler's four-square identity: `normSq (p * q) = normSq p * normSq q`. -/
theorem normSq_mul (p q : Quat α) : normSq (p * q) = normSq p * normSq q := by
  simp only [normSq, mul_w, mul_x, mul_y, mul_z]; grind

/-- Specialisation of Euler's four-square identity to `Int`. -/
theorem normSq_mul_int (p q : Quat Int) : normSq (p * q) = normSq p * normSq q :=
  normSq_mul p q

/-- Component `a ∈ {0,1,2,3}` ↦ `w, x, y, z`. -/
def get (q : Quat α) (a : Fin 4) : α :=
  match a.val with
  | 0 => q.w
  | 1 => q.x
  | 2 => q.y
  | _ => q.z

theorem get_neg (q : Quat α) (a : Fin 4) : (-q).get a = -(q.get a) := by
  unfold get; split <;> rfl

/-- The 4×4 quadratic readout `q_a * q_b` (outer product of `q` with itself). -/
def outer (q : Quat α) (a b : Fin 4) : α := q.get a * q.get b

/-- Sign invariance of the quadratic readout: `(-q)_a (-q)_b = q_a q_b` for all `a b`. -/
theorem outer_neg (q : Quat α) : outer (-q) = outer q := by
  funext a b
  simp only [outer, get_neg]
  grind

/-- Componentwise form of `outer_neg`. -/
theorem outer_neg_apply (q : Quat α) (a b : Fin 4) :
    (-q).get a * (-q).get b = q.get a * q.get b :=
  congrFun (congrFun (outer_neg q) a) b

/-- Rotation (sandwich) action `v ↦ q * v * conj q`. -/
def rotate (q v : Quat α) : Quat α := q * v * conj q

/-- `q` and `-q` induce the same sandwich action, on every quaternion `v`. -/
theorem rotate_neg (q v : Quat α) : rotate (-q) v = rotate q v := by
  unfold rotate
  apply ext <;>
    simp only [mul_w, mul_x, mul_y, mul_z, neg_w, neg_x, neg_y, neg_z,
      conj_w, conj_x, conj_y, conj_z] <;> grind

/-- `q` and `-q` give the same rotation of a pure quaternion `v` (`v.w = 0`). -/
theorem rotate_neg_pure (q v : Quat α) (_hv : v.w = 0) : rotate (-q) v = rotate q v :=
  rotate_neg q v

/-- The real part of `q * v * conj q` is `normSq q * v.w`. -/
theorem rotate_w (q v : Quat α) : (rotate q v).w = normSq q * v.w := by
  simp only [rotate, normSq, mul_w, mul_x, mul_y, mul_z, conj_w, conj_x, conj_y, conj_z]
  grind

/-- The sandwich action maps pure quaternions to pure quaternions. -/
theorem rotate_pure (q v : Quat α) (hv : v.w = 0) : (rotate q v).w = 0 := by
  rw [rotate_w, hv]; grind

/-- `inner r d = w_r w_d + x_r x_d + y_r y_d + z_r z_d` (= real part of `r * conj d`). -/
def inner (r d : Quat α) : α := r.w * d.w + r.x * d.x + r.y * d.y + r.z * d.z

theorem inner_eq_mul_conj_w (r d : Quat α) : inner r d = (r * conj d).w := by
  simp only [inner, mul_w, conj_w, conj_x, conj_y, conj_z]; grind

end Quat

/-! ## 2. Dual quaternions -/

/-- A dual quaternion `r + ε d` (`ε² = 0`). -/
structure DQuat (α : Type) where
  r : Quat α
  d : Quat α
  deriving Repr

namespace DQuat

open Quat

theorem ext {α : Type} {a b : DQuat α} (hr : a.r = b.r) (hd : a.d = b.d) : a = b := by
  cases a; cases b; cases hr; cases hd; rfl

variable {α : Type} [Lean.Grind.CommRing α]

/-- `(r1, d1) * (r2, d2) = (r1 * r2, r1 * d2 + d1 * r2)`. -/
instance : Mul (DQuat α) := ⟨fun a b => ⟨a.r * b.r, a.r * b.d + a.d * b.r⟩⟩

@[simp] theorem mul_r (a b : DQuat α) : (a * b).r = a.r * b.r := rfl
@[simp] theorem mul_d (a b : DQuat α) : (a * b).d = a.r * b.d + a.d * b.r := rfl

/-- Dual-quaternion multiplication is associative over every commutative ring. -/
theorem mul_assoc (a b c : DQuat α) : a * b * c = a * (b * c) := by
  apply ext
  · simp only [mul_r]; exact Quat.mul_assoc _ _ _
  · simp only [mul_r, mul_d]
    apply Quat.ext <;>
      simp only [Quat.mul_w, Quat.mul_x, Quat.mul_y, Quat.mul_z,
        Quat.add_w, Quat.add_x, Quat.add_y, Quat.add_z] <;> grind

/-- Specialisation of `DQuat.mul_assoc` to `Int`. -/
theorem mul_assoc_int (a b c : DQuat Int) : a * b * c = a * (b * c) := mul_assoc a b c

/-- Exact identity behind the unit constraint:
`inner (r1 r2) (r1 d2 + d1 r2) = |r1|² inner r2 d2 + |r2|² inner r1 d1`. -/
theorem inner_mul (a b : DQuat α) :
    Quat.inner (a * b).r (a * b).d
      = Quat.normSq a.r * Quat.inner b.r b.d + Quat.normSq b.r * Quat.inner a.r a.d := by
  simp only [mul_r, mul_d, Quat.inner, Quat.normSq, Quat.mul_w, Quat.mul_x, Quat.mul_y,
    Quat.mul_z, Quat.add_w, Quat.add_x, Quat.add_y, Quat.add_z]
  grind

/-- Unit dual quaternion: `‖r‖² = 1` and `⟨r, d⟩ = 0`. -/
def IsUnitDual (a : DQuat α) : Prop := Quat.normSq a.r = 1 ∧ Quat.inner a.r a.d = 0

/-- The constraint `⟨r, d⟩ = 0` is preserved by multiplication
(it does not even need the norm hypotheses). -/
theorem inner_mul_eq_zero (a b : DQuat α) (ha : Quat.inner a.r a.d = 0)
    (hb : Quat.inner b.r b.d = 0) : Quat.inner (a * b).r (a * b).d = 0 := by
  rw [inner_mul, ha, hb]; grind

/-- Product of unit dual quaternions is a unit dual quaternion. -/
theorem IsUnitDual.mul {a b : DQuat α} (ha : IsUnitDual a) (hb : IsUnitDual b) :
    IsUnitDual (a * b) := by
  refine ⟨?_, inner_mul_eq_zero a b ha.2 hb.2⟩
  rw [mul_r, Quat.normSq_mul, ha.1, hb.1]; grind

end DQuat

/-! ## 3. Every bracketing of an associative reduction equals the left fold -/

/-- A bracketing (binary tree) whose leaves are the inputs, in order. -/
inductive Tree (β : Type) where
  | leaf : β → Tree β
  | node : Tree β → Tree β → Tree β

namespace Tree

variable {β : Type}

/-- Evaluate a bracketing with the binary operation `op`. -/
def eval (op : β → β → β) : Tree β → β
  | leaf a => a
  | node l r => op (eval op l) (eval op r)

/-- In-order list of leaves. -/
def leaves : Tree β → List β
  | leaf a => [a]
  | node l r => leaves l ++ leaves r

theorem leaves_ne_nil (t : Tree β) : t.leaves ≠ [] := by
  induction t with
  | leaf a => simp [leaves]
  | node l r ihl _ => simp [leaves, ihl]

/-- Accumulator form: folding the leaves of `t` onto `acc` is `op acc (eval op t)`. -/
theorem foldl_leaves (op : β → β → β) (assoc : ∀ a b c, op (op a b) c = op a (op b c))
    (t : Tree β) (acc : β) : t.leaves.foldl op acc = op acc (t.eval op) := by
  induction t generalizing acc with
  | leaf a => rfl
  | node l r ihl ihr =>
    simp only [leaves, eval, List.foldl_append, ihl, ihr, assoc]

/-- **Any bracketing equals the sequential left fold.** If the leaves of `t` are
`x :: xs`, then evaluating `t` with an associative `op` gives `xs.foldl op x`. -/
theorem eval_eq_foldl (op : β → β → β) (assoc : ∀ a b c, op (op a b) c = op a (op b c))
    (t : Tree β) (x : β) (xs : List β) (h : t.leaves = x :: xs) :
    t.eval op = xs.foldl op x := by
  induction t generalizing x xs with
  | leaf a =>
    simp only [leaves, List.cons.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    rfl
  | node l r ihl _ =>
    obtain ⟨y, ys, hl⟩ := List.exists_cons_of_ne_nil (leaves_ne_nil l)
    simp only [leaves, hl, List.cons_append, List.cons.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    rw [List.foldl_append, ← ihl _ _ hl, foldl_leaves op assoc r]
    rfl

/-- Two bracketings of the same input sequence evaluate to the same value. -/
theorem eval_eq_of_leaves_eq (op : β → β → β)
    (assoc : ∀ a b c, op (op a b) c = op a (op b c)) (s t : Tree β)
    (h : s.leaves = t.leaves) : s.eval op = t.eval op := by
  obtain ⟨x, xs, hs⟩ := List.exists_cons_of_ne_nil (leaves_ne_nil s)
  rw [eval_eq_foldl op assoc s x xs hs, eval_eq_foldl op assoc t x xs (h ▸ hs)]

end Tree

/-! ## 4. The concrete pairwise (tree) reduction -/

section PairReduce

variable {β : Type}

/-- One pass: `[x0, x1, x2, x3, ..] ↦ [op x0 x1, op x2 x3, ..]`; an odd last element is
carried over unchanged. -/
def pairPass (op : β → β → β) : List β → List β
  | [] => []
  | [a] => [a]
  | a :: b :: rest => op a b :: pairPass op rest

theorem pairPass_length (op : β → β → β) :
    ∀ l : List β, (pairPass op l).length = (l.length + 1) / 2
  | [] => by simp [pairPass]
  | [_] => by simp [pairPass]
  | _ :: _ :: rest => by
    simp only [pairPass, List.length_cons, pairPass_length op rest]
    omega

theorem pairPass_ne_nil (op : β → β → β) (l : List β) (h : l ≠ []) : pairPass op l ≠ [] := by
  intro h'
  have := pairPass_length op l
  rw [h'] at this
  cases l with
  | nil => exact h rfl
  | cons _ _ => simp at this; omega

/-- A single pass preserves the left fold (accumulator form). -/
theorem foldl_pairPass (op : β → β → β) (assoc : ∀ a b c, op (op a b) c = op a (op b c)) :
    ∀ (l : List β) (acc : β), (pairPass op l).foldl op acc = l.foldl op acc
  | [], _ => rfl
  | [_], _ => rfl
  | a :: b :: rest, acc => by
    simp only [pairPass, List.foldl_cons, foldl_pairPass op assoc rest, assoc]

/-- A single pass preserves the left fold of a nonempty list `x :: xs`. -/
theorem pairPass_foldl_cons (op : β → β → β)
    (assoc : ∀ a b c, op (op a b) c = op a (op b c)) (x : β) (xs : List β)
    (y : β) (ys : List β) (h : pairPass op (x :: xs) = y :: ys) :
    ys.foldl op y = xs.foldl op x := by
  have := foldl_pairPass op assoc (x :: xs)
  cases xs with
  | nil =>
    simp only [pairPass, List.cons.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    rfl
  | cons b rest =>
    simp only [pairPass, List.cons.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    simp only [List.foldl_cons]
    exact foldl_pairPass op assoc rest (op x b)

/-- Pairwise tree reduction: apply `pairPass` until a single element remains. -/
def pairReduce (op : β → β → β) : (l : List β) → l ≠ [] → β
  | [], h => absurd rfl h
  | [x], _ => x
  | a :: b :: rest, _ =>
    pairReduce op (pairPass op (a :: b :: rest)) (pairPass_ne_nil op _ (List.cons_ne_nil _ _))
termination_by l => l.length
decreasing_by
  simp only [pairPass_length, List.length_cons]
  omega

/-- **Pairwise reduction equals the sequential left fold** for associative `op`. -/
theorem pairReduce_eq_foldl (op : β → β → β)
    (assoc : ∀ a b c, op (op a b) c = op a (op b c)) :
    ∀ (x : β) (xs : List β) (h : x :: xs ≠ []), pairReduce op (x :: xs) h = xs.foldl op x
  | _, [], _ => by simp [pairReduce]
  | x, b :: rest, _ => by
    rw [pairReduce]
    have ih := pairReduce_eq_foldl op assoc (op x b) (pairPass op rest) (List.cons_ne_nil _ _)
    calc pairReduce op (pairPass op (x :: b :: rest)) _
        = pairReduce op (op x b :: pairPass op rest) (List.cons_ne_nil _ _) := rfl
      _ = (pairPass op rest).foldl op (op x b) := ih
      _ = rest.foldl op (op x b) := foldl_pairPass op assoc rest (op x b)
      _ = (b :: rest).foldl op x := rfl
termination_by _ xs => xs.length
decreasing_by
  simp only [pairPass_length, List.length_cons]
  omega

end PairReduce

end HyperWorld
