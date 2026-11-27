import HyperWorld.Basic

/-!
# Keep/reset (Krohn–Rhodes) elements for the affine quaternion scan

An element `e = (λ, g, b)` acts on a quaternion state by `h ↦ λ · (g * h) + b`.
`λ = 1, b = 0` is the exact group action of `g`; `λ = 0` is a reset to `b`.
This file proves the facts used by `hyperworld/scan.py::make_affine_quat_mul`:
the packed composition rule is associative (so any parallel bracketing is valid,
cf. `Tree.eval_eq_foldl`), it is the composition of the actions, and a reset forgets
the past state exactly.
-/

namespace HyperWorld

namespace Quat

variable {α : Type} [Lean.Grind.CommRing α]

/-- Scalar multiple `c · q`. -/
def smul (c : α) (q : Quat α) : Quat α := ⟨c * q.w, c * q.x, c * q.y, c * q.z⟩

@[simp] theorem smul_w (c : α) (q : Quat α) : (smul c q).w = c * q.w := rfl
@[simp] theorem smul_x (c : α) (q : Quat α) : (smul c q).x = c * q.x := rfl
@[simp] theorem smul_y (c : α) (q : Quat α) : (smul c q).y = c * q.y := rfl
@[simp] theorem smul_z (c : α) (q : Quat α) : (smul c q).z = c * q.z := rfl

end Quat

/-- Affine keep/reset element `h ↦ lam · (g * h) + b`. -/
structure Aff (α : Type) where
  lam : α
  g : Quat α
  b : Quat α

namespace Aff

open Quat

theorem ext {α : Type} {e f : Aff α} (hl : e.lam = f.lam) (hg : e.g = f.g) (hb : e.b = f.b) :
    e = f := by
  cases e; cases f; cases hl; cases hg; cases hb; rfl

variable {α : Type} [Lean.Grind.CommRing α]

/-- Action on a state. -/
def act (e : Aff α) (h : Quat α) : Quat α := smul e.lam (e.g * h) + e.b

/-- "`s` after `f`": `(λ₂λ₁, g₂g₁, λ₂ · g₂ b₁ + b₂)` (the packed rule of the Python scan). -/
def comp (s f : Aff α) : Aff α := ⟨s.lam * f.lam, s.g * f.g, smul s.lam (s.g * f.b) + s.b⟩

/-- The packed rule is the composition of the actions. -/
theorem act_comp (s f : Aff α) (h : Quat α) : act (comp s f) h = act s (act f h) := by
  apply Quat.ext <;>
    simp only [act, comp, Quat.smul_w, Quat.smul_x, Quat.smul_y, Quat.smul_z, Quat.mul_w,
      Quat.mul_x, Quat.mul_y, Quat.mul_z, Quat.add_w, Quat.add_x, Quat.add_y, Quat.add_z] <;>
    grind

/-- The packed rule is associative, so the Hillis–Steele / Blelloch bracketings are exact. -/
theorem comp_assoc (a b c : Aff α) : comp (comp a b) c = comp a (comp b c) := by
  apply ext
  · simp only [comp]; grind
  · simp only [comp]; exact Quat.mul_assoc _ _ _
  · apply Quat.ext <;>
      simp only [comp, Quat.smul_w, Quat.smul_x, Quat.smul_y, Quat.smul_z, Quat.mul_w,
        Quat.mul_x, Quat.mul_y, Quat.mul_z, Quat.add_w, Quat.add_x, Quat.add_y, Quat.add_z] <;>
      grind

/-- A reset (`lam = 0`) forgets the incoming state exactly. -/
theorem act_reset (e : Aff α) (he : e.lam = 0) (h h' : Quat α) : act e h = act e h' := by
  apply Quat.ext <;>
    simp only [act, he, Quat.smul_w, Quat.smul_x, Quat.smul_y, Quat.smul_z, Quat.add_w,
      Quat.add_x, Quat.add_y, Quat.add_z] <;>
    grind

/-- Anything composed after a reset is a reset: `lam (s ∘ r) = 0` when `lam r = 0`. -/
theorem comp_reset_lam (s r : Aff α) (hr : r.lam = 0) : (comp s r).lam = 0 := by
  simp only [comp, hr]; grind

/-- With `lam = 1, b = 0` the element is the exact group action `h ↦ g * h`. -/
theorem act_pure (g h : Quat α) : act ⟨1, g, ⟨0, 0, 0, 0⟩⟩ h = g * h := by
  apply Quat.ext <;>
    simp only [act, Quat.smul_w, Quat.smul_x, Quat.smul_y, Quat.smul_z, Quat.add_w,
      Quat.add_x, Quat.add_y, Quat.add_z] <;>
    grind

end Aff

end HyperWorld
