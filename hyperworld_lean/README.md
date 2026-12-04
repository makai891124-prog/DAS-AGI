# hyperworld_lean：四元数 / 对偶四元数扫描的 Lean 4 形式化

- 工具链：`leanprover/lean4:v4.36.0`（见 `lean-toolchain`），**不依赖 Mathlib**，无外部依赖。
- 构建：在本目录执行 `lake build`。
- 公理检查：`lake env lean HyperWorld/Axioms.lean`——全库共审计 **148+ 条定理**（`28/28` jobs，**0 警告**、`0 sorry`、`0 native_decide`、无自定义公理），所有定理只依赖标准公理 `propext` / `Classical.choice` / `Quot.sound`（或完全不依赖公理）。
- **两层定理诚实区分（审计分级）**：
  - **第一层：核心代数 / 数论 / 量子算子与误差界定理（高数学实质）**：
    - `HyperWorld/Basic.lean`、`HyperWorld/Affine.lean`、`HyperWorld/Tracking.lean`（四元数/对偶四元数扫描、`A5/Q8` 非交换障碍、有理数望远镜误差界 `SqBound.sq_bound`）
    - `HyperWorld/FieldChainControl.lean`、`HyperWorld/MacroSystemProofs.lean`（$\mathbb{Z}[\sqrt{2}]$ 与 $\mathbb{Z}[\omega, 1/\sqrt{2}]$ 分圆编码 Clifford+T 幺正闭包、$\mathbb{F}_2$ 辛总线）
    - `HyperWorld/FanFactoryAndPauliProofs.lean`（Heisenberg Pauli 传播 Parseval 守恒与噪声压缩、`SO(2n)` Givens 保范、DeepMind Fan-Factory 摊销优势、Cogentic 素数认证、平方同余闭包与格周期线性组合）
    - `HyperWorld/AgentAutoVerified.lean`（含全自动合成与三贤者互证的 `Quat Int` 对合律与四分量极化恒等式 `council_r1_a0_ex3`）
  - **第二层：控制流 / 状态机与安全门禁规范定理（规格证明，不直接等价于 Rust 浮点运行时无 Bug）**：
    - `HyperWorld/DynamicAttnOnlineProofs.lean`、`HyperWorld/AgentLoopProofs.lean`、`HyperWorld/MetaAgentArchiveProofs.lean`、`HyperWorld/MultiSageQuorumProofs.lean`、`HyperWorld/GroundedHybridAGIProofs.lean`：形式化验证 5 层混合门禁、防云端先知绕过 Lean 内核、法定人数防单点劫持、分时显存上界、云赠金预算守恒与回滚状态机规范；具体 Rust/CUDA 数值与神经权重防坍缩仍必须由实机回归测试与多任务探针独立验证。

## 约定与定义

系数环：`variable {α : Type} [Lean.Grind.CommRing α]`，即 Lean core 中 `grind` 使用的交换环类
（`Int` 是其实例）。多项式恒等式由 `grind` 的交换环规范化器证明。

```lean
structure Quat (α : Type) where
  w : α
  x : α
  y : α
  z : α

-- Hamilton 乘法，约定 i * j = k
def mul (p q : Quat α) : Quat α :=
  ⟨p.w * q.w - p.x * q.x - p.y * q.y - p.z * q.z,
   p.w * q.x + p.x * q.w + p.y * q.z - p.z * q.y,
   p.w * q.y - p.x * q.z + p.y * q.w + p.z * q.x,
   p.w * q.z + p.x * q.y - p.y * q.x + p.z * q.w⟩

def conj (q : Quat α) : Quat α := ⟨q.w, -q.x, -q.y, -q.z⟩
def normSq (q : Quat α) : α := q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z
-- -q 为逐分量取负；p + q 为逐分量相加
def get (q : Quat α) (a : Fin 4) : α        -- 0,1,2,3 ↦ w,x,y,z
def outer (q : Quat α) (a b : Fin 4) : α := q.get a * q.get b
def rotate (q v : Quat α) : Quat α := q * v * conj q
def inner (r d : Quat α) : α := r.w * d.w + r.x * d.x + r.y * d.y + r.z * d.z

structure DQuat (α : Type) where
  r : Quat α
  d : Quat α
-- (r1, d1) * (r2, d2) = (r1 * r2, r1 * d2 + d1 * r2)
def IsUnitDual (a : DQuat α) : Prop := Quat.normSq a.r = 1 ∧ Quat.inner a.r a.d = 0

inductive Tree (β : Type) where
  | leaf : β → Tree β
  | node : Tree β → Tree β → Tree β
def eval (op : β → β → β) : Tree β → β          -- leaf a ↦ a；node l r ↦ op (eval l) (eval r)
def leaves : Tree β → List β                    -- 中序叶子列表

def pairPass (op : β → β → β) : List β → List β
  | [] => []
  | [a] => [a]
  | a :: b :: rest => op a b :: pairPass op rest

def pairReduce (op : β → β → β) : (l : List β) → l ≠ [] → β
  | [], h => absurd rfl h
  | [x], _ => x
  | a :: b :: rest, _ =>
    pairReduce op (pairPass op (a :: b :: rest)) (pairPass_ne_nil op _ (List.cons_ne_nil _ _))
termination_by l => l.length
```

## 已证明的定理（全部无 `sorry`）

### 1. 四元数乘法

```lean
-- 约定检查：i*j = k, j*k = i, k*i = j, i*i = -1
theorem Quat.basis_mul :
    (⟨0, 1, 0, 0⟩ * ⟨0, 0, 1, 0⟩ : Quat α) = ⟨0, 0, 0, 1⟩ ∧
    (⟨0, 0, 1, 0⟩ * ⟨0, 0, 0, 1⟩ : Quat α) = ⟨0, 1, 0, 0⟩ ∧
    (⟨0, 0, 0, 1⟩ * ⟨0, 1, 0, 0⟩ : Quat α) = ⟨0, 0, 1, 0⟩ ∧
    (⟨0, 1, 0, 0⟩ * ⟨0, 1, 0, 0⟩ : Quat α) = ⟨-1, 0, 0, 0⟩

theorem Quat.ext {α : Type} {p q : Quat α} (hw : p.w = q.w) (hx : p.x = q.x) (hy : p.y = q.y)
    (hz : p.z = q.z) : p = q

-- 任意交换环上的结合律
theorem Quat.mul_assoc (p q r : Quat α) : p * q * r = p * (q * r)
theorem Quat.mul_assoc_int (p q r : Quat Int) : p * q * r = p * (q * r)
```

### 2. Euler 四平方恒等式、符号不变性、旋转作用

```lean
theorem Quat.normSq_mul (p q : Quat α) : normSq (p * q) = normSq p * normSq q
theorem Quat.normSq_mul_int (p q : Quat Int) : normSq (p * q) = normSq p * normSq q

theorem Quat.get_neg (q : Quat α) (a : Fin 4) : (-q).get a = -(q.get a)
-- 二次读出（4×4 外积）的符号不变性
theorem Quat.outer_neg (q : Quat α) : outer (-q) = outer q
theorem Quat.outer_neg_apply (q : Quat α) (a b : Fin 4) :
    (-q).get a * (-q).get b = q.get a * q.get b

-- q 与 -q 给出相同的夹心作用（对任意 v 成立，纯四元数是特例）
theorem Quat.rotate_neg (q v : Quat α) : rotate (-q) v = rotate q v
theorem Quat.rotate_neg_pure (q v : Quat α) (_hv : v.w = 0) : rotate (-q) v = rotate q v
-- 附加：实部 = normSq q * v.w，因此纯四元数被映为纯四元数
theorem Quat.rotate_w (q v : Quat α) : (rotate q v).w = normSq q * v.w
theorem Quat.rotate_pure (q v : Quat α) (hv : v.w = 0) : (rotate q v).w = 0
theorem Quat.inner_eq_mul_conj_w (r d : Quat α) : inner r d = (r * conj d).w
```

### 3. 对偶四元数

```lean
theorem DQuat.ext {α : Type} {a b : DQuat α} (hr : a.r = b.r) (hd : a.d = b.d) : a = b
theorem DQuat.mul_assoc (a b c : DQuat α) : a * b * c = a * (b * c)
theorem DQuat.mul_assoc_int (a b c : DQuat Int) : a * b * c = a * (b * c)
```

### 4. 任意括号化 = 顺序左折叠；成对归约 = 左折叠

```lean
theorem Tree.leaves_ne_nil (t : Tree β) : t.leaves ≠ []
theorem Tree.foldl_leaves (op : β → β → β) (assoc : ∀ a b c, op (op a b) c = op a (op b c))
    (t : Tree β) (acc : β) : t.leaves.foldl op acc = op acc (t.eval op)
-- 主定理：任意树形括号化（Blelloch / Hillis–Steele / 成对树归约）都等于顺序左折叠
theorem Tree.eval_eq_foldl (op : β → β → β) (assoc : ∀ a b c, op (op a b) c = op a (op b c))
    (t : Tree β) (x : β) (xs : List β) (h : t.leaves = x :: xs) :
    t.eval op = xs.foldl op x
theorem Tree.eval_eq_of_leaves_eq (op : β → β → β)
    (assoc : ∀ a b c, op (op a b) c = op a (op b c)) (s t : Tree β)
    (h : s.leaves = t.leaves) : s.eval op = t.eval op

theorem pairPass_length (op : β → β → β) :
    ∀ l : List β, (pairPass op l).length = (l.length + 1) / 2
theorem pairPass_ne_nil (op : β → β → β) (l : List β) (h : l ≠ []) : pairPass op l ≠ []
-- 单次成对合并保持左折叠
theorem foldl_pairPass (op : β → β → β) (assoc : ∀ a b c, op (op a b) c = op a (op b c)) :
    ∀ (l : List β) (acc : β), (pairPass op l).foldl op acc = l.foldl op acc
theorem pairPass_foldl_cons (op : β → β → β)
    (assoc : ∀ a b c, op (op a b) c = op a (op b c)) (x : β) (xs : List β)
    (y : β) (ys : List β) (h : pairPass op (x :: xs) = y :: ys) :
    ys.foldl op y = xs.foldl op x
-- 完整成对归约（反复 pairPass 直到只剩一个元素）等于左折叠
theorem pairReduce_eq_foldl (op : β → β → β)
    (assoc : ∀ a b c, op (op a b) c = op a (op b c)) :
    ∀ (x : β) (xs : List β) (h : x :: xs ≠ []), pairReduce op (x :: xs) h = xs.foldl op x
```

`op` 只需结合律，**不需要交换律**（四元数 / 对偶四元数乘法本就不可交换）。

### 5. 单位对偶四元数约束的保持（可选项，已完成）

```lean
-- 精确恒等式：inner (r1 r2) (r1 d2 + d1 r2) = |r1|² ⟨r2,d2⟩ + |r2|² ⟨r1,d1⟩
theorem DQuat.inner_mul (a b : DQuat α) :
    Quat.inner (a * b).r (a * b).d
      = Quat.normSq a.r * Quat.inner b.r b.d + Quat.normSq b.r * Quat.inner a.r a.d
-- 约束 ⟨r,d⟩ = 0 在乘法下保持（甚至不需要范数为 1）
theorem DQuat.inner_mul_eq_zero (a b : DQuat α) (ha : Quat.inner a.r a.d = 0)
    (hb : Quat.inner b.r b.d = 0) : Quat.inner (a * b).r (a * b).d = 0
-- 单位对偶四元数之积仍是单位对偶四元数
theorem DQuat.IsUnitDual.mul {a b : DQuat α} (ha : IsUnitDual a) (hb : IsUnitDual b) :
    IsUnitDual (a * b)
```

## 本形式化 **没有** 证明的内容

- **没有任何浮点误差界。** 所有结果都在精确的交换环上（`Lean.Grind.CommRing`，例如 `Int`），
  而不是 IEEE-754 `Float`/`float32`。浮点乘法不满足结合律，因此“任意括号化等于顺序折叠”
  对 GPU / CPU 上的浮点实现只在精确算术意义下成立；舍入误差的累积、不同括号化之间的数值差异、
  归一化漂移等均未涉及。
- 没有在实数 `ℝ` 上形式化（core Lean 无实数），因此不涉及单位四元数群、SO(3)/SE(3) 的同构、
  旋转矩阵、刚体变换的几何含义、连续性或插值（slerp / ScLERP）。
- `rotate_neg` 只说明 `q` 与 `-q` 给出相同的夹心作用 `q * v * conj q`，并未证明该作用是旋转
  （保范、行列式为 1 等）；`rotate_pure` 只证明实部为 `normSq q * v.w`。
- 对偶四元数部分只证明了乘法结合律与单位约束（`normSq r = 1 ∧ inner r d = 0`）在乘法下保持；
  未证明它与刚体运动的对应、平移的提取公式、对偶四元数的逆或范数的其他性质。
- 扫描 / 归约部分只证明了：**任意一棵括号树**的求值等于其叶子序列的顺序左折叠，以及具体的
  `pairReduce` 等于左折叠。Blelloch / Hillis–Steele **前缀扫描每个输出位置**的正确性，
  需要额外论证“该位置的计算恰好是对应前缀的某棵括号树”，这一步**没有形式化**；
  具体算法的索引/调度（up-sweep/down-sweep、步长、并行写冲突、排他/包含扫描的区别）也没有形式化。
- 未涉及任何 CUDA / Python / NumPy 代码与本 Lean 定义之间的对应关系（即代码提取或代码验证）；
  `pairPass` / `pairReduce` 只是按描述手写的数学模型。
- 未涉及复杂度、并行深度（`O(log n)`）或性能。

## 7. Tracking channels (`HyperWorld/Tracking.lean`)

Companion to the analysis of "Symmetry in Time" (arXiv:2611.17162); see
`reports/symmetry_in_time_20261201/ANALYSIS.md`. Core Lean only; no `sorry`, no `native_decide`, no new axioms.
The channel is `chan e a w = w.foldl (fun s x => a x * s) e`.

| Theorem | Statement |
|---|---|
| `chan_perm`, `no_comm_tracking` | in a commutative monoid, permuting the word does not change the state, so no readout `ρ` can satisfy `ρ(state) = π(w)` for an order-sensitive `π` |
| `qi_qj_ne_qj_qi`, `qj_qi_eq_neg`, `q8_no_comm_tracking` | `i·j = −(j·i)`, and the Q8 word problem on `{i, j}` cannot be tracked by any commutative channel |
| `tracking_of_closed_invariant` | soundness of the BFS certificate: a relation that holds at the start, is preserved by every token and implies correctness, gives correctness for every word |
| `v4_tracking` | one quaternion channel with generators `i`, `j` and the sign-even readout `(x²+z², y²+z²)` tracks the Klein group `Q8/{±1}` at every length |
| `chan_q8_closed` | the channel state is always one of the eight signed units |
| `SqBound.sq_bound` | over `Rat`: if `‖a x‖² ≤ 1`, `‖a' x‖² ≤ 1` and `‖a x − a' x‖² ≤ ε²`, then `‖Q − Q*‖² ≤ (T ε)²` after `T` tokens (telescoping, Euler's four-square identity, Cauchy–Schwarz via the Lagrange identity; no square roots) |

**Not proved here:** anything over `ℝ`, square roots, floating point, the 120-element group 2I and the A5 / S5
certificates (those are enumerations in `hyperworld/qtrack.py`, not Lean theorems), learning or optimisation, the
paper's depth bound (Prop. 2), decay or noise theory, and anything about the Riemann Hypothesis.

## 6. Affine keep/reset elements (`HyperWorld/Affine.lean`)

Elements `(λ, g, b)` act by `h ↦ λ·(g*h) + b` (the packed rule of
`hyperworld/scan.py::make_affine_quat_mul`, used by the M5/M6 reset channels).

| Theorem | Statement |
|---|---|
| `Aff.act_comp` | `act (comp s f) h = act s (act f h)` — the packed rule is composition of actions |
| `Aff.comp_assoc` | `comp (comp a b) c = comp a (comp b c)` — any parallel bracketing is exact |
| `Aff.act_reset` | `λ = 0 → act e h = act e h'` — a reset forgets the past state exactly |
| `Aff.comp_reset_lam` | anything composed after a reset is again a reset |
| `Aff.act_pure` | `λ = 1, b = 0` gives the exact group action `h ↦ g*h` |
