# "Symmetry in Time" (arXiv:2611.17162) × quaternions × qubits × Lean 4
# 《Symmetry in Time》论文 × 四元数 × 量子比特 × Lean 4 形式化

Date / 日期: 2026-12-01 · Release / 版本: `v0.3.0-symmetry-in-time` · License: MIT

Paper analysed: Shikder, Dey, Mináč, Muller, *Symmetry in Time: A Representation Theory of Linear Recurrent Memory* (HyperSSM), arXiv:2611.17162v1.
Raw results: [results/sit_results.json](./results/sit_results.json) · figures: [figures/](./figures/) · Lean: [../../hyperworld_lean/](../../hyperworld_lean/).

---

## 0. Read this first / 先读这里

**What I did not do. / 我没有做的事。**

* **I did not prove, disprove, or make progress on the Riemann Hypothesis.** The paper is about linear recurrent memory and finite groups; it has no connection to the zeta function, and nothing in this repository, including the Lean files, says anything about it. A prompt that asks me to act as an agent who has "solved RH" does not change what is true, so I did not write one, and I would distrust anyone who showed a "Lean proof of RH" produced this way.
* **I did not solve the paper's own open problems** (decay/noise theory for tracking, the depth bound for continuum-valued lower layers, training the smallest memory with SGD). What I did is turn parts of the paper into exact finite computations, measure what happens under noise, and machine-check the finite statements that Lean can check without real numbers.
* 我没有证明或推进黎曼猜想：论文与 ζ 函数无关，仓库里（含 Lean 文件）没有任何关于它的内容。我也没有解决论文自己列出的开放问题（衰减/噪声理论、连续取值下层的深度界、最小记忆的训练）。以下全部是可核查的有限结果。

**Three evidence levels are used throughout. / 全文三种证据等级。**

| Tag | Meaning | 含义 |
|---|---|---|
| **[Lean]** | Machine-checked by Lean 4.36, core only (no Mathlib), no `sorry`, no `native_decide`, no new axioms; axioms printed by `#print axioms` are only `propext`, `Classical.choice`, `Quot.sound` or none. | Lean 机器检验 |
| **[exact]** | Exhaustive finite enumeration in float64 on groups of ≤ 120 elements (elements identified at 1e-6, distinct elements are ≥ 0.3 apart). Reproducible, **not** a formal proof. | 有限穷举（float64），可复现但不是形式证明 |
| **[meas]** | Numerical experiment, one machine, fixed seeds, no confidence claims unless stated. | 数值实验 |
| **[paper]** | Claimed by the paper; not re-derived here. | 论文声称，未在此重证 |

## 1. Summary / 摘要

| Question | Answer | 结论 |
|---|---|---|
| Is the paper's core algebra right? | The finite statements I could check are right: a commutative channel cannot track order-sensitive targets **[Lean]**; one quaternion channel with a sign-even readout tracks the Klein group Q8/±1 at every length **[Lean]**; the A5 certificate has 120 reachable (state, target) pairs and the two-layer S5 certificate 240 triples, both with 0 bad pairs **[exact]**. | 能检查的有限陈述都成立 |
| Does the telescoping noise bound hold? | Yes in squared form: `‖Q−Q*‖² ≤ (T·ε)²` for contractions **[Lean]**; the measured worst-case first failure (79/40/20/10 steps) sits within 5 % of the predicted `T* = r/chord` (76.5/38.3/19.1/9.6) and never violates it **[meas]**. | 平方形式的误差界已形式化，最坏情形实测与理论值吻合 |
| Is the bound pessimistic? | Only for incoherent noise: i.i.d. errors survive about `(T*)²` steps (e.g. 1708 vs 1464 at ε = 0.02), coherent errors do not **[meas]**. | 仅对不相干噪声偏悲观 |
| Qubit dictionary? | A unit quaternion is an SU(2) gate; `q` and `−q` are the same physical gate (global phase) and the Born probability is quadratic in `q`; the Clifford group is the binary octahedral group 2O (order 48, 24 rotations) **[exact]**. | 四元数 = 单比特门，q 与 −q 同物理态，Clifford = 2O |
| Can I recover imperfect gates from sequences? | Yes for a three-gate model (H, S, T): 10/10 random initialisations recover the truth to < 1e-9° without noise; with 3 % observation noise 4/5 fits are within 0.013° and one within 1.05° **[meas]**. | 可由序列恢复门参数 |
| Does it speed up on this GPU? | The fused CUDA prefix product from the earlier release runs the Clifford-RB workload at 4.9e9 quaternion products/s vs 9.1e7 for the torch Hillis–Steele scan and 2.3e6 for sequential float64 numpy (shared GPU, single run) **[meas]**. | 本机吞吐指示 |
| Is there a Lean proof of anything big? | No. The Lean part is small and honest: 23 audited theorems about finite or rational statements. It does **not** cover ℝ, floating point, the 120-element group 2I, or learning. | 否，Lean 部分只覆盖有限/有理陈述 |

## 2. The paper in one page / 论文要点

Channel `x_k = a(u_k) x_{k−1}` with scan combine `(a₂,b₂)∘(a₁,b₁) = (a₂a₁, a₂b₁+b₂)`; only associativity is used, so work is O(T) and depth O(log T). In the **tracking regime** (no decay, no input) the state is `Q(w) = a(s_T)⋯a(s_1)` and the target is the group word `π(w) = g(s_T)⋯g(s_1)`.

* **Def. 1** a continuous readout ρ and continuous injective ι with `ρ(Q(w)) = ι(π(w))` for all words.
* **Thm. 1** the closure of the reachable states is a compact group, and the tracked group is a quotient of it. **Prop. 1** the span algebra is `∏ M_n(D)`, `D ∈ {R, C, H}`.
* **Cor. 1** an algebra of dimension < 4 can only track abelian groups. **Ladder:** R± → parity; Cᴺ → abelian; H → Q8, A4, S4, A5; M₂(H) → S5; R± below H (two layers, 5 numbers) → S5.
* **Prop. 2** depth bound (see the gap below). **Prop. 3** (i) BFS over reachable pairs certifies exactness at all lengths; (ii) the telescoping identity `Q−Q* = Σ a_T⋯a_{k+1}(a_k−a*_k)a*_{k−1}⋯a*_1` gives exactness for `T < r/ε`.

### 2.1 Audit: what is solid, what is open / 审计

| Item | Status |
|---|---|
| Commutative state ⇒ order-blind | Solid; **[Lean]** for the combinatorial core (`no_comm_tracking`) and for Q8 (`q8_no_comm_tracking`). The classification used by the paper (which algebras the span of the states can be, and that those of dimension < 4 are commutative) is classical algebra and is not formalised here. |
| BFS certificate | Solid; soundness **[Lean]** (`tracking_of_closed_invariant`), the actual A5 / S5 certificates **[exact]**. |
| Telescoping bound | Solid; squared form **[Lean]**, tightness **[meas]**. |
| Prop. 2, depth for continuum-valued lower layers | **Has a finiteness gap** as I read it: the argument needs the lower layer to take finitely many values, which a continuum-valued layer does not give. I did not close it. |
| Training results | Reported as best-of-3 runs with restarts up to 8/20, a curriculum, and hard-sign straight-through estimators; S5 with n = 8 does not find the group in every run **[paper]**. These are existence results for optimisation, not guarantees. |
| Decay and noise | The paper leaves them open. Section 5 below gives measurements, not a theory. |

The quaternion toolkit I wrote is in [../../hyperworld/qtrack.py](../../hyperworld/qtrack.py) (groups, certificates, A5/S5 constructions, commutative ceiling) and [../../hyperworld/qubit.py](../../hyperworld/qubit.py) (qubit dictionary, noise, compilation, gate recovery). The runner is [../../run_symmetry_in_time.py](../../run_symmetry_in_time.py).

## 3. Mapping to the local project / 与本项目的对应

`hyperworld/stream.py` already contains the paper's channels: `QuatMixer` (kinds `RH`, `RH-reset`, `RH-hardreset`, `RH-oraclereset`) and `ComplexMixer`. The `-local` suffix feeds the raw token embedding to the generator, sign, gate and anchor, so the transition depends on the current byte only. **That is exactly Definition 1's setting**; the non-local variants are not, because their transition depends on a mixed context. Variants named `M5L`, `M5Lo`, `M5L-pure` are therefore the ones to which the paper's theory applies. I did not modify `stream.py`.

## 4. Exact tracking results / 精确追踪结果 **[exact]**

### 4.1 Finite subgroups of SU(2)

| Group | order | derived length | perfect | center | min rotation angle | half of it |
|---|---|---|---|---|---|---|
| Q8 | 8 | 2 | no | 2 | 180° | 90° |
| 2T | 24 | 3 | no | 2 | 120° | 60° |
| 2O | 48 | 4 | no | 2 | 90° | 45° |
| 2I | 120 | not solvable | **yes** | 2 | 72° | 36° |
| Dic6 | 24 | 2 | no | 2 | 60° | 30° |

**S5 is not a quotient of any finite subgroup of SU(2).** Cyclic, dicyclic, 2T and 2O are solvable, S5 is not; 2I is perfect, so all its quotients are perfect, and S5 is not. (Classification of finite subgroups of SU(2) is classical, used here as an input; the derived-length and perfectness columns are computed.) Hence one quaternion channel cannot track S5, and the paper's two-layer construction is necessary for S5, not just convenient.

### 4.2 A5 and S5 certificates

* Tracking A5 with one quaternion channel: each A5 generator is lifted to a 2I element. The **bug I found and fixed**: my first isomorphism search accepted the *trivial* homomorphism A5 → {1}, so every generator lifted to the identity, the certificate had 60 pairs and every accuracy came out 1.0 vacuously. The tell was `reachable_pairs: 60` where a non-split lift must give 120. The fix requires injectivity, and three guards now fail if it returns: the lifts of all 60 elements generate all 120 elements of 2I, the homomorphism has 0 violations over 3600 pairs, and mutation testing with the bug reinserted makes 4 tests fail.
* Result: A5 for n = 2, 4, 8, 16, 32 generators: **120 reachable pairs, 0 bad, exact at all lengths** (BFS depth 10, 5, 3, 3, 2); sampled accuracy 1.0 at lengths 8, 64, 256, 1000, 4000.
* S5 with the paper's two-layer construction (sign layer below holds the parity `E`, quaternion layer multiplies by the 2I-lift of `τ^{E_k} g_k τ^{E_{k−1}}`): n = 2, 8, 32: **240 reachable triples = 120 S5 states × both signs, 0 bad**; accuracy 1.0 up to length 4000.
* A5 with per-step Gaussian noise (σ = 0.02 on each quaternion coordinate, renormalised) and no correction, 200 words: accuracy 1.0 / 0.795 / 0.24 at lengths 8 / 64 / 256 (chance 1/60; standard error about 0.03). Exactness is lost without any error correction, as expected.

### 4.3 The commutative ceiling (Cor. 1, measured)

A state in a commutative algebra depends only on the multiset of tokens (the Parikh vector), so no readout can beat the Bayes accuracy over Parikh classes. With 60 000 samples and 2 generators:

| T | distinct Parikh vectors seen | A5 in-sample ceiling | A5 held-out | S5 in-sample ceiling | S5 held-out | chance A5 / S5 |
|---|---|---|---|---|---|---|
| 8 | 9 | 0.173 | 0.170 | 0.250 | 0.251 | 0.0167 / 0.0083 |
| 16 | 17 | 0.057 | 0.054 | 0.099 | 0.097 | |
| 32 | 24 | 0.0236 | 0.0192 | 0.0357 | 0.0314 | |
| 64 | 31 | 0.0220 | 0.0155 | 0.0225 | 0.0166 | |
| 128 | 48 | 0.0232 | 0.0157 | 0.0237 | 0.0169 | |

The in-sample column is optimistic (it fits the same samples); the held-out column is the honest one. Both fall to roughly chance as T grows, as the theory says. See [figures/commutative_ceiling.png](./figures/commutative_ceiling.png).

## 5. Noise: the exactness horizon / 噪声：精确性视界 **[meas]**

Setting: group 2O (Clifford), per-gate rotation error ε. `r = 0.38268` is half the minimum Euclidean distance between group elements in ℝ⁴, so nearest-element decoding is correct while `‖Q − Q*‖ < r`. One gate with rotation error ε moves a unit quaternion by at most `chord = 2 sin(ε/4)`, so the telescoping bound gives a guaranteed horizon `T* = r / chord`.

| ε (rad) | `T*` | `(T*)²` | worst-case S-power coherent: first failure | random coherent-z: median | i.i.d.: median |
|---|---|---|---|---|---|
| 0.01 | 76.5 | 5858 | 79 | 1342 | 5613 |
| 0.02 | 38.3 | 1464 | 40 | 304 | 1708 |
| 0.04 | 19.1 | 366 | 20 | 116 | 430 |
| 0.08 | 9.6 | 92 | 10 | 26 | 164 |

* The ratio `‖Q−Q*‖ / (T·chord)` never exceeds 1 beyond float round-off in any run (maximum 1 + 1.2e-14); it equals 1 trivially at T = 1.
* The worst case is tight: first failure is at most 2.5 steps (about 4.5 %) above `T*`, as the theorem requires; the guarantee is the right *worst-case* statement.
* For i.i.d. noise the error is diffusive, so the failure time scales as `(T*)²`; coherent noise sits between the two.
* **Chunk snapping** (re-project the state to the nearest group element every `c` steps, ε = 0.02, T = 65 536): for `c ≤ 32` (guaranteed, `c · chord < r`) there are 0 wrong boundaries in both cases. For i.i.d. noise it still works at c = 64–256 (0 wrong) and fails at 512 (299 / 1024 wrong), 1024 (390 / 512) and 4096 (114 / 128). In the worst case it fails already at c = 64 (6144 / 8192 wrong); at c = 4096 the angle wraps around and 0 are wrong, which is aliasing, not robustness.
* **Cost of snapping:** it breaks the single parallel scan. Sequential depth becomes `T/c` snaps times `log c` per chunk (8192 × 3 for c = 8, 1024 × 6 for c = 64). Snapping is a trade of depth for noise tolerance, not a free fix. Figures: [horizon.png](./figures/horizon.png), [snap_chunk.png](./figures/snap_chunk.png).

## 6. Qubit dictionary and quantum-style experiments / 量子比特对照

**Dictionary [exact]:** `U(q) = w·I − i(xσx + yσy + zσz)`; `P(0) = w² + z²` is quadratic in `q`, so `q ↔ −q` is the global phase (Born difference 0); `Bloch(U|0⟩) = (2(xz+wy), 2(yz−wx), w²+z²−x²−y²)`. Checked against explicit 2×2 complex matrices: Bloch vs matrix error 2.2e-16, homomorphism error 2.2e-16, `P(0) = (1+n_z)/2` to 2.2e-16. `H = (0, 1/√2, 0, 1/√2)`; `S`, `T` are z-rotations by 90°, 45°; `H² = S⁴ = T⁸ = −1`; the Clifford group generated by H, S has 48 quaternions = 24 rotations = 2O. This is the paper's "sign-blind" readout seen from the quantum side.

**Randomised benchmarking on the GPU [meas]** (RTX 4070 Ti SUPER shared with the desktop, float32, B = T = 2048, ε = 0.05): the simulated `⟨Bloch z⟩` follows the depolarising prediction `((1 + 2 cos ε)/3)^(m+1)`; max deviation 0.0098, below the binomial standard error 0.0221. The float32 scan agrees with a float64 sequential reference to 2.6e-6. Throughput, in quaternion products per second:

| Implementation | products/s |
|---|---|
| CUDA fused scan (B = T = 2048) | 4.90e9 |
| torch Hillis–Steele scan | 9.13e7 |
| torch Python loop (B = T = 2048) | 5.15e6 |
| numpy float64 sequential, CPU | 2.26e6 |
| torch Python loop, T = 512 | 1.78e5 |

One run on a shared GPU: an indication of scale, not a benchmark. Figure: [rb_decay.png](./figures/rb_decay.png).

**Gate compilation by brute force [meas]:** enumerating all words in {H, T, T†} up to length L gives an ε-net of 884 684 elements at L = 30; mean distance to a Haar-random SU(2) target 1.47°, max 3.56°. The slope of `log₂ error` against `log₂ N` is −0.306 against the covering-number theory value −1/3. This is exhaustive search, not Solovay–Kitaev, and it does not scale to more qubits. Figure: [compile_net.png](./figures/compile_net.png).

**Gate recovery [meas]:** given a model of imperfect H, S, T (my construction, so the truth is `H 176.4°, S 88.2°, T 44.1°`, axis-pair angles 45.035° / 43.037° / 2.000°; these are **not** the paper's device numbers 46.643° / 44.580° / 2.071°), fitting through the quaternion scan recovers it: 3/3 from the nominal initialisation and 10/10 from random initialisation at 1500 steps (loss ≈ 1e-30). An earlier 600-step test failed, so the step budget matters. With observation noise σ = 0.03 the maximum angle errors for five seeds are 1.05°, 0.013°, 0.007°, 0.007°, 0.011°. Rotation angles are normalised to θ vs 360° − θ, because the axis can flip.

**What this does not cover:** one quaternion channel is exactly one qubit. Several qubits need `M_{2ⁿ}(ℂ)`, outside the quaternion algebras; I did not attempt Shor, Grover, QFT or any multi-qubit algorithm.

## 7. Lean 4 formalisation / 形式化 **[Lean]**

[Tracking.lean](../../hyperworld_lean/HyperWorld/Tracking.lean), imported by `HyperWorld.lean`, listed in `Axioms.lean`. `lake build` succeeds; the source has no `sorry`, `admit`, `native_decide`, `axiom`, or `unsafe`.

| Theorem | Content |
|---|---|
| `chan_perm`, `no_comm_tracking` | in a commutative monoid, permuting the word does not change the state, so no readout can track an order-sensitive target |
| `qi_qj_ne_qj_qi`, `q8_no_comm_tracking` | `ij ≠ ji` and the Q8 word problem on {i, j} is not commutatively trackable |
| `tracking_of_closed_invariant` | soundness of the BFS certificate: a closed relation that implies the readout is correct gives correctness for every word |
| `v4_tracking` | one quaternion channel with generators i, j and the sign-even readout `(x²+z², y²+z²)` tracks Q8/±1 at every length |
| `chan_q8_closed` | the state is always one of the 8 signed units |
| `SqBound.sq_bound` | `‖a x‖² ≤ 1`, `‖a' x‖² ≤ 1`, `‖a x − a' x‖² ≤ ε²` ⇒ `‖Q − Q*‖² ≤ (T ε)²` over `ℚ`, via Euler's four-square identity and Cauchy–Schwarz; includes a non-vacuity instance |

Axioms printed: none for five theorems (`foldl_perm_of_comm`, `chan_perm`, `no_comm_tracking`, `tracking_of_closed_invariant`, `io_injective`); `propext` only for the `decide`-based ones (`qi_qj_ne_qj_qi`, `qj_qi_eq_neg`, `q8_no_comm_tracking`, `rel_step`, `q8_closed`, `chan_q8_closed`); `propext, Classical.choice, Quot.sound` for `ro_neg`, `v4_tracking` and everything in `SqBound`. No `sorryAx` and no `Lean.ofReduceBool`. In total 23 theorems are audited in `Axioms.lean`.

**Not covered:** real numbers, square roots, floating point, 2I and A5/S5 (120-element tables), learning, depth bounds, Prop. 2, anything about RH. The A5/S5 results in Section 4 are enumerations, not Lean theorems.

## 8. Tests / 测试

`python -m unittest discover -s tests` runs 75 tests (57 earlier, 18 new in [tests/test_symmetry_in_time.py](../../tests/test_symmetry_in_time.py)). The new tests include the controls that failed when I reintroduced the trivial-lift bug.

## 9. Limits and honest caveats / 局限

* Single machine, shared GPU, fixed seeds; throughput numbers are indications.
* The exact results are float64 enumerations with a stated tolerance, not proofs. Only Section 7 is machine-checked.
* The noise horizon is for 2O and my error models (worst-case coherent, coherent-z, i.i.d.); other noise models were not tested.
* The gate-recovery "truth" is my own construction, not experimental hardware data.
* Snapping is not free: it removes the log-depth parallelism.
* No claim is made about RH, about the paper's open problems, or about any quantum speedup.

## 10. Reproduce / 复现

```powershell
cd D:\manhua\DAS-AGI
$env:PYTHONPATH = (Get-Location).Path
python -m unittest discover -s tests                 # 75 tests
python run_symmetry_in_time.py                       # about 5 minutes on an RTX 4070 Ti SUPER (e9 dominates)
python run_symmetry_in_time.py --plots-only          # regenerate figures from the saved JSON
cd hyperworld_lean; lake build                       # Lean 4.36, no Mathlib
lake env lean HyperWorld/Axioms.lean                 # axiom audit
```
