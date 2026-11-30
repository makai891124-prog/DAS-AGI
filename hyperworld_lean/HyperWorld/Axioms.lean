import HyperWorld.Basic
import HyperWorld.Affine
import HyperWorld.Tracking

open HyperWorld

#print axioms Quat.basis_mul
#print axioms Quat.mul_assoc
#print axioms Quat.mul_assoc_int
#print axioms Quat.normSq_mul
#print axioms Quat.normSq_mul_int
#print axioms Quat.get_neg
#print axioms Quat.outer_neg
#print axioms Quat.outer_neg_apply
#print axioms Quat.rotate_neg
#print axioms Quat.rotate_neg_pure
#print axioms Quat.rotate_w
#print axioms Quat.rotate_pure
#print axioms Quat.inner_eq_mul_conj_w
#print axioms DQuat.mul_assoc
#print axioms DQuat.mul_assoc_int
#print axioms DQuat.inner_mul
#print axioms DQuat.inner_mul_eq_zero
#print axioms DQuat.IsUnitDual.mul
#print axioms Tree.foldl_leaves
#print axioms Tree.eval_eq_foldl
#print axioms Tree.eval_eq_of_leaves_eq
#print axioms pairPass_length
#print axioms foldl_pairPass
#print axioms pairPass_foldl_cons
#print axioms pairReduce_eq_foldl
#print axioms Aff.act_comp
#print axioms Aff.comp_assoc
#print axioms Aff.act_reset
#print axioms Aff.comp_reset_lam
#print axioms Aff.act_pure

-- Tracking.lean ("Symmetry in Time" companion)
#print axioms Tracking.foldl_perm_of_comm
#print axioms Tracking.chan_perm
#print axioms Tracking.no_comm_tracking
#print axioms Tracking.qi_qj_ne_qj_qi
#print axioms Tracking.qj_qi_eq_neg
#print axioms Tracking.q8_no_comm_tracking
#print axioms Tracking.tracking_of_closed_invariant
#print axioms Tracking.ro_neg
#print axioms Tracking.io_injective
#print axioms Tracking.rel_step
#print axioms Tracking.v4_tracking
#print axioms Tracking.q8_closed
#print axioms Tracking.chan_q8_closed
#print axioms Tracking.SqBound.sq_nonneg'
#print axioms Tracking.SqBound.le_of_sq_le
#print axioms Tracking.SqBound.normSq_nonneg
#print axioms Tracking.SqBound.inner_sq_le
#print axioms Tracking.SqBound.inner_le
#print axioms Tracking.SqBound.normSq_add
#print axioms Tracking.SqBound.normSq_add_le
#print axioms Tracking.SqBound.telescope
#print axioms Tracking.SqBound.err_step
#print axioms Tracking.SqBound.sq_bound_gen
#print axioms Tracking.SqBound.sq_bound
