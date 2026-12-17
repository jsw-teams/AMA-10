module

import Mathlib.Data.Fin.Basic
import Mathlib.Basic.Real.Basic

/-!
Executable mathematical contract for one AMA-10 text + JEPA shared-core update.

This specification proves the gradient routing and all-or-nothing generation
properties at the equation level. It does not claim a compiler refinement proof
for the C/OpenCL implementation; those equations still require the paired C
finite-difference, device, and checkpoint transaction tests.
-/

namespace JepaJointUpdateSpec

def maskedScaledTextGradient {n : Nat}
    (assistantTarget : Fin n → Bool) (scale : ℝ) (g : Fin n → ℝ) : Fin n → ℝ :=
  fun i => if assistantTarget i then scale * g i else 0

def jointCoreGradient {n : Nat}
    (assistantTarget : Fin n → Bool) (scale : ℝ)
    (textGradient jepaGradient : Fin n → ℝ) : Fin n → ℝ :=
  fun i => maskedScaledTextGradient assistantTarget scale textGradient i +
    jepaGradient i

theorem masked_tokens_have_no_text_gradient {n : Nat}
    (mask : Fin n → Bool) (scale : ℝ) (g : Fin n → ℝ) (i : Fin n)
    (h : mask i = false) :
    maskedScaledTextGradient mask scale g i = 0 := by
  simp [maskedScaledTextGradient, h]

theorem assistant_targets_receive_scaled_text_gradient {n : Nat}
    (mask : Fin n → Bool) (scale : ℝ) (g : Fin n → ℝ) (i : Fin n)
    (h : mask i = true) :
    maskedScaledTextGradient mask scale g i = scale * g i := by
  simp [maskedScaledTextGradient, h]

theorem joint_gradient_keeps_jepa_path_when_text_scale_zero {n : Nat}
    (mask : Fin n → Bool) (gText gJepa : Fin n → ℝ) (i : Fin n) :
    jointCoreGradient mask 0 gText gJepa i = gJepa i := by
  simp [jointCoreGradient, maskedScaledTextGradient]

theorem joint_gradient_adds_both_paths_on_assistant_targets {n : Nat}
    (mask : Fin n → Bool) (scale : ℝ) (gText gJepa : Fin n → ℝ)
    (i : Fin n) (h : mask i = true) :
    jointCoreGradient mask scale gText gJepa i = scale * gText i + gJepa i := by
  simp [jointCoreGradient, maskedScaledTextGradient, h]

theorem joint_gradient_preserves_jepa_on_nonassistant_targets {n : Nat}
    (mask : Fin n → Bool) (scale : ℝ) (gText gJepa : Fin n → ℝ)
    (i : Fin n) (h : mask i = false) :
    jointCoreGradient mask scale gText gJepa i = gJepa i := by
  simp [jointCoreGradient, maskedScaledTextGradient, h]

/-- A committed checkpoint generation stores every cursor and optimizer step
    in one value, so an observer cannot see one half of the update. -/
structure Generation where
  coreRevision : Nat
  qcpsRevision : Nat
  optimizerStep : Nat
  textShard : Nat
  textOffset : Nat
  pairEpoch : Nat
  pairPosition : Nat
  textPlanDigest : Nat
  pairPackDigest : Nat
  deriving DecidableEq, Repr

/-- A plan is admitted only when both data sources retain their verified
    identities, each cursor moves monotonically, and all trainable state is
    staged for the same single optimizer step. -/
structure JointPlan (before after : Generation)
    (text_row_count pair_row_count text_micro_count : Nat) : Prop where
  core_advances : after.coreRevision = before.coreRevision + 1
  qcps_advances : after.qcpsRevision = before.qcpsRevision + 1
  optimizer_advances_once : after.optimizerStep = before.optimizerStep + 1
  text_plan_fixed : after.textPlanDigest = before.textPlanDigest
  pair_pack_fixed : after.pairPackDigest = before.pairPackDigest
  text_rows_nonempty : 0 < text_row_count
  pair_rows_nonempty : 0 < pair_row_count
  text_micros_nonempty : 0 < text_micro_count
  text_offset_before_bounded : before.textOffset < text_row_count
  text_offset_after_bounded : after.textOffset < text_row_count
  pair_offset_before_bounded : before.pairPosition < pair_row_count
  pair_offset_after_bounded : after.pairPosition < pair_row_count
  /-- Linearized epoch/cursor arithmetic makes the stored text cursor advance
      by exactly the number of accumulated text microbatches, including wrap. -/
  text_cursor_advances_exactly :
    after.textShard * text_row_count + after.textOffset =
      before.textShard * text_row_count + before.textOffset + text_micro_count
  /-- Each optimizer update consumes exactly one pair from the independent
      train-only image-caption sampler. -/
  pair_cursor_advances_once :
    after.pairEpoch * pair_row_count + after.pairPosition =
      before.pairEpoch * pair_row_count + before.pairPosition + 1

inductive CommitDecision (before : Generation) :
    Generation → Nat → Nat → Nat → Type where
  | reject {after : Generation} (unchanged : after = before)
      (textRows pairRows textMicros : Nat) :
      CommitDecision before after textRows pairRows textMicros
  | accept {after : Generation} {textRows pairRows textMicros : Nat}
      (plan : JointPlan before after textRows pairRows textMicros) :
      CommitDecision before after textRows pairRows textMicros

/-- The durable writer publishes either the original complete generation or
    the complete staged generation. A split core/QCPS/cursor state is not
    representable as a result of this operation. -/
def publish (before : Generation) {after : Generation}
    {textRows pairRows textMicros : Nat}
    (decision : CommitDecision before after textRows pairRows textMicros) : Generation :=
  match decision with
  | .reject _ _ _ _ => before
  | .accept _ => after

theorem rejected_commit_preserves_entire_generation (before : Generation)
    (textRows pairRows textMicros : Nat) :
    publish before (CommitDecision.reject rfl textRows pairRows textMicros) = before := rfl

theorem accepted_commit_publishes_entire_generation
    (before after : Generation) (textRows pairRows textMicros : Nat)
    (plan : JointPlan before after textRows pairRows textMicros) :
    publish before (CommitDecision.accept plan) = after := rfl

theorem accepted_step_advances_once
    (before after : Generation) (textRows pairRows textMicros : Nat)
    (plan : JointPlan before after textRows pairRows textMicros) :
    (publish before (.accept plan)).optimizerStep = before.optimizerStep + 1 := by
  simp [publish, plan.optimizer_advances_once]

theorem accepted_text_cursor_consumes_exact_micro_count
    (before after : Generation) (textRows pairRows textMicros : Nat)
    (plan : JointPlan before after textRows pairRows textMicros) :
    after.textShard * textRows + after.textOffset =
      before.textShard * textRows + before.textOffset + textMicros :=
  plan.text_cursor_advances_exactly

theorem accepted_pair_cursor_consumes_one
    (before after : Generation) (textRows pairRows textMicros : Nat)
    (plan : JointPlan before after textRows pairRows textMicros) :
    after.pairEpoch * pairRows + after.pairPosition =
      before.pairEpoch * pairRows + before.pairPosition + 1 :=
  plan.pair_cursor_advances_once

theorem accepted_source_digests_remain_bound
    (before after : Generation) (textRows pairRows textMicros : Nat)
    (plan : JointPlan before after textRows pairRows textMicros) :
    (publish before (.accept plan)).textPlanDigest = before.textPlanDigest ∧
      (publish before (.accept plan)).pairPackDigest = before.pairPackDigest := by
  exact ⟨plan.text_plan_fixed, plan.pair_pack_fixed⟩

end JepaJointUpdateSpec
