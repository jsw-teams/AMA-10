module

import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Contracts for the dynamic-cell JEPA wrapper.  This file specifies the pair
mask/boundary rule and the local detached-target objective.  It does not claim
that the C/OpenCL implementation refines these definitions.
-/
namespace CoreDynamicJepaPairs

def validHorizons (hs : List Nat) : Prop :=
  2 ≤ hs.length ∧ hs.length ≤ 8 ∧ hs.Pairwise (· < ·) ∧
    ∀ h ∈ hs, 0 < h

def targetRingCapacity : Nat := 16

theorem productionHorizons_valid : validHorizons [1, 2, 4, 8, 16] := by
  norm_num [validHorizons]

theorem validHorizons_have_no_duplicates (hs : List Nat)
    (h : validHorizons hs) : hs.Nodup := by
  exact h.2.2.1.nodup

def nextTargetPrefix {α : Type} (current future : List α) : List α :=
  (current ++ future).take targetRingCapacity

theorem nextTargetPrefix_capacity {α : Type} (current future : List α) :
    (nextTargetPrefix current future).length ≤ targetRingCapacity := by
  simp [nextTargetPrefix, targetRingCapacity]

theorem target_ring_capacity_is_sixteen : targetRingCapacity = 16 := by
  rfl

theorem horizon16_fits_with_sixteen_future_rows
    (anchorCells anchor : Nat) (h : anchor < anchorCells) :
    anchor + 16 < anchorCells + targetRingCapacity := by
  rw [target_ring_capacity_is_sixteen]
  exact Nat.add_lt_add_right h 16

theorem composedWindow_keeps_all_current_and_future_rows
    {α : Type} (current future : List α) :
    (current ++ future).length = current.length + future.length := by
  simp

def alignedRows {α β : Type} (features : List α) (metadata : List β) : Prop :=
  features.length = metadata.length

theorem append_preserves_row_alignment
    {α β : Type} {features : List α} {metadata : List β}
    {futureFeatures : List α} {futureMetadata : List β}
    (hCurrent : alignedRows features metadata)
    (hFuture : alignedRows futureFeatures futureMetadata) :
    alignedRows (features ++ futureFeatures) (metadata ++ futureMetadata) := by
  change features.length = metadata.length at hCurrent
  change futureFeatures.length = futureMetadata.length at hFuture
  change (features ++ futureFeatures).length =
    (metadata ++ futureMetadata).length
  simp only [List.length_append, hCurrent, hFuture]

def validPair (windowCells anchorCells anchor horizon : Nat)
    (recordId : Nat → Nat) (assistantTarget : Nat → Prop) : Prop :=
  0 < horizon ∧ anchor < anchorCells ∧ anchor + horizon < windowCells ∧
    recordId anchor = recordId (anchor + horizon) ∧
    assistantTarget (anchor + horizon)

/-! ## Executable finite pair contract -/

abbrev PairIndex := Nat × Nat -- (online anchor cell, horizon in cells)

def pairCandidates (anchorCells : Nat) (hs : List Nat) : Finset PairIndex :=
  (Finset.range anchorCells).product hs.toFinset

def pairAllowed (windowCells : Nat)
    (recordId : Nat → Nat) (assistantTarget : Nat → Bool)
    (p : PairIndex) : Bool :=
  decide (0 < p.2) && decide (p.1 + p.2 < windowCells) &&
    decide (recordId p.1 = recordId (p.1 + p.2)) &&
    assistantTarget (p.1 + p.2)

/- Finite set form of the C nested loops: anchor-major, then horizon-major.
   `toFinset` is exact for the C-valid strictly increasing horizon list. -/
def enumeratePairs (windowCells anchorCells : Nat) (hs : List Nat)
    (recordId : Nat → Nat) (assistantTarget : Nat → Bool) : Finset PairIndex :=
  (pairCandidates anchorCells hs).filter
    (fun p => pairAllowed windowCells recordId assistantTarget p = true)

def emittedCellPair (p : PairIndex) : Nat × Nat := (p.1, p.1 + p.2)

theorem emittedCellPair_injective : Function.Injective emittedCellPair := by
  intro x y h
  rcases x with ⟨ax, hx⟩
  rcases y with ⟨ay, hy⟩
  simp [emittedCellPair] at h
  rcases h with ⟨rfl, ht⟩
  have hh : hx = hy := Nat.add_left_cancel ht
  subst hy
  rfl

theorem mem_enumeratePairs_iff
    (windowCells anchorCells a h : Nat) (hs : List Nat)
    (recordId : Nat → Nat) (assistantTarget : Nat → Bool) :
    (a, h) ∈ enumeratePairs windowCells anchorCells hs recordId assistantTarget ↔
      a < anchorCells ∧ h ∈ hs ∧ 0 < h ∧ a + h < windowCells ∧
        recordId a = recordId (a + h) ∧ assistantTarget (a + h) = true := by
  simp [enumeratePairs, pairCandidates, pairAllowed, Bool.and_eq_true,
    Finset.mem_filter, Finset.mem_product, Finset.mem_range,
    List.mem_toFinset, decide_eq_true_eq, and_assoc]

theorem enumeratePairs_output_has_assistant_target
    {windowCells anchorCells a h : Nat} {hs : List Nat}
    {recordId : Nat → Nat} {assistantTarget : Nat → Bool}
    (hp : (a, h) ∈ enumeratePairs windowCells anchorCells hs
      recordId assistantTarget) : assistantTarget (a + h) = true :=
  (mem_enumeratePairs_iff windowCells anchorCells a h hs recordId
    assistantTarget).mp hp |>.2.2.2.2.2

theorem enumeratePairs_output_stays_in_record
    {windowCells anchorCells a h : Nat} {hs : List Nat}
    {recordId : Nat → Nat} {assistantTarget : Nat → Bool}
    (hp : (a, h) ∈ enumeratePairs windowCells anchorCells hs
      recordId assistantTarget) : recordId a = recordId (a + h) :=
  (mem_enumeratePairs_iff windowCells anchorCells a h hs recordId
    assistantTarget).mp hp |>.2.2.2.2.1

def pairCount (windowCells anchorCells : Nat) (hs : List Nat)
    (recordId : Nat → Nat) (assistantTarget : Nat → Bool) : Nat :=
  (enumeratePairs windowCells anchorCells hs recordId assistantTarget).card

def horizonPairCount (windowCells anchorCells : Nat) (hs : List Nat)
    (recordId : Nat → Nat) (assistantTarget : Nat → Bool) (h : Nat) : Nat :=
  ((enumeratePairs windowCells anchorCells hs recordId assistantTarget).filter
    (fun p => p.2 = h)).card

theorem horizon_counts_sum_to_pair_count
    (windowCells anchorCells : Nat) (hs : List Nat)
    (recordId : Nat → Nat) (assistantTarget : Nat → Bool) :
    (∑ h ∈ hs.toFinset,
      horizonPairCount windowCells anchorCells hs recordId assistantTarget h) =
      pairCount windowCells anchorCells hs recordId assistantTarget := by
  classical
  unfold horizonPairCount pairCount
  calc
    (∑ h ∈ hs.toFinset,
      ((enumeratePairs windowCells anchorCells hs recordId assistantTarget).filter
        (fun p => p.2 = h)).card) =
      ((enumeratePairs windowCells anchorCells hs recordId assistantTarget).filter
        (fun p => p.2 ∈ hs.toFinset)).card := by
          exact Finset.sum_card_fiberwise_eq_card_filter
            (enumeratePairs windowCells anchorCells hs recordId assistantTarget)
            hs.toFinset (fun p => p.2)
    _ = (enumeratePairs windowCells anchorCells hs recordId assistantTarget).card := by
      rw [Finset.filter_eq_self.mpr]
      intro p hp
      have hmem := (mem_enumeratePairs_iff windowCells anchorCells p.1 p.2
        hs recordId assistantTarget).mp hp
      exact List.mem_toFinset.mpr hmem.2.1

def pairCountInSegment (windowCells anchorCells : Nat) (hs : List Nat)
    (recordId : Nat → Nat) (assistantTarget : Nat → Bool)
    (segmentOf : Nat → Nat) (segment : Nat) : Nat :=
  ((enumeratePairs windowCells anchorCells hs recordId assistantTarget).filter
    (fun p => segmentOf p.1 = segment)).card

theorem segment_pair_counts_partition_global_pairs
    (windowCells anchorCells : Nat) (hs : List Nat)
    (recordId : Nat → Nat) (assistantTarget : Nat → Bool)
    (segmentOf : Nat → Nat) (segmentCount : Nat)
    (hAssigned : ∀ p ∈ enumeratePairs windowCells anchorCells hs
      recordId assistantTarget, segmentOf p.1 < segmentCount) :
    (∑ s ∈ Finset.range segmentCount,
      pairCountInSegment windowCells anchorCells hs recordId assistantTarget
        segmentOf s) = pairCount windowCells anchorCells hs recordId assistantTarget := by
  classical
  unfold pairCountInSegment pairCount
  calc
    (∑ s ∈ Finset.range segmentCount,
      ((enumeratePairs windowCells anchorCells hs recordId assistantTarget).filter
        (fun p => segmentOf p.1 = s)).card) =
      ((enumeratePairs windowCells anchorCells hs recordId assistantTarget).filter
        (fun p => segmentOf p.1 ∈ Finset.range segmentCount)).card := by
          exact Finset.sum_card_fiberwise_eq_card_filter
            (enumeratePairs windowCells anchorCells hs recordId assistantTarget)
            (Finset.range segmentCount) (fun p => segmentOf p.1)
    _ = (enumeratePairs windowCells anchorCells hs recordId assistantTarget).card := by
      rw [Finset.filter_eq_self.mpr]
      intro p hp
      exact Finset.mem_range.mpr (hAssigned p hp)

noncomputable section

def normalizedPairShare (localPairs globalPairs : Nat) : ℝ :=
  (localPairs : ℝ) / (globalPairs : ℝ)

theorem segment_normalizers_sum_to_one
    (windowCells anchorCells : Nat) (hs : List Nat)
    (recordId : Nat → Nat) (assistantTarget : Nat → Bool)
    (segmentOf : Nat → Nat) (segmentCount : Nat)
    (hAssigned : ∀ p ∈ enumeratePairs windowCells anchorCells hs
      recordId assistantTarget, segmentOf p.1 < segmentCount)
    (hGlobalPositive : 0 < pairCount windowCells anchorCells hs recordId assistantTarget) :
    (∑ s ∈ Finset.range segmentCount,
      normalizedPairShare
        (pairCountInSegment windowCells anchorCells hs recordId assistantTarget
          segmentOf s)
        (pairCount windowCells anchorCells hs recordId assistantTarget)) = 1 := by
  have hNat := segment_pair_counts_partition_global_pairs windowCells
    anchorCells hs recordId assistantTarget segmentOf segmentCount hAssigned
  have hReal :
      (∑ s ∈ Finset.range segmentCount,
        (pairCountInSegment windowCells anchorCells hs recordId assistantTarget
          segmentOf s : ℝ)) =
        (pairCount windowCells anchorCells hs recordId assistantTarget : ℝ) := by
    exact_mod_cast hNat
  unfold normalizedPairShare
  calc
    (∑ s ∈ Finset.range segmentCount,
      (pairCountInSegment windowCells anchorCells hs recordId assistantTarget
        segmentOf s : ℝ) /
      (pairCount windowCells anchorCells hs recordId assistantTarget : ℝ)) =
      (∑ s ∈ Finset.range segmentCount,
        (pairCountInSegment windowCells anchorCells hs recordId assistantTarget
          segmentOf s : ℝ)) /
        (pairCount windowCells anchorCells hs recordId assistantTarget : ℝ) := by
          rw [Finset.sum_div]
    _ = 1 := by
      rw [hReal]
      exact div_self (by exact_mod_cast (Nat.ne_of_gt hGlobalPositive))

def mseMean (errors : List ℝ) : ℝ :=
  (errors.sum) / (errors.length : ℝ)

def singletonAwareBatchMean (errors : List ℝ) : ℝ :=
  if errors.length = 1 then mseMean (errors ++ errors) else mseMean errors

theorem singleton_duplication_preserves_prediction_mse (error : ℝ) :
    singletonAwareBatchMean [error] = error := by
  simp [singletonAwareBatchMean, mseMean]

def singletonFallbackObjective (predictionMse varianceTerm relationalTerm : ℝ) : ℝ :=
  predictionMse + 0 * varianceTerm + 0 * relationalTerm

theorem singleton_fallback_disables_batch_terms
    (predictionMse varianceTerm relationalTerm : ℝ) :
    singletonFallbackObjective predictionMse varianceTerm relationalTerm =
      predictionMse := by
  simp [singletonFallbackObjective]

def batchPairContribution (errors : List ℝ) (globalPairCount : Nat) : ℝ :=
  ((errors.length : ℝ) / (globalPairCount : ℝ)) * singletonAwareBatchMean errors

theorem singleton_batch_contribution_is_one_pair_over_global
    (error : ℝ) (globalPairCount : Nat) :
    batchPairContribution [error] globalPairCount =
      error / (globalPairCount : ℝ) := by
  simp [batchPairContribution, singleton_duplication_preserves_prediction_mse]
  ring

theorem batch_error_contribution_equals_error_sum_over_global
    (errors : List ℝ) (globalPairCount : Nat)
    (hNonempty : 0 < errors.length) :
    batchPairContribution errors globalPairCount =
      errors.sum / (globalPairCount : ℝ) := by
  unfold batchPairContribution
  change ((errors.length : ℝ) / (globalPairCount : ℝ)) *
    (if errors.length = 1 then mseMean (errors ++ errors) else mseMean errors) = _
  split_ifs with hSingleton
  · cases errors with
    | nil => simp at hSingleton
    | cons error tail =>
      cases tail with
      | nil =>
        have hMean : mseMean ([error] ++ [error]) = error := by
          simpa [singletonAwareBatchMean] using
            singleton_duplication_preserves_prediction_mse error
        rw [hMean]
        simp
        ring
      | cons next rest => simp at hSingleton
  · unfold mseMean
    by_cases hGlobalZero : globalPairCount = 0
    · simp [hGlobalZero]
    · have hLength : (errors.length : ℝ) ≠ 0 := by
        exact_mod_cast (Nat.ne_of_gt hNonempty)
      have hGlobal : (globalPairCount : ℝ) ≠ 0 := by
        exact_mod_cast hGlobalZero
      field_simp [hLength, hGlobal]

theorem segmented_prediction_contributions_add
    (segments : List (List ℝ)) (globalPairCount : Nat)
    (hNonempty : ∀ errors ∈ segments, 0 < errors.length) :
    (segments.map (fun errors =>
      batchPairContribution errors globalPairCount)).sum =
      segments.flatten.sum / (globalPairCount : ℝ) := by
  induction segments with
  | nil => simp
  | cons errors tail ih =>
    have hErrors : 0 < errors.length := hNonempty errors (by simp)
    have hTail : ∀ batch ∈ tail, 0 < batch.length := by
      intro batch hbatch
      exact hNonempty batch (by simp [hbatch])
    simp only [List.map_cons, List.sum_cons, List.flatten_cons]
    rw [batch_error_contribution_equals_error_sum_over_global
      errors globalPairCount hErrors, ih hTail]
    rw [List.sum_append]
    ring

/- This last identity is for scalar per-pair prediction errors. The C wrapper
   also evaluates variance and relational terms inside each local head batch;
   this theorem establishes the pair-count normalization and does not identify
   those batch-local statistics with a hypothetical whole-stream batch. -/

theorem validPair_target_is_future
    {windowCells anchorCells anchor horizon : Nat}
    {recordId : Nat → Nat} {assistantTarget : Nat → Prop}
    (h : validPair windowCells anchorCells anchor horizon recordId assistantTarget) :
    anchor < anchor + horizon := by
  exact lt_add_of_pos_right _ h.1

theorem validPair_target_is_assistant
    {windowCells anchorCells anchor horizon : Nat}
    {recordId : Nat → Nat} {assistantTarget : Nat → Prop}
    (h : validPair windowCells anchorCells anchor horizon recordId assistantTarget) :
    assistantTarget (anchor + horizon) := by
  exact h.2.2.2.2

theorem validPair_stays_in_record
    {windowCells anchorCells anchor horizon : Nat}
    {recordId : Nat → Nat} {assistantTarget : Nat → Prop}
    (h : validPair windowCells anchorCells anchor horizon recordId assistantTarget) :
    recordId anchor = recordId (anchor + horizon) := by
  exact h.2.2.2.1

def squaredResidual (prediction target : ℝ) : ℝ := (prediction - target) ^ 2

/- The EMA feature is held fixed in the local perturbation.  The exact
   expansion gives the online directional derivative and contains no target
   tangent term. -/
theorem detached_target_online_perturbation
    (prediction target onlineTangent epsilon : ℝ) :
    squaredResidual (prediction + epsilon * onlineTangent) target =
      squaredResidual prediction target +
        epsilon * (2 * (prediction - target) * onlineTangent) +
        (epsilon * onlineTangent) ^ 2 := by
  dsimp [squaredResidual]
  ring

def stopGradientTarget (emaFeature _targetParameter : ℝ) : ℝ := emaFeature

def detachedLoss (prediction emaFeature targetParameter : ℝ) : ℝ :=
  squaredResidual prediction (stopGradientTarget emaFeature targetParameter)

def detachedOnlineTangent (prediction target onlineTangent : ℝ) : ℝ :=
  2 * (prediction - target) * onlineTangent

theorem detached_target_has_no_target_tangent
    (prediction emaFeature targetParameter : ℝ) :
    HasDerivAt (fun q : ℝ => detachedLoss prediction emaFeature q)
      0 targetParameter := by
  dsimp [detachedLoss, stopGradientTarget, squaredResidual]
  exact hasDerivAt_const targetParameter _

def effectiveBatchLimit (headRows : Nat) : Nat := min 256 headRows

theorem effectiveBatchLimit_le_256 (headRows : Nat) :
    effectiveBatchLimit headRows ≤ 256 := by
  exact Nat.min_le_left _ _

theorem effectiveBatchLimit_le_head (headRows : Nat) :
    effectiveBatchLimit headRows ≤ headRows := by
  exact Nat.min_le_right _ _

end
end CoreDynamicJepaPairs
