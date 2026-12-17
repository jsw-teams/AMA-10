module

import AMA10Formal
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.Calculus.Deriv.Basic

open scoped BigOperators

/-!
AMA-10 parameterized JEPA training contract.

This file states mathematical interface properties only. `ObjectivePlan` records
candidate loss/target-update families; it does not select a recipe. These Lean
definitions do not establish that C/OpenCL implements them, that a particular
loss is optimal, or that training improves held-out capability.
All objective functions below are real-valued; denominator positivity states
the conditions for their intended normalized-loss interpretation. A positive
collapse penalty alone does not prove a nonzero escape gradient at a collapsed
fixed point.

Token positions are generic sequence indices. A flattened spatiotemporal view
can use these types; non-contiguous spatial patch layouts are represented by
the explicit token masks, not by claiming that every patch set is an interval.
-/

namespace AMA10.JepaTrainingSpec

noncomputable section

abbrev Width : Nat := 768
abbrev LayerCount : Nat := 16
abbrev TraceWidth : Nat := 4836
abbrev PriorWidth : Nat := 828
abbrev FastSlowCount : Nat := 2
abbrev SketchWidth : Nat := 64

inductive Modality where
  | text
  | image
  | audio
  | video
  deriving DecidableEq, Repr

inductive TargetGeometry where
  | temporalFuture
  | spatialOrTemporalPatch
  deriving DecidableEq, Repr

inductive PredictionFamily where
  | latentL1
  | latentSquaredError
  | crossModalInfoNCE
  | actionConditionedLatent
  deriving DecidableEq, Repr

inductive TargetUpdateFamily where
  | emaAfterOptimizerStep
  | coTrainedStopGradient
  | frozenTarget
  deriving DecidableEq, Repr

inductive AntiCollapseFamily where
  | none
  | varianceCovarianceSketch
  | sigregProjection
  deriving DecidableEq, Repr

structure ObjectivePlan where
  prediction : PredictionFamily
  targetUpdate : TargetUpdateFamily
  antiCollapse : AntiCollapseFamily
  deriving Repr

structure HalfOpenSpan (T : Nat) where
  start : Nat
  stop : Nat
  start_le_stop : start ≤ stop
  stop_le_length : stop ≤ T
  deriving Repr

def inSpan {T : Nat} (s : HalfOpenSpan T) (i : Fin T) : Prop :=
  s.start ≤ i.val ∧ i.val < s.stop

theorem in_span_is_bounded {T : Nat} (s : HalfOpenSpan T) (i : Fin T)
    (hi : inSpan s i) : s.start ≤ i.val ∧ i.val < s.stop ∧ i.val < T := by
  rcases hi with ⟨hlo, hhi⟩
  exact ⟨hlo, hhi, Nat.lt_of_lt_of_le hhi s.stop_le_length⟩

theorem half_open_span_excludes_stop {T : Nat} (s : HalfOpenSpan T)
    (i : Fin T) (hi : inSpan s i) : i.val < s.stop := hi.2

structure QuerySpec (T A : Nat) where
  modality : Modality
  geometry : TargetGeometry
  visibleSpan : HalfOpenSpan T
  targetSpan : HalfOpenSpan T
  visibleTokens : Fin T → Prop
  targetTokens : Fin T → Prop
  visible_within_span : ∀ i, visibleTokens i → inSpan visibleSpan i
  target_within_span : ∀ i, targetTokens i → inSpan targetSpan i
  visible_nonempty : ∃ i, visibleTokens i
  target_nonempty : ∃ i, targetTokens i
  /-- Non-contiguous patch views supply this proof when constructed. Their
      disjointness is a data-view construction constraint, not a consequence
      of interval ordering. -/
  patch_disjoint : geometry = .spatialOrTemporalPatch →
    ∀ i, visibleTokens i → targetTokens i → False
  horizon : Nat
  action : Fin A → ℝ
  /-- For temporal-future queries, horizon counts skipped token positions in
      `[visibleSpan.stop, targetSpan.start)`. The first target token is not
      included in this count. Patch geometry uses explicit masks instead, so
      its horizon field has no temporal-gap interpretation. -/
  temporal_horizon_gap : geometry = .temporalFuture →
    visibleSpan.stop + horizon = targetSpan.start

theorem query_views_are_disjoint {T A : Nat} (q : QuerySpec T A) :
    ∀ i, q.visibleTokens i → q.targetTokens i → False := by
  intro i hVisible hTarget
  cases hGeometry : q.geometry with
  | temporalFuture =>
      have hVisibleSpan := q.visible_within_span i hVisible
      have hTargetSpan := q.target_within_span i hTarget
      have hGap := q.temporal_horizon_gap hGeometry
      rcases hVisibleSpan with ⟨_, hVisibleStop⟩
      rcases hTargetSpan with ⟨hTargetStart, _⟩
      omega
  | spatialOrTemporalPatch =>
      exact q.patch_disjoint hGeometry i hVisible hTarget

theorem temporal_views_are_disjoint {T A : Nat} (q : QuerySpec T A)
    (hFuture : q.geometry = .temporalFuture) :
    ∀ i, q.visibleTokens i → q.targetTokens i → False := by
  intro i hVisible hTarget
  have hVisibleSpan := q.visible_within_span i hVisible
  have hTargetSpan := q.target_within_span i hTarget
  have hGap := q.temporal_horizon_gap hFuture
  rcases hVisibleSpan with ⟨_, hVisibleStop⟩
  rcases hTargetSpan with ⟨hTargetStart, _⟩
  omega

theorem temporal_spans_are_ordered {T A : Nat} (q : QuerySpec T A)
    (hFuture : q.geometry = .temporalFuture) :
    q.visibleSpan.stop ≤ q.targetSpan.start := by
  have hGap := q.temporal_horizon_gap hFuture
  omega

theorem temporal_horizon_counts_gap_tokens {T A : Nat} (q : QuerySpec T A)
    (hFuture : q.geometry = .temporalFuture) :
    q.visibleSpan.stop + q.horizon = q.targetSpan.start :=
  q.temporal_horizon_gap hFuture

theorem trainable_query_has_nonempty_visible_and_target {T A : Nat}
    (q : QuerySpec T A) :
    (∃ i, q.visibleTokens i) ∧ (∃ i, q.targetTokens i) :=
  ⟨q.visible_nonempty, q.target_nonempty⟩

theorem trainable_spans_are_nonempty {T A : Nat} (q : QuerySpec T A) :
    q.visibleSpan.start < q.visibleSpan.stop ∧
      q.targetSpan.start < q.targetSpan.stop := by
  obtain ⟨iv, hiv⟩ := q.visible_nonempty
  obtain ⟨it, hit⟩ := q.target_nonempty
  have hv := q.visible_within_span iv hiv
  have ht := q.target_within_span it hit
  exact ⟨Nat.lt_of_le_of_lt hv.1 hv.2,
    Nat.lt_of_le_of_lt ht.1 ht.2⟩

theorem future_target_indices_follow_context {T A : Nat}
    (q : QuerySpec T A) (hfuture : q.geometry = .temporalFuture)
    {i j : Fin T} (hi : q.visibleTokens i) (hj : q.targetTokens j) :
    i.val < j.val := by
  have hctx := q.visible_within_span i hi
  have htgt := q.target_within_span j hj
  have hgap := q.temporal_horizon_gap hfuture
  rcases hctx with ⟨_, hiStop⟩
  rcases htgt with ⟨hTargetStart, _⟩
  have hSpanOrder : q.visibleSpan.stop ≤ q.targetSpan.start := by omega
  have hiLtTargetStart : i.val < q.targetSpan.start := by omega
  omega

abbrev DVec := Fin Width → ℝ
abbrev LatentTensor (B Q : Nat) := Fin B → Fin Q → DVec
abbrev QueryBatch (B Q T A : Nat) := Fin B → Fin Q → QuerySpec T A
abbrev RawViews (B Q T : Nat) := Fin B → Fin Q → Fin T → DVec

structure VisibleContextView (B Q T : Nat) where
  visibleMask : Fin B → Fin Q → Fin T → Prop
  values : Fin B → Fin Q → Fin T → Option DVec
  absent_outside_mask : ∀ b q i, ¬ visibleMask b q i → values b q i = none

structure TeacherTargetView (B Q T : Nat) where
  modality : Fin B → Fin Q → Modality
  targetMask : Fin B → Fin Q → Fin T → Prop
  values : Fin B → Fin Q → Fin T → Option DVec
  absent_outside_mask : ∀ b q i, ¬ targetMask b q i → values b q i = none

noncomputable def makeContextView {B Q T A : Nat}
    (queries : QueryBatch B Q T A) (raw : RawViews B Q T) :
    VisibleContextView B Q T := by
  classical
  refine ⟨(fun b q i => (queries b q).visibleTokens i),
    (fun b q i => if h : (queries b q).visibleTokens i then some (raw b q i) else none), ?_⟩
  intro b q i h
  simp [h]

noncomputable def makeTeacherTargetView {B Q T A : Nat}
    (queries : QueryBatch B Q T A) (raw : RawViews B Q T) :
    TeacherTargetView B Q T := by
  classical
  refine ⟨(fun b q => (queries b q).modality),
    (fun b q i => (queries b q).targetTokens i),
    (fun b q i => if h : (queries b q).targetTokens i then some (raw b q i) else none), ?_⟩
  intro b q i h
  simp [h]

theorem target_is_absent_from_context_view {B Q T A : Nat}
    (queries : QueryBatch B Q T A) (raw : RawViews B Q T)
    (b : Fin B) (q : Fin Q) (j : Fin T)
    (hTarget : (queries b q).targetTokens j) :
    (makeContextView queries raw).values b q j = none := by
  have hNotVisible : ¬ (queries b q).visibleTokens j := by
    intro hVisible
    exact (query_views_are_disjoint (queries b q)) j hVisible hTarget
  simp [makeContextView, hNotVisible]

theorem nonTarget_is_absent_from_teacher_view {B Q T A : Nat}
    (queries : QueryBatch B Q T A) (raw : RawViews B Q T)
    (b : Fin B) (q : Fin Q) (i : Fin T)
    (hNotTarget : ¬ (queries b q).targetTokens i) :
    (makeTeacherTargetView queries raw).values b q i = none := by
  simp [makeTeacherTargetView, hNotTarget]

abbrev ContextReadout (B Q : Nat) := Fin B → Fin Q → DVec

structure SynapticState (B : Nat) where
  fastSlowTrace : Fin LayerCount → Fin B → Fin FastSlowCount → Fin TraceWidth → ℝ
  priorActivity : Fin LayerCount → Fin B → Fin PriorWidth → ℝ

abbrev ContextEncoder (B Q T : Nat) :=
  VisibleContextView B Q T → SynapticState B →
    SynapticState B × ContextReadout B Q

abbrev DisjointTargetEncoder (B Q T : Nat) :=
  TeacherTargetView B Q T → LatentTensor B Q

abbrev QueryConditionedPredictor (B Q T A : Nat) :=
  ContextReadout B Q → QueryBatch B Q T A → LatentTensor B Q

structure BranchInterfaces (B Q T A : Nat) where
  onlineContext : ContextEncoder B Q T
  teacherTarget : DisjointTargetEncoder B Q T
  predictor : QueryConditionedPredictor B Q T A

/-! Predictor and teacher return the same dependent type
`LatentTensor B Q`, so a prediction objective can consume both without a
runtime shape conversion. -/

/-! Target-side detach is represented by a function constant in the live
parameter. It proves the semantic stop-gradient boundary, not autodiff-kernel
parity. -/
def detachedTargetValue (snapshot _liveParameter : ℝ) : ℝ := snapshot

theorem detached_target_has_zero_live_derivative (snapshot point : ℝ) :
    HasDerivAt (fun live => detachedTargetValue snapshot live) 0 point := by
  simpa [detachedTargetValue] using hasDerivAt_const point snapshot

def emaScalar (beta old online : ℝ) : ℝ := beta * old + (1 - beta) * online

inductive OptimizerEvent where
  | successfulStep
  | skippedOrRejected
  deriving DecidableEq, Repr

abbrev ParameterVector (P : Nat) := Fin P → ℝ

def emaVector {P : Nat} (beta : ℝ) (old online : ParameterVector P) :
    ParameterVector P := fun i => emaScalar beta (old i) (online i)

def uniformlyBounded {P : Nat} (x : ParameterVector P) (bound : ℝ) : Prop :=
  ∀ i, |x i| ≤ bound

theorem ema_scalar_abs_le_max (beta old online : ℝ)
    (hbeta0 : 0 ≤ beta) (hbeta1 : beta ≤ 1) :
    |emaScalar beta old online| ≤ max |old| |online| := by
  have hweight : 0 ≤ 1 - beta := by linarith
  have hOld : |old| ≤ max |old| |online| := le_max_left _ _
  have hOnline : |online| ≤ max |old| |online| := le_max_right _ _
  have habs :
      |emaScalar beta old online| ≤
        beta * |old| + (1 - beta) * |online| := by
    unfold emaScalar
    calc
      |beta * old + (1 - beta) * online|
          ≤ |beta * old| + |(1 - beta) * online| := abs_add_le _ _
      _ = beta * |old| + (1 - beta) * |online| := by
          rw [abs_mul, abs_of_nonneg hbeta0, abs_mul, abs_of_nonneg hweight]
  have hmax_nonneg : 0 ≤ max |old| |online| := by positivity
  calc
    |emaScalar beta old online|
        ≤ beta * |old| + (1 - beta) * |online| := habs
    _ ≤ beta * max |old| |online| +
          (1 - beta) * max |old| |online| := by
        gcongr
    _ = max |old| |online| := by ring

/-! The uniform-envelope theorem below is the directly reusable vector
statement; the scalar theorem above also bounds each coordinate by the max of
its two source magnitudes. -/
theorem ema_vector_preserves_bound {P : Nat} (beta bound : ℝ)
    (old online : ParameterVector P) (hbeta0 : 0 ≤ beta)
    (hbeta1 : beta ≤ 1) (hOld : uniformlyBounded old bound)
    (hOnline : uniformlyBounded online bound) :
    uniformlyBounded (emaVector beta old online) bound := by
  intro i
  have hweight : 0 ≤ 1 - beta := by linarith
  have habs :
      |emaVector beta old online i| ≤
        beta * |old i| + (1 - beta) * |online i| := by
    unfold emaVector emaScalar
    calc
      |beta * old i + (1 - beta) * online i|
          ≤ |beta * old i| + |(1 - beta) * online i| := abs_add_le _ _
      _ = beta * |old i| + (1 - beta) * |online i| := by
          rw [abs_mul, abs_of_nonneg hbeta0, abs_mul, abs_of_nonneg hweight]
  calc
    |emaVector beta old online i|
        ≤ beta * |old i| + (1 - beta) * |online i| := habs
    _ ≤ beta * bound + (1 - beta) * bound := by
        exact add_le_add
          (mul_le_mul_of_nonneg_left (hOld i) hbeta0)
          (mul_le_mul_of_nonneg_left (hOnline i) hweight)
    _ = bound := by ring

theorem ema_vector_coordinate_abs_le_max {P : Nat} (beta : ℝ)
    (old online : ParameterVector P) (hbeta0 : 0 ≤ beta)
    (hbeta1 : beta ≤ 1) (i : Fin P) :
    |emaVector beta old online i| ≤ max |old i| |online i| := by
  exact ema_scalar_abs_le_max beta (old i) (online i) hbeta0 hbeta1

def targetParameterAfterEvent {P : Nat} (event : OptimizerEvent) (beta : ℝ)
    (old online : ParameterVector P) : ParameterVector P :=
  match event with
  | .successfulStep => emaVector beta old online
  | .skippedOrRejected => old

theorem skipped_step_preserves_target_parameters {P : Nat} (beta : ℝ)
    (old online : ParameterVector P) :
    targetParameterAfterEvent .skippedOrRejected beta old online = old := rfl

/-! Batched latent losses use B×Q rows and width 768. The nonzero denominator
is proved under explicit nonempty batch/query assumptions. -/
def batchSquaredPredictionLoss {B Q : Nat}
    (prediction target : LatentTensor B Q) : ℝ :=
  (∑ b : Fin B, ∑ q : Fin Q, ∑ d : Fin Width,
    (prediction b q d - target b q d) ^ 2) /
      ((B * Q * Width : Nat) : ℝ)

theorem batch_squared_prediction_loss_denominator_pos {B Q : Nat}
    (hB : 0 < B) (hQ : 0 < Q) :
    (0 : ℝ) < ((B * Q * Width : Nat) : ℝ) := by
  exact_mod_cast Nat.mul_pos (Nat.mul_pos hB hQ) (by decide : 0 < Width)

theorem batch_squared_prediction_loss_nonnegative {B Q : Nat}
    (hB : 0 < B) (hQ : 0 < Q)
    (prediction target : LatentTensor B Q) :
    0 ≤ batchSquaredPredictionLoss prediction target := by
  unfold batchSquaredPredictionLoss
  apply div_nonneg
  · apply Finset.sum_nonneg
    intro b _
    apply Finset.sum_nonneg
    intro q _
    apply Finset.sum_nonneg
    intro d _
    positivity
  · exact le_of_lt (batch_squared_prediction_loss_denominator_pos hB hQ)

def batchAbsolutePredictionLoss {B Q : Nat}
    (prediction target : LatentTensor B Q) : ℝ :=
  (∑ b : Fin B, ∑ q : Fin Q, ∑ d : Fin Width,
    |prediction b q d - target b q d|) /
      ((B * Q * Width : Nat) : ℝ)

theorem batch_absolute_prediction_loss_nonnegative {B Q : Nat}
    (hB : 0 < B) (hQ : 0 < Q)
    (prediction target : LatentTensor B Q) :
    0 ≤ batchAbsolutePredictionLoss prediction target := by
  unfold batchAbsolutePredictionLoss
  apply div_nonneg
  · apply Finset.sum_nonneg
    intro b _
    apply Finset.sum_nonneg
    intro q _
    apply Finset.sum_nonneg
    intro d _
    exact abs_nonneg _
  · exact le_of_lt (batch_squared_prediction_loss_denominator_pos hB hQ)

def predictionSampleCount (B Q : Nat) : Nat := B * Q

abbrev SketchVec := Fin SketchWidth → ℝ
abbrev SketchRows (N : Nat) := Fin N → SketchVec

def sketchMean {N : Nat} (rows : SketchRows N) (k : Fin SketchWidth) : ℝ :=
  (∑ i : Fin N, rows i k) / (N : ℝ)

def sketchPopulationCovariance {N : Nat} (rows : SketchRows N)
    (k l : Fin SketchWidth) : ℝ :=
  (∑ i : Fin N,
    (rows i k - sketchMean rows k) * (rows i l - sketchMean rows l)) /
      (N : ℝ)

theorem sketch_mean_denominator_positive {N : Nat} (hN : 0 < N) :
    (0 : ℝ) < (N : ℝ) := by
  exact_mod_cast hN

theorem sketch_covariance_denominator_positive {N : Nat} (hN : 0 < N) :
    (0 : ℝ) < (N : ℝ) := by
  exact_mod_cast hN

theorem batch_sketch_covariance_denominator_positive {B Q : Nat}
    (hRows : 2 ≤ B * Q) :
    (0 : ℝ) < (predictionSampleCount B Q : ℝ) := by
  apply sketch_covariance_denominator_positive
  unfold predictionSampleCount
  omega

theorem sketch_population_covariance_diagonal_nonnegative {N : Nat}
    (hN : 0 < N) (rows : SketchRows N) (k : Fin SketchWidth) :
    0 ≤ sketchPopulationCovariance rows k k := by
  unfold sketchPopulationCovariance
  apply div_nonneg
  · apply Finset.sum_nonneg
    intro i _
    simpa [pow_two] using sq_nonneg (rows i k - sketchMean rows k)
  · exact le_of_lt (sketch_covariance_denominator_positive hN)

def varianceFloorTerm (variance : ℝ) : ℝ :=
  max 0 (1 / 2 - Real.sqrt (variance + 1 / 10000)) ^ 2

def sketchVarianceLoss {N : Nat} (rows : SketchRows N) : ℝ :=
  (∑ k : Fin SketchWidth,
    varianceFloorTerm (sketchPopulationCovariance rows k k)) /
      (SketchWidth : ℝ)

def sketchCovarianceLoss {N : Nat} (rows : SketchRows N) : ℝ :=
  (∑ k : Fin SketchWidth, ∑ l : Fin SketchWidth,
    if k = l then 0 else (sketchPopulationCovariance rows k l) ^ 2) /
      ((SketchWidth * (SketchWidth - 1) : Nat) : ℝ)

theorem sketch_offdiagonal_normalizer_positive :
    (0 : ℝ) < ((SketchWidth * (SketchWidth - 1) : Nat) : ℝ) := by
  norm_num [SketchWidth]

def antiCollapseLoss {N : Nat} (rows : SketchRows N) : ℝ :=
  sketchVarianceLoss rows + (1 / 100 : ℝ) * sketchCovarianceLoss rows

def trainingAntiCollapseLoss {N : Nat} (rows : SketchRows N) : ℝ :=
  if 2 ≤ N then antiCollapseLoss rows else 0

abbrev BatchTargetSketchRows (B Q : Nat) :=
  SketchRows (predictionSampleCount B Q)

theorem variance_floor_term_nonnegative (variance : ℝ) :
    0 ≤ varianceFloorTerm variance := by
  unfold varianceFloorTerm
  positivity

theorem anti_collapse_loss_nonnegative {N : Nat} (rows : SketchRows N) :
    0 ≤ antiCollapseLoss rows := by
  have hvar : 0 ≤ sketchVarianceLoss rows := by
    unfold sketchVarianceLoss
    apply div_nonneg
    · apply Finset.sum_nonneg
      intro k _
      exact variance_floor_term_nonnegative _
    · positivity
  have hcov : 0 ≤ sketchCovarianceLoss rows := by
    unfold sketchCovarianceLoss
    apply div_nonneg
    · apply Finset.sum_nonneg
      intro k _
      apply Finset.sum_nonneg
      intro l _
      by_cases hkl : k = l
      · simp [hkl]
      · simp [hkl]
        positivity
    · positivity
  unfold antiCollapseLoss
  positivity

theorem anti_collapse_penalty_skips_fewer_than_two_rows {N : Nat}
    (rows : SketchRows N) (hN : N < 2) :
    trainingAntiCollapseLoss rows = 0 := by
  have hnot : ¬ 2 ≤ N := by omega
  simp [trainingAntiCollapseLoss, hnot]

theorem anti_collapse_penalty_nonnegative {N : Nat}
    (rows : SketchRows N) :
    0 ≤ trainingAntiCollapseLoss rows := by
  by_cases hN : 2 ≤ N
  · rw [show trainingAntiCollapseLoss rows = antiCollapseLoss rows by
        simp [trainingAntiCollapseLoss, hN]]
    exact anti_collapse_loss_nonnegative rows
  · have hnot : ¬ 2 ≤ N := hN
    simp [trainingAntiCollapseLoss, hnot]

def candidateBatchAntiCollapseLoss {B Q : Nat}
    (rows : BatchTargetSketchRows B Q) : ℝ :=
  trainingAntiCollapseLoss rows

theorem batch_sketch_row_count_is_B_times_Q (B Q : Nat) :
    predictionSampleCount B Q = B * Q := rfl

theorem candidate_batch_penalty_skips_when_BQ_lt_two {B Q : Nat}
    (rows : BatchTargetSketchRows B Q) (hN : B * Q < 2) :
    candidateBatchAntiCollapseLoss rows = 0 := by
  exact anti_collapse_penalty_skips_fewer_than_two_rows rows hN

/-! A recipe may combine any of the enumerated branches. Selecting one requires
empirical comparison; these constructors do not assert paper-to-model
equivalence or a preferred training objective. -/

end

end AMA10.JepaTrainingSpec
