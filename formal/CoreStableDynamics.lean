module

import AMA10Formal
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Analysis.SpecialFunctions.Sigmoid
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Pow

/-!
Bounded convex drive/state dynamics for the CORE recurrence. These results
establish interval invariance from explicit row-stochasticity assumptions;
they make no claim about training convergence or task performance.
-/

namespace AMA10.CoreStableDynamics

noncomputable section

open scoped BigOperators

def weightedActivity {N : Nat} (row : Fin N → ℝ)
    (activity : Fin N → ℝ) : ℝ :=
  ∑ j : Fin N, row j * activity j

def stableDriveUpdate (rho drive weightedOldActivity : ℝ) : ℝ :=
  (1 - rho) * drive + rho * weightedOldActivity

theorem row_stochastic_activity_bounds {N : Nat}
    (row activity : Fin N → ℝ)
    (hrowNonnegative : ∀ j, 0 ≤ row j)
    (hrowSum : ∑ j : Fin N, row j = 1)
    (hactivity : ∀ j, 0 ≤ activity j ∧ activity j ≤ 1) :
    0 ≤ weightedActivity row activity ∧ weightedActivity row activity ≤ 1 := by
  constructor
  · unfold weightedActivity
    apply Finset.sum_nonneg
    intro j _
    exact mul_nonneg (hrowNonnegative j) (hactivity j).1
  · unfold weightedActivity
    calc
      (∑ j : Fin N, row j * activity j) ≤ ∑ j : Fin N, row j := by
        apply Finset.sum_le_sum
        intro j _
        calc
          row j * activity j ≤ row j * 1 :=
            mul_le_mul_of_nonneg_left (hactivity j).2 (hrowNonnegative j)
          _ = row j := by ring
      _ = 1 := hrowSum

theorem stable_drive_update_preserves_unit_interval {N : Nat}
    (rho drive : ℝ) (row activity : Fin N → ℝ)
    (hrhoLow : 0 ≤ rho) (hrhoHigh : rho ≤ 1)
    (hdriveLow : 0 ≤ drive) (hdriveHigh : drive ≤ 1)
    (hrowNonnegative : ∀ j, 0 ≤ row j)
    (hrowSum : ∑ j : Fin N, row j = 1)
    (hactivity : ∀ j, 0 ≤ activity j ∧ activity j ≤ 1) :
    0 ≤ stableDriveUpdate rho drive (weightedActivity row activity) ∧
      stableDriveUpdate rho drive (weightedActivity row activity) ≤ 1 := by
  have hmix := row_stochastic_activity_bounds row activity
    hrowNonnegative hrowSum hactivity
  have honeMinus : 0 ≤ 1 - rho := by linarith
  constructor
  · unfold stableDriveUpdate
    exact add_nonneg (mul_nonneg honeMinus hdriveLow) (mul_nonneg hrhoLow hmix.1)
  · unfold stableDriveUpdate
    calc
      (1 - rho) * drive + rho * weightedActivity row activity ≤
          (1 - rho) * 1 + rho * 1 :=
        add_le_add
          (mul_le_mul_of_nonneg_left hdriveHigh honeMinus)
          (mul_le_mul_of_nonneg_left hmix.2 hrhoLow)
      _ = 1 := by ring

/-! The scalar gates below follow the formulas in `ama10_core_layer.c`:
`max(u,0)` drives the rational saturating response, sigmoid supplies the
trace coefficient, and incoming edge logits are normalized by softmax. -/

def coreDrive (u : ℝ) : ℝ := 1 - (1 + max u 0)⁻¹

theorem coreDrive_mem_unit_interval (u : ℝ) : 0 ≤ coreDrive u ∧ coreDrive u ≤ 1 := by
  have hpos : 0 ≤ max u 0 := le_max_right u 0
  have hden : 0 < 1 + max u 0 := by linarith
  have hinv_nonneg : 0 ≤ (1 + max u 0)⁻¹ := inv_nonneg.mpr hden.le
  have hinv_le_one : (1 + max u 0)⁻¹ ≤ 1 := by
    apply (inv_le_one₀ hden).2
    linarith
  constructor <;> unfold coreDrive <;> linarith

theorem core_sigmoid_mem_unit_interval (u : ℝ) :
    0 < Real.sigmoid u ∧ Real.sigmoid u < 1 :=
  ⟨Real.sigmoid_pos u, Real.sigmoid_lt_one u⟩

def softmaxWeight {N : Nat} (logits : Fin N → ℝ) (i : Fin N) : ℝ :=
  Real.exp (logits i) / ∑ j : Fin N, Real.exp (logits j)

theorem softmax_weights_sum_one {N : Nat} (hN : 0 < N)
    (logits : Fin N → ℝ) :
    ∑ i : Fin N, softmaxWeight logits i = 1 := by
  have hden : 0 < ∑ j : Fin N, Real.exp (logits j) := by
    apply Finset.sum_pos
    · intro j hj
      exact Real.exp_pos (logits j)
    · exact ⟨⟨0, hN⟩, Finset.mem_univ _⟩
  unfold softmaxWeight
  rw [← Finset.sum_div]
  exact div_self hden.ne'

theorem softmax_weight_nonnegative {N : Nat}
    (logits : Fin N → ℝ) (i : Fin N) : 0 ≤ softmaxWeight logits i := by
  unfold softmaxWeight
  apply div_nonneg (le_of_lt (Real.exp_pos _))
  apply Finset.sum_nonneg
  intro j hj
  exact (Real.exp_pos (logits j)).le

theorem core_softmax_message_mem_unit_interval {N : Nat} (hN : 0 < N)
    (logits activity : Fin N → ℝ)
    (hactivity : ∀ i, 0 ≤ activity i ∧ activity i ≤ 1) :
    0 ≤ weightedActivity (softmaxWeight logits) activity ∧
      weightedActivity (softmaxWeight logits) activity ≤ 1 := by
  exact row_stochastic_activity_bounds (softmaxWeight logits) activity
    (softmax_weight_nonnegative logits) (softmax_weights_sum_one hN logits)
    hactivity

theorem core_layer_activity_mem_unit_interval {N : Nat} (hN : 0 < N)
    (u rho : ℝ) (logits previousActivity : Fin N → ℝ)
    (hprevious : ∀ i, 0 ≤ previousActivity i ∧ previousActivity i ≤ 1) :
    0 ≤ stableDriveUpdate (Real.sigmoid rho) (coreDrive u)
          (weightedActivity (softmaxWeight logits) previousActivity) ∧
      stableDriveUpdate (Real.sigmoid rho) (coreDrive u)
          (weightedActivity (softmaxWeight logits) previousActivity) ≤ 1 := by
  exact stable_drive_update_preserves_unit_interval
    (Real.sigmoid rho) (coreDrive u)
    (softmaxWeight logits) previousActivity
    (Real.sigmoid_pos rho).le (Real.sigmoid_le_one rho)
    (coreDrive_mem_unit_interval u).1 (coreDrive_mem_unit_interval u).2
    (softmax_weight_nonnegative logits)
    (softmax_weights_sum_one hN logits) hprevious

def traceEma (rho old eligibility : ℝ) : ℝ :=
  rho * old + (1 - rho) * eligibility

theorem trace_ema_preserves_interval {rho old eligibility low high : ℝ}
    (hrhoLow : 0 ≤ rho) (hrhoHigh : rho ≤ 1)
    (holdLow : low ≤ old) (holdHigh : old ≤ high)
    (heligLow : low ≤ eligibility) (heligHigh : eligibility ≤ high) :
    low ≤ traceEma rho old eligibility ∧ traceEma rho old eligibility ≤ high := by
  have honeMinus : 0 ≤ 1 - rho := by linarith
  constructor
  · unfold traceEma
    calc
      low = rho * low + (1 - rho) * low := by ring
      _ ≤ rho * old + (1 - rho) * eligibility :=
        add_le_add
          (mul_le_mul_of_nonneg_left holdLow hrhoLow)
          (mul_le_mul_of_nonneg_left heligLow honeMinus)
  · unfold traceEma
    calc
      rho * old + (1 - rho) * eligibility ≤
          rho * high + (1 - rho) * high :=
        add_le_add
          (mul_le_mul_of_nonneg_left holdHigh hrhoLow)
          (mul_le_mul_of_nonneg_left heligHigh honeMinus)
      _ = high := by ring

theorem core_trace_eligibility_mem_interval
    {pre post weight : ℝ}
    (hpreLow : 0 ≤ pre) (hpreHigh : pre ≤ 1)
    (hpostLow : 0 ≤ post) (hpostHigh : post ≤ 1) :
    -1 ≤ pre * (post - Real.tanh (weight * pre)) ∧
      pre * (post - Real.tanh (weight * pre)) ≤ 2 := by
  have htanhLow : -1 ≤ Real.tanh (weight * pre) :=
    le_of_lt (Real.neg_one_lt_tanh (weight * pre))
  have htanhHigh : Real.tanh (weight * pre) ≤ 1 :=
    le_of_lt (Real.tanh_lt_one (weight * pre))
  have herrLow : -1 ≤ post - Real.tanh (weight * pre) := by linarith
  have herrHigh : post - Real.tanh (weight * pre) ≤ 2 := by linarith
  by_cases herrNonneg : 0 ≤ post - Real.tanh (weight * pre)
  · constructor
    · have hprod : 0 ≤ pre * (post - Real.tanh (weight * pre)) :=
        mul_nonneg hpreLow herrNonneg
      linarith
    · calc
        pre * (post - Real.tanh (weight * pre)) ≤
            1 * (post - Real.tanh (weight * pre)) :=
          mul_le_mul_of_nonneg_right hpreHigh herrNonneg
        _ ≤ 2 := by nlinarith
  · have herrNeg : post - Real.tanh (weight * pre) ≤ 0 := le_of_not_ge herrNonneg
    constructor
    · calc
        -1 ≤ post - Real.tanh (weight * pre) := herrLow
        _ = 1 * (post - Real.tanh (weight * pre)) := by ring
        _ ≤ pre * (post - Real.tanh (weight * pre)) :=
          mul_le_mul_of_nonpos_right hpreHigh herrNeg
    · have hprod : pre * (post - Real.tanh (weight * pre)) ≤ 0 :=
        mul_nonpos_of_nonneg_of_nonpos hpreLow herrNeg
      linarith

theorem core_trace_updates_mem_interval
    {rho oldFast oldSlow eligibility : ℝ}
    (hrhoLow : 0 ≤ rho) (hrhoHigh : rho ≤ 1)
    (hfastLow : -1 ≤ oldFast) (hfastHigh : oldFast ≤ 2)
    (hslowLow : -1 ≤ oldSlow) (hslowHigh : oldSlow ≤ 2)
    (heligLow : -1 ≤ eligibility) (heligHigh : eligibility ≤ 2) :
    -1 ≤ traceEma rho oldFast eligibility ∧
      traceEma rho oldFast eligibility ≤ 2 ∧
      -1 ≤ traceEma rho oldSlow (traceEma rho oldFast eligibility) ∧
      traceEma rho oldSlow (traceEma rho oldFast eligibility) ≤ 2 := by
  have hfast := trace_ema_preserves_interval hrhoLow hrhoHigh
    hfastLow hfastHigh heligLow heligHigh
  have hslow := trace_ema_preserves_interval hrhoLow hrhoHigh
    hslowLow hslowHigh hfast.1 hfast.2
  exact ⟨hfast.1, hfast.2, hslow.1, hslow.2⟩

def patchCenter (coordinate grid : ℕ) : ℝ :=
  ((coordinate : ℝ) + 1 / 2) / (grid : ℝ)

theorem patch_center_mem_unit_interval {coordinate grid : ℕ}
    (hgrid : 0 < grid) (hcoordinate : coordinate < grid) :
    0 ≤ patchCenter coordinate grid ∧ patchCenter coordinate grid ≤ 1 := by
  have hcoord : (coordinate : ℝ) < (grid : ℝ) := by exact_mod_cast hcoordinate
  have hcoordSucc : coordinate + 1 ≤ grid := by omega
  have hcoordSuccReal : (coordinate : ℝ) + 1 ≤ (grid : ℝ) := by
    exact_mod_cast hcoordSucc
  have hgridReal : 0 < (grid : ℝ) := by exact_mod_cast hgrid
  constructor
  · unfold patchCenter
    positivity
  · unfold patchCenter
    rw [div_le_iff₀ hgridReal]
    linarith

theorem positional_offset_mem_unit_interval_difference
    {a b : ℝ} (ha : 0 ≤ a ∧ a ≤ 1) (hb : 0 ≤ b ∧ b ≤ 1) :
    -1 ≤ a - b ∧ a - b ≤ 1 := by
  constructor <;> linarith

theorem normalized_event_ordinal_mem_unit_interval
    {index count : ℕ} (hcount : 1 < count) (hindex : index < count) :
    0 ≤ (index : ℝ) / ((count - 1 : ℕ) : ℝ) ∧
      (index : ℝ) / ((count - 1 : ℕ) : ℝ) ≤ 1 := by
  have hdenNat : 0 < count - 1 := by omega
  have hden : 0 < ((count - 1 : ℕ) : ℝ) := by exact_mod_cast hdenNat
  have hindexLe : index ≤ count - 1 := Nat.le_pred_of_lt hindex
  have hindexLeReal : (index : ℝ) ≤ ((count - 1 : ℕ) : ℝ) := by
    exact_mod_cast hindexLe
  constructor
  · exact div_nonneg (Nat.cast_nonneg _) hden.le
  · rw [div_le_one hden]
    exact hindexLeReal

/-! A finite-batch variance-matching term used to keep a learned predictor's
per-coordinate spread from falling below the frozen target encoder's spread.
The derivative below is only for the strict active branch, where the target
variance exceeds the prediction variance. -/

def batchMean {N : Nat} (values : Fin N → ℝ) : ℝ :=
  (∑ i : Fin N, values i) / (N : ℝ)

def batchVariance {N : Nat} (values : Fin N → ℝ) : ℝ :=
  (∑ i : Fin N, (values i - batchMean values) ^ 2) / (N : ℝ)

theorem batchVariance_eq_moment {N : Nat} (hN : 0 < N)
    (values : Fin N → ℝ) :
    batchVariance values =
      (∑ i : Fin N, (values i) ^ 2) / (N : ℝ) - (batchMean values) ^ 2 := by
  let μ := batchMean values
  have hNReal : (N : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hN)
  have hsum : (∑ i : Fin N, values i) = (N : ℝ) * μ := by
    dsimp [μ, batchMean]
    field_simp [hNReal]
  have hmul :
      (∑ i : Fin N, 2 * μ * values i) =
        2 * μ * (∑ i : Fin N, values i) := by
    calc
      (∑ i : Fin N, 2 * μ * values i) =
          ∑ i : Fin N, (2 * μ) * values i := by
            apply Finset.sum_congr rfl
            intro i hi
            ring
      _ = 2 * μ * (∑ i : Fin N, values i) := by
        symm
        exact Finset.mul_sum Finset.univ (fun i : Fin N => values i) (2 * μ)
  have hconst : (∑ _i : Fin N, μ ^ 2) = (N : ℝ) * μ ^ 2 := by
    simp [Finset.sum_const]
  have hcenter :
      (∑ i : Fin N, (values i - μ) ^ 2) =
        (∑ i : Fin N, (values i) ^ 2) - (N : ℝ) * μ ^ 2 := by
    calc
      (∑ i : Fin N, (values i - μ) ^ 2) =
          ∑ i : Fin N, ((values i) ^ 2 - 2 * μ * values i + μ ^ 2) := by
            apply Finset.sum_congr rfl
            intro i hi
            ring
      _ = (∑ i : Fin N, (values i) ^ 2) -
            (∑ i : Fin N, 2 * μ * values i) +
            (∑ _i : Fin N, μ ^ 2) := by
        rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
      _ = (∑ i : Fin N, (values i) ^ 2) -
            2 * μ * (∑ i : Fin N, values i) +
            (N : ℝ) * μ ^ 2 := by rw [hmul, hconst]
      _ = (∑ i : Fin N, (values i) ^ 2) - (N : ℝ) * μ ^ 2 := by
        rw [hsum]
        ring
  unfold batchVariance
  rw [show batchMean values = μ by rfl, hcenter]
  dsimp [μ, batchMean]
  field_simp [hNReal]

def varianceMatchLoss (weight targetVariance predictionVariance : ℝ) : ℝ :=
  weight * (max 0 (targetVariance - predictionVariance)) ^ 2

theorem batch_variance_nonnegative {N : Nat} (_hN : 0 < N)
    (values : Fin N → ℝ) : 0 ≤ batchVariance values := by
  unfold batchVariance
  apply div_nonneg
  · apply Finset.sum_nonneg
    intro i hi
    exact sq_nonneg _
  · exact_mod_cast (Nat.zero_le N)

theorem variance_match_loss_bounded
    {weight targetVariance predictionVariance : ℝ}
    (hweight : 0 ≤ weight) (htarget : 0 ≤ targetVariance)
    (hprediction : 0 ≤ predictionVariance) :
    0 ≤ varianceMatchLoss weight targetVariance predictionVariance ∧
      varianceMatchLoss weight targetVariance predictionVariance ≤
        weight * targetVariance ^ 2 := by
  have hdeficitLow : 0 ≤ max 0 (targetVariance - predictionVariance) :=
    le_max_left _ _
  have hdeficitHigh : max 0 (targetVariance - predictionVariance) ≤ targetVariance :=
    max_le htarget (by linarith)
  have hsq :
      (max 0 (targetVariance - predictionVariance)) ^ 2 ≤ targetVariance ^ 2 :=
    (sq_le_sq₀ hdeficitLow htarget).2 hdeficitHigh
  constructor
  · unfold varianceMatchLoss
    exact mul_nonneg hweight (sq_nonneg _)
  · unfold varianceMatchLoss
    exact mul_le_mul_of_nonneg_left hsq hweight

theorem variance_match_loss_batch_bounded {N : Nat} (hN : 0 < N)
    (weight : ℝ) (hweight : 0 ≤ weight)
    (target prediction : Fin N → ℝ) :
    0 ≤ varianceMatchLoss weight (batchVariance target) (batchVariance prediction) ∧
      varianceMatchLoss weight (batchVariance target) (batchVariance prediction) ≤
        weight * (batchVariance target) ^ 2 := by
  exact variance_match_loss_bounded hweight
    (batch_variance_nonnegative hN target)
    (batch_variance_nonnegative hN prediction)

def sumExcept {N : Nat} (values : Fin N → ℝ) (excluded : Fin N) : ℝ :=
  ∑ i ∈ Finset.univ.erase excluded, values i

def sumSquaresExcept {N : Nat} (values : Fin N → ℝ) (excluded : Fin N) : ℝ :=
  ∑ i ∈ Finset.univ.erase excluded, (values i) ^ 2

theorem sum_update_coordinate_eq {N : Nat} (values : Fin N → ℝ)
    (coordinate : Fin N) (value : ℝ) :
    (∑ i : Fin N, Function.update values coordinate value i) =
      sumExcept values coordinate + value := by
  classical
  have hdecomp := Finset.sum_erase_add Finset.univ
    (fun i : Fin N => Function.update values coordinate value i)
    (Finset.mem_univ coordinate)
  have herased :
      (∑ i ∈ Finset.univ.erase coordinate,
        Function.update values coordinate value i) =
        sumExcept values coordinate := by
    apply Finset.sum_congr rfl
    intro i hi
    have hne : i ≠ coordinate := (Finset.mem_erase.mp hi).1
    simp [Function.update_of_ne hne]
  calc
    (∑ i : Fin N, Function.update values coordinate value i) =
        (∑ i ∈ Finset.univ.erase coordinate,
          Function.update values coordinate value i) +
          Function.update values coordinate value coordinate := hdecomp.symm
    _ = sumExcept values coordinate + value := by
      rw [herased]
      simp

theorem sum_squares_update_coordinate_eq {N : Nat} (values : Fin N → ℝ)
    (coordinate : Fin N) (value : ℝ) :
    (∑ i : Fin N, (Function.update values coordinate value i) ^ 2) =
      sumSquaresExcept values coordinate + value ^ 2 := by
  classical
  have hdecomp := Finset.sum_erase_add Finset.univ
    (fun i : Fin N => (Function.update values coordinate value i) ^ 2)
    (Finset.mem_univ coordinate)
  have herased :
      (∑ i ∈ Finset.univ.erase coordinate,
        (Function.update values coordinate value i) ^ 2) =
        sumSquaresExcept values coordinate := by
    apply Finset.sum_congr rfl
    intro i hi
    have hne : i ≠ coordinate := (Finset.mem_erase.mp hi).1
    simp [Function.update_of_ne hne]
  calc
    (∑ i : Fin N, (Function.update values coordinate value i) ^ 2) =
        (∑ i ∈ Finset.univ.erase coordinate,
          (Function.update values coordinate value i) ^ 2) +
          (Function.update values coordinate value coordinate) ^ 2 := hdecomp.symm
    _ = sumSquaresExcept values coordinate + value ^ 2 := by
      rw [herased]
      simp

def coordinateBatchMean {N : Nat} (values : Fin N → ℝ)
    (coordinate : Fin N) (value : ℝ) : ℝ :=
  (sumExcept values coordinate + value) / (N : ℝ)

def coordinateBatchSecondMoment {N : Nat} (values : Fin N → ℝ)
    (coordinate : Fin N) (value : ℝ) : ℝ :=
  (sumSquaresExcept values coordinate + value ^ 2) / (N : ℝ)

def coordinateBatchVariance {N : Nat} (values : Fin N → ℝ)
    (coordinate : Fin N) (value : ℝ) : ℝ :=
  coordinateBatchSecondMoment values coordinate value -
    (coordinateBatchMean values coordinate value) ^ 2

def activeVarianceMatchLossAlong {N : Nat} (weight targetVariance : ℝ)
    (values : Fin N → ℝ) (coordinate : Fin N) (value : ℝ) : ℝ :=
  weight * (targetVariance - coordinateBatchVariance values coordinate value) ^ 2

theorem coordinate_batch_mean_derivative {N : Nat} (hN : 0 < N)
    (values : Fin N → ℝ) (coordinate : Fin N) (value : ℝ) :
    HasDerivAt (coordinateBatchMean values coordinate)
      (1 / (N : ℝ)) value := by
  have hNReal : (N : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hN)
  change HasDerivAt
    (fun x => (sumExcept values coordinate + x) / (N : ℝ))
    (1 / (N : ℝ)) value
  simpa [Function.id_def] using
    (((hasDerivAt_id value).const_add (sumExcept values coordinate)).div_const (N : ℝ))

theorem coordinate_batch_second_moment_derivative {N : Nat} (hN : 0 < N)
    (values : Fin N → ℝ) (coordinate : Fin N) (value : ℝ) :
    HasDerivAt (coordinateBatchSecondMoment values coordinate)
      (2 * value / (N : ℝ)) value := by
  have hNReal : (N : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hN)
  change HasDerivAt
    (fun x => (sumSquaresExcept values coordinate + x ^ 2) / (N : ℝ))
    (2 * value / (N : ℝ)) value
  have hpow : HasDerivAt (fun x : ℝ => x ^ 2) (2 * value) value := by
    simpa using (hasDerivAt_pow 2 value)
  have h := (hpow.const_add (sumSquaresExcept values coordinate)).div_const (N : ℝ)
  simpa [Function.id_def] using h

theorem coordinate_batch_variance_derivative {N : Nat} (hN : 0 < N)
    (values : Fin N → ℝ) (coordinate : Fin N) (value : ℝ) :
    HasDerivAt (coordinateBatchVariance values coordinate)
      ((2 / (N : ℝ)) * (value - coordinateBatchMean values coordinate value))
      value := by
  have hmean := coordinate_batch_mean_derivative hN values coordinate value
  have hsecond := coordinate_batch_second_moment_derivative hN values coordinate value
  have hvar := hsecond.sub (hmean.pow 2)
  convert hvar using 1
  · rfl
  · norm_num [coordinateBatchVariance]
    field_simp

theorem active_variance_match_loss_derivative {N : Nat} (hN : 0 < N)
    (weight targetVariance : ℝ) (values : Fin N → ℝ)
    (coordinate : Fin N) (value : ℝ) :
    HasDerivAt (activeVarianceMatchLossAlong weight targetVariance values coordinate)
      ((4 * weight / (N : ℝ)) *
        (coordinateBatchVariance values coordinate value - targetVariance) *
        (value - coordinateBatchMean values coordinate value)) value := by
  have hvar := coordinate_batch_variance_derivative hN values coordinate value
  have hgap := hvar.const_sub targetVariance
  have hpow := hgap.pow 2
  have hloss := (HasDerivAt.const_mul weight hpow)
  change HasDerivAt
    (fun x => weight *
      (targetVariance - coordinateBatchVariance values coordinate x) ^ 2)
    _ value
  convert hloss using 1
  norm_num
  have hNReal : (N : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hN)
  field_simp [hNReal]
  ring

theorem clipped_loss_agrees_with_active_branch {N : Nat}
    (weight targetVariance : ℝ) (values : Fin N → ℝ)
    (coordinate : Fin N) (value : ℝ)
    (hactive : coordinateBatchVariance values coordinate value < targetVariance) :
    varianceMatchLoss weight targetVariance
        (coordinateBatchVariance values coordinate value) =
      activeVarianceMatchLossAlong weight targetVariance values coordinate value := by
  unfold varianceMatchLoss activeVarianceMatchLossAlong
  rw [max_eq_right (sub_nonneg.mpr (le_of_lt hactive))]

theorem variance_match_gradient_components_sum_zero {N : Nat} (hN : 0 < N)
    (weight targetVariance : ℝ) (values : Fin N → ℝ) :
    (∑ i : Fin N,
      (4 * weight / (N : ℝ)) * (batchVariance values - targetVariance) *
        (values i - batchMean values)) = 0 := by
  have hsum : ∑ i : Fin N, (values i - batchMean values) = 0 := by
    rw [Finset.sum_sub_distrib]
    have hconstant :
        (∑ _i : Fin N, batchMean values) = (N : ℝ) * batchMean values := by
      simp [Finset.sum_const]
    rw [hconstant]
    unfold batchMean
    have hNReal : (N : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hN)
    field_simp [hNReal]
    ring
  calc
    (∑ i : Fin N,
        (4 * weight / (N : ℝ)) * (batchVariance values - targetVariance) *
          (values i - batchMean values)) =
      ((4 * weight / (N : ℝ)) * (batchVariance values - targetVariance)) *
        (∑ i : Fin N, (values i - batchMean values)) := by
          rw [← Finset.mul_sum]
    _ = 0 := by rw [hsum]; ring

theorem coordinate_batch_mean_at_sample {N : Nat} (_hN : 0 < N)
    (values : Fin N → ℝ) (coordinate : Fin N) :
    coordinateBatchMean values coordinate (values coordinate) = batchMean values := by
  have hsum := sum_update_coordinate_eq values coordinate (values coordinate)
  unfold coordinateBatchMean batchMean
  rw [← hsum]
  simp

theorem coordinate_batch_variance_at_sample {N : Nat} (hN : 0 < N)
    (values : Fin N → ℝ) (coordinate : Fin N) :
    coordinateBatchVariance values coordinate (values coordinate) = batchVariance values := by
  have hsum := sum_squares_update_coordinate_eq values coordinate (values coordinate)
  have hmean := coordinate_batch_mean_at_sample hN values coordinate
  have hvariance := batchVariance_eq_moment hN values
  have hsumSelf :
      (∑ i : Fin N,
        (Function.update values coordinate (values coordinate) i) ^ 2) =
        (∑ i : Fin N, (values i) ^ 2) := by
    simp [Function.update_eq_self]
  have hsecond : coordinateBatchSecondMoment values coordinate (values coordinate) =
      (∑ i : Fin N, (values i) ^ 2) / (N : ℝ) := by
    unfold coordinateBatchSecondMoment
    rw [← hsum]
    rw [hsumSelf]
  unfold coordinateBatchVariance
  rw [hsecond, hmean]
  exact hvariance.symm

theorem variance_match_coordinate_derivative {N : Nat} (hN : 0 < N)
    (weight targetVariance : ℝ) (values : Fin N → ℝ) (coordinate : Fin N) :
    HasDerivAt (activeVarianceMatchLossAlong weight targetVariance values coordinate)
      ((4 * weight / (N : ℝ)) * (batchVariance values - targetVariance) *
        (values coordinate - batchMean values)) (values coordinate) := by
  have h := active_variance_match_loss_derivative hN weight targetVariance
    values coordinate (values coordinate)
  rw [coordinate_batch_variance_at_sample hN values coordinate,
      coordinate_batch_mean_at_sample hN values coordinate] at h
  exact h

theorem finite_batch_clipped_loss_agrees_with_active_branch {N : Nat}
    (hN : 0 < N) (weight targetVariance : ℝ) (values : Fin N → ℝ)
    (coordinate : Fin N)
    (hactive : batchVariance values < targetVariance) :
    varianceMatchLoss weight targetVariance (batchVariance values) =
      activeVarianceMatchLossAlong weight targetVariance values coordinate
        (values coordinate) := by
  have hcoord := hactive
  rw [← coordinate_batch_variance_at_sample hN values coordinate] at hcoord
  rw [← coordinate_batch_variance_at_sample hN values coordinate]
  exact clipped_loss_agrees_with_active_branch weight targetVariance
    values coordinate (values coordinate) hcoord

theorem active_variance_match_batch_gradient_sum_zero {N : Nat} (hN : 0 < N)
    (weight targetVariance : ℝ) (values : Fin N → ℝ) :
    (∑ i : Fin N,
      deriv (activeVarianceMatchLossAlong weight targetVariance values i)
        (values i)) = 0 := by
  calc
    (∑ i : Fin N,
      deriv (activeVarianceMatchLossAlong weight targetVariance values i)
        (values i)) =
      ∑ i : Fin N,
        (4 * weight / (N : ℝ)) * (batchVariance values - targetVariance) *
          (values i - batchMean values) := by
        apply Finset.sum_congr rfl
        intro i hi
        exact (variance_match_coordinate_derivative hN weight targetVariance
          values i).deriv
    _ = 0 := variance_match_gradient_components_sum_zero hN
      weight targetVariance values

def branchAlpha (L : Nat) : ℝ := 1 / ((2 * L : Nat) : ℝ)

def branchResidual {L : Nat} (branches : Fin (2 * L) → ℝ) : ℝ :=
  branchAlpha L * ∑ k : Fin (2 * L), Real.tanh (branches k)

theorem tanh_branch_abs_le_one (value : ℝ) : |Real.tanh value| ≤ 1 := by
  apply abs_le.mpr
  exact ⟨le_of_lt (Real.neg_one_lt_tanh value),
    le_of_lt (Real.tanh_lt_one value)⟩

theorem two_l_tanh_coordinates_bounded {L : Nat}
    (branches : Fin (2 * L) → ℝ) :
    ∀ k : Fin (2 * L), |Real.tanh (branches k)| ≤ 1 := by
  intro k
  exact tanh_branch_abs_le_one (branches k)

theorem branch_residual_abs_le_one {L : Nat} (hL : 0 < L)
    (branches : Fin (2 * L) → ℝ) : |branchResidual branches| ≤ 1 := by
  have hsum :
      |∑ k : Fin (2 * L), Real.tanh (branches k)| ≤ ((2 * L : Nat) : ℝ) := by
    calc
      |∑ k : Fin (2 * L), Real.tanh (branches k)| ≤
          ∑ k : Fin (2 * L), |Real.tanh (branches k)| :=
        Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _k : Fin (2 * L), (1 : ℝ) := by
        apply Finset.sum_le_sum
        intro k _
        exact two_l_tanh_coordinates_bounded branches k
      _ = ((2 * L : Nat) : ℝ) := by simp
  have hden : 0 < ((2 * L : Nat) : ℝ) := by
    exact_mod_cast (Nat.mul_pos (by decide : 0 < 2) hL)
  have halpha : 0 < branchAlpha L := by
    unfold branchAlpha
    exact div_pos (by norm_num) hden
  unfold branchResidual
  rw [abs_mul, abs_of_pos halpha]
  calc
    branchAlpha L * |∑ k : Fin (2 * L), Real.tanh (branches k)| ≤
        branchAlpha L * ((2 * L : Nat) : ℝ) :=
      mul_le_mul_of_nonneg_left hsum (le_of_lt halpha)
    _ = 1 := by
      unfold branchAlpha
      field_simp [ne_of_gt hden]

abbrev LayerState (Layers Width : Nat) := Fin Layers → Fin Width → ℝ

def stableTimeStep {Layers Width : Nat} (rho : ℝ)
    (rows : Fin Layers → Fin Width → Fin Width → ℝ)
    (drive old : LayerState Layers Width) : LayerState Layers Width :=
  fun layer node => stableDriveUpdate rho (drive layer node)
    (weightedActivity (rows layer node) (old layer))

def stableTimeRollout {Layers Width : Nat} (rho : ℝ)
    (rows : Fin Layers → Fin Width → Fin Width → ℝ)
    (driveAt : Nat → LayerState Layers Width) :
    Nat → LayerState Layers Width → LayerState Layers Width
  | 0, state => state
  | time + 1, state =>
      stableTimeStep rho rows (driveAt time)
        (stableTimeRollout rho rows driveAt time state)

/-- Interval invariance holds at every node, every layer, and every natural
time step, provided each layer/node row is stochastic and every supplied drive
and initial activity lies in `[0,1]`. -/
theorem stable_time_rollout_preserves_unit_interval
    {Layers Width : Nat} (rho : ℝ)
    (rows : Fin Layers → Fin Width → Fin Width → ℝ)
    (driveAt : Nat → LayerState Layers Width)
    (hRhoLow : 0 ≤ rho) (hRhoHigh : rho ≤ 1)
    (hRowsNonnegative : ∀ layer node source, 0 ≤ rows layer node source)
    (hRowsSum : ∀ layer node, ∑ source : Fin Width, rows layer node source = 1)
    (hDrive : ∀ time layer node,
      0 ≤ driveAt time layer node ∧ driveAt time layer node ≤ 1)
    (initial : LayerState Layers Width)
    (hInitial : ∀ layer node, 0 ≤ initial layer node ∧ initial layer node ≤ 1) :
    ∀ time layer node,
      0 ≤ stableTimeRollout rho rows driveAt time initial layer node ∧
        stableTimeRollout rho rows driveAt time initial layer node ≤ 1 := by
  intro time
  induction time with
  | zero =>
      intro layer node
      simpa [stableTimeRollout] using hInitial layer node
  | succ time ih =>
      intro layer node
      let oldLayer : Fin Width → ℝ :=
        fun source => stableTimeRollout rho rows driveAt time initial layer source
      have hOld : ∀ source, 0 ≤ oldLayer source ∧ oldLayer source ≤ 1 := by
        intro source
        simpa [oldLayer] using ih layer source
      simpa [stableTimeRollout, stableTimeStep, oldLayer] using
        stable_drive_update_preserves_unit_interval
          rho (driveAt time layer node) (rows layer node) oldLayer
          hRhoLow hRhoHigh (hDrive time layer node).1 (hDrive time layer node).2
          (hRowsNonnegative layer node) (hRowsSum layer node) hOld

theorem all_layers_two_l_tanh_coordinates_bounded
    {Layers L : Nat} (branches : Fin Layers → Fin (2 * L) → ℝ) :
    ∀ layer coordinate,
      |Real.tanh (branches layer coordinate)| ≤ 1 := by
  intro layer coordinate
  exact tanh_branch_abs_le_one (branches layer coordinate)

theorem all_layers_branch_residual_abs_le_one
    {Layers L : Nat} (hL : 0 < L)
    (branches : Fin Layers → Fin (2 * L) → ℝ) :
    ∀ layer, |branchResidual (branches layer)| ≤ 1 := by
  intro layer
  exact branch_residual_abs_le_one hL (branches layer)

end

end AMA10.CoreStableDynamics
