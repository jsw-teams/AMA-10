module

public import AMA10Formal
public import Mathlib.Analysis.SpecialFunctions.Sqrt

@[expose] public section

open scoped BigOperators

/-!
Mathematical model of the current centered covariance regularizer and its
sketch-space reverse kernel. The arithmetic is over `ℝ`; OpenCL uses `float`
and can differ by rounding. The statement below is an algebraic stationary
point of this anti-collapse branch, not a claim that training reaches collapse.

Falsifiable follow-up candidates are to measure (by modality and layer) the
online/EMA feature variance, effective rank, covariance, and norms of dCov,
dSketch, and dOnline on real batches; then compare initialization, target-view
semantics, sample diversity, and controlled random perturbation arms on held
out prediction and cross-modal alignment. This file does not select a remedy.
-/

namespace AMA10.JepaAntiCollapseSpec

noncomputable section

abbrev TargetRows (N D : Nat) := Fin N → Fin D → ℝ
abbrev SketchRows (N R : Nat) := Fin N → Fin R → ℝ
abbrev SketchMatrix (R D : Nat) := Fin R → Fin D → ℝ

def fixedLinearSketch {N R D : Nat} (matrix : SketchMatrix R D)
    (scale : ℝ) (targets : TargetRows N D) : SketchRows N R :=
  fun n k => scale * ∑ d : Fin D, matrix k d * targets n d

theorem fixed_sketch_preserves_constant_rows {N R D : Nat}
    (matrix : SketchMatrix R D) (scale : ℝ) (targets : TargetRows N D)
    (hconstant : ∀ n m d, targets n d = targets m d) :
    ∀ n m k, fixedLinearSketch matrix scale targets n k =
      fixedLinearSketch matrix scale targets m k := by
  intro n m k
  unfold fixedLinearSketch
  congr 1
  apply Finset.sum_congr rfl
  intro d _
  rw [hconstant n m d]

def sampleMean {N : Nat} (values : Fin N → ℝ) : ℝ :=
  _root_.AMA10.finiteMean values

theorem sample_mean_of_constant {N : Nat} (hN : 0 < N) (c : ℝ)
    (values : Fin N → ℝ) (hvalues : ∀ n, values n = c) :
    sampleMean values = c := by
  unfold sampleMean
  exact _root_.AMA10.finite_mean_of_constant N hN c values hvalues

def populationCovariance {N R : Nat} (rows : SketchRows N R)
    (k l : Fin R) : ℝ :=
  sampleMean (fun n =>
    (rows n k - sampleMean (fun i => rows i k)) *
      (rows n l - sampleMean (fun i => rows i l)))

theorem population_covariance_diagonal_nonnegative {N R : Nat}
    (rows : SketchRows N R) (k : Fin R) :
    0 ≤ populationCovariance rows k k := by
  unfold populationCovariance sampleMean
  apply _root_.AMA10.finite_mean_nonneg
  intro n
  nlinarith [sq_nonneg (rows n k - sampleMean (fun i => rows i k))]

theorem sample_mean_of_identical_rows {N R : Nat} (hN : 0 < N)
    (rows : SketchRows N R) (hconstant : ∀ n m k, rows n k = rows m k)
    (n : Fin N) (k : Fin R) :
    sampleMean (fun i => rows i k) = rows n k := by
  apply sample_mean_of_constant hN (rows n k)
  intro i
  exact hconstant i n k

theorem centered_covariance_zero_of_constant_rows {N R : Nat}
    (hN : 0 < N) (rows : SketchRows N R)
    (hconstant : ∀ n m k, rows n k = rows m k) (k l : Fin R) :
    populationCovariance rows k l = 0 := by
  unfold populationCovariance
  apply sample_mean_of_constant hN 0
  intro n
  rw [sample_mean_of_identical_rows hN rows hconstant n k,
      sample_mean_of_identical_rows hN rows hconstant n l]
  simp [hconstant n (⟨0, hN⟩) k, hconstant n (⟨0, hN⟩) l]

def varianceFloor : ℝ := 1 / 2
def varianceEpsilon : ℝ := 1 / 10000

def varianceHinge (variance : ℝ) : ℝ :=
  max 0 (varianceFloor - Real.sqrt (variance + varianceEpsilon))

def varianceFloorTerm (variance : ℝ) : ℝ :=
  varianceHinge variance ^ 2

def covarianceDenominator (R : Nat) : ℝ :=
  ((R * (R - 1) : Nat) : ℝ)

def varianceLoss {N R : Nat} (rows : SketchRows N R) : ℝ :=
  sampleMean (fun k : Fin R =>
    varianceFloorTerm (populationCovariance rows k k))

def covarianceLoss {N R : Nat} (rows : SketchRows N R) : ℝ :=
  ∑ k : Fin R, ∑ l : Fin R,
    if k = l then 0 else
      (populationCovariance rows k l) ^ 2 / covarianceDenominator R

def antiCollapseLoss {N R : Nat} (rows : SketchRows N R) : ℝ :=
  varianceLoss rows + (1 / 100 : ℝ) * covarianceLoss rows

theorem sqrt_variance_epsilon :
    Real.sqrt (varianceEpsilon : ℝ) = (1 / 100 : ℝ) := by
  unfold varianceEpsilon
  rw [show (1 / 10000 : ℝ) = (1 / 100 : ℝ) ^ 2 by norm_num,
    Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 1 / 100)]

theorem variance_floor_at_zero :
    varianceFloorTerm 0 = ((49 : ℝ) / 100) ^ 2 := by
  unfold varianceFloorTerm varianceHinge varianceFloor
  rw [show (0 : ℝ) + varianceEpsilon = varianceEpsilon by ring,
    sqrt_variance_epsilon]
  norm_num

theorem variance_loss_of_constant_rows {N R : Nat}
    (hN : 0 < N) (hR : 0 < R) (rows : SketchRows N R)
    (hconstant : ∀ n m k, rows n k = rows m k) :
    varianceLoss rows = ((49 : ℝ) / 100) ^ 2 := by
  unfold varianceLoss
  apply sample_mean_of_constant hR (((49 : ℝ) / 100) ^ 2)
  intro k
  rw [centered_covariance_zero_of_constant_rows hN rows hconstant k k,
    variance_floor_at_zero]

theorem variance_loss_of_constant_rows_positive {N R : Nat}
    (hN : 0 < N) (hR : 0 < R) (rows : SketchRows N R)
    (hconstant : ∀ n m k, rows n k = rows m k) :
    0 < varianceLoss rows := by
  rw [variance_loss_of_constant_rows hN hR rows hconstant]
  positivity

theorem covariance_loss_of_constant_rows {N R : Nat}
    (hN : 0 < N) (rows : SketchRows N R)
    (hconstant : ∀ n m k, rows n k = rows m k) :
    covarianceLoss rows = 0 := by
  unfold covarianceLoss
  apply Finset.sum_eq_zero
  intro k _
  apply Finset.sum_eq_zero
  intro l _
  rw [centered_covariance_zero_of_constant_rows hN rows hconstant k l]
  by_cases hkl : k = l <;> simp [hkl]

theorem anti_collapse_loss_of_constant_rows_positive {N R : Nat}
    (hN : 2 ≤ N) (hR : 0 < R) (rows : SketchRows N R)
    (hconstant : ∀ n m k, rows n k = rows m k) :
    0 < antiCollapseLoss rows := by
  have hNpos : 0 < N := by omega
  rw [antiCollapseLoss,
    variance_loss_of_constant_rows hNpos hR rows hconstant,
    covariance_loss_of_constant_rows hNpos rows hconstant]
  norm_num

/-! This is the `dcov[k,l]` coefficient consumed by `jepa_sketch_gradient`.
The diagonal is the derivative of the variance hinge divided by R; the
off-diagonal coefficient is the derivative of 0.01 times the ordered-pair
covariance loss, hence `0.02 / (R(R-1))`. -/
def covarianceGradientCoefficient {N R : Nat} (rows : SketchRows N R)
    (k l : Fin R) : ℝ :=
  if k = l then
    let covariance := populationCovariance rows k k
    let root := Real.sqrt (covariance + varianceEpsilon)
    let hinge := varianceFloor - root
    if 0 < hinge then -hinge / ((R : ℝ) * root) else 0
  else
    (1 / 50 : ℝ) * populationCovariance rows k l /
      covarianceDenominator R

def sketchGradient {N R : Nat} (rows : SketchRows N R)
    (n : Fin N) (k : Fin R) : ℝ :=
  (2 / (N : ℝ)) *
    ∑ l : Fin R,
      covarianceGradientCoefficient rows k l *
        (rows n l - sampleMean (fun i => rows i l))

theorem sketch_gradient_zero_of_constant_rows {N R : Nat}
    (hN : 0 < N) (rows : SketchRows N R)
    (hconstant : ∀ n m k, rows n k = rows m k) :
    ∀ n k, sketchGradient rows n k = 0 := by
  intro n k
  unfold sketchGradient
  have hsum :
      (∑ l : Fin R,
        covarianceGradientCoefficient rows k l *
          (rows n l - sampleMean (fun i => rows i l))) = 0 := by
    apply Finset.sum_eq_zero
    intro l _
    rw [sample_mean_of_identical_rows hN rows hconstant n l]
    simp
  rw [hsum]
  simp

abbrev SketchGradientRows (N R : Nat) := Fin N → Fin R → ℝ

def sketchAdjoint {N R D : Nat} (matrix : SketchMatrix R D) (scale : ℝ)
    (dSketch : SketchGradientRows N R) : TargetRows N D :=
  fun n d => scale * ∑ k : Fin R, matrix k d * dSketch n k

theorem sketch_adjoint_zero_of_zero_sketch_gradient {N R D : Nat}
    (matrix : SketchMatrix R D) (scale : ℝ)
    (dSketch : SketchGradientRows N R)
    (hzero : ∀ n k, dSketch n k = 0) :
    ∀ n d, sketchAdjoint matrix scale dSketch n d = 0 := by
  intro n d
  unfold sketchAdjoint
  simp [hzero]

def trainingAntiCollapseLoss {N R : Nat} (rows : SketchRows N R) : ℝ :=
  if 2 ≤ N then antiCollapseLoss rows else 0

def trainingSketchGradient {N R : Nat} (rows : SketchRows N R) :
    SketchGradientRows N R :=
  if 2 ≤ N then
    fun n k => sketchGradient rows n k
  else
    fun _ _ => 0

def antiCollapseSkipped (N : Nat) : Bool := decide (N < 2)

theorem anti_collapse_loss_skipped_below_two_rows {N R : Nat}
    (rows : SketchRows N R) (hN : N < 2) :
    trainingAntiCollapseLoss rows = 0 := by
  have hnot : ¬ 2 ≤ N := by omega
  simp [trainingAntiCollapseLoss, hnot]

theorem sketch_gradient_skipped_below_two_rows {N R : Nat}
    (rows : SketchRows N R) (hN : N < 2) :
    trainingSketchGradient rows = fun _ _ => 0 := by
  have hnot : ¬ 2 ≤ N := by omega
  simp [trainingSketchGradient, hnot]

theorem anti_collapse_skip_flag_below_two_rows {N : Nat}
    (hN : N < 2) : antiCollapseSkipped N = true := by
  simp [antiCollapseSkipped, hN]

theorem constant_online_rows_have_positive_penalty_and_zero_sketch_gradient
    {N R D : Nat} (hN : 2 ≤ N) (hR : 0 < R)
    (matrix : SketchMatrix R D) (scale : ℝ) (targets : TargetRows N D)
    (hconstant : ∀ n m d, targets n d = targets m d) :
    (∀ k l, populationCovariance (fixedLinearSketch matrix scale targets) k l = 0) ∧
    0 < varianceLoss (fixedLinearSketch matrix scale targets) ∧
    0 < antiCollapseLoss (fixedLinearSketch matrix scale targets) ∧
    (∀ n k, sketchGradient (fixedLinearSketch matrix scale targets) n k = 0) := by
  let rows := fixedLinearSketch matrix scale targets
  have hRows : ∀ n m k, rows n k = rows m k :=
    fixed_sketch_preserves_constant_rows matrix scale targets hconstant
  have hNpos : 0 < N := by omega
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro k l
    exact centered_covariance_zero_of_constant_rows hNpos rows hRows k l
  · exact variance_loss_of_constant_rows_positive hNpos hR rows hRows
  · exact anti_collapse_loss_of_constant_rows_positive hN hR rows hRows
  · exact sketch_gradient_zero_of_constant_rows hNpos rows hRows

end

end AMA10.JepaAntiCollapseSpec
