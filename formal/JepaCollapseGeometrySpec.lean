module

import Mathlib.Data.Nat.Bitwise
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

open scoped BigOperators

/-!
Finite mathematical specification of one Walsh/Hadamard sketch null direction
and a finite Epps–Pulley characteristic-function sample objective. This does
not prove the full LeJEPA training analysis or a C/OpenCL refinement.
-/

namespace AMA10.JepaCollapseGeometrySpec

noncomputable section

def sketchRows : Nat := 64
def projectionPositions : Nat := 1024
def featureWidth : Nat := 768

theorem fixed_sketch_layout :
    sketchRows = 64 ∧ projectionPositions = 1024 ∧ featureWidth = 768 :=
  ⟨rfl, rfl, rfl⟩

abbrev SketchInput := Fin projectionPositions → Fin featureWidth → ℝ
abbrev SketchOutput := Fin sketchRows → Fin featureWidth → ℝ
abbrev FeatureVector := Fin featureWidth → ℝ

def walshBitCount (row position : Nat) : Nat :=
  ∑ bit ∈ Finset.range 6,
    if (row &&& position).testBit bit then 1 else 0

/-- `(-1)^(popcount(row & position))`, with the six active row bits explicit. -/
def hadamardSign (row position : Nat) : ℝ :=
  (-1 : ℝ) ^ walshBitCount row position

lemma land_row_64_eq_zero {row : Nat} (hrow : row < 64) :
    row &&& 64 = 0 := by
  have hrowPow : row < 2 ^ 6 := by simpa using hrow
  have hbit : row.testBit 6 = false := Nat.testBit_eq_false_of_lt hrowPow
  rw [show (64 : Nat) = 2 ^ 6 by norm_num, Nat.and_two_pow, hbit]
  simp

theorem hadamard_sign_position_zero_eq_sixtyfour {row : Nat}
    (hrow : row < 64) :
    hadamardSign row 0 = hadamardSign row 64 := by
  have hzero : row &&& 0 = 0 := by simp
  have hsixtyfour := land_row_64_eq_zero hrow
  simp [hadamardSign, walshBitCount, hzero, hsixtyfour]

def basisDifference {P : Nat} (first second : Fin P) : Fin P → ℝ :=
  fun p => (if p = first then 1 else 0) - (if p = second then 1 else 0)

def fixedWalshSketch (input : SketchInput) : SketchOutput :=
  fun row feature =>
    ∑ position : Fin projectionPositions,
      hadamardSign row.val position.val * input position feature

def walshNullDirection (featureVector : FeatureVector) : SketchInput :=
  fun position feature =>
    basisDifference (⟨0, by norm_num [projectionPositions]⟩ : Fin projectionPositions)
      ⟨64, by norm_num [projectionPositions]⟩ position * featureVector feature

lemma walsh_basis_projection {row : Fin sketchRows} (position : Fin projectionPositions) :
    (∑ p : Fin projectionPositions,
      hadamardSign row.val p.val * (if p = position then (1 : ℝ) else 0)) =
      hadamardSign row.val position.val := by
  simp

theorem fixed_walsh_sketch_annihilates_e0_minus_e64
    (featureVector : FeatureVector) (row : Fin sketchRows) (feature : Fin featureWidth) :
    fixedWalshSketch (walshNullDirection featureVector) row feature = 0 := by
  let p0 : Fin projectionPositions := ⟨0, by norm_num [projectionPositions]⟩
  let p64 : Fin projectionPositions := ⟨64, by norm_num [projectionPositions]⟩
  have hsign : hadamardSign row.val p0.val = hadamardSign row.val p64.val := by
    apply hadamard_sign_position_zero_eq_sixtyfour
    exact row.isLt
  unfold fixedWalshSketch walshNullDirection
  change (∑ p : Fin projectionPositions,
      hadamardSign row.val p.val * (basisDifference p0 p64 p * featureVector feature)) = 0
  have hsum :
      (∑ p : Fin projectionPositions,
        hadamardSign row.val p.val * basisDifference p0 p64 p) = 0 := by
    unfold basisDifference
    let f0 : Fin projectionPositions → ℝ := fun p =>
      hadamardSign row.val p.val * (if p = p0 then 1 else 0)
    let f64 : Fin projectionPositions → ℝ := fun p =>
      hadamardSign row.val p.val * (if p = p64 then 1 else 0)
    have hrewrite :
        (∑ p : Fin projectionPositions,
          hadamardSign row.val p.val *
            ((if p = p0 then 1 else 0) - (if p = p64 then 1 else 0))) =
          ∑ p : Fin projectionPositions, (f0 p - f64 p) := by
      apply Finset.sum_congr rfl
      intro p _
      ring
    rw [hrewrite, Finset.sum_sub_distrib]
    have hf0 : (∑ p : Fin projectionPositions, f0 p) =
        hadamardSign row.val p0.val := by
      simp [f0]
    have hf64 : (∑ p : Fin projectionPositions, f64 p) =
        hadamardSign row.val p64.val := by
      simp [f64]
    rw [hf0, hf64, hsign]
    ring
  calc
    (∑ p : Fin projectionPositions,
        hadamardSign row.val p.val * (basisDifference p0 p64 p * featureVector feature)) =
      (∑ p : Fin projectionPositions,
        hadamardSign row.val p.val * basisDifference p0 p64 p) * featureVector feature := by
          calc
            (∑ p : Fin projectionPositions,
                hadamardSign row.val p.val *
                  (basisDifference p0 p64 p * featureVector feature)) =
              ∑ p : Fin projectionPositions,
                (hadamardSign row.val p.val * basisDifference p0 p64 p) *
                  featureVector feature := by
                    apply Finset.sum_congr rfl
                    intro p _
                    ring
            _ = (∑ p : Fin projectionPositions,
                  hadamardSign row.val p.val * basisDifference p0 p64 p) *
                featureVector feature := by rw [Finset.sum_mul]
    _ = 0 := by rw [hsum]; ring

def finiteAverage {N : Nat} (values : Fin N → ℝ) : ℝ :=
  (∑ i : Fin N, values i) / (N : ℝ)

lemma finiteAverage_constant {N : Nat} (hN : 0 < N) (value : ℝ)
    (values : Fin N → ℝ) (hvalues : ∀ i, values i = value) :
    finiteAverage values = value := by
  unfold finiteAverage
  rw [Finset.sum_congr rfl (fun i _ => hvalues i), Finset.sum_const, Finset.card_fin]
  have hNR : (N : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hN)
  rw [nsmul_eq_mul]
  field_simp

def cosineMean {N : Nat} (frequency : ℝ) (samples : Fin N → ℝ) : ℝ :=
  finiteAverage (fun i => Real.cos (frequency * samples i))

def sineMean {N : Nat} (frequency : ℝ) (samples : Fin N → ℝ) : ℝ :=
  finiteAverage (fun i => Real.sin (frequency * samples i))

def eppsPulleySampleLoss {N : Nat} (frequency : ℝ) (samples : Fin N → ℝ) : ℝ :=
  (cosineMean frequency samples - Real.exp (-(frequency ^ 2 / 2))) ^ 2 +
    (sineMean frequency samples) ^ 2

def zeroExceptAt {N : Nat} (sample : Fin N) (value : ℝ) : Fin N → ℝ :=
  fun i => if i = sample then value else 0

theorem cosineMean_zero_samples {N : Nat} (hN : 0 < N) (frequency : ℝ) :
    cosineMean frequency (fun _ : Fin N => 0) = 1 := by
  unfold cosineMean
  apply finiteAverage_constant hN 1
  intro i
  simp

theorem sineMean_zero_samples {N : Nat} (hN : 0 < N) (frequency : ℝ) :
    sineMean frequency (fun _ : Fin N => 0) = 0 := by
  unfold sineMean
  apply finiteAverage_constant hN 0
  intro i
  simp

theorem eppsPulley_loss_zero_samples_eq {N : Nat} (hN : 0 < N)
    (frequency : ℝ) :
    eppsPulleySampleLoss frequency (fun _ : Fin N => 0) =
      (1 - Real.exp (-(frequency ^ 2 / 2))) ^ 2 := by
  simp [eppsPulleySampleLoss, cosineMean_zero_samples hN,
    sineMean_zero_samples hN]

theorem eppsPulley_loss_zero_samples_pos {N : Nat} (hN : 0 < N)
    {frequency : ℝ} (hfrequency : frequency ≠ 0) :
    0 < eppsPulleySampleLoss frequency (fun _ : Fin N => 0) := by
  rw [eppsPulley_loss_zero_samples_eq hN]
  have harg : -(frequency ^ 2 / 2) < 0 := by
    have hsq : 0 < frequency ^ 2 := sq_pos_of_ne_zero hfrequency
    have hdiv : 0 < frequency ^ 2 / 2 := div_pos hsq (by norm_num)
    linarith
  have hexp : Real.exp (-(frequency ^ 2 / 2)) < 1 :=
    Real.exp_lt_one_iff.mpr harg
  positivity

theorem eppsPulley_loss_zero_samples_pos_of_frequency_pos {N : Nat}
    (hN : 0 < N) {frequency : ℝ} (hfrequency : 0 < frequency) :
    0 < eppsPulleySampleLoss frequency (fun _ : Fin N => 0) :=
  eppsPulley_loss_zero_samples_pos hN (ne_of_gt hfrequency)

theorem coordinatePath_hasDerivAt {N : Nat} (sample i : Fin N) :
    HasDerivAt (fun t => zeroExceptAt sample t i)
      (if i = sample then 1 else 0) 0 := by
  by_cases hi : i = sample
  · subst i
    simp [zeroExceptAt]
    exact hasDerivAt_id 0
  · simp [zeroExceptAt, hi]
    exact hasDerivAt_const 0 0

theorem cosineMean_coordinatePath_hasDerivAt {N : Nat} (_hN : 0 < N)
    (frequency : ℝ) (sample : Fin N) :
    HasDerivAt (fun t => cosineMean frequency (zeroExceptAt sample t)) 0 0 := by
  have hterm (i : Fin N) :
      HasDerivAt (fun t => Real.cos (frequency * zeroExceptAt sample t i)) 0 0 := by
    by_cases hi : i = sample
    · subst i
      have hmul := (hasDerivAt_id (0 : ℝ)).mul_const frequency
      have hmul' : HasDerivAt (fun t : ℝ => frequency * t) frequency 0 := by
        simpa [mul_comm] using hmul
      have hcos := HasDerivAt.comp_of_eq (0 : ℝ)
        (Real.hasDerivAt_cos 0) hmul' (by simp)
      simpa [Function.comp_def, zeroExceptAt] using hcos
    · simp [zeroExceptAt, hi]
      exact hasDerivAt_const (0 : ℝ) (1 : ℝ)
  have hsum := HasDerivAt.fun_sum (fun i (_ : i ∈ Finset.univ) => hterm i)
  have havg := hsum.div_const (N : ℝ)
  change HasDerivAt (fun t =>
    (∑ i : Fin N, Real.cos (frequency * zeroExceptAt sample t i)) / (N : ℝ)) 0 0
  convert havg using 1
  simp

theorem sineMean_coordinatePath_hasDerivAt {N : Nat} (_hN : 0 < N)
    (frequency : ℝ) (sample : Fin N) :
    HasDerivAt (fun t => sineMean frequency (zeroExceptAt sample t))
      (frequency / (N : ℝ)) 0 := by
  have hterm (i : Fin N) :
      HasDerivAt (fun t => Real.sin (frequency * zeroExceptAt sample t i))
        (if i = sample then frequency else 0) 0 := by
    by_cases hi : i = sample
    · subst i
      have hmul := (hasDerivAt_id (0 : ℝ)).mul_const frequency
      have hmul' : HasDerivAt (fun t : ℝ => frequency * t) frequency 0 := by
        simpa [mul_comm] using hmul
      have hsin := HasDerivAt.comp_of_eq (0 : ℝ)
        (Real.hasDerivAt_sin 0) hmul' (by simp)
      simpa [Function.comp_def, zeroExceptAt] using hsin
    · simp [zeroExceptAt, hi]
      exact hasDerivAt_const (0 : ℝ) (0 : ℝ)
  have hsum := HasDerivAt.fun_sum (fun i (_ : i ∈ Finset.univ) => hterm i)
  have havg := hsum.div_const (N : ℝ)
  change HasDerivAt (fun t =>
    (∑ i : Fin N, Real.sin (frequency * zeroExceptAt sample t i)) / (N : ℝ))
    (frequency / (N : ℝ)) 0
  convert havg using 1
  simp

theorem eppsPulley_zero_sample_coordinate_derivative {N : Nat}
    (hN : 0 < N) (frequency : ℝ) (sample : Fin N) :
    HasDerivAt
      (fun value => eppsPulleySampleLoss frequency (zeroExceptAt sample value)) 0 0 := by
  have hcos := cosineMean_coordinatePath_hasDerivAt hN frequency sample
  have hsin := sineMean_coordinatePath_hasDerivAt hN frequency sample
  have hcos0 : cosineMean frequency (zeroExceptAt sample 0) = 1 := by
    have hz : zeroExceptAt sample 0 = fun _ : Fin N => 0 := by
      funext i
      simp [zeroExceptAt]
    rw [hz, cosineMean_zero_samples hN]
  have hsin0 : sineMean frequency (zeroExceptAt sample 0) = 0 := by
    have hz : zeroExceptAt sample 0 = fun _ : Fin N => 0 := by
      funext i
      simp [zeroExceptAt]
    rw [hz, sineMean_zero_samples hN]
  let target := Real.exp (-(frequency ^ 2 / 2))
  have herror := hcos.sub (hasDerivAt_const (0 : ℝ) target)
  have herrorSq := herror.pow 2
  have hsinSq := hsin.pow 2
  have hsum := herrorSq.add hsinSq
  have hsum' : HasDerivAt
      ((((fun t => cosineMean frequency (zeroExceptAt sample t)) -
          (fun _ => target)) ^ 2 +
        (fun t => sineMean frequency (zeroExceptAt sample t)) ^ 2)) 0 0 := by
    apply hsum.congr_deriv
    simp [hcos0, hsin0]
  simpa only [eppsPulleySampleLoss, hcos0, hsin0, target,
    ← Pi.add_def, ← Pi.pow_def, ← Pi.sub_def] using hsum'

def finiteEppsPulleyLoss {N Q : Nat} (frequencies weights : Fin Q → ℝ)
    (samples : Fin N → ℝ) : ℝ :=
  ∑ q : Fin Q, weights q * eppsPulleySampleLoss (frequencies q) samples

theorem finiteEppsPulley_zero_samples_pos {N Q : Nat} (hN : 0 < N)
    (frequencies weights : Fin Q → ℝ) (hweights : ∀ q, 0 ≤ weights q)
    (hfrequency : ∃ q, 0 < weights q ∧ frequencies q ≠ 0) :
    0 < finiteEppsPulleyLoss frequencies weights (fun _ : Fin N => 0) := by
  have hterms : ∀ q ∈ Finset.univ,
      0 ≤ weights q * eppsPulleySampleLoss (frequencies q) (fun _ : Fin N => 0) := by
    intro q _
    apply mul_nonneg (hweights q)
    exact add_nonneg (sq_nonneg _) (sq_nonneg _)
  obtain ⟨q0, hw0, hf0⟩ := hfrequency
  have hsingle : 0 < eppsPulleySampleLoss (frequencies q0) (fun _ : Fin N => 0) :=
    eppsPulley_loss_zero_samples_pos hN hf0
  apply Finset.sum_pos' hterms
  exact ⟨q0, Finset.mem_univ _, mul_pos hw0 hsingle⟩

theorem finiteEppsPulley_zero_sample_coordinate_derivative {N Q : Nat}
    (hN : 0 < N) (frequencies weights : Fin Q → ℝ) (sample : Fin N) :
    HasDerivAt
      (fun value => finiteEppsPulleyLoss frequencies weights
        (zeroExceptAt sample value)) 0 0 := by
  have hterm (q : Fin Q) :
      HasDerivAt
        (fun value => weights q *
          eppsPulleySampleLoss (frequencies q) (zeroExceptAt sample value)) 0 0 := by
    have h := (eppsPulley_zero_sample_coordinate_derivative hN
      (frequencies q) sample).const_mul (weights q)
    simpa [mul_comm] using h
  simpa [finiteEppsPulleyLoss] using
    HasDerivAt.fun_sum (fun q (_ : q ∈ Finset.univ) => hterm q)

end

end AMA10.JepaCollapseGeometrySpec
