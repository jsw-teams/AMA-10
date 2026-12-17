module

import AMA10Formal
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Mul

open scoped BigOperators

/-!
Finite real-valued specification for an input/query-derived frozen anchor
auxiliary target. `coordinateMSE` is squared error averaged over N examples
and D embedding coordinates, so its per-coordinate derivative matches the
current C scaling `2 * error / (N * D)`. The theorems characterize only
feature-space gradients at a constant prediction; they make no claim about
encoder parameter gradients or training outcomes.
-/

namespace AMA10.JepaAnchorSpec

noncomputable section

def sampleMean {N : Nat} (a : Fin N → ℝ) : ℝ :=
  (∑ i, a i) / (N : ℝ)

def populationVariance {N : Nat} (a : Fin N → ℝ) : ℝ :=
  (∑ i, (a i - sampleMean a) ^ 2) / (N : ℝ)

def coordinateMSE {N D : Nat} (a pred : Fin N → ℝ) : ℝ :=
  (∑ i, (pred i - a i) ^ 2) / ((N * D : Nat) : ℝ)

def coordinateMSEAt {N D : Nat} (a : Fin N → ℝ) (i : Fin N)
    (z : ℝ) : ℝ :=
  (z - a i) ^ 2 / ((N * D : Nat) : ℝ)

def featureGradient {N D : Nat} (a : Fin N → ℝ) (c : ℝ)
    (i : Fin N) : ℝ :=
  (2 * (c - a i)) / ((N * D : Nat) : ℝ)

theorem coordinate_mse_hasDerivAt {N D : Nat} (a : Fin N → ℝ)
    (i : Fin N) (c : ℝ) :
    HasDerivAt (coordinateMSEAt (D := D) a i)
      (featureGradient (D := D) a c i) c := by
  change HasDerivAt (fun z : ℝ => (z - a i) ^ 2 / ((N * D : Nat) : ℝ))
    (2 * (c - a i) / ((N * D : Nat) : ℝ)) c
  have hsub : HasDerivAt (fun z : ℝ => z - a i) 1 c :=
    (hasDerivAt_sub_const_iff (a i)).2 (hasDerivAt_id c)
  convert (hsub.pow 2).div_const ((N * D : Nat) : ℝ) using 1; ring_nf

def featureGradientNormSq {N D : Nat} (a : Fin N → ℝ) (c : ℝ) : ℝ :=
  ∑ i, (featureGradient (D := D) a c i) ^ 2

theorem sample_mean_centered_sum_zero {N : Nat} (hN : 0 < N)
    (a : Fin N → ℝ) :
    (∑ i, (a i - sampleMean a)) = 0 := by
  unfold sampleMean
  rw [Finset.sum_sub_distrib]
  simp only [Finset.sum_const, Finset.card_fin]
  simp only [nsmul_eq_mul]
  field_simp
  ring

theorem constant_prediction_gradient_norm_identity {N D : Nat}
    (hN : 0 < N) (hD : 0 < D) (a : Fin N → ℝ) (c : ℝ) :
    featureGradientNormSq (D := D) a c =
      (4 * (populationVariance a + (c - sampleMean a) ^ 2)) /
        ((N : ℝ) * (D : ℝ) ^ 2) := by
  have hNreal : (N : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hN)
  have hDreal : (D : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hD)
  have hNDreal : ((N * D : Nat) : ℝ) ≠ 0 := by
    exact_mod_cast (Nat.ne_of_gt (Nat.mul_pos hN hD))
  have hsum :
      (∑ i : Fin N, (c - a i) ^ 2) =
        (∑ i : Fin N, (a i - sampleMean a) ^ 2) +
          (N : ℝ) * (c - sampleMean a) ^ 2 := by
    calc
      (∑ i : Fin N, (c - a i) ^ 2) =
          ∑ i : Fin N,
            ((a i - sampleMean a) ^ 2 + (c - sampleMean a) ^ 2 -
              2 * (c - sampleMean a) * (a i - sampleMean a)) := by
        apply Finset.sum_congr rfl
        intro i _
        ring
      _ = (∑ i : Fin N, (a i - sampleMean a) ^ 2) +
            (N : ℝ) * (c - sampleMean a) ^ 2 -
              2 * (c - sampleMean a) *
                (∑ i : Fin N, (a i - sampleMean a)) := by
        rw [Finset.sum_sub_distrib, Finset.sum_add_distrib]
        simp only [Finset.sum_const, Finset.card_fin, nsmul_eq_mul]
        rw [← Finset.mul_sum]
      _ = (∑ i : Fin N, (a i - sampleMean a) ^ 2) +
            (N : ℝ) * (c - sampleMean a) ^ 2 := by
        rw [sample_mean_centered_sum_zero hN a]
        ring
  unfold featureGradientNormSq featureGradient
  have hscaled :
      (∑ i : Fin N, ((2 * (c - a i)) / ((N * D : Nat) : ℝ)) ^ 2) =
        (4 / ((N * D : Nat) : ℝ) ^ 2) *
          (∑ i : Fin N, (c - a i) ^ 2) := by
    calc
      (∑ i : Fin N, ((2 * (c - a i)) / ((N * D : Nat) : ℝ)) ^ 2) =
          ∑ i : Fin N,
            (4 / ((N * D : Nat) : ℝ) ^ 2) * (c - a i) ^ 2 := by
        apply Finset.sum_congr rfl
        intro i _
        field_simp [hNDreal]
        ring
      _ = (4 / ((N * D : Nat) : ℝ) ^ 2) *
            (∑ i : Fin N, (c - a i) ^ 2) := by
        rw [← Finset.mul_sum]
  rw [hscaled, hsum]
  unfold populationVariance
  simp only [Nat.cast_mul]
  field_simp [hNreal, hDreal, hNDreal]

theorem constant_prediction_gradient_norm_lower_bound {N D : Nat}
    (hN : 0 < N) (hD : 0 < D) (a : Fin N → ℝ) (c : ℝ) :
    (4 * populationVariance a) / ((N : ℝ) * (D : ℝ) ^ 2) ≤
      featureGradientNormSq (D := D) a c := by
  rw [constant_prediction_gradient_norm_identity hN hD a c]
  have hfactor : 0 ≤ 4 / ((N : ℝ) * (D : ℝ) ^ 2) := by positivity
  have hsq : 0 ≤ (c - sampleMean a) ^ 2 := sq_nonneg _
  calc
    (4 * populationVariance a) / ((N : ℝ) * (D : ℝ) ^ 2) =
        (4 / ((N : ℝ) * (D : ℝ) ^ 2)) * populationVariance a := by ring
    _ ≤ (4 / ((N : ℝ) * (D : ℝ) ^ 2)) *
          (populationVariance a + (c - sampleMean a) ^ 2) :=
      mul_le_mul_of_nonneg_left (le_add_of_nonneg_right hsq) hfactor
    _ = (4 * (populationVariance a + (c - sampleMean a) ^ 2)) /
          ((N : ℝ) * (D : ℝ) ^ 2) := by ring

theorem population_variance_pos_of_nonconstant {N : Nat}
    (hN : 0 < N) (a : Fin N → ℝ)
    (hnonconstant : ¬ ∀ i j : Fin N, a i = a j) :
    0 < populationVariance a := by
  unfold populationVariance
  apply div_pos
  · apply Finset.sum_pos'
    · intro i _
      positivity
    · push Not at hnonconstant
      obtain ⟨i, j, hij⟩ := hnonconstant
      have hmean : a i - sampleMean a ≠ 0 ∨ a j - sampleMean a ≠ 0 := by
        by_cases hi : a i - sampleMean a = 0
        · right
          intro hj
          apply hij
          linarith
        · exact Or.inl hi
      rcases hmean with hi | hj
      · exact ⟨i, Finset.mem_univ i, sq_pos_of_ne_zero hi⟩
      · exact ⟨j, Finset.mem_univ j, sq_pos_of_ne_zero hj⟩
  · exact_mod_cast hN

theorem exists_nonzero_feature_gradient_of_nonconstant {N D : Nat}
    (hN : 0 < N) (hD : 0 < D)
    (a : Fin N → ℝ) (c : ℝ)
    (hnonconstant : ¬ ∀ i j : Fin N, a i = a j) :
    ∃ i : Fin N, featureGradient (D := D) a c i ≠ 0 := by
  by_contra h
  push Not at h
  have hNDreal : ((N * D : Nat) : ℝ) ≠ 0 := by
    exact_mod_cast (Nat.ne_of_gt (Nat.mul_pos hN hD))
  have hconst : ∀ i j : Fin N, a i = a j := by
    intro i j
    have hi := h i
    have hj := h j
    unfold featureGradient at hi hj
    have hi' : 2 * (c - a i) = 0 :=
      (div_eq_zero_iff).mp hi |>.resolve_right hNDreal
    have hj' : 2 * (c - a j) = 0 :=
      (div_eq_zero_iff).mp hj |>.resolve_right hNDreal
    nlinarith
  exact hnonconstant hconst

theorem constant_prediction_gradient_norm_pos_of_nonconstant {N D : Nat}
    (hN : 0 < N) (hD : 0 < D) (a : Fin N → ℝ) (c : ℝ)
    (hnonconstant : ¬ ∀ i j : Fin N, a i = a j) :
    0 < featureGradientNormSq (D := D) a c := by
  have hvar : 0 < populationVariance a :=
    population_variance_pos_of_nonconstant hN a hnonconstant
  have hbound := constant_prediction_gradient_norm_lower_bound hN hD a c
  have hNreal : (0 : ℝ) < (N : ℝ) := by exact_mod_cast hN
  have hDreal : (0 : ℝ) < (D : ℝ) := by exact_mod_cast hD
  have hpositive :
      0 < (4 * populationVariance a) / ((N : ℝ) * (D : ℝ) ^ 2) := by
    positivity
  linarith

end

end AMA10.JepaAnchorSpec
