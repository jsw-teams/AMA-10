module

public import AMA10Formal
public import Mathlib.Algebra.BigOperators.Field
public import Mathlib.Analysis.Calculus.Deriv.Basic
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Tactic.Ring

@[expose] public section

open scoped BigOperators

/-!
External mean-squared-error objective and target-gradient modes. The tensor
uses a flattened finite index for `[N,D]`; `N*D` is the exact mean denominator.
This file proves scalar head derivatives and target-gradient routing only. It
does not specify anti-collapse losses or a production call path.
-/

namespace AMA10.JepaExternalObjectiveSpec

noncomputable section

abbrev Tensor (N D : Nat) := Fin (N * D) → ℝ

def updateAt {ι : Type*} [DecidableEq ι] (values : ι → ℝ)
    (index : ι) (value : ℝ) : ι → ℝ :=
  fun j => if j = index then value else values j

def externalMSE {N D : Nat} (prediction target : Tensor N D) : ℝ :=
  (∑ i : Fin (N * D), (prediction i - target i) ^ 2) /
    ((N * D : Nat) : ℝ)

def msePredictionCoordinateGradient (N D : Nat)
    (prediction target : ℝ) : ℝ :=
  2 * (prediction - target) / ((N * D : Nat) : ℝ)

def mseTargetCoordinateGradient (N D : Nat)
    (prediction target : ℝ) : ℝ :=
  -(2 * (prediction - target) / ((N * D : Nat) : ℝ))

lemma sum_updateAt {ι : Type*} [Fintype ι] [DecidableEq ι]
    (f : ι → ℝ) (index : ι) (value : ℝ) :
    (∑ j, updateAt f index value j) =
      (∑ j, f j) - f index + value := by
  classical
  calc
    (∑ j, updateAt f index value j) =
        updateAt f index value index +
          ∑ j ∈ Finset.univ.erase index, updateAt f index value j :=
      (Finset.add_sum_erase Finset.univ (fun j => updateAt f index value j)
        (Finset.mem_univ index)).symm
    _ = value + ∑ j ∈ Finset.univ.erase index, f j := by
      rw [updateAt, ite_eq_left rfl]
      congr 1
      apply Finset.sum_congr rfl
      intro j hj
      have hne : j ≠ index := (Finset.mem_erase.mp hj).1
      simp [updateAt, hne]
    _ = (∑ j, f j) - f index + value := by
      have hold := Finset.add_sum_erase Finset.univ f (Finset.mem_univ index)
      rw [← hold]
      ring

lemma predictionSquaredErrorSum_update {N D : Nat}
    (prediction target : Tensor N D) (index : Fin (N * D)) (value : ℝ) :
    (∑ j : Fin (N * D),
      (updateAt prediction index value j - target j) ^ 2) =
      (∑ j : Fin (N * D), (prediction j - target j) ^ 2) -
        (prediction index - target index) ^ 2 +
          (value - target index) ^ 2 := by
  classical
  have hterms :
      (fun j : Fin (N * D) =>
        (updateAt prediction index value j - target j) ^ 2) =
      updateAt (fun j => (prediction j - target j) ^ 2) index
        ((value - target index) ^ 2) := by
    funext j
    by_cases hji : j = index
    · subst j
      simp [updateAt]
    · simp [updateAt, hji]
  rw [hterms, sum_updateAt]

lemma targetSquaredErrorSum_update {N D : Nat}
    (prediction target : Tensor N D) (index : Fin (N * D)) (value : ℝ) :
    (∑ j : Fin (N * D),
      (prediction j - updateAt target index value j) ^ 2) =
      (∑ j : Fin (N * D), (prediction j - target j) ^ 2) -
        (prediction index - target index) ^ 2 +
          (prediction index - value) ^ 2 := by
  classical
  have hterms :
      (fun j : Fin (N * D) =>
        (prediction j - updateAt target index value j) ^ 2) =
      updateAt (fun j => (prediction j - target j) ^ 2) index
        ((prediction index - value) ^ 2) := by
    funext j
    by_cases hji : j = index
    · subst j
      simp [updateAt]
    · simp [updateAt, hji]
  rw [hterms, sum_updateAt]

theorem externalMSE_update_prediction_eq {N D : Nat}
    (hN : 0 < N) (hD : 0 < D) (prediction target : Tensor N D)
    (index : Fin (N * D)) (value : ℝ) :
    externalMSE (updateAt prediction index value) target =
      externalMSE prediction target -
        (prediction index - target index) ^ 2 / ((N * D : Nat) : ℝ) +
        (value - target index) ^ 2 / ((N * D : Nat) : ℝ) := by
  have hden : (0 : ℝ) < ((N * D : Nat) : ℝ) := by
    exact_mod_cast Nat.mul_pos hN hD
  unfold externalMSE
  rw [predictionSquaredErrorSum_update]
  field_simp

theorem externalMSE_update_target_eq {N D : Nat}
    (hN : 0 < N) (hD : 0 < D) (prediction target : Tensor N D)
    (index : Fin (N * D)) (value : ℝ) :
    externalMSE prediction (updateAt target index value) =
      externalMSE prediction target -
        (prediction index - target index) ^ 2 / ((N * D : Nat) : ℝ) +
        (prediction index - value) ^ 2 / ((N * D : Nat) : ℝ) := by
  have hden : (0 : ℝ) < ((N * D : Nat) : ℝ) := by
    exact_mod_cast Nat.mul_pos hN hD
  unfold externalMSE
  rw [targetSquaredErrorSum_update]
  field_simp

theorem externalMSE_prediction_coordinate_hasDerivAt {N D : Nat}
    (hN : 0 < N) (hD : 0 < D) (prediction target : Tensor N D)
    (index : Fin (N * D)) (value : ℝ) :
    HasDerivAt (fun x => externalMSE (updateAt prediction index x) target)
      (msePredictionCoordinateGradient N D value (target index)) value := by
  have hden : (0 : ℝ) < ((N * D : Nat) : ℝ) := by
    exact_mod_cast Nat.mul_pos hN hD
  have hsub : HasDerivAt (fun x : ℝ => x - target index) 1 value :=
    (hasDerivAt_sub_const_iff (target index)).2 (hasDerivAt_id value)
  have hterm := (hsub.pow 2).div_const ((N * D : Nat) : ℝ)
  have hpath :
      (fun x => externalMSE (updateAt prediction index x) target) =
        (fun x => externalMSE prediction target -
          (prediction index - target index) ^ 2 / ((N * D : Nat) : ℝ) +
          (x - target index) ^ 2 / ((N * D : Nat) : ℝ)) := by
    funext x
    exact externalMSE_update_prediction_eq hN hD prediction target index x
  have hconstant : HasDerivAt
      (fun x => externalMSE prediction target -
        (prediction index - target index) ^ 2 / ((N * D : Nat) : ℝ) +
        (x - target index) ^ 2 / ((N * D : Nat) : ℝ))
      (msePredictionCoordinateGradient N D value (target index)) value := by
    convert hterm.const_add
      (externalMSE prediction target -
        (prediction index - target index) ^ 2 / ((N * D : Nat) : ℝ)) using 1
    · norm_num [msePredictionCoordinateGradient]
  exact hpath.symm ▸ hconstant

theorem externalMSE_target_coordinate_hasDerivAt {N D : Nat}
    (hN : 0 < N) (hD : 0 < D) (prediction target : Tensor N D)
    (index : Fin (N * D)) (value : ℝ) :
    HasDerivAt (fun x => externalMSE prediction (updateAt target index x))
      (mseTargetCoordinateGradient N D (prediction index) value) value := by
  have hden : (0 : ℝ) < ((N * D : Nat) : ℝ) := by
    exact_mod_cast Nat.mul_pos hN hD
  have hsub : HasDerivAt (fun x : ℝ => prediction index - x) (-1) value := by
    have hneg : HasDerivAt (fun x : ℝ => -x) (-1) value :=
      (hasDerivAt_id value).neg
    convert (hasDerivAt_const value (prediction index)).add hneg using 1
    · norm_num
  have hterm := (hsub.pow 2).div_const ((N * D : Nat) : ℝ)
  have hpath :
      (fun x => externalMSE prediction (updateAt target index x)) =
        (fun x => externalMSE prediction target -
          (prediction index - target index) ^ 2 / ((N * D : Nat) : ℝ) +
          (prediction index - x) ^ 2 / ((N * D : Nat) : ℝ)) := by
    funext x
    exact externalMSE_update_target_eq hN hD prediction target index x
  have hconstant : HasDerivAt
      (fun x => externalMSE prediction target -
        (prediction index - target index) ^ 2 / ((N * D : Nat) : ℝ) +
        (prediction index - x) ^ 2 / ((N * D : Nat) : ℝ))
      (mseTargetCoordinateGradient N D (prediction index) value) value := by
    convert hterm.const_add
      (externalMSE prediction target -
        (prediction index - target index) ^ 2 / ((N * D : Nat) : ℝ)) using 1
    · norm_num [mseTargetCoordinateGradient]; ring
  exact hpath.symm ▸ hconstant

inductive TargetGradientMode where
  | detached
  | symmetric
  deriving DecidableEq, Repr

def returnedTargetGradient (mode : TargetGradientMode)
    (d_prediction : ℝ) : ℝ :=
  match mode with
  | .detached => 0
  | .symmetric => -d_prediction

theorem detached_mode_returns_zero_target_gradient (d_prediction : ℝ) :
    returnedTargetGradient .detached d_prediction = 0 := rfl

theorem symmetric_mode_returns_negative_prediction_gradient
    (d_prediction : ℝ) :
    returnedTargetGradient .symmetric d_prediction = -d_prediction := rfl

end

end AMA10.JepaExternalObjectiveSpec
