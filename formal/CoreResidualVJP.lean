module

import AMA10Formal
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Directional VJP specification for the CORE residual block. C stores Wout as
[Width, Nodes], Wup as [Width, FFN], and Wdown as [FFN, Width]; `Mat M N`
uses the effective linear-map orientation [output, input], so Wup and Wdown
are represented after the corresponding GEMM transpose. The VJP is local:
hidden and activity are detached from the recurrent states that produced
them, while their local input cotangents are returned. BF16 storage and
OpenCL rounding are not modeled; the equations are over real-valued master
weights. RMSNorm uses the C epsilon 1e-6, generalized below to any positive
epsilon. -/

namespace AMA10.CoreResidualVJP

noncomputable section

open scoped BigOperators Topology

abbrev Vec (N : Nat) := Fin N → ℝ
abbrev Mat (M N : Nat) := Fin M → Fin N → ℝ

def inner {N : Nat} (x y : Vec N) : ℝ :=
  ∑ i : Fin N, x i * y i

def matrixInner {M N : Nat} (x y : Mat M N) : ℝ :=
  ∑ i : Fin M, ∑ j : Fin N, x i j * y i j

def matrixApply {M N : Nat} (matrix : Mat M N) (x : Vec N) : Vec M :=
  fun i => ∑ j : Fin N, matrix i j * x j

def matrixTransposeApply {M N : Nat} (matrix : Mat M N) (x : Vec M) : Vec N :=
  fun j => ∑ i : Fin M, matrix i j * x i

def matrixLinearJVP {M N : Nat} (matrix dMatrix : Mat M N)
    (input dInput : Vec N) : Vec M :=
  fun i => ∑ j : Fin N,
    (matrix i j * dInput j + dMatrix i j * input j)

def outerProduct {M N : Nat} (left : Vec M) (right : Vec N) : Mat M N :=
  fun i j => left i * right j

theorem matrix_linear_vjp_identity {M N : Nat}
    (matrix dMatrix : Mat M N) (input dInput : Vec N) (cotangent : Vec M) :
    inner cotangent (matrixLinearJVP matrix dMatrix input dInput) =
      inner (matrixTransposeApply matrix cotangent) dInput +
        matrixInner (outerProduct cotangent input) dMatrix := by
  classical
  have hmatrix :
      (∑ i : Fin M, cotangent i *
        (∑ j : Fin N, matrix i j * dInput j)) =
      (∑ j : Fin N, (∑ i : Fin M, matrix i j * cotangent i) * dInput j) := by
    calc
      (∑ i : Fin M, cotangent i *
          (∑ j : Fin N, matrix i j * dInput j)) =
        ∑ i : Fin M, ∑ j : Fin N, cotangent i * (matrix i j * dInput j) := by
          apply Finset.sum_congr rfl
          intro i hi
          rw [Finset.mul_sum]
      _ = ∑ j : Fin N, ∑ i : Fin M, (matrix i j * cotangent i) * dInput j := by
        rw [Finset.sum_comm]
        apply Finset.sum_congr rfl
        intro j hj
        apply Finset.sum_congr rfl
        intro i hi
        ring
      _ = ∑ j : Fin N, (∑ i : Fin M, matrix i j * cotangent i) * dInput j := by
        apply Finset.sum_congr rfl
        intro j hj
        rw [← Finset.sum_mul]
  have hparameter :
      (∑ i : Fin M, cotangent i *
        (∑ j : Fin N, dMatrix i j * input j)) =
      ∑ i : Fin M, ∑ j : Fin N,
        (cotangent i * input j) * dMatrix i j := by
    calc
      (∑ i : Fin M, cotangent i *
          (∑ j : Fin N, dMatrix i j * input j)) =
        ∑ i : Fin M, ∑ j : Fin N,
          cotangent i * (dMatrix i j * input j) := by
            apply Finset.sum_congr rfl
            intro i hi
            rw [Finset.mul_sum]
      _ = ∑ i : Fin M, ∑ j : Fin N,
          (cotangent i * input j) * dMatrix i j := by
            apply Finset.sum_congr rfl
            intro i hi
            apply Finset.sum_congr rfl
            intro j hj
            ring
  have hsplit :
      (∑ i : Fin M, cotangent i *
        (∑ j : Fin N,
          (matrix i j * dInput j + dMatrix i j * input j))) =
        (∑ i : Fin M, cotangent i *
          (∑ j : Fin N, matrix i j * dInput j)) +
        (∑ i : Fin M, cotangent i *
          (∑ j : Fin N, dMatrix i j * input j)) := by
    calc
      _ = ∑ i : Fin M,
          (cotangent i * (∑ j : Fin N, matrix i j * dInput j) +
            cotangent i * (∑ j : Fin N, dMatrix i j * input j)) := by
              apply Finset.sum_congr rfl
              intro i hi
              calc
                cotangent i *
                    (∑ j : Fin N,
                      (matrix i j * dInput j + dMatrix i j * input j)) =
                    ∑ j : Fin N, cotangent i *
                      (matrix i j * dInput j + dMatrix i j * input j) :=
                  Finset.mul_sum Finset.univ
                    (fun j : Fin N => matrix i j * dInput j + dMatrix i j * input j)
                    (cotangent i)
                _ = ∑ j : Fin N,
                    (cotangent i * (matrix i j * dInput j) +
                      cotangent i * (dMatrix i j * input j)) := by
                    apply Finset.sum_congr rfl
                    intro j hj
                    ring
                _ = _ := by rw [Finset.sum_add_distrib]
                _ = _ := by rw [← Finset.mul_sum, ← Finset.mul_sum]
      _ = _ := by rw [Finset.sum_add_distrib]
  calc
    inner cotangent (matrixLinearJVP matrix dMatrix input dInput) =
        (∑ i : Fin M, cotangent i *
          (∑ j : Fin N, matrix i j * dInput j)) +
        (∑ i : Fin M, cotangent i *
          (∑ j : Fin N, dMatrix i j * input j)) := by
            unfold inner matrixLinearJVP
            exact hsplit
    _ = inner (matrixTransposeApply matrix cotangent) dInput +
        matrixInner (outerProduct cotangent input) dMatrix := by
          unfold inner matrixTransposeApply matrixInner outerProduct
          rw [hmatrix, hparameter]

def tanhSlope (x : ℝ) : ℝ := 1 - (Real.tanh x) ^ 2

theorem hasDerivAt_real_tanh (x : ℝ) :
    HasDerivAt Real.tanh (tanhSlope x) x := by
  have hcosh : Real.cosh x ≠ 0 := (Real.cosh_pos x).ne'
  have hquot := (Real.hasDerivAt_sinh x).div (Real.hasDerivAt_cosh x) hcosh
  convert hquot using 1
  · funext y
    exact Real.tanh_eq_sinh_div_cosh y
  · rw [tanhSlope, Real.tanh_eq_sinh_div_cosh]
    field_simp

def geluConstant : ℝ := 0.7978845608028654
def geluCubic : ℝ := 0.044715

def geluArgument (x : ℝ) : ℝ :=
  geluConstant * (x + geluCubic * x ^ 3)

def geluApprox (x : ℝ) : ℝ :=
  (1 / 2 : ℝ) * x * (1 + Real.tanh (geluArgument x))

def geluApproxSlope (x : ℝ) : ℝ :=
  (1 / 2 : ℝ) * (1 + Real.tanh (geluArgument x)) +
    (1 / 2 : ℝ) * x * tanhSlope (geluArgument x) *
      (geluConstant * (1 + 3 * geluCubic * x ^ 2))

theorem hasDerivAt_geluApprox (x : ℝ) :
    HasDerivAt geluApprox (geluApproxSlope x) x := by
  have hcube : HasDerivAt (fun y : ℝ => y ^ 3) (3 * x ^ 2) x := by
    simpa using hasDerivAt_pow 3 x
  have hpoly := (hasDerivAt_id x).add (HasDerivAt.const_mul geluCubic hcube)
  have hargBase := HasDerivAt.const_mul geluConstant hpoly
  have harg : HasDerivAt geluArgument
      (geluConstant * (1 + geluCubic * (3 * x ^ 2))) x := by
    convert hargBase using 1
    funext y
    simp [geluArgument, Function.id_def]
  have htanh := HasDerivAt.comp_of_eq x
    (hasDerivAt_real_tanh (geluArgument x)) harg (by rfl)
  have hgateBase : HasDerivAt
      (fun y : ℝ => 1 + Real.tanh (geluArgument y))
      (tanhSlope (geluArgument x) *
        (geluConstant * (1 + geluCubic * (3 * x ^ 2)))) x := by
    simpa [Function.comp_def] using htanh.const_add 1
  have hgate : HasDerivAt (fun y : ℝ => 1 + Real.tanh (geluArgument y))
      (tanhSlope (geluArgument x) *
        (geluConstant * (1 + 3 * geluCubic * x ^ 2))) x := by
    convert hgateBase using 1
    ring
  have hproduct := (hasDerivAt_id x).mul hgate
  have hscaled := HasDerivAt.const_mul (1 / 2 : ℝ) hproduct
  convert hscaled using 1
  · funext y
    simp [geluApprox]
    ring
  · simp [geluApproxSlope]
    ring

def activationJVP {N : Nat} (activationSlope dInput : Vec N) : Vec N :=
  fun i => activationSlope i * dInput i

theorem activation_vjp_identity {N : Nat}
    (activationSlope inputDirection cotangent : Vec N) :
    inner cotangent (activationJVP activationSlope inputDirection) =
      inner (activationJVP activationSlope cotangent) inputDirection := by
  unfold inner activationJVP
  apply Finset.sum_congr rfl
  intro i hi
  ring

def residualTanhJVP {N : Nat} (alpha : ℝ)
    (_base branch dBase dBranch : Vec N) : Vec N :=
  fun i => dBase i + alpha * tanhSlope (branch i) * dBranch i

def residualBaseVJP {N : Nat} (cotangent : Vec N) : Vec N := cotangent

def residualBranchVJP {N : Nat} (alpha : ℝ) (branch cotangent : Vec N) : Vec N :=
  fun i => alpha * tanhSlope (branch i) * cotangent i

theorem residual_tanh_vjp_identity {N : Nat} (alpha : ℝ)
    (base branch dBase dBranch cotangent : Vec N) :
    inner cotangent (residualTanhJVP alpha base branch dBase dBranch) =
      inner (residualBaseVJP cotangent) dBase +
        inner (residualBranchVJP alpha branch cotangent) dBranch := by
  unfold inner residualTanhJVP residualBaseVJP residualBranchVJP
  calc
    (∑ i : Fin N,
        cotangent i * (dBase i + alpha * tanhSlope (branch i) * dBranch i)) =
      ∑ i : Fin N,
        (cotangent i * dBase i +
          (alpha * tanhSlope (branch i) * cotangent i) * dBranch i) := by
            apply Finset.sum_congr rfl
            intro i hi
            ring
    _ = (∑ i : Fin N, cotangent i * dBase i) +
        (∑ i : Fin N,
          (alpha * tanhSlope (branch i) * cotangent i) * dBranch i) := by
            rw [Finset.sum_add_distrib]

def rmsMeanSquare {N : Nat} (input : Vec N) : ℝ :=
  (∑ i : Fin N, input i ^ 2) / (N : ℝ)

def rmsScale {N : Nat} (epsilon : ℝ) (input : Vec N) : ℝ :=
  (Real.sqrt (rmsMeanSquare input + epsilon))⁻¹

def rmsNormalize {N : Nat} (epsilon : ℝ) (input : Vec N) : Vec N :=
  fun i => input i * rmsScale epsilon input

theorem rms_denominator_positive {N : Nat} (hN : 0 < N) (epsilon : ℝ)
    (hepsilon : 0 < epsilon) (input : Vec N) :
    0 < rmsMeanSquare input + epsilon := by
  unfold rmsMeanSquare
  have hsum : 0 ≤ ∑ i : Fin N, input i ^ 2 := by
    apply Finset.sum_nonneg
    intro i hi
    exact sq_nonneg _
  have hNReal : 0 < (N : ℝ) := by exact_mod_cast hN
  have hmean : 0 ≤ (∑ i : Fin N, input i ^ 2) / (N : ℝ) :=
    div_nonneg hsum hNReal.le
  linarith

theorem rms_scale_positive {N : Nat} (hN : 0 < N) (epsilon : ℝ)
    (hepsilon : 0 < epsilon) (input : Vec N) :
    0 < rmsScale epsilon input := by
  unfold rmsScale
  apply inv_pos.mpr
  exact Real.sqrt_pos.2 (rms_denominator_positive hN epsilon hepsilon input)

def rmsNormalizeJVP {N : Nat} (epsilon : ℝ) (input dInput : Vec N) : Vec N :=
  let scale := rmsScale epsilon input
  fun i => scale * dInput i -
    scale ^ 3 * input i * (inner input dInput / (N : ℝ))

def rmsNormalizeVJP {N : Nat} (epsilon : ℝ) (input cotangent : Vec N) : Vec N :=
  let scale := rmsScale epsilon input
  fun i => scale * cotangent i -
    scale ^ 3 * input i * (inner input cotangent / (N : ℝ))

theorem inner_comm {N : Nat} (x y : Vec N) : inner x y = inner y x := by
  unfold inner
  apply Finset.sum_congr rfl
  intro i hi
  ring

theorem rms_normalize_vjp_identity {N : Nat} (_hN : 0 < N)
    (epsilon : ℝ) (input dInput cotangent : Vec N) :
    inner cotangent (rmsNormalizeJVP epsilon input dInput) =
      inner (rmsNormalizeVJP epsilon input cotangent) dInput := by
  classical
  let meanInputDirection := inner input dInput / (N : ℝ)
  let meanInputCotangent := inner input cotangent / (N : ℝ)
  have hforwardA :
      (∑ i : Fin N, cotangent i * (rmsScale epsilon input * dInput i)) =
        rmsScale epsilon input * inner cotangent dInput := by
    calc
      (∑ i : Fin N, cotangent i * (rmsScale epsilon input * dInput i)) =
          ∑ i : Fin N, rmsScale epsilon input * (cotangent i * dInput i) := by
            apply Finset.sum_congr rfl
            intro i hi
            ring
      _ = rmsScale epsilon input * inner cotangent dInput := by
            unfold inner
            exact (Finset.mul_sum Finset.univ
              (fun i : Fin N => cotangent i * dInput i)
              (rmsScale epsilon input)).symm
  have hforwardB :
      (∑ i : Fin N,
        cotangent i * (rmsScale epsilon input ^ 3 * input i * meanInputDirection)) =
        rmsScale epsilon input ^ 3 * meanInputDirection * inner cotangent input := by
    calc
      (∑ i : Fin N,
        cotangent i * (rmsScale epsilon input ^ 3 * input i * meanInputDirection)) =
          ∑ i : Fin N,
            (rmsScale epsilon input ^ 3 * meanInputDirection) *
              (cotangent i * input i) := by
                apply Finset.sum_congr rfl
                intro i hi
                ring
      _ = rmsScale epsilon input ^ 3 * meanInputDirection * inner cotangent input := by
            unfold inner
            exact (Finset.mul_sum Finset.univ
              (fun i : Fin N => cotangent i * input i)
              (rmsScale epsilon input ^ 3 * meanInputDirection)).symm
  have hreverseA :
      (∑ i : Fin N,
        (rmsScale epsilon input * cotangent i) * dInput i) =
        rmsScale epsilon input * inner cotangent dInput := by
    calc
      (∑ i : Fin N,
        (rmsScale epsilon input * cotangent i) * dInput i) =
          ∑ i : Fin N,
            rmsScale epsilon input * (cotangent i * dInput i) := by
              apply Finset.sum_congr rfl
              intro i hi
              ring
      _ = rmsScale epsilon input * inner cotangent dInput := by
            unfold inner
            exact (Finset.mul_sum Finset.univ
              (fun i : Fin N => cotangent i * dInput i)
              (rmsScale epsilon input)).symm
  have hreverseB :
      (∑ i : Fin N,
        (rmsScale epsilon input ^ 3 * input i * meanInputCotangent) * dInput i) =
        rmsScale epsilon input ^ 3 * meanInputCotangent * inner input dInput := by
    calc
      (∑ i : Fin N,
        (rmsScale epsilon input ^ 3 * input i * meanInputCotangent) * dInput i) =
          ∑ i : Fin N,
            (rmsScale epsilon input ^ 3 * meanInputCotangent) *
              (input i * dInput i) := by
                apply Finset.sum_congr rfl
                intro i hi
                ring
      _ = rmsScale epsilon input ^ 3 * meanInputCotangent * inner input dInput := by
            unfold inner
            exact (Finset.mul_sum Finset.univ
              (fun i : Fin N => input i * dInput i)
              (rmsScale epsilon input ^ 3 * meanInputCotangent)).symm
  have hsumForward :
      (∑ i : Fin N,
        cotangent i *
          (rmsScale epsilon input * dInput i -
            rmsScale epsilon input ^ 3 * input i * meanInputDirection)) =
        rmsScale epsilon input * inner cotangent dInput -
          rmsScale epsilon input ^ 3 * meanInputDirection * inner cotangent input := by
    calc
      (∑ i : Fin N,
        cotangent i *
          (rmsScale epsilon input * dInput i -
            rmsScale epsilon input ^ 3 * input i * meanInputDirection)) =
        (∑ i : Fin N,
          cotangent i * (rmsScale epsilon input * dInput i)) -
        (∑ i : Fin N,
          cotangent i * (rmsScale epsilon input ^ 3 * input i * meanInputDirection)) := by
            calc
              _ = ∑ i : Fin N,
                  (cotangent i * (rmsScale epsilon input * dInput i) -
                   cotangent i * (rmsScale epsilon input ^ 3 * input i * meanInputDirection)) := by
                    apply Finset.sum_congr rfl
                    intro i hi
                    ring
              _ = _ := by rw [Finset.sum_sub_distrib]
      _ = _ := by rw [hforwardA, hforwardB]
  have hsumReverse :
      (∑ i : Fin N,
        (rmsScale epsilon input * cotangent i -
          rmsScale epsilon input ^ 3 * input i * meanInputCotangent) * dInput i) =
        rmsScale epsilon input * inner cotangent dInput -
          rmsScale epsilon input ^ 3 * meanInputCotangent * inner input dInput := by
    calc
      (∑ i : Fin N,
        (rmsScale epsilon input * cotangent i -
          rmsScale epsilon input ^ 3 * input i * meanInputCotangent) * dInput i) =
        (∑ i : Fin N,
          (rmsScale epsilon input * cotangent i) * dInput i) -
        (∑ i : Fin N,
          (rmsScale epsilon input ^ 3 * input i * meanInputCotangent) * dInput i) := by
            calc
              _ = ∑ i : Fin N,
                  ((rmsScale epsilon input * cotangent i) * dInput i -
                   (rmsScale epsilon input ^ 3 * input i * meanInputCotangent) * dInput i) := by
                    apply Finset.sum_congr rfl
                    intro i hi
                    ring
              _ = _ := by rw [Finset.sum_sub_distrib]
      _ = _ := by rw [hreverseA, hreverseB]
  have hmeans :
      meanInputDirection * inner cotangent input =
        meanInputCotangent * inner input dInput := by
    dsimp [meanInputDirection, meanInputCotangent]
    rw [inner_comm input cotangent, inner_comm input dInput]
    ring
  unfold inner rmsNormalizeJVP rmsNormalizeVJP
  rw [hsumForward, hsumReverse]
  calc
    rmsScale epsilon input * inner cotangent dInput -
        rmsScale epsilon input ^ 3 * meanInputDirection * inner cotangent input =
      rmsScale epsilon input * inner cotangent dInput -
        rmsScale epsilon input ^ 3 *
          (meanInputDirection * inner cotangent input) := by ring
    _ = rmsScale epsilon input * inner cotangent dInput -
        rmsScale epsilon input ^ 3 *
          (meanInputCotangent * inner input dInput) := by rw [hmeans]
    _ = rmsScale epsilon input * inner cotangent dInput -
        rmsScale epsilon input ^ 3 * meanInputCotangent * inner input dInput := by ring

def rmsNormalizePath {N : Nat} (epsilon : ℝ)
    (input direction : Vec N) (t : ℝ) : Vec N :=
  rmsNormalize epsilon (fun i => input i + t * direction i)

def rmsMeanSquarePath {N : Nat} (input direction : Vec N) (t : ℝ) : ℝ :=
  rmsMeanSquare (fun i => input i + t * direction i)

def rmsScalePath {N : Nat} (epsilon : ℝ)
    (input direction : Vec N) (t : ℝ) : ℝ :=
  rmsScale epsilon (fun i => input i + t * direction i)

theorem rms_mean_square_path_derivative {N : Nat} (_hN : 0 < N)
    (input direction : Vec N) :
    HasDerivAt (rmsMeanSquarePath input direction)
      (2 * inner input direction / (N : ℝ)) 0 := by
  have hentry (i : Fin N) :
      HasDerivAt (fun t : ℝ => (input i + t * direction i) ^ 2)
        (2 * input i * direction i) 0 := by
    have hline : HasDerivAt
        (fun t : ℝ => input i + t * direction i) (direction i) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (direction i)).const_add (input i)
    convert hline.pow 2 using 1
    norm_num
  have hsum := HasDerivAt.fun_sum (u := Finset.univ) (fun i hi => hentry i)
  have hsumFactor :
      (∑ i : Fin N, 2 * input i * direction i) =
        2 * inner input direction := by
    unfold inner
    calc
      (∑ i : Fin N, 2 * input i * direction i) =
          ∑ i : Fin N, 2 * (input i * direction i) := by
            apply Finset.sum_congr rfl
            intro i hi
            ring
      _ = 2 * ∑ i : Fin N, input i * direction i := by
            symm
            exact Finset.mul_sum Finset.univ
              (fun i : Fin N => input i * direction i) 2
  have hdiv := hsum.div_const (N : ℝ)
  change HasDerivAt
    (fun t : ℝ =>
      (∑ i : Fin N, (input i + t * direction i) ^ 2) / (N : ℝ))
    (2 * inner input direction / (N : ℝ)) 0
  simpa [hsumFactor] using hdiv

theorem rms_scale_path_derivative {N : Nat} (hN : 0 < N)
    (epsilon : ℝ) (hepsilon : 0 < epsilon)
    (input direction : Vec N) :
    HasDerivAt (rmsScalePath epsilon input direction)
      (-((rmsScale epsilon input) ^ 3) *
        (inner input direction / (N : ℝ))) 0 := by
  have hms := rms_mean_square_path_derivative hN input direction
  have harg := hms.add_const epsilon
  have hden := rms_denominator_positive hN epsilon hepsilon input
  have hrootPos := Real.sqrt_pos.2 hden
  have hargValue : rmsMeanSquarePath input direction 0 + epsilon =
      rmsMeanSquare input + epsilon := by
    simp [rmsMeanSquarePath, rmsMeanSquare]
  have hroot := harg.sqrt (by
    rw [hargValue]
    exact ne_of_gt hden)
  have hrootValue : Real.sqrt (rmsMeanSquarePath input direction 0 + epsilon) =
      Real.sqrt (rmsMeanSquare input + epsilon) := by
    rw [hargValue]
  have hinv := (hasDerivAt_inv hrootPos.ne').comp_of_eq 0 hroot hrootValue.symm
  have hNReal : (N : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hN)
  have hrootScale : Real.sqrt (rmsMeanSquare input + epsilon) ≠ 0 := hrootPos.ne'
  have hderivEq :
      -((Real.sqrt (rmsMeanSquare input + epsilon) ^ 2)⁻¹) *
        ((1 / (2 * Real.sqrt (rmsMeanSquare input + epsilon))) *
          (2 * inner input direction / (N : ℝ))) =
      -((Real.sqrt (rmsMeanSquare input + epsilon))⁻¹) ^ 3 *
        (inner input direction / (N : ℝ)) := by
    field_simp [hrootScale, hNReal]
  change HasDerivAt
    (fun t : ℝ =>
      (Real.sqrt (rmsMeanSquarePath input direction t + epsilon))⁻¹)
    (-((rmsScale epsilon input) ^ 3) *
      (inner input direction / (N : ℝ))) 0
  have hinv' : HasDerivAt
      (fun t : ℝ =>
        (Real.sqrt (rmsMeanSquarePath input direction t + epsilon))⁻¹)
      (-((Real.sqrt (rmsMeanSquare input + epsilon) ^ 2)⁻¹) *
        ((2 * inner input direction / (N : ℝ)) /
          (2 * Real.sqrt (rmsMeanSquarePath input direction 0 + epsilon)))) 0 := by
    convert hinv using 1
    · funext t
      rfl
  have hscalePath : HasDerivAt (rmsScalePath epsilon input direction)
      (-((rmsScale epsilon input) ^ 3) *
        (inner input direction / (N : ℝ))) 0 := by
    convert hinv' using 1
    · funext t
      rfl
    · rw [show rmsScale epsilon input =
        (Real.sqrt (rmsMeanSquare input + epsilon))⁻¹ by rfl]
      rw [hrootValue]
      field_simp [hrootScale, hNReal]
  exact hscalePath

theorem rms_normalize_path_derivative {N : Nat} (hN : 0 < N)
    (epsilon : ℝ) (hepsilon : 0 < epsilon)
    (input direction : Vec N) (coordinate : Fin N) :
    HasDerivAt (fun t : ℝ => rmsNormalizePath epsilon input direction t coordinate)
      (rmsNormalizeJVP epsilon input direction coordinate) 0 := by
  have hline : HasDerivAt
      (fun t : ℝ => input coordinate + t * direction coordinate)
      (direction coordinate) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (direction coordinate)).const_add
      (input coordinate)
  have hscale := rms_scale_path_derivative hN epsilon hepsilon input direction
  have hproduct := hline.mul hscale
  have hscaleValue : rmsScalePath epsilon input direction 0 = rmsScale epsilon input := by
    simp [rmsScalePath, rmsScale, rmsMeanSquare]
  change HasDerivAt
    (fun t : ℝ =>
      (input coordinate + t * direction coordinate) *
        rmsScalePath epsilon input direction t)
    (rmsNormalizeJVP epsilon input direction coordinate) 0
  convert hproduct using 1
  rw [hscaleValue]
  simp [rmsNormalizeJVP]
  ring

def firstResidualBranch {A W : Nat} (wout : Mat W A)
    (activity : Vec A) : Vec W := matrixApply wout activity

def firstResidual {A W : Nat} (alpha : ℝ) (wout : Mat W A)
    (hidden : Vec W) (activity : Vec A) : Vec W :=
  fun i => hidden i + alpha * Real.tanh (firstResidualBranch wout activity i)

def ffnNormalized {A W : Nat} (epsilon : ℝ) (alpha : ℝ)
    (wout : Mat W A) (hidden : Vec W) (activity : Vec A) : Vec W :=
  rmsNormalize epsilon (firstResidual alpha wout hidden activity)

def ffnPreActivation {A W F : Nat} (epsilon alpha : ℝ)
    (wout : Mat W A) (wup : Mat F W) (hidden : Vec W) (activity : Vec A) : Vec F :=
  matrixApply wup (ffnNormalized epsilon alpha wout hidden activity)

def ffnActivation {A W F : Nat} (epsilon alpha : ℝ)
    (wout : Mat W A) (wup : Mat F W) (hidden : Vec W) (activity : Vec A) : Vec F :=
  fun i => geluApprox (ffnPreActivation epsilon alpha wout wup hidden activity i)

def ffnBranch {A W F : Nat} (epsilon alpha : ℝ)
    (wout : Mat W A) (wup : Mat F W) (wdown : Mat W F)
    (hidden : Vec W) (activity : Vec A) : Vec W :=
  matrixApply wdown (ffnActivation epsilon alpha wout wup hidden activity)

def residualFFNOutput {A W F : Nat} (epsilon alpha : ℝ)
    (wout : Mat W A) (wup : Mat F W) (wdown : Mat W F)
    (hidden : Vec W) (activity : Vec A) : Vec W :=
  fun i => firstResidual alpha wout hidden activity i +
    alpha * Real.tanh (ffnBranch epsilon alpha wout wup wdown hidden activity i)

def firstResidualJVP {A W : Nat} (alpha : ℝ)
    (wout dWout : Mat W A) (activity dActivity : Vec A)
    (dHidden : Vec W) : Vec W :=
  let branch := firstResidualBranch wout activity
  let dBranch := matrixLinearJVP wout dWout activity dActivity
  fun i => dHidden i + alpha * tanhSlope (branch i) * dBranch i

def ffnNormalizedJVP {A W : Nat} (epsilon alpha : ℝ)
    (wout dWout : Mat W A) (hidden dHidden : Vec W)
    (activityNodes dActivity : Vec A) : Vec W :=
  rmsNormalizeJVP epsilon (firstResidual alpha wout hidden activityNodes)
    (firstResidualJVP alpha wout dWout activityNodes dActivity dHidden)

def ffnPreActivationJVP {A W F : Nat} (epsilon alpha : ℝ)
    (wout dWout : Mat W A) (wup dWup : Mat F W)
    (hidden dHidden : Vec W) (activityNodes dActivity : Vec A) : Vec F :=
  matrixLinearJVP wup dWup (ffnNormalized epsilon alpha wout hidden activityNodes)
    (ffnNormalizedJVP epsilon alpha wout dWout hidden dHidden activityNodes dActivity)

def ffnActivationJVP {A W F : Nat} (epsilon alpha : ℝ)
    (wout dWout : Mat W A) (wup dWup : Mat F W)
    (hidden dHidden : Vec W) (activityNodes dActivity : Vec A) : Vec F :=
  activationJVP
    (fun i => geluApproxSlope
      (ffnPreActivation epsilon alpha wout wup hidden activityNodes i))
    (ffnPreActivationJVP epsilon alpha wout dWout wup dWup hidden dHidden
      activityNodes dActivity)

def ffnBranchJVP {A W F : Nat} (epsilon alpha : ℝ)
    (wout dWout : Mat W A) (wup dWup : Mat F W) (wdown dWdown : Mat W F)
    (hidden dHidden : Vec W) (activityNodes dActivity : Vec A) : Vec W :=
  matrixLinearJVP wdown dWdown
    (ffnActivation epsilon alpha wout wup hidden activityNodes)
    (ffnActivationJVP epsilon alpha wout dWout wup dWup hidden dHidden
      activityNodes dActivity)

def residualFFNJVP {A W F : Nat} (epsilon alpha : ℝ)
    (wout dWout : Mat W A) (wup dWup : Mat F W) (wdown dWdown : Mat W F)
    (hidden dHidden : Vec W) (activityNodes dActivity : Vec A) : Vec W :=
  residualTanhJVP alpha (firstResidual alpha wout hidden activityNodes)
    (ffnBranch epsilon alpha wout wup wdown hidden activityNodes)
    (firstResidualJVP alpha wout dWout activityNodes dActivity dHidden)
    (ffnBranchJVP epsilon alpha wout dWout wup dWup wdown dWdown hidden dHidden
      activityNodes dActivity)

structure ResidualFFNVJP {A W F : Nat} where
  hiddenCotangent : Vec W
  activityCotangent : Vec A
  woutGradient : Mat W A
  wupGradient : Mat F W
  wdownGradient : Mat W F

def residualFFNVJP {A W F : Nat} (epsilon alpha : ℝ)
    (wout : Mat W A) (wup : Mat F W) (wdown : Mat W F)
    (hidden : Vec W) (activity : Vec A) (cotangent : Vec W) :
    ResidualFFNVJP (A := A) (W := W) (F := F) := by
  let first := firstResidual alpha wout hidden activity
  let normalized := rmsNormalize epsilon first
  let pre := matrixApply wup normalized
  let activated : Vec F := fun i => geluApprox (pre i)
  let branch := matrixApply wdown activated
  let branchCot := residualBranchVJP alpha branch cotangent
  let activatedCot := matrixTransposeApply wdown branchCot
  let preCot := activationJVP (fun i => geluApproxSlope (pre i)) activatedCot
  let normalizedCot := matrixTransposeApply wup preCot
  let firstCot := fun i => cotangent i +
    rmsNormalizeVJP epsilon first normalizedCot i
  let firstBranch := matrixApply wout activity
  let firstBranchCot := residualBranchVJP alpha firstBranch firstCot
  exact {
    hiddenCotangent := firstCot
    activityCotangent := matrixTransposeApply wout firstBranchCot
    woutGradient := outerProduct firstBranchCot activity
    wupGradient := outerProduct preCot normalized
    wdownGradient := outerProduct branchCot activated
  }

theorem residual_ffn_vjp_identity {A W F : Nat}
    (_hW : 0 < W) (epsilon : ℝ) (_hepsilon : 0 < epsilon) (alpha : ℝ)
    (wout dWout : Mat W A) (wup dWup : Mat F W) (wdown dWdown : Mat W F)
    (hidden dHidden : Vec W) (activity dActivity : Vec A) (cotangent : Vec W) :
    inner cotangent
        (residualFFNJVP epsilon alpha wout dWout wup dWup wdown dWdown
          hidden dHidden activity dActivity) =
      inner (residualFFNVJP epsilon alpha wout wup wdown hidden activity cotangent).hiddenCotangent
          dHidden +
        inner (residualFFNVJP epsilon alpha wout wup wdown hidden activity cotangent).activityCotangent
          dActivity +
        matrixInner (residualFFNVJP epsilon alpha wout wup wdown hidden activity cotangent).woutGradient
          dWout +
        matrixInner (residualFFNVJP epsilon alpha wout wup wdown hidden activity cotangent).wupGradient
          dWup +
        matrixInner (residualFFNVJP epsilon alpha wout wup wdown hidden activity cotangent).wdownGradient
          dWdown := by
  classical
  let first := firstResidual alpha wout hidden activity
  let normalized := rmsNormalize epsilon first
  let pre := matrixApply wup normalized
  let activated : Vec F := fun i => geluApprox (pre i)
  let branch := matrixApply wdown activated
  let dFirst := firstResidualJVP alpha wout dWout activity dActivity dHidden
  let dNormalized := rmsNormalizeJVP epsilon first dFirst
  let dPre := matrixLinearJVP wup dWup normalized dNormalized
  let dActivated := activationJVP (fun i => geluApproxSlope (pre i)) dPre
  let dBranch := matrixLinearJVP wdown dWdown activated dActivated
  let dFirstBranch := matrixLinearJVP wout dWout activity dActivity
  let branchCot := residualBranchVJP alpha branch cotangent
  let activatedCot := matrixTransposeApply wdown branchCot
  let preCot := activationJVP (fun i => geluApproxSlope (pre i)) activatedCot
  let normalizedCot := matrixTransposeApply wup preCot
  let firstCot := fun i => cotangent i + rmsNormalizeVJP epsilon first normalizedCot i
  let firstBranch := matrixApply wout activity
  let firstBranchCot := residualBranchVJP alpha firstBranch firstCot
  have hfinal := residual_tanh_vjp_identity alpha first branch dFirst dBranch cotangent
  have hdown := matrix_linear_vjp_identity wdown dWdown activated dActivated branchCot
  have hactivation := activation_vjp_identity
    (fun i => geluApproxSlope (pre i)) dPre activatedCot
  have hup := matrix_linear_vjp_identity wup dWup normalized dNormalized preCot
  have hrms := rms_normalize_vjp_identity _hW epsilon first dFirst normalizedCot
  have hfirst := residual_tanh_vjp_identity alpha hidden firstBranch dHidden dFirstBranch firstCot
  have hwout := matrix_linear_vjp_identity wout dWout activity dActivity firstBranchCot
  have hinnerFirst : inner firstCot dFirst =
      inner firstCot dHidden + inner firstBranchCot dFirstBranch := by
    change inner firstCot
      (residualTanhJVP alpha hidden firstBranch dHidden dFirstBranch) = _
    simpa [residualBaseVJP] using hfirst
  have hinnerFinal : inner cotangent
      (residualTanhJVP alpha first branch dFirst dBranch) =
      inner cotangent dFirst + inner branchCot dBranch := by
    simpa [branchCot, residualBaseVJP] using hfinal
  have hdown' : inner branchCot dBranch =
      inner activatedCot dActivated + matrixInner (outerProduct branchCot activated) dWdown := by
    simpa [branchCot] using hdown
  have hactivation' : inner activatedCot dActivated = inner preCot dPre := by
    simpa [preCot] using hactivation
  have hup' : inner preCot dPre =
      inner normalizedCot dNormalized + matrixInner (outerProduct preCot normalized) dWup := by
    simpa [normalizedCot] using hup
  have hrms' : inner normalizedCot dNormalized =
      inner (rmsNormalizeVJP epsilon first normalizedCot) dFirst := hrms
  have hfirst' : inner firstBranchCot dFirstBranch =
      inner (matrixTransposeApply wout firstBranchCot) dActivity +
        matrixInner (outerProduct firstBranchCot activity) dWout := by
    simpa [dFirstBranch] using hwout
  have hcot : inner cotangent dFirst +
      inner (rmsNormalizeVJP epsilon first normalizedCot) dFirst =
      inner firstCot dFirst := by
    unfold inner
    calc
      (∑ i : Fin W, cotangent i * dFirst i) +
          (∑ i : Fin W, rmsNormalizeVJP epsilon first normalizedCot i * dFirst i) =
          ∑ i : Fin W, (cotangent i * dFirst i +
            rmsNormalizeVJP epsilon first normalizedCot i * dFirst i) := by
              rw [Finset.sum_add_distrib]
      _ = ∑ i : Fin W,
          (cotangent i + rmsNormalizeVJP epsilon first normalizedCot i) * dFirst i := by
            apply Finset.sum_congr rfl
            intro i hi
            ring
  have hcot2 : inner cotangent dFirst + inner normalizedCot dNormalized =
      inner firstCot dFirst := by
    rw [hrms']
    exact hcot
  calc
    inner cotangent
        (residualFFNJVP epsilon alpha wout dWout wup dWup wdown dWdown
          hidden dHidden activity dActivity) =
      inner cotangent dFirst + inner branchCot dBranch := by
        change inner cotangent
          (residualTanhJVP alpha first (matrixApply wdown activated) dFirst dBranch) = _
        exact hinnerFinal
    _ = inner cotangent dFirst + inner activatedCot dActivated +
        matrixInner (outerProduct branchCot activated) dWdown := by rw [hdown']; ring
    _ = inner cotangent dFirst + inner preCot dPre +
        matrixInner (outerProduct branchCot activated) dWdown := by rw [hactivation']
    _ = inner cotangent dFirst + inner normalizedCot dNormalized +
        matrixInner (outerProduct preCot normalized) dWup +
        matrixInner (outerProduct branchCot activated) dWdown := by rw [hup']; ring
    _ = inner firstCot dFirst +
        matrixInner (outerProduct preCot normalized) dWup +
        matrixInner (outerProduct branchCot activated) dWdown := by rw [hcot2]
    _ = inner firstCot dHidden + inner firstBranchCot dFirstBranch +
        matrixInner (outerProduct preCot normalized) dWup +
        matrixInner (outerProduct branchCot activated) dWdown := by rw [hinnerFirst]
    _ = inner firstCot dHidden +
        inner (matrixTransposeApply wout firstBranchCot) dActivity +
        matrixInner (outerProduct firstBranchCot activity) dWout +
        matrixInner (outerProduct preCot normalized) dWup +
        matrixInner (outerProduct branchCot activated) dWdown := by rw [hfirst']; ring
    _ = _ := by
      simp [residualFFNVJP]
      ring

end

end AMA10.CoreResidualVJP
