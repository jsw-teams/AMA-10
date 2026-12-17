module

import AMA10Formal
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Exact directional derivative for the unscaled CORE RMS input projection.
The vector is normalized by its own RMS with a positive epsilon under the
radical. There is no learned coordinate scale (gamma) in this definition.
All arithmetic is over reals; implementation rounding is outside this spec.
-/

namespace AMA10.CoreInputProjectionVJP

noncomputable section

open scoped BigOperators Topology

abbrev Vec (n : Nat) := Fin n → ℝ
abbrev Matrix (m n : Nat) := Fin m → Fin n → ℝ

def meanScale (n : Nat) : ℝ := (1 : ℝ) / (n : ℝ)

def meanSquare {n : Nat} (x : Vec n) : ℝ :=
  meanScale n * ∑ j : Fin n, x j ^ 2

def meanCross {n : Nat} (x v : Vec n) : ℝ :=
  meanScale n * ∑ j : Fin n, x j * v j

def affinePath {n : Nat} (x v : Vec n) (t : ℝ) : Vec n :=
  fun j => x j + t * v j

def rmsScale {n : Nat} (epsilon : ℝ) (x : Vec n) : ℝ :=
  1 / Real.sqrt (meanSquare x + epsilon)

def rmsOutput {n : Nat} (epsilon : ℝ) (x : Vec n) : Vec n :=
  fun j => x j / Real.sqrt (meanSquare x + epsilon)

def rmsOutputPath {n : Nat} (epsilon : ℝ) (x v : Vec n)
    (coordinate : Fin n) (t : ℝ) : ℝ :=
  affinePath x v t coordinate /
    Real.sqrt (meanSquare (affinePath x v t) + epsilon)

def rmsOutputDirectionalDerivative {n : Nat} (epsilon : ℝ)
    (x v : Vec n) (coordinate : Fin n) : ℝ :=
  rmsScale epsilon x * v coordinate -
    x coordinate * (rmsScale epsilon x) ^ 3 * meanCross x v

def linearProjectionPath {m n : Nat} (epsilon : ℝ)
    (weights dWeights : Matrix m n) (x dx : Vec n)
    (output : Fin m) (t : ℝ) : ℝ :=
  ∑ j : Fin n,
    (weights output j + t * dWeights output j) *
      rmsOutputPath epsilon x dx j t

def linearProjectionDirectionalDerivative {m n : Nat} (epsilon : ℝ)
    (weights dWeights : Matrix m n) (x dx : Vec n)
    (output : Fin m) : ℝ :=
  (∑ j : Fin n, dWeights output j * rmsOutput epsilon x j) +
    ∑ j : Fin n, weights output j *
      rmsOutputDirectionalDerivative epsilon x dx j

def rmsOutputCotangent {n : Nat} (epsilon : ℝ) (x cotangent : Vec n)
    (coordinate : Fin n) : ℝ :=
  rmsScale epsilon x * cotangent coordinate -
    x coordinate * (rmsScale epsilon x) ^ 3 * meanCross x cotangent

def projectionOutputCotangent {m n : Nat} (weights : Matrix m n)
    (cotangent : Vec m) (coordinate : Fin n) : ℝ :=
  ∑ i : Fin m, weights i coordinate * cotangent i

def projectionWeightCotangent {m n : Nat} (epsilon : ℝ)
    (x : Vec n) (cotangent : Vec m) (output : Fin m)
    (coordinate : Fin n) : ℝ :=
  cotangent output * rmsOutput epsilon x coordinate

theorem hasDerivAt_affinePathCoordinate {n : Nat}
    (x v : Vec n) (coordinate : Fin n) :
    HasDerivAt (fun t : ℝ => affinePath x v t coordinate)
      (v coordinate) 0 := by
  have h := (hasDerivAt_id (0 : ℝ)).mul_const (v coordinate)
  simpa [affinePath, mul_comm] using h.const_add (x coordinate)

theorem meanSquare_nonnegative {n : Nat} (hn : 0 < n) (x : Vec n) :
    0 ≤ meanSquare x := by
  have hnreal : 0 < (n : ℝ) := by exact_mod_cast hn
  have hscale : 0 < meanScale n := by
    unfold meanScale
    exact one_div_pos.mpr hnreal
  unfold meanSquare
  apply mul_nonneg (le_of_lt hscale)
  apply Finset.sum_nonneg
  intro j hj
  exact sq_nonneg (x j)

theorem hasDerivAt_meanSquarePath {n : Nat} (x v : Vec n) :
    HasDerivAt (fun t : ℝ => meanSquare (affinePath x v t))
      (2 * meanCross x v) 0 := by
  have hsum := HasDerivAt.sum (fun j (_ : j ∈ Finset.univ) => by
    have hcoord := hasDerivAt_affinePathCoordinate x v j
    have hsquare := hcoord.pow 2
    simpa [affinePath] using hsquare)
  have hsumDerivative :
      (∑ j : Fin n, 2 * x j * v j) =
        2 * (∑ j : Fin n, x j * v j) := by
    calc
      (∑ j : Fin n, 2 * x j * v j) =
          ∑ j : Fin n, 2 * (x j * v j) := by
            apply Finset.sum_congr rfl
            intro j hj
            ring
      _ = 2 * (∑ j : Fin n, x j * v j) := by
            rw [← Finset.mul_sum]
  have hscaled := HasDerivAt.const_mul (meanScale n) hsum
  convert hscaled using 1
  · ext t
    simp [meanSquare, affinePath, meanScale]
  · rw [hsumDerivative]
    simp [meanCross]
    ring

theorem hasDerivAt_rmsOutputPath {n : Nat} (hn : 0 < n)
    (epsilon : ℝ) (hepsilon : 0 < epsilon) (x v : Vec n)
    (coordinate : Fin n) :
    HasDerivAt (rmsOutputPath epsilon x v coordinate)
      (rmsOutputDirectionalDerivative epsilon x v coordinate) 0 := by
  let root : ℝ := Real.sqrt (meanSquare x + epsilon)
  have hmeanNonneg : 0 ≤ meanSquare x := meanSquare_nonnegative hn x
  have hargPos : 0 < meanSquare x + epsilon := by linarith
  have hrootPos : 0 < root := by
    dsimp [root]
    exact Real.sqrt_pos.2 hargPos
  have hrootNe : root ≠ 0 := hrootPos.ne'
  have hpath : affinePath x v 0 = x := by
    funext j
    simp [affinePath]
  have hargPathPos :
      0 < meanSquare (affinePath x v 0) + epsilon := by
    simpa [hpath] using hargPos
  have havg := hasDerivAt_meanSquarePath x v
  have harg := havg.add_const epsilon
  have hrootPath := harg.sqrt (ne_of_gt hargPathPos)
  have hrootDerivative :
      HasDerivAt
        (fun t : ℝ => Real.sqrt
          (meanSquare (affinePath x v t) + epsilon))
        (meanCross x v / root) 0 := by
    convert hrootPath using 1
    simp [root, hpath, meanCross]
    field_simp [hrootNe]
  have hrootPathNe :
      Real.sqrt (meanSquare (affinePath x v 0) + epsilon) ≠ 0 := by
    simpa [root, hpath] using hrootNe
  have hcoordinate := hasDerivAt_affinePathCoordinate x v coordinate
  have hquotient := hcoordinate.div hrootDerivative hrootPathNe
  have hresult : HasDerivAt (rmsOutputPath epsilon x v coordinate)
      (rmsOutputDirectionalDerivative epsilon x v coordinate) 0 := by
    convert hquotient using 1
    · rfl
    · simp [rmsOutputDirectionalDerivative, rmsScale, root, hpath]
      field_simp [hrootNe]
  exact hresult

theorem hasDerivAt_linearProjectionPath {m n : Nat} (hn : 0 < n)
    (epsilon : ℝ) (hepsilon : 0 < epsilon)
    (weights dWeights : Matrix m n) (x dx : Vec n)
    (output : Fin m) :
    HasDerivAt (linearProjectionPath epsilon weights dWeights x dx output)
      (linearProjectionDirectionalDerivative epsilon weights dWeights x dx output)
      0 := by
  have hterms : ∀ j : Fin n,
      HasDerivAt
        (fun t : ℝ =>
          (weights output j + t * dWeights output j) *
            rmsOutputPath epsilon x dx j t)
        (dWeights output j * rmsOutput epsilon x j +
          weights output j *
            rmsOutputDirectionalDerivative epsilon x dx j) 0 := by
    intro j
    have hweight : HasDerivAt
        (fun t : ℝ => weights output j + t * dWeights output j)
        (dWeights output j) 0 := by
      have h := (hasDerivAt_id (0 : ℝ)).mul_const (dWeights output j)
      simpa [mul_comm] using h.const_add (weights output j)
    have hnorm := hasDerivAt_rmsOutputPath hn epsilon hepsilon x dx j
    have hproduct := hweight.mul hnorm
    have hpath : affinePath x dx 0 = x := by
      funext k
      simp [affinePath]
    have hbase : rmsOutput epsilon x j =
        rmsOutputPath epsilon x dx j 0 := by
      simp [rmsOutput, rmsOutputPath, hpath]
    convert hproduct using 1
    rw [hbase]
    simp
  have hsum := HasDerivAt.sum (fun j (_ : j ∈ Finset.univ) => hterms j)
  convert hsum using 1
  · ext t
    simp [linearProjectionPath]
  · simp [linearProjectionDirectionalDerivative, Finset.sum_add_distrib]

theorem rmsOutput_vjp_pairing {n : Nat}
    (epsilon : ℝ) (x dx cotangent : Vec n) :
    (∑ j : Fin n,
      cotangent j * rmsOutputDirectionalDerivative epsilon x dx j) =
      (∑ j : Fin n, rmsOutputCotangent epsilon x cotangent j * dx j) := by
  have hleftScale :
      (∑ j : Fin n, cotangent j * (rmsScale epsilon x * dx j)) =
        rmsScale epsilon x * (∑ j : Fin n, cotangent j * dx j) := by
    calc
      (∑ j : Fin n, cotangent j * (rmsScale epsilon x * dx j)) =
          ∑ j : Fin n, rmsScale epsilon x * (cotangent j * dx j) := by
            apply Finset.sum_congr rfl
            intro j hj
            ring
      _ = rmsScale epsilon x * (∑ j : Fin n, cotangent j * dx j) := by
            rw [Finset.mul_sum]
  have hleftScaleCorrection :
      (∑ j : Fin n,
        cotangent j *
          (x j * (rmsScale epsilon x) ^ 3 * meanCross x dx)) =
        (rmsScale epsilon x ^ 3 * meanCross x dx) *
          (∑ j : Fin n, cotangent j * x j) := by
    calc
      (∑ j : Fin n,
        cotangent j *
          (x j * (rmsScale epsilon x) ^ 3 * meanCross x dx)) =
          ∑ j : Fin n,
            (rmsScale epsilon x ^ 3 * meanCross x dx) *
              (cotangent j * x j) := by
                apply Finset.sum_congr rfl
                intro j hj
                ring
      _ = (rmsScale epsilon x ^ 3 * meanCross x dx) *
          (∑ j : Fin n, cotangent j * x j) := by
            rw [Finset.mul_sum]
  have hrightScale :
      (∑ j : Fin n, (rmsScale epsilon x * cotangent j) * dx j) =
        rmsScale epsilon x * (∑ j : Fin n, cotangent j * dx j) := by
    calc
      (∑ j : Fin n, (rmsScale epsilon x * cotangent j) * dx j) =
          ∑ j : Fin n, rmsScale epsilon x * (cotangent j * dx j) := by
            apply Finset.sum_congr rfl
            intro j hj
            ring
      _ = rmsScale epsilon x * (∑ j : Fin n, cotangent j * dx j) := by
            rw [Finset.mul_sum]
  have hrightScaleCorrection :
      (∑ j : Fin n,
        (x j * (rmsScale epsilon x) ^ 3 * meanCross x cotangent) * dx j) =
        (rmsScale epsilon x ^ 3 * meanCross x cotangent) *
          (∑ j : Fin n, x j * dx j) := by
    calc
      (∑ j : Fin n,
        (x j * (rmsScale epsilon x) ^ 3 * meanCross x cotangent) * dx j) =
          ∑ j : Fin n,
            (rmsScale epsilon x ^ 3 * meanCross x cotangent) *
              (x j * dx j) := by
                apply Finset.sum_congr rfl
                intro j hj
                ring
      _ = (rmsScale epsilon x ^ 3 * meanCross x cotangent) *
          (∑ j : Fin n, x j * dx j) := by
            rw [Finset.mul_sum]
  have hcross :
      (∑ j : Fin n, cotangent j * x j) =
        (∑ j : Fin n, x j * cotangent j) := by
    apply Finset.sum_congr rfl
    intro j hj
    ring
  have hsplitLeft :
      (∑ j : Fin n,
        cotangent j *
          (rmsScale epsilon x * dx j -
            x j * (rmsScale epsilon x) ^ 3 * meanCross x dx)) =
        (∑ j : Fin n, cotangent j * (rmsScale epsilon x * dx j)) -
          (∑ j : Fin n,
            cotangent j *
              (x j * (rmsScale epsilon x) ^ 3 * meanCross x dx)) := by
    calc
      _ = ∑ j : Fin n,
          (cotangent j * (rmsScale epsilon x * dx j) -
            cotangent j *
              (x j * (rmsScale epsilon x) ^ 3 * meanCross x dx)) := by
            apply Finset.sum_congr rfl
            intro j hj
            ring
      _ = _ := by rw [Finset.sum_sub_distrib]
  have hsplitRight :
      (∑ j : Fin n,
        (rmsScale epsilon x * cotangent j -
          x j * (rmsScale epsilon x) ^ 3 * meanCross x cotangent) * dx j) =
        (∑ j : Fin n, (rmsScale epsilon x * cotangent j) * dx j) -
          (∑ j : Fin n,
            (x j * (rmsScale epsilon x) ^ 3 * meanCross x cotangent) * dx j) := by
    calc
      _ = ∑ j : Fin n,
          ((rmsScale epsilon x * cotangent j) * dx j -
            (x j * (rmsScale epsilon x) ^ 3 * meanCross x cotangent) * dx j) := by
            apply Finset.sum_congr rfl
            intro j hj
            ring
      _ = _ := by rw [Finset.sum_sub_distrib]
  unfold rmsOutputDirectionalDerivative rmsOutputCotangent
  rw [hsplitLeft, hsplitRight,
    hleftScale, hleftScaleCorrection, hrightScale,
    hrightScaleCorrection, hcross]
  unfold meanCross
  ring

/-! The pairing theorem names the two cotangents explicitly: the weight
cotangent is `cotangent i * rmsOutput x j`; the cotangent entering RMSNorm is
`weightsᵀ * cotangent`, and `rmsOutputCotangent` is its exact transpose map. -/
theorem linearProjection_vjp_pairing {m n : Nat}
    (epsilon : ℝ)
    (weights dWeights : Matrix m n) (x dx : Vec n)
    (cotangent : Vec m) :
    (∑ i : Fin m,
      cotangent i *
        linearProjectionDirectionalDerivative epsilon weights dWeights x dx i) =
      (∑ i : Fin m, ∑ j : Fin n,
        projectionWeightCotangent epsilon x cotangent i j * dWeights i j) +
      (∑ j : Fin n,
        rmsOutputCotangent epsilon x
          (projectionOutputCotangent weights cotangent) j * dx j) := by
  let projectedCotangent : Vec n :=
    projectionOutputCotangent weights cotangent
  have hparameter :
      (∑ i : Fin m, cotangent i *
        (∑ j : Fin n, dWeights i j * rmsOutput epsilon x j)) =
      (∑ i : Fin m, ∑ j : Fin n,
        (cotangent i * rmsOutput epsilon x j) * dWeights i j) := by
    calc
      (∑ i : Fin m, cotangent i *
        (∑ j : Fin n, dWeights i j * rmsOutput epsilon x j)) =
        ∑ i : Fin m, ∑ j : Fin n,
          cotangent i * (dWeights i j * rmsOutput epsilon x j) := by
            apply Finset.sum_congr rfl
            intro i hi
            rw [Finset.mul_sum]
      _ = ∑ i : Fin m, ∑ j : Fin n,
          (cotangent i * rmsOutput epsilon x j) * dWeights i j := by
            apply Finset.sum_congr rfl
            intro i hi
            apply Finset.sum_congr rfl
            intro j hj
            ring
  have hinput :
      (∑ i : Fin m, cotangent i *
        (∑ j : Fin n, weights i j *
          rmsOutputDirectionalDerivative epsilon x dx j)) =
      (∑ j : Fin n,
        (∑ i : Fin m, weights i j * cotangent i) *
          rmsOutputDirectionalDerivative epsilon x dx j) := by
    calc
      (∑ i : Fin m, cotangent i *
        (∑ j : Fin n, weights i j *
          rmsOutputDirectionalDerivative epsilon x dx j)) =
        ∑ i : Fin m, ∑ j : Fin n,
          cotangent i * (weights i j *
            rmsOutputDirectionalDerivative epsilon x dx j) := by
            apply Finset.sum_congr rfl
            intro i hi
            rw [Finset.mul_sum]
      _ = ∑ j : Fin n, ∑ i : Fin m,
          (weights i j * cotangent i) *
            rmsOutputDirectionalDerivative epsilon x dx j := by
            rw [Finset.sum_comm]
            apply Finset.sum_congr rfl
            intro j hj
            apply Finset.sum_congr rfl
            intro i hi
            ring
      _ = ∑ j : Fin n,
          (∑ i : Fin m, weights i j * cotangent i) *
            rmsOutputDirectionalDerivative epsilon x dx j := by
            apply Finset.sum_congr rfl
            intro j hj
            rw [← Finset.sum_mul]
  have hsplit :
      (∑ i : Fin m, cotangent i *
        ((∑ j : Fin n, dWeights i j * rmsOutput epsilon x j) +
          ∑ j : Fin n, weights i j *
            rmsOutputDirectionalDerivative epsilon x dx j)) =
      (∑ i : Fin m, cotangent i *
        (∑ j : Fin n, dWeights i j * rmsOutput epsilon x j)) +
      (∑ i : Fin m, cotangent i *
        (∑ j : Fin n, weights i j *
          rmsOutputDirectionalDerivative epsilon x dx j)) := by
    calc
      _ = ∑ i : Fin m,
          (cotangent i * (∑ j : Fin n, dWeights i j * rmsOutput epsilon x j) +
            cotangent i * (∑ j : Fin n, weights i j *
              rmsOutputDirectionalDerivative epsilon x dx j)) := by
            apply Finset.sum_congr rfl
            intro i hi
            ring
      _ = _ := by rw [Finset.sum_add_distrib]
  calc
    (∑ i : Fin m,
      cotangent i *
        linearProjectionDirectionalDerivative epsilon weights dWeights x dx i) =
        (∑ i : Fin m, cotangent i *
          (∑ j : Fin n, dWeights i j * rmsOutput epsilon x j)) +
        (∑ i : Fin m, cotangent i *
          (∑ j : Fin n, weights i j *
            rmsOutputDirectionalDerivative epsilon x dx j)) := by
              exact hsplit
    _ = (∑ i : Fin m, ∑ j : Fin n,
          (cotangent i * rmsOutput epsilon x j) * dWeights i j) +
        (∑ j : Fin n, projectedCotangent j *
          rmsOutputDirectionalDerivative epsilon x dx j) := by
            rw [hparameter, hinput]
            simp [projectedCotangent, projectionOutputCotangent]
    _ = (∑ i : Fin m, ∑ j : Fin n,
          projectionWeightCotangent epsilon x cotangent i j * dWeights i j) +
        (∑ j : Fin n,
          rmsOutputCotangent epsilon x projectedCotangent j * dx j) := by
            rw [rmsOutput_vjp_pairing]
            simp [projectionWeightCotangent, projectedCotangent]

end

end AMA10.CoreInputProjectionVJP
