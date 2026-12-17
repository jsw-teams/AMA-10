module

import AMA10Formal
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Mathematical contract for the CORE in-batch relational objective. For each
prediction row, candidate targets define logits by epsilon-regularized cosine
similarity divided by a positive temperature. The row loss is log-sum-exp
cross-entropy against the matching target index. All statements use real
vectors and exact arithmetic; floating-point/OpenCL rounding is outside this
specification.
-/

namespace AMA10.CoreRelationalObjective

noncomputable section

open scoped BigOperators Topology

abbrev Vec (D : Nat) := Fin D → ℝ
abbrev TargetRows (R D : Nat) := Fin R → Vec D

def dot {D : Nat} (x y : Vec D) : ℝ :=
  ∑ d : Fin D, x d * y d

def normSquare {D : Nat} (x : Vec D) : ℝ :=
  ∑ d : Fin D, x d ^ 2

def affinePath {D : Nat} (x dx : Vec D) (t : ℝ) : Vec D :=
  fun d => x d + t * dx d

def regularizedNorm {D : Nat} (epsilon : ℝ) (x : Vec D) : ℝ :=
  Real.sqrt (normSquare x + epsilon)

def cosineSimilarity {D : Nat} (epsilon : ℝ) (x y : Vec D) : ℝ :=
  dot x y / (regularizedNorm epsilon x * regularizedNorm epsilon y)

def cosinePath {D : Nat} (epsilon : ℝ) (x dx y : Vec D) (t : ℝ) : ℝ :=
  cosineSimilarity epsilon (affinePath x dx t) y

def cosineDirectionalDerivative {D : Nat} (epsilon : ℝ)
    (x dx y : Vec D) : ℝ :=
  dot dx y /
      (regularizedNorm epsilon x * regularizedNorm epsilon y) -
    cosineSimilarity epsilon x y * dot x dx /
      (regularizedNorm epsilon x ^ 2)

theorem hasDerivAt_affinePathCoordinate {D : Nat}
    (x dx : Vec D) (coordinate : Fin D) :
    HasDerivAt (fun t : ℝ => affinePath x dx t coordinate)
      (dx coordinate) 0 := by
  have h := (hasDerivAt_id (0 : ℝ)).mul_const (dx coordinate)
  simpa [affinePath, mul_comm] using h.const_add (x coordinate)

theorem normSquare_nonnegative {D : Nat} (x : Vec D) :
    0 ≤ normSquare x := by
  unfold normSquare
  apply Finset.sum_nonneg
  intro d hd
  exact sq_nonneg (x d)

theorem regularizedNorm_pos {D : Nat} (epsilon : ℝ) (hepsilon : 0 < epsilon)
    (x : Vec D) : 0 < regularizedNorm epsilon x := by
  unfold regularizedNorm
  apply Real.sqrt_pos.2
  unfold normSquare
  have hsum : 0 ≤ ∑ d : Fin D, x d ^ 2 := by
    apply Finset.sum_nonneg
    intro d hd
    exact sq_nonneg (x d)
  linarith

theorem hasDerivAt_dotPath {D : Nat} (x dx y : Vec D) :
    HasDerivAt (fun t : ℝ => dot (affinePath x dx t) y)
      (dot dx y) 0 := by
  have hsum := HasDerivAt.sum (fun d (_ : d ∈ Finset.univ) =>
    (hasDerivAt_affinePathCoordinate x dx d).mul_const (y d))
  convert hsum using 1
  · ext t
    simp [dot]
  · simp [dot]

theorem hasDerivAt_normSquarePath {D : Nat} (x dx : Vec D) :
    HasDerivAt (fun t : ℝ => normSquare (affinePath x dx t))
      (2 * dot x dx) 0 := by
  have hsum := HasDerivAt.sum (fun d (_ : d ∈ Finset.univ) => by
    have h := hasDerivAt_affinePathCoordinate x dx d
    have hsq := h.pow 2
    simpa using hsq)
  convert hsum using 1
  · ext t
    simp [normSquare]
  · rw [dot, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro d hd
    simp [affinePath]
    ring

theorem hasDerivAt_cosinePath {D : Nat} (epsilon : ℝ)
    (hepsilon : 0 < epsilon) (x dx y : Vec D) :
    HasDerivAt (cosinePath epsilon x dx y)
      (cosineDirectionalDerivative epsilon x dx y) 0 := by
  let nx : ℝ := regularizedNorm epsilon x
  let ny : ℝ := regularizedNorm epsilon y
  have hnx : 0 < nx := regularizedNorm_pos epsilon hepsilon x
  have hny : 0 < ny := regularizedNorm_pos epsilon hepsilon y
  have hrad := (hasDerivAt_normSquarePath x dx).add_const epsilon
  have hradPos : 0 < normSquare x + epsilon := by
    unfold normSquare
    have hsum : 0 ≤ ∑ d : Fin D, x d ^ 2 := by
      apply Finset.sum_nonneg
      intro d hd
      exact sq_nonneg (x d)
    linarith
  have hpath : affinePath x dx 0 = x := by
    funext d
    simp [affinePath]
  have hradPos0 : 0 < normSquare (affinePath x dx 0) + epsilon := by
    simpa [hpath] using hradPos
  have hroot := hrad.sqrt (ne_of_gt hradPos0)
  have hroot' : HasDerivAt
      (fun t : ℝ => regularizedNorm epsilon (affinePath x dx t))
      (dot x dx / nx) 0 := by
    convert hroot using 1
    · ext t
      rfl
    · simp [nx, regularizedNorm, hpath]
      field_simp
  have hden : HasDerivAt
      (fun t : ℝ =>
        regularizedNorm epsilon (affinePath x dx t) * ny)
      (dot x dx / nx * ny) 0 := by
    simpa using hroot'.mul_const ny
  have hdot := hasDerivAt_dotPath x dx y
  have hpathNorm : regularizedNorm epsilon (affinePath x dx 0) = nx := by
    simp [nx, hpath]
  have hcos := hdot.div hden
    (mul_ne_zero (by simpa [hpathNorm] using hnx.ne') hny.ne')
  convert hcos using 1
  · ext t
    simp [cosinePath, cosineSimilarity, ny]
  · simp [cosineDirectionalDerivative, cosineSimilarity, nx, ny, hpath]
    field_simp [hnx.ne', hny.ne']

def cosineLogit (epsilon temperature : ℝ) (prediction : Vec D)
    (target : Vec D) : ℝ :=
  cosineSimilarity epsilon prediction target / temperature

def rowLogits (R D : Nat) (epsilon temperature : ℝ)
    (prediction : Vec D) (targets : TargetRows R D) : Fin R → ℝ :=
  fun j => cosineLogit epsilon temperature prediction (targets j)

def softmaxWeight {R : Nat} (logits : Fin R → ℝ) (j : Fin R) : ℝ :=
  Real.exp (logits j) / ∑ k : Fin R, Real.exp (logits k)

def rowCrossEntropy {R : Nat} (logits : Fin R → ℝ) (positive : Fin R) : ℝ :=
  Real.log (∑ j : Fin R, Real.exp (logits j)) - logits positive

def rowCrossEntropyPath {R D : Nat} (epsilon temperature : ℝ)
    (prediction direction : Vec D) (targets : TargetRows R D)
    (positive : Fin R) (t : ℝ) : ℝ :=
  rowCrossEntropy (rowLogits R D epsilon temperature
    (affinePath prediction direction t) targets) positive

def rowRelationalDirectionalDerivative {R D : Nat} (epsilon temperature : ℝ)
    (prediction direction : Vec D) (targets : TargetRows R D)
    (positive : Fin R) : ℝ :=
  ∑ j : Fin R,
    (softmaxWeight (rowLogits R D epsilon temperature prediction targets) j -
      if j = positive then 1 else 0) *
      (cosineDirectionalDerivative epsilon prediction direction (targets j) /
        temperature)

theorem hasDerivAt_exp_path {R : Nat} (z : Fin R → ℝ → ℝ)
    (dz : Fin R → ℝ) (hz : ∀ j, HasDerivAt (z j) (dz j) 0)
    (j : Fin R) :
    HasDerivAt (fun t : ℝ => Real.exp (z j t))
      (Real.exp (z j 0) * dz j) 0 := by
  have h := (Real.hasDerivAt_exp (z j 0)).comp_of_eq 0 (hz j) (by simp)
  simpa [Function.comp_def] using h

theorem hasDerivAt_logSumExpCrossEntropy {R : Nat}
    (hR : 0 < R) (z : Fin R → ℝ → ℝ) (dz : Fin R → ℝ)
    (hz : ∀ j, HasDerivAt (z j) (dz j) 0) (positive : Fin R) :
    HasDerivAt
      (fun t : ℝ => rowCrossEntropy (fun j => z j t) positive)
      ((∑ j : Fin R, softmaxWeight (fun j => z j 0) j * dz j) -
        dz positive) 0 := by
  let denominator : ℝ := ∑ j : Fin R, Real.exp (z j 0)
  have hexp : ∀ j : Fin R,
      HasDerivAt (fun t : ℝ => Real.exp (z j t))
        (Real.exp (z j 0) * dz j) 0 := by
    intro j
    exact hasDerivAt_exp_path z dz hz j
  have hden := HasDerivAt.sum (fun j (_ : j ∈ Finset.univ) => hexp j)
  have hdenPos : 0 < denominator := by
    dsimp [denominator]
    apply Finset.sum_pos
    · intro j hj
      exact Real.exp_pos (z j 0)
    · exact ⟨⟨0, hR⟩, Finset.mem_univ _⟩
  have hdenNe : (∑ j : Fin R, (fun t : ℝ => Real.exp (z j t))) 0 ≠ 0 := by
    have h := hdenPos.ne'
    simpa [denominator] using h
  have hlog := hden.log hdenNe
  have hweighted :
      (∑ j : Fin R, softmaxWeight (fun j => z j 0) j * dz j) =
        (∑ j : Fin R, Real.exp (z j 0) * dz j) / denominator := by
    calc
      (∑ j : Fin R, softmaxWeight (fun j => z j 0) j * dz j) =
          ∑ j : Fin R, (Real.exp (z j 0) * dz j) / denominator := by
            apply Finset.sum_congr rfl
            intro j hj
            simp [softmaxWeight, denominator]
            field_simp [hdenPos.ne']
      _ = (∑ j : Fin R, Real.exp (z j 0) * dz j) / denominator := by
            calc
              (∑ j : Fin R, (Real.exp (z j 0) * dz j) / denominator) =
                  ∑ j : Fin R, (Real.exp (z j 0) * dz j) * denominator⁻¹ := by
                    apply Finset.sum_congr rfl
                    intro j hj
                    rw [div_eq_mul_inv]
              _ = (∑ j : Fin R, Real.exp (z j 0) * dz j) * denominator⁻¹ := by
                    rw [← Finset.sum_mul]
              _ = (∑ j : Fin R, Real.exp (z j 0) * dz j) / denominator := by
                    rw [div_eq_mul_inv]
  have hden0 : (∑ j : Fin R, (fun t : ℝ => Real.exp (z j t))) 0 =
      denominator := by
    simp [denominator]
  have hresult : HasDerivAt
      (fun t : ℝ =>
        Real.log (∑ j : Fin R, Real.exp (z j t)) - z positive t)
      ((∑ j : Fin R, softmaxWeight (fun j => z j 0) j * dz j) -
        dz positive) 0 := by
    convert hlog.sub (hz positive) using 1
    · ext t
      simp
    · rw [hden0, ← hweighted]
  change HasDerivAt
    (fun t : ℝ => rowCrossEntropy (fun j => z j t) positive)
    ((∑ j : Fin R, softmaxWeight (fun j => z j 0) j * dz j) -
      dz positive) 0
  exact hresult

theorem sum_softmax_minus_positive_indicator {R : Nat}
    (weights directions : Fin R → ℝ) (positive : Fin R) :
    (∑ j : Fin R,
      (weights j - if j = positive then 1 else 0) * directions j) =
      (∑ j : Fin R, weights j * directions j) - directions positive := by
  have hpointwise : ∀ j : Fin R,
      (weights j - (if j = positive then 1 else 0)) * directions j =
        weights j * directions j -
          (if j = positive then 1 else 0) * directions j := by
    intro j
    ring
  rw [Finset.sum_congr rfl (by
    intro j hj
    exact hpointwise j), Finset.sum_sub_distrib]
  have hdelta :
      (∑ j : Fin R, (if j = positive then 1 else 0) * directions j) =
        directions positive := by
    simp
  rw [hdelta]

theorem hasDerivAt_rowCrossEntropyPath {R D : Nat}
    (hR : 0 < R) (epsilon temperature : ℝ)
    (hepsilon : 0 < epsilon) (_htemperature : 0 < temperature)
    (prediction direction : Vec D) (targets : TargetRows R D)
    (positive : Fin R) :
    HasDerivAt
      (rowCrossEntropyPath (R := R) (D := D) epsilon temperature prediction direction
        targets positive)
      (rowRelationalDirectionalDerivative (R := R) (D := D) epsilon temperature
        prediction direction targets positive) 0 := by
  let z : Fin R → ℝ → ℝ := fun j t =>
    cosineLogit epsilon temperature (affinePath prediction direction t)
      (targets j)
  let dz : Fin R → ℝ := fun j =>
    cosineDirectionalDerivative epsilon prediction direction (targets j) /
      temperature
  have hz : ∀ j : Fin R, HasDerivAt (z j) (dz j) 0 := by
    intro j
    have hcos := hasDerivAt_cosinePath epsilon hepsilon prediction direction
      (targets j)
    have hlogit := hcos.div_const temperature
    simpa [z, dz, cosineLogit, cosinePath] using hlogit
  have hbase : (fun j : Fin R => z j 0) =
      rowLogits R D epsilon temperature prediction targets := by
    funext j
    have hpath : affinePath prediction direction 0 = prediction := by
      funext d
      simp [affinePath]
    simp [z, rowLogits, cosineLogit, hpath]
  have hgeneric := hasDerivAt_logSumExpCrossEntropy hR z dz hz positive
  have hrewritten : HasDerivAt
      (rowCrossEntropyPath (R := R) (D := D) epsilon temperature prediction direction
        targets positive)
      ((∑ j : Fin R,
          softmaxWeight (rowLogits R D epsilon temperature prediction targets) j *
            (cosineDirectionalDerivative epsilon prediction direction
              (targets j) / temperature)) -
        (cosineDirectionalDerivative epsilon prediction direction
          (targets positive) / temperature)) 0 := by
    convert hgeneric using 1
    · congr 1
    · simp [hbase, dz]
  change HasDerivAt
    (rowCrossEntropyPath (R := R) (D := D) epsilon temperature prediction direction targets
      positive)
    (rowRelationalDirectionalDerivative (R := R) (D := D) epsilon temperature prediction
      direction targets positive) 0
  rw [rowRelationalDirectionalDerivative,
    sum_softmax_minus_positive_indicator]
  exact hrewritten

end

end AMA10.CoreRelationalObjective
