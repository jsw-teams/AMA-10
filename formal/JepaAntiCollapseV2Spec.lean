module

public import JepaAntiCollapseGradSpec
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Ring

@[expose] public section

open scoped BigOperators
open scoped Topology
open Filter

/-!
Exact real-valued specification of the current C anti-collapse v2 objective
for the production width D=768. The variance-floor branch is computed over
all 768 online coordinates. The covariance branch first applies the fixed
64-by-768 restriction of the 64-by-1024 Walsh matrix (zero padding makes the
remaining 256 coordinates contribute zero), then uses population covariance
and the ordered off-diagonal mean-square penalty. The coefficient 1/100 is
the C objective weight. C float kernels implement the same equations up to
floating-point rounding; this Lean file proves no refinement or device claim.

At the variance hinge, the selected derivative convention is zero. Away from
the hinge the theorem below proves the classical derivative of the combined
objective. The anti-collapse term is skipped for fewer than two rows.
-/

namespace AMA10.JepaAntiCollapseV2Spec

noncomputable section

open AMA10.JepaAntiCollapseSpec
open AMA10.JepaAntiCollapseGradSpec

abbrev Width := 768
abbrev SketchWidth := 64
abbrev OnlineRows (N : Nat) := TargetRows N Width

def walshParity (r : Fin SketchWidth) (d : Fin Width) : Nat :=
  ∑ b : Fin 10,
    if Nat.testBit (Nat.land r.val d.val) b.val then 1 else 0

def walshMatrix : SketchMatrix SketchWidth Width := fun r d =>
  if walshParity r d % 2 = 0 then (1 : ℝ) / 32 else -1 / 32

def walshRows {N : Nat} (online : OnlineRows N) : SketchRows N SketchWidth :=
  fixedLinearSketch walshMatrix 1 online

def covarianceBranch {N : Nat} (online : OnlineRows N) : ℝ :=
  covarianceLoss (walshRows online)

def varianceBranch {N : Nat} (online : OnlineRows N) : ℝ :=
  fullChannelVarianceLoss online

def antiCollapseV2 {N : Nat} (online : OnlineRows N) : ℝ :=
  varianceBranch online + (1 / 100 : ℝ) * covarianceBranch online

def trainingAntiCollapseV2 {N : Nat} (online : OnlineRows N) : ℝ :=
  if 2 ≤ N then antiCollapseV2 online else 0

/- C's `if (hinge > 0)` branch selects zero at equality. -/
def varianceCoordinateSlope (variance centered : ℝ) (N : Nat) : ℝ :=
  let root := Real.sqrt (variance + varianceEpsilon)
  let hinge := varianceFloor - root
  if 0 < hinge then
    (-hinge / ((Width : ℝ) * root)) * (2 * centered / (N : ℝ))
  else 0

theorem variance_hinge_boundary_slope_zero (variance centered : ℝ)
    (hboundary : varianceFloor -
      Real.sqrt (variance + varianceEpsilon) = 0) (N : Nat) :
    varianceCoordinateSlope variance centered N = 0 := by
  simp [varianceCoordinateSlope, hboundary]

def directionalRowsPath {N R : Nat} (rows : SketchRows N R)
    (sample : Fin N) (direction : Fin R → ℝ) (t : ℝ) : SketchRows N R :=
  fun n r => rows n r + if n = sample then t * direction r else 0

def centeredDirectionalPath {N R : Nat} (rows : SketchRows N R)
    (sample : Fin N) (direction : Fin R → ℝ)
    (n : Fin N) (r : Fin R) (t : ℝ) : ℝ :=
  directionalRowsPath rows sample direction t n r -
    sampleMean (fun i => directionalRowsPath rows sample direction t i r)

theorem directionalRowsPath_zero {N R : Nat} (rows : SketchRows N R)
    (sample : Fin N) (direction : Fin R → ℝ) :
    directionalRowsPath rows sample direction 0 = rows := by
  funext n r
  simp [directionalRowsPath]

theorem centeredDirectionalPath_zero {N R : Nat} (rows : SketchRows N R)
    (sample : Fin N) (direction : Fin R → ℝ) (n : Fin N) (r : Fin R) :
    centeredDirectionalPath rows sample direction n r 0 =
      centeredRowValue rows n r := by
  simp [centeredDirectionalPath, centeredRowValue, directionalRowsPath_zero]

theorem directionalRowsPath_hasDerivAt {N R : Nat}
    (rows : SketchRows N R) (sample : Fin N) (direction : Fin R → ℝ)
    (n : Fin N) (r : Fin R) :
    HasDerivAt (fun t => directionalRowsPath rows sample direction t n r)
      (if n = sample then direction r else 0) 0 := by
  by_cases h : n = sample
  · subst n
    have hid := (hasDerivAt_id (0 : ℝ)).mul_const (direction r)
    have hbase := hid.const_add (rows sample r)
    simpa [directionalRowsPath] using hbase
  · simpa [directionalRowsPath, h] using
      (hasDerivAt_const (0 : ℝ) (rows n r))

theorem sampleMean_directionalRowsPath_hasDerivAt {N R : Nat}
    (_hN : 0 < N) (rows : SketchRows N R) (sample : Fin N)
    (direction : Fin R → ℝ) (r : Fin R) :
    HasDerivAt
      (fun t => sampleMean
        (fun i => directionalRowsPath rows sample direction t i r))
      (direction r / (N : ℝ)) 0 := by
  have hsum := HasDerivAt.fun_sum
    (fun i (_ : i ∈ Finset.univ) =>
      directionalRowsPath_hasDerivAt rows sample direction i r)
  have hmean := hsum.div_const (N : ℝ)
  have hcoef :
      (∑ i : Fin N, (if i = sample then direction r else 0)) = direction r := by
    simp
  have hfun :
      (fun t => sampleMean
        (fun i => directionalRowsPath rows sample direction t i r)) =
      (fun t =>
        (∑ i : Fin N, directionalRowsPath rows sample direction t i r) /
          (N : ℝ)) := by
    funext t
    change _root_.AMA10.finiteMean _ = _
    rfl
  have hmean' : HasDerivAt
      (fun t => (∑ i : Fin N,
        directionalRowsPath rows sample direction t i r) / (N : ℝ))
      (direction r / (N : ℝ)) 0 := by
    simpa only [hcoef] using hmean
  rw [hfun]
  exact hmean'

theorem centeredDirectionalPath_hasDerivAt {N R : Nat}
    (hN : 0 < N) (rows : SketchRows N R) (sample : Fin N)
    (direction : Fin R → ℝ) (n : Fin N) (r : Fin R) :
    HasDerivAt
      (fun t => centeredDirectionalPath rows sample direction n r t)
      ((if n = sample then direction r else 0) - direction r / (N : ℝ)) 0 := by
  have hrow := directionalRowsPath_hasDerivAt rows sample direction n r
  have hmean := sampleMean_directionalRowsPath_hasDerivAt
    hN rows sample direction r
  simpa only [centeredDirectionalPath, ← Pi.sub_def] using hrow.sub hmean

lemma centeredDirectional_sum_zero {N R : Nat} (hN : 0 < N)
    (rows : SketchRows N R) (feature : Fin R) :
    (∑ i : Fin N,
      (rows i feature - sampleMean (fun j => rows j feature))) = 0 := by
  simpa [centeredRowValue] using centeredRow_sum_zero hN rows feature

lemma sum_if_eq_mul {N : Nat} (sample : Fin N) (a : ℝ)
    (values : Fin N → ℝ) :
    (∑ i : Fin N, (if i = sample then a else 0) * values i) =
      a * values sample := by
  classical
  rw [Finset.sum_eq_single sample]
  · simp
  · intro i _ hne
    simp [hne]
  · simp

theorem populationCovariance_directional_hasDerivAt {N R : Nat}
    (hN : 0 < N) (rows : SketchRows N R) (sample : Fin N)
    (direction : Fin R → ℝ) (k l : Fin R) :
    HasDerivAt
      (fun t => populationCovariance
        (directionalRowsPath rows sample direction t) k l)
      ((direction k * centeredRowValue rows sample l +
        direction l * centeredRowValue rows sample k) / (N : ℝ)) 0 := by
  let ck : Fin N → ℝ := fun i => centeredRowValue rows i k
  let cl : Fin N → ℝ := fun i => centeredRowValue rows i l
  have hprod (i : Fin N) :
      HasDerivAt
        (fun t => centeredDirectionalPath rows sample direction i k t *
          centeredDirectionalPath rows sample direction i l t)
        (((if i = sample then direction k else 0) - direction k / (N : ℝ)) *
            cl i +
          ck i * ((if i = sample then direction l else 0) -
            direction l / (N : ℝ))) 0 := by
    have hk := centeredDirectionalPath_hasDerivAt
      hN rows sample direction i k
    have hl := centeredDirectionalPath_hasDerivAt
      hN rows sample direction i l
    simpa only [← Pi.mul_def, centeredDirectionalPath_zero] using hk.mul hl
  have hsum := HasDerivAt.fun_sum
    (fun i (_ : i ∈ Finset.univ) => hprod i)
  have hmean := hsum.div_const (N : ℝ)
  have hfun :
      (fun t => populationCovariance
        (directionalRowsPath rows sample direction t) k l) =
      (fun t =>
        (∑ i : Fin N,
          centeredDirectionalPath rows sample direction i k t *
            centeredDirectionalPath rows sample direction i l t) / (N : ℝ)) := by
    funext t
    unfold populationCovariance sampleMean centeredDirectionalPath
      _root_.AMA10.finiteMean
    rfl
  have hsumK :
      (∑ i : Fin N,
        ((if i = sample then direction k else 0) - direction k / (N : ℝ)) *
          cl i) = direction k * cl sample := by
    calc
      _ = (∑ i : Fin N, (if i = sample then direction k else 0) * cl i) -
          ∑ i : Fin N, (direction k / (N : ℝ)) * cl i := by
            rw [← Finset.sum_sub_distrib]
            apply Finset.sum_congr rfl
            intro i _
            ring
      _ = direction k * cl sample -
          (direction k / (N : ℝ)) * ∑ i : Fin N, cl i := by
            rw [sum_if_eq_mul]
            rw [← Finset.mul_sum]
      _ = direction k * cl sample := by
            rw [show (∑ i : Fin N, cl i) = 0 by
              simpa [cl, centeredRowValue] using centeredDirectional_sum_zero hN rows l]
            ring
  have hsumL :
      (∑ i : Fin N,
        ck i * ((if i = sample then direction l else 0) - direction l / (N : ℝ))) =
        direction l * ck sample := by
    calc
      _ = (∑ i : Fin N, (if i = sample then direction l else 0) * ck i) -
          ∑ i : Fin N, (direction l / (N : ℝ)) * ck i := by
            rw [← Finset.sum_sub_distrib]
            apply Finset.sum_congr rfl
            intro i _
            ring
      _ = direction l * ck sample -
          (direction l / (N : ℝ)) * ∑ i : Fin N, ck i := by
            rw [sum_if_eq_mul]
            rw [← Finset.mul_sum]
      _ = direction l * ck sample := by
            rw [show (∑ i : Fin N, ck i) = 0 by
              simpa [ck, centeredRowValue] using centeredDirectional_sum_zero hN rows k]
            ring
  have hnum :
      (∑ i : Fin N,
        (((if i = sample then direction k else 0) - direction k / (N : ℝ)) *
            cl i +
          ck i * ((if i = sample then direction l else 0) - direction l / (N : ℝ)))) =
        direction k * cl sample + direction l * ck sample := by
    rw [Finset.sum_add_distrib, hsumK, hsumL]
  rw [hfun]
  convert hmean using 1
  · rw [hnum]


def directionalCovarianceLossDerivative {N R : Nat}
    (rows : SketchRows N R) (sample : Fin N) (direction : Fin R → ℝ) : ℝ :=
  ∑ k : Fin R, ∑ l : Fin R,
    if k = l then 0 else
      2 * populationCovariance rows k l *
        ((direction k * centeredRowValue rows sample l +
          direction l * centeredRowValue rows sample k) / (N : ℝ)) /
          covarianceDenominator R

def covarianceCoordinateSlope {N : Nat} (online : OnlineRows N)
    (sample : Fin N) (coordinate : Fin Width) : ℝ :=
  directionalCovarianceLossDerivative (walshRows online) sample
    (fun r => walshMatrix r coordinate)

def antiCollapseCoordinateSlope {N : Nat} (online : OnlineRows N)
    (sample : Fin N) (coordinate : Fin Width) : ℝ :=
  varianceCoordinateSlope
      (populationCovariance online coordinate coordinate)
      (centeredRowValue online sample coordinate) N +
    (1 / 100 : ℝ) * covarianceCoordinateSlope online sample coordinate

theorem covarianceLoss_directional_hasDerivAt {N R : Nat}
    (hN : 2 ≤ N) (_hR : 2 ≤ R) (rows : SketchRows N R)
    (sample : Fin N) (direction : Fin R → ℝ) :
    HasDerivAt
      (fun t => covarianceLoss (directionalRowsPath rows sample direction t))
      (directionalCovarianceLossDerivative rows sample direction) 0 := by
  have hcov (k l : Fin R) := populationCovariance_directional_hasDerivAt
    (by omega : 0 < N) rows sample direction k l
  have hcov0 (k l : Fin R) :
      populationCovariance (directionalRowsPath rows sample direction 0) k l =
        populationCovariance rows k l := by
    rw [directionalRowsPath_zero]
  have hterm (k l : Fin R) :
      HasDerivAt
        (fun t => if k = l then 0 else
          populationCovariance (directionalRowsPath rows sample direction t) k l ^ 2 /
            covarianceDenominator R)
        (if k = l then 0 else
          2 * populationCovariance rows k l *
            ((direction k * centeredRowValue rows sample l +
              direction l * centeredRowValue rows sample k) / (N : ℝ)) /
              covarianceDenominator R) 0 := by
    by_cases hkl : k = l
    · simp [hkl]
      exact hasDerivAt_const 0 0
    · have hpow := (hcov k l).pow 2
      have hdiv := hpow.div_const (covarianceDenominator R)
      simpa [hkl, hcov0, pow_one] using hdiv
  have hinner (k : Fin R) :
      HasDerivAt
        (fun t => ∑ l : Fin R,
          if k = l then 0 else
            populationCovariance (directionalRowsPath rows sample direction t) k l ^ 2 /
              covarianceDenominator R)
        (∑ l : Fin R,
          if k = l then 0 else
            2 * populationCovariance rows k l *
              ((direction k * centeredRowValue rows sample l +
                direction l * centeredRowValue rows sample k) / (N : ℝ)) /
                covarianceDenominator R) 0 :=
    HasDerivAt.fun_sum (fun l (_ : l ∈ Finset.univ) => hterm k l)
  have houter := HasDerivAt.fun_sum
    (fun k (_ : k ∈ Finset.univ) => hinner k)
  have hfun :
      (fun t => covarianceLoss
        (directionalRowsPath rows sample direction t)) =
      (fun t => ∑ k : Fin R, ∑ l : Fin R,
        if k = l then 0 else
          populationCovariance (directionalRowsPath rows sample direction t) k l ^ 2 /
            covarianceDenominator R) := by
    funext t
    rfl
  rw [hfun]
  simpa [directionalCovarianceLossDerivative] using houter

theorem walshRows_coordinate_path_eq_directional {N : Nat}
    (online : OnlineRows N) (sample : Fin N) (coordinate : Fin Width) :
    (fun t => walshRows (coordinateRowsPath online sample coordinate t)) =
      (fun t => directionalRowsPath (walshRows online) sample
        (fun r => walshMatrix r coordinate) t) := by
  funext t n r
  unfold walshRows fixedLinearSketch coordinateRowsPath directionalRowsPath
  by_cases hn : n = sample
  · subst n
    have hone :
        (∑ d : Fin Width, walshMatrix r d *
          (online sample d + if sample = sample ∧ d = coordinate then t else 0)) =
        (∑ d : Fin Width, walshMatrix r d * online sample d) +
          t * walshMatrix r coordinate := by
      calc
        _ = ∑ d : Fin Width,
            (walshMatrix r d * online sample d +
              if d = coordinate then walshMatrix r d * t else 0) := by
              apply Finset.sum_congr rfl
              intro d _
              by_cases hd : d = coordinate
              · subst d
                simp
                ring
              · simp [hd]
        _ = (∑ d : Fin Width, walshMatrix r d * online sample d) +
            (∑ d : Fin Width,
              if d = coordinate then walshMatrix r d * t else 0) :=
              Finset.sum_add_distrib
        _ = (∑ d : Fin Width, walshMatrix r d * online sample d) +
            t * walshMatrix r coordinate := by
              have hsingle :
                  (∑ d : Fin Width,
                    if d = coordinate then walshMatrix r d * t else 0) =
                    t * walshMatrix r coordinate := by
                rw [Finset.sum_eq_single coordinate]
                · simp
                  ring
                · intro d _ hne
                  simp [hne]
                · simp
              exact congrArg
                (fun value : ℝ =>
                  (∑ d : Fin Width, walshMatrix r d * online sample d) + value)
                hsingle
    rw [hone]
    simp
  · simp [hn]

theorem covarianceBranch_coordinate_hasDerivAt {N : Nat}
    (hN : 2 ≤ N) (online : OnlineRows N) (sample : Fin N)
    (coordinate : Fin Width) :
    HasDerivAt
      (fun t => covarianceBranch
        (coordinateRowsPath online sample coordinate t))
      (directionalCovarianceLossDerivative
        (walshRows online) sample (fun r => walshMatrix r coordinate)) 0 := by
  have hpath := walshRows_coordinate_path_eq_directional online sample coordinate
  rw [show (fun t => covarianceBranch
      (coordinateRowsPath online sample coordinate t)) =
      (fun t => covarianceLoss
        (directionalRowsPath (walshRows online) sample
          (fun r => walshMatrix r coordinate) t)) by
        funext t
        exact congrArg covarianceLoss (congrFun hpath t)]
  exact covarianceLoss_directional_hasDerivAt hN (by norm_num : 2 ≤ SketchWidth)
    (walshRows online) sample (fun r => walshMatrix r coordinate)

theorem varianceBranch_coordinate_hasDerivAt {N : Nat}
    (hN : 2 ≤ N) (online : OnlineRows N) (sample : Fin N)
    (coordinate : Fin Width)
    (hhinge : varianceFloor - Real.sqrt
      (populationCovariance online coordinate coordinate + varianceEpsilon) ≠ 0) :
    HasDerivAt
      (fun t => varianceBranch
        (coordinateRowsPath online sample coordinate t))
      (varianceCoordinateSlope
        (populationCovariance online coordinate coordinate)
        (centeredRowValue online sample coordinate) N) 0 := by
  have h := fullChannelVarianceLoss_coordinate_hasDerivAt_of_nonzero_hinge
    (by omega : 0 < N) (by norm_num : 0 < Width) online sample coordinate hhinge
  simpa [varianceBranch, varianceCoordinateSlope, Width] using h

theorem antiCollapseV2_coordinate_hasDerivAt {N : Nat}
    (hN : 2 ≤ N) (online : OnlineRows N) (sample : Fin N)
    (coordinate : Fin Width)
    (hhinge : varianceFloor - Real.sqrt
      (populationCovariance online coordinate coordinate + varianceEpsilon) ≠ 0) :
    HasDerivAt
      (fun t => trainingAntiCollapseV2
        (coordinateRowsPath online sample coordinate t))
      (antiCollapseCoordinateSlope online sample coordinate) 0 := by
  have hv := varianceBranch_coordinate_hasDerivAt hN online sample coordinate hhinge
  have hc := covarianceBranch_coordinate_hasDerivAt hN online sample coordinate
  have hsum := hv.add (hc.const_mul (1 / 100 : ℝ))
  simp only [trainingAntiCollapseV2, hN, antiCollapseV2,
    antiCollapseCoordinateSlope, covarianceCoordinateSlope]
  convert hsum using 1
  · funext t
    rfl

theorem trainingAntiCollapseV2_skipped {N : Nat}
    (online : OnlineRows N) (hN : N < 2) :
    trainingAntiCollapseV2 online = 0 := by
  have hnot : ¬ 2 ≤ N := by omega
  simp [trainingAntiCollapseV2, hnot]

theorem trainingAntiCollapseV2_skipped_hasDerivAt {N : Nat}
    (online : OnlineRows N) (sample : Fin N) (coordinate : Fin Width)
    (hN : N < 2) :
    HasDerivAt
      (fun t => trainingAntiCollapseV2
        (coordinateRowsPath online sample coordinate t)) 0 0 := by
  have hnot : ¬ 2 ≤ N := by omega
  simp only [trainingAntiCollapseV2, hnot]
  exact hasDerivAt_const 0 0

end
end AMA10.JepaAntiCollapseV2Spec
