module

public import JepaAntiCollapseSpec
public import AMA10Formal
public import Mathlib.Analysis.Calculus.Deriv.Basic
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.Topology.Order.OrderClosed
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Ring

@[expose] public section

open scoped BigOperators
open scoped Topology
open Filter

/-!
Coordinate derivative specification for the anti-collapse sketch objective.
The file proves the single-coordinate covariance path and the exact covariance
loss chain derivative. The scalar variance-floor term is differentiated away
from its hinge boundary; the full row-level derivative at a zero hinge and the
final equality with `trainingSketchGradient` remain open obligations.
-/

namespace AMA10.JepaAntiCollapseGradSpec

noncomputable section

open AMA10.JepaAntiCollapseSpec

def coordinateRowsPath {N R : Nat} (rows : SketchRows N R)
    (sample : Fin N) (coordinate : Fin R) (t : ℝ) : SketchRows N R :=
  fun i k => rows i k + if i = sample ∧ k = coordinate then t else 0

def centeredRowValue {N R : Nat} (rows : SketchRows N R)
    (sample : Fin N) (feature : Fin R) : ℝ :=
  rows sample feature - sampleMean (fun i => rows i feature)

def centeredCoordinatePath {N R : Nat} (rows : SketchRows N R)
    (sample : Fin N) (coordinate : Fin R) (i : Fin N) (feature : Fin R)
    (t : ℝ) : ℝ :=
  coordinateRowsPath rows sample coordinate t i feature -
    sampleMean (fun j => coordinateRowsPath rows sample coordinate t j feature)

def populationCovarianceCoordinateGradient {N R : Nat}
    (rows : SketchRows N R) (sample : Fin N) (coordinate k l : Fin R) : ℝ :=
  (if k = coordinate then centeredRowValue rows sample l else 0) / (N : ℝ) +
    (if l = coordinate then centeredRowValue rows sample k else 0) / (N : ℝ)

lemma coordinateRowsPath_zero {N R : Nat} (rows : SketchRows N R)
    (sample : Fin N) (coordinate : Fin R) :
    coordinateRowsPath rows sample coordinate 0 = rows := by
  funext i k
  simp [coordinateRowsPath]

def covarianceMatrixLoss {R : Nat} (covariance : Fin R → Fin R → ℝ) : ℝ :=
  ∑ k : Fin R, ∑ l : Fin R,
    if k = l then 0 else
      covariance k l ^ 2 / covarianceDenominator R

def coordinateCovariancePath {R : Nat} (covariance : Fin R → Fin R → ℝ)
    (row column : Fin R) (t : ℝ) : Fin R → Fin R → ℝ :=
  fun i j => covariance i j + if i = row ∧ j = column then t else 0

theorem coordinateRowsPath_hasDerivAt {N R : Nat}
    (rows : SketchRows N R) (sample : Fin N) (coordinate : Fin R)
    (i : Fin N) (k : Fin R) :
    HasDerivAt (fun t => coordinateRowsPath rows sample coordinate t i k)
      (if i = sample ∧ k = coordinate then 1 else 0) 0 := by
  by_cases h : i = sample ∧ k = coordinate
  · have hbase := (hasDerivAt_id (0 : ℝ)).const_add (rows i k)
    simpa [coordinateRowsPath, h] using hbase
  · simp [coordinateRowsPath, h]
    exact hasDerivAt_const 0 (rows i k)

theorem sampleMean_coordinateRowsPath_hasDerivAt {N R : Nat}
    (_hN : 0 < N) (rows : SketchRows N R) (sample : Fin N)
    (coordinate feature : Fin R) :
    HasDerivAt
      (fun t => sampleMean (fun i =>
        coordinateRowsPath rows sample coordinate t i feature))
      (if feature = coordinate then 1 / (N : ℝ) else 0) 0 := by
  have hsum := HasDerivAt.sum (fun i (_ : i ∈ Finset.univ) =>
    coordinateRowsPath_hasDerivAt rows sample coordinate i feature)
  have hmean := hsum.div_const (N : ℝ)
  have hcoef :
      (∑ i : Fin N,
        if i = sample ∧ feature = coordinate then (1 : ℝ) else 0) =
        if feature = coordinate then 1 else 0 := by
    by_cases hf : feature = coordinate
    · subst feature
      simp
    · simp [hf]
  have hfun :
      (fun t => sampleMean (fun i =>
        coordinateRowsPath rows sample coordinate t i feature)) =
      (fun t =>
        (∑ i : Fin N, coordinateRowsPath rows sample coordinate t i feature) /
          (N : ℝ)) := by
    funext t
    change _root_.AMA10.finiteMean _ = _
    rfl
  change HasDerivAt
    (fun t => (∑ i : Fin N,
      coordinateRowsPath rows sample coordinate t i feature) / (N : ℝ))
    (if feature = coordinate then 1 / (N : ℝ) else 0) 0
  convert hmean using 1
  · funext t
    simp
  · rw [hcoef]
    by_cases hf : feature = coordinate <;> simp [hf]

lemma centeredRow_sum_zero {N R : Nat} (hN : 0 < N)
    (rows : SketchRows N R) (feature : Fin R) :
    (∑ i : Fin N,
      (rows i feature - sampleMean (fun j => rows j feature))) = 0 := by
  unfold sampleMean _root_.AMA10.finiteMean
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_fin, nsmul_eq_mul]
  have hNR : (N : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hN)
  field_simp
  ring

theorem centeredCoordinatePath_hasDerivAt {N R : Nat}
    (hN : 0 < N) (rows : SketchRows N R) (sample : Fin N)
    (coordinate i : Fin R) (row : Fin N) :
    HasDerivAt
      (fun t => centeredCoordinatePath rows sample coordinate row i t)
      ((if row = sample ∧ i = coordinate then 1 else 0) -
        (if i = coordinate then 1 / (N : ℝ) else 0)) 0 := by
  have hrow := coordinateRowsPath_hasDerivAt rows sample coordinate row i
  have hmean := sampleMean_coordinateRowsPath_hasDerivAt
    hN rows sample coordinate i
  simpa only [centeredCoordinatePath, ← Pi.sub_def] using hrow.sub hmean

lemma sum_coordinate_indicator_mul {N R : Nat} (values : Fin N → ℝ)
    (sample : Fin N) (coordinate feature : Fin R) :
    (∑ i : Fin N,
      (if i = sample ∧ feature = coordinate then (1 : ℝ) else 0) * values i) =
      if feature = coordinate then values sample else 0 := by
  by_cases hf : feature = coordinate
  · subst feature
    simp
  · simp [hf]

lemma centeredCoordinatePath_zero {N R : Nat} (rows : SketchRows N R)
    (sample : Fin N) (coordinate : Fin R) (i : Fin N) (feature : Fin R) :
    centeredCoordinatePath rows sample coordinate i feature 0 =
      centeredRowValue rows i feature := by
  have hrows : coordinateRowsPath rows sample coordinate 0 = rows := by
    funext j k
    simp [coordinateRowsPath]
  simp [centeredCoordinatePath, centeredRowValue, hrows]

theorem populationCovariance_coordinate_hasDerivAt {N R : Nat}
    (hN : 0 < N) (rows : SketchRows N R) (sample : Fin N)
    (coordinate k l : Fin R) :
    HasDerivAt
      (fun t => populationCovariance
        (coordinateRowsPath rows sample coordinate t) k l)
      (populationCovarianceCoordinateGradient rows sample coordinate k l) 0 := by
  have hprod (i : Fin N) :
      HasDerivAt
        (fun t => centeredCoordinatePath rows sample coordinate i k t *
          centeredCoordinatePath rows sample coordinate i l t)
        (((if i = sample ∧ k = coordinate then 1 else 0) -
            (if k = coordinate then 1 / (N : ℝ) else 0)) *
            centeredRowValue rows i l +
          centeredRowValue rows i k *
            ((if i = sample ∧ l = coordinate then 1 else 0) -
              (if l = coordinate then 1 / (N : ℝ) else 0))) 0 := by
    have hk := centeredCoordinatePath_hasDerivAt hN rows sample coordinate k i
    have hl := centeredCoordinatePath_hasDerivAt hN rows sample coordinate l i
    simpa only [← Pi.mul_def, centeredCoordinatePath_zero] using hk.mul hl
  have hsum := HasDerivAt.fun_sum (fun i (_ : i ∈ Finset.univ) => hprod i)
  have hmean := hsum.div_const (N : ℝ)
  have hfun :
      (fun t => populationCovariance
        (coordinateRowsPath rows sample coordinate t) k l) =
      (fun t =>
        (∑ i : Fin N,
          centeredCoordinatePath rows sample coordinate i k t *
            centeredCoordinatePath rows sample coordinate i l t) / (N : ℝ)) := by
    funext t
    unfold populationCovariance sampleMean centeredCoordinatePath
      _root_.AMA10.finiteMean
    rfl
  have hcenterSumL :
      (∑ i : Fin N, centeredRowValue rows i l) = 0 := by
    simpa [centeredRowValue] using centeredRow_sum_zero hN rows l
  have hcenterSumK :
      (∑ i : Fin N, centeredRowValue rows i k) = 0 := by
    simpa [centeredRowValue] using centeredRow_sum_zero hN rows k
  have hsumK :
      (∑ i : Fin N,
        (((if i = sample ∧ k = coordinate then 1 else 0) -
            (if k = coordinate then 1 / (N : ℝ) else 0)) *
            centeredRowValue rows i l)) =
        if k = coordinate then centeredRowValue rows sample l else 0 := by
    calc
      _ = (∑ i : Fin N,
            (if i = sample ∧ k = coordinate then 1 else 0) *
              centeredRowValue rows i l) -
          ∑ i : Fin N,
            (if k = coordinate then 1 / (N : ℝ) else 0) *
              centeredRowValue rows i l := by
            rw [← Finset.sum_sub_distrib]
            apply Finset.sum_congr rfl
            intro i _
            ring
      _ = (if k = coordinate then centeredRowValue rows sample l else 0) -
          (if k = coordinate then 1 / (N : ℝ) else 0) *
            ∑ i : Fin N, centeredRowValue rows i l := by
            rw [sum_coordinate_indicator_mul]
            rw [← Finset.mul_sum]
      _ = if k = coordinate then centeredRowValue rows sample l else 0 := by
            rw [hcenterSumL]
            ring
  have hsumL :
      (∑ i : Fin N,
        (centeredRowValue rows i k *
          ((if i = sample ∧ l = coordinate then 1 else 0) -
            (if l = coordinate then 1 / (N : ℝ) else 0)))) =
        if l = coordinate then centeredRowValue rows sample k else 0 := by
    calc
      _ = (∑ i : Fin N,
            (if i = sample ∧ l = coordinate then 1 else 0) *
              centeredRowValue rows i k) -
          ∑ i : Fin N,
            (if l = coordinate then 1 / (N : ℝ) else 0) *
              centeredRowValue rows i k := by
            rw [← Finset.sum_sub_distrib]
            apply Finset.sum_congr rfl
            intro i _
            ring
      _ = (if l = coordinate then centeredRowValue rows sample k else 0) -
          (if l = coordinate then 1 / (N : ℝ) else 0) *
            ∑ i : Fin N, centeredRowValue rows i k := by
            rw [sum_coordinate_indicator_mul]
            rw [← Finset.mul_sum]
      _ = if l = coordinate then centeredRowValue rows sample k else 0 := by
            rw [hcenterSumK]
            ring
  have hnum :
      (∑ i : Fin N,
        (((if i = sample ∧ k = coordinate then 1 else 0) -
            (if k = coordinate then 1 / (N : ℝ) else 0)) *
            centeredRowValue rows i l +
          centeredRowValue rows i k *
            ((if i = sample ∧ l = coordinate then 1 else 0) -
              (if l = coordinate then 1 / (N : ℝ) else 0)))) =
        (if k = coordinate then centeredRowValue rows sample l else 0) +
          (if l = coordinate then centeredRowValue rows sample k else 0) := by
    rw [Finset.sum_add_distrib, hsumK, hsumL]
  rw [hfun]
  unfold populationCovarianceCoordinateGradient
  convert hmean using 1
  · rw [hnum]
    ring

def covarianceLossCoordinateDerivative {N R : Nat} (rows : SketchRows N R)
    (sample : Fin N) (coordinate : Fin R) : ℝ :=
  ∑ k : Fin R, ∑ l : Fin R,
    if k = l then 0 else
      2 * populationCovariance rows k l *
        populationCovarianceCoordinateGradient rows sample coordinate k l /
          covarianceDenominator R

theorem covarianceLoss_coordinate_chain_hasDerivAt {N R : Nat}
    (_hN : 2 ≤ N) (_hR : 2 ≤ R) (rows : SketchRows N R)
    (sample : Fin N) (coordinate : Fin R) :
    HasDerivAt
      (fun t => covarianceLoss (coordinateRowsPath rows sample coordinate t))
      (covarianceLossCoordinateDerivative rows sample coordinate) 0 := by
  have hcov (k l : Fin R) := populationCovariance_coordinate_hasDerivAt
    (by omega : 0 < N) rows sample coordinate k l
  have hcov0 (k l : Fin R) :
      populationCovariance (coordinateRowsPath rows sample coordinate 0) k l =
        populationCovariance rows k l := by
    rw [coordinateRowsPath_zero]
  have hterm (k l : Fin R) :
      HasDerivAt
        (fun t => if k = l then 0 else
          populationCovariance (coordinateRowsPath rows sample coordinate t) k l ^ 2 /
            covarianceDenominator R)
        (if k = l then 0 else
          2 * populationCovariance rows k l *
            populationCovarianceCoordinateGradient rows sample coordinate k l /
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
            populationCovariance (coordinateRowsPath rows sample coordinate t) k l ^ 2 /
              covarianceDenominator R)
        (∑ l : Fin R,
          if k = l then 0 else
            2 * populationCovariance rows k l *
              populationCovarianceCoordinateGradient rows sample coordinate k l /
                covarianceDenominator R) 0 := by
    exact HasDerivAt.fun_sum (fun l (_ : l ∈ Finset.univ) => hterm k l)
  have houter := HasDerivAt.fun_sum (fun k (_ : k ∈ Finset.univ) => hinner k)
  have hfun :
      (fun t => covarianceLoss (coordinateRowsPath rows sample coordinate t)) =
      (fun t => ∑ k : Fin R, ∑ l : Fin R,
        if k = l then 0 else
          populationCovariance (coordinateRowsPath rows sample coordinate t) k l ^ 2 /
            covarianceDenominator R) := by
    funext t
    rfl
  rw [hfun]
  simpa [covarianceLossCoordinateDerivative] using houter

theorem varianceFloorTerm_comp_hasDerivAt_of_nonzero_hinge
    (variance : ℝ → ℝ) (dvariance : ℝ)
    (hvariance : HasDerivAt variance dvariance 0)
    (harg : 0 < variance 0 + varianceEpsilon)
    (hhinge : varianceFloor - Real.sqrt (variance 0 + varianceEpsilon) ≠ 0) :
    HasDerivAt (fun t => varianceFloorTerm (variance t))
      (if 0 < varianceFloor - Real.sqrt (variance 0 + varianceEpsilon) then
        -(varianceFloor - Real.sqrt (variance 0 + varianceEpsilon)) /
          Real.sqrt (variance 0 + varianceEpsilon) * dvariance
       else 0) 0 := by
  have hargPath := hvariance.add_const varianceEpsilon
  have hroot := hargPath.sqrt (ne_of_gt harg)
  have hroot' : HasDerivAt (fun t => Real.sqrt (variance t + varianceEpsilon))
      (dvariance / (2 * Real.sqrt (variance 0 + varianceEpsilon))) 0 := by
    simpa only [Pi.add_apply] using hroot
  let hingePath : ℝ → ℝ := fun t =>
    varianceFloor - Real.sqrt (variance t + varianceEpsilon)
  have hhingePath : HasDerivAt hingePath
      (-(dvariance / (2 * Real.sqrt (variance 0 + varianceEpsilon)))) 0 := by
    have h := (hasDerivAt_const (0 : ℝ) varianceFloor).sub hroot'
    simpa only [hingePath, ← Pi.sub_def, zero_sub] using h
  have hhinge0 : hingePath 0 =
      varianceFloor - Real.sqrt (variance 0 + varianceEpsilon) := rfl
  have hrootNe : Real.sqrt (variance 0 + varianceEpsilon) ≠ 0 :=
    (Real.sqrt_pos.2 harg).ne'
  rcases lt_or_gt_of_ne hhinge with hnegative | hpositive
  · have hnegativeAt : hingePath 0 < (0 : ℝ) := by
      rw [hhinge0]
      linarith
    have hnegativeEvent : ∀ᶠ t in 𝓝 (0 : ℝ), hingePath t < 0 :=
      hhingePath.continuousAt.eventually_lt continuousAt_const hnegativeAt
    have heq : (fun t => varianceFloorTerm (variance t)) =ᶠ[𝓝 (0 : ℝ)]
        (fun _ : ℝ => 0) := by
      filter_upwards [hnegativeEvent] with t ht
      simp [varianceFloorTerm, varianceHinge, hingePath,
        max_eq_left (le_of_lt ht)]
    have hconst : HasDerivAt (fun _ : ℝ => (0 : ℝ)) 0 0 :=
      hasDerivAt_const 0 0
    have hresult := hconst.congr_of_eventuallyEq heq
    have hlt : varianceFloor - Real.sqrt
        (variance 0 + varianceEpsilon) < 0 := by linarith
    have hnot : ¬ Real.sqrt (variance 0 + varianceEpsilon) < varianceFloor := by
      linarith
    simpa [hhinge0, hlt, hnot] using hresult
  · have hpositiveAt : (0 : ℝ) < hingePath 0 := by
      rw [hhinge0]
      linarith
    have hpositiveEvent : ∀ᶠ t in 𝓝 (0 : ℝ), 0 < hingePath t :=
      continuousAt_const.eventually_lt hhingePath.continuousAt hpositiveAt
    have heq : (fun t => varianceFloorTerm (variance t)) =ᶠ[𝓝 (0 : ℝ)]
        (fun t => hingePath t ^ 2) := by
      filter_upwards [hpositiveEvent] with t ht
      simp [varianceFloorTerm, varianceHinge, hingePath,
        max_eq_right (le_of_lt ht)]
    have hpow := hhingePath.pow 2
    have hresult := hpow.congr_of_eventuallyEq heq
    have hcoeff :
        2 * hingePath 0 ^ (2 - 1) *
            (-(dvariance / (2 * Real.sqrt (variance 0 + varianceEpsilon)))) =
          -(varianceFloor - Real.sqrt (variance 0 + varianceEpsilon)) /
            Real.sqrt (variance 0 + varianceEpsilon) * dvariance := by
      rw [hhinge0]
      norm_num
      field_simp [hrootNe]
      ring
    convert hresult using 1
    simpa [hpositive] using hcoeff.symm

theorem coordinateCovariancePath_hasDerivAt {R : Nat}
    (covariance : Fin R → Fin R → ℝ) (row column : Fin R)
    (i j : Fin R) :
    HasDerivAt (fun t => coordinateCovariancePath covariance row column t i j)
      (if i = row ∧ j = column then 1 else 0) 0 := by
  by_cases h : i = row ∧ j = column
  · have hbase := (hasDerivAt_id (0 : ℝ)).const_add (covariance i j)
    simpa [coordinateCovariancePath, h] using hbase
  · simp [coordinateCovariancePath, h]
    exact hasDerivAt_const 0 (covariance i j)

def covarianceMatrixLossTerm {R : Nat} (covariance : Fin R → Fin R → ℝ)
    (k l : Fin R) : ℝ :=
  if k = l then 0 else covariance k l ^ 2 / covarianceDenominator R

lemma sum_offDiagonal_singleEntry {R : Nat} (q : Fin R → Fin R → ℝ)
    (row column : Fin R) :
    (∑ k : Fin R, ∑ l : Fin R,
      if k = l then 0 else if k = row ∧ l = column then q k l else 0) =
      if row = column then 0 else q row column := by
  classical
  have hinner (k : Fin R) :
      (∑ l : Fin R,
        if k = l then 0 else if k = row ∧ l = column then q k l else 0) =
        if k = row then (if row = column then 0 else q row column) else 0 := by
    by_cases hk : k = row
    · subst k
      by_cases hrc : row = column
      · subst column
        have hs :
            (∑ l : Fin R,
              if row = l then 0 else
                if row = row ∧ l = row then q row l else 0) = 0 := by
          apply Finset.sum_eq_zero
          intro l _
          by_cases hrl : row = l <;> simp [hrl, eq_comm]
        simpa using hs
      · rw [Finset.sum_eq_single column]
        · simp [hrc]
        · intro l _ hne
          simp [hne]
        · simp
    · simp [hk]
  rw [Finset.sum_congr rfl (fun k _ => hinner k)]
  by_cases hrc : row = column
  · subst column
    simp
  · simp [hrc]

theorem covarianceMatrixLossTerm_coordinate_hasDerivAt {R : Nat}
    (covariance : Fin R → Fin R → ℝ) (row column k l : Fin R) :
    HasDerivAt
      (fun t => covarianceMatrixLossTerm
        (coordinateCovariancePath covariance row column t) k l)
      (if k = l then 0 else
        if k = row ∧ l = column then
          2 * covariance k l / covarianceDenominator R else 0) 0 := by
  by_cases hdiag : k = l
  · simp [covarianceMatrixLossTerm, hdiag]
    exact hasDerivAt_const 0 0
  · by_cases hentry : k = row ∧ l = column
    · have hentry' := coordinateCovariancePath_hasDerivAt
        covariance row column k l
      have hrowcol : row ≠ column := by
        intro hrowcol
        apply hdiag
        rw [hentry.1, hentry.2, hrowcol]
      have hpow := hentry'.pow 2
      have hdiv := hpow.div_const (covarianceDenominator R)
      simpa [covarianceMatrixLossTerm, coordinateCovariancePath,
        hdiag, hentry, hrowcol] using hdiv
    · simp [covarianceMatrixLossTerm, coordinateCovariancePath, hdiag, hentry]
      exact hasDerivAt_const 0
        (covariance k l ^ 2 / covarianceDenominator R)

theorem covarianceMatrixLoss_coordinate_hasDerivAt {R : Nat}
    (covariance : Fin R → Fin R → ℝ) (row column : Fin R) :
    HasDerivAt
      (fun t => covarianceMatrixLoss
        (coordinateCovariancePath covariance row column t))
      (if row = column then 0 else
        2 * covariance row column / covarianceDenominator R) 0 := by
  classical
  have hinner (k : Fin R) :
      HasDerivAt
        (fun t => ∑ l : Fin R,
          covarianceMatrixLossTerm
            (coordinateCovariancePath covariance row column t) k l)
        (∑ l : Fin R,
          if k = l then 0 else
            if k = row ∧ l = column then
              2 * covariance k l / covarianceDenominator R else 0) 0 := by
    simpa using (HasDerivAt.fun_sum (fun l (_ : l ∈ Finset.univ) =>
      covarianceMatrixLossTerm_coordinate_hasDerivAt covariance row column k l))
  have houter := HasDerivAt.fun_sum (fun k (_ : k ∈ Finset.univ) => hinner k)
  have hfun : (fun t => covarianceMatrixLoss
      (coordinateCovariancePath covariance row column t)) =
      (fun t => ∑ k : Fin R, ∑ l : Fin R,
        covarianceMatrixLossTerm
          (coordinateCovariancePath covariance row column t) k l) := by
    funext t
    rfl
  have hcoeff :
      (∑ k : Fin R, ∑ l : Fin R,
        if k = l then 0 else
          if k = row ∧ l = column then
            2 * covariance k l / covarianceDenominator R else 0) =
        if row = column then 0 else
          2 * covariance row column / covarianceDenominator R :=
    sum_offDiagonal_singleEntry
      (fun k l => 2 * covariance k l / covarianceDenominator R) row column
  rw [hfun]
  convert houter using 1
  exact hcoeff.symm

/-! The v2 objective computes the variance-floor term in every original feature
coordinate. The 64-row Walsh sketch remains only on the covariance branch. -/

def fullChannelVarianceLoss {N D : Nat} (rows : TargetRows N D) : ℝ :=
  (∑ d : Fin D, varianceFloorTerm (populationCovariance rows d d)) / (D : ℝ)

theorem fullChannelVarianceLoss_coordinate_hasDerivAt_of_nonzero_hinge
    {N D : Nat} (hN : 0 < N) (hD : 0 < D) (rows : TargetRows N D)
    (sample : Fin N) (coordinate : Fin D)
    (hhinge : varianceFloor - Real.sqrt
      (populationCovariance rows coordinate coordinate + varianceEpsilon) ≠ 0) :
    HasDerivAt
      (fun t => fullChannelVarianceLoss
        (coordinateRowsPath rows sample coordinate t))
      (if 0 < varianceFloor - Real.sqrt
          (populationCovariance rows coordinate coordinate + varianceEpsilon) then
        (-(varianceFloor - Real.sqrt
            (populationCovariance rows coordinate coordinate + varianceEpsilon)) /
          ((D : ℝ) * Real.sqrt
            (populationCovariance rows coordinate coordinate + varianceEpsilon))) *
          (2 * centeredRowValue rows sample coordinate / (N : ℝ))
       else 0) 0 := by
  let variancePath : ℝ → ℝ := fun t =>
    populationCovariance (coordinateRowsPath rows sample coordinate t)
      coordinate coordinate
  let variance := populationCovariance rows coordinate coordinate
  let dvariance :=
    populationCovarianceCoordinateGradient rows sample coordinate coordinate coordinate
  have hvariance : HasDerivAt variancePath dvariance 0 := by
    simpa [variancePath] using populationCovariance_coordinate_hasDerivAt
      hN rows sample coordinate coordinate coordinate
  have hvariance0 : variancePath 0 = variance := by
    simp [variancePath, variance, coordinateRowsPath_zero]
  have hdvariance :
      dvariance = 2 * centeredRowValue rows sample coordinate / (N : ℝ) := by
    simp [dvariance, populationCovarianceCoordinateGradient]
    ring
  have hvariance_nonnegative : 0 ≤ variance := by
    exact population_covariance_diagonal_nonnegative rows coordinate
  have harg : 0 < variancePath 0 + varianceEpsilon := by
    rw [hvariance0]
    norm_num [varianceEpsilon]
    linarith
  have hterm := varianceFloorTerm_comp_hasDerivAt_of_nonzero_hinge
    variancePath dvariance hvariance harg (by simpa [hvariance0, variance] using hhinge)
  have hactive : varianceFloor -
      Real.sqrt (variancePath 0 + varianceEpsilon) =
        varianceFloor -
          Real.sqrt (variance + varianceEpsilon) := by
    rw [hvariance0]
  have hfeature (feature : Fin D) :
      HasDerivAt
        (fun t => varianceFloorTerm
          (populationCovariance
            (coordinateRowsPath rows sample coordinate t) feature feature))
        (if feature = coordinate then
          if 0 < varianceFloor - Real.sqrt (variance + varianceEpsilon) then
            -(varianceFloor - Real.sqrt (variance + varianceEpsilon)) /
              Real.sqrt (variance + varianceEpsilon) * dvariance
          else 0
         else 0) 0 := by
    by_cases hfeature : feature = coordinate
    · subst feature
      simpa [variancePath, variance, hvariance0, hactive] using hterm
    · have hcov :
        (fun t => populationCovariance
          (coordinateRowsPath rows sample coordinate t) feature feature) =
          fun _ => populationCovariance rows feature feature := by
        funext t
        unfold populationCovariance sampleMean _root_.AMA10.finiteMean
        apply congrArg (fun value : ℝ => value / (N : ℝ))
        apply Finset.sum_congr rfl
        intro i _
        simp [coordinateRowsPath, hfeature]
      have htermfun :
          (fun t : ℝ => varianceFloorTerm
            (populationCovariance
              (coordinateRowsPath rows sample coordinate t) feature feature)) =
          (fun _ : ℝ => varianceFloorTerm
            (populationCovariance rows feature feature)) := by
        funext t
        exact congrArg varianceFloorTerm (congrFun hcov t)
      rw [htermfun]
      simpa [hfeature] using (hasDerivAt_const (0 : ℝ)
        (varianceFloorTerm (populationCovariance rows feature feature)))
  have hsum := HasDerivAt.fun_sum
    (fun feature (_ : feature ∈ Finset.univ) => hfeature feature)
  have hmean := hsum.div_const (D : ℝ)
  have hfun :
      (fun t => fullChannelVarianceLoss
        (coordinateRowsPath rows sample coordinate t)) =
      (fun t =>
        (∑ feature : Fin D, varianceFloorTerm
          (populationCovariance
            (coordinateRowsPath rows sample coordinate t) feature feature)) /
          (D : ℝ)) := by
    funext t
    rfl
  have hcoeff :
      (∑ feature : Fin D,
        if feature = coordinate then
          if 0 < varianceFloor - Real.sqrt (variance + varianceEpsilon) then
            -(varianceFloor - Real.sqrt (variance + varianceEpsilon)) /
              Real.sqrt (variance + varianceEpsilon) * dvariance
          else 0
        else 0) =
      if 0 < varianceFloor - Real.sqrt (variance + varianceEpsilon) then
        -(varianceFloor - Real.sqrt (variance + varianceEpsilon)) /
          Real.sqrt (variance + varianceEpsilon) * dvariance
      else 0 := by
    classical
    rw [Finset.sum_eq_single coordinate]
    · simp
    · intro feature _ hne
      simp [hne]
    · simp
  rw [hfun]
  convert hmean using 1
  · rw [hcoeff]
    by_cases hpositive : 0 < varianceFloor -
        Real.sqrt (variance + varianceEpsilon)
    · have hpositive_expanded :
          0 < varianceFloor - Real.sqrt
            (populationCovariance rows coordinate coordinate + varianceEpsilon) := by
        simpa [variance] using hpositive
      have hsqrt_lt : Real.sqrt
          (populationCovariance rows coordinate coordinate + varianceEpsilon) <
          varianceFloor := (sub_pos.mp hpositive_expanded)
      have hDne : (D : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hD)
      have hNne : (N : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hN)
      have hvariance_arg : 0 < variance + varianceEpsilon := by
        rw [← hvariance0]
        exact harg
      have hsqrt_ne : Real.sqrt (variance + varianceEpsilon) ≠ 0 :=
        (Real.sqrt_pos.2 hvariance_arg).ne'
      have hsqrt_ne_expanded : Real.sqrt
          (populationCovariance rows coordinate coordinate + varianceEpsilon) ≠ 0 := by
        simpa [variance] using hsqrt_ne
      simp [hpositive, hpositive_expanded]
      rw [hdvariance]
      field_simp [hDne, hNne, hsqrt_ne, hsqrt_ne_expanded]
      simp only [variance]
      ring_nf
    · have hpositive_expanded :
          ¬ 0 < varianceFloor - Real.sqrt
            (populationCovariance rows coordinate coordinate + varianceEpsilon) := by
        simpa [variance] using hpositive
      simp [variance, hpositive_expanded]

end

end AMA10.JepaAntiCollapseGradSpec
