module

import CoreStableDynamics
import Mathlib.Analysis.SpecialFunctions.Sigmoid
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Local directional derivatives and transpose identities for the CORE sparse
synaptic node/trace step. The finite message fan-in is eight, matching the
CORE graph. The equations are over real master parameters. At the exact
threshold kink `u = 0`, the rational positive-part drive is not classically
differentiable; the derivative theorem therefore states the active and
inactive open regions separately.

This file covers one event and one layer. It does not claim to unroll the
cross-event state recurrence or model BF16/OpenCL rounding.
-/

namespace AMA10.CoreSynapticDynamicsVJP

noncomputable section

open scoped BigOperators Topology

abbrev Vec (N : Nat) := Fin N → ℝ

def inner {N : Nat} (x y : Vec N) : ℝ :=
  ∑ i : Fin N, x i * y i

def sigmoidSlope (x : ℝ) : ℝ := Real.sigmoid x * (1 - Real.sigmoid x)

theorem hasDerivAt_real_sigmoid (x : ℝ) :
    HasDerivAt Real.sigmoid (sigmoidSlope x) x := by
  simpa [sigmoidSlope] using Real.hasDerivAt_sigmoid x

theorem sigmoid_vjp_identity (x dx cotangent : ℝ) :
    cotangent * (sigmoidSlope x * dx) =
      (sigmoidSlope x * cotangent) * dx := by ring

def positiveDrive (u : ℝ) : ℝ := 1 - (1 + max u 0)⁻¹

theorem hasDerivAt_positiveDrive_active (u : ℝ) (hu : 0 < u) :
    HasDerivAt positiveDrive ((1 + u)⁻¹ ^ 2) u := by
  have hpositive : Set.Ioi (0 : ℝ) ∈ 𝓝 u :=
    IsOpen.mem_nhds isOpen_Ioi (Set.mem_Ioi.mpr hu)
  have heq : (fun x : ℝ => positiveDrive x) =ᶠ[𝓝 u]
      (fun x => x / (1 + x)) := by
    filter_upwards [hpositive] with x hx
    change 0 < x at hx
    simp only [positiveDrive, max_eq_left (le_of_lt hx)]
    field_simp [show 1 + x ≠ 0 by linarith]
    ring
  have hden : HasDerivAt (fun x : ℝ => 1 + x) 1 u := by
    simpa [add_comm] using (hasDerivAt_id u).add_const 1
  have hquot := (hasDerivAt_id u).div hden (by positivity : 1 + u ≠ 0)
  have hquot' : HasDerivAt (fun x : ℝ => x / (1 + x))
      ((1 + u)⁻¹ ^ 2) u := by
    convert hquot using 1
    · ext x
      simp [id]
    · simp [id]
  exact hquot'.congr_of_eventuallyEq heq

theorem hasDerivAt_positiveDrive_inactive (u : ℝ) (hu : u < 0) :
    HasDerivAt positiveDrive 0 u := by
  have hnegative : Set.Iio (0 : ℝ) ∈ 𝓝 u :=
    IsOpen.mem_nhds isOpen_Iio (Set.mem_Iio.mpr hu)
  have heq : (fun x : ℝ => positiveDrive x) =ᶠ[𝓝 u]
      (fun _ => (0 : ℝ)) := by
    filter_upwards [hnegative] with x hx
    simp [positiveDrive, max_eq_right hx.le]
  exact (hasDerivAt_const u (0 : ℝ)).congr_of_eventuallyEq heq

def driveSlopeActive (u : ℝ) : ℝ := (1 + u)⁻¹ ^ 2

def activityStep (u leak message : ℝ) : ℝ :=
  (1 - Real.sigmoid leak) * positiveDrive u + Real.sigmoid leak * message

def activityStepJVP (drive driveDerivative leak message du dleak dmessage : ℝ) : ℝ :=
  (1 - Real.sigmoid leak) * driveDerivative * du +
    Real.sigmoid leak * dmessage +
    sigmoidSlope leak * (message - drive) * dleak

def activityDriveCotangent (leak cotangent : ℝ) : ℝ :=
  (1 - Real.sigmoid leak) * cotangent

def activityMessageCotangent (leak cotangent : ℝ) : ℝ :=
  Real.sigmoid leak * cotangent

def activityLeakCotangent (leak drive message cotangent : ℝ) : ℝ :=
  sigmoidSlope leak * (message - drive) * cotangent

theorem activity_step_vjp_pairing (drive leak message ddrive dleak dmessage
    cotangent driveSlope : ℝ) :
    cotangent * ((1 - Real.sigmoid leak) * driveSlope * ddrive +
      Real.sigmoid leak * dmessage +
      sigmoidSlope leak * (message - drive) * dleak) =
      ((1 - Real.sigmoid leak) * cotangent * driveSlope) * ddrive +
      (Real.sigmoid leak * cotangent) * dmessage +
      (sigmoidSlope leak * (message - drive) * cotangent) * dleak := by
  ring

theorem hasDerivAt_activityStep_path (u leak message du dleak dmessage : ℝ)
    (hu : 0 < u) :
    HasDerivAt
      (fun t : ℝ => activityStep (u + t * du) (leak + t * dleak)
        (message + t * dmessage))
      (activityStepJVP (positiveDrive u) (driveSlopeActive u) leak message
        du dleak dmessage) 0 := by
  have line (x dx : ℝ) : HasDerivAt (fun t : ℝ => x + t * dx) dx 0 := by
    have h := (hasDerivAt_id (0 : ℝ)).mul_const dx
    simpa [mul_comm] using h.const_add x
  have huPath := line u du
  have hlPath := line leak dleak
  have hmPath := line message dmessage
  have hdrive := HasDerivAt.comp_of_eq 0
    (hasDerivAt_positiveDrive_active u hu) huPath (by simp)
  have hsig := HasDerivAt.comp_of_eq 0
    (hasDerivAt_real_sigmoid leak) hlPath (by simp)
  have hleft := (HasDerivAt.const_sub 1 hsig).mul hdrive
  have hright := hsig.mul hmPath
  have hsum := hleft.add hright
  convert hsum using 1
  · ext t
    simp [activityStep, Function.comp_def]
  · simp [activityStepJVP, driveSlopeActive, sigmoidSlope]
    ring

/-! `softmaxMessageJVP` is the exact directional derivative of the sparse
softmax-weighted message. The centered logit term is the transpose-friendly
form used by the VJP. -/

def softmaxProbability8 (logits : Vec 8) (i : Fin 8) : ℝ :=
  Real.exp (logits i) / ∑ j : Fin 8, Real.exp (logits j)

def affinePath8 (values directions : Vec 8) (t : ℝ) : Vec 8 :=
  fun i => values i + t * directions i

def softmaxLogitMeanJVP8 (logits dLogits : Vec 8) : ℝ :=
  ∑ i : Fin 8, softmaxProbability8 logits i * dLogits i

def softmaxProbabilityJVP8 (logits dLogits : Vec 8) (i : Fin 8) : ℝ :=
  (Real.exp (logits i) * dLogits i *
      (∑ j : Fin 8, Real.exp (logits j)) -
    Real.exp (logits i) *
      (∑ j : Fin 8, Real.exp (logits j) * dLogits j)) /
    (∑ j : Fin 8, Real.exp (logits j)) ^ 2

def softmaxProbabilityPath8 (logits dLogits : Vec 8) (i : Fin 8)
    (t : ℝ) : ℝ :=
  Real.exp (logits i + t * dLogits i) /
    ∑ j : Fin 8, Real.exp (logits j + t * dLogits j)

theorem hasDerivAt_exp_affine (x dx : ℝ) :
    HasDerivAt (fun t : ℝ => Real.exp (x + t * dx))
      (Real.exp x * dx) 0 := by
  have hline : HasDerivAt (fun t : ℝ => x + t * dx) dx 0 := by
    have h := (hasDerivAt_id (0 : ℝ)).mul_const dx
    simpa [mul_comm] using h.const_add x
  have hexp := (Real.hasDerivAt_exp x).comp_of_eq 0 hline (by simp)
  simpa [Function.comp_def] using hexp

theorem hasDerivAt_softmaxProbabilityPath8
    (logits dLogits : Vec 8) (i : Fin 8) :
    HasDerivAt (softmaxProbabilityPath8 logits dLogits i)
      (softmaxProbabilityJVP8 logits dLogits i) 0 := by
  let denominator : ℝ := ∑ j : Fin 8, Real.exp (logits j)
  have hexp : ∀ j : Fin 8,
      HasDerivAt (fun t : ℝ => Real.exp (logits j + t * dLogits j))
        (Real.exp (logits j) * dLogits j) 0 := by
    intro j
    exact hasDerivAt_exp_affine (logits j) (dLogits j)
  have hden := HasDerivAt.sum (fun j (_ : j ∈ Finset.univ) => hexp j)
  have hdenPos : 0 < denominator := by
    dsimp [denominator]
    apply Finset.sum_pos
    · intro j hj
      exact Real.exp_pos (logits j)
    · exact ⟨⟨0, by decide⟩, Finset.mem_univ _⟩
  have hdenNe : (∑ j : Fin 8,
      (fun t : ℝ => Real.exp (logits j + t * dLogits j))) 0 ≠ 0 := by
    have h := hdenPos.ne'
    simpa [denominator] using h
  have hquot := (hexp i).div hden hdenNe
  have hresult : HasDerivAt
      (fun t : ℝ =>
        Real.exp (logits i + t * dLogits i) /
          (∑ j : Fin 8, Real.exp (logits j + t * dLogits j)))
      (softmaxProbabilityJVP8 logits dLogits i) 0 := by
    convert hquot using 1
    · rfl
    · simp [softmaxProbabilityJVP8]
  change HasDerivAt (softmaxProbabilityPath8 logits dLogits i)
    (softmaxProbabilityJVP8 logits dLogits i) 0
  exact hresult

theorem softmax_probability_jvp_centered8
    (logits dLogits : Vec 8) (i : Fin 8) :
    softmaxProbabilityJVP8 logits dLogits i =
      softmaxProbability8 logits i *
        (dLogits i - softmaxLogitMeanJVP8 logits dLogits) := by
  have hden : (∑ j : Fin 8, Real.exp (logits j)) ≠ 0 := by
    apply ne_of_gt
    apply Finset.sum_pos
    · intro j hj
      exact Real.exp_pos (logits j)
    · exact ⟨⟨0, by decide⟩, Finset.mem_univ _⟩
  have hmean :
      (∑ j : Fin 8, Real.exp (logits j)) *
        (∑ j : Fin 8, softmaxProbability8 logits j * dLogits j) =
        ∑ j : Fin 8, Real.exp (logits j) * dLogits j := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j hj
    unfold softmaxProbability8
    field_simp [hden]

  unfold softmaxProbabilityJVP8 softmaxProbability8 softmaxLogitMeanJVP8
  field_simp [hden]
  rw [← hmean]
  ring

def softmaxMessage8 (logits values : Vec 8) : ℝ :=
  ∑ i : Fin 8, softmaxProbability8 logits i * values i

def softmaxMessageJVP8 (logits dLogits values dValues : Vec 8) : ℝ :=
  (∑ i : Fin 8, softmaxProbability8 logits i * dValues i) +
    (∑ i : Fin 8,
      softmaxProbability8 logits i *
        (values i - softmaxMessage8 logits values) * dLogits i)

theorem softmax_message_logit_variation8
    (logits dLogits values : Vec 8) :
    (∑ i : Fin 8, softmaxProbabilityJVP8 logits dLogits i * values i) =
      ∑ i : Fin 8, softmaxProbability8 logits i *
        (values i - softmaxMessage8 logits values) * dLogits i := by
  rw [Finset.sum_congr rfl (fun i hi =>
    congrArg (fun x : ℝ => x * values i)
      (softmax_probability_jvp_centered8 logits dLogits i))]
  let p : Vec 8 := softmaxProbability8 logits
  let meanDirection : ℝ := ∑ i : Fin 8, p i * dLogits i
  let meanValue : ℝ := ∑ i : Fin 8, p i * values i
  have hleft :
      (∑ i : Fin 8, p i * (dLogits i - meanDirection) * values i) =
        (∑ i : Fin 8, p i * dLogits i * values i) -
          meanDirection * (∑ i : Fin 8, p i * values i) := by
    calc
      _ = ∑ i : Fin 8,
          (p i * dLogits i * values i - meanDirection * (p i * values i)) := by
            apply Finset.sum_congr rfl
            intro i hi
            ring
      _ = (∑ i : Fin 8, p i * dLogits i * values i) -
          ∑ i : Fin 8, meanDirection * (p i * values i) :=
            by rw [Finset.sum_sub_distrib]
      _ = _ := by rw [← Finset.mul_sum]
  have hright :
      (∑ i : Fin 8, p i * (values i - meanValue) * dLogits i) =
        (∑ i : Fin 8, p i * dLogits i * values i) -
          meanValue * (∑ i : Fin 8, p i * dLogits i) := by
    calc
      _ = ∑ i : Fin 8,
          (p i * values i * dLogits i - meanValue * (p i * dLogits i)) := by
            apply Finset.sum_congr rfl
            intro i hi
            ring
      _ = (∑ i : Fin 8, p i * values i * dLogits i) -
          ∑ i : Fin 8, meanValue * (p i * dLogits i) :=
            by rw [Finset.sum_sub_distrib]
      _ = _ := by
        rw [← Finset.mul_sum]
        congr 1
        apply Finset.sum_congr rfl
        intro i hi
        ring
  change (∑ i : Fin 8, p i * (dLogits i - meanDirection) * values i) =
    ∑ i : Fin 8, p i * (values i - meanValue) * dLogits i
  rw [hleft, hright]
  simp [meanDirection, meanValue]
  ring

def softmaxMessagePath8 (logits dLogits values dValues : Vec 8)
    (t : ℝ) : ℝ :=
  ∑ i : Fin 8,
    softmaxProbabilityPath8 logits dLogits i t * (values i + t * dValues i)

theorem hasDerivAt_softmaxMessagePath8
    (logits dLogits values dValues : Vec 8) :
    HasDerivAt (softmaxMessagePath8 logits dLogits values dValues)
      (softmaxMessageJVP8 logits dLogits values dValues) 0 := by
  have hterm : ∀ i : Fin 8,
      HasDerivAt (fun t : ℝ =>
        softmaxProbabilityPath8 logits dLogits i t * (values i + t * dValues i))
        (softmaxProbabilityJVP8 logits dLogits i * values i +
          softmaxProbability8 logits i * dValues i) 0 := by
    intro i
    have hp := hasDerivAt_softmaxProbabilityPath8 logits dLogits i
    have hv : HasDerivAt (fun t : ℝ => values i + t * dValues i)
        (dValues i) 0 := by
      have h := (hasDerivAt_id (0 : ℝ)).mul_const (dValues i)
      simpa [mul_comm] using h.const_add (values i)
    have h := hp.mul hv
    convert h using 1
    simp [softmaxProbabilityPath8, softmaxProbability8]
  have hsum := HasDerivAt.sum (fun i (_ : i ∈ Finset.univ) => hterm i)
  have hderiv :
      (∑ i : Fin 8, (
        softmaxProbabilityJVP8 logits dLogits i * values i +
          softmaxProbability8 logits i * dValues i)) =
      softmaxMessageJVP8 logits dLogits values dValues := by
    rw [Finset.sum_add_distrib]
    rw [softmax_message_logit_variation8]
    unfold softmaxMessageJVP8
    ring
  convert hsum using 1
  · rfl
  · exact hderiv.symm

def softmaxValueVJP8 (logits : Vec 8) (cotangent : ℝ) : Vec 8 :=
  fun i => softmaxProbability8 logits i * cotangent

def softmaxLogitVJP8 (logits values : Vec 8) (cotangent : ℝ) : Vec 8 :=
  fun i => softmaxProbability8 logits i *
    (values i - softmaxMessage8 logits values) * cotangent

theorem softmax_message_vjp_pairing8 (logits dLogits values dValues : Vec 8)
    (cotangent : ℝ) :
    cotangent * softmaxMessageJVP8 logits dLogits values dValues =
      inner (softmaxValueVJP8 logits cotangent) dValues +
        inner (softmaxLogitVJP8 logits values cotangent) dLogits := by
  unfold softmaxMessageJVP8 softmaxValueVJP8 softmaxLogitVJP8 inner
  rw [mul_add, Finset.mul_sum, Finset.mul_sum]
  congr 1
  · apply Finset.sum_congr rfl
    intro i hi
    ring
  · apply Finset.sum_congr rfl
    intro i hi
    ring

def edgeLogitJVP (fastGain slowGain fast slow queryGain query
    dBase dFastGain dSlowGain dFast dSlow dQueryGain dQuery : ℝ) : ℝ :=
  dBase + dFastGain * fast + fastGain * dFast +
    dSlowGain * slow + slowGain * dSlow +
    dQueryGain * query + queryGain * dQuery

theorem edge_logit_vjp_pairing (fastGain slowGain fast slow queryGain query
    dBase dFastGain dSlowGain dFast dSlow dQueryGain dQuery cotangent : ℝ) :
    cotangent * edgeLogitJVP fastGain slowGain fast slow queryGain query
      dBase dFastGain dSlowGain dFast dSlow dQueryGain dQuery =
      cotangent * dBase + (cotangent * fast) * dFastGain +
        (cotangent * fastGain) * dFast + (cotangent * slow) * dSlowGain +
        (cotangent * slowGain) * dSlow + (cotangent * query) * dQueryGain +
        (cotangent * queryGain) * dQuery := by
  unfold edgeLogitJVP
  ring

def traceEligibility (pre post base : ℝ) : ℝ :=
  pre * (post - Real.tanh (base * pre))

def tanhSlope (x : ℝ) : ℝ := 1 - Real.tanh x ^ 2

theorem hasDerivAt_real_tanh (x : ℝ) :
    HasDerivAt Real.tanh (tanhSlope x) x := by
  have hcosh : Real.cosh x ≠ 0 := (Real.cosh_pos x).ne'
  have hquot := (Real.hasDerivAt_sinh x).div
    (Real.hasDerivAt_cosh x) hcosh
  convert hquot using 1
  · funext y
    exact Real.tanh_eq_sinh_div_cosh y
  · rw [tanhSlope, Real.tanh_eq_sinh_div_cosh]
    field_simp

def traceEligibilityJVP (pre post base dPre dPost dBase : ℝ) : ℝ :=
  (post - Real.tanh (base * pre)) * dPre + pre * dPost -
    pre * tanhSlope (base * pre) * (pre * dBase + base * dPre)

def traceEligibilityVJPPre (pre post base cotangent : ℝ) : ℝ :=
  cotangent * (post - Real.tanh (base * pre) -
    pre * base * tanhSlope (base * pre))

def traceEligibilityVJPPost (pre cotangent : ℝ) : ℝ := cotangent * pre

def traceEligibilityVJPBase (pre base cotangent : ℝ) : ℝ :=
  -(cotangent * pre ^ 2 * tanhSlope (base * pre))

theorem trace_eligibility_vjp_pairing (pre post base dPre dPost dBase
    cotangent : ℝ) :
    cotangent * traceEligibilityJVP pre post base dPre dPost dBase =
      traceEligibilityVJPPre pre post base cotangent * dPre +
        traceEligibilityVJPPost pre cotangent * dPost +
        traceEligibilityVJPBase pre base cotangent * dBase := by
  unfold traceEligibilityJVP traceEligibilityVJPPre
    traceEligibilityVJPPost traceEligibilityVJPBase
  ring

theorem hasDerivAt_traceEligibility_pre (pre post base : ℝ) :
    HasDerivAt (fun x : ℝ => traceEligibility x post base)
      (traceEligibilityVJPPre pre post base 1) pre := by
  have hmul : HasDerivAt (fun x : ℝ => base * x) base pre := by
    simpa using (HasDerivAt.const_mul base (hasDerivAt_id pre))
  have htanh := (hasDerivAt_real_tanh (base * pre)).comp pre hmul
  have herr := (HasDerivAt.const_sub post htanh)
  have hprod := (hasDerivAt_id pre).mul herr
  convert hprod using 1
  · ext x
    simp [traceEligibility]
  · simp [traceEligibilityVJPPre, tanhSlope]
    ring

def traceFastNext (rho old eligibility : ℝ) : ℝ :=
  rho * old + (1 - rho) * eligibility

def traceSlowNext (rho old nextFast : ℝ) : ℝ :=
  rho * old + (1 - rho) * nextFast

def traceFastJVP (rho old eligibility dRho dOld dEligibility : ℝ) : ℝ :=
  rho * dOld + (1 - rho) * dEligibility + dRho * (old - eligibility)

def traceSlowJVP (rho old nextFast dRho dOld dNextFast : ℝ) : ℝ :=
  rho * dOld + (1 - rho) * dNextFast + dRho * (old - nextFast)

def traceFastVJPOld (rho cotangent : ℝ) : ℝ := rho * cotangent
def traceFastVJPEligibility (rho cotangent : ℝ) : ℝ := (1 - rho) * cotangent
def traceFastVJPRho (old eligibility cotangent : ℝ) : ℝ :=
  (old - eligibility) * cotangent

def traceSlowVJPOld (rho cotangent : ℝ) : ℝ := rho * cotangent
def traceSlowVJPNextFast (rho cotangent : ℝ) : ℝ := (1 - rho) * cotangent
def traceSlowVJPRho (old nextFast cotangent : ℝ) : ℝ :=
  (old - nextFast) * cotangent

theorem trace_fast_vjp_pairing (rho old eligibility dRho dOld dEligibility
    cotangent : ℝ) :
    cotangent * traceFastJVP rho old eligibility dRho dOld dEligibility =
      traceFastVJPOld rho cotangent * dOld +
        traceFastVJPEligibility rho cotangent * dEligibility +
        traceFastVJPRho old eligibility cotangent * dRho := by
  unfold traceFastJVP traceFastVJPOld traceFastVJPEligibility traceFastVJPRho
  ring

theorem trace_slow_vjp_pairing (rho old nextFast dRho dOld dNextFast
    cotangent : ℝ) :
    cotangent * traceSlowJVP rho old nextFast dRho dOld dNextFast =
      traceSlowVJPOld rho cotangent * dOld +
        traceSlowVJPNextFast rho cotangent * dNextFast +
        traceSlowVJPRho old nextFast cotangent * dRho := by
  unfold traceSlowJVP traceSlowVJPOld traceSlowVJPNextFast traceSlowVJPRho
  ring

def tracePairJVP (rhoFast rhoSlow oldFast oldSlow eligibility
    dRhoFast dRhoSlow dOldFast dOldSlow dEligibility : ℝ) : ℝ × ℝ :=
  let dFast := traceFastJVP rhoFast oldFast eligibility
    dRhoFast dOldFast dEligibility
  (dFast,
    traceSlowJVP rhoSlow oldSlow (traceFastNext rhoFast oldFast eligibility)
      dRhoSlow dOldSlow dFast)

def tracePairFastCotangent (rhoSlow cotangentFast cotangentSlow : ℝ) : ℝ :=
  cotangentFast + (1 - rhoSlow) * cotangentSlow

def tracePairEligibilityVJP (rhoFast rhoSlow cotangentFast cotangentSlow : ℝ) : ℝ :=
  (1 - rhoFast) * tracePairFastCotangent rhoSlow cotangentFast cotangentSlow

def tracePairOldFastVJP (rhoFast rhoSlow cotangentFast cotangentSlow : ℝ) : ℝ :=
  rhoFast * tracePairFastCotangent rhoSlow cotangentFast cotangentSlow

def tracePairRhoFastVJP (rhoSlow oldFast eligibility cotangentFast
    cotangentSlow : ℝ) : ℝ :=
  (oldFast - eligibility) *
    tracePairFastCotangent rhoSlow cotangentFast cotangentSlow

def tracePairOldSlowVJP (rhoSlow cotangentSlow : ℝ) : ℝ :=
  rhoSlow * cotangentSlow

def tracePairRhoSlowVJP (oldSlow nextFast cotangentSlow : ℝ) : ℝ :=
  (oldSlow - nextFast) * cotangentSlow

theorem trace_pair_vjp_pairing (rhoFast rhoSlow oldFast oldSlow eligibility
    dRhoFast dRhoSlow dOldFast dOldSlow dEligibility
    cotangentFast cotangentSlow : ℝ) :
    cotangentFast * (tracePairJVP rhoFast rhoSlow oldFast oldSlow eligibility
      dRhoFast dRhoSlow dOldFast dOldSlow dEligibility).1 +
    cotangentSlow * (tracePairJVP rhoFast rhoSlow oldFast oldSlow eligibility
      dRhoFast dRhoSlow dOldFast dOldSlow dEligibility).2 =
      tracePairEligibilityVJP rhoFast rhoSlow cotangentFast cotangentSlow *
          dEligibility +
        tracePairOldFastVJP rhoFast rhoSlow cotangentFast cotangentSlow *
          dOldFast +
        tracePairRhoFastVJP rhoSlow oldFast eligibility cotangentFast
          cotangentSlow * dRhoFast +
        tracePairOldSlowVJP rhoSlow cotangentSlow * dOldSlow +
        tracePairRhoSlowVJP oldSlow
          (traceFastNext rhoFast oldFast eligibility) cotangentSlow * dRhoSlow := by
  simp only [tracePairJVP, tracePairFastCotangent, tracePairEligibilityVJP,
    tracePairOldFastVJP, tracePairRhoFastVJP, tracePairOldSlowVJP,
    tracePairRhoSlowVJP, traceFastNext, traceSlowJVP, traceFastJVP]
  ring

end

end AMA10.CoreSynapticDynamicsVJP
