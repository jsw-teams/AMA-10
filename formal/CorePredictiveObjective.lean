module

import AMA10Formal
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Asymptotics.Lemmas
import Mathlib.Topology.Basic

/-!
Mathematical objective for CORE's shared synaptic state predictor. A context
latent is advanced repeatedly by one modality-conditioned state transition;
at each horizon it is compared with a future EMA-encoder latent held fixed for
the predictor gradient. A population-variance floor on online context latents
assigns a measurable positive cost to exact batch collapse.

This is an equation-level specification. It does not establish that training
converges, that the C/OpenCL implementation refines these reals, or that the
resulting representations have useful semantics.
-/

namespace AMA10.CorePredictiveObjective

noncomputable section

open scoped Topology
open Asymptotics

open scoped BigOperators

abbrev Latent (D : Nat) := Fin D → ℝ

inductive Modality where
  | text
  | image
  | audio
  /-- Physical sensor and video-derived state events share the fourth stem. -/
  | physicalState
  deriving DecidableEq

def emaUpdate (decay targetOnline online : ℝ) : ℝ :=
  decay * targetOnline + (1 - decay) * online

theorem ema_update_preserves_interval
    (decay old online lower upper : ℝ)
    (hdecayLow : 0 ≤ decay) (hdecayHigh : decay ≤ 1)
    (holdLow : lower ≤ old) (holdHigh : old ≤ upper)
    (honlineLow : lower ≤ online) (honlineHigh : online ≤ upper) :
    lower ≤ emaUpdate decay old online ∧ emaUpdate decay old online ≤ upper := by
  have hother : 0 ≤ 1 - decay := by linarith
  constructor
  · have h1 := mul_le_mul_of_nonneg_left holdLow hdecayLow
    have h2 := mul_le_mul_of_nonneg_left honlineLow hother
    unfold emaUpdate
    nlinarith
  · have h1 := mul_le_mul_of_nonneg_left holdHigh hdecayLow
    have h2 := mul_le_mul_of_nonneg_left honlineHigh hother
    unfold emaUpdate
    nlinarith

def rollout {D : Nat} (advance : Latent D → Latent D) :
    Nat → Latent D → Latent D
  | 0, state => state
  | steps + 1, state => advance (rollout advance steps state)

theorem rollout_composes_horizons {D : Nat}
    (advance : Latent D → Latent D) (first second : Nat) (state : Latent D) :
    rollout advance (first + second) state =
      rollout advance second (rollout advance first state) := by
  induction second with
  | zero => simp [rollout]
  | succ second ih =>
      simp only [rollout]
      exact congrArg advance ih

def squaredResidual (prediction target : ℝ) : ℝ :=
  (prediction - target) ^ 2

def fullResidualDirectionalCoefficient
    (prediction target predictionTangent targetTangent : ℝ) : ℝ :=
  2 * (prediction - target) * (predictionTangent - targetTangent)

def detachedResidualDirectionalCoefficient
    (prediction target predictionTangent : ℝ) : ℝ :=
  fullResidualDirectionalCoefficient prediction target predictionTangent 0

theorem detached_target_gradient_is_zero_directly
    (prediction target predictionTangent : ℝ) :
    detachedResidualDirectionalCoefficient prediction target predictionTangent =
      2 * (prediction - target) * predictionTangent := by
  simp [detachedResidualDirectionalCoefficient, fullResidualDirectionalCoefficient]

theorem stopped_target_path_expansion
    (prediction target predictionTangent epsilon : ℝ) :
    squaredResidual (prediction + epsilon * predictionTangent) target -
        squaredResidual prediction target =
      epsilon * (2 * (prediction - target) * predictionTangent) +
        epsilon ^ 2 * predictionTangent ^ 2 := by
  unfold squaredResidual
  ring

structure HorizonWeights (H : Nat) where
  value : Fin H → ℝ
  nonnegative : ∀ h, 0 ≤ value h
  normalized : ∑ h : Fin H, value h = 1

abbrev FutureLatents (B H D : Nat) := Fin B → Fin H → Latent D
abbrev FutureModalities (B H : Nat) := Fin B → Fin H → Modality
abbrev FutureQueries (B H : Nat) := Fin B → Fin H → Latent 32

def mean {N : Nat} (values : Fin N → ℝ) : ℝ := AMA10.finiteMean values

def horizonLoss {B H D : Nat}
    (advance : Modality → Latent 32 → Latent D → Latent D)
    (onlineContext : Fin B → Latent D)
    (futureTarget : FutureLatents B H D)
    (targetModality : FutureModalities B H)
    (targetQuery : FutureQueries B H) (horizon : Fin H) : ℝ :=
  mean (fun b => mean (fun d =>
    squaredResidual
      (rollout (advance (targetModality b horizon) (targetQuery b horizon))
        (horizon.val + 1)
        (onlineContext b) d)
      (futureTarget b horizon d)))

def multiHorizonPredictionLoss {B H D : Nat}
    (weights : HorizonWeights H)
    (advance : Modality → Latent 32 → Latent D → Latent D)
    (onlineContext : Fin B → Latent D)
    (futureTarget : FutureLatents B H D)
    (targetModality : FutureModalities B H)
    (targetQuery : FutureQueries B H) : ℝ :=
  ∑ h : Fin H, weights.value h *
    horizonLoss advance onlineContext futureTarget targetModality targetQuery h

theorem horizon_loss_nonnegative {B H D : Nat}
    (advance : Modality → Latent 32 → Latent D → Latent D)
    (onlineContext : Fin B → Latent D)
    (futureTarget : FutureLatents B H D)
    (targetModality : FutureModalities B H)
    (targetQuery : FutureQueries B H) (horizon : Fin H) :
    0 ≤ horizonLoss advance onlineContext futureTarget targetModality
      targetQuery horizon := by
  unfold horizonLoss mean
  apply AMA10.finite_mean_nonneg
  intro b
  apply AMA10.finite_mean_nonneg
  intro d
  exact sq_nonneg _

theorem multi_horizon_loss_nonnegative {B H D : Nat}
    (weights : HorizonWeights H)
    (advance : Modality → Latent 32 → Latent D → Latent D)
    (onlineContext : Fin B → Latent D)
    (futureTarget : FutureLatents B H D)
    (targetModality : FutureModalities B H)
    (targetQuery : FutureQueries B H) :
    0 ≤ multiHorizonPredictionLoss weights advance onlineContext
      futureTarget targetModality targetQuery := by
  unfold multiHorizonPredictionLoss
  apply Finset.sum_nonneg
  intro h _
  exact mul_nonneg (weights.nonnegative h)
    (horizon_loss_nonnegative advance onlineContext futureTarget
      targetModality targetQuery h)

def coordinateVariance {B D : Nat}
    (onlineContext : Fin B → Latent D) (coordinate : Fin D) : ℝ :=
  mean (fun b =>
    (onlineContext b coordinate - mean (fun i => onlineContext i coordinate)) ^ 2)

def varianceBarrier (floor variance : ℝ) : ℝ :=
  (max 0 (floor - variance)) ^ 2

def collapseGuard {B D : Nat} (floor : ℝ)
    (onlineContext : Fin B → Latent D) : ℝ :=
  mean (fun d => varianceBarrier floor (coordinateVariance onlineContext d))

def corePredictiveObjective {B H D : Nat}
    (weights : HorizonWeights H) (floor : ℝ)
    (advance : Modality → Latent 32 → Latent D → Latent D)
    (onlineContext : Fin B → Latent D)
    (futureTarget : FutureLatents B H D)
    (targetModality : FutureModalities B H)
    (targetQuery : FutureQueries B H) : ℝ :=
  multiHorizonPredictionLoss weights advance onlineContext futureTarget
    targetModality targetQuery +
    (1 / 4 : ℝ) * collapseGuard floor onlineContext

theorem coordinate_variance_nonnegative {B D : Nat}
    (onlineContext : Fin B → Latent D) (coordinate : Fin D) :
    0 ≤ coordinateVariance onlineContext coordinate := by
  unfold coordinateVariance mean
  apply AMA10.finite_mean_nonneg
  intro b
  exact sq_nonneg _

theorem collapse_guard_nonnegative {B D : Nat}
    (floor : ℝ) (onlineContext : Fin B → Latent D) :
    0 ≤ collapseGuard floor onlineContext := by
  unfold collapseGuard varianceBarrier
  apply AMA10.finite_mean_nonneg
  intro d
  exact sq_nonneg _

theorem coordinate_variance_zero_for_constant_batch {B D : Nat}
    (hB : 0 < B) (onlineContext : Fin B → Latent D)
    (constant : ℝ) (coordinate : Fin D)
    (hconstant : ∀ b, onlineContext b coordinate = constant) :
    coordinateVariance onlineContext coordinate = 0 := by
  have hmean : AMA10.finiteMean (fun b => onlineContext b coordinate) = constant :=
    AMA10.finite_mean_of_constant B hB constant
      (fun b => onlineContext b coordinate) hconstant
  unfold coordinateVariance mean
  rw [hmean]
  apply AMA10.finite_mean_of_constant B hB 0
  intro b
  rw [hconstant b]
  simp

theorem collapse_guard_exact_at_constant_batch {B D : Nat}
    (hB : 0 < B) (hD : 0 < D) (floor : ℝ) (hfloor : 0 < floor)
    (onlineContext : Fin B → Latent D)
    (hconstant : ∀ b₁ b₂ d, onlineContext b₁ d = onlineContext b₂ d) :
    collapseGuard floor onlineContext = floor ^ 2 := by
  unfold collapseGuard
  apply AMA10.finite_mean_of_constant D hD (floor ^ 2)
  intro d
  have hvar : coordinateVariance onlineContext d = 0 :=
    coordinate_variance_zero_for_constant_batch hB onlineContext
      (onlineContext ⟨0, hB⟩ d) d (fun b => hconstant b ⟨0, hB⟩ d)
  rw [hvar]
  unfold varianceBarrier
  rw [sub_zero]
  rw [max_eq_right (le_of_lt hfloor)]

theorem core_objective_nonnegative {B H D : Nat}
    (weights : HorizonWeights H) (floor : ℝ)
    (advance : Modality → Latent 32 → Latent D → Latent D)
    (onlineContext : Fin B → Latent D)
    (futureTarget : FutureLatents B H D)
    (targetModality : FutureModalities B H)
    (targetQuery : FutureQueries B H) :
    0 ≤ corePredictiveObjective weights floor advance onlineContext
      futureTarget targetModality targetQuery := by
  unfold corePredictiveObjective
  have hpred := multi_horizon_loss_nonnegative weights advance onlineContext
    futureTarget targetModality targetQuery
  have hguard := collapse_guard_nonnegative floor onlineContext
  nlinarith [mul_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 4) hguard]

theorem core_objective_positive_at_exact_collapse {B H D : Nat}
    (hB : 0 < B) (hD : 0 < D)
    (weights : HorizonWeights H) (floor : ℝ) (hfloor : 0 < floor)
    (advance : Modality → Latent 32 → Latent D → Latent D)
    (onlineContext : Fin B → Latent D)
    (futureTarget : FutureLatents B H D)
    (targetModality : FutureModalities B H)
    (targetQuery : FutureQueries B H)
    (hconstant : ∀ b₁ b₂ d, onlineContext b₁ d = onlineContext b₂ d) :
    0 < corePredictiveObjective weights floor advance onlineContext
      futureTarget targetModality targetQuery := by
  unfold corePredictiveObjective
  have hpred := multi_horizon_loss_nonnegative weights advance onlineContext
    futureTarget targetModality targetQuery
  rw [collapse_guard_exact_at_constant_batch hB hD floor hfloor onlineContext hconstant]
  nlinarith [sq_pos_of_pos hfloor]

end

end AMA10.CorePredictiveObjective

namespace AMA10.CorePredictiveObjective

noncomputable section

open scoped BigOperators

private lemma mean_add_of_pos {N : Nat} (_hN : 0 < N)
    (x y : Fin N → ℝ) :
    mean (fun i => x i + y i) = mean x + mean y := by
  unfold mean AMA10.finiteMean
  rw [Finset.sum_add_distrib]
  ring

private lemma mean_sub_of_pos {N : Nat} (_hN : 0 < N)
    (x y : Fin N → ℝ) :
    mean (fun i => x i - y i) = mean x - mean y := by
  unfold mean AMA10.finiteMean
  rw [Finset.sum_sub_distrib]
  ring

private lemma mean_const_of_pos {N : Nat} (hN : 0 < N) (c : ℝ) :
    mean (fun _ : Fin N => c) = c := by
  exact AMA10.finite_mean_of_constant N hN c _ (fun _ => rfl)

private lemma mean_mul_const_of_pos {N : Nat} (_hN : 0 < N)
    (c : ℝ) (x : Fin N → ℝ) :
    mean (fun i => c * x i) = c * mean x := by
  unfold mean AMA10.finiteMean
  rw [← Finset.mul_sum]
  ring

private lemma mean_sq_centered_eq_raw {N : Nat} (hN : 0 < N)
    (x : Fin N → ℝ) :
    mean (fun i => (x i - mean x) ^ 2) =
      mean (fun i => x i ^ 2) - (mean x) ^ 2 := by
  let μ := mean x
  have hsecond :
      mean (fun i => (x i - μ) ^ 2) =
        mean (fun i => x i ^ 2) - 2 * μ * mean x + μ ^ 2 := by
    calc
      mean (fun i => (x i - μ) ^ 2) =
          mean (fun i => x i ^ 2 - 2 * μ * x i + μ ^ 2) := by
            congr 1
            funext i
            ring
      _ = mean (fun i => x i ^ 2) -
          mean (fun i => 2 * μ * x i) + mean (fun _ : Fin N => μ ^ 2) := by
            rw [mean_add_of_pos hN, mean_sub_of_pos hN]
      _ = mean (fun i => x i ^ 2) - 2 * μ * mean x + μ ^ 2 := by
            rw [mean_mul_const_of_pos hN (2 * μ) x,
              mean_const_of_pos hN]
  rw [hsecond]
  simp only [μ]
  ring

end

end AMA10.CorePredictiveObjective

namespace AMA10.CorePredictiveObjective

noncomputable section

open scoped Topology
open Asymptotics

private theorem hasDerivAt_hingeSquare (z : ℝ) :
    HasDerivAt (fun x : ℝ => (max 0 x) ^ 2)
      (if 0 < z then 2 * z else 0) z := by
  by_cases hzPos : 0 < z
  · have heq : (fun x : ℝ => (max 0 x) ^ 2) =ᶠ[𝓝 z] (fun x => x ^ 2) := by
      filter_upwards [Ioi_mem_nhds hzPos] with x hx
      simp [max_eq_right (le_of_lt hx)]
    simpa [hzPos] using (hasDerivAt_pow 2 z).congr_of_eventuallyEq heq
  · by_cases hzNeg : z < 0
    · have heq : (fun x : ℝ => (max 0 x) ^ 2) =ᶠ[𝓝 z] (fun _ => 0) := by
        filter_upwards [Iio_mem_nhds hzNeg] with x hx
        simp [max_eq_left (le_of_lt hx)]
      simpa [hzPos] using (hasDerivAt_const z (0 : ℝ)).congr_of_eventuallyEq heq
    · have hzZero : z = 0 := le_antisymm (le_of_not_gt hzPos) (le_of_not_gt hzNeg)
      subst z
      rw [hasDerivAt_iff_isLittleO]
      have hbound :
          (fun x : ℝ => (max 0 x) ^ 2) =O[𝓝 0] (fun x => x ^ 2) := by
        apply IsBigO.of_bound'
        filter_upwards [] with x
        rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_pow, abs_pow]
        have hm : 0 ≤ max 0 x := le_max_left _ _
        have hmle : max 0 x ≤ |x| := max_le (abs_nonneg x) (le_abs_self x)
        rw [abs_of_nonneg hm]
        nlinarith [sq_nonneg (|x| - max 0 x)]
      have hpow : (fun x : ℝ => x ^ 2) =o[𝓝 0] (fun x => x) :=
        isLittleO_pow_id (by norm_num : 1 < 2)
      simpa using hbound.trans_isLittleO hpow

private def oneSamplePerturb {B : Nat} (x : Fin B → ℝ)
    (sample : Fin B) (t : ℝ) : Fin B → ℝ :=
  fun b => x b + if b = sample then t else 0

private lemma mean_oneSamplePerturb {B : Nat} (hB : 0 < B)
    (x : Fin B → ℝ) (sample : Fin B) (t : ℝ) :
    mean (oneSamplePerturb x sample t) = mean x + t / (B : ℝ) := by
  have hsum : (∑ b : Fin B, if b = sample then t else 0) = t := by
    classical
    simp
  unfold mean AMA10.finiteMean oneSamplePerturb
  rw [Finset.sum_add_distrib, hsum]
  have hBne : (B : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hB)
  field_simp

private lemma mean_sq_oneSamplePerturb {B : Nat} (hB : 0 < B)
    (x : Fin B → ℝ) (sample : Fin B) (t : ℝ) :
    mean (fun b => (oneSamplePerturb x sample t b) ^ 2) =
      mean (fun b => x b ^ 2) + (2 * t * x sample + t ^ 2) / (B : ℝ) := by
  have hsum :
      (∑ b : Fin B, if b = sample then 2 * t * x b + t ^ 2 else 0) =
        2 * t * x sample + t ^ 2 := by
    classical
    simp
  have hpoint : ∀ b : Fin B,
      oneSamplePerturb x sample t b ^ 2 =
        x b ^ 2 + (if b = sample then 2 * t * x b + t ^ 2 else 0) := by
    intro b
    by_cases hb : b = sample
    · subst b
      simp [oneSamplePerturb]
      ring
    · simp [oneSamplePerturb, hb]
  unfold mean AMA10.finiteMean
  have hsumExpansion :
      (∑ b : Fin B, oneSamplePerturb x sample t b ^ 2) =
        (∑ b : Fin B, x b ^ 2) +
          ∑ b : Fin B, (if b = sample then 2 * t * x b + t ^ 2 else 0) := by
    calc
      (∑ b : Fin B, oneSamplePerturb x sample t b ^ 2) =
          ∑ b : Fin B, (x b ^ 2 +
            (if b = sample then 2 * t * x b + t ^ 2 else 0)) :=
              Finset.sum_congr rfl (fun b _ => hpoint b)
      _ = _ := Finset.sum_add_distrib
  rw [hsumExpansion]
  rw [hsum]
  have hBne : (B : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hB)
  field_simp

private lemma populationVariance_oneSamplePerturb {B : Nat} (hB : 0 < B)
    (x : Fin B → ℝ) (sample : Fin B) (t : ℝ) :
    mean (fun b => (oneSamplePerturb x sample t b -
        mean (oneSamplePerturb x sample t)) ^ 2) =
      mean (fun b => (x b - mean x) ^ 2) +
        (2 * t * (x sample - mean x)) / (B : ℝ) +
        t ^ 2 * ((B : ℝ) - 1) / (B : ℝ) ^ 2 := by
  have hbase := mean_sq_centered_eq_raw hB x
  have hpert := mean_sq_centered_eq_raw hB (oneSamplePerturb x sample t)
  rw [hpert, hbase, mean_oneSamplePerturb hB x sample t,
    mean_sq_oneSamplePerturb hB x sample t]
  have hBne : (B : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hB)
  field_simp
  ring

def oneSampleVariancePath {B : Nat} (x : Fin B → ℝ)
    (sample : Fin B) (t : ℝ) : ℝ :=
  mean (fun b => (oneSamplePerturb x sample t b -
    mean (oneSamplePerturb x sample t)) ^ 2)

def oneSampleVariancePenaltyPath {B D : Nat}
    (floor : ℝ) (x : Fin B → ℝ) (sample : Fin B) (t : ℝ) : ℝ :=
  (1 / 4 : ℝ) * varianceBarrier floor (oneSampleVariancePath x sample t) /
    (D : ℝ)

private theorem hasDerivAt_oneSampleVariancePath {B : Nat} (hB : 0 < B)
    (x : Fin B → ℝ) (sample : Fin B) :
    HasDerivAt (oneSampleVariancePath x sample)
      (2 * (x sample - mean x) / (B : ℝ)) 0 := by
  let v := mean (fun b => (x b - mean x) ^ 2)
  let a := 2 * (x sample - mean x) / (B : ℝ)
  let c := ((B : ℝ) - 1) / (B : ℝ) ^ 2
  have hBne : (B : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hB)
  have hid : HasDerivAt (fun t : ℝ => t) 1 0 := hasDerivAt_id 0
  have hsquare : HasDerivAt (fun t : ℝ => t ^ 2) 0 0 := by
    have h := hid.pow 2
    have hf : (fun t : ℝ => t) ^ 2 = (fun t => t ^ 2) := by
      funext t
      simp [pow_two]
    rw [hf] at h
    simpa using h
  have hlinear : HasDerivAt (fun t : ℝ => a * t) a 0 := by
    simpa using (HasDerivAt.const_mul a hid)
  have hquadratic : HasDerivAt (fun t : ℝ => c * t ^ 2) 0 0 := by
    simpa using (HasDerivAt.const_mul c hsquare)
  have hpoly : HasDerivAt (fun t : ℝ => v + a * t + c * t ^ 2) a 0 := by
    have hleft := HasDerivAt.add (hasDerivAt_const 0 v) hlinear
    have hsum := HasDerivAt.add hleft hquadratic
    have hf : (fun t : ℝ => v + a * t + c * t ^ 2) =
        ((fun _ : ℝ => v) + (fun t => a * t)) + (fun t => c * t ^ 2) := by
      funext t
      simp only [Pi.add_apply]
    rw [hf]
    convert hsum using 1
    ring
  have heq : (fun t : ℝ => oneSampleVariancePath x sample t) =ᶠ[𝓝 0]
      (fun t => v + a * t + c * t ^ 2) := by
    filter_upwards [] with t
    dsimp [oneSampleVariancePath, v, a, c]
    rw [populationVariance_oneSamplePerturb hB x sample t]
    field_simp
  have hresult := hpoly.congr_of_eventuallyEq heq
  simpa [a] using hresult

theorem oneSampleVariancePenaltyPath_derivative_active
    {B D : Nat} (hB : 0 < B) (hD : 0 < D)
    (floor : ℝ) (x : Fin B → ℝ) (sample : Fin B)
    (hactive : 0 < floor - mean (fun b => (x b - mean x) ^ 2)) :
    HasDerivAt (oneSampleVariancePenaltyPath (D := D) floor x sample)
      (-(floor - mean (fun b => (x b - mean x) ^ 2)) *
        (x sample - mean x) / ((B : ℝ) * (D : ℝ))) 0 := by
  let v := mean (fun b => (x b - mean x) ^ 2)
  have hvar := hasDerivAt_oneSampleVariancePath hB x sample
  have hq : HasDerivAt (fun t : ℝ => floor - oneSampleVariancePath x sample t)
      (-(2 * (x sample - mean x) / (B : ℝ))) 0 := by
    have h := HasDerivAt.sub (hasDerivAt_const 0 floor) hvar
    have hf : (fun t : ℝ => floor) - oneSampleVariancePath x sample =
        (fun t => floor - oneSampleVariancePath x sample t) := by
      funext t
      rfl
    rw [hf] at h
    simpa using h
  have hvarzero : oneSampleVariancePath x sample 0 = v := by
    rw [oneSampleVariancePath, populationVariance_oneSamplePerturb hB x sample 0]
    simp [v]
  have hqval : floor - oneSampleVariancePath x sample 0 = floor - v := by
    rw [hvarzero]
  have hhinge := hasDerivAt_hingeSquare (floor - v)
  have hhinge' : HasDerivAt (fun z : ℝ => (max 0 z) ^ 2)
      (if 0 < floor - v then 2 * (floor - v) else 0)
      (floor - oneSampleVariancePath x sample 0) := by
    rw [hqval]
    exact hhinge
  have hcomp := hhinge'.comp 0 hq
  have hscaled :=
    (HasDerivAt.const_mul (1 / 4 : ℝ) hcomp).div_const (D : ℝ)
  have hBne : (B : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hB)
  have hDne : (D : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hD)
  simp only [Function.comp_apply, ite_eq_left hactive, v] at hscaled
  unfold oneSampleVariancePenaltyPath varianceBarrier
  convert hscaled using 1
  · field_simp [hBne, hDne]
    ring

/-- The inactive and boundary hinge branch has zero gradient. This includes
the exact `deficit = 0` boundary used by the C `fmax(0, floor - variance)`.
The path fixes the batch mean definition and perturbs only one sample at one
feature coordinate. -/
theorem oneSampleVariancePenaltyPath_derivative_zero
    {B D : Nat} (hB : 0 < B) (_hD : 0 < D)
    (floor : ℝ) (x : Fin B → ℝ) (sample : Fin B)
    (hinactive : floor ≤ mean (fun b => (x b - mean x) ^ 2)) :
    HasDerivAt (oneSampleVariancePenaltyPath (D := D) floor x sample) 0 0 := by
  let v := mean (fun b => (x b - mean x) ^ 2)
  have hvar := hasDerivAt_oneSampleVariancePath hB x sample
  have hq : HasDerivAt (fun t : ℝ => floor - oneSampleVariancePath x sample t)
      (-(2 * (x sample - mean x) / (B : ℝ))) 0 := by
    have h := HasDerivAt.sub (hasDerivAt_const 0 floor) hvar
    have hf : (fun t : ℝ => floor) - oneSampleVariancePath x sample =
        (fun t => floor - oneSampleVariancePath x sample t) := by
      funext t
      rfl
    rw [hf] at h
    simpa using h
  have hvarzero : oneSampleVariancePath x sample 0 = v := by
    rw [oneSampleVariancePath, populationVariance_oneSamplePerturb hB x sample 0]
    simp [v]
  have hqval : floor - oneSampleVariancePath x sample 0 = floor - v := by
    rw [hvarzero]
  have hnot : ¬ 0 < floor - v := by
    dsimp [v]
    linarith
  have hhinge := hasDerivAt_hingeSquare (floor - v)
  have hhinge' : HasDerivAt (fun z : ℝ => (max 0 z) ^ 2)
      (if 0 < floor - v then 2 * (floor - v) else 0)
      (floor - oneSampleVariancePath x sample 0) := by
    rw [hqval]
    exact hhinge
  have hcomp := hhinge'.comp 0 hq
  have hscaled :=
    (HasDerivAt.const_mul (1 / 4 : ℝ) hcomp).div_const (D : ℝ)
  have hscaledZero : HasDerivAt
      (fun t : ℝ => (1 / 4 : ℝ) *
        (max 0 (floor - oneSampleVariancePath x sample t) ^ 2) / (D : ℝ))
      0 0 := by
    simpa [Function.comp_apply, hnot, v] using hscaled
  change HasDerivAt
    (fun t : ℝ => (1 / 4 : ℝ) *
      varianceBarrier floor (oneSampleVariancePath x sample t) / (D : ℝ)) 0 0
  simpa only [varianceBarrier] using hscaledZero

/-- Coordinate gradient theorem for the C variance-floor contribution. For one
feature coordinate and one batch sample, the path derivative is the C kernel's
`-deficit * (context - batch_mean) / (batch * width)` formula. The two branch
lemmas above expose the active and zero-deficit cases separately. -/
theorem oneSampleVariancePenalty_gradient_matches_C
    {B D : Nat} (hB : 0 < B) (hD : 0 < D)
    (floor : ℝ) (x : Fin B → ℝ) (sample : Fin B) :
    HasDerivAt (oneSampleVariancePenaltyPath (D := D) floor x sample)
      (-(max 0 (floor - mean (fun b => (x b - mean x) ^ 2))) *
        (x sample - mean x) / ((B : ℝ) * (D : ℝ))) 0 := by
  let variance := mean (fun b => (x b - mean x) ^ 2)
  by_cases hactive : 0 < floor - variance
  · have h := oneSampleVariancePenaltyPath_derivative_active hB hD floor x sample
      (by simpa [variance] using hactive)
    simpa [max_eq_right (le_of_lt hactive), variance] using h
  · have hinactive : floor ≤ variance := by
      dsimp [variance]
      linarith
    have h := oneSampleVariancePenaltyPath_derivative_zero hB hD floor x sample
      (by simpa [variance] using hinactive)
    simpa [max_eq_left (by linarith : floor - variance ≤ 0), variance] using h

/-- The current C training entry point requires `B ≥ 2`; its variance-gradient
path and this formal derivative both require the weaker arithmetic fact `B > 0`.
This theorem records the implementation boundary without adding it to the
mathematical objective's definition. -/
theorem cTrainingBatch_size_positive {B : Nat} (hB : 2 ≤ B) : 0 < B := by
  omega

end

end AMA10.CorePredictiveObjective
