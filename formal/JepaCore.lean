module

import AMA10Formal
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.SpecialFunctions.Sigmoid
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity

open _root_.AMA10
open Filter
open scoped Topology

/-!
Candidate JEPA core contract for AMA-10. This file specifies equations and
proves properties of the mathematical model. It does not establish that the
C/OpenCL kernels implement these equations or that training improves held-out
capabilities. Production width is 768; the 128-wide self-test needs its own
sketch instantiation and is outside the fixed sketch claims below.
-/

namespace AMA10.JepaCore

noncomputable section

abbrev Width := 768
abbrev DVec := Fin Width → ℝ
abbrev Cell := NeuronAddress
abbrev Node := _root_.AMA10.Node
abbrev LayerId := Fin 16

def rhoFast : ℝ := 9 / 10
def rhoSlow : ℝ := 99 / 100
def emaTau : ℝ := 996 / 1000

def boundedReluSignal (v : ℝ) : ℝ := max 0 v / (1 + max 0 v)

theorem bounded_relu_signal_range (v : ℝ) :
    0 ≤ boundedReluSignal v ∧ boundedReluSignal v < 1 := by
  have hp : 0 ≤ max 0 v := le_max_left 0 v
  have hd : 0 < 1 + max 0 v := by positivity
  constructor
  · unfold boundedReluSignal
    exact div_nonneg hp (le_of_lt hd)
  · unfold boundedReluSignal
    rw [div_lt_one₀ hd]
    nlinarith

theorem fixed_rhos_in_unit_interval :
    0 ≤ rhoFast ∧ rhoFast ≤ 1 ∧ 0 ≤ rhoSlow ∧ rhoSlow ≤ 1 := by
  norm_num [rhoFast, rhoSlow]

def boundedReluLocalBackward (v : ℝ) : ℝ :=
  if 0 < v then 1 / (1 + v) ^ 2 else 0

theorem bounded_relu_has_derivative_on_active_branch (v : ℝ) (hv : 0 < v) :
    HasDerivAt boundedReluSignal (1 / (1 + v) ^ 2) v := by
  have hpositive : Set.Ioi (0 : ℝ) ∈ 𝓝 v :=
    IsOpen.mem_nhds isOpen_Ioi (Set.mem_Ioi.mpr hv)
  have heq : (fun x : ℝ => boundedReluSignal x) =ᶠ[𝓝 v]
      (fun x : ℝ => x / (1 + x)) := by
    filter_upwards [hpositive] with x hx
    simp [boundedReluSignal, max_eq_right (le_of_lt hx)]
  have hden : HasDerivAt (fun x : ℝ => 1 + x) 1 v := by
    simpa [add_comm] using (hasDerivAt_id v).add_const 1
  have hquot := (hasDerivAt_id v).div hden (by positivity)
  have hquot' : HasDerivAt (fun x : ℝ => x / (1 + x))
      (1 / (1 + v) ^ 2) v := by
    convert hquot using 1
    · ext x
      simp [id]
    · simp [id]
  exact hquot'.congr_of_eventuallyEq heq

theorem bounded_relu_active_derivative_matches_backward_choice
    (v : ℝ) (hv : 0 < v) :
    deriv boundedReluSignal v = boundedReluLocalBackward v := by
  rw [(bounded_relu_has_derivative_on_active_branch v hv).deriv]
  simp [boundedReluLocalBackward, hv]

/-! At the ReLU boundary v=0 the backward rule is explicitly selected as 0;
this file does not identify it with a classical derivative at that kink.
-/

def gatedNodeActivity (offset gate trace previous : ℝ) : ℝ :=
  boundedReluSignal (offset + Real.sigmoid gate * trace * previous)

theorem gated_node_activity_gate_gradient (offset gate trace previous : ℝ)
    (hactive : 0 < offset + Real.sigmoid gate * trace * previous) :
    HasDerivAt (fun g => gatedNodeActivity offset g trace previous)
      ((1 / (1 + (offset + Real.sigmoid gate * trace * previous)) ^ 2) *
        (Real.sigmoid gate * (1 - Real.sigmoid gate)) * trace * previous) gate := by
  have hsig := Real.hasDerivAt_sigmoid gate
  have htrace := hsig.mul_const trace
  have hprev := htrace.mul_const previous
  have hdrive : HasDerivAt
      (fun g => offset + Real.sigmoid g * trace * previous)
      (Real.sigmoid gate * (1 - Real.sigmoid gate) * trace * previous) gate := by
    simpa [mul_assoc] using hprev.const_add offset
  have hact := (bounded_relu_has_derivative_on_active_branch _ hactive).comp gate hdrive
  simpa [gatedNodeActivity, Function.comp_def, mul_assoc] using hact

def weightedCellActivity (offset weight input : ℝ) : ℝ :=
  boundedReluSignal (offset + weight * input)

theorem weighted_cell_activity_gradient (offset weight input : ℝ)
    (hactive : 0 < offset + weight * input) :
    HasDerivAt (fun w => weightedCellActivity offset w input)
      ((1 / (1 + (offset + weight * input)) ^ 2) * input) weight := by
  have hweight : HasDerivAt (fun w : ℝ => w * input) input weight := by
    simpa using (hasDerivAt_id weight).mul_const input
  have hdrive : HasDerivAt (fun w => offset + w * input) input weight := by
    simpa using hweight.const_add offset
  have hact := (bounded_relu_has_derivative_on_active_branch _ hactive).comp weight hdrive
  simpa [weightedCellActivity, Function.comp_def, mul_comm] using hact

def thresholdedNodeActivity (drive threshold : ℝ) : ℝ :=
  boundedReluSignal (drive - threshold)

theorem thresholded_node_activity_gradient (drive threshold : ℝ)
    (hactive : 0 < drive - threshold) :
    HasDerivAt (fun θ => thresholdedNodeActivity drive θ)
      (-(1 / (1 + (drive - threshold)) ^ 2)) threshold := by
  have hthreshold : HasDerivAt (fun θ : ℝ => drive - θ) (-1) threshold := by
    simpa using (hasDerivAt_id threshold).const_sub drive
  have hact := (bounded_relu_has_derivative_on_active_branch _ hactive).comp
    threshold hthreshold
  simpa [thresholdedNodeActivity, Function.comp_def] using hact

theorem output_weight_local_gradient (activity weight : ℝ) :
    HasDerivAt (fun w : ℝ => w * activity) activity weight := by
  simpa using (hasDerivAt_id weight).mul_const activity

structure LayerParameters where
  wx : Cell → Fin Width → ℝ
  wo : Fin Width → Node → ℝ
  threshold : Node → ℝ
  gateFastLogit : EdgeId → ℝ
  gateSlowLogit : EdgeId → ℝ

structure LayerMemory where
  trace : EdgeId → DualTrace
  previousActivity : Node → ℝ

abbrev StackParameters := LayerId → LayerParameters
abbrev StackMemory := LayerId → LayerMemory

def dot (a b : DVec) : ℝ := ∑ i : Fin Width, a i * b i

def cellProjection (p : LayerParameters) (x : DVec) (c : Cell) : ℝ :=
  ∑ d : Fin Width, p.wx c d * x d

def gatedSynapseReadout (p : LayerParameters) (s : LayerMemory)
    (target : Node) : ℝ := by
  classical
  exact ∑ e ∈ incomingEdges target,
    ((Real.sigmoid (p.gateFastLogit e) * (s.trace e).fast +
      Real.sigmoid (p.gateSlowLogit e) * (s.trace e).slow) *
      s.previousActivity (edgeEnds e).1)

def cellPreactivation (p : LayerParameters) (s : LayerMemory)
    (x : DVec) (c : Cell) : ℝ :=
  cellProjection p x c + gatedSynapseReadout p s (neuronNode c.1 c.2.1 c.2.2) -
    p.threshold (neuronNode c.1 c.2.1 c.2.2)

def cellActivity (p : LayerParameters) (s : LayerMemory)
    (x : DVec) : NeuronField := fun c m n =>
  boundedReluSignal (cellPreactivation p s x (c, m, n))

def microHubPreactivation (p : LayerParameters) (s : LayerMemory)
    (x : DVec) (c : CircuitId) (m : MicroId) : ℝ :=
  finiteMean (fun n : NeuronId => cellActivity p s x c m n) +
    gatedSynapseReadout p s (microHubNode c m) - p.threshold (microHubNode c m)

def microHubActivity (p : LayerParameters) (s : LayerMemory)
    (x : DVec) (c : CircuitId) (m : MicroId) : ℝ :=
  boundedReluSignal (microHubPreactivation p s x c m)

def circuitHubPreactivation (p : LayerParameters) (s : LayerMemory)
    (x : DVec) (c : CircuitId) : ℝ :=
  finiteMean (fun m : MicroId => microHubActivity p s x c m) +
    gatedSynapseReadout p s (circuitHubNode c) - p.threshold (circuitHubNode c)

def circuitHubActivity (p : LayerParameters) (s : LayerMemory)
    (x : DVec) (c : CircuitId) : ℝ :=
  boundedReluSignal (circuitHubPreactivation p s x c)

def liftedActivity (p : LayerParameters) (s : LayerMemory) (x : DVec) : Node → ℝ
  | Sum.inl (c, m, n) => cellActivity p s x c m n
  | Sum.inr (Sum.inl (c, m)) => microHubActivity p s x c m
  | Sum.inr (Sum.inr c) => circuitHubActivity p s x c

def layerOutput (p : LayerParameters) (s : LayerMemory) (x : DVec) : DVec :=
  fun d => ∑ node : Node, p.wo d node * liftedActivity p s x node

def layerMemoryAfter (p : LayerParameters) (s : LayerMemory) (x : DVec) : LayerMemory :=
  let a := liftedActivity p s x
  ⟨graphTraceUpdate rhoFast rhoSlow s.trace a a, a⟩

def contextLayerStep (p : LayerParameters) (s : LayerMemory) (x : DVec) :
    DVec × LayerMemory :=
  (layerOutput p s x, layerMemoryAfter p s x)

theorem layer_memory_trace_bounds_after_step
    (p : LayerParameters) (s : LayerMemory) (x : DVec)
    (hstate : ∀ e, |(s.trace e).fast| ≤ 1 ∧ |(s.trace e).slow| ≤ 1) :
    ∀ e, |((layerMemoryAfter p s x).trace e).fast| ≤ 1 ∧
      |((layerMemoryAfter p s x).trace e).slow| ≤ 1 := by
  intro e
  have hr := fixed_rhos_in_unit_interval
  have ha : ∀ node, |liftedActivity p s x node| ≤ 1 := by
    intro node
    cases node with
    | inl addr =>
        rcases addr with ⟨c, m, n⟩
        have hb := bounded_relu_signal_range
          (cellPreactivation p s x (c, m, n))
        change |boundedReluSignal (cellPreactivation p s x (c, m, n))| ≤ 1
        exact abs_le.mpr ⟨by linarith [hb.1], le_of_lt hb.2⟩
    | inr hubs =>
        cases hubs with
        | inl addr =>
            rcases addr with ⟨c, m⟩
            have hb := bounded_relu_signal_range (microHubPreactivation p s x c m)
            change |boundedReluSignal (microHubPreactivation p s x c m)| ≤ 1
            exact abs_le.mpr ⟨by linarith [hb.1], le_of_lt hb.2⟩
        | inr c =>
            have hb := bounded_relu_signal_range (circuitHubPreactivation p s x c)
            change |boundedReluSignal (circuitHubPreactivation p s x c)| ≤ 1
            exact abs_le.mpr ⟨by linarith [hb.1], le_of_lt hb.2⟩
  have h := graph_trace_update_preserves_unit_bound rhoFast rhoSlow s.trace
    (liftedActivity p s x) (liftedActivity p s x)
    hr.1 hr.2.1 hr.2.2.1 hr.2.2.2 hstate ha ha e
  exact h

def stackStep (p : StackParameters) (s : StackMemory) (x : DVec) :
    DVec × StackMemory :=
  (List.finRange 16).foldl
    (fun acc i =>
      let (out, next) := contextLayerStep (p i) (acc.2 i) acc.1
      (out, Function.update acc.2 i next))
    (x, s)

theorem stack_step_has_sixteen_ordered_layers :
    (List.finRange 16).length = 16 := by simp

def layerContextRun (p : LayerParameters) (xs : List DVec) (s : LayerMemory) :
    LayerMemory :=
  xs.foldl (fun state x => (contextLayerStep p state x).2) s

theorem layer_context_run_chunk_equivalence
    (p : LayerParameters) (xs ys : List DVec) (s : LayerMemory) :
    layerContextRun p (xs ++ ys) s =
      layerContextRun p ys (layerContextRun p xs s) := by
  simp [layerContextRun, List.foldl_append]

def stackContextRun (p : StackParameters) (xs : List DVec) (s : StackMemory) :
    StackMemory :=
  xs.foldl (fun state x => (stackStep p state x).2) s

theorem stack_context_run_chunk_equivalence
    (p : StackParameters) (xs ys : List DVec) (s : StackMemory) :
    stackContextRun p (xs ++ ys) s =
      stackContextRun p ys (stackContextRun p xs s) := by
  simp [stackContextRun, List.foldl_append]

def emaScalar (old online : ℝ) : ℝ :=
  emaTau * old + (1 - emaTau) * online

def emaLayerParameters (old online : LayerParameters) : LayerParameters where
  wx := fun c d => emaScalar (old.wx c d) (online.wx c d)
  wo := fun d n => emaScalar (old.wo d n) (online.wo d n)
  threshold := fun c => emaScalar (old.threshold c) (online.threshold c)
  gateFastLogit := fun e => emaScalar (old.gateFastLogit e) (online.gateFastLogit e)
  gateSlowLogit := fun e => emaScalar (old.gateSlowLogit e) (online.gateSlowLogit e)

def emaStackParameters (old online : StackParameters) : StackParameters :=
  fun i => emaLayerParameters (old i) (online i)

inductive OptimizerEvent
  | microbatch
  | failedStep
  | successfulStep
  deriving DecidableEq

def teacherAfter (event : OptimizerEvent) (old online : StackParameters) :
    StackParameters :=
  match event with
  | .microbatch => old
  | .failedStep => old
  | .successfulStep => emaStackParameters old online

theorem teacher_unchanged_without_success
    (old online : StackParameters) (e : OptimizerEvent)
    (h : e = .microbatch ∨ e = .failedStep) :
    teacherAfter e old online = old := by
  rcases h with h | h <;> simp [h, teacherAfter]

theorem ema_scalar_preserves_interval (old online : ℝ)
    (hold : 0 ≤ old ∧ old ≤ 1) (hon : 0 ≤ online ∧ online ≤ 1) :
    0 ≤ emaScalar old online ∧ emaScalar old online ≤ 1 := by
  have ht := fixed_rhos_in_unit_interval
  have hτ0 : 0 ≤ emaTau := by norm_num [emaTau]
  have hτ1 : emaTau ≤ 1 := by norm_num [emaTau]
  dsimp [emaScalar]
  constructor
  · have h1 := mul_nonneg hτ0 hold.1
    have h2 := mul_nonneg (by linarith : 0 ≤ 1 - emaTau) hon.1
    linarith
  · have h1 := mul_le_mul_of_nonneg_left hold.2 hτ0
    have h2 := mul_le_mul_of_nonneg_left hon.2 (by linarith : 0 ≤ 1 - emaTau)
    nlinarith

structure ContextToken where
  modality : Modality
  position : Nat
  value : DVec

structure TargetSpan where
  modality : Modality
  firstPosition : Nat
  lastPosition : Nat
  ordered : firstPosition ≤ lastPosition

def inTargetSpan (span : TargetSpan) (token : ContextToken) : Prop :=
  token.modality = span.modality ∧
    span.firstPosition ≤ token.position ∧ token.position ≤ span.lastPosition

def visibleTokens (tokens : List ContextToken) (span : TargetSpan) : List ContextToken :=
  by classical exact tokens.filter fun token => decide (¬ inTargetSpan span token)

def targetTokens (tokens : List ContextToken) (span : TargetSpan) : List ContextToken :=
  by classical exact tokens.filter fun token => decide (inTargetSpan span token)

def tokenPositions (tokens : List ContextToken) : Set (Modality × Nat) :=
  {key | ∃ token, token ∈ tokens ∧ (token.modality, token.position) = key}

theorem visible_target_positions_disjoint
    (tokens : List ContextToken) (span : TargetSpan) :
    Disjoint (tokenPositions (visibleTokens tokens span))
      (tokenPositions (targetTokens tokens span)) := by
  classical
  apply Set.disjoint_left.mpr
  intro key hvisible htarget
  rcases hvisible with ⟨v, hv, rfl⟩
  rcases htarget with ⟨t, ht, hpos⟩
  have hv' : ¬ inTargetSpan span v := of_decide_eq_true (List.mem_filter.mp hv).2
  have ht' : inTargetSpan span t := of_decide_eq_true (List.mem_filter.mp ht).2
  have hmod : v.modality = t.modality := congrArg Prod.fst hpos.symm
  have hposition : v.position = t.position := congrArg Prod.snd hpos.symm
  rcases ht' with ⟨htmod, htlo, hthi⟩
  apply hv'
  refine ⟨?_, ?_, ?_⟩
  · rw [hmod]
    exact htmod
  · rw [hposition]
    exact htlo
  · rw [hposition]
    exact hthi

def contextEncoding (encode : List ContextToken → DVec)
    (tokens : List ContextToken) (span : TargetSpan) : DVec :=
  encode (visibleTokens tokens span)

def contextPrediction (encode : List ContextToken → DVec)
    (predict : DVec → TargetQuery → DVec) (tokens : List ContextToken)
    (span : TargetSpan) (query : TargetQuery) : DVec :=
  predict (contextEncoding encode tokens span) query

theorem target_values_do_not_enter_context_prediction
    (encode : List ContextToken → DVec) (predict : DVec → TargetQuery → DVec)
    (tokens₁ tokens₂ : List ContextToken) (span : TargetSpan)
    (query : TargetQuery)
    (hvisible : visibleTokens tokens₁ span = visibleTokens tokens₂ span) :
    contextPrediction encode predict tokens₁ span query =
      contextPrediction encode predict tokens₂ span query := by
  simp [contextPrediction, contextEncoding, hvisible]

def predictionMSE (prediction target : DVec) : ℝ :=
  (∑ d : Fin Width, (prediction d - target d) ^ 2) / (Width : ℝ)

theorem prediction_mse_nonnegative (prediction target : DVec) :
    0 ≤ predictionMSE prediction target := by
  have hsum : 0 ≤ ∑ d : Fin Width, (prediction d - target d) ^ 2 := by
    apply Finset.sum_nonneg
    intro d _
    positivity
  unfold predictionMSE
  exact div_nonneg hsum (by positivity)

def scalarSquaredError (prediction target : ℝ) : ℝ :=
  (prediction - target) ^ 2

theorem scalar_squared_error_derivative (prediction target : ℝ) :
    HasDerivAt (fun value => scalarSquaredError value target)
      (2 * (prediction - target)) prediction := by
  have hlinear : HasDerivAt (fun value : ℝ => value - target) 1 prediction := by
    simpa using (hasDerivAt_id prediction).sub_const target
  simpa [scalarSquaredError] using hlinear.fun_pow 2

def meanCoordinateSquaredError (prediction target : ℝ) : ℝ :=
  scalarSquaredError prediction target / (Width : ℝ)

theorem mean_coordinate_squared_error_derivative (prediction target : ℝ) :
    HasDerivAt (fun value => meanCoordinateSquaredError value target)
      (2 * (prediction - target) / (Width : ℝ)) prediction := by
  have h := scalar_squared_error_derivative prediction target
  simpa [meanCoordinateSquaredError] using h.div_const (Width : ℝ)

/-! The following interface models stop-gradient by value independence.
The live teacher value is intentionally ignored in `detachedTarget`; this is a
semantic contract for the gradient boundary, not a proof of an autodiff kernel.
-/
def detachedTarget (teacherSnapshot _liveTeacher : DVec) : DVec := teacherSnapshot

theorem detached_target_independent_of_live_teacher
    (snapshot live₁ live₂ : DVec) :
    detachedTarget snapshot live₁ = detachedTarget snapshot live₂ := rfl

/-! TBPTT horizon one is represented as an explicit surrogate interface: the
forward pass consumes the detached prior-state snapshot, while the live prior
state is absent from this step's backward objective. This proves the stated
surrogate boundary; it does not claim a full sequence reverse-mode derivative.
-/
def tbptt1PredictionLoss (_livePreviousState : LayerMemory)
    (detachedPreviousState : LayerMemory)
    (predict : DVec → LayerMemory → DVec) (input target : DVec) : ℝ :=
  predictionMSE (predict input detachedPreviousState) target

theorem tbptt1_objective_independent_of_live_previous_state
    (live₁ live₂ detached : LayerMemory)
    (predict : DVec → LayerMemory → DVec) (input target : DVec) :
    tbptt1PredictionLoss live₁ detached predict input target =
      tbptt1PredictionLoss live₂ detached predict input target := rfl

def detachedScalarValue (_livePreviousState snapshot : ℝ) : ℝ := snapshot

theorem detached_scalar_state_derivative_zero (snapshot point : ℝ) :
    HasDerivAt (fun live => detachedScalarValue live snapshot) 0 point := by
  simpa [detachedScalarValue] using hasDerivAt_const point snapshot

/-! Fixed production anti-collapse sketch contract. The projection matrix is
64×1024 Walsh-Hadamard with entries ±1/32; input vectors of width 768 are
zero-padded. Population covariance uses valid target rows, and training skips
the penalty when `N_eff < 2`. Since centered covariance rank is at most
`N_eff - 1`, row count alone does not ensure full sketch rank.
-/
abbrev SketchVec := Fin 64 → ℝ
abbrev SketchRows (n : Nat) := Fin n → SketchVec

def zeroPad768To1024 (z : DVec) (d : Fin 1024) : ℝ :=
  if h : d.val < 768 then z ⟨d.val, h⟩ else 0

def walshParity (k : Fin 64) (d : Fin 1024) : Nat :=
  ∑ b : Fin 10,
    if Nat.testBit (Nat.land k.val d.val) b.val then 1 else 0

def walshEntry (k : Fin 64) (d : Fin 1024) : ℝ :=
  if walshParity k d % 2 = 0 then (1 : ℝ) / 32 else -1 / 32

def fixedSketch (z : DVec) : SketchVec := fun k =>
  ∑ d : Fin 1024, walshEntry k d * zeroPad768To1024 z d

def fixedSketchRows {n : Nat} (features : Fin n → DVec) : SketchRows n :=
  fun i => fixedSketch (features i)

def populationCovariance {n : Nat} (rows : SketchRows n)
    (k l : Fin 64) : ℝ :=
  finiteMean (fun i : Fin n =>
    (rows i k - finiteMean (fun j : Fin n => rows j k)) *
      (rows i l - finiteMean (fun j : Fin n => rows j l)))

def varianceFloorTerm (variance : ℝ) : ℝ :=
  max 0 (1 / 2 - Real.sqrt (variance + 1 / 10000)) ^ 2

def sketchVarianceLoss {n : Nat} (rows : SketchRows n) : ℝ :=
  finiteMean (fun k : Fin 64 => varianceFloorTerm (populationCovariance rows k k))

def sketchCovarianceLoss {n : Nat} (rows : SketchRows n) : ℝ :=
  (∑ k : Fin 64, ∑ l : Fin 64,
    if k = l then 0 else (populationCovariance rows k l) ^ 2) /
    ((64 * 63 : Nat) : ℝ)

def antiCollapseLoss {n : Nat} (rows : SketchRows n) : ℝ :=
  sketchVarianceLoss rows + (1 / 100 : ℝ) * sketchCovarianceLoss rows

def trainingAntiCollapseLoss {n : Nat} (rows : SketchRows n) : ℝ :=
  if 2 ≤ n then antiCollapseLoss rows else 0

def completeTrainingObjective {n : Nat} (prediction target : DVec)
    (onlineTargetFeatures : Fin n → DVec) : ℝ :=
  predictionMSE prediction target +
    trainingAntiCollapseLoss (fixedSketchRows onlineTargetFeatures)

theorem complete_objective_singleton_is_prediction_only
    (prediction target : DVec) (features : Fin 1 → DVec) :
    completeTrainingObjective prediction target features = predictionMSE prediction target := by
  simp [completeTrainingObjective, trainingAntiCollapseLoss]

theorem variance_floor_term_nonnegative (variance : ℝ) :
    0 ≤ varianceFloorTerm variance := by
  unfold varianceFloorTerm
  positivity

theorem anti_collapse_loss_nonnegative {n : Nat}
    (rows : SketchRows n) : 0 ≤ antiCollapseLoss rows := by
  have hv : 0 ≤ sketchVarianceLoss rows := by
    change 0 ≤ finiteMean (fun k : Fin 64 =>
      varianceFloorTerm (populationCovariance rows k k))
    exact finite_mean_nonneg _ (fun k => variance_floor_term_nonnegative _)
  have hc : 0 ≤ sketchCovarianceLoss rows := by
    unfold sketchCovarianceLoss
    apply div_nonneg
    · apply Finset.sum_nonneg
      intro k _
      apply Finset.sum_nonneg
      intro l _
      by_cases hkl : k = l
      · simp [hkl]
      · simp [hkl]
        positivity
    · positivity
  unfold antiCollapseLoss
  positivity

theorem singleton_population_covariance_zero (rows : SketchRows 1)
    (k l : Fin 64) : populationCovariance rows k l = 0 := by
  have hmeanK : finiteMean (fun j : Fin 1 => rows j k) = rows 0 k := by
    apply finite_mean_of_constant 1 (by norm_num) (rows 0 k)
    intro j
    have : j = 0 := by exact Fin.eq_zero j
    simp [this]
  have hmeanL : finiteMean (fun j : Fin 1 => rows j l) = rows 0 l := by
    apply finite_mean_of_constant 1 (by norm_num) (rows 0 l)
    intro j
    have : j = 0 := by exact Fin.eq_zero j
    simp [this]
  have hrow : ∀ i : Fin 1, rows i k = rows 0 k ∧ rows i l = rows 0 l := by
    intro i
    have hi : i = 0 := by exact Fin.eq_zero i
    simp [hi]
  unfold populationCovariance
  apply finite_mean_of_constant 1 (by norm_num) 0
  intro i
  rcases hrow i with ⟨hk, hl⟩
  simp [hk, hl, hmeanK, hmeanL]

theorem singleton_anti_collapse_data_independence (rows : SketchRows 1) :
    antiCollapseLoss rows = varianceFloorTerm 0 := by
  have hcov : ∀ k l, populationCovariance rows k l = 0 :=
    singleton_population_covariance_zero rows
  have hvar : sketchVarianceLoss rows = varianceFloorTerm 0 := by
    unfold sketchVarianceLoss
    apply finite_mean_of_constant 64 (by norm_num) (varianceFloorTerm 0)
    intro k
    simp [hcov k k]
  have hcovLoss : sketchCovarianceLoss rows = 0 := by
    unfold sketchCovarianceLoss
    have hsum : (∑ k : Fin 64, ∑ l : Fin 64,
        if k = l then 0 else (populationCovariance rows k l) ^ 2) = 0 := by
      apply Finset.sum_eq_zero
      intro k _
      apply Finset.sum_eq_zero
      intro l _
      by_cases hkl : k = l
      · simp [hkl]
      · simp [hkl, hcov k l]
    rw [hsum]
    simp
  unfold antiCollapseLoss
  rw [hvar, hcovLoss]
  simp

theorem training_anti_collapse_singleton_zero (rows : SketchRows 1) :
    trainingAntiCollapseLoss rows = 0 := by
  simp [trainingAntiCollapseLoss]

theorem population_covariance_zero_of_identical_rows {n : Nat}
    (hn : 0 < n) (rows : SketchRows n)
    (hrows : ∀ i j, rows i = rows j) (k l : Fin 64) :
    populationCovariance rows k l = 0 := by
  let i0 : Fin n := ⟨0, hn⟩
  have hmeanK : finiteMean (fun j : Fin n => rows j k) = rows i0 k := by
    apply finite_mean_of_constant n hn (rows i0 k)
    intro j
    exact congrFun (hrows j i0) k
  have hmeanL : finiteMean (fun j : Fin n => rows j l) = rows i0 l := by
    apply finite_mean_of_constant n hn (rows i0 l)
    intro j
    exact congrFun (hrows j i0) l
  unfold populationCovariance
  apply finite_mean_of_constant n hn 0
  intro i
  have hik := congrFun (hrows i i0) k
  have hil := congrFun (hrows i i0) l
  simp [hmeanK, hmeanL, hik, hil]

theorem anti_collapse_loss_of_identical_rows {n : Nat}
    (hn : 0 < n) (rows : SketchRows n)
    (hrows : ∀ i j, rows i = rows j) :
    antiCollapseLoss rows = varianceFloorTerm 0 := by
  have hcov : ∀ k l, populationCovariance rows k l = 0 :=
    fun k l => population_covariance_zero_of_identical_rows hn rows hrows k l
  have hvar : sketchVarianceLoss rows = varianceFloorTerm 0 := by
    unfold sketchVarianceLoss
    apply finite_mean_of_constant 64 (by norm_num) (varianceFloorTerm 0)
    intro k
    simp [hcov k k]
  have hcovLoss : sketchCovarianceLoss rows = 0 := by
    unfold sketchCovarianceLoss
    have hsum : (∑ k : Fin 64, ∑ l : Fin 64,
        if k = l then 0 else (populationCovariance rows k l) ^ 2) = 0 := by
      apply Finset.sum_eq_zero
      intro k _
      apply Finset.sum_eq_zero
      intro l _
      by_cases hkl : k = l
      · simp [hkl]
      · simp [hkl, hcov k l]
    rw [hsum]
    simp
  unfold antiCollapseLoss
  rw [hvar, hcovLoss]
  simp

theorem variance_floor_term_positive_at_collapse : 0 < varianceFloorTerm 0 := by
  have hsqrt : Real.sqrt (1 / 10000 : ℝ) < (1 / 2 : ℝ) := by
    have hlt : (1 / 10000 : ℝ) < (1 / 4 : ℝ) := by norm_num
    have hs := Real.sqrt_lt_sqrt (by norm_num : 0 ≤ (1 / 10000 : ℝ)) hlt
    have hquarter : Real.sqrt (1 / 4 : ℝ) = (1 / 2 : ℝ) := by
      rw [show (1 / 4 : ℝ) = (1 / 2 : ℝ) ^ 2 by norm_num,
        Real.sqrt_sq (by norm_num : 0 ≤ (1 / 2 : ℝ))]
    rw [← hquarter]
    exact hs
  have hpositive : 0 < (1 / 2 : ℝ) - Real.sqrt (1 / 10000 : ℝ) := by linarith
  unfold varianceFloorTerm
  rw [show (0 : ℝ) + 1 / 10000 = (1 / 10000 : ℝ) by norm_num,
    max_eq_right (le_of_lt hpositive)]
  exact sq_pos_of_pos hpositive

theorem training_anti_collapse_positive_for_identical_rows {n : Nat}
    (hn : 2 ≤ n) (rows : SketchRows n)
    (hrows : ∀ i j, rows i = rows j) :
    0 < trainingAntiCollapseLoss rows := by
  rw [show trainingAntiCollapseLoss rows = antiCollapseLoss rows by
    simp [trainingAntiCollapseLoss, hn]]
  rw [anti_collapse_loss_of_identical_rows (by omega) rows hrows]
  exact variance_floor_term_positive_at_collapse

theorem training_anti_collapse_positive_for_identical_features {n : Nat}
    (hn : 2 ≤ n) (features : Fin n → DVec)
    (hfeatures : ∀ i j, features i = features j) :
    0 < trainingAntiCollapseLoss (fixedSketchRows features) := by
  apply training_anti_collapse_positive_for_identical_rows hn
  intro i j
  simp [fixedSketchRows, hfeatures i j]

/-! CORE → JEPA initialization index contract for the production 12:4 GQA
layout. The old value projection is `[KV=256, D=768]`; GQA shares each KV head
across three consecutive query heads. The JEPA cell readout reuses all 768
columns of the old square Wo matrix. These are index/shape statements only;
they do not claim forward-function equivalence between attention and the new
synaptic core. -/

abbrev ModelWidth := 768
abbrev QueryHeadCount := 12
abbrev KvHeadCount := 4
abbrev HeadWidth := 64
abbrev KvWidth := 256
abbrev CellCount := 768
abbrev GraphNodeCount := 828

def gqaQueryHead (cell : Fin CellCount) : Nat := cell.val / HeadWidth

def gqaKvHead (cell : Fin CellCount) : Nat := gqaQueryHead cell / 3

def gqaWvDonorRow (cell : Fin CellCount) : Nat :=
  gqaKvHead cell * HeadWidth + cell.val % HeadWidth

def gqaCellForKvCopy (kv : Fin KvHeadCount) (replica : Fin 3)
    (dim : Fin HeadWidth) : Fin CellCount :=
  ⟨kv.val * 192 + replica.val * HeadWidth + dim.val, by
    have hk : kv.val < 4 := by simp [KvHeadCount]
    have hr : replica.val < 3 := replica.isLt
    have hd : dim.val < 64 := by simp [HeadWidth]
    change kv.val * 192 + replica.val * 64 + dim.val < 768
    omega⟩

theorem gqa_wv_donor_row_lt_kv_width (cell : Fin CellCount) :
    gqaWvDonorRow cell < KvWidth := by
  have hi := cell.isLt
  unfold gqaWvDonorRow gqaKvHead gqaQueryHead KvWidth HeadWidth CellCount at *
  omega

theorem gqa_wv_donor_head_and_lane (cell : Fin CellCount) :
    gqaWvDonorRow cell / HeadWidth = gqaQueryHead cell / 3 ∧
      gqaWvDonorRow cell % HeadWidth = cell.val % HeadWidth := by
  have hi := cell.isLt
  unfold gqaWvDonorRow gqaKvHead gqaQueryHead HeadWidth CellCount at *
  omega

theorem gqa_wv_donor_row_simplifies (cell : Fin CellCount) :
    gqaWvDonorRow cell = (cell.val / 192) * 64 + cell.val % 64 := by
  have hi := cell.isLt
  unfold gqaWvDonorRow gqaKvHead gqaQueryHead HeadWidth CellCount at *
  omega

theorem gqa_cell_query_head_for_replica (kv : Fin KvHeadCount)
    (replica : Fin 3) (dim : Fin HeadWidth) :
    gqaQueryHead (gqaCellForKvCopy kv replica dim) = kv.val * 3 + replica.val := by
  have hk : kv.val < 4 := by simp [KvHeadCount]
  have hr := replica.isLt
  have hd : dim.val < 64 := by simp [HeadWidth]
  change (kv.val * 192 + replica.val * 64 + dim.val) / 64 =
    kv.val * 3 + replica.val
  omega

theorem gqa_three_query_replicas_share_wv_channel (kv : Fin KvHeadCount)
    (replica : Fin 3) (dim : Fin HeadWidth) :
    gqaWvDonorRow (gqaCellForKvCopy kv replica dim) = kv.val * 64 + dim.val := by
  have hk : kv.val < 4 := by simp [KvHeadCount]
  have hr := replica.isLt
  have hd : dim.val < 64 := by simp [HeadWidth]
  change (((kv.val * 192 + replica.val * 64 + dim.val) / 64) / 3) * 64 +
    ((kv.val * 192 + replica.val * 64 + dim.val) % 64) =
      kv.val * 64 + dim.val
  omega

theorem gqa_each_kv_channel_has_three_query_copies (kv : Fin KvHeadCount)
    (dim : Fin HeadWidth) :
    ∀ replica : Fin 3,
      gqaWvDonorRow (gqaCellForKvCopy kv replica dim) = kv.val * 64 + dim.val := by
  intro replica
  exact gqa_three_query_replicas_share_wv_channel kv replica dim

theorem modulo_256_wv_mapping_misaligns_query_head_one :
    gqaWvDonorRow ⟨64, by norm_num [CellCount]⟩ = 0 ∧ 64 % 256 = 64 := by
  norm_num [gqaWvDonorRow, gqaKvHead, gqaQueryHead, HeadWidth,
    CellCount, KvWidth]

/- `Wo` is stored output-major as `[D, source_channel]`. The old GQA `Wo` is
768×768, so the cell slice of the new `[768,828]` matrix is a full identity
column embedding; only the additional hub columns need initialization. -/
def cellWoColumn (cell : Fin CellCount) : Fin GraphNodeCount :=
  ⟨cell.val, by
    have hc : cell.val < 768 := by simp [CellCount]
    change cell.val < 828
    omega⟩

theorem cell_wo_column_preserves_index (cell : Fin CellCount) :
    (cellWoColumn cell).val = cell.val := rfl

theorem cell_wo_column_is_within_cell_slice (cell : Fin CellCount) :
    (cellWoColumn cell).val < CellCount := cell.isLt

theorem cell_wo_column_is_within_graph (cell : Fin CellCount) :
    (cellWoColumn cell).val < GraphNodeCount := (cellWoColumn cell).isLt

theorem cell_wo_column_embedding_injective : Function.Injective cellWoColumn := by
  intro a b h
  apply Fin.ext
  simpa [cellWoColumn] using congrArg Fin.val h

def jepaMappedWxWoParameterCount : Nat :=
  16 * (768 * 768 + 768 * 828)

theorem jepa_mapped_wx_wo_parameter_count :
    jepaMappedWxWoParameterCount = 19_611_648 := by
  norm_num [jepaMappedWxWoParameterCount]

/- Old BDH thresholds are logits transformed before ReLU. This definition
records the exact donor value; the new bounded-ReLU node equation is specified
separately and no equivalence between the two activations is asserted. -/
def bdhThresholdClamp (b : ℝ) : ℝ := max (-8) (min 8 b)

def bdhThresholdEffective (b : ℝ) : ℝ :=
  (1 / 4 : ℝ) * Real.log (1 + Real.exp (bdhThresholdClamp b))

theorem bdh_threshold_clamp_bounds (b : ℝ) :
    -8 ≤ bdhThresholdClamp b ∧ bdhThresholdClamp b ≤ 8 := by
  unfold bdhThresholdClamp
  constructor
  · exact le_max_left _ _
  · apply max_le
    · norm_num
    · exact min_le_left _ _

theorem bdh_threshold_effective_positive (b : ℝ) :
    0 < bdhThresholdEffective b := by
  unfold bdhThresholdEffective
  apply mul_pos (by norm_num)
  apply Real.log_pos
  have he := Real.exp_pos (bdhThresholdClamp b)
  linarith

end
end AMA10.JepaCore
