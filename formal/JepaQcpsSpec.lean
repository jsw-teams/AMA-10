module

public import AMA10Formal
public import Mathlib.Algebra.BigOperators.Ring.Finset
public import Mathlib.Analysis.Complex.Trigonometric
public import Mathlib.Analysis.SpecialFunctions.Sigmoid
public import Mathlib.Analysis.SpecialFunctions.Sqrt

@[expose] public section

open scoped BigOperators

/-!
Finite real-valued specification of the AMA query-conditioned prospective
synaptic (QCPS) predictor. Shapes are abstract finite dimensions except for
the 64-coordinate query. The equations mirror the canonical design in
`AMA10_JEPA_SYNAPTIC_REDESIGN.md` and use the parameter/input names of
`ama10_jepa_qcps.h`.

This is a mathematical specification over ℝ. It does not claim C/OpenCL
refinement, finite-precision parity, or training improvement. Each instance
describes one batch row; the C ABI applies the same equations row-wise.
The scored target payload is outside the predictor interface.
-/

namespace AMA10.JepaQcpsSpec

noncomputable section

abbrev Query := Fin 64 → ℝ
abbrev Latent (D : Nat) := Fin D → ℝ
abbrev ContextSummary (H : Nat) := Fin H → ℝ

structure FiniteGraph (V E : Nat) where
  source : Fin E → Fin V
  destination : Fin E → Fin V

def incomingEdges {V E : Nat} (graph : FiniteGraph V E) (node : Fin V) :
    Finset (Fin E) :=
  Finset.univ.filter fun edge => graph.destination edge = node

def incomingDegree {V E : Nat} (graph : FiniteGraph V E) (node : Fin V) : Nat :=
  (incomingEdges graph node).card

def normalizedDegree {V E : Nat} (graph : FiniteGraph V E) (node : Fin V) : Nat :=
  max 1 (incomingDegree graph node)

theorem normalized_degree_positive {V E : Nat} (graph : FiniteGraph V E)
    (node : Fin V) : 0 < normalizedDegree graph node := by
  exact Nat.lt_of_lt_of_le Nat.zero_lt_one (Nat.le_max_left _ _)

structure QCPSModel (H V E D : Nat) where
  graph : FiniteGraph V E
  w_seed : Fin V → Fin H → ℝ
  w_read : Fin D → Fin V → ℝ
  edge_r : Fin E → ℝ
  edge_b : Fin E → ℝ
  edge_af : Fin E → ℝ
  edge_as : Fin E → ℝ
  edge_u : Fin E → Fin 64 → ℝ
  edge_v : Fin E → Fin 64 → ℝ
  edge_w : Fin E → Fin 64 → ℝ
  node_alpha : Fin V → ℝ
  node_bias : Fin V → ℝ
  node_tau : Fin V → ℝ

/-! Inputs match `ama10_jepa_qcps_device_inputs_t`, row-wise. -/
structure QCPSInputs (H V E : Nat) where
  context : ContextSummary H
  fast_state : Fin E → ℝ
  slow_state : Fin E → ℝ
  previous_activity : Fin V → ℝ
  query : Query

structure ContextState (V : Nat) where
  potential : Fin V → ℝ
  activity : Fin V → ℝ

/-! `seed = W_seed * context`, where `w_seed` has shape `[V,H]`. -/
def contextSeed {H V E D : Nat} (model : QCPSModel H V E D)
    (input : QCPSInputs H V E) : Fin V → ℝ :=
  fun node => ∑ h : Fin H, model.w_seed node h * input.context h

/-! `f_e=tanh(fast_state[e])`, `l_e=tanh(slow_state[e])`, and
`g_e=sigmoid(edge_b + edge_af*f + edge_as*l +
queryᵀ(edge_u + edge_v*f + edge_w*l))`. -/
def edgeGate {H V E D : Nat} (model : QCPSModel H V E D)
    (input : QCPSInputs H V E) (edge : Fin E) : ℝ :=
  let f := Real.tanh (input.fast_state edge)
  let l := Real.tanh (input.slow_state edge)
  Real.sigmoid
    (model.edge_b edge + model.edge_af edge * f + model.edge_as edge * l +
      ∑ k : Fin 64, input.query k *
        (model.edge_u edge k + model.edge_v edge k * f + model.edge_w edge k * l))

def synapticMessage {V E : Nat} (graph : FiniteGraph V E)
    (edge_r gate : Fin E → ℝ) (activity : Fin V → ℝ)
    (node : Fin V) : ℝ :=
  (∑ edge ∈ incomingEdges graph node,
    edge_r edge * gate edge * activity (graph.source edge)) /
      Real.sqrt (normalizedDegree graph node : ℝ)

def nodeRho {H V E D : Nat} (model : QCPSModel H V E D)
    (node : Fin V) : ℝ :=
  Real.sigmoid (model.node_tau node)

/-! `u⁰ = seed + node_alpha * previous_activity + node_bias` and
`a⁰ = tanh(u⁰)`. -/
def qcpsInitialState {H V E D : Nat} (model : QCPSModel H V E D)
    (input : QCPSInputs H V E) : ContextState V :=
  let seed := contextSeed model input
  let u0 := fun node =>
    seed node + model.node_alpha node * input.previous_activity node +
      model.node_bias node
  { potential := u0
    activity := fun node => Real.tanh (u0 node) }

def nextPotential {H V E D : Nat} (model : QCPSModel H V E D)
    (input : QCPSInputs H V E) (seed : Fin V → ℝ)
    (state : ContextState V) (node : Fin V) : ℝ :=
  nodeRho model node * state.potential node +
    (1 - nodeRho model node) *
      (synapticMessage model.graph model.edge_r (edgeGate model input)
          state.activity node + seed node + model.node_bias node)

def qcpsStep {H V E D : Nat} (model : QCPSModel H V E D)
    (input : QCPSInputs H V E) (seed : Fin V → ℝ)
    (state : ContextState V) : ContextState V :=
  { potential := nextPotential model input seed state
    activity := fun node => Real.tanh
      (nextPotential model input seed state node) }

/-! Each rollout step uses the node-wise decay `sigmoid(node_tau[i])` and the
canonical recurrence `u' = rho_i*u + (1-rho_i)*(m+seed+b_node)`. -/
def qcpsRollout {H V E D : Nat} (model : QCPSModel H V E D)
    (input : QCPSInputs H V E) : Nat → ContextState V
  | 0 => qcpsInitialState model input
  | steps + 1 =>
      qcpsStep model input (contextSeed model input)
        (qcpsRollout model input steps)

/-! `z_hat = W_read * aᴷ`, with `w_read` shaped `[D,V]`. -/
def qcpsReadout {H V E D : Nat} (model : QCPSModel H V E D)
    (state : ContextState V) : Latent D :=
  fun coordinate =>
    ∑ node : Fin V, model.w_read coordinate node * state.activity node

def qcpsContextState {H V E D : Nat} (model : QCPSModel H V E D)
    (input : QCPSInputs H V E) (steps : Nat) : ContextState V :=
  qcpsRollout model input steps

/-! Predictor signature matches the no-target forward boundary: QCPS model,
context/trace/prior-activity/query input, and rollout horizon. -/
def qcpsPredictor {H V E D : Nat} (model : QCPSModel H V E D)
    (input : QCPSInputs H V E) (steps : Nat) : Latent D :=
  qcpsReadout model (qcpsContextState model input steps)

/-! A caller may carry the scored target alongside the forward result. The
target is not consumed by `qcpsContextState` or `qcpsPredictor`. -/
def qcpsForwardRecord {H V E D : Nat} (model : QCPSModel H V E D)
    (input : QCPSInputs H V E) (steps : Nat)
    (_target_payload : Latent D) : ContextState V × Latent D :=
  let state := qcpsContextState model input steps
  (state, qcpsReadout model state)

theorem qcps_activation_bounds_of_tanh (value : ℝ) :
    -1 ≤ Real.tanh value ∧ Real.tanh value ≤ 1 := by
  exact ⟨le_of_lt (Real.neg_one_lt_tanh value),
    le_of_lt (Real.tanh_lt_one value)⟩

theorem qcps_rollout_activations_bounded {H V E D : Nat}
    (model : QCPSModel H V E D) (input : QCPSInputs H V E) :
    ∀ steps node,
      -1 ≤ (qcpsRollout model input steps).activity node ∧
        (qcpsRollout model input steps).activity node ≤ 1 := by
  intro steps
  induction steps with
  | zero =>
      intro node
      simpa [qcpsRollout, qcpsInitialState] using
        qcps_activation_bounds_of_tanh
          (contextSeed model input node +
            model.node_alpha node * input.previous_activity node +
              model.node_bias node)
  | succ steps ih =>
      intro node
      simpa [qcpsRollout, qcpsStep] using
        qcps_activation_bounds_of_tanh
          (nextPotential model input (contextSeed model input)
            (qcpsRollout model input steps) node)

theorem qcps_target_payload_perturbation_noninterference {H V E D : Nat}
    (model : QCPSModel H V E D) (input : QCPSInputs H V E) (steps : Nat)
    (target₁ target₂ : Latent D) :
    qcpsForwardRecord model input steps target₁ =
      qcpsForwardRecord model input steps target₂ := by
  rfl

theorem synaptic_message_irrelevant_outside_incoming_sources {V E : Nat}
    (graph : FiniteGraph V E) (edge_r gate : Fin E → ℝ)
    (node : Fin V) (changedNode : Fin V)
    (activity₁ activity₂ : Fin V → ℝ)
    (same_elsewhere : ∀ source, source ≠ changedNode →
      activity₁ source = activity₂ source)
    (not_incoming_source : ∀ edge, edge ∈ incomingEdges graph node →
      graph.source edge ≠ changedNode) :
    synapticMessage graph edge_r gate activity₁ node =
      synapticMessage graph edge_r gate activity₂ node := by
  unfold synapticMessage
  have equal_numerators :
      (∑ edge ∈ incomingEdges graph node,
        edge_r edge * gate edge * activity₁ (graph.source edge)) =
      (∑ edge ∈ incomingEdges graph node,
        edge_r edge * gate edge * activity₂ (graph.source edge)) := by
    apply Finset.sum_congr rfl
    intro edge hedge
    rw [same_elsewhere (graph.source edge) (not_incoming_source edge hedge)]
  rw [equal_numerators]

end

end AMA10.JepaQcpsSpec
