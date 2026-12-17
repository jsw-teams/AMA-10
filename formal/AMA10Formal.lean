module

public import Mathlib.Algebra.BigOperators.Group.Finset.Basic
public import Mathlib.Algebra.Order.Ring.Abs
public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import Mathlib.Basic.Real.Basic
public import Mathlib.Data.Fin.Basic
public import Mathlib.Data.Finset.Basic
public import Mathlib.Data.Fintype.Basic
public import Mathlib.Data.Fintype.Card
public import Mathlib.Data.Fintype.Prod
public import Mathlib.Data.Fintype.Sets
public import Mathlib.Data.Fintype.Sum
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.NormNum
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring
public import Mathlib.Tactic.FieldSimp
public import UploadProtocol
public import CoreEventReverse
public import CoreEventAdapter
public import CoreDynamicCells
public import CoreDynamicArchitecture

public section

/-!
AMA-10's proposed typed synaptic routing layer.

This file records machine-checked properties of the graph, bounded state
updates, streaming recurrence, and latent-objective definitions. Optimizer
curves, representation quality, and task performance are tracked by the
separate training and held-out evaluation records.
-/

namespace AMA10

noncomputable section

abbrev CircuitId := Fin 12
abbrev MicroId := Fin 4
abbrev NeuronId := Fin 16
abbrev NeuronAddress := CircuitId × MicroId × NeuronId
abbrev MicroAddress := CircuitId × MicroId
abbrev Node := NeuronAddress ⊕ (MicroAddress ⊕ CircuitId)

def neuronNode (c : CircuitId) (m : MicroId) (n : NeuronId) : Node :=
  Sum.inl (c, m, n)

def microHubNode (c : CircuitId) (m : MicroId) : Node :=
  Sum.inr (Sum.inl (c, m))

def circuitHubNode (c : CircuitId) : Node :=
  Sum.inr (Sum.inr c)

abbrev NeuronField := CircuitId → MicroId → NeuronId → ℝ

def boundedSignal (x : ℝ) : ℝ := x / (1 + |x|)

theorem bounded_signal_range (x : ℝ) : |boundedSignal x| ≤ 1 := by
  have hden : 0 < 1 + |x| := by positivity
  unfold boundedSignal
  rw [abs_div, abs_of_pos hden]
  exact (div_le_iff₀ hden).2 (by nlinarith [abs_nonneg x])

def positiveBoundedSignal (x : ℝ) : ℝ := max 0 (boundedSignal x)

theorem positive_bounded_signal_range (x : ℝ) :
    0 ≤ positiveBoundedSignal x ∧ positiveBoundedSignal x ≤ 1 := by
  have hb := abs_le.mp (bounded_signal_range x)
  unfold positiveBoundedSignal
  exact ⟨le_max_left _ _, max_le (by norm_num) hb.2⟩

def normalizedResidual (target prediction : ℝ) : ℝ := (target - prediction) / 2

theorem normalized_residual_range (target prediction : ℝ)
    (ht : |target| ≤ 1) (hp : |prediction| ≤ 1) :
    |normalizedResidual target prediction| ≤ 1 := by
  have hdiff : |target - prediction| ≤ 2 := by
    calc
      |target - prediction| ≤ |target| + |prediction| := by
        simpa [sub_eq_add_neg] using abs_add_le target (-prediction)
      _ ≤ 2 := by nlinarith
  unfold normalizedResidual
  rw [abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
  exact (div_le_iff₀ (by norm_num : (0 : ℝ) < 2)).2 (by simpa using hdiff)

@[expose] def finiteMean {n : Nat} (x : Fin n → ℝ) : ℝ :=
  (∑ i : Fin n, x i) / (n : ℝ)

theorem finite_mean_of_constant (n : Nat) (hn : 0 < n) (c : ℝ)
    (x : Fin n → ℝ) (hx : ∀ i, x i = c) : finiteMean x = c := by
  unfold finiteMean
  rw [Finset.sum_congr rfl (fun i _ => hx i), Finset.sum_const, Finset.card_fin]
  have hnR : (n : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hn)
  rw [nsmul_eq_mul]
  field_simp

def empiricalVariance {n : Nat} (x : Fin n → ℝ) : ℝ :=
  finiteMean (fun i => (x i - finiteMean x) ^ 2)

theorem empirical_variance_of_constant (n : Nat) (hn : 0 < n) (c : ℝ)
    (x : Fin n → ℝ) (hx : ∀ i, x i = c) : empiricalVariance x = 0 := by
  have hmean := finite_mean_of_constant n hn c x hx
  unfold empiricalVariance
  apply finite_mean_of_constant n hn 0
  intro i
  simp [hx i, hmean]

def varianceFloorPenalty (floor variance : ℝ) : ℝ := max 0 (floor - variance)

def empiricalSquaredError {n : Nat} (prediction target : Fin n → ℝ) : ℝ :=
  finiteMean (fun i => (prediction i - target i) ^ 2)

def jepaCoordinateObjective {n : Nat} (prediction target features : Fin n → ℝ)
    (varianceFloor : ℝ) : ℝ :=
  empiricalSquaredError prediction target +
    varianceFloorPenalty varianceFloor (empiricalVariance features)

theorem empirical_squared_error_nonnegative (n : Nat) (hn : 0 < n)
    (prediction target : Fin n → ℝ) : 0 ≤ empiricalSquaredError prediction target := by
  have hsum : 0 ≤ ∑ i : Fin n, (prediction i - target i) ^ 2 := by
    apply Finset.sum_nonneg
    intro i _
    positivity
  have hnR : 0 ≤ (n : ℝ) := by exact_mod_cast (Nat.le_of_lt hn)
  unfold empiricalSquaredError finiteMean
  exact div_nonneg hsum hnR

theorem variance_floor_penalty_positive_if_variance_zero (floor : ℝ)
    (hfloor : 0 < floor) : 0 < varianceFloorPenalty floor 0 := by
  unfold varianceFloorPenalty
  rw [sub_zero]
  simpa using hfloor

theorem jepa_coordinate_objective_positive_for_constant_features
    (n : Nat) (hn : 0 < n) (prediction target features : Fin n → ℝ)
    (varianceFloor : ℝ) (hfloor : 0 < varianceFloor) (c : ℝ)
    (hconstant : ∀ i, features i = c) :
    0 < jepaCoordinateObjective prediction target features varianceFloor := by
  have hmse : 0 ≤ empiricalSquaredError prediction target :=
    empirical_squared_error_nonnegative n hn prediction target
  have hvariance : empiricalVariance features = 0 :=
    empirical_variance_of_constant n hn c features hconstant
  unfold jepaCoordinateObjective
  rw [hvariance]
  exact add_pos_of_nonneg_of_pos hmse
    (variance_floor_penalty_positive_if_variance_zero varianceFloor hfloor)

theorem finite_mean_preserves_unit_bound (n : Nat) (hn : 0 < n)
    (x : Fin n → ℝ) (hx : ∀ i, |x i| ≤ 1) :
    |finiteMean x| ≤ 1 := by
  have hnR : 0 < (n : ℝ) := by exact_mod_cast hn
  have hsum : |∑ i : Fin n, x i| ≤ (n : ℝ) := by
    calc
      |∑ i : Fin n, x i| ≤ ∑ i : Fin n, |x i| :=
        Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _i : Fin n, (1 : ℝ) := by
        apply Finset.sum_le_sum
        intro i _
        exact hx i
      _ = (n : ℝ) := by simp
  unfold finiteMean
  rw [abs_div, abs_of_pos hnR]
  exact (div_le_iff₀ hnR).2 (by simpa using hsum)

theorem finite_mean_nonneg {n : Nat}
    (x : Fin n → ℝ) (hx : ∀ i, 0 ≤ x i) :
    0 ≤ finiteMean x := by
  unfold finiteMean
  apply div_nonneg
  · apply Finset.sum_nonneg
    intro i _
    exact hx i
  · exact Nat.cast_nonneg n

def liftNeuronField (cell : NeuronField) : Node → ℝ
  | Sum.inl (c, m, n) => cell c m n
  | Sum.inr (Sum.inl (c, m)) => finiteMean (fun n : NeuronId => cell c m n)
  | Sum.inr (Sum.inr c) =>
      finiteMean (fun m : MicroId => finiteMean (fun n : NeuronId => cell c m n))

theorem lift_neuron_field_preserves_unit_bound (cell : NeuronField)
    (hcell : ∀ c m n, |cell c m n| ≤ 1) :
    ∀ node, |liftNeuronField cell node| ≤ 1 := by
  intro node
  cases node with
  | inl address =>
      rcases address with ⟨c, m, n⟩
      exact hcell c m n
  | inr remaining =>
      cases remaining with
      | inl address =>
          rcases address with ⟨c, m⟩
          apply finite_mean_preserves_unit_bound 16 (by norm_num)
          intro n
          exact hcell c m n
      | inr c =>
          apply finite_mean_preserves_unit_bound 4 (by norm_num)
          intro m
          apply finite_mean_preserves_unit_bound 16 (by norm_num)
          intro n
          exact hcell c m n

def positiveContextNodeActivity (context : NeuronField) : Node → ℝ :=
  liftNeuronField (fun c m n => positiveBoundedSignal (context c m n))

theorem positive_context_node_activity_range (context : NeuronField) :
    ∀ node, 0 ≤ positiveContextNodeActivity context node ∧
      positiveContextNodeActivity context node ≤ 1 := by
  have hbounded : ∀ node, |positiveContextNodeActivity context node| ≤ 1 := by
    apply lift_neuron_field_preserves_unit_bound
    intro c m n
    rcases positive_bounded_signal_range (context c m n) with ⟨hlo, hhi⟩
    exact abs_le.mpr ⟨by linarith, hhi⟩
  intro node
  constructor
  · cases node with
    | inl address =>
        rcases address with ⟨c, m, n⟩
        exact (positive_bounded_signal_range (context c m n)).1
    | inr remaining =>
        cases remaining with
        | inl address =>
            rcases address with ⟨c, m⟩
            unfold positiveContextNodeActivity liftNeuronField
            apply finite_mean_nonneg (fun n => positiveBoundedSignal (context c m n))
            intro n
            exact (positive_bounded_signal_range (context c m n)).1
        | inr c =>
            unfold positiveContextNodeActivity liftNeuronField
            apply finite_mean_nonneg (fun m => finiteMean (fun n : NeuronId =>
              positiveBoundedSignal (context c m n)))
            intro m
            apply finite_mean_nonneg (fun n => positiveBoundedSignal (context c m n))
            intro n
            exact (positive_bounded_signal_range (context c m n)).1
  · have habs := hbounded node
    exact (abs_le.mp habs).2

abbrev RelayId := { p : CircuitId × CircuitId // p.1 ≠ p.2 }
instance : DecidableEq RelayId := inferInstance

def cycleShift (i : NeuronId) (delta : Nat) : NeuronId :=
  ⟨(i.val + delta) % 16, Nat.mod_lt _ (by decide)⟩

/-!
The typed edge sum keeps ring, neuron/hub, and circuit relay edges explicit.
This is a directed multigraph; `edgeCount` counts typed synapses, including any
parallel edge slots. Its value is therefore also an upper bound on the number
of distinct ordered node pairs.
-/
abbrev RingIds := NeuronAddress ⊕ (NeuronAddress ⊕ (NeuronAddress ⊕ NeuronAddress))
abbrev StarIds := NeuronAddress ⊕ NeuronAddress
abbrev HubIds := MicroAddress ⊕ MicroAddress
abbrev EdgeId := RingIds ⊕ (StarIds ⊕ (HubIds ⊕ RelayId))

def edgeEnds : EdgeId → Node × Node
  | Sum.inl (Sum.inl (c, m, i)) =>
      (neuronNode c m i, neuronNode c m (cycleShift i 1))
  | Sum.inl (Sum.inr (Sum.inl (c, m, i))) =>
      (neuronNode c m i, neuronNode c m (cycleShift i 3))
  | Sum.inl (Sum.inr (Sum.inr (Sum.inl (c, m, i)))) =>
      (neuronNode c m i, neuronNode c m (cycleShift i 13))
  | Sum.inl (Sum.inr (Sum.inr (Sum.inr (c, m, i)))) =>
      (neuronNode c m i, neuronNode c m (cycleShift i 15))
  | Sum.inr (Sum.inl (Sum.inl (c, m, i))) =>
      (neuronNode c m i, microHubNode c m)
  | Sum.inr (Sum.inl (Sum.inr (c, m, i))) =>
      (microHubNode c m, neuronNode c m i)
  | Sum.inr (Sum.inr (Sum.inl (Sum.inl (c, m)))) =>
      (microHubNode c m, circuitHubNode c)
  | Sum.inr (Sum.inr (Sum.inl (Sum.inr (c, m)))) =>
      (circuitHubNode c, microHubNode c m)
  | Sum.inr (Sum.inr (Sum.inr p)) =>
      (circuitHubNode p.1.1, circuitHubNode p.1.2)

def neuronToMicroEdge (c : CircuitId) (m : MicroId) (n : NeuronId) : EdgeId :=
  Sum.inr (Sum.inl (Sum.inl (c, m, n)))

def microToNeuronEdge (c : CircuitId) (m : MicroId) (n : NeuronId) : EdgeId :=
  Sum.inr (Sum.inl (Sum.inr (c, m, n)))

def microToCircuitEdge (c : CircuitId) (m : MicroId) : EdgeId :=
  Sum.inr (Sum.inr (Sum.inl (Sum.inl (c, m))))

def circuitToMicroEdge (c : CircuitId) (m : MicroId) : EdgeId :=
  Sum.inr (Sum.inr (Sum.inl (Sum.inr (c, m))))

def relayEdge (c c' : CircuitId) (h : c ≠ c') : EdgeId :=
  Sum.inr (Sum.inr (Sum.inr ⟨(c, c'), h⟩))

def Edge (x y : Node) : Prop :=
  ∃ e : EdgeId, (edgeEnds e).1 = x ∧ (edgeEnds e).2 = y

theorem edge_from_id (e : EdgeId) :
    Edge (edgeEnds e).1 (edgeEnds e).2 := ⟨e, rfl, rfl⟩

def Path : Nat → Node → Node → Prop
  | 0, x, y => x = y
  | n + 1, x, y => ∃ z, Edge x z ∧ Path n z y

def WithinFive (x y : Node) : Prop := ∃ n, n ≤ 5 ∧ Path n x y

theorem neuron_path_same_circuit (c : CircuitId) (m m' : MicroId)
    (i j : NeuronId) :
    Path 4 (neuronNode c m i) (neuronNode c m' j) := by
  refine ⟨microHubNode c m, edge_from_id (neuronToMicroEdge c m i), ?_⟩
  refine ⟨circuitHubNode c, edge_from_id (microToCircuitEdge c m), ?_⟩
  refine ⟨microHubNode c m', edge_from_id (circuitToMicroEdge c m'), ?_⟩
  exact ⟨neuronNode c m' j, edge_from_id (microToNeuronEdge c m' j), rfl⟩

theorem neuron_path_different_circuits (c c' : CircuitId) (h : c ≠ c')
    (m m' : MicroId) (i j : NeuronId) :
    Path 5 (neuronNode c m i) (neuronNode c' m' j) := by
  refine ⟨microHubNode c m, edge_from_id (neuronToMicroEdge c m i), ?_⟩
  refine ⟨circuitHubNode c, edge_from_id (microToCircuitEdge c m), ?_⟩
  refine ⟨circuitHubNode c', edge_from_id (relayEdge c c' h), ?_⟩
  refine ⟨microHubNode c' m', edge_from_id (circuitToMicroEdge c' m'), ?_⟩
  exact ⟨neuronNode c' m' j, edge_from_id (microToNeuronEdge c' m' j), rfl⟩

theorem all_neurons_within_five (c c' : CircuitId) (m m' : MicroId)
    (i j : NeuronId) :
    WithinFive (neuronNode c m i) (neuronNode c' m' j) := by
  by_cases h : c = c'
  · subst c'
    exact ⟨4, by norm_num, neuron_path_same_circuit c m m' i j⟩
  · exact ⟨5, by norm_num, neuron_path_different_circuits c c' h m m' i j⟩

def edgeCount : Nat := Fintype.card EdgeId

theorem neuron_count : Fintype.card NeuronAddress = 768 := by
  norm_num [NeuronAddress, CircuitId, MicroId, NeuronId]

theorem node_count : Fintype.card Node = 828 := by
  simp [Node, NeuronAddress, MicroAddress, CircuitId, MicroId, NeuronId]

theorem relay_slot_count : Fintype.card RelayId = 132 := by
  decide +kernel

theorem diagonal_slot_count :
    Fintype.card { p : CircuitId × CircuitId // p.1 = p.2 } = 12 := by
  decide +kernel

theorem edge_slot_count : Fintype.card EdgeId = 4836 := by
  simp [EdgeId, RingIds, StarIds, HubIds, NeuronAddress, MicroAddress,
    CircuitId, MicroId, NeuronId, diagonal_slot_count]

noncomputable def edgePairSet : Finset (Node × Node) := by
  classical
  exact Finset.univ.image edgeEnds

theorem distinct_edge_pair_count_le_slot_count :
    edgePairSet.card ≤ edgeCount := by
  classical
  unfold edgePairSet edgeCount
  exact Finset.card_image_le

theorem directed_edge_density_below_one_percent :
    edgeCount * 100 < (Fintype.card Node) ^ 2 := by
  rw [edgeCount, edge_slot_count, node_count]
  norm_num

def convexUpdate (rho x y : ℝ) : ℝ := rho * x + (1 - rho) * y

theorem convex_update_preserves_unit_bound (rho x y : ℝ)
    (hr0 : 0 ≤ rho) (hr1 : rho ≤ 1)
    (hx : |x| ≤ 1) (hy : |y| ≤ 1) :
    |convexUpdate rho x y| ≤ 1 := by
  have hleft : rho * |x| ≤ rho := by
    nlinarith [mul_nonneg hr0 (show 0 ≤ 1 - |x| by linarith)]
  have hxy : |x| * |y| ≤ 1 := by
    nlinarith [mul_nonneg (abs_nonneg x) (show 0 ≤ 1 - |y| by linarith)]
  have hright : (1 - rho) * |y| ≤ 1 - rho := by
    nlinarith [mul_nonneg (show 0 ≤ 1 - rho by linarith)
      (show 0 ≤ 1 - |y| by linarith)]
  calc
    |convexUpdate rho x y| ≤ |rho * x| + |(1 - rho) * y| := by
      simp only [convexUpdate]
      exact abs_add_le _ _
    _ = rho * |x| + (1 - rho) * |y| := by
      rw [abs_mul, abs_mul, abs_of_nonneg hr0,
        abs_of_nonneg (show 0 ≤ 1 - rho by linarith)]
    _ ≤ rho + (1 - rho) := add_le_add hleft hright
    _ = 1 := by ring

def traceUpdate (rho state activity residual : ℝ) : ℝ :=
  convexUpdate rho state (activity * residual)

theorem trace_update_preserves_unit_bound (rho state activity residual : ℝ)
    (hr0 : 0 ≤ rho) (hr1 : rho ≤ 1)
    (hs : |state| ≤ 1) (ha : |activity| ≤ 1) (hr : |residual| ≤ 1) :
    |traceUpdate rho state activity residual| ≤ 1 := by
  apply convex_update_preserves_unit_bound rho state (activity * residual)
    hr0 hr1 hs
  rw [abs_mul]
  nlinarith [mul_nonneg (abs_nonneg activity)
    (show 0 ≤ 1 - |residual| by linarith)]

structure DualTrace where
  fast : ℝ
  slow : ℝ

def dualTraceUpdate (rhoFast rhoSlow : ℝ) (state : DualTrace)
    (activity residual : ℝ) : DualTrace :=
  ⟨traceUpdate rhoFast state.fast activity residual,
   traceUpdate rhoSlow state.slow activity residual⟩

theorem dual_trace_update_preserves_unit_bound
    (rhoFast rhoSlow : ℝ) (state : DualTrace) (activity residual : ℝ)
    (hFast0 : 0 ≤ rhoFast) (hFast1 : rhoFast ≤ 1)
    (hSlow0 : 0 ≤ rhoSlow) (hSlow1 : rhoSlow ≤ 1)
    (hFast : |state.fast| ≤ 1) (hSlow : |state.slow| ≤ 1)
    (ha : |activity| ≤ 1) (hr : |residual| ≤ 1) :
    |(dualTraceUpdate rhoFast rhoSlow state activity residual).fast| ≤ 1 ∧
      |(dualTraceUpdate rhoFast rhoSlow state activity residual).slow| ≤ 1 := by
  constructor
  · exact trace_update_preserves_unit_bound rhoFast state.fast activity residual
      hFast0 hFast1 hFast ha hr
  · exact trace_update_preserves_unit_bound rhoSlow state.slow activity residual
      hSlow0 hSlow1 hSlow ha hr

def mixedTrace (mix : ℝ) (state : DualTrace) : ℝ :=
  convexUpdate mix state.fast state.slow

theorem mixed_trace_preserves_unit_bound (mix : ℝ) (state : DualTrace)
    (hm0 : 0 ≤ mix) (hm1 : mix ≤ 1)
    (hFast : |state.fast| ≤ 1) (hSlow : |state.slow| ≤ 1) :
    |mixedTrace mix state| ≤ 1 := by
  exact convex_update_preserves_unit_bound mix state.fast state.slow
    hm0 hm1 hFast hSlow

def graphTraceUpdate (rhoFast rhoSlow : ℝ)
    (state : EdgeId → DualTrace) (activity residual : Node → ℝ) :
    EdgeId → DualTrace := fun e =>
      dualTraceUpdate rhoFast rhoSlow (state e)
        (activity (edgeEnds e).1) (residual (edgeEnds e).2)

theorem graph_trace_update_preserves_unit_bound
    (rhoFast rhoSlow : ℝ) (state : EdgeId → DualTrace)
    (activity residual : Node → ℝ)
    (hFast0 : 0 ≤ rhoFast) (hFast1 : rhoFast ≤ 1)
    (hSlow0 : 0 ≤ rhoSlow) (hSlow1 : rhoSlow ≤ 1)
    (hstate : ∀ e, |(state e).fast| ≤ 1 ∧ |(state e).slow| ≤ 1)
    (ha : ∀ node, |activity node| ≤ 1)
    (hr : ∀ node, |residual node| ≤ 1) :
    ∀ e, |(graphTraceUpdate rhoFast rhoSlow state activity residual e).fast| ≤ 1 ∧
      |(graphTraceUpdate rhoFast rhoSlow state activity residual e).slow| ≤ 1 := by
  intro e
  exact dual_trace_update_preserves_unit_bound rhoFast rhoSlow (state e)
    (activity (edgeEnds e).1) (residual (edgeEnds e).2)
    hFast0 hFast1 hSlow0 hSlow1 (hstate e).1 (hstate e).2
    (ha (edgeEnds e).1) (hr (edgeEnds e).2)

def onlineNodeActivity (online : NeuronField) : Node → ℝ :=
  liftNeuronField (fun c m n => boundedSignal (online c m n))

theorem online_node_activity_bounded (online : NeuronField) :
    ∀ node, |onlineNodeActivity online node| ≤ 1 := by
  apply lift_neuron_field_preserves_unit_bound
  intro c m n
  exact bounded_signal_range (online c m n)

def targetNodeResidual (target prediction : NeuronField) : Node → ℝ :=
  liftNeuronField (fun c m n =>
    normalizedResidual (boundedSignal (target c m n))
      (boundedSignal (prediction c m n)))

theorem target_node_residual_bounded (target prediction : NeuronField) :
    ∀ node, |targetNodeResidual target prediction node| ≤ 1 := by
  apply lift_neuron_field_preserves_unit_bound
  intro c m n
  exact normalized_residual_range _ _
    (bounded_signal_range (target c m n))
    (bounded_signal_range (prediction c m n))

def predictiveGraphStep (rhoFast rhoSlow : ℝ)
    (state : EdgeId → DualTrace) (online target prediction : NeuronField) :
    EdgeId → DualTrace :=
  graphTraceUpdate rhoFast rhoSlow state (onlineNodeActivity online)
    (targetNodeResidual target prediction)

/-!
`predictiveGraphStep` is the residual-coupled diagnostic recurrence used by the
current standalone graph primitive. The architecture candidate instead updates
persistent state from visible-context co-activation before target prediction.
Keep these equations separately named so the diagnostic parity theorem cannot
be mistaken for a proof of the candidate recurrence.
-/

def contextGraphTraceStep (rhoFast rhoSlow : ℝ)
    (state : EdgeId → DualTrace) (contextActivity : NeuronField) :
    EdgeId → DualTrace :=
  let activity := positiveContextNodeActivity contextActivity
  graphTraceUpdate rhoFast rhoSlow state activity activity

theorem context_graph_trace_step_preserves_unit_bound
    (rhoFast rhoSlow : ℝ) (state : EdgeId → DualTrace)
    (contextActivity : NeuronField)
    (hFast0 : 0 ≤ rhoFast) (hFast1 : rhoFast ≤ 1)
    (hSlow0 : 0 ≤ rhoSlow) (hSlow1 : rhoSlow ≤ 1)
    (hstate : ∀ e, |(state e).fast| ≤ 1 ∧ |(state e).slow| ≤ 1) :
    ∀ e, |(contextGraphTraceStep rhoFast rhoSlow state contextActivity e).fast| ≤ 1 ∧
      |(contextGraphTraceStep rhoFast rhoSlow state contextActivity e).slow| ≤ 1 := by
  apply graph_trace_update_preserves_unit_bound
    rhoFast rhoSlow state (positiveContextNodeActivity contextActivity)
    (positiveContextNodeActivity contextActivity) hFast0 hFast1 hSlow0 hSlow1 hstate
  · intro node
    have h := (positive_context_node_activity_range contextActivity node)
    exact abs_le.mpr ⟨by linarith, h.2⟩
  · intro node
    have h := (positive_context_node_activity_range contextActivity node)
    exact abs_le.mpr ⟨by linarith, h.2⟩

def contextGraphTraceRun (rhoFast rhoSlow : ℝ)
    (contexts : List NeuronField) (state : EdgeId → DualTrace) :
    EdgeId → DualTrace :=
  contexts.foldl (fun s context =>
    contextGraphTraceStep rhoFast rhoSlow s context) state

theorem context_graph_trace_run_chunk_equivalence (rhoFast rhoSlow : ℝ)
    (state : EdgeId → DualTrace) (xs ys : List NeuronField) :
    contextGraphTraceRun rhoFast rhoSlow (xs ++ ys) state =
      contextGraphTraceRun rhoFast rhoSlow ys
        (contextGraphTraceRun rhoFast rhoSlow xs state) := by
  simp [contextGraphTraceRun, List.foldl_append]

theorem predictive_graph_step_preserves_unit_bound
    (rhoFast rhoSlow : ℝ) (state : EdgeId → DualTrace)
    (online target prediction : NeuronField)
    (hFast0 : 0 ≤ rhoFast) (hFast1 : rhoFast ≤ 1)
    (hSlow0 : 0 ≤ rhoSlow) (hSlow1 : rhoSlow ≤ 1)
    (hstate : ∀ e, |(state e).fast| ≤ 1 ∧ |(state e).slow| ≤ 1) :
    ∀ e, |(predictiveGraphStep rhoFast rhoSlow state online target prediction e).fast| ≤ 1 ∧
      |(predictiveGraphStep rhoFast rhoSlow state online target prediction e).slow| ≤ 1 := by
  apply graph_trace_update_preserves_unit_bound
    rhoFast rhoSlow state (onlineNodeActivity online)
    (targetNodeResidual target prediction) hFast0 hFast1 hSlow0 hSlow1 hstate
  · exact online_node_activity_bounded online
  · exact target_node_residual_bounded target prediction

def emaUpdate (beta old target : ℝ) : ℝ := convexUpdate beta old target

theorem ema_update_preserves_unit_bound (beta old target : ℝ)
    (hb0 : 0 ≤ beta) (hb1 : beta ≤ 1)
    (ho : |old| ≤ 1) (ht : |target| ≤ 1) :
    |emaUpdate beta old target| ≤ 1 := by
  exact convex_update_preserves_unit_bound beta old target hb0 hb1 ho ht

def dualTraceRun (rhoFast rhoSlow : ℝ) (xs : List (ℝ × ℝ))
    (state : DualTrace) : DualTrace :=
  xs.foldl (fun s sample =>
    dualTraceUpdate rhoFast rhoSlow s sample.1 sample.2) state

theorem dual_trace_run_chunk_equivalence (rhoFast rhoSlow : ℝ)
    (state : DualTrace) (xs ys : List (ℝ × ℝ)) :
    dualTraceRun rhoFast rhoSlow (xs ++ ys) state =
      dualTraceRun rhoFast rhoSlow ys (dualTraceRun rhoFast rhoSlow xs state) := by
  simp [dualTraceRun, List.foldl_append]

def graphTraceRun (rhoFast rhoSlow : ℝ)
    (observations : List ((Node → ℝ) × (Node → ℝ)))
    (state : EdgeId → DualTrace) : EdgeId → DualTrace :=
  observations.foldl (fun s observation =>
    graphTraceUpdate rhoFast rhoSlow s observation.1 observation.2) state

theorem graph_trace_run_chunk_equivalence (rhoFast rhoSlow : ℝ)
    (state : EdgeId → DualTrace)
    (xs ys : List ((Node → ℝ) × (Node → ℝ))) :
    graphTraceRun rhoFast rhoSlow (xs ++ ys) state =
      graphTraceRun rhoFast rhoSlow ys (graphTraceRun rhoFast rhoSlow xs state) := by
  simp [graphTraceRun, List.foldl_append]

theorem bounded_readout (α : Type) [DecidableEq α] (E : Finset α)
    (synapse activity : α → ℝ)
    (hs : ∀ x ∈ E, |synapse x| ≤ 1)
    (ha : ∀ x ∈ E, |activity x| ≤ 1) :
    |∑ x ∈ E, synapse x * activity x| ≤ E.card := by
  calc
    |∑ x ∈ E, synapse x * activity x| ≤
        ∑ x ∈ E, |synapse x * activity x| := by
      exact Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _x ∈ E, (1 : ℝ) := by
      apply Finset.sum_le_sum
      intro x hx
      rw [abs_mul]
      calc
        |synapse x| * |activity x| ≤ 1 * |activity x| :=
          mul_le_mul_of_nonneg_right (hs x hx) (abs_nonneg _)
        _ ≤ 1 * 1 := mul_le_mul_of_nonneg_left (ha x hx) (by norm_num)
        _ = 1 := by ring
    _ = E.card := by simp

noncomputable def incomingEdges (target : Node) : Finset EdgeId := by
  classical
  exact Finset.univ.filter (fun e => (edgeEnds e).2 = target)

noncomputable def graphReadout (mix : ℝ) (state : EdgeId → DualTrace)
    (activity : Node → ℝ) (target : Node) : ℝ := by
  classical
  exact ∑ e ∈ incomingEdges target,
    mixedTrace mix (state e) * activity (edgeEnds e).1

theorem graph_readout_bounded_by_indegree (mix : ℝ)
    (state : EdgeId → DualTrace) (activity : Node → ℝ) (target : Node)
    (hm0 : 0 ≤ mix) (hm1 : mix ≤ 1)
    (hstate : ∀ e, |(state e).fast| ≤ 1 ∧ |(state e).slow| ≤ 1)
    (ha : ∀ node, |activity node| ≤ 1) :
    |graphReadout mix state activity target| ≤ (incomingEdges target).card := by
  classical
  unfold graphReadout
  apply bounded_readout EdgeId (incomingEdges target)
    (fun e => mixedTrace mix (state e))
    (fun e => activity (edgeEnds e).1)
  · intro e _
    exact mixed_trace_preserves_unit_bound mix (state e) hm0 hm1
      (hstate e).1 (hstate e).2
  · intro e _
    exact ha (edgeEnds e).1

abbrev SharedLatent := NeuronField

inductive Modality
  | text
  | image
  | audio
  | video
  deriving DecidableEq

structure TargetQuery where
  modality : Modality
  firstPosition : Nat
  lastPosition : Nat
  horizon : Nat
  ordered : firstPosition ≤ lastPosition

structure JEPAExample where
  context : SharedLatent
  target : SharedLatent
  query : TargetQuery
  contextPositions : Finset Nat
  targetPositions : Finset Nat
  viewsSeparate : Disjoint contextPositions targetPositions

def queryPrediction (predictor : SharedLatent → TargetQuery → SharedLatent)
    (ex : JEPAExample) : SharedLatent :=
  predictor ex.context ex.query

def jepaPredictionLoss (predict target : SharedLatent) : ℝ :=
  ∑ c : CircuitId, ∑ m : MicroId, ∑ n : NeuronId,
    (predict c m n - target c m n) ^ 2

def queryPredictionLoss
    (predictor : SharedLatent → TargetQuery → SharedLatent)
    (ex : JEPAExample) : ℝ :=
  jepaPredictionLoss (queryPrediction predictor ex) ex.target

theorem query_prediction_target_noninterference
    (predictor : SharedLatent → TargetQuery → SharedLatent)
    (first second : JEPAExample)
    (hcontext : first.context = second.context)
    (hquery : first.query = second.query) :
    queryPrediction predictor first = queryPrediction predictor second := by
  simp [queryPrediction, hcontext, hquery]

theorem jepa_example_views_are_separate (ex : JEPAExample) :
    Disjoint ex.contextPositions ex.targetPositions :=
  ex.viewsSeparate

theorem jepa_prediction_loss_nonnegative (predict target : SharedLatent) :
    0 ≤ jepaPredictionLoss predict target := by
  unfold jepaPredictionLoss
  apply Finset.sum_nonneg
  intro c _
  apply Finset.sum_nonneg
  intro m _
  apply Finset.sum_nonneg
  intro n _
  positivity

/-!
An upload ticket abstracts a chunk's generation, identifier, checksum, and
protocol phase. The model does not contain payload bytes or prove host-memory
ownership. It specifies metadata preservation and enables a compute consumer
only after upload completion; the C/OpenCL runtime tests check the byte owner
and event correspondence.
-/
inductive UploadPhase
  | free
  | staged
  | enqueued
  | deviceComplete
  | computing
  | complete
  | failed
  deriving DecidableEq, Repr

structure UploadTicket where
  generation : Nat
  chunkId : Nat
  checksum : Nat
  phase : UploadPhase
  deriving DecidableEq, Repr

def stageNextUpload (ticket : UploadTicket) (chunkId checksum : Nat) :
    Option UploadTicket :=
  match ticket.phase with
  | .free => some ⟨ticket.generation + 1, chunkId, checksum, .staged⟩
  | .complete => some ⟨ticket.generation + 1, chunkId, checksum, .staged⟩
  | .failed => some ⟨ticket.generation + 1, chunkId, checksum, .staged⟩
  | .staged => none
  | .enqueued => none
  | .deviceComplete => none
  | .computing => none

def enqueueUpload (ticket : UploadTicket) : Option UploadTicket :=
  match ticket.phase with
  | .staged => some { ticket with phase := .enqueued }
  | _ => none

def finishUpload (ticket : UploadTicket) : Option UploadTicket :=
  match ticket.phase with
  | .enqueued => some { ticket with phase := .deviceComplete }
  | _ => none

def enqueueChunkCompute (ticket : UploadTicket) : Option UploadTicket :=
  match ticket.phase with
  | .deviceComplete => some { ticket with phase := .computing }
  | _ => none

def finishChunkCompute (ticket : UploadTicket) : Option UploadTicket :=
  match ticket.phase with
  | .computing => some { ticket with phase := .complete }
  | _ => none

def commitChunkState (oldState newState : Nat) (ticket : UploadTicket) : Nat :=
  match ticket.phase with
  | .complete => newState
  | _ => oldState

def commitChunkForGeneration (activeGeneration oldState newState : Nat)
    (ticket : UploadTicket) : Nat :=
  if ticket.phase = .complete ∧ ticket.generation = activeGeneration then
    newState
  else
    oldState

theorem queued_upload_keeps_owner_identity (ticket next : UploadTicket)
    (h : enqueueUpload ticket = some next) :
    next.generation = ticket.generation ∧ next.chunkId = ticket.chunkId ∧
      next.checksum = ticket.checksum ∧ next.phase = .enqueued := by
  cases ticket with
  | mk generation chunkId checksum phase =>
      cases next with
      | mk nextGeneration nextChunkId nextChecksum nextPhase =>
          cases phase <;> simp_all [enqueueUpload]

theorem in_flight_upload_cannot_be_reused (ticket : UploadTicket)
    (h : ticket.phase = .enqueued) (chunkId checksum : Nat) :
    stageNextUpload ticket chunkId checksum = none := by
  cases ticket with
  | mk generation chunkId' checksum' phase =>
      simp at h
      subst phase
      rfl

theorem compute_requires_completed_upload (ticket next : UploadTicket)
    (h : enqueueChunkCompute ticket = some next) :
    ticket.phase = .deviceComplete ∧ next.phase = .computing ∧
      next.generation = ticket.generation ∧ next.chunkId = ticket.chunkId ∧
      next.checksum = ticket.checksum := by
  cases ticket with
  | mk generation chunkId checksum phase =>
      cases next with
      | mk nextGeneration nextChunkId nextChecksum nextPhase =>
          cases phase <;> simp_all [enqueueChunkCompute]

theorem failed_chunk_does_not_commit (ticket : UploadTicket)
    (h : ticket.phase = .failed) (oldState newState : Nat) :
    commitChunkState oldState newState ticket = oldState := by
  simp [commitChunkState, h]

theorem completed_chunk_selects_new_state (ticket : UploadTicket)
    (h : ticket.phase = .complete) (oldState newState : Nat) :
    commitChunkState oldState newState ticket = newState := by
  simp [commitChunkState, h]

theorem stale_generation_cannot_commit (ticket : UploadTicket)
    (hphase : ticket.phase = .complete)
    (hgeneration : ticket.generation ≠ activeGeneration)
    (oldState newState : Nat) :
    commitChunkForGeneration activeGeneration oldState newState ticket = oldState := by
  simp [commitChunkForGeneration, hphase, hgeneration]

theorem restaging_increments_generation (ticket next : UploadTicket)
    (h : stageNextUpload ticket 17 23 = some next) :
    next.generation = ticket.generation + 1 ∧ next.chunkId = 17 ∧
      next.checksum = 23 ∧ next.phase = .staged := by
  cases ticket with
  | mk generation oldChunkId oldChecksum phase =>
      cases next with
      | mk nextGeneration nextChunkId nextChecksum nextPhase =>
          cases phase <;> simp_all [stageNextUpload]

end

end AMA10
