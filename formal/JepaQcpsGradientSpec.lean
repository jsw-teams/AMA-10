module

import AMA10Formal
import JepaQcpsSpec
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp

open scoped BigOperators
open AMA10.JepaQcpsSpec

/-!
Single-step QCPS state-gradient specification over ℝ.

The finite matrix `synapse` represents the finite-edge message map after edge
weights and degree normalization have been aggregated by source/destination.
This file proves the local state VJP for one prospective update. It does not
formalize QCPS parameter gradients, the complete K-step reverse traversal, or
C/OpenCL refinement.
-/

namespace AMA10.JepaQcpsGradientSpec

noncomputable section

abbrev Vector (V : Nat) := Fin V → ℝ
abbrev SynapseMatrix (V : Nat) := Fin V → Fin V → ℝ

structure StateCotangent (V : Nat) where
  dPotential : Vector V
  dActivity : Vector V

def linearMessage {V : Nat} (synapse : SynapseMatrix V)
    (activity : Vector V) : Vector V :=
  fun node => ∑ source : Fin V, synapse node source * activity source

/-! Aggregate each normalized edge weight into the matrix entry indexed by its
destination and source. Parallel edges with the same endpoints are summed. -/
def graphSynapseMatrix {V E : Nat} (graph : FiniteGraph V E)
    (edge_r gate : Fin E → ℝ) : SynapseMatrix V :=
  fun node source =>
    ∑ edge ∈ AMA10.JepaQcpsSpec.incomingEdges graph node,
      if graph.source edge = source then
        edge_r edge * gate edge /
          Real.sqrt (AMA10.JepaQcpsSpec.normalizedDegree graph node : ℝ)
      else 0

theorem qcps_graph_synapse_denominator_positive {V E : Nat}
    (graph : FiniteGraph V E) (node : Fin V) :
    0 < Real.sqrt (AMA10.JepaQcpsSpec.normalizedDegree graph node : ℝ) := by
  have hdegree : (0 : ℝ) <
      (AMA10.JepaQcpsSpec.normalizedDegree graph node : ℝ) := by
    exact_mod_cast AMA10.JepaQcpsSpec.normalized_degree_positive graph node
  exact Real.sqrt_pos.2 hdegree

theorem graph_matrix_message_eq_edge_message {V E : Nat}
    (graph : FiniteGraph V E) (edge_r gate : Fin E → ℝ)
    (activity : Vector V) (node : Fin V) :
    linearMessage (graphSynapseMatrix graph edge_r gate) activity node =
      AMA10.JepaQcpsSpec.synapticMessage graph edge_r gate activity node := by
  classical
  let denominator :=
    Real.sqrt (AMA10.JepaQcpsSpec.normalizedDegree graph node : ℝ)
  have hsum_swap :
      linearMessage (graphSynapseMatrix graph edge_r gate) activity node =
        ∑ edge ∈ AMA10.JepaQcpsSpec.incomingEdges graph node,
          ∑ source : Fin V,
            (if graph.source edge = source then
              edge_r edge * gate edge / denominator else 0) * activity source := by
    unfold linearMessage graphSynapseMatrix
    calc
      (∑ source : Fin V,
          (∑ edge ∈ AMA10.JepaQcpsSpec.incomingEdges graph node,
            if graph.source edge = source then
              edge_r edge * gate edge /
                Real.sqrt (AMA10.JepaQcpsSpec.normalizedDegree graph node : ℝ) else 0) *
              activity source) =
        ∑ source : Fin V, ∑ edge ∈ AMA10.JepaQcpsSpec.incomingEdges graph node,
          (if graph.source edge = source then
            edge_r edge * gate edge /
              Real.sqrt (AMA10.JepaQcpsSpec.normalizedDegree graph node : ℝ) else 0) *
            activity source := by
              apply Finset.sum_congr rfl
              intro source _
              rw [Finset.sum_mul]
      _ = ∑ edge ∈ AMA10.JepaQcpsSpec.incomingEdges graph node, ∑ source : Fin V,
          (if graph.source edge = source then
            edge_r edge * gate edge / denominator else 0) * activity source := by
              rw [Finset.sum_comm]
  rw [hsum_swap]
  simp only [AMA10.JepaQcpsSpec.synapticMessage]
  calc
    (∑ edge ∈ AMA10.JepaQcpsSpec.incomingEdges graph node,
        ∑ source : Fin V,
          (if graph.source edge = source then
            edge_r edge * gate edge / denominator else 0) * activity source) =
      ∑ edge ∈ AMA10.JepaQcpsSpec.incomingEdges graph node,
        (edge_r edge * gate edge / denominator) *
          activity (graph.source edge) := by
            apply Finset.sum_congr rfl
            intro edge hedge
            rw [Finset.sum_eq_single (graph.source edge)]
            · simp
            · intro source hsource hne
              simp [hne.symm]
            · simp
    _ = (∑ edge ∈ AMA10.JepaQcpsSpec.incomingEdges graph node,
          edge_r edge * gate edge * activity (graph.source edge)) /
        denominator := by
          calc
            (∑ edge ∈ AMA10.JepaQcpsSpec.incomingEdges graph node,
                (edge_r edge * gate edge / denominator) *
                  activity (graph.source edge)) =
              ∑ edge ∈ AMA10.JepaQcpsSpec.incomingEdges graph node,
                (edge_r edge * gate edge * activity (graph.source edge)) /
                  denominator := by
                    apply Finset.sum_congr rfl
                    intro edge hedge
                    ring
            _ = (∑ edge ∈ AMA10.JepaQcpsSpec.incomingEdges graph node,
                  edge_r edge * gate edge * activity (graph.source edge)) /
                denominator := by
                  rw [Finset.sum_div]
    _ = (∑ edge ∈ AMA10.JepaQcpsSpec.incomingEdges graph node,
          edge_r edge * gate edge * activity (graph.source edge)) /
        Real.sqrt (AMA10.JepaQcpsSpec.normalizedDegree graph node : ℝ) := by
          simp [denominator]

def stepPotential {V : Nat} (rho : Vector V) (synapse : SynapseMatrix V)
    (seed bias potential activity : Vector V) : Vector V :=
  fun node =>
    rho node * potential node + (1 - rho node) *
      (linearMessage synapse activity node + seed node + bias node)

def potentialDirection {V : Nat} (rho : Vector V)
    (synapse : SynapseMatrix V) (dPotential dActivity : Vector V) :
    Vector V :=
  fun node => rho node * dPotential node + (1 - rho node) *
    linearMessage synapse dActivity node

def perturb {V : Nat} (value direction : Vector V) (t : ℝ) : Vector V :=
  fun i => value i + t * direction i

def stepPotentialOnPerturbation {V : Nat} (rho : Vector V)
    (synapse : SynapseMatrix V) (seed bias potential activity
      dPotential dActivity : Vector V) (t : ℝ) : Vector V :=
  stepPotential rho synapse seed bias
    (perturb potential dPotential t) (perturb activity dActivity t)

/-! The explicit affine path is extensionally the single-step forward map on
the perturbed state; `stepPotentialPath_matches_perturbed_forward` proves the
equivalence using linearity of the finite synapse matrix. -/
def stepPotentialPath {V : Nat} (rho : Vector V)
    (synapse : SynapseMatrix V) (seed bias potential activity
      dPotential dActivity : Vector V) (t : ℝ) : Vector V :=
  fun node => stepPotential rho synapse seed bias potential activity node +
    t * potentialDirection rho synapse dPotential dActivity node

def activationDirection {V : Nat} (outputPotential outputPotentialDirection :
    Vector V) : Vector V :=
  fun node => (1 - (Real.tanh (outputPotential node)) ^ 2) *
    outputPotentialDirection node

def preactivationCotangent {V : Nat} (outputPotential : Vector V)
    (cotangent : StateCotangent V) : Vector V :=
  fun node => cotangent.dPotential node + cotangent.dActivity node *
    (1 - (Real.tanh (outputPotential node)) ^ 2)

def stateVJP {V : Nat} (rho : Vector V) (synapse : SynapseMatrix V)
    (outputPotential : Vector V) (cotangent : StateCotangent V) :
    StateCotangent V :=
  let dPre := preactivationCotangent outputPotential cotangent
  { dPotential := fun node => rho node * dPre node
    dActivity := fun source =>
      ∑ node : Fin V, synapse node source * ((1 - rho node) * dPre node) }

def pairing {V : Nat} (left right : Vector V) : ℝ :=
  ∑ i : Fin V, left i * right i

theorem hasDerivAt_real_tanh (x : ℝ) :
    HasDerivAt Real.tanh (1 - (Real.tanh x) ^ 2) x := by
  have hcosh : Real.cosh x ≠ 0 := (Real.cosh_pos x).ne'
  have hquot := (Real.hasDerivAt_sinh x).div
    (Real.hasDerivAt_cosh x) hcosh
  convert hquot using 1
  · funext y
    exact Real.tanh_eq_sinh_div_cosh y
  · rw [Real.tanh_eq_sinh_div_cosh]
    field_simp

theorem hasDerivAt_real_tanh_affine (base slope : ℝ) :
    HasDerivAt (fun t => Real.tanh (base + t * slope))
      ((1 - (Real.tanh base) ^ 2) * slope) 0 := by
  have hid := (hasDerivAt_id (0 : ℝ)).mul_const slope
  have haffine : HasDerivAt (fun t => base + t * slope) slope 0 := by
    simpa using hid.const_add base
  have hcomp := HasDerivAt.comp_of_eq 0 (hasDerivAt_real_tanh base)
    haffine (by simp)
  simpa only [Function.comp_def] using hcomp

lemma linearMessage_affine_path {V : Nat} (synapse : SynapseMatrix V)
    (activity direction : Vector V) (t : ℝ) (node : Fin V) :
    linearMessage synapse (perturb activity direction t) node =
      linearMessage synapse activity node +
        t * linearMessage synapse direction node := by
  unfold linearMessage perturb
  calc
    (∑ source : Fin V,
        synapse node source * (activity source + t * direction source)) =
      ∑ source : Fin V,
        (synapse node source * activity source +
          t * (synapse node source * direction source)) := by
            apply Finset.sum_congr rfl
            intro source _
            ring
    _ = (∑ source : Fin V, synapse node source * activity source) +
        ∑ source : Fin V, t * (synapse node source * direction source) :=
          Finset.sum_add_distrib
    _ = (∑ source : Fin V, synapse node source * activity source) +
        t * (∑ source : Fin V, synapse node source * direction source) := by
          rw [← Finset.mul_sum]

set_option maxHeartbeats 500000 in
lemma stepPotentialPath_affine {V : Nat} (rho : Vector V)
    (synapse : SynapseMatrix V) (seed bias potential activity
      dPotential dActivity : Vector V) (t : ℝ) (node : Fin V) :
    stepPotentialOnPerturbation rho synapse seed bias potential activity
        dPotential dActivity t node =
      stepPotential rho synapse seed bias potential activity node +
        t * potentialDirection rho synapse dPotential dActivity node := by
  simp only [stepPotentialOnPerturbation, stepPotential, potentialDirection, perturb]
  rw [linearMessage_affine_path synapse activity dActivity t node]
  ring

theorem stepPotentialPath_matches_perturbed_forward {V : Nat} (rho : Vector V)
    (synapse : SynapseMatrix V) (seed bias potential activity
      dPotential dActivity : Vector V) (t : ℝ) (node : Fin V) :
    stepPotentialOnPerturbation rho synapse seed bias potential activity
        dPotential dActivity t node =
      stepPotentialPath rho synapse seed bias potential activity
        dPotential dActivity t node :=
  stepPotentialPath_affine rho synapse seed bias potential activity
    dPotential dActivity t node

set_option maxHeartbeats 500000 in
theorem hasDerivAt_stepPotentialPath {V : Nat} (rho : Vector V)
    (synapse : SynapseMatrix V) (seed bias potential activity
      dPotential dActivity : Vector V) (node : Fin V) :
    HasDerivAt
      (fun t => stepPotentialPath rho synapse seed bias potential activity
        dPotential dActivity t node)
      (potentialDirection rho synapse dPotential dActivity node) 0 := by
  have haffine : HasDerivAt
      (fun t => stepPotential rho synapse seed bias potential activity node +
        t * potentialDirection rho synapse dPotential dActivity node)
      (potentialDirection rho synapse dPotential dActivity node) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const
      (potentialDirection rho synapse dPotential dActivity node)).const_add
        (stepPotential rho synapse seed bias potential activity node)
  simpa [stepPotentialPath] using haffine

theorem hasDerivAt_stepActivityPath {V : Nat} (rho : Vector V)
    (synapse : SynapseMatrix V) (seed bias potential activity
      dPotential dActivity : Vector V) (node : Fin V) :
    HasDerivAt
      (fun t => Real.tanh (stepPotentialPath rho synapse seed bias potential
        activity dPotential dActivity t node))
      (activationDirection
        (stepPotentialPath rho synapse seed bias potential activity
          dPotential dActivity 0)
        (potentialDirection rho synapse dPotential dActivity) node) 0 := by
  have h := hasDerivAt_real_tanh_affine
    (stepPotential rho synapse seed bias potential activity node)
    (potentialDirection rho synapse dPotential dActivity node)
  simpa [activationDirection, stepPotentialPath] using h

theorem finite_matrix_transpose_pairing {V : Nat}
    (synapse : SynapseMatrix V) (left right : Vector V) :
    pairing left (linearMessage synapse right) =
      pairing (fun source => ∑ node : Fin V,
        synapse node source * left node) right := by
  unfold pairing linearMessage
  calc
    (∑ node : Fin V, left node *
        (∑ source : Fin V, synapse node source * right source)) =
      ∑ node : Fin V, ∑ source : Fin V,
        left node * (synapse node source * right source) := by
          apply Finset.sum_congr rfl
          intro node _
          rw [Finset.mul_sum]
    _ = ∑ source : Fin V, ∑ node : Fin V,
        (synapse node source * left node) * right source := by
          rw [Finset.sum_comm]
          apply Finset.sum_congr rfl
          intro source _
          apply Finset.sum_congr rfl
          intro node _
          ring
    _ = ∑ source : Fin V,
        (∑ node : Fin V, synapse node source * left node) * right source := by
          apply Finset.sum_congr rfl
          intro source _
          rw [← Finset.sum_mul]

theorem state_vjp_directional_pairing {V : Nat}
    (rho : Vector V) (synapse : SynapseMatrix V)
    (outputPotential : Vector V) (cotangent : StateCotangent V)
    (dPotential dActivity : Vector V) :
    pairing cotangent.dPotential
        (potentialDirection rho synapse dPotential dActivity) +
      pairing cotangent.dActivity
        (activationDirection outputPotential
          (potentialDirection rho synapse dPotential dActivity)) =
    pairing (stateVJP rho synapse outputPotential cotangent).dPotential dPotential +
      pairing (stateVJP rho synapse outputPotential cotangent).dActivity dActivity := by
  have hcollapse :
      pairing cotangent.dPotential
          (potentialDirection rho synapse dPotential dActivity) +
        pairing cotangent.dActivity
          (activationDirection outputPotential
            (potentialDirection rho synapse dPotential dActivity)) =
      pairing (preactivationCotangent outputPotential cotangent)
        (potentialDirection rho synapse dPotential dActivity) := by
    unfold pairing activationDirection preactivationCotangent
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro node _
    ring
  have hpush :
      pairing (preactivationCotangent outputPotential cotangent)
          (potentialDirection rho synapse dPotential dActivity) =
        pairing (fun node => rho node *
            preactivationCotangent outputPotential cotangent node) dPotential +
          pairing (fun source => ∑ node : Fin V,
            synapse node source *
              ((1 - rho node) * preactivationCotangent outputPotential cotangent node))
            dActivity := by
    have htranspose := finite_matrix_transpose_pairing synapse
      (fun node => (1 - rho node) *
        preactivationCotangent outputPotential cotangent node) dActivity
    simp only [pairing] at htranspose
    simp only [pairing, potentialDirection]
    calc
      (∑ node : Fin V,
          preactivationCotangent outputPotential cotangent node *
            (rho node * dPotential node +
              (1 - rho node) * linearMessage synapse dActivity node)) =
        (∑ node : Fin V,
          rho node * preactivationCotangent outputPotential cotangent node *
            dPotential node) +
          ∑ node : Fin V,
            ((1 - rho node) * preactivationCotangent outputPotential cotangent node) *
              linearMessage synapse dActivity node := by
              rw [← Finset.sum_add_distrib]
              apply Finset.sum_congr rfl
              intro node _
              ring
      _ =
        (∑ node : Fin V,
          rho node * preactivationCotangent outputPotential cotangent node *
            dPotential node) +
          ∑ source : Fin V, (∑ node : Fin V,
            synapse node source *
              ((1 - rho node) * preactivationCotangent outputPotential cotangent node))
            * dActivity source := by
              rw [htranspose]
  calc
    _ = pairing (preactivationCotangent outputPotential cotangent)
          (potentialDirection rho synapse dPotential dActivity) := hcollapse
    _ = pairing (fun node => rho node *
          preactivationCotangent outputPotential cotangent node) dPotential +
        pairing (fun source => ∑ node : Fin V,
          synapse node source *
            ((1 - rho node) * preactivationCotangent outputPotential cotangent node))
          dActivity := hpush
    _ = pairing (stateVJP rho synapse outputPotential cotangent).dPotential dPotential +
        pairing (stateVJP rho synapse outputPotential cotangent).dActivity dActivity := by
          rfl

end

end AMA10.JepaQcpsGradientSpec
