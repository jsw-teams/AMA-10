module

import AMA10Formal
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring

/-!
Finite graph and finite-time specification of AMA's co-activity fast/slow
synaptic traces and their exact reverse recurrence.

The forward trace equations follow `k_jepa_context_seq` in
`src/kernels/ama10_ocl_kernels.c`: after activity `a_t` is formed,
`pair_t[e] = a_t[source[e]] * a_t[target[e]]`,
`fast[t+1] = 0.90 * fast[t] + 0.10 * pair_t`, and
`slow[t+1] = 0.99 * slow[t] + 0.01 * pair_t`.

The activity Jacobian within a token is an explicit input. This isolates the
cross-token trace calculus from the same-token sparse node/hub derivative. The
reverse recurrence here carries cotangents through both traces and activity
history exactly. `ama10_jepa_core_backward_f32` now implements this recurrence
with 32-token trace checkpoints and replay, carries adjoints across chunk
boundaries, and accepts terminal fast/slow/activity cotangents. The separate
`JepaNodeVjpSpec` module defines and proves the finite 768-cell/48-micro/12-
circuit local Jacobian transpose. Together these mathematical specifications
cover the recurrence and local hierarchy; they do not mechanically prove that
the C/OpenCL implementation refines the Lean functions or characterize device
floating-point rounding.

`CotangentState` is the terminal seed, including cotangents for activity,
fast trace, and slow trace. `sequencePairing` adds each token's activity
cotangent pairing and the terminal-state pairing; `reverseTraceSteps` applies
the exact reverse recurrence over a finite token list. The local activity
Jacobian remains an explicit input here; its concrete node/hub form is
specified separately in `JepaNodeVjpSpec`.
-/

namespace AMA10.JepaTraceBpttSpec

noncomputable section

open scoped BigOperators

abbrev Nodes (V : Nat) := Fin V → ℝ
abbrev Edges (E : Nat) := Fin E → ℝ

structure FiniteGraph (V E : Nat) where
  source : Fin E → Fin V
  target : Fin E → Fin V

def dot {n : Nat} (x y : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, x i * y i

def matrixVector {m n : Nat} (matrix : Fin m → Fin n → ℝ)
    (vector : Fin n → ℝ) : Fin m → ℝ :=
  fun i => ∑ j : Fin n, matrix i j * vector j

def matrixTransposeVector {m n : Nat} (matrix : Fin m → Fin n → ℝ)
    (vector : Fin m → ℝ) : Fin n → ℝ :=
  fun j => ∑ i : Fin m, matrix i j * vector i

theorem dot_matrix_transpose {m n : Nat}
    (matrix : Fin m → Fin n → ℝ) (x : Fin n → ℝ) (y : Fin m → ℝ) :
    dot y (matrixVector matrix x) = dot (matrixTransposeVector matrix y) x := by
  unfold dot matrixVector matrixTransposeVector
  calc
    (∑ i : Fin m, y i * (∑ j : Fin n, matrix i j * x j)) =
        ∑ i : Fin m, ∑ j : Fin n, y i * (matrix i j * x j) := by
      apply Finset.sum_congr rfl
      intro i _
      rw [Finset.mul_sum]
    _ = ∑ j : Fin n, ∑ i : Fin m, (matrix i j * y i) * x j := by
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro j _
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ = ∑ j : Fin n, (∑ i : Fin m, matrix i j * y i) * x j := by
      apply Finset.sum_congr rfl
      intro j _
      rw [← Finset.sum_mul]

theorem dot_add_right {n : Nat} (x y z : Fin n → ℝ) :
    dot x (fun i => y i + z i) = dot x y + dot x z := by
  simp [dot, Finset.sum_add_distrib, mul_add]

theorem dot_add_left {n : Nat} (x y z : Fin n → ℝ) :
    dot (fun i => x i + y i) z = dot x z + dot y z := by
  simp [dot, Finset.sum_add_distrib, add_mul]

theorem dot_scalar_right {n : Nat} (c : ℝ) (x y : Fin n → ℝ) :
    dot x (fun i => c * y i) = c * dot x y := by
  unfold dot
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem dot_scalar_left {n : Nat} (c : ℝ) (x y : Fin n → ℝ) :
    dot (fun i => c * x i) y = c * dot x y := by
  unfold dot
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  ring

structure ActivityJacobian (V E : Nat) where
  previousActivity : Fin V → Fin V → ℝ
  fastTrace : Fin V → Fin E → ℝ
  slowTrace : Fin V → Fin E → ℝ

def activityTangent {V E : Nat} (jac : ActivityJacobian V E)
    (dPrevious : Nodes V) (dFast dSlow : Edges E) : Nodes V :=
  fun node =>
    (matrixVector jac.previousActivity dPrevious node) +
      matrixVector jac.fastTrace dFast node +
      matrixVector jac.slowTrace dSlow node

def coactivityValue {V E : Nat} (graph : FiniteGraph V E)
    (activity : Nodes V) (edge : Fin E) : ℝ :=
  activity (graph.source edge) * activity (graph.target edge)

def coactivityJacobian {V E : Nat} (graph : FiniteGraph V E)
    (activity : Nodes V) : Fin E → Fin V → ℝ :=
  fun edge node =>
    (if graph.source edge = node then activity (graph.target edge) else 0) +
      (if graph.target edge = node then activity (graph.source edge) else 0)

def coactivityTangent {V E : Nat} (graph : FiniteGraph V E)
    (activity : Nodes V) (dActivity : Nodes V) : Edges E :=
  matrixVector (coactivityJacobian graph activity) dActivity

def coactivityAdjoint {V E : Nat} (graph : FiniteGraph V E)
    (activity : Nodes V) (dPair : Edges E) : Nodes V :=
  matrixTransposeVector (coactivityJacobian graph activity) dPair

theorem coactivity_tangent_product_rule {V E : Nat}
    (graph : FiniteGraph V E) (activity dActivity : Nodes V) (edge : Fin E) :
    coactivityTangent graph activity dActivity edge =
      dActivity (graph.source edge) * activity (graph.target edge) +
        activity (graph.source edge) * dActivity (graph.target edge) := by
  classical
  unfold coactivityTangent matrixVector coactivityJacobian
  calc
    (∑ node : Fin V,
        ((if graph.source edge = node then activity (graph.target edge) else 0) +
          (if graph.target edge = node then activity (graph.source edge) else 0)) *
          dActivity node) =
        ∑ node : Fin V,
          ((if graph.source edge = node then
            activity (graph.target edge) * dActivity node else 0) +
          (if graph.target edge = node then
            activity (graph.source edge) * dActivity node else 0)) := by
      apply Finset.sum_congr rfl
      intro node _
      split_ifs <;> ring
    _ = (∑ node : Fin V,
          if graph.source edge = node then
            activity (graph.target edge) * dActivity node else 0) +
        ∑ node : Fin V,
          if graph.target edge = node then
            activity (graph.source edge) * dActivity node else 0 := by
      rw [Finset.sum_add_distrib]
    _ = dActivity (graph.source edge) * activity (graph.target edge) +
        activity (graph.source edge) * dActivity (graph.target edge) := by
      simp [mul_comm]

theorem dot_coactivity_transpose {V E : Nat}
    (graph : FiniteGraph V E) (activity : Nodes V)
    (dActivity : Nodes V) (dPair : Edges E) :
    dot dPair (coactivityTangent graph activity dActivity) =
      dot (coactivityAdjoint graph activity dPair) dActivity := by
  exact dot_matrix_transpose (coactivityJacobian graph activity) dActivity dPair

def traceFastStep {V E : Nat} (graph : FiniteGraph V E) (rho : ℝ)
    (activity : Nodes V) (fast : Edges E) : Edges E :=
  fun edge => rho * fast edge + (1 - rho) * coactivityValue graph activity edge

def traceSlowStep {V E : Nat} (graph : FiniteGraph V E) (rho : ℝ)
    (activity : Nodes V) (slow : Edges E) : Edges E :=
  fun edge => rho * slow edge + (1 - rho) * coactivityValue graph activity edge

def traceFastTangent {V E : Nat} (graph : FiniteGraph V E) (rho : ℝ)
    (activity : Nodes V) (dActivity : Nodes V) (dFast : Edges E) : Edges E :=
  fun edge => rho * dFast edge +
    (1 - rho) * coactivityTangent graph activity dActivity edge

def traceSlowTangent {V E : Nat} (graph : FiniteGraph V E) (rho : ℝ)
    (activity : Nodes V) (dActivity : Nodes V) (dSlow : Edges E) : Edges E :=
  fun edge => rho * dSlow edge +
    (1 - rho) * coactivityTangent graph activity dActivity edge

structure TangentState (V E : Nat) where
  previousActivity : Nodes V
  fastTrace : Edges E
  slowTrace : Edges E

structure CotangentState (V E : Nat) where
  previousActivity : Nodes V
  fastTrace : Edges E
  slowTrace : Edges E

def zeroCotangent {V E : Nat} : CotangentState V E :=
  { previousActivity := fun _ => 0
    fastTrace := fun _ => 0
    slowTrace := fun _ => 0 }

def forwardTraceStep {V E : Nat} (graph : FiniteGraph V E)
    (rhoFast rhoSlow : ℝ) (jac : ActivityJacobian V E)
    (activity : Nodes V) (input : TangentState V E) : TangentState V E :=
  let dActivity := activityTangent jac input.previousActivity
    input.fastTrace input.slowTrace
  { previousActivity := dActivity
    fastTrace := traceFastTangent graph rhoFast activity dActivity input.fastTrace
    slowTrace := traceSlowTangent graph rhoSlow activity dActivity input.slowTrace }

def reverseTraceStep {V E : Nat} (graph : FiniteGraph V E)
    (rhoFast rhoSlow : ℝ) (jac : ActivityJacobian V E)
    (activity outputCotangent : Nodes V) (next : CotangentState V E) :
    CotangentState V E :=
  let pairCotangent := fun edge =>
    (1 - rhoFast) * next.fastTrace edge +
      (1 - rhoSlow) * next.slowTrace edge
  let activityCot := fun node =>
    outputCotangent node + next.previousActivity node +
      coactivityAdjoint graph activity pairCotangent node
  { previousActivity := matrixTransposeVector jac.previousActivity activityCot
    fastTrace := fun edge => rhoFast * next.fastTrace edge +
      matrixTransposeVector jac.fastTrace activityCot edge
    slowTrace := fun edge => rhoSlow * next.slowTrace edge +
      matrixTransposeVector jac.slowTrace activityCot edge }

theorem dot_activity_tangent_transpose {V E : Nat}
    (jac : ActivityJacobian V E) (dPrevious : Nodes V)
    (dFast dSlow : Edges E) (activityCotangent : Nodes V) :
    dot activityCotangent (activityTangent jac dPrevious dFast dSlow) =
      dot (matrixTransposeVector jac.previousActivity activityCotangent) dPrevious +
        dot (matrixTransposeVector jac.fastTrace activityCotangent) dFast +
        dot (matrixTransposeVector jac.slowTrace activityCotangent) dSlow := by
  unfold activityTangent
  rw [dot_add_right, dot_add_right]
  rw [dot_matrix_transpose, dot_matrix_transpose, dot_matrix_transpose]

theorem exact_one_step_trace_vjp {V E : Nat}
    (graph : FiniteGraph V E) (rhoFast rhoSlow : ℝ)
    (jac : ActivityJacobian V E) (activity outputCotangent : Nodes V)
    (input : TangentState V E) (next : CotangentState V E) :
    dot outputCotangent (forwardTraceStep graph rhoFast rhoSlow jac activity input).previousActivity +
      dot next.previousActivity (forwardTraceStep graph rhoFast rhoSlow jac activity input).previousActivity +
      dot next.fastTrace (forwardTraceStep graph rhoFast rhoSlow jac activity input).fastTrace +
      dot next.slowTrace (forwardTraceStep graph rhoFast rhoSlow jac activity input).slowTrace =
    dot (reverseTraceStep graph rhoFast rhoSlow jac activity outputCotangent next).previousActivity input.previousActivity +
      dot (reverseTraceStep graph rhoFast rhoSlow jac activity outputCotangent next).fastTrace input.fastTrace +
      dot (reverseTraceStep graph rhoFast rhoSlow jac activity outputCotangent next).slowTrace input.slowTrace := by
  let dActivity := activityTangent jac input.previousActivity input.fastTrace input.slowTrace
  let dPair := coactivityTangent graph activity dActivity
  let pairCotangent := fun edge =>
    (1 - rhoFast) * next.fastTrace edge + (1 - rhoSlow) * next.slowTrace edge
  let activityCotangent := fun node =>
    outputCotangent node + next.previousActivity node +
      coactivityAdjoint graph activity pairCotangent node
  let reverse := reverseTraceStep graph rhoFast rhoSlow jac activity outputCotangent next
  change dot outputCotangent dActivity + dot next.previousActivity dActivity +
      dot next.fastTrace
        (fun edge => rhoFast * input.fastTrace edge + (1 - rhoFast) * dPair edge) +
      dot next.slowTrace
        (fun edge => rhoSlow * input.slowTrace edge + (1 - rhoSlow) * dPair edge) =
    dot reverse.previousActivity input.previousActivity +
      dot reverse.fastTrace input.fastTrace + dot reverse.slowTrace input.slowTrace
  have hPair := dot_coactivity_transpose graph activity dActivity pairCotangent
  have hPairTerms :
      dot (coactivityAdjoint graph activity pairCotangent) dActivity =
        (1 - rhoFast) * dot next.fastTrace dPair +
          (1 - rhoSlow) * dot next.slowTrace dPair := by
    calc
      dot (coactivityAdjoint graph activity pairCotangent) dActivity =
          dot pairCotangent dPair := hPair.symm
      _ = (1 - rhoFast) * dot next.fastTrace dPair +
            (1 - rhoSlow) * dot next.slowTrace dPair := by
        change dot (fun edge =>
            (1 - rhoFast) * next.fastTrace edge +
              (1 - rhoSlow) * next.slowTrace edge) dPair = _
        rw [dot_add_left, dot_scalar_left, dot_scalar_left]
  have hActivity :
      dot activityCotangent dActivity =
        dot outputCotangent dActivity + dot next.previousActivity dActivity +
          (1 - rhoFast) * dot next.fastTrace dPair +
          (1 - rhoSlow) * dot next.slowTrace dPair := by
    dsimp [activityCotangent]
    rw [dot_add_left, dot_add_left, hPairTerms]
    ring
  have hActivityGrouped :
      dot activityCotangent dActivity =
        dot outputCotangent dActivity + dot next.previousActivity dActivity +
          ((1 - rhoFast) * dot next.fastTrace dPair +
            (1 - rhoSlow) * dot next.slowTrace dPair) := by
    rw [hActivity]
    ring
  have hForward :
      dot outputCotangent dActivity + dot next.previousActivity dActivity +
          dot next.fastTrace
            (fun edge => rhoFast * input.fastTrace edge +
              (1 - rhoFast) * dPair edge) +
          dot next.slowTrace
            (fun edge => rhoSlow * input.slowTrace edge +
              (1 - rhoSlow) * dPair edge) =
        dot activityCotangent dActivity +
          rhoFast * dot next.fastTrace input.fastTrace +
          rhoSlow * dot next.slowTrace input.slowTrace := by
    calc
      _ = dot outputCotangent dActivity + dot next.previousActivity dActivity +
            ((1 - rhoFast) * dot next.fastTrace dPair +
              (1 - rhoSlow) * dot next.slowTrace dPair) +
            (rhoFast * dot next.fastTrace input.fastTrace +
              rhoSlow * dot next.slowTrace input.slowTrace) := by
        rw [dot_add_right, dot_add_right, dot_scalar_right, dot_scalar_right,
          dot_scalar_right, dot_scalar_right]
        ring
      _ = dot activityCotangent dActivity +
            rhoFast * dot next.fastTrace input.fastTrace +
            rhoSlow * dot next.slowTrace input.slowTrace := by
        rw [← hActivityGrouped]
        ring
  have hReverse :
      dot (matrixTransposeVector jac.previousActivity activityCotangent)
          input.previousActivity +
        dot (fun edge => rhoFast * next.fastTrace edge +
          matrixTransposeVector jac.fastTrace activityCotangent edge) input.fastTrace +
        dot (fun edge => rhoSlow * next.slowTrace edge +
          matrixTransposeVector jac.slowTrace activityCotangent edge) input.slowTrace =
        dot activityCotangent dActivity +
          rhoFast * dot next.fastTrace input.fastTrace +
          rhoSlow * dot next.slowTrace input.slowTrace := by
    have hJac := dot_activity_tangent_transpose jac input.previousActivity
      input.fastTrace input.slowTrace activityCotangent
    calc
      _ = (dot (matrixTransposeVector jac.previousActivity activityCotangent)
              input.previousActivity +
            dot (matrixTransposeVector jac.fastTrace activityCotangent) input.fastTrace +
            dot (matrixTransposeVector jac.slowTrace activityCotangent) input.slowTrace) +
            (rhoFast * dot next.fastTrace input.fastTrace +
              rhoSlow * dot next.slowTrace input.slowTrace) := by
        rw [dot_add_left, dot_scalar_left, dot_add_left, dot_scalar_left]
        ring
      _ = dot activityCotangent dActivity +
            rhoFast * dot next.fastTrace input.fastTrace +
            rhoSlow * dot next.slowTrace input.slowTrace := by
        rw [← hJac]
        ring
  dsimp [reverse, reverseTraceStep]
  exact hForward.trans hReverse.symm

structure BpttStep (V E : Nat) where
  jacobian : ActivityJacobian V E
  activity : Nodes V
  outputCotangent : Nodes V

def statePairing {V E : Nat} (cotangent : CotangentState V E)
    (tangent : TangentState V E) : ℝ :=
  dot cotangent.previousActivity tangent.previousActivity +
    dot cotangent.fastTrace tangent.fastTrace +
    dot cotangent.slowTrace tangent.slowTrace

def reverseTraceSteps {V E : Nat} (graph : FiniteGraph V E)
    (rhoFast rhoSlow : ℝ) : List (BpttStep V E) → CotangentState V E → CotangentState V E
  | [], terminal => terminal
  | step :: rest, terminal =>
      reverseTraceStep graph rhoFast rhoSlow step.jacobian step.activity
        step.outputCotangent (reverseTraceSteps graph rhoFast rhoSlow rest terminal)

theorem reverse_trace_steps_append {V E : Nat}
    (graph : FiniteGraph V E) (rhoFast rhoSlow : ℝ)
    (first second : List (BpttStep V E)) (terminal : CotangentState V E) :
    reverseTraceSteps graph rhoFast rhoSlow (first ++ second) terminal =
      reverseTraceSteps graph rhoFast rhoSlow first
        (reverseTraceSteps graph rhoFast rhoSlow second terminal) := by
  induction first generalizing terminal with
  | nil => rfl
  | cons step rest ih =>
      simp only [List.cons_append, reverseTraceSteps]
      exact congrArg
        (reverseTraceStep graph rhoFast rhoSlow step.jacobian step.activity
          step.outputCotangent) (ih terminal)

def sequencePairing {V E : Nat} (graph : FiniteGraph V E)
    (rhoFast rhoSlow : ℝ) : List (BpttStep V E) → TangentState V E →
      CotangentState V E → ℝ
  | [], input, terminal => statePairing terminal input
  | step :: rest, input, terminal =>
      let after := forwardTraceStep graph rhoFast rhoSlow step.jacobian
        step.activity input
      dot step.outputCotangent after.previousActivity +
        sequencePairing graph rhoFast rhoSlow rest after terminal

theorem finite_time_trace_bptt {V E : Nat}
    (graph : FiniteGraph V E) (rhoFast rhoSlow : ℝ)
    (steps : List (BpttStep V E)) (input : TangentState V E)
    (terminal : CotangentState V E) :
    sequencePairing graph rhoFast rhoSlow steps input terminal =
      statePairing (reverseTraceSteps graph rhoFast rhoSlow steps terminal) input := by
  induction steps generalizing input with
  | nil =>
      simp [sequencePairing, reverseTraceSteps]
  | cons step rest ih =>
      let after := forwardTraceStep graph rhoFast rhoSlow step.jacobian
        step.activity input
      have htail :
          sequencePairing graph rhoFast rhoSlow rest after terminal =
            statePairing (reverseTraceSteps graph rhoFast rhoSlow rest terminal) after :=
        ih after
      have hstep := exact_one_step_trace_vjp graph rhoFast rhoSlow step.jacobian
        step.activity step.outputCotangent input
        (reverseTraceSteps graph rhoFast rhoSlow rest terminal)
      change dot step.outputCotangent after.previousActivity +
          sequencePairing graph rhoFast rhoSlow rest after terminal =
        statePairing
          (reverseTraceStep graph rhoFast rhoSlow step.jacobian step.activity
            step.outputCotangent (reverseTraceSteps graph rhoFast rhoSlow rest terminal))
          input
      rw [htail]
      calc
        _ = dot step.outputCotangent after.previousActivity +
              dot (reverseTraceSteps graph rhoFast rhoSlow rest terminal).previousActivity
                after.previousActivity +
              dot (reverseTraceSteps graph rhoFast rhoSlow rest terminal).fastTrace
                after.fastTrace +
              dot (reverseTraceSteps graph rhoFast rhoSlow rest terminal).slowTrace
                after.slowTrace := by
          simp only [statePairing]
          ring
        _ = statePairing
              (reverseTraceStep graph rhoFast rhoSlow step.jacobian step.activity
                step.outputCotangent (reverseTraceSteps graph rhoFast rhoSlow rest terminal))
              input := by
          simpa [statePairing] using hstep
