module

public import Mathlib.Algebra.BigOperators.Group.Finset.Basic
public import Mathlib.Basic.Real.Basic
public import Mathlib.Data.Fintype.Basic

/-!
# CORE finite event/layer reverse composition

An CORE synaptic state vector packs the node activity and fast/slow edge
traces. A hidden vector can be included in the same product vector. This file
proves that exact local JVP/VJP pairings compose over a finite sequence of
layers and then over a finite sequence of visible events. The reverse order is
therefore the layer reverse inside each event, followed by reverse event order;
parameter cotangents shared between steps are accumulated by the same pairing.

This is an abstract finite-composition theorem. Together with the local
operator proofs it establishes the calculus of the prescribed reverse chain.
It does not prove that the C/OpenCL implementation refines these equations or
that BF16/device rounding preserves the real-valued equalities.
-/

namespace AMA10.CoreEventReverse

noncomputable section

public abbrev Signal (n : Nat) := Fin n → ℝ

public def pairing {n : Nat} (x y : Signal n) : ℝ :=
  ∑ i : Fin n, x i * y i

/-- Forward directional propagation through maps ordered by `Fin steps`. -/
public def forwardChain {n : Nat} : (steps : Nat) →
    (Fin steps → Signal n → Signal n) → Signal n → Signal n
  | 0, _, dx => dx
  | steps + 1, jvp, dx =>
      forwardChain steps (fun i => jvp i.succ) (jvp 0 dx)

/-- Reverse cotangent propagation through the same maps in reverse order. -/
public def reverseChain {n : Nat} : (steps : Nat) →
    (Fin steps → Signal n → Signal n) → Signal n → Signal n
  | 0, _, cotangent => cotangent
  | steps + 1, vjp, cotangent =>
      vjp 0 (reverseChain steps (fun i => vjp i.succ) cotangent)

/-- If each local event/layer VJP is adjoint to its JVP, the entire finite
layer sequence is adjoint as well. -/
public theorem reverse_chain_pairing {n : Nat} :
    ∀ (steps : Nat)
      (jvp vjp : Fin steps → Signal n → Signal n),
      (∀ i cotangent direction,
        pairing cotangent (jvp i direction) =
          pairing (vjp i cotangent) direction) →
      ∀ cotangent direction,
        pairing cotangent (forwardChain steps jvp direction) =
          pairing (reverseChain steps vjp cotangent) direction := by
  intro steps
  induction steps with
  | zero =>
      intro jvp vjp _ cotangent direction
      rfl
  | succ steps ih =>
      intro jvp vjp hlocal cotangent direction
      calc
        pairing cotangent (forwardChain (steps + 1) jvp direction) =
            pairing cotangent
              (forwardChain steps (fun i => jvp i.succ) (jvp 0 direction)) := rfl
        _ = pairing
              (reverseChain steps (fun i => vjp i.succ) cotangent)
              (jvp 0 direction) :=
            ih (fun i => jvp i.succ) (fun i => vjp i.succ)
              (by
                intro i c d
                exact hlocal i.succ c d)
              cotangent (jvp 0 direction)
        _ = pairing
              (vjp 0 (reverseChain steps (fun i => vjp i.succ) cotangent))
              direction := hlocal 0
                (reverseChain steps (fun i => vjp i.succ) cotangent)
                direction
        _ = pairing (reverseChain (steps + 1) vjp cotangent) direction := rfl

/-- A visible event consists of a finite layer chain. Exact local pairings
compose first through layers and then through events. The resulting reverse
chain carries every component of the joint state vector (including activity,
fast traces, slow traces, hidden state, and any shared parameter coordinates).
-/
theorem event_layer_reverse_pairing {n events layers : Nat}
    (jvp vjp : Fin events → Fin layers → Signal n → Signal n)
    (hlocal : ∀ e l cotangent direction,
      pairing cotangent (jvp e l direction) =
        pairing (vjp e l cotangent) direction) :
    ∀ cotangent direction,
      pairing cotangent
          (forwardChain events
            (fun e => forwardChain layers (fun l => jvp e l)) direction) =
        pairing
          (reverseChain events
            (fun e => reverseChain layers (fun l => vjp e l)) cotangent)
          direction := by
  have layer_pairing : ∀ e cotangent direction,
      pairing cotangent (forwardChain layers (fun l => jvp e l) direction) =
        pairing (reverseChain layers (fun l => vjp e l) cotangent) direction := by
    intro e cotangent direction
    exact reverse_chain_pairing layers
      (fun l => jvp e l) (fun l => vjp e l)
      (by
        intro l c d
        exact hlocal e l c d)
      cotangent direction
  exact reverse_chain_pairing events
    (fun e => forwardChain layers (fun l => jvp e l))
    (fun e => reverseChain layers (fun l => vjp e l))
    (by
      intro e cotangent direction
      exact layer_pairing e cotangent direction)

end
end AMA10.CoreEventReverse
