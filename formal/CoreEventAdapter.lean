module

public import Mathlib.Algebra.BigOperators.Group.Finset.Basic
public import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
public import Mathlib.Algebra.BigOperators.Ring.Finset
public import Mathlib.Basic.Real.Basic
public import Mathlib.Data.Fintype.Basic
public import Mathlib.Tactic.Ring

/-!
# CORE shared event-adapter calculus

The learned event input is a sum of modality, query, time, and modality-row
components. This file proves the exact real-valued adjoints for the learned
linear projections and the sum of query cotangents from all recurrent layers.
These are mathematical contracts for the C/OpenCL adapter and BPTT APIs; the
separate device checks establish their implementation values and tolerances.
-/

namespace AMA10.CoreEventAdapter

abbrev Vec (n : Nat) := Fin n → ℝ
abbrev Mat (m n : Nat) := Fin m → Fin n → ℝ

def dot {n : Nat} (x y : Vec n) : ℝ := ∑ i, x i * y i

def project {d w : Nat} (x : Vec d) (weight : Mat d w) : Vec w :=
  fun j => ∑ i, x i * weight i j

def inputVJP {d w : Nat} (cotangent : Vec w) (weight : Mat d w) : Vec d :=
  fun i => ∑ j, cotangent j * weight i j

def projectWeightJVP {d w : Nat} (x : Vec d) (deltaWeight : Mat d w) : Vec w :=
  fun j => ∑ i, x i * deltaWeight i j

def projectWeightVJP {d w : Nat} (x : Vec d) (cotangent : Vec w) : Mat d w :=
  fun i j => x i * cotangent j

def matrixPairing {d w : Nat} (x y : Mat d w) : ℝ :=
  ∑ i, ∑ j, x i j * y i j

/-- The uint64 long-stream position basis assigns one power-of-two period to
each sin/cos pair. The largest period spans sixteen million positions while
keeping integer phases exactly representable by the OpenCL FP32 conversion. -/
def longPositionExponents : List Nat :=
  [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 21, 24]

def longPositionHorizon : Nat := 1048576

def longPositionMaxPeriod : Nat := 2 ^ 24

theorem long_position_basis_has_sixteen_scales :
    longPositionExponents.length = 16 := by decide

theorem long_position_final_scale_is_twenty_four :
    longPositionExponents.getLast? = some 24 := by decide

theorem long_position_period_covers_one_million_bytes :
    longPositionHorizon ≤ longPositionMaxPeriod := by
  norm_num [longPositionHorizon, longPositionMaxPeriod]

theorem long_position_phase_does_not_wrap_before_horizon
    (position : Nat) (hposition : position < longPositionHorizon) :
    position % longPositionMaxPeriod = position := by
  apply Nat.mod_eq_of_lt
  exact lt_of_lt_of_le hposition long_position_period_covers_one_million_bytes

private theorem exchange_sums {α β : Type*} [Fintype α] [Fintype β]
    (f : α → β → ℝ) :
    (∑ a, ∑ b, f a b) = ∑ b, ∑ a, f a b := by
  simpa using
    (Finset.sum_comm (s := Finset.univ) (t := Finset.univ) (f := f))

theorem projection_input_vjp_adjoint {d w : Nat}
    (cotangent : Vec w) (direction : Vec d) (weight : Mat d w) :
    dot cotangent (project direction weight) =
      dot (inputVJP cotangent weight) direction := by
  simp only [dot, project, inputVJP]
  calc
    (∑ j, cotangent j * (∑ i, direction i * weight i j)) =
        ∑ j, ∑ i, cotangent j * (direction i * weight i j) := by
          apply Finset.sum_congr rfl
          intro j _
          rw [Finset.mul_sum (s := Finset.univ)]
    _ = ∑ i, ∑ j, cotangent j * (direction i * weight i j) := by
          exact exchange_sums (fun j i => cotangent j * (direction i * weight i j))
    _ = ∑ i, (∑ j, cotangent j * weight i j) * direction i := by
          apply Finset.sum_congr rfl
          intro i _
          rw [Finset.sum_mul (s := Finset.univ)]
          apply Finset.sum_congr rfl
          intro j _
          ring

theorem projection_weight_vjp_adjoint {d w : Nat}
    (x : Vec d) (cotangent : Vec w) (deltaWeight : Mat d w) :
    dot cotangent (projectWeightJVP x deltaWeight) =
      matrixPairing (projectWeightVJP x cotangent) deltaWeight := by
  simp only [dot, projectWeightJVP, projectWeightVJP, matrixPairing]
  calc
    (∑ j, cotangent j * (∑ i, x i * deltaWeight i j)) =
        ∑ j, ∑ i, cotangent j * (x i * deltaWeight i j) := by
          apply Finset.sum_congr rfl
          intro j _
          rw [Finset.mul_sum (s := Finset.univ)]
    _ = ∑ i, ∑ j, cotangent j * (x i * deltaWeight i j) := by
          exact exchange_sums (fun j i => cotangent j * (x i * deltaWeight i j))
    _ = ∑ i, ∑ j, (x i * cotangent j) * deltaWeight i j := by
          apply Finset.sum_congr rfl
          intro i _
          apply Finset.sum_congr rfl
          intro j _
          ring

def sumLayerQueryCotangents {layers q : Nat}
    (cotangents : Fin layers → Vec q) : Vec q :=
  fun k => ∑ layer, cotangents layer k

theorem layer_query_cotangents_add_exactly {layers q : Nat}
    (cotangents : Fin layers → Vec q) (queryDirection : Vec q) :
    (∑ layer, dot (cotangents layer) queryDirection) =
      dot (sumLayerQueryCotangents cotangents) queryDirection := by
  simp only [dot, sumLayerQueryCotangents]
  calc
    (∑ layer, ∑ i, cotangents layer i * queryDirection i) =
        ∑ i, ∑ layer, cotangents layer i * queryDirection i :=
      exchange_sums (fun layer i => cotangents layer i * queryDirection i)
    _ = ∑ i, (∑ layer, cotangents layer i) * queryDirection i := by
      apply Finset.sum_congr rfl
      intro i _
      rw [Finset.sum_mul (s := Finset.univ)]

end AMA10.CoreEventAdapter
