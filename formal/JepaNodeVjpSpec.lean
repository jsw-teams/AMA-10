module

import AMA10Formal
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Topology.Basic
import Mathlib.Topology.Order.OrderClosed
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-!
Concrete finite local Jacobian for the JEPA context activity hierarchy used by
`k_jepa_context_seq` / `k_jepa_bptt_node_vjp`: 768 cell activities, 48 means of
16 cells, and 12 means of 4 micro activities. The Jacobian rows below include
the exact floor-division grouping used by the OpenCL kernels. Its transpose is
the local activity cotangent map used by reverse mode.

For the activation `relu(v)/(1+relu(v))`, the C kernel evaluates the smooth
positive-branch slope as `(1-a)^2`; at `v <= 0` it uses the zero branch. At
`v=0` the activation is not differentiable, and this specification adopts the
kernel's explicit zero-slope convention.

This proves the finite local linear map and its exact transpose. It does not
prove compiler refinement of the C/OpenCL source or hardware floating-point
rounding behavior.
-/

namespace AMA10.JepaNodeVjpSpec

noncomputable section

open scoped BigOperators
open scoped Topology

abbrev CellCount : Nat := 768
abbrev MicroCount : Nat := 48
abbrev CircuitCount : Nat := 12
abbrev NodeCount : Nat := CellCount + MicroCount + CircuitCount

abbrev Cells := Fin CellCount
abbrev Micros := Fin MicroCount
abbrev Circuits := Fin CircuitCount
abbrev Nodes := Fin NodeCount

def nodeDot {n : Nat} (x y : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, x i * y i

def nodeMatrixVector {m n : Nat} (matrix : Fin m → Fin n → ℝ)
    (vector : Fin n → ℝ) : Fin m → ℝ :=
  fun i => ∑ j : Fin n, matrix i j * vector j

def nodeMatrixTransposeVector {m n : Nat} (matrix : Fin m → Fin n → ℝ)
    (vector : Fin m → ℝ) : Fin n → ℝ :=
  fun j => ∑ i : Fin m, matrix i j * vector i

theorem node_dot_matrix_transpose {m n : Nat}
    (matrix : Fin m → Fin n → ℝ) (x : Fin n → ℝ) (y : Fin m → ℝ) :
    nodeDot y (nodeMatrixVector matrix x) =
      nodeDot (nodeMatrixTransposeVector matrix y) x := by
  unfold nodeDot nodeMatrixVector nodeMatrixTransposeVector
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

def cellNode (i : Cells) : Nodes := ⟨i.val, by
  have hi : i.val < 768 := by simp [CellCount]
  change i.val < 828
  omega⟩

def microNode (i : Micros) : Nodes := ⟨CellCount + i.val, by
  have hi : i.val < 48 := by simp [MicroCount]
  change 768 + i.val < 828
  omega⟩

def circuitNode (i : Circuits) : Nodes := ⟨CellCount + MicroCount + i.val, by
  have hi : i.val < 12 := by simp [CircuitCount]
  change 768 + 48 + i.val < 828
  omega⟩

def reluRatio (v : ℝ) : ℝ := max v 0 / (1 + max v 0)

def reluRatioSlope (v : ℝ) : ℝ :=
  if 0 < v then (1 - reluRatio v) ^ 2 else 0

theorem relu_ratio_slope_positive (v : ℝ) (hv : 0 < v) :
    reluRatioSlope v = 1 / (1 + v) ^ 2 := by
  rw [reluRatioSlope, ite_eq_left hv]
  unfold reluRatio
  rw [max_eq_left (le_of_lt hv)]
  field_simp
  ring

theorem relu_ratio_slope_nonpositive (v : ℝ) (hv : v ≤ 0) :
    reluRatioSlope v = 0 := by
  simp [reluRatioSlope, not_lt.mpr hv]

/-- The chosen generalized derivative is exactly the branch used by
`k_jepa_bptt_node_vjp`: that kernel tests the computed activity (`a > 0`),
uses `(1-a)^2` on the positive branch, and uses zero otherwise. In
particular, the nonsmooth point `v = 0` has the explicit zero convention. -/
theorem relu_ratio_slope_matches_kernel_choice (v : ℝ) :
    reluRatioSlope v =
      if 0 < reluRatio v then (1 - reluRatio v) ^ 2 else 0 := by
  by_cases hv : 0 < v
  · have ha : 0 < reluRatio v := by
      unfold reluRatio
      rw [max_eq_left (le_of_lt hv)]
      positivity
    simp [reluRatioSlope, hv, ha]
  · have hv' : v ≤ 0 := le_of_not_gt hv
    have ha : reluRatio v = 0 := by
      unfold reluRatio
      rw [max_eq_right hv']
      norm_num
    simp [reluRatioSlope, hv, ha]

/-- On the smooth positive branch, the chosen slope is the analytic derivative
of the activation. -/
theorem hasDerivAt_reluRatio_of_pos (v : ℝ) (hv : 0 < v) :
    HasDerivAt reluRatio (reluRatioSlope v) v := by
  have hnum : HasDerivAt (fun x : ℝ => x) 1 v := hasDerivAt_id v
  have hden : HasDerivAt (fun x : ℝ => 1 + x) 1 v := by
    simpa using hnum.const_add 1
  have hden_ne : 1 + v ≠ 0 := by linarith
  have hquot := hnum.div hden hden_ne
  have hquot' : HasDerivAt (fun x : ℝ => x / (1 + x))
      (1 / (1 + v) ^ 2) v := by
    convert hquot using 1
    field_simp
    ring
  have hpositive : ∀ᶠ x : ℝ in 𝓝 v, 0 < x := eventually_gt_nhds hv
  have hsame : reluRatio =ᶠ[𝓝 v] (fun x : ℝ => x / (1 + x)) := by
    filter_upwards [hpositive] with x hx
    simp [reluRatio, max_eq_left (le_of_lt hx)]
  have hderiv := hquot'.congr_of_eventuallyEq hsame
  rw [relu_ratio_slope_positive v hv]
  exact hderiv

/-- On the strict negative branch, the activation is locally constant and its
analytic derivative agrees with the kernel's zero slope. -/
theorem hasDerivAt_reluRatio_of_neg (v : ℝ) (hv : v < 0) :
    HasDerivAt reluRatio 0 v := by
  have hnegative : ∀ᶠ x : ℝ in 𝓝 v, x < 0 := eventually_lt_nhds hv
  have hsame : reluRatio =ᶠ[𝓝 v] (fun _ : ℝ => (0 : ℝ)) := by
    filter_upwards [hnegative] with x hx
    simp [reluRatio, max_eq_right (le_of_lt hx)]
  exact (hasDerivAt_const v (0 : ℝ)).congr_of_eventuallyEq hsame

/-- The finite lanes of a 16-cell micro hub. -/
abbrev CellLanes := Fin 16

/-- The four micro hubs pooled by a circuit hub. -/
abbrev MicroLanes := Fin 4

def cellAtMicro (micro : Micros) (lane : CellLanes) : Cells :=
  ⟨micro.val * 16 + lane.val, by
    have hm : micro.val < 48 := by simp [MicroCount]
    have hl : lane.val < 16 := by simp
    change micro.val * 16 + lane.val < 768
    omega⟩

def microAtCircuit (circuit : Circuits) (lane : MicroLanes) : Micros :=
  ⟨circuit.val * 4 + lane.val, by
    have hc : circuit.val < 12 := by simp [CircuitCount]
    have hl : lane.val < 4 := by simp
    change circuit.val * 4 + lane.val < 48
    omega⟩

/-- Raw local drives supplied to each node. For cells this is the cell
preactivation; for hubs it is the local drive before adding the child mean. -/
abbrev NodeDrives := Nodes → ℝ

def cellActivity (drive : NodeDrives) (cell : Cells) : ℝ :=
  reluRatio (drive (cellNode cell))

def microPreactivation (drive : NodeDrives) (micro : Micros) : ℝ :=
  drive (microNode micro) +
    (∑ lane : CellLanes, cellActivity drive (cellAtMicro micro lane)) / 16

def microActivity (drive : NodeDrives) (micro : Micros) : ℝ :=
  reluRatio (microPreactivation drive micro)

def circuitPreactivation (drive : NodeDrives) (circuit : Circuits) : ℝ :=
  drive (circuitNode circuit) +
    (∑ lane : MicroLanes, microActivity drive (microAtCircuit circuit lane)) / 4

def circuitActivity (drive : NodeDrives) (circuit : Circuits) : ℝ :=
  reluRatio (circuitPreactivation drive circuit)

/-- Full 828-node local hierarchy. `drive` contains the independent affine
and synaptic contribution at each node; the hierarchy adds the exact child
means before applying the bounded-ReLU activation. -/
def hierarchyForward (drive : NodeDrives) (node : Nodes) : ℝ :=
  if hcell : node.val < CellCount then
    cellActivity drive ⟨node.val, by simpa [CellCount] using hcell⟩
  else if hmicro : node.val < CellCount + MicroCount then
    microActivity drive
      ⟨node.val - CellCount, by
        have hlow : CellCount ≤ node.val := Nat.le_of_not_gt hcell
        have hhigh : node.val < CellCount + MicroCount := by
          simpa [CellCount, MicroCount] using hmicro
        have hlow' : 768 ≤ node.val := by simpa [CellCount] using hlow
        have hhigh' : node.val < 816 := by simpa [CellCount, MicroCount] using hhigh
        change node.val - 768 < 48
        omega⟩
  else
    circuitActivity drive
      ⟨node.val - CellCount - MicroCount, by
        have hcell' : 768 ≤ node.val := by
          have h := Nat.le_of_not_gt hcell
          simpa [CellCount] using h
        have hmicro' : 816 ≤ node.val := by
          have h := Nat.le_of_not_gt hmicro
          simpa [CellCount, MicroCount] using h
        have hnode : node.val < 828 := by
          simp [NodeCount, CellCount, MicroCount, CircuitCount]
        change node.val - 768 - 48 < 12
        omega⟩

theorem node_count_eq_828 : NodeCount = 828 := by
  norm_num [NodeCount, CellCount, MicroCount, CircuitCount]

def hierarchyDriveAt (drive : NodeDrives) (node : Nodes) : ℝ :=
  if hcell : node.val < CellCount then drive node
  else if hmicro : node.val < CellCount + MicroCount then
    microPreactivation drive
      ⟨node.val - CellCount, by
        have hlow : 768 ≤ node.val := by
          have h := Nat.le_of_not_gt hcell
          simpa [CellCount] using h
        have hhigh : node.val < 816 := by simpa [CellCount, MicroCount] using hmicro
        change node.val - 768 < 48
        omega⟩
  else
    circuitPreactivation drive
      ⟨node.val - CellCount - MicroCount, by
        have hlow : 816 ≤ node.val := by
          have h := Nat.le_of_not_gt hmicro
          simpa [CellCount, MicroCount] using h
        have hnode : node.val < 828 := by
          simp [NodeCount, CellCount, MicroCount, CircuitCount]
        change node.val - 768 - 48 < 12
        omega⟩

theorem hierarchy_forward_eq_activation_of_drive (drive : NodeDrives)
    (node : Nodes) :
    hierarchyForward drive node = reluRatio (hierarchyDriveAt drive node) := by
  unfold hierarchyForward hierarchyDriveAt
  by_cases hcell : node.val < CellCount
  · have hnode : cellNode ⟨node.val, by simpa [CellCount] using hcell⟩ = node := by
      apply Fin.ext
      rfl
    simp [hcell, cellActivity, hnode]
  · by_cases hmicro : node.val < CellCount + MicroCount
    · simp [hcell, hmicro, microActivity]
    · simp [hcell, hmicro, circuitActivity]

def hierarchySlope (drive : NodeDrives) (node : Nodes) : ℝ :=
  reluRatioSlope (hierarchyDriveAt drive node)

/-- Safe parent maps are total for convenient matrix definitions; the
fallback branch is unreachable for the corresponding valid input category. -/
def cellMicroParent (node : Nodes) : Nodes :=
  if h : node.val < CellCount then
    microNode ⟨node.val / 16, by
      have h' : node.val < 768 := by simpa [CellCount] using h
      simp [MicroCount]
      omega⟩
  else microNode ⟨0, by decide⟩

def cellCircuitParent (node : Nodes) : Nodes :=
  if h : node.val < CellCount then
    circuitNode ⟨node.val / 64, by
      have h' : node.val < 768 := by simpa [CellCount] using h
      simp [CircuitCount]
      omega⟩
  else circuitNode ⟨0, by decide⟩

def microCircuitParent (node : Nodes) : Nodes :=
  if hlow : CellCount ≤ node.val then
    if hhigh : node.val < CellCount + MicroCount then
      circuitNode ⟨(node.val - CellCount) / 4, by
        have hlow' : 768 ≤ node.val := by simpa [CellCount] using hlow
        have hhigh' : node.val < 816 := by simpa [CellCount, MicroCount] using hhigh
        change (node.val - 768) / 4 < 12
        omega⟩
    else circuitNode ⟨0, by decide⟩
  else circuitNode ⟨0, by decide⟩

theorem cell_micro_parent_value (node : Nodes) (h : node.val < CellCount) :
    (cellMicroParent node).val = CellCount + node.val / 16 := by
  have h' : node.val < 768 := by simpa [CellCount] using h
  simp [cellMicroParent, h, microNode, CellCount]

theorem cell_circuit_parent_value (node : Nodes) (h : node.val < CellCount) :
    (cellCircuitParent node).val = CellCount + MicroCount + node.val / 64 := by
  have h' : node.val < 768 := by simpa [CellCount] using h
  simp [cellCircuitParent, h, circuitNode, CellCount, MicroCount]

theorem micro_circuit_parent_value (node : Nodes)
    (hlow : CellCount ≤ node.val)
    (hhigh : node.val < CellCount + MicroCount) :
    (microCircuitParent node).val =
      CellCount + MicroCount + (node.val - CellCount) / 4 := by
  have hlow' : 768 ≤ node.val := by simpa [CellCount] using hlow
  have hhigh' : node.val < 816 := by simpa [CellCount, MicroCount] using hhigh
  simp [microCircuitParent, hlow', hhigh', circuitNode, CellCount, MicroCount]

/-- Explicit 828×828 Jacobian of the full cell→micro→circuit local map.
Rows are output activities, columns are independent node drives. Direct terms
are the local activation slopes. The off-diagonal terms are the exact /16,
/4, and composed /64 pooling paths used in the C kernel. -/
def hierarchyJacobian (drive : NodeDrives) (out input : Nodes) : ℝ :=
  (if out = input then hierarchySlope drive out else 0) +
  (if input.val < CellCount ∧ out = cellMicroParent input then
    hierarchySlope drive out * hierarchySlope drive input * (1 / 16 : ℝ) else 0) +
  (if input.val < CellCount ∧ out = cellCircuitParent input then
    hierarchySlope drive out *
      hierarchySlope drive (cellMicroParent input) *
      hierarchySlope drive input * (1 / 64 : ℝ) else 0) +
  (if (CellCount ≤ input.val ∧ input.val < CellCount + MicroCount) ∧
      out = microCircuitParent input then
    hierarchySlope drive out * hierarchySlope drive input * (1 / 4 : ℝ) else 0)

def hierarchyLocalTangent (drive : NodeDrives) (dDrive : Nodes → ℝ) : Nodes → ℝ :=
  nodeMatrixVector (hierarchyJacobian drive) dDrive

private theorem sum_indicator (target : Nodes) (f : Nodes → ℝ) :
    (∑ x : Nodes, if x = target then f x else 0) = f target := by
  classical
  rw [Finset.sum_eq_single target]
  · simp
  · intro x hx hne
    simp [hne]
  · simp

private theorem sum_indicator_product (target : Nodes) (f cotangent : Nodes → ℝ) :
    (∑ x : Nodes, (if x = target then f x else 0) * cotangent x) =
      f target * cotangent target := by
  classical
  calc
    (∑ x : Nodes, (if x = target then f x else 0) * cotangent x) =
        ∑ x : Nodes, if x = target then f x * cotangent x else 0 := by
          apply Finset.sum_congr rfl
          intro x hx
          by_cases h : x = target <;> simp [h]
    _ = f target * cotangent target := sum_indicator target (fun x => f x * cotangent x)

private theorem sum_gated_indicator_product (condition : Prop) [Decidable condition]
    (target : Nodes) (f cotangent : Nodes → ℝ) :
    (∑ x : Nodes, (if condition ∧ x = target then f x else 0) * cotangent x) =
      if condition then f target * cotangent target else 0 := by
  classical
  by_cases hcondition : condition
  · simp [hcondition]
  · simp [hcondition]

/-- Factorized node VJP equations used by the C kernel. Circuit cotangents
flow to their four micro children with `/4`; micro cotangents then flow to
their sixteen cell children with `/16`. -/
def hierarchyKernelVjp (drive : NodeDrives) (cotangent : Nodes → ℝ)
    (input : Nodes) : ℝ :=
  if input.val < CellCount then
    hierarchySlope drive input *
      (cotangent input +
        (1 / 16 : ℝ) * hierarchySlope drive (cellMicroParent input) *
          (cotangent (cellMicroParent input) +
            (1 / 4 : ℝ) * hierarchySlope drive (cellCircuitParent input) *
              cotangent (cellCircuitParent input)))
  else if input.val < CellCount + MicroCount then
    hierarchySlope drive input *
      (cotangent input +
        (1 / 4 : ℝ) * hierarchySlope drive (microCircuitParent input) *
          cotangent (microCircuitParent input))
  else hierarchySlope drive input * cotangent input

theorem hierarchy_kernel_vjp_is_jacobian_transpose (drive : NodeDrives)
    (cotangent : Nodes → ℝ) (input : Nodes) :
    hierarchyKernelVjp drive cotangent input =
      nodeMatrixTransposeVector (hierarchyJacobian drive) cotangent input := by
  classical
  unfold hierarchyKernelVjp nodeMatrixTransposeVector
  have hsplit :
      (∑ out : Nodes, hierarchyJacobian drive out input * cotangent out) =
        (∑ out : Nodes, (if out = input then hierarchySlope drive out else 0) * cotangent out) +
        (∑ out : Nodes,
          (if input.val < CellCount ∧ out = cellMicroParent input then
            hierarchySlope drive out * hierarchySlope drive input * (1 / 16 : ℝ) else 0) *
              cotangent out) +
        (∑ out : Nodes,
          (if input.val < CellCount ∧ out = cellCircuitParent input then
            hierarchySlope drive out * hierarchySlope drive (cellMicroParent input) *
              hierarchySlope drive input * (1 / 64 : ℝ) else 0) * cotangent out) +
        (∑ out : Nodes,
          (if (CellCount ≤ input.val ∧ input.val < CellCount + MicroCount) ∧
              out = microCircuitParent input then
            hierarchySlope drive out * hierarchySlope drive input * (1 / 4 : ℝ) else 0) *
              cotangent out) := by
    simp only [hierarchyJacobian, add_mul, Finset.sum_add_distrib]
  rw [hsplit]
  by_cases hcell : input.val < CellCount
  · have hmicroFalse : ¬ (CellCount ≤ input.val ∧ input.val < CellCount + MicroCount) := by
      omega
    rw [sum_indicator_product input (hierarchySlope drive) cotangent,
      sum_gated_indicator_product (input.val < CellCount) (cellMicroParent input)
        (fun out => hierarchySlope drive out * hierarchySlope drive input * (1 / 16 : ℝ)) cotangent,
      sum_gated_indicator_product (input.val < CellCount) (cellCircuitParent input)
        (fun out => hierarchySlope drive out * hierarchySlope drive (cellMicroParent input) *
          hierarchySlope drive input * (1 / 64 : ℝ)) cotangent]
    simp [hcell, hmicroFalse]
    ring
  · by_cases hmicro : input.val < CellCount + MicroCount
    · have hlow : CellCount ≤ input.val := Nat.le_of_not_gt hcell
      rw [sum_indicator_product input (hierarchySlope drive) cotangent,
        sum_gated_indicator_product (input.val < CellCount) (cellMicroParent input)
          (fun out => hierarchySlope drive out * hierarchySlope drive input * (1 / 16 : ℝ)) cotangent,
        sum_gated_indicator_product (input.val < CellCount) (cellCircuitParent input)
          (fun out => hierarchySlope drive out * hierarchySlope drive (cellMicroParent input) *
            hierarchySlope drive input * (1 / 64 : ℝ)) cotangent,
        sum_gated_indicator_product (CellCount ≤ input.val ∧
          input.val < CellCount + MicroCount) (microCircuitParent input)
          (fun out => hierarchySlope drive out * hierarchySlope drive input * (1 / 4 : ℝ)) cotangent]
      simp [hcell, hmicro, hlow]
      ring
    · have hlow : CellCount ≤ input.val := Nat.le_of_not_gt hcell
      rw [sum_indicator_product input (hierarchySlope drive) cotangent,
        sum_gated_indicator_product (input.val < CellCount) (cellMicroParent input)
          (fun out => hierarchySlope drive out * hierarchySlope drive input * (1 / 16 : ℝ)) cotangent,
        sum_gated_indicator_product (input.val < CellCount) (cellCircuitParent input)
          (fun out => hierarchySlope drive out * hierarchySlope drive (cellMicroParent input) *
            hierarchySlope drive input * (1 / 64 : ℝ)) cotangent,
        sum_gated_indicator_product (CellCount ≤ input.val ∧
          input.val < CellCount + MicroCount) (microCircuitParent input)
          (fun out => hierarchySlope drive out * hierarchySlope drive input * (1 / 4 : ℝ)) cotangent]
      simp [hcell, hmicro, hlow]

theorem full_hierarchy_vjp_pairing (drive : NodeDrives)
    (dDrive cotangent : Nodes → ℝ) :
    nodeDot cotangent (hierarchyLocalTangent drive dDrive) =
      nodeDot (hierarchyKernelVjp drive cotangent) dDrive := by
  rw [show hierarchyKernelVjp drive cotangent =
      nodeMatrixTransposeVector (hierarchyJacobian drive) cotangent by
        funext input
        exact hierarchy_kernel_vjp_is_jacobian_transpose drive cotangent input]
  exact node_dot_matrix_transpose (hierarchyJacobian drive) dDrive cotangent

def nodeLocalJacobian
    (cellSlope : Cells → ℝ) (microSlope : Nat → ℝ)
    (circuitSlope : Nat → ℝ) (out : Nodes) (cell : Cells) : ℝ :=
  if out.val = cell.val then cellSlope cell
  else if out.val = CellCount + cell.val / 16 then
    cellSlope cell * microSlope (cell.val / 16) * (1 / 16 : ℝ)
  else if out.val = CellCount + MicroCount + cell.val / 64 then
    cellSlope cell * microSlope (cell.val / 16) * circuitSlope (cell.val / 64) * (1 / 64 : ℝ)
  else 0

theorem node_jacobian_cell_row (cellSlope : Cells → ℝ) (microSlope : Nat → ℝ)
    (circuitSlope : Nat → ℝ) (i j : Cells) :
    nodeLocalJacobian cellSlope microSlope circuitSlope (cellNode i) j =
      if i.val = j.val then cellSlope j else 0 := by
  change (if i.val = j.val then cellSlope j else
    if i.val = 768 + j.val / 16 then cellSlope j * microSlope (j.val / 16) * (1 / 16 : ℝ) else
    if i.val = 768 + 48 + j.val / 64 then
      cellSlope j * microSlope (j.val / 16) * circuitSlope (j.val / 64) * (1 / 64 : ℝ) else 0) = _
  by_cases h : i.val = j.val
  · simp [h]
  · have hi : i.val < 768 := by simp [CellCount]
    have hmicro : i.val ≠ 768 + j.val / 16 := by omega
    have hcircuit : i.val ≠ 768 + 48 + j.val / 64 := by omega
    simp [h, hmicro, hcircuit]

theorem node_jacobian_micro_row (cellSlope : Cells → ℝ) (microSlope : Nat → ℝ)
    (circuitSlope : Nat → ℝ) (m : Micros) (i : Cells) :
    nodeLocalJacobian cellSlope microSlope circuitSlope (microNode m) i =
      if i.val / 16 = m.val then
        cellSlope i * microSlope m * (1 / 16 : ℝ) else 0 := by
  change (if 768 + m.val = i.val then cellSlope i else
    if 768 + m.val = 768 + i.val / 16 then
      cellSlope i * microSlope (i.val / 16) * (1 / 16 : ℝ) else
    if 768 + m.val = 768 + 48 + i.val / 64 then
      cellSlope i * microSlope (i.val / 16) * circuitSlope (i.val / 64) * (1 / 64 : ℝ) else 0) = _
  have hm : m.val < 48 := by simp [MicroCount]
  have hi : i.val < 768 := by simp [CellCount]
  have hcell : 768 + m.val ≠ i.val := by omega
  have hcircuit : 768 + m.val ≠ 768 + 48 + i.val / 64 := by omega
  by_cases h : 768 + m.val = 768 + i.val / 16
  · have h' : i.val / 16 = m.val := by omega
    rw [ite_eq_right hcell, ite_eq_left h]
    simp [h']
  · have h' : i.val / 16 ≠ m.val := by omega
    rw [ite_eq_right hcell, ite_eq_right h, ite_eq_right hcircuit]
    simp [h']

theorem node_jacobian_circuit_row (cellSlope : Cells → ℝ) (microSlope : Nat → ℝ)
    (circuitSlope : Nat → ℝ) (c : Circuits) (i : Cells) :
    nodeLocalJacobian cellSlope microSlope circuitSlope (circuitNode c) i =
      if i.val / 64 = c.val then
        cellSlope i * microSlope (i.val / 16) * circuitSlope c.val * (1 / 64 : ℝ) else 0 := by
  change (if 768 + 48 + c.val = i.val then cellSlope i else
    if 768 + 48 + c.val = 768 + i.val / 16 then
      cellSlope i * microSlope (i.val / 16) * (1 / 16 : ℝ) else
    if 768 + 48 + c.val = 768 + 48 + i.val / 64 then
      cellSlope i * microSlope (i.val / 16) * circuitSlope (i.val / 64) * (1 / 64 : ℝ) else 0) = _
  have hc : c.val < 12 := by simp [CircuitCount]
  have hi : i.val < 768 := by simp [CellCount]
  have hcell : 768 + 48 + c.val ≠ i.val := by omega
  have hmicro : 768 + 48 + c.val ≠ 768 + i.val / 16 := by omega
  by_cases h : 768 + 48 + c.val = 768 + 48 + i.val / 64
  · have h' : i.val / 64 = c.val := by omega
    rw [ite_eq_right hcell, ite_eq_right hmicro, ite_eq_left h]
    simp [h']
  · have h' : i.val / 64 ≠ c.val := by omega
    rw [ite_eq_right hcell, ite_eq_right hmicro, ite_eq_right h]
    simp [h']

def nodeLocalVjp (cellSlope : Cells → ℝ) (microSlope : Nat → ℝ)
    (circuitSlope : Nat → ℝ) (cotangent : Nodes → ℝ) : Cells → ℝ :=
  nodeMatrixTransposeVector (nodeLocalJacobian cellSlope microSlope circuitSlope) cotangent

def nodeLocalTangent (cellSlope : Cells → ℝ) (microSlope : Nat → ℝ)
    (circuitSlope : Nat → ℝ) (tangent : Cells → ℝ) : Nodes → ℝ :=
  nodeMatrixVector (nodeLocalJacobian cellSlope microSlope circuitSlope) tangent

theorem finite_node_hub_vjp (cellSlope : Cells → ℝ) (microSlope : Nat → ℝ)
    (circuitSlope : Nat → ℝ) (tangent : Cells → ℝ)
    (cotangent : Nodes → ℝ) :
    nodeDot cotangent (nodeLocalTangent cellSlope microSlope circuitSlope tangent) =
      nodeDot (nodeLocalVjp cellSlope microSlope circuitSlope cotangent) tangent := by
  exact node_dot_matrix_transpose
    (nodeLocalJacobian cellSlope microSlope circuitSlope) tangent cotangent

end
end AMA10.JepaNodeVjpSpec
