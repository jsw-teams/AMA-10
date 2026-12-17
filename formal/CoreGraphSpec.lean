module

import Mathlib.Data.Finset.Card
import Mathlib.Data.Fintype.Prod
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.IntervalCases

/-!
Exact finite graph/index specification for the fresh CORE synaptic core.
Nodes are arranged as eight circuits of 128 nodes. Each source has seven
within-circuit cyclic offsets and one edge to the same position in the next
circuit (with circuit wraparound). This file proves only graph and index
properties; it makes no capability or runtime claim.
-/

namespace AMA10.CoreGraphSpec

abbrev Node := Fin 1024
abbrev Circuit := Fin 8
abbrev Position := Fin 128
abbrev EdgeSlot := Fin 8

def localOffset (slot : Nat) : Nat :=
  if slot = 0 then 1 else
  if slot = 1 then 3 else
  if slot = 2 then 5 else
  if slot = 3 then 9 else
  if slot = 4 then 17 else
  if slot = 5 then 33 else 65

theorem local_offset_bounds (slot : Nat) (hslot : slot < 7) :
    0 < localOffset slot ∧ localOffset slot < 128 := by
  interval_cases slot <;> norm_num [localOffset] at hslot ⊢

theorem local_offset_injective {a b : Nat} (ha : a < 7) (hb : b < 7)
    (h : localOffset a = localOffset b) : a = b := by
  interval_cases a <;> interval_cases b <;> simp_all [localOffset]

def targetIndex (source : Node) (slot : EdgeSlot) : Nat :=
  let circuit := source.val / 128
  let position := source.val % 128
  if slot.val < 7 then
    circuit * 128 + (position + localOffset slot.val) % 128
  else
    ((circuit + 1) % 8) * 128 + position

theorem targetIndex_lt_node_count (source : Node) (slot : EdgeSlot) :
    targetIndex source slot < 1024 := by
  have hc : source.val / 128 < 8 := by omega
  have hp : source.val % 128 < 128 := Nat.mod_lt _ (by omega)
  by_cases hs : slot.val < 7
  · have ho := local_offset_bounds slot.val hs
    unfold targetIndex
    simp [hs]
    omega
  · unfold targetIndex
    simp [hs]
    omega

def target (source : Node) (slot : EdgeSlot) : Node :=
  ⟨targetIndex source slot, targetIndex_lt_node_count source slot⟩

def predecessorIndex (destination : Node) (slot : EdgeSlot) : Nat :=
  let circuit := destination.val / 128
  let position := destination.val % 128
  if slot.val < 7 then
    circuit * 128 + (position + 128 - localOffset slot.val) % 128
  else
    ((circuit + 7) % 8) * 128 + position

theorem predecessorIndex_lt_node_count (destination : Node) (slot : EdgeSlot) :
    predecessorIndex destination slot < 1024 := by
  have hc : destination.val / 128 < 8 := by omega
  have hp : destination.val % 128 < 128 := Nat.mod_lt _ (by omega)
  by_cases hs : slot.val < 7
  · have ho := local_offset_bounds slot.val hs
    unfold predecessorIndex
    simp [hs]
    omega
  · unfold predecessorIndex
    simp [hs]
    omega

def predecessor (destination : Node) (slot : EdgeSlot) : Node :=
  ⟨predecessorIndex destination slot,
   predecessorIndex_lt_node_count destination slot⟩

theorem cyclic_sub_add (position offset : Nat)
    (hp : position < 128) (ho : 0 < offset) (ho128 : offset < 128) :
    (((position + 128 - offset) % 128 + offset) % 128) = position := by
  omega

theorem next_circuit_inverse (circuit : Nat) (hc : circuit < 8) :
    ((circuit + 7) % 8 + 1) % 8 = circuit := by omega

theorem next_circuit_ne (circuit : Nat) (_hc : circuit < 8) :
    (circuit + 1) % 8 ≠ circuit := by omega

theorem predecessor_maps_to_destination (destination : Node) (slot : EdgeSlot) :
    targetIndex (predecessor destination slot) slot = destination.val := by
  have hc : destination.val / 128 < 8 := by omega
  have hp : destination.val % 128 < 128 := Nat.mod_lt _ (by omega)
  by_cases hs : slot.val < 7
  · have ho := local_offset_bounds slot.val hs
    have hcyc := cyclic_sub_add (destination.val % 128) (localOffset slot.val)
      hp ho.1 ho.2
    unfold predecessor predecessorIndex targetIndex
    simp [hs]
    omega
  · have hnext := next_circuit_inverse (destination.val / 128) hc
    unfold predecessor predecessorIndex targetIndex
    simp [hs]
    omega

theorem target_predecessor_maps_to_destination (destination : Node) (slot : EdgeSlot) :
    target (predecessor destination slot) slot = destination := by
  apply Fin.ext
  exact predecessor_maps_to_destination destination slot

theorem previous_circuit_of_next (sourceCircuit destinationCircuit : Nat)
    (hs : sourceCircuit < 8) (_hd : destinationCircuit < 8)
    (h : (sourceCircuit + 1) % 8 = destinationCircuit) :
    sourceCircuit = (destinationCircuit + 7) % 8 := by
  omega

theorem source_eq_predecessor_of_target (source destination : Node) (slot : EdgeSlot)
    (h : targetIndex source slot = destination.val) :
    source.val = predecessorIndex destination slot := by
  have hs : source.val / 128 < 8 := by omega
  have hd : destination.val / 128 < 8 := by omega
  have sp : source.val % 128 < 128 := Nat.mod_lt _ (by omega)
  have dp : destination.val % 128 < 128 := Nat.mod_lt _ (by omega)
  by_cases hk : slot.val < 7
  · have ho := local_offset_bounds slot.val hk
    unfold targetIndex at h
    unfold predecessorIndex
    simp [hk] at h ⊢
    omega
  · have hnext := next_circuit_inverse (destination.val / 128) hd
    unfold targetIndex at h
    unfold predecessorIndex
    simp [hk] at h ⊢
    have hcirc : (source.val / 128 + 1) % 8 = destination.val / 128 := by omega
    have hprev := previous_circuit_of_next (source.val / 128)
      (destination.val / 128) hs hd hcirc
    have hpos : source.val % 128 = destination.val % 128 := by omega
    omega

theorem predecessor_unique (destination : Node) (slot : EdgeSlot)
    (source : Node) (h : target source slot = destination) :
    source = predecessor destination slot := by
  apply Fin.ext
  exact source_eq_predecessor_of_target source destination slot (congrArg Fin.val h)

theorem target_slots_injective (source : Node) :
    Function.Injective (target source) := by
  intro a b h
  apply Fin.ext
  by_cases ha : a.val < 7
  · by_cases hb : b.val < 7
    · have c : source.val / 128 < 8 := by omega
      have p : source.val % 128 < 128 := Nat.mod_lt _ (by omega)
      have oa := local_offset_bounds a.val ha
      have ob := local_offset_bounds b.val hb
      have hout :
          (source.val % 128 + localOffset a.val) % 128 =
            (source.val % 128 + localOffset b.val) % 128 := by
        unfold target targetIndex at h
        simp [ha, hb] at h
        omega
      have hoff : localOffset a.val = localOffset b.val := by omega
      exact local_offset_injective ha hb hoff
    · have c : source.val / 128 < 8 := by omega
      have p : source.val % 128 < 128 := Nat.mod_lt _ (by omega)
      have oa := local_offset_bounds a.val ha
      have hnext := next_circuit_ne (source.val / 128) c
      unfold target targetIndex at h
      simp [ha, hb] at h
      omega
  · have ha7 : a.val = 7 := by omega
    by_cases hb : b.val < 7
    · have c : source.val / 128 < 8 := by omega
      have p : source.val % 128 < 128 := Nat.mod_lt _ (by omega)
      have ob := local_offset_bounds b.val hb
      have hnext := next_circuit_ne (source.val / 128) c
      unfold target targetIndex at h
      simp [hb, ha7] at h
      omega
    · have hb7 : b.val = 7 := by omega
      omega

theorem local_outgoing_nonself (source : Node) (slot : EdgeSlot) (hslot : slot.val < 7) :
    targetIndex source slot ≠ source.val := by
  have hc : source.val / 128 < 8 := by omega
  have hp : source.val % 128 < 128 := Nat.mod_lt _ (by omega)
  have ho := local_offset_bounds slot.val hslot
  unfold targetIndex
  simp [hslot]
  omega

theorem cross_outgoing_nonself (source : Node) :
    targetIndex source ⟨7, by omega⟩ ≠ source.val := by
  have hc : source.val / 128 < 8 := by omega
  have hp : source.val % 128 < 128 := Nat.mod_lt _ (by omega)
  have hnext := next_circuit_ne (source.val / 128) hc
  unfold targetIndex
  simp
  omega

theorem no_self_loop (source : Node) (slot : EdgeSlot) :
    target source slot ≠ source := by
  intro h
  have hi := congrArg Fin.val h
  by_cases hs : slot.val < 7
  · exact local_outgoing_nonself source slot hs hi
  · have hs7 : slot.val = 7 := by omega
    have heq : slot = ⟨7, by omega⟩ := Fin.ext hs7
    have hi' : targetIndex source (⟨7, by omega⟩ : EdgeSlot) = source.val := by
      simpa [target, heq] using hi
    exact cross_outgoing_nonself source hi'

def outgoingTargets (source : Node) : Finset Node :=
  Finset.univ.image (target source)

theorem out_degree_eight (source : Node) : (outgoingTargets source).card = 8 := by
  unfold outgoingTargets
  rw [Finset.card_image_iff.mpr (by
    intro a ha b hb hab
    exact target_slots_injective source hab)]
  simp

def incomingEdges (destination : Node) : Finset (Node × EdgeSlot) :=
  Finset.univ.filter (fun edge => target edge.1 edge.2 = destination)

theorem incomingEdges_eq_predecessor_image (destination : Node) :
    incomingEdges destination =
      Finset.univ.image (fun slot : EdgeSlot => (predecessor destination slot, slot)) := by
  ext edge
  simp only [incomingEdges, Finset.mem_filter, Finset.mem_univ, true_and,
    Finset.mem_image, Finset.mem_univ, true_and]
  constructor
  · intro h
    refine ⟨edge.2, ?_⟩
    apply Prod.ext
    · exact (predecessor_unique destination edge.2 edge.1 h).symm
    · rfl
  · rintro ⟨slot, hEq⟩
    have hsrc : predecessor destination slot = edge.1 := congrArg Prod.fst hEq
    have hslot : slot = edge.2 := congrArg Prod.snd hEq
    rw [← hsrc, ← hslot]
    exact target_predecessor_maps_to_destination destination slot

theorem incoming_predecessor_edges_injective (destination : Node) :
    Function.Injective (fun slot : EdgeSlot => (predecessor destination slot, slot)) := by
  intro a b h
  exact congrArg Prod.snd h

theorem in_degree_eight (destination : Node) : (incomingEdges destination).card = 8 := by
  rw [incomingEdges_eq_predecessor_image]
  rw [Finset.card_image_iff.mpr (by
    intro a ha b hb hab
    exact incoming_predecessor_edges_injective destination hab)]
  simp

theorem total_directed_edges : Fintype.card (Node × EdgeSlot) = 8192 := by
  rw [Fintype.card_prod, Fintype.card_fin, Fintype.card_fin]

theorem graph_node_count : Fintype.card Node = 1024 := by
  rw [Fintype.card_fin]

end AMA10.CoreGraphSpec
