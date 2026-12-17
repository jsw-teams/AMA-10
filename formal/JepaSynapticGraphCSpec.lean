module

public import Mathlib.Data.Fin.Basic
public import Mathlib.Tactic.NormNum
public import Mathlib.Tactic.IntervalCases

/-!
Exact index specification for `ama10_synaptic_graph_build` in
`src/runtime/ama10_synaptic_graph.c`. Constructors and ranks mirror the C
loop order: each cell emits its four ring edges followed by cell→micro and
micro→cell; each micro block then emits micro↔circuit; circuit relays follow.
-/

namespace JepaSynapticGraphCSpec

abbrev Circuit := Fin 12
abbrev Micro := Fin 4
abbrev Cell := Fin 16
abbrev RingSlot := Fin 4
abbrev RelaySlot := Fin 11

inductive Node where
  | cell (c : Circuit) (m : Micro) (i : Cell)
  | micro (c : Circuit) (m : Micro)
  | circuit (c : Circuit)
  deriving DecidableEq

structure Edge where
  source : Node
  target : Node
  deriving DecidableEq

inductive LocalSlot where
  | ring (c : Circuit) (m : Micro) (i : Cell) (k : RingSlot)
  | cellToMicro (c : Circuit) (m : Micro) (i : Cell)
  | microToCell (c : Circuit) (m : Micro) (i : Cell)
  | microToCircuit (c : Circuit) (m : Micro)
  | circuitToMicro (c : Circuit) (m : Micro)
  deriving DecidableEq

inductive Slot where
  | within (e : LocalSlot)
  | relay (c : Circuit) (t : RelaySlot)
  deriving DecidableEq

def ringOffset (k : RingSlot) : Nat :=
  if k.val < 2 then 2 * k.val + 1 else 2 * k.val + 9

theorem ring_offset_range (k : RingSlot) : 0 < ringOffset k ∧ ringOffset k < 16 := by
  unfold ringOffset
  by_cases h : k.val < 2
  · simp [h]
    have hk := k.isLt
    omega
  · simp [h]
    have hk := k.isLt
    omega

theorem ring_offset_table (k : RingSlot) :
    (k.val = 0 ∧ ringOffset k = 1) ∨
    (k.val = 1 ∧ ringOffset k = 3) ∨
    (k.val = 2 ∧ ringOffset k = 13) ∨
    (k.val = 3 ∧ ringOffset k = 15) := by
  have hk := k.isLt
  interval_cases hv : k.val <;> simp [ringOffset, hv]

def relayTargetIndex (c : Circuit) (t : RelaySlot) : Nat :=
  if t.val < c.val then t.val else t.val + 1

theorem relay_target_index_bound (c : Circuit) (t : RelaySlot) :
    relayTargetIndex c t < 12 := by
  unfold relayTargetIndex
  split <;> have ht := t.isLt <;> have hc := c.isLt <;> omega

def relayTarget (c : Circuit) (t : RelaySlot) : Circuit :=
  ⟨relayTargetIndex c t, relay_target_index_bound c t⟩

theorem relay_target_ne (c : Circuit) (t : RelaySlot) : relayTarget c t ≠ c := by
  intro h
  have hv := congrArg Fin.val h
  simp only [relayTarget] at hv
  by_cases htc : t.val < c.val
  · simp [relayTargetIndex, htc] at hv
    omega
  · simp [relayTargetIndex, htc] at hv
    omega

def edgeOfLocal : LocalSlot → Edge
  | .ring c m i k =>
      ⟨.cell c m i,
       .cell c m ⟨(i.val + ringOffset k) % 16, by omega⟩⟩
  | .cellToMicro c m i => ⟨.cell c m i, .micro c m⟩
  | .microToCell c m i => ⟨.micro c m, .cell c m i⟩
  | .microToCircuit c m => ⟨.micro c m, .circuit c⟩
  | .circuitToMicro c m => ⟨.circuit c, .micro c m⟩

def edgeOf : Slot → Edge
  | .within e => edgeOfLocal e
  | .relay c t => ⟨.circuit c, .circuit (relayTarget c t)⟩

def localCircuit : LocalSlot → Circuit
  | .ring c _ _ _ => c
  | .cellToMicro c _ _ => c
  | .microToCell c _ _ => c
  | .microToCircuit c _ => c
  | .circuitToMicro c _ => c

def localMicro : LocalSlot → Micro
  | .ring _ m _ _ => m
  | .cellToMicro _ m _ => m
  | .microToCell _ m _ => m
  | .microToCircuit _ m => m
  | .circuitToMicro _ m => m

def localOffset : LocalSlot → Nat
  | .ring _ _ i k => 6 * i.val + k.val
  | .cellToMicro _ _ i => 6 * i.val + 4
  | .microToCell _ _ i => 6 * i.val + 5
  | .microToCircuit _ _ => 96
  | .circuitToMicro _ _ => 97

def localBlock (e : LocalSlot) : Nat :=
  4 * (localCircuit e).val + (localMicro e).val

def localIndex (e : LocalSlot) : Nat := 98 * localBlock e + localOffset e

def slotIndex : Slot → Nat
  | .within e => localIndex e
  | .relay c t => 4704 + 11 * c.val + t.val

@[simp] theorem ring_slot_index (c : Circuit) (m : Micro) (i : Cell) (k : RingSlot) :
    slotIndex (.within (.ring c m i k)) = 98 * (4 * c.val + m.val) + 6 * i.val + k.val := by
  simp [slotIndex, localIndex, localBlock, localCircuit, localMicro, localOffset]
  omega

@[simp] theorem cell_to_micro_slot_index (c : Circuit) (m : Micro) (i : Cell) :
    slotIndex (.within (.cellToMicro c m i)) = 98 * (4 * c.val + m.val) + 6 * i.val + 4 := by
  simp [slotIndex, localIndex, localBlock, localCircuit, localMicro, localOffset]
  omega

@[simp] theorem micro_to_cell_slot_index (c : Circuit) (m : Micro) (i : Cell) :
    slotIndex (.within (.microToCell c m i)) = 98 * (4 * c.val + m.val) + 6 * i.val + 5 := by
  simp [slotIndex, localIndex, localBlock, localCircuit, localMicro, localOffset]
  omega

@[simp] theorem micro_to_circuit_slot_index (c : Circuit) (m : Micro) :
    slotIndex (.within (.microToCircuit c m)) = 98 * (4 * c.val + m.val) + 96 := by
  simp [slotIndex, localIndex, localBlock, localCircuit, localMicro, localOffset]

@[simp] theorem circuit_to_micro_slot_index (c : Circuit) (m : Micro) :
    slotIndex (.within (.circuitToMicro c m)) = 98 * (4 * c.val + m.val) + 97 := by
  simp [slotIndex, localIndex, localBlock, localCircuit, localMicro, localOffset]

@[simp] theorem relay_slot_index (c : Circuit) (t : RelaySlot) :
    slotIndex (.relay c t) = 4704 + 11 * c.val + t.val := rfl

theorem local_base_matches_c_loop (c : Circuit) (m : Micro) :
    98 * (4 * c.val + m.val) = 392 * c.val + 98 * m.val := by omega

def cNodeIndex : Node → Nat
  | .cell c m i => 64 * c.val + 16 * m.val + i.val
  | .micro c m => 768 + 4 * c.val + m.val
  | .circuit c => 816 + c.val

theorem node_index_bound (n : Node) : cNodeIndex n < 828 := by
  cases n with
  | cell c m i => simp [cNodeIndex]; have hc := c.isLt; have hm := m.isLt; have hi := i.isLt; omega
  | micro c m => simp [cNodeIndex]; have hc := c.isLt; have hm := m.isLt; omega
  | circuit c => simp [cNodeIndex]; have hc := c.isLt; omega

theorem edge_endpoints_in_range (e : Edge) :
    cNodeIndex e.source < 828 ∧ cNodeIndex e.target < 828 :=
  ⟨node_index_bound e.source, node_index_bound e.target⟩

theorem generated_edge_endpoints_in_range (s : Slot) :
    cNodeIndex (edgeOf s).source < 828 ∧ cNodeIndex (edgeOf s).target < 828 :=
  edge_endpoints_in_range (edgeOf s)

theorem local_offset_bound (e : LocalSlot) : localOffset e < 98 := by
  cases e with
  | ring c m i k => simp [localOffset]; have hi := i.isLt; have hk := k.isLt; omega
  | cellToMicro c m i => simp [localOffset]; have hi := i.isLt; omega
  | microToCell c m i => simp [localOffset]; have hi := i.isLt; omega
  | microToCircuit c m => simp [localOffset]
  | circuitToMicro c m => simp [localOffset]

theorem local_block_bound (e : LocalSlot) : localBlock e < 48 := by
  unfold localBlock
  have hc := (localCircuit e).isLt
  have hm := (localMicro e).isLt
  omega

theorem local_index_bound (e : LocalSlot) : localIndex e < 4704 := by
  have hb := local_block_bound e
  have ho := local_offset_bound e
  unfold localIndex
  omega

theorem c_index_bound (s : Slot) : slotIndex s < 4836 := by
  cases s with
  | within e => exact Nat.lt_trans (local_index_bound e) (by norm_num)
  | relay c t =>
      simp [slotIndex]
      have hc := c.isLt
      have ht := t.isLt
      omega

theorem block_key_injective (c c' : Circuit) (m m' : Micro)
    (h : 4 * c.val + m.val = 4 * c'.val + m'.val) : c = c' ∧ m = m' := by
  have hc := c.isLt
  have hc' := c'.isLt
  have hm := m.isLt
  have hm' := m'.isLt
  constructor <;> apply Fin.ext <;> omega

theorem mixed_radix_parts_unique (b b' x y : Nat)
    (_hb : b < 48) (_hb' : b' < 48) (hx : x < 98) (hy : y < 98)
    (h : 98 * b + x = 98 * b' + y) : b = b' ∧ x = y := by
  omega

theorem local_rank_injective : Function.Injective localIndex := by
  intro a b h
  have hparts := mixed_radix_parts_unique (localBlock a) (localBlock b)
    (localOffset a) (localOffset b) (local_block_bound a) (local_block_bound b)
    (local_offset_bound a) (local_offset_bound b) h
  have hkey := block_key_injective (localCircuit a) (localCircuit b)
    (localMicro a) (localMicro b) hparts.1
  rcases hparts with ⟨_hblock, hoff⟩
  rcases hkey with ⟨hC, hM⟩
  cases a <;> cases b <;>
    simp_all [localIndex, localBlock, localCircuit, localMicro, localOffset] <;>
      first
      | omega
      | (constructor <;> apply Fin.ext <;> omega)
      | (apply Fin.ext; omega)

theorem local_family_count :
    12 * 4 * 16 * 4 + 12 * 4 * 16 + 12 * 4 * 16 + 12 * 4 + 12 * 4 = 4704 := by
  norm_num

theorem local_block_count : 12 * 4 * 98 = 4704 := by norm_num
theorem relay_count : 12 * 11 = 132 := by norm_num
theorem total_edge_count : 4704 + 132 = 4836 := by norm_num
theorem total_node_count : 768 + 48 + 12 = 828 := by norm_num

theorem ring_edge_count : 12 * 4 * 16 * 4 = 3072 := by norm_num
theorem cell_to_micro_edge_count : 12 * 4 * 16 = 768 := by norm_num
theorem micro_to_cell_edge_count : 12 * 4 * 16 = 768 := by norm_num
theorem micro_to_circuit_edge_count : 12 * 4 = 48 := by norm_num
theorem circuit_to_micro_edge_count : 12 * 4 = 48 := by norm_num
theorem relay_edge_count : 12 * 11 = 132 := by norm_num

theorem relay_endpoint_is_not_self (c : Circuit) (t : RelaySlot) :
    (edgeOf (.relay c t)).target ≠ (edgeOf (.relay c t)).source := by
  simp [edgeOf, relay_target_ne]

theorem c_family_cardinality :
    12 * 4 * 16 * 4 + 12 * 4 * 16 + 12 * 4 * 16 +
      12 * 4 + 12 * 4 + 12 * 11 = 4836 := by norm_num

theorem slot_index_injective : Function.Injective slotIndex := by
  intro a b h
  cases a with
  | within a =>
    cases b with
    | within b => exact congrArg Slot.within (local_rank_injective h)
    | relay c t =>
      have hl := local_index_bound a
      simp [slotIndex] at h
      have hc := c.isLt
      have ht := t.isLt
      omega
  | relay c t =>
    cases b with
    | within b =>
      have hl := local_index_bound b
      simp [slotIndex] at h
      have hc := c.isLt
      have ht := t.isLt
      omega
    | relay c' t' =>
      simp [slotIndex] at h
      have hc := c.isLt
      have hc' := c'.isLt
      have ht := t.isLt
      have ht' := t'.isLt
      have hcv : c.val = c'.val := by omega
      have htv : t.val = t'.val := by omega
      have hcc : c = c' := Fin.ext hcv
      have htt : t = t' := Fin.ext htv
      cases hcc
      cases htt
      rfl

theorem c_index_ne (a b : Slot) (hab : a ≠ b) : slotIndex a ≠ slotIndex b := by
  intro h
  exact hab (slot_index_injective h)

end JepaSynapticGraphCSpec
