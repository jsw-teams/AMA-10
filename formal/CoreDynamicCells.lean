module

public import CoreEventReverse

public section

/-!
# Dynamic cell stream contracts

This module specifies the lossless byte-span, Assistant-mask, streaming, and
checkpoint-replay contracts that a future learned dynamic cell segmenter must
preserve. The partition is an inductive witness: every cell is nonempty, its
Assistant-mask sidecar has the same number of entries as its bytes, and the
next cell begins exactly where the previous cell ends. These are mathematical
contracts; this module does not specify or prove a C/OpenCL implementation.
-/

namespace AMA10.CoreDynamicCells

structure CellSpan (α : Type) where
  start : Nat
  bytes : List α
  assistantMask : List Bool
  nonempty : bytes ≠ []
  maskLength : assistantMask.length = bytes.length

def CellSpan.stop {α : Type} (span : CellSpan α) : Nat :=
  span.start + span.bytes.length

/- A partition carries the source bytes and mask in its indices. Each
constructor consumes one nonempty, byte-aligned cell and advances the next
cell's start offset by precisely this cell's byte length. -/
inductive CellPartition (α : Type) : Nat → List α → List Bool → Type where
  | empty (offset : Nat) : CellPartition α offset [] []
  | cons {offset : Nat}
      (cellBytes : List α)
      (cellMask : List Bool)
      (tailBytes : List α)
      (tailMask : List Bool)
      (cellNonempty : cellBytes ≠ [])
      (maskLength : cellMask.length = cellBytes.length)
      (rest : CellPartition α (offset + cellBytes.length) tailBytes tailMask) :
      CellPartition α offset (cellBytes ++ tailBytes) (cellMask ++ tailMask)

def CellPartition.toSpans {α : Type} {offset : Nat} {bytes : List α}
    {mask : List Bool} (partition : CellPartition α offset bytes mask) :
    List (CellSpan α) :=
  match partition with
  | .empty _ => []
  | .cons cellBytes cellMask _ _ cellNonempty maskLength rest =>
      { start := offset
        bytes := cellBytes
        assistantMask := cellMask
        nonempty := cellNonempty
        maskLength := maskLength } :: rest.toSpans

def CellPartition.decodeBytes {α : Type} {offset : Nat} {bytes : List α}
    {mask : List Bool} (partition : CellPartition α offset bytes mask) :
    List α :=
  match partition with
  | .empty _ => []
  | .cons cellBytes _ _ _ _ _ rest => cellBytes ++ rest.decodeBytes

def CellPartition.decodeAssistantMask {α : Type} {offset : Nat}
    {bytes : List α} {mask : List Bool}
    (partition : CellPartition α offset bytes mask) : List Bool :=
  match partition with
  | .empty _ => []
  | .cons _ cellMask _ _ _ _ rest => cellMask ++ rest.decodeAssistantMask

theorem partition_reconstructs_every_byte {α : Type} {offset : Nat}
    {bytes : List α} {mask : List Bool}
    (partition : CellPartition α offset bytes mask) :
    partition.decodeBytes = bytes := by
  induction partition with
  | empty _ => rfl
  | cons cellBytes cellMask tailBytes tailMask cellNonempty maskLength rest ih =>
      simp [CellPartition.decodeBytes, ih]

theorem partition_preserves_assistant_mask {α : Type} {offset : Nat}
    {bytes : List α} {mask : List Bool}
    (partition : CellPartition α offset bytes mask) :
    partition.decodeAssistantMask = mask := by
  induction partition with
  | empty _ => rfl
  | cons cellBytes cellMask tailBytes tailMask cellNonempty maskLength rest ih =>
      simp [CellPartition.decodeAssistantMask, ih]

theorem spans_reconstruct_every_byte {α : Type} {offset : Nat}
    {bytes : List α} {mask : List Bool}
    (partition : CellPartition α offset bytes mask) :
    (partition.toSpans.flatMap fun span => span.bytes) = bytes := by
  induction partition with
  | empty _ => rfl
  | cons cellBytes cellMask tailBytes tailMask cellNonempty maskLength rest ih =>
      simp [CellPartition.toSpans, ih]

theorem spans_preserve_assistant_mask {α : Type} {offset : Nat}
    {bytes : List α} {mask : List Bool}
    (partition : CellPartition α offset bytes mask) :
    (partition.toSpans.flatMap fun span => span.assistantMask) = mask := by
  induction partition with
  | empty _ => rfl
  | cons cellBytes cellMask tailBytes tailMask cellNonempty maskLength rest ih =>
      simp [CellPartition.toSpans, ih]

theorem span_sidecar_is_byte_aligned {α : Type} {offset : Nat}
    {bytes : List α} {mask : List Bool}
    (partition : CellPartition α offset bytes mask)
    (span : CellSpan α) (member : span ∈ partition.toSpans) :
    span.assistantMask.length = span.bytes.length := by
  induction partition generalizing span with
  | empty _ => simp [CellPartition.toSpans] at member
  | cons cellBytes cellMask tailBytes tailMask cellNonempty maskLength rest ih =>
      simp only [CellPartition.toSpans, List.mem_cons] at member
      rcases member with member | member
      · subst span
        exact maskLength
      · exact ih span member

/- A segmenter/model state transition. The state is deliberately abstract so
the same composition theorem applies when it contains synaptic state, learned
boundary state, and any pending lookahead bytes. -/
def scan {State Event : Type} (step : State → Event → State)
    (initial : State) (events : List Event) : State :=
  events.foldl step initial

theorem scan_append_composes {State Event : Type}
    (step : State → Event → State) (initial : State)
    (first second : List Event) :
    scan step initial (first ++ second) =
      scan step (scan step initial first) second := by
  simp [scan, List.foldl_append]

def flattenChunks {Event : Type} : List (List Event) → List Event
  | [] => []
  | chunk :: rest => chunk ++ flattenChunks rest

def checkpointReplay {State Event : Type}
    (step : State → Event → State) (initial : State)
    (chunks : List (List Event)) : State :=
  match chunks with
  | [] => initial
  | chunk :: rest => checkpointReplay step (scan step initial chunk) rest

theorem checkpoint_replay_forward_equivalent {State Event : Type}
    (step : State → Event → State) (initial : State)
    (chunks : List (List Event)) :
    checkpointReplay step initial chunks =
      scan step initial (flattenChunks chunks) := by
  induction chunks generalizing initial with
  | nil => rfl
  | cons chunk rest ih =>
      calc
        checkpointReplay step initial (chunk :: rest) =
            checkpointReplay step (scan step initial chunk) rest := rfl
        _ = scan step (scan step initial chunk) (flattenChunks rest) :=
            ih (scan step initial chunk)
        _ = scan step initial (chunk ++ flattenChunks rest) :=
            (scan_append_composes step initial chunk (flattenChunks rest)).symm
        _ = scan step initial (flattenChunks (chunk :: rest)) := rfl

/- The cotangent at the end of a replayed right chunk is passed into the
reverse of the left chunk. This is the no-detach checkpoint boundary law. Each
chunk's local adjoints compose through the repository's existing finite-chain
reverse-pairing theorem. -/
theorem checkpoint_boundary_cotangent_continues
    {n leftSteps rightSteps : Nat}
    (leftJvp leftVjp : Fin leftSteps →
      AMA10.CoreEventReverse.Signal n → AMA10.CoreEventReverse.Signal n)
    (rightJvp rightVjp : Fin rightSteps →
      AMA10.CoreEventReverse.Signal n → AMA10.CoreEventReverse.Signal n)
    (leftAdjoint : ∀ i cotangent direction,
      AMA10.CoreEventReverse.pairing cotangent (leftJvp i direction) =
        AMA10.CoreEventReverse.pairing (leftVjp i cotangent) direction)
    (rightAdjoint : ∀ i cotangent direction,
      AMA10.CoreEventReverse.pairing cotangent (rightJvp i direction) =
        AMA10.CoreEventReverse.pairing (rightVjp i cotangent) direction)
    (cotangent direction : AMA10.CoreEventReverse.Signal n) :
    AMA10.CoreEventReverse.pairing cotangent
        (AMA10.CoreEventReverse.forwardChain rightSteps rightJvp
          (AMA10.CoreEventReverse.forwardChain leftSteps leftJvp direction)) =
      AMA10.CoreEventReverse.pairing
        (AMA10.CoreEventReverse.reverseChain leftSteps leftVjp
          (AMA10.CoreEventReverse.reverseChain rightSteps rightVjp cotangent))
        direction := by
  calc
    AMA10.CoreEventReverse.pairing cotangent
        (AMA10.CoreEventReverse.forwardChain rightSteps rightJvp
          (AMA10.CoreEventReverse.forwardChain leftSteps leftJvp direction)) =
      AMA10.CoreEventReverse.pairing
        (AMA10.CoreEventReverse.reverseChain rightSteps rightVjp cotangent)
        (AMA10.CoreEventReverse.forwardChain leftSteps leftJvp direction) :=
      AMA10.CoreEventReverse.reverse_chain_pairing rightSteps
        rightJvp rightVjp rightAdjoint cotangent
        (AMA10.CoreEventReverse.forwardChain leftSteps leftJvp direction)
    _ = AMA10.CoreEventReverse.pairing
        (AMA10.CoreEventReverse.reverseChain leftSteps leftVjp
          (AMA10.CoreEventReverse.reverseChain rightSteps rightVjp cotangent))
        direction :=
      AMA10.CoreEventReverse.reverse_chain_pairing leftSteps
        leftJvp leftVjp leftAdjoint
        (AMA10.CoreEventReverse.reverseChain rightSteps rightVjp cotangent)
        direction

end AMA10.CoreDynamicCells
