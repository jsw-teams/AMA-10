module

public import CoreDynamicCells

public section

/-!
# CORE schema-6 dynamic-cell architecture contracts

This module proves arithmetic and functional contracts for the specified
schema and causal sequence equations. It does not claim refinement of the
C/OpenCL implementation.
-/

namespace AMA10.CoreDynamicArchitecture

def coreParameters : Nat := 141675520
def routerParameters : Nat := 32852
def predictiveTraceParameters : Nat := 2048
def byteDecoderParameters : Nat := 214464
def schema6GlobalDescriptors : Nat := 24
def schema6LayerCount : Nat := 16
def schema6LayerDescriptors : Nat := 10
def schema6Descriptors : Nat :=
  schema6GlobalDescriptors + schema6LayerCount * schema6LayerDescriptors
def descriptorBytes : Nat := 48
def headerBytes : Nat := 168
def footerBytes : Nat := 32

def schema6Parameters : Nat :=
  coreParameters + routerParameters + predictiveTraceParameters +
    byteDecoderParameters
def schema6PayloadBytes : Nat := 2 * schema6Parameters
def schema6MetadataBytes : Nat :=
  headerBytes + schema6Descriptors * descriptorBytes
def schema6FileBytes : Nat :=
  schema6MetadataBytes + schema6PayloadBytes + footerBytes

theorem schema6_parameter_count_exact : schema6Parameters = 141924884 := by
  norm_num [schema6Parameters, coreParameters, routerParameters,
    predictiveTraceParameters, byteDecoderParameters]

theorem schema6_bf16_payload_exact : schema6PayloadBytes = 283849768 := by
  norm_num [schema6PayloadBytes, schema6Parameters, coreParameters,
    routerParameters, predictiveTraceParameters, byteDecoderParameters]

theorem schema6_descriptor_count_exact : schema6Descriptors = 184 := by
  norm_num [schema6Descriptors, schema6GlobalDescriptors,
    schema6LayerCount, schema6LayerDescriptors]

theorem schema6_metadata_exact : schema6MetadataBytes = 9000 := by
  norm_num [schema6MetadataBytes, headerBytes, schema6Descriptors,
    descriptorBytes, schema6GlobalDescriptors, schema6LayerCount,
    schema6LayerDescriptors]

theorem schema6_file_exact : schema6FileBytes = 283858800 := by
  norm_num [schema6FileBytes, schema6MetadataBytes, schema6PayloadBytes,
    headerBytes, footerBytes, schema6Descriptors, descriptorBytes,
    schema6GlobalDescriptors, schema6LayerCount, schema6LayerDescriptors,
    schema6Parameters, coreParameters, routerParameters,
    predictiveTraceParameters, byteDecoderParameters]

structure PredictiveTraceState where
  fast : ℝ
  slow : ℝ

def traceStep (fastDecay slowDecay : ℝ) (state : PredictiveTraceState)
    (event : ℝ) : PredictiveTraceState :=
  { fast := fastDecay * state.fast + (1 - fastDecay) * event
    slow := slowDecay * state.slow + (1 - slowDecay) * state.fast }

def traceRun (fastDecay slowDecay : ℝ) (initial : PredictiveTraceState)
    (events : List ℝ) : PredictiveTraceState :=
  events.foldl (traceStep fastDecay slowDecay) initial

def routerResidual (state : PredictiveTraceState) (event : ℝ) : ℝ × ℝ :=
  (event - state.fast, state.fast - state.slow)

theorem predictive_trace_chunks_compose
    (fastDecay slowDecay : ℝ) (initial : PredictiveTraceState)
    (left right : List ℝ) :
    traceRun fastDecay slowDecay initial (left ++ right) =
      traceRun fastDecay slowDecay
        (traceRun fastDecay slowDecay initial left) right := by
  simp [traceRun, List.foldl_append]

/- The decoder receives the previous completed-cell context for the current
byte and at most eight earlier raw symbols, represented newest first. -/
def causalDecoderInputs {Context Symbol : Type} (historyWidth : Nat)
    (history : List Symbol) : List (Context × Symbol) →
      List (Context × List Symbol)
  | [] => []
  | (context, current) :: rest =>
      (context, history.take historyWidth) ::
        causalDecoderInputs historyWidth
          ((current :: history).take historyWidth) rest

theorem causal_decoder_prefix_has_no_future
    {Context Symbol : Type} (historyWidth : Nat)
    (history : List Symbol) (left right : List (Context × Symbol))
    (prefixLength : Nat) (samePrefix : left.take prefixLength =
      right.take prefixLength) :
    (causalDecoderInputs historyWidth history left).take prefixLength =
      (causalDecoderInputs historyWidth history right).take prefixLength := by
  induction prefixLength generalizing history left right with
  | zero => simp
  | succ n ih =>
      cases left with
      | nil =>
          cases right with
          | nil => rfl
          | cons first rest => simp at samePrefix
      | cons first leftRest =>
          cases right with
          | nil => simp at samePrefix
          | cons other rightRest =>
              simp only [List.take_succ_cons] at samePrefix
              injection samePrefix with sameHead sameTail
              cases sameHead
              simp only [causalDecoderInputs, List.take_succ_cons]
              congr 1
              exact ih ((first.2 :: history).take historyWidth)
                leftRest rightRest sameTail

/- A learned boundary probability attached to event t closes the open prefix
after adding event t. Forced role/modality/mask transitions are represented by
the caller's before-event transition and therefore do not change this rule. -/
def spanThroughCurrent {Event : Type} (openPrefix : List Event)
    (current : Event) : List Event := openPrefix ++ [current]

def closeAfterEvent {Event : Type} (boundaryAfter : Bool)
    (openPrefix : List Event) (current : Event) : Option (List Event) :=
  if boundaryAfter then some (spanThroughCurrent openPrefix current) else none

theorem boundary_after_closes_through_current {Event : Type}
    (openPrefix : List Event) (current : Event) :
    closeAfterEvent true openPrefix current = some (openPrefix ++ [current]) := by
  rfl

theorem boundary_after_span_includes_current {Event : Type}
    (openPrefix : List Event) (current : Event)
    (closed : List Event)
    (isClosed : closeAfterEvent true openPrefix current = some closed) :
    closed = openPrefix ++ [current] := by
  simpa [closeAfterEvent, spanThroughCurrent] using isClosed.symm

/- Re-exported contracts from CoreDynamicCells provide exact byte and
Assistant-mask flattening, checkpoint replay, and cross-boundary cotangents. -/
theorem dynamic_partition_byte_contract
    {α : Type} {offset : Nat} {bytes : List α} {mask : List Bool}
    (partition : AMA10.CoreDynamicCells.CellPartition α offset bytes mask) :
    partition.decodeBytes = bytes :=
  AMA10.CoreDynamicCells.partition_reconstructs_every_byte partition

theorem dynamic_partition_mask_contract
    {α : Type} {offset : Nat} {bytes : List α} {mask : List Bool}
    (partition : AMA10.CoreDynamicCells.CellPartition α offset bytes mask) :
    partition.decodeAssistantMask = mask :=
  AMA10.CoreDynamicCells.partition_preserves_assistant_mask partition

end AMA10.CoreDynamicArchitecture
