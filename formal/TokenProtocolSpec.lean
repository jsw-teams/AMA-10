module

public import Mathlib.Data.Fin.Basic
public import Mathlib.Tactic.NormNum

/-!
Typed token and assistant-output protocol specification.

This module specifies the ID partition and stop semantics intended for the C11
runtime. It proves properties of this Lean model; it does not establish that
the C/OpenCL implementation refines the model.
-/

namespace TokenProtocolSpec

abbrev TokenId := Fin 320
abbrev RawByte := Fin 256
abbrev ProtocolOffset := Fin 64

def rawId (b : RawByte) : TokenId := ⟨b.val, by omega⟩
def protocolId (p : ProtocolOffset) : TokenId := ⟨256 + p.val, by omega⟩

def rawDecode (id : TokenId) : Option RawByte :=
  if h : id.val < 256 then some ⟨id.val, h⟩ else none

def rawEncodeList (bytes : List RawByte) : List TokenId := bytes.map rawId
def rawDecodeList : List TokenId → Option (List RawByte)
  | [] => some []
  | id :: rest => do
      let b ← rawDecode id
      let decoded ← rawDecodeList rest
      pure (b :: decoded)

theorem raw_id_roundtrip (b : RawByte) : rawDecode (rawId b) = some b := by
  simp [rawDecode, rawId, b.isLt]

theorem raw_bytes_roundtrip (bytes : List RawByte) :
    rawDecodeList (rawEncodeList bytes) = some bytes := by
  induction bytes with
  | nil => rfl
  | cons b rest ih =>
    change rawDecodeList (rawId b :: rawEncodeList rest) = some (b :: rest)
    simp [rawEncodeList] at ih
    simp [rawDecodeList, raw_id_roundtrip, rawEncodeList, ih]

theorem raw_id_injective : Function.Injective rawId := by
  intro a b h
  have hv := congrArg Fin.val h
  simp [rawId] at hv
  apply Fin.ext
  exact hv

theorem protocol_id_injective : Function.Injective protocolId := by
  intro a b h
  apply Fin.ext
  have hv := congrArg Fin.val h
  simp [protocolId] at hv
  omega

theorem raw_protocol_disjoint (b : RawByte) (p : ProtocolOffset) :
    rawId b ≠ protocolId p := by
  intro h
  have hv := congrArg Fin.val h
  simp [rawId, protocolId] at hv
  omega

theorem id_partition (id : TokenId) :
    (∃ b : RawByte, rawId b = id) ∨ (∃ p : ProtocolOffset, protocolId p = id) := by
  by_cases h : id.val < 256
  · left
    refine ⟨⟨id.val, h⟩, ?_⟩
    apply Fin.ext
    rfl
  · right
    have hid := id.isLt
    refine ⟨⟨id.val - 256, by omega⟩, ?_⟩
    apply Fin.ext
    simp [protocolId]
    omega

def padId        : TokenId := protocolId ⟨0, by omega⟩
def bosId        : TokenId := protocolId ⟨1, by omega⟩
def eosId        : TokenId := protocolId ⟨2, by omega⟩
def msgStartId   : TokenId := protocolId ⟨3, by omega⟩
def msgEndId     : TokenId := protocolId ⟨4, by omega⟩
def roleSystemId : TokenId := protocolId ⟨5, by omega⟩
def roleUserId   : TokenId := protocolId ⟨6, by omega⟩
def roleAssistId : TokenId := protocolId ⟨7, by omega⟩
def toolCallId   : TokenId := protocolId ⟨8, by omega⟩
def toolResultId : TokenId := protocolId ⟨9, by omega⟩
def modImageId   : TokenId := protocolId ⟨10, by omega⟩
def modAudioId   : TokenId := protocolId ⟨11, by omega⟩
def modVideoId   : TokenId := protocolId ⟨12, by omega⟩

def namedProtocolIds : List TokenId :=
  [padId, bosId, eosId, msgStartId, msgEndId,
   roleSystemId, roleUserId, roleAssistId, toolCallId, toolResultId,
   modImageId, modAudioId, modVideoId]

theorem named_protocol_ids_pairwise_distinct : namedProtocolIds.Nodup := by
  decide

inductive AssistantOutput where
  | byte (value : RawByte)
  | messageEnd
  deriving DecidableEq

def assistantOutputId : AssistantOutput → TokenId
  | .byte b => rawId b
  | .messageEnd => msgEndId

theorem assistant_output_id_range (t : AssistantOutput) :
    (assistantOutputId t).val < 256 ∨ assistantOutputId t = msgEndId := by
  cases t with
  | byte b => left; exact b.isLt
  | messageEnd => right; rfl

inductive DecodeState where
  | active
  | ended
  deriving DecidableEq

def acceptOutput : DecodeState → AssistantOutput → Option DecodeState
  | .active, .byte _ => some .active
  | .active, .messageEnd => some .ended
  | .ended, _ => none

theorem ended_state_rejects_output (t : AssistantOutput) :
    acceptOutput .ended t = none := by
  cases t <;> rfl

def visibleThroughFirstEnd : List AssistantOutput → List AssistantOutput
  | [] => []
  | .messageEnd :: _ => [.messageEnd]
  | t :: rest => t :: visibleThroughFirstEnd rest

theorem first_end_discards_suffix (pre suffix : List AssistantOutput) :
    visibleThroughFirstEnd (pre ++ (AssistantOutput.messageEnd :: suffix)) =
      visibleThroughFirstEnd (pre ++ [AssistantOutput.messageEnd]) := by
  induction pre with
  | nil => rfl
  | cons head tail ih =>
    cases head with
    | messageEnd => rfl
    | byte b => simp [visibleThroughFirstEnd, ih]

end TokenProtocolSpec
