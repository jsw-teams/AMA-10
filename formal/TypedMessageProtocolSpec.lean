module

import Mathlib.Data.Fin.Basic
import Mathlib.Tactic.NormNum

/-!
Finite token and message-framing contract for AMA-10's 320-row language head.

The proofs constrain the protocol equations. `--byte-codec-self-test` and the
integration tests are still needed to establish agreement with the C runtime.
-/

namespace TypedMessageProtocolSpec

abbrev Token := Fin 320
abbrev RawByte := Fin 256

def eos : Token := ⟨256, by decide⟩
def bos : Token := ⟨257, by decide⟩
def msgStart : Token := ⟨258, by decide⟩
def msgEnd : Token := ⟨259, by decide⟩
def roleSystem : Token := ⟨260, by decide⟩
def roleUser : Token := ⟨261, by decide⟩
def roleAssistant : Token := ⟨262, by decide⟩
def roleToolCall : Token := ⟨263, by decide⟩
def roleToolResult : Token := ⟨264, by decide⟩
def modalityImage : Token := ⟨265, by decide⟩
def modalityAudio : Token := ⟨266, by decide⟩
def modalityVideo : Token := ⟨267, by decide⟩
def pad : Token := ⟨319, by decide⟩

inductive Role where
  | system | user | assistant | toolCall | toolResult
  deriving DecidableEq, Repr

def roleToken : Role → Token
  | .system => roleSystem
  | .user => roleUser
  | .assistant => roleAssistant
  | .toolCall => roleToolCall
  | .toolResult => roleToolResult

def rawToken (b : RawByte) : Token :=
  ⟨b.val, Nat.lt_trans b.isLt (by decide : 256 < 320)⟩

def rawContent (content : List RawByte) : List Token := content.map rawToken

def encodeInputMessage (role : Role) (content : List RawByte) : List Token :=
  [msgStart, roleToken role] ++ rawContent content ++ [msgEnd]

def assistantGenerationPrefix : List Token := [msgStart, roleAssistant]

def assistantTargets (content : List RawByte) : List Token :=
  rawContent content ++ [eos]

def completedAssistantMessage (content : List RawByte) : List Token :=
  assistantGenerationPrefix ++ assistantTargets content ++ [msgEnd]

def samplerCandidate (t : Token) : Prop := 1 ≤ t.val ∧ t.val ≤ eos.val

def emittedByte (t : Token) : Prop := 1 ≤ t.val ∧ t.val < 256

theorem raw_token_value (b : RawByte) : (rawToken b).val = b.val := rfl

theorem raw_token_is_byte_range (b : RawByte) :
    (rawToken b).val < eos.val := by
  exact b.isLt

theorem role_tokens_are_outside_raw_byte_range (role : Role) :
    eos.val < (roleToken role).val := by
  cases role <;> decide

theorem raw_payload_cannot_equal_role_control (b : RawByte) (role : Role) :
    rawToken b ≠ roleToken role := by
  intro h
  have hv := congrArg Fin.val h
  have hb := raw_token_is_byte_range b
  have hr := role_tokens_are_outside_raw_byte_range role
  omega

theorem completed_assistant_ends_after_eos (content : List RawByte) :
    completedAssistantMessage content =
      assistantGenerationPrefix ++ assistantTargets content ++ [msgEnd] := rfl

theorem assistant_target_ends_with_eos (content : List RawByte) :
    (assistantTargets content).getLast? = some eos := by
  simp [assistantTargets]

theorem eos_is_candidate : samplerCandidate eos := by
  exact ⟨by decide, le_rfl⟩

theorem candidate_other_than_eos_is_byte (t : Token)
    (hCandidate : samplerCandidate t) (hNotEos : t ≠ eos) : emittedByte t := by
  have hUpper : t.val ≤ 256 := hCandidate.2
  have hNe : t.val ≠ 256 := by
    intro h
    apply hNotEos
    apply Fin.ext
    exact h
  exact ⟨hCandidate.1, by omega⟩

/-- The C CE kernel reads mask[i] for the next-token label ids[i+1]. -/
def predictorMask {n : Nat} (targetMask : Fin (n + 1) → Bool) :
    Fin n → Bool := fun i => targetMask ⟨i.val + 1, by omega⟩

theorem predictor_mask_selects_next_target {n : Nat}
    (targetMask : Fin (n + 1) → Bool) (i : Fin n) :
    predictorMask targetMask i = targetMask ⟨i.val + 1, by omega⟩ := rfl

end TypedMessageProtocolSpec
