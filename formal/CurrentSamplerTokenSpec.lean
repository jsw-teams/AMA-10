module

public import Mathlib.Data.Fin.Basic
public import Mathlib.Tactic.NormNum

/-!
Current AMA-10 byte-generation contract, matching the inspected C sampler path.

The production unified config has a 320-row byte embedding/output space. The
current sampler uses `NV = 257`, loops over ids `1 <= id < NV`, and stops when
it draws id 256. Therefore emitted bytes are ids 1..255; typed ids 257..319
are outside this sampler. The trainer maps NUL delimiters to id 256. This is a
specification of that current interface, not the newer, separate runtime
message codec and not a C compiler-refinement proof.
-/

namespace CurrentSamplerTokenSpec

open Classical

abbrev ModelToken := Fin 320

def modelVocabSize : Nat := 320
def cSamplerNV : Nat := if modelVocabSize >= 257 then 257 else 256

def legacyEndId : ModelToken := ⟨256, by decide⟩

/-- The logit loop in `ama10_dialogue_generate`: `v = 1; v < NV; ++v`. -/
def cSamplerCandidate (id : ModelToken) : Prop :=
  1 ≤ id.val ∧ id.val < cSamplerNV

/-- IDs which can survive the C sampler's explicit `nb == 256` stop. -/
def cEmittedByte (id : ModelToken) : Prop :=
  1 ≤ id.val ∧ id.val < 256

/-- IDs 257..319 are typed input/control rows in the 320-row model space. -/
def typedControlId (offset : Fin 63) : ModelToken :=
  ⟨257 + offset.val, by omega⟩

theorem c_sampler_nv_is_257 : cSamplerNV = 257 := by
  norm_num [cSamplerNV, modelVocabSize]

theorem c_sampler_candidate_range (id : ModelToken) :
    cSamplerCandidate id ↔ 1 ≤ id.val ∧ id.val < 257 := by
  simp [cSamplerCandidate, cSamplerNV, modelVocabSize]

theorem c_sampler_candidates_are_byte_or_stop (id : ModelToken) :
    cSamplerCandidate id ↔ cEmittedByte id ∨ id = legacyEndId := by
  rw [c_sampler_candidate_range]
  constructor
  · rintro ⟨hlo, hhi⟩
    by_cases heos : id.val = 256
    · right
      apply Fin.ext
      exact heos
    · left
      exact ⟨hlo, by omega⟩
  · rintro (hbyte | heos)
    · change 1 ≤ id.val ∧ id.val < 256 at hbyte
      exact ⟨hbyte.1, by omega⟩
    · subst id
      exact ⟨by norm_num [legacyEndId], by norm_num [legacyEndId]⟩

theorem eos_is_in_sampler_and_first_non_byte (id : ModelToken)
    (h : id = legacyEndId) :
    cSamplerCandidate id ∧ ¬ cEmittedByte id := by
  subst id
  constructor
  · rw [c_sampler_candidate_range]
    norm_num [legacyEndId]
  · norm_num [cEmittedByte, legacyEndId]

theorem typed_control_ids_are_above_sampler (p : Fin 63) :
    256 < (typedControlId p).val := by
  change 256 < 257 + p.val
  omega

theorem sampler_bytes_exclude_typed_control (id : ModelToken)
    (hbyte : cEmittedByte id) (p : Fin 63) :
    id ≠ typedControlId p := by
  intro heq
  have hval := congrArg Fin.val heq
  have hcontrol := typed_control_ids_are_above_sampler p
  change 1 ≤ id.val ∧ id.val < 256 at hbyte
  omega

theorem emitted_bytes_are_never_zero (id : ModelToken)
    (hbyte : cEmittedByte id) : id.val ≠ 0 := by
  exact Nat.ne_of_gt hbyte.1

/-- A decoded item carries the exact C-emission range as a proof. -/
abbrev OutputByte := { id : ModelToken // cEmittedByte id }

/-- Decode generated ids up to EOS; invalid/control ids reject the stream. -/
noncomputable def decodeCOutput : List ModelToken → Option (List OutputByte)
  | [] => some []
  | id :: rest =>
      if id.val = 256 then some []
      else if hbyte : cEmittedByte id then
        match decodeCOutput rest with
        | some tail => some (⟨id, hbyte⟩ :: tail)
        | none => none
      else none

theorem decode_prefix_ignores_after_first_eos
    (pre suffix : List ModelToken) :
    decodeCOutput (pre ++ (legacyEndId :: suffix)) =
      decodeCOutput (pre ++ [legacyEndId]) := by
  induction pre with
  | nil => rfl
  | cons id rest ih =>
      by_cases heos : id.val = 256
      · simp [decodeCOutput, heos]
      · by_cases hbyte : cEmittedByte id
        · simp [decodeCOutput, heos, hbyte, ih]
        · simp [decodeCOutput, heos, hbyte]

theorem decode_rejects_typed_control (p : Fin 63) :
    decodeCOutput [typedControlId p] = none := by
  have hcontrol := typed_control_ids_are_above_sampler p
  have heos : (typedControlId p).val ≠ 256 := by omega
  have hbyte : ¬ cEmittedByte (typedControlId p) := by
    intro h
    change 1 ≤ (typedControlId p).val ∧ (typedControlId p).val < 256 at h
    omega
  simp [decodeCOutput, heos, hbyte]

theorem decoded_stream_has_no_typed_controls
    (ids : List ModelToken) (bytes : List OutputByte)
    (_hdecode : decodeCOutput ids = some bytes)
    (p : Fin 63) :
    ∀ b ∈ bytes, b.1 ≠ typedControlId p := by
  intro b _
  exact sampler_bytes_exclude_typed_control b.1 b.2 p

theorem decoded_stream_contains_only_nonzero_byte_ids
    (ids : List ModelToken) (bytes : List OutputByte)
    (_hdecode : decodeCOutput ids = some bytes) :
    ∀ b ∈ bytes, 1 ≤ b.1.val ∧ b.1.val < 256 := by
  intro b _
  exact b.2

theorem c_sampler_output_matches_c_loop_and_stop
    (id : ModelToken) :
    cSamplerCandidate id ∧ id ≠ legacyEndId ↔ cEmittedByte id := by
  rw [c_sampler_candidates_are_byte_or_stop]
  constructor
  · rintro ⟨h, hnot⟩
    rcases h with hbyte | heos
    · exact hbyte
    · exact False.elim (hnot heos)
  · intro hbyte
    exact ⟨Or.inl hbyte, by
      intro heos
      subst id
      norm_num [cEmittedByte, legacyEndId] at hbyte⟩

end CurrentSamplerTokenSpec
