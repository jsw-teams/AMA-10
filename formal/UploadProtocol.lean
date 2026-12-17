module

public import Mathlib.Data.Finset.Basic

public section

/-!
An abstract, single-slot upload protocol. Reachable states are generated only
from `initial` by `Step`; event completions are explicit inputs to that
transition system. This file proves properties of the model, not conformance of
any C/OpenCL implementation to it.
-/

namespace UploadProtocol

structure Identity where
  generation : Nat
  chunkId : Nat
  recordId : Nat
  checksum : Nat
  deriving DecidableEq, Repr

inductive LeaseState where
  | free
  | held (owner : Identity)
  deriving DecidableEq, Repr

inductive EventState where
  | absent
  | pending (owner : Identity)
  | succeeded (owner : Identity)
  | failed (owner : Identity)
  deriving DecidableEq, Repr

def EventState.terminal : EventState → Prop
  | .absent => True
  | .pending _ => False
  | .succeeded _ => True
  | .failed _ => True

inductive Phase where
  | empty
  | staged
  | uploading
  | uploaded
  | computing
  | computed
  | failed
  | committed
  deriving DecidableEq, Repr

structure Slot where
  generation : Nat
  chunkId : Nat
  recordId : Nat
  checksum : Nat
  expectedIdentity : Option Identity
  hostLease : LeaseState
  uploadEvent : EventState
  computeEvent : EventState
  committedIdentities : Finset Identity
  phase : Phase
  deriving DecidableEq

def Slot.identity (s : Slot) : Identity :=
  ⟨s.generation, s.chunkId, s.recordId, s.checksum⟩

def initial : Slot :=
  { generation := 0
    chunkId := 0
    recordId := 0
    checksum := 0
    expectedIdentity := none
    hostLease := .free
    uploadEvent := .absent
    computeEvent := .absent
    committedIdentities := ∅
    phase := .empty }

inductive Action where
  | stage (chunkId recordId checksum : Nat)
  | enqueueUpload
  | uploadSucceeded
  | uploadFailed
  | releaseHostLease
  | startCompute
  | computeSucceeded
  | computeFailed
  | commit
  deriving DecidableEq, Repr

/- A single transition relation describes every externally visible action. -/
inductive Step : Slot → Action → Slot → Prop where
  | stage (s : Slot) (chunkId recordId checksum : Nat)
      (hphase : s.phase = .empty ∨ s.phase = .failed ∨ s.phase = .committed)
      (hlease : s.hostLease = .free)
      (hupload : s.uploadEvent.terminal)
      (hcompute : s.computeEvent.terminal) :
      Step s (.stage chunkId recordId checksum)
        { generation := s.generation + 1
          chunkId := chunkId
          recordId := recordId
          checksum := checksum
          expectedIdentity := some ⟨s.generation + 1, chunkId, recordId, checksum⟩
          hostLease := .held ⟨s.generation + 1, chunkId, recordId, checksum⟩
          uploadEvent := .absent
          computeEvent := .absent
          committedIdentities := s.committedIdentities
          phase := .staged }
  | enqueueUpload (s : Slot) (id : Identity)
      (hphase : s.phase = .staged)
      (hexpected : s.expectedIdentity = some id)
      (hidentity : s.identity = id)
      (hlease : s.hostLease = .held id)
      (hevent : s.uploadEvent = .absent) :
      Step s .enqueueUpload
        { s with phase := .uploading, uploadEvent := .pending id }
  | uploadSucceeded (s : Slot) (id : Identity)
      (hphase : s.phase = .uploading)
      (hexpected : s.expectedIdentity = some id)
      (hidentity : s.identity = id)
      (hevent : s.uploadEvent = .pending id) :
      Step s .uploadSucceeded
        { s with phase := .uploaded, uploadEvent := .succeeded id }
  | uploadFailed (s : Slot) (id : Identity)
      (hphase : s.phase = .uploading)
      (hexpected : s.expectedIdentity = some id)
      (hidentity : s.identity = id)
      (hevent : s.uploadEvent = .pending id) :
      Step s .uploadFailed
        { s with phase := .failed, uploadEvent := .failed id }
  | releaseHostLease (s : Slot) (id : Identity)
      (hexpected : s.expectedIdentity = some id)
      (hidentity : s.identity = id)
      (hlease : s.hostLease = .held id)
      (hupload : s.uploadEvent = .succeeded id ∨ s.uploadEvent = .failed id) :
      Step s .releaseHostLease { s with hostLease := .free }
  | startCompute (s : Slot) (id : Identity)
      (hphase : s.phase = .uploaded)
      (hexpected : s.expectedIdentity = some id)
      (hidentity : s.identity = id)
      (hupload : s.uploadEvent = .succeeded id)
      (hcompute : s.computeEvent = .absent) :
      Step s .startCompute
        { s with phase := .computing, computeEvent := .pending id }
  | computeSucceeded (s : Slot) (id : Identity)
      (hphase : s.phase = .computing)
      (hexpected : s.expectedIdentity = some id)
      (hidentity : s.identity = id)
      (hupload : s.uploadEvent = .succeeded id)
      (hcompute : s.computeEvent = .pending id) :
      Step s .computeSucceeded
        { s with phase := .computed, computeEvent := .succeeded id }
  | computeFailed (s : Slot) (id : Identity)
      (hphase : s.phase = .computing)
      (hexpected : s.expectedIdentity = some id)
      (hidentity : s.identity = id)
      (hupload : s.uploadEvent = .succeeded id)
      (hcompute : s.computeEvent = .pending id) :
      Step s .computeFailed
        { s with phase := .failed, computeEvent := .failed id }
  | commit (s : Slot) (id : Identity)
      (hphase : s.phase = .computed)
      (hexpected : s.expectedIdentity = some id)
      (hidentity : s.identity = id)
      (hupload : s.uploadEvent = .succeeded id)
      (hcompute : s.computeEvent = .succeeded id)
      (hfresh : id ∉ s.committedIdentities) :
      Step s .commit
        { s with phase := .committed, committedIdentities := insert id s.committedIdentities }

inductive Reachable : Slot → Prop where
  | initial : Reachable initial
  | next {s t : Slot} {action : Action}
      (previous : Reachable s) (step : Step s action t) : Reachable t

theorem stage_requires_terminal_events {s t : Slot} {chunkId recordId checksum : Nat}
    (h : Step s (.stage chunkId recordId checksum) t) :
    s.hostLease = .free ∧ s.uploadEvent.terminal ∧ s.computeEvent.terminal := by
  cases h with
  | stage _ _ _ hphase hlease hupload hcompute => exact ⟨hlease, hupload, hcompute⟩

theorem pending_upload_keeps_host_lease (s : Slot) (h : Reachable s) :
    ∀ id, s.uploadEvent = .pending id → s.hostLease = .held id := by
  induction h with
  | initial => simp [initial]
  | next previous step ih =>
      cases step with
      | stage _ _ _ _ _ _ _ => simp_all
      | enqueueUpload _ _ _ _ _ _ => simp_all [Slot.identity]
      | uploadSucceeded _ _ _ _ _ => simp_all [Slot.identity]
      | uploadFailed _ _ _ _ _ => simp_all [Slot.identity]
      | releaseHostLease _ _ _ _ hupload =>
          intro id hpending
          rcases hupload with hupload | hupload <;> simp_all
      | startCompute _ _ _ _ _ _ => simp_all [Slot.identity]
      | computeSucceeded _ _ _ _ _ _ => simp_all [Slot.identity]
      | computeFailed _ _ _ _ _ _ => simp_all [Slot.identity]
      | commit _ _ _ _ _ _ _ => simp_all [Slot.identity]

theorem active_compute_is_bound_to_uploaded_identity (s : Slot) (h : Reachable s) :
    ∀ id, (s.computeEvent = .pending id ∨ s.computeEvent = .succeeded id ∨
      s.computeEvent = .failed id) →
      s.expectedIdentity = some id ∧ s.identity = id ∧
        s.uploadEvent = .succeeded id := by
  induction h with
  | initial => simp [initial]
  | next previous step ih =>
      cases step with
      | stage _ _ _ _ _ _ _ => simp_all [Slot.identity]
      | enqueueUpload _ _ _ _ _ _ => simp_all [Slot.identity]
      | uploadSucceeded _ _ _ _ _ => simp_all [Slot.identity]
      | uploadFailed _ _ _ _ _ => simp_all [Slot.identity]
      | releaseHostLease _ _ _ _ _ =>
          intro id hcompute
          simpa [Slot.identity] using ih id hcompute
      | startCompute _ _ _ _ _ _ => simp_all [Slot.identity]
      | computeSucceeded _ _ _ _ _ _ => simp_all [Slot.identity]
      | computeFailed _ _ _ _ _ _ => simp_all [Slot.identity]
      | commit _ _ _ _ _ _ _ => simp_all [Slot.identity]

theorem committed_phase_has_valid_identity (s : Slot) (h : Reachable s) :
    s.phase = .committed →
      ∃ id, s.expectedIdentity = some id ∧ s.identity = id ∧
        s.uploadEvent = .succeeded id ∧ s.computeEvent = .succeeded id ∧
        id ∈ s.committedIdentities := by
  induction h with
  | initial => simp [initial]
  | next previous step ih =>
      cases step with
      | stage _ _ _ _ _ _ _ =>
          intro hcommitted
          simp at hcommitted
      | enqueueUpload _ _ _ _ _ _ =>
          intro hcommitted
          simp at hcommitted
      | uploadSucceeded _ _ _ _ _ =>
          intro hcommitted
          simp at hcommitted
      | uploadFailed _ _ _ _ _ =>
          intro hcommitted
          simp at hcommitted
      | releaseHostLease _ _ _ _ _ =>
          intro hcommitted
          exact ih hcommitted
      | startCompute _ _ _ _ _ _ =>
          intro hcommitted
          simp at hcommitted
      | computeSucceeded _ _ _ _ _ _ =>
          intro hcommitted
          simp at hcommitted
      | computeFailed _ _ _ _ _ _ =>
          intro hcommitted
          simp at hcommitted
      | commit id _ hexpected hidentity hupload hcompute _ =>
          intro _
          exact ⟨id, hexpected, hidentity, hupload, hcompute, by simp⟩

theorem release_requires_upload_terminal {s t : Slot}
    (h : Step s .releaseHostLease t) : s.uploadEvent.terminal := by
  cases h with
  | releaseHostLease id _ _ _ hupload =>
      rcases hupload with hsuccess | hfailure
      · rw [hsuccess]
        trivial
      · rw [hfailure]
        trivial

theorem pending_upload_prevents_reuse {s t : Slot} {chunkId recordId checksum : Nat}
    (id : Identity) (hpending : s.uploadEvent = .pending id)
    (hstage : Step s (.stage chunkId recordId checksum) t) : False := by
  have hterminal := (stage_requires_terminal_events hstage).2.1
  rw [hpending] at hterminal
  exact hterminal

theorem compute_start_requires_same_completed_upload {s t : Slot}
    (h : Step s .startCompute t) :
    ∃ id, s.expectedIdentity = some id ∧ s.identity = id ∧
      s.uploadEvent = .succeeded id := by
  cases h with
  | startCompute id _ hexpected hidentity hupload _ =>
      exact ⟨id, hexpected, hidentity, hupload⟩

theorem commit_requires_current_completed_identity {s t : Slot}
    (h : Step s .commit t) :
    ∃ id, s.expectedIdentity = some id ∧ s.identity = id ∧
      s.uploadEvent = .succeeded id ∧ s.computeEvent = .succeeded id ∧
      id ∉ s.committedIdentities ∧ id ∈ t.committedIdentities := by
  cases h with
  | commit id _ hexpected hidentity hupload hcompute hfresh =>
      exact ⟨id, hexpected, hidentity, hupload, hcompute, hfresh, by simp⟩

theorem already_committed_identity_cannot_commit_again {s t : Slot} {id : Identity}
    (hseen : id ∈ s.committedIdentities) (hcurrent : s.identity = id)
    (hcommit : Step s .commit t) : False := by
  cases hcommit with
  | commit current _ _ hidentity _ _ hfresh =>
      have heq : current = id := hidentity.symm.trans hcurrent
      subst current
      rw [← hcurrent] at hseen
      exact hfresh hseen

theorem failed_phase_cannot_commit {s t : Slot}
    (hfailed : s.phase = .failed) (hcommit : Step s .commit t) : False := by
  cases hcommit with
  | commit _ hphase _ _ _ _ _ =>
      rw [hfailed] at hphase
      cases hphase

theorem commit_history_is_monotone {s t : Slot} {action : Action}
    (h : Step s action t) : s.committedIdentities ⊆ t.committedIdentities := by
  cases h <;> simp_all

theorem stage_advances_generation {s t : Slot} {chunkId recordId checksum : Nat}
    (h : Step s (.stage chunkId recordId checksum) t) :
    t.generation = s.generation + 1 ∧
      t.expectedIdentity = some t.identity ∧ t.hostLease = .held t.identity := by
  cases h with
  | stage _ _ _ _ _ _ _ => exact ⟨rfl, rfl, rfl⟩

end UploadProtocol
