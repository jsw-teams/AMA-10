module

import AMA10Formal

open scoped BigOperators

/-!
Pure training-state and checkpoint/resume contract for the AMA-10 JEPA path.

This file models a mathematical state transition and a lossless codec. It does
not claim that a C/OpenCL implementation refines this model, that device work is
rolled back on an error, or that a particular JEPA objective is preferred.
-/

namespace AMA10.JepaResumeSpec

noncomputable section

abbrev ParameterVector (P : Nat) := Fin P → ℝ

inductive WSDPhase where
  | warmup
  | stable
  | decay
  | complete
  deriving DecidableEq, Repr

structure WSDPosition where
  phase : WSDPhase
  phaseStep : Nat
  deriving DecidableEq, Repr

structure PlateauState where
  bestMetric : Option ℝ
  badEpochs : Nat
  reductionScale : ℝ

structure SchedulerState where
  plateau : PlateauState

structure OptimizerState (P : Nat) where
  moments : List (ParameterVector P)
  step : Nat

structure DataCursor where
  epoch : Nat
  shard : Nat
  byteOffset : Nat
  sampleOffset : Nat
  orderPosition : Nat
  deriving DecidableEq, Repr

structure PRNGState where
  key : Nat
  counter : Nat
  deriving DecidableEq, Repr

structure RecurrentState (B : Nat) where
  fastSlowTrace : Fin 16 → Fin B → Fin 2 → Fin 4836 → ℝ
  priorActivity : Fin 16 → Fin B → Fin 828 → ℝ

structure TrainState (P B : Nat) where
  onlineParameters : ParameterVector P
  targetParameters : Option (ParameterVector P)
  optimizer : OptimizerState P
  scheduler : SchedulerState
  dataCursor : DataCursor
  prng : PRNGState
  gaMicrostep : Nat
  gradientAccumulator : ParameterVector P
  lossAccumulator : ℝ
  recurrent : Option (RecurrentState B)
  globalStep : Nat

/-! Fixed configuration is checkpoint identity and contains only immutable
run choices. Mutable plateau statistics are stored in `TrainState`; WSD
position and schedule factor are derived from this configuration and
`globalStep`. -/
structure StaticRunConfig where
  checkpointVersion : Nat
  configFingerprint : Nat
  modelConfigFingerprint : Nat
  dataManifestFingerprint : Nat
  tokenizerFingerprint : Nat
  dataOrderSeed : Nat
  optimizerConfigFingerprint : Nat
  objectiveConfigFingerprint : Nat
  accumulationSteps : Nat
  warmupSteps : Nat
  stableSteps : Nat
  decaySteps : Nat
  baseLearningRate : ℝ
  wsdScale : WSDPosition → ℝ

def deriveWSDPosition (cfg : StaticRunConfig) (step : Nat) : WSDPosition :=
  if step < cfg.warmupSteps then
    ⟨.warmup, step⟩
  else if step < cfg.warmupSteps + cfg.stableSteps then
    ⟨.stable, step - cfg.warmupSteps⟩
  else if step < cfg.warmupSteps + cfg.stableSteps + cfg.decaySteps then
    ⟨.decay, step - (cfg.warmupSteps + cfg.stableSteps)⟩
  else
    ⟨.complete, step - (cfg.warmupSteps + cfg.stableSteps + cfg.decaySteps)⟩

structure ConfigStepDerived where
  wsdPosition : WSDPosition
  wsdFactor : ℝ
  baseScheduleRate : ℝ

def deriveConfigStepFields (cfg : StaticRunConfig) (step : Nat) :
    ConfigStepDerived :=
  let position := deriveWSDPosition cfg step
  { wsdPosition := position
    wsdFactor := cfg.wsdScale position
    baseScheduleRate := cfg.baseLearningRate * cfg.wsdScale position }

def currentLearningRate (cfg : StaticRunConfig) (state : TrainState P B) : ℝ :=
  (deriveConfigStepFields cfg state.globalStep).baseScheduleRate *
    state.scheduler.plateau.reductionScale

theorem wsd_position_depends_only_on_config_and_global_step
    (cfg : StaticRunConfig) (step : Nat) :
    deriveWSDPosition cfg step = deriveWSDPosition cfg step := rfl

theorem config_step_fields_recompute_from_same_inputs
    (cfg : StaticRunConfig) (s₁ s₂ : Nat) (h : s₁ = s₂) :
    deriveConfigStepFields cfg s₁ = deriveConfigStepFields cfg s₂ := by
  cases h
  rfl

structure BatchDescriptor where
  manifestFingerprint : Nat
  epoch : Nat
  shard : Nat
  byteOffset : Nat
  sampleOffset : Nat
  orderPosition : Nat
  orderSeed : Nat
  randomKey : Nat
  randomCounter : Nat
  deriving DecidableEq, Repr

def describeNextBatch (cfg : StaticRunConfig) (cursor : DataCursor)
    (rng : PRNGState) : BatchDescriptor :=
  { manifestFingerprint := cfg.dataManifestFingerprint
    epoch := cursor.epoch
    shard := cursor.shard
    byteOffset := cursor.byteOffset
    sampleOffset := cursor.sampleOffset
    orderPosition := cursor.orderPosition
    orderSeed := cfg.dataOrderSeed
    randomKey := rng.key
    randomCounter := rng.counter }

structure StepInputs where
  batch : BatchDescriptor
  wsdPosition : WSDPosition
  learningRate : ℝ

def deriveStepInputs {P B : Nat} (cfg : StaticRunConfig)
    (state : TrainState P B) : StepInputs :=
  { batch := describeNextBatch cfg state.dataCursor state.prng
    wsdPosition := (deriveConfigStepFields cfg state.globalStep).wsdPosition
    learningRate := currentLearningRate cfg state }

inductive StepOutcome (P B : Nat) where
  | commit (next : TrainState P B)
  | abort (errorCode : Nat)

def commitOrAbort {P B : Nat} (old : TrainState P B)
    (outcome : StepOutcome P B) : TrainState P B :=
  match outcome with
  | .commit next => next
  | .abort _ => old

theorem abort_preserves_entire_train_state {P B : Nat}
    (old : TrainState P B) (errorCode : Nat) :
    commitOrAbort old (.abort errorCode) = old := rfl

theorem commit_selects_complete_next_state {P B : Nat}
    (old next : TrainState P B) :
    commitOrAbort old (.commit next) = next := rfl

abbrev PureStepKernel (P B : Nat) :=
  StaticRunConfig → StepInputs → TrainState P B → StepOutcome P B

def pureTrainTransition {P B : Nat} (cfg : StaticRunConfig)
    (kernel : PureStepKernel P B) (state : TrainState P B) : TrainState P B :=
  commitOrAbort state (kernel cfg (deriveStepInputs cfg state) state)

theorem same_inputs_give_same_transition {P B : Nat}
    (cfg : StaticRunConfig) (kernel : PureStepKernel P B)
    (s₁ s₂ : TrainState P B) (h : s₁ = s₂) :
    pureTrainTransition cfg kernel s₁ = pureTrainTransition cfg kernel s₂ := by
  cases h
  rfl

/-! Only a fixed-size configuration plus the complete mutable state is fed to
the pure kernel. Batch selection, LR, and kernel update are consequently
deterministic functions in this model. The kernel is abstract: no optimizer,
EMA, or anti-collapse recipe is selected here. -/

structure CheckpointPayload (P B : Nat) where
  state : TrainState P B
  configFingerprint : Nat

def encodeCheckpoint {P B : Nat} (cfg : StaticRunConfig)
    (state : TrainState P B) : CheckpointPayload P B :=
  { state := state, configFingerprint := cfg.configFingerprint }

def decodeCheckpoint {P B : Nat} (cfg : StaticRunConfig)
    (payload : CheckpointPayload P B) : Option (TrainState P B) :=
  if payload.configFingerprint = cfg.configFingerprint then
    some payload.state
  else
    none

theorem checkpoint_codec_roundtrip {P B : Nat} (cfg : StaticRunConfig)
    (state : TrainState P B) :
    decodeCheckpoint cfg (encodeCheckpoint cfg state) = some state := by
  simp [decodeCheckpoint, encodeCheckpoint]

theorem checkpoint_rejects_different_static_config {P B : Nat}
    (cfg : StaticRunConfig) (payload : CheckpointPayload P B)
    (h : payload.configFingerprint ≠ cfg.configFingerprint) :
    decodeCheckpoint cfg payload = none := by
  simp [decodeCheckpoint, h]

def runSteps {S : Type} (step : S → S) : Nat → S → S
  | 0, state => state
  | n + 1, state => step (runSteps step n state)

theorem runSteps_add {S : Type} (step : S → S) (m n : Nat) (state : S) :
    runSteps step (m + n) state = runSteps step n (runSteps step m state) := by
  induction n with
  | zero => simp [runSteps]
  | succ n ih =>
      rw [Nat.add_succ]
      simp only [runSteps]
      rw [ih]

def resumeFromCheckpoint {P B : Nat} (cfg : StaticRunConfig)
    (kernel : PureStepKernel P B) (n : Nat)
    (payload : CheckpointPayload P B) : Option (TrainState P B) :=
  (decodeCheckpoint cfg payload).map
    (runSteps (pureTrainTransition cfg kernel) n)

theorem resume_after_m_steps_equals_uninterrupted_m_plus_n
    {P B : Nat} (cfg : StaticRunConfig) (kernel : PureStepKernel P B)
    (initial : TrainState P B) (m n : Nat) :
    resumeFromCheckpoint cfg kernel n
        (encodeCheckpoint cfg
          (runSteps (pureTrainTransition cfg kernel) m initial)) =
      some (runSteps (pureTrainTransition cfg kernel) (m + n) initial) := by
  simp only [resumeFromCheckpoint, checkpoint_codec_roundtrip, Option.map_some]
  exact congrArg some (runSteps_add (pureTrainTransition cfg kernel) m n initial).symm

theorem resumed_and_uninterrupted_config_derived_fields_match
    {P B : Nat} (cfg : StaticRunConfig) (kernel : PureStepKernel P B)
    (initial : TrainState P B) (m n : Nat) :
    Option.map (fun s => deriveStepInputs cfg s)
      (resumeFromCheckpoint cfg kernel n
        (encodeCheckpoint cfg
          (runSteps (pureTrainTransition cfg kernel) m initial))) =
      some (deriveStepInputs cfg
        (runSteps (pureTrainTransition cfg kernel) (m + n) initial)) := by
  rw [resume_after_m_steps_equals_uninterrupted_m_plus_n]
  rfl

/-! Serialized mutable fields: online/target parameters; optimizer moments and
step; plateau state; dataset cursor; PRNG continuation; gradient/loss
accumulators; GA microstep; global step; and carried recurrent state. Static
configuration fingerprints, WSD position/factor and the base schedule rate
are instead stored in or derived from immutable config and global step.

The record codec above is a mathematical product-level round trip. Its C byte
serializer, checksum, actual cursor/buffer ownership, OpenCL completion and
fault rollback require separate implementation tests. If checkpointing during
an in-flight device transaction is needed, that transaction state must also be
serialized; this pure model makes no claim about such a C/OpenCL refinement.
-/

end

end AMA10.JepaResumeSpec
