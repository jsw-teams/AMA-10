module

import AMA10Formal
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

/-!
AMA-10 typed JEPA query schema v1.

This is an ideal-real / unbounded-natural specification of the current C
metadata ABI in `src/include/ama10_jepa_query.h` and
`src/model/ama10_jepa_query.c`. C's fixed-width integer bounds, IEEE NaN/Inf,
hash-table implementation, allocation failures, and libm/OpenCL numerical
refinement are separate runtime obligations. In particular, these theorems do
not claim bitwise or error-bounded agreement with C double/float `sin`, `cos`,
or `log`. List lengths and the 32,768 pair-count cap below use unbounded Lean
`Nat`; C uses `size_t` counts and separately checks overflow before allocation.
This specification does not prove that a concrete C caller's pointer/count
pair refines these natural-number predicates.

The query and token-reference types contain metadata only. A target payload is
modeled as a separate type and is deliberately absent from the query encoder.
-/

namespace AMA10.JepaQueryV1Spec

noncomputable section

inductive Modality where
  | text
  | image
  | audio
  | video
  deriving DecidableEq, Repr

inductive CoordinateUnit where
  | textByte
  | patchRow
  | patchColumn
  | melFrame
  | melBin
  | videoFrame
  | videoRow
  | videoColumn
  deriving DecidableEq, Repr

inductive HorizonUnit where
  | none
  | textByte
  | imagePatchReserved
  | audioFrame
  | videoFrame
  deriving DecidableEq, Repr

inductive ActionKind where
  | none
  | continuousVector
  | discreteReserved
  deriving DecidableEq, Repr

abbrev Coord := Fin 3 → Nat
abbrev ActionValues := Fin 4 → ℝ
abbrev QueryFeatures := Fin 64 → ℝ
abbrev TargetPayload := Fin 768 → ℝ

def modalityRank : Modality → Nat
  | .text => 1
  | .image => 2
  | .audio => 2
  | .video => 3

def modalityCode : Modality → Nat
  | .text => 0
  | .image => 1
  | .audio => 2
  | .video => 3

def modalityAt : Nat → Modality
  | 0 => .text
  | 1 => .image
  | 2 => .audio
  | _ => .video

def coordinateUnit (m : Modality) (axis : Fin 3) : Option CoordinateUnit :=
  match m, axis.val with
  | .text, 0 => some .textByte
  | .image, 0 => some .patchRow
  | .image, 1 => some .patchColumn
  | .audio, 0 => some .melFrame
  | .audio, 1 => some .melBin
  | .video, 0 => some .videoFrame
  | .video, 1 => some .videoRow
  | .video, 2 => some .videoColumn
  | _, _ => none

def horizonUnitCode : HorizonUnit → Nat
  | .none => 0
  | .textByte => 1
  | .imagePatchReserved => 2
  | .audioFrame => 3
  | .videoFrame => 4

def actionKindCode : ActionKind → Nat
  | .none => 0
  | .continuousVector => 1
  | .discreteReserved => 2

structure TypedAction where
  kind : ActionKind
  count : Nat
  code : Nat
  values : ActionValues

structure TargetQuery where
  schemaVersion : Nat
  reserved : Nat
  sourceMask : Finset Modality
  target : Modality
  targetRank : Nat
  sourceExtent : Modality → Coord
  targetExtent : Coord
  targetOrigin : Coord
  targetSize : Coord
  horizon : Nat
  horizonUnit : HorizonUnit
  action : TypedAction

structure TokenRef where
  modality : Modality
  coordinate : Coord
  reserved : Fin 3 → Nat
  deriving DecidableEq, Repr

/- No data field or payload pointer appears in either metadata structure. -/

def rankAxes (m : Modality) (axis : Fin 3) : Prop :=
  axis.val < modalityRank m

def targetAxis (q : TargetQuery) (axis : Fin 3) : Prop :=
  axis.val < q.targetRank

def expectedHorizonUnit (q : TargetQuery) : HorizonUnit :=
  if q.target = .image ∨ q.target ∉ q.sourceMask then .none
  else
    match q.target with
    | .text => .textByte
    | .image => .none
    | .audio => .audioFrame
    | .video => .videoFrame

def actionValid (action : TypedAction) : Prop :=
  match action.kind with
  | .none =>
      action.count = 0 ∧ action.code = 0 ∧ ∀ i, action.values i = 0
  | .continuousVector =>
      0 < action.count ∧ action.count ≤ 4 ∧ action.code = 0 ∧
      (∀ i, i.val < action.count → -1 ≤ action.values i ∧ action.values i ≤ 1) ∧
      (∀ i, action.count ≤ i.val → action.values i = 0)
  | .discreteReserved => False

structure QueryValid (q : TargetQuery) : Prop where
  schemaVersionV1 : q.schemaVersion = 1
  reservedZero : q.reserved = 0
  sourceMaskNonempty : q.sourceMask.Nonempty
  targetRankCorrect : q.targetRank = modalityRank q.target
  sourceExtentsWellFormed :
    ∀ m axis,
      (m ∈ q.sourceMask →
        ((rankAxes m axis → 0 < q.sourceExtent m axis) ∧
         (¬ rankAxes m axis → q.sourceExtent m axis = 0))) ∧
      (m ∉ q.sourceMask → q.sourceExtent m axis = 0)
  targetUnusedAxesZero :
    ∀ axis, ¬ targetAxis q axis →
      q.targetExtent axis = 0 ∧ q.targetOrigin axis = 0 ∧ q.targetSize axis = 0
  targetRegionBounded :
    ∀ axis, targetAxis q axis →
      0 < q.targetExtent axis ∧ 0 < q.targetSize axis ∧
      q.targetOrigin axis < q.targetExtent axis ∧
      q.targetOrigin axis + q.targetSize axis ≤ q.targetExtent axis
  sameModalityExtent :
    q.target ∈ q.sourceMask → q.sourceExtent q.target = q.targetExtent
  horizonUnitCorrect : q.horizonUnit = expectedHorizonUnit q
  noHorizonValueWithoutUnit : q.horizonUnit ≠ .none ∨ q.horizon = 0
  actionValidV1 : actionValid q.action

def sourceRefValid (q : TargetQuery) (r : TokenRef) : Prop :=
  r.modality ∈ q.sourceMask ∧
    (∀ axis, rankAxes r.modality axis →
      r.coordinate axis < q.sourceExtent r.modality axis) ∧
    (∀ axis, ¬ rankAxes r.modality axis → r.coordinate axis = 0) ∧
    (∀ axis, r.reserved axis = 0)

def targetRegionContains (q : TargetQuery) (r : TokenRef) : Prop :=
  r.modality = q.target ∧
    ∀ axis, targetAxis q axis →
      q.targetOrigin axis ≤ r.coordinate axis ∧
      r.coordinate axis < q.targetOrigin axis + q.targetSize axis ∧
      r.coordinate axis < q.targetExtent axis

def targetRefValid (q : TargetQuery) (r : TokenRef) : Prop :=
  targetRegionContains q r ∧
    (∀ axis, ¬ targetAxis q axis → r.coordinate axis = 0) ∧
    (∀ axis, r.reserved axis = 0)

def contextAvoidsTargetRegion (q : TargetQuery) (r : TokenRef) : Prop :=
  ¬ targetRegionContains q r

def observedSourceMask (refs : List TokenRef) : Finset Modality :=
  refs.foldl (fun acc ref => acc ∪ {ref.modality}) ∅

def latestContextAxis0 (q : TargetQuery) (refs : List TokenRef) : Nat :=
  refs.foldl
    (fun latest ref =>
      if ref.modality = q.target then max latest (ref.coordinate ⟨0, by decide⟩)
      else latest)
    0

def contextBoundary (q : TargetQuery) (refs : List TokenRef) : Nat :=
  latestContextAxis0 q refs + 1

def hasTargetModalityContext (q : TargetQuery) (refs : List TokenRef) : Prop :=
  ∃ ref, ref ∈ refs ∧ ref.modality = q.target

def horizonConsistent (q : TargetQuery) (refs : List TokenRef) : Prop :=
  if q.horizonUnit = .none then q.horizon = 0
  else
    hasTargetModalityContext q refs ∧
      contextBoundary q refs ≤ q.targetOrigin ⟨0, by decide⟩ ∧
      q.horizon = q.targetOrigin ⟨0, by decide⟩ - contextBoundary q refs

structure PairValid (q : TargetQuery) (contextRefs targetRefs : List TokenRef) : Prop where
  queryValid : QueryValid q
  contextCountPositive : 0 < contextRefs.length
  targetCountPositive : 0 < targetRefs.length
  totalReferenceCountBounded :
    contextRefs.length + targetRefs.length ≤ 32768
  sourceMaskExact : observedSourceMask contextRefs = q.sourceMask
  contextRefsValid : ∀ ref, ref ∈ contextRefs → sourceRefValid q ref
  targetRefsInRegion : ∀ ref, ref ∈ targetRefs → targetRefValid q ref
  contextOutsideTargetRegion :
    ∀ ref, ref ∈ contextRefs → contextAvoidsTargetRegion q ref
  refsUnique : (contextRefs ++ targetRefs).Nodup
  horizonExact : horizonConsistent q contextRefs

theorem modality_ranks_are_schema_v1 :
    modalityRank .text = 1 ∧ modalityRank .image = 2 ∧
    modalityRank .audio = 2 ∧ modalityRank .video = 3 := by
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem modality_axis_units_are_schema_v1 :
    coordinateUnit .text ⟨0, by decide⟩ = some .textByte ∧
    coordinateUnit .image ⟨0, by decide⟩ = some .patchRow ∧
    coordinateUnit .image ⟨1, by decide⟩ = some .patchColumn ∧
    coordinateUnit .audio ⟨0, by decide⟩ = some .melFrame ∧
    coordinateUnit .audio ⟨1, by decide⟩ = some .melBin ∧
    coordinateUnit .video ⟨0, by decide⟩ = some .videoFrame ∧
    coordinateUnit .video ⟨1, by decide⟩ = some .videoRow ∧
    coordinateUnit .video ⟨2, by decide⟩ = some .videoColumn := by
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem coordinate_unit_iff_active_axis (m : Modality) (axis : Fin 3) :
    (coordinateUnit m axis).isSome ↔ rankAxes m axis := by
  cases m <;> fin_cases axis <;>
    simp [coordinateUnit, rankAxes, modalityRank]

theorem valid_target_region_inside_extent {q : TargetQuery} (valid : QueryValid q)
    (axis : Fin 3) (active : targetAxis q axis) :
    q.targetOrigin axis + q.targetSize axis ≤ q.targetExtent axis := by
  exact (valid.targetRegionBounded axis active).2.2.2

theorem valid_source_target_extent_equal {q : TargetQuery} (valid : QueryValid q)
    (inSource : q.target ∈ q.sourceMask) :
    q.sourceExtent q.target = q.targetExtent := by
  exact valid.sameModalityExtent inSource

theorem valid_descriptor_reserved_zero {q : TargetQuery} (valid : QueryValid q) :
    q.reserved = 0 := by
  exact valid.reservedZero

theorem valid_source_ref_unused_axes_zero {q : TargetQuery} {ref : TokenRef}
    (valid : sourceRefValid q ref) :
    (∀ axis, ¬ rankAxes ref.modality axis → ref.coordinate axis = 0) := by
  exact valid.2.2.1

theorem valid_source_ref_reserved_zero {q : TargetQuery} {ref : TokenRef}
    (valid : sourceRefValid q ref) : ∀ axis, ref.reserved axis = 0 := by
  exact valid.2.2.2

theorem valid_target_ref_unused_axes_zero {q : TargetQuery} {ref : TokenRef}
    (valid : targetRefValid q ref) :
    (∀ axis, ¬ targetAxis q axis → ref.coordinate axis = 0) := by
  exact valid.2.1

theorem valid_target_ref_reserved_zero {q : TargetQuery} {ref : TokenRef}
    (valid : targetRefValid q ref) : ∀ axis, ref.reserved axis = 0 := by
  exact valid.2.2

theorem valid_pair_source_mask_matches_refs
    {q : TargetQuery} {contextRefs targetRefs : List TokenRef}
    (pair : PairValid q contextRefs targetRefs) :
    observedSourceMask contextRefs = q.sourceMask := by
  exact pair.sourceMaskExact

theorem valid_pair_counts_and_reference_cap
    {q : TargetQuery} {contextRefs targetRefs : List TokenRef}
    (pair : PairValid q contextRefs targetRefs) :
    0 < contextRefs.length ∧ 0 < targetRefs.length ∧
      contextRefs.length + targetRefs.length ≤ 32768 := by
  exact ⟨pair.contextCountPositive, pair.targetCountPositive,
    pair.totalReferenceCountBounded⟩

theorem valid_pair_targets_lie_in_query_region
    {q : TargetQuery} {contextRefs targetRefs : List TokenRef}
    (pair : PairValid q contextRefs targetRefs) :
    ∀ ref, ref ∈ targetRefs → targetRegionContains q ref := by
  intro ref inTargets
  exact (pair.targetRefsInRegion ref inTargets).1

theorem valid_pair_reference_list_is_unique
    {q : TargetQuery} {contextRefs targetRefs : List TokenRef}
    (pair : PairValid q contextRefs targetRefs) :
    (contextRefs ++ targetRefs).Nodup := by
  exact pair.refsUnique

theorem valid_pair_coordinates_are_disjoint
    {q : TargetQuery} {contextRefs targetRefs : List TokenRef}
    (pair : PairValid q contextRefs targetRefs) :
    ∀ c, c ∈ contextRefs → ∀ t, t ∈ targetRefs →
      c.modality = t.modality → c.coordinate = t.coordinate → False := by
  intro c hc t ht hmod hcoord
  have targetRegion := (pair.targetRefsInRegion t ht).1
  have sameSite : targetRegionContains q c := by
    refine ⟨hmod.trans targetRegion.1, ?_⟩
    intro axis active
    have bounds := targetRegion.2 axis active
    have coordEq : c.coordinate axis = t.coordinate axis := congrFun hcoord axis
    rw [coordEq]
    exact bounds
  exact pair.contextOutsideTargetRegion c hc sameSite

theorem valid_pair_horizon_matches_visible_boundary
    {q : TargetQuery} {contextRefs targetRefs : List TokenRef}
    (pair : PairValid q contextRefs targetRefs) :
    horizonConsistent q contextRefs := by
  exact pair.horizonExact

def fourValueMap (x : ℝ) : Fin 4 → ℝ
  | ⟨0, _⟩ => x
  | ⟨1, _⟩ => Real.sin (Real.pi * x)
  | ⟨2, _⟩ => Real.cos (Real.pi * x)
  | ⟨3, _⟩ => Real.sin (Real.pi * x / 2)

theorem four_value_map_layout (x : ℝ) :
    fourValueMap x ⟨0, by decide⟩ = x ∧
    fourValueMap x ⟨1, by decide⟩ = Real.sin (Real.pi * x) ∧
    fourValueMap x ⟨2, by decide⟩ = Real.cos (Real.pi * x) ∧
    fourValueMap x ⟨3, by decide⟩ = Real.sin (Real.pi * x / 2) := by
  exact ⟨rfl, rfl, rfl, rfl⟩

def maxUInt32 : ℝ := 4294967295

def normalizedExtent (extent : Nat) : ℝ :=
  Real.log (1 + (extent : ℝ)) / Real.log (1 + maxUInt32)

def geometryScalar (q : TargetQuery) (axis scalar : Fin 3) : ℝ :=
  if axis.val ≥ q.targetRank then -1
  else
    let extent := q.targetExtent axis
    match scalar.val with
    | 0 => normalizedExtent extent
    | 1 => if extent ≤ 1 then 0 else
        (q.targetOrigin axis : ℝ) / ((extent - 1 : Nat) : ℝ)
    | 2 => (q.targetSize axis : ℝ) / (extent : ℝ)
    | _ => 0

def geometryFeatureBlock (q : TargetQuery) (axis scalar : Fin 3) : Fin 4 → ℝ :=
  fourValueMap (geometryScalar q axis scalar)

def normalizedHorizon (q : TargetQuery) : ℝ := normalizedExtent q.horizon

def horizonFeatureBlock (q : TargetQuery) : Fin 4 → ℝ :=
  fourValueMap (normalizedHorizon q)

def targetModalityFeature (q : TargetQuery) (m : Modality) : ℝ :=
  if modalityCode m = modalityCode q.target then 1 else 0

def sourceModalityFeature (q : TargetQuery) (m : Modality) : ℝ :=
  if m ∈ q.sourceMask then 1 else 0

def rankFeature (q : TargetQuery) (rank : Fin 3) : ℝ :=
  if q.targetRank = rank.val + 1 then 1 else 0

def horizonUnitFeature (q : TargetQuery) (unit : HorizonUnit) : ℝ :=
  if horizonUnitCode q.horizonUnit = horizonUnitCode unit then 1 else 0

def actionKindFeature (q : TargetQuery) (kind : ActionKind) : ℝ :=
  if actionKindCode q.action.kind = actionKindCode kind then 1 else 0

def continuousActionFeature (q : TargetQuery) (i : Fin 4) : ℝ :=
  if q.action.kind = .continuousVector ∧ i.val < q.action.count then q.action.values i
  else 0

def actionCountFeature (q : TargetQuery) : ℝ := (q.action.count : ℝ) / 4

def featureAtNat (q : TargetQuery) (i : Nat) : ℝ :=
  if i < 4 then
    if i = modalityCode q.target then 1 else 0
  else if i < 8 then
    if modalityAt (i - 4) ∈ q.sourceMask then 1 else 0
  else if i < 11 then
    if q.targetRank = i - 7 then 1 else 0
  else if i < 16 then
    if horizonUnitCode q.horizonUnit = i - 11 then 1 else 0
  else if i < 18 then
    if actionKindCode q.action.kind = i - 16 then 1 else 0
  else if i < 54 then
    let offset := i - 18
    let axis : Fin 3 := ⟨(offset / 12) % 3, Nat.mod_lt _ (by decide)⟩
    let scalar : Fin 3 := ⟨((offset % 12) / 4) % 3, Nat.mod_lt _ (by decide)⟩
    let component : Fin 4 := ⟨(offset % 4) % 4, Nat.mod_lt _ (by decide)⟩
    geometryFeatureBlock q axis scalar component
  else if i < 58 then
    let component : Fin 4 := ⟨(i - 54) % 4, Nat.mod_lt _ (by decide)⟩
    horizonFeatureBlock q component
  else if i < 62 then
    let actionIndex : Fin 4 := ⟨(i - 58) % 4, Nat.mod_lt _ (by decide)⟩
    continuousActionFeature q actionIndex
  else if i = 62 then actionCountFeature q
  else if i = 63 then 1
  else 0

def queryFeatures (q : TargetQuery) : QueryFeatures :=
  fun index => featureAtNat q index.val

def geometryIndex (axis scalar : Fin 3) (component : Fin 4) : Fin 64 :=
  ⟨18 + axis.val * 12 + scalar.val * 4 + component.val, by omega⟩

theorem geometry_encoder_uses_four_value_map
    (q : TargetQuery) (axis scalar : Fin 3) (component : Fin 4) :
    queryFeatures q (geometryIndex axis scalar component) =
      fourValueMap (geometryScalar q axis scalar) component := by
  have hIndexGe18 :
      18 ≤ 18 + axis.val * 12 + scalar.val * 4 + component.val := by omega
  have hIndexLt54 :
      18 + axis.val * 12 + scalar.val * 4 + component.val < 54 := by omega
  have hnot4 : ¬ (18 + axis.val * 12 + scalar.val * 4 + component.val < 4) := by omega
  have hnot8 : ¬ (18 + axis.val * 12 + scalar.val * 4 + component.val < 8) := by omega
  have hnot11 : ¬ (18 + axis.val * 12 + scalar.val * 4 + component.val < 11) := by omega
  have hnot16 : ¬ (18 + axis.val * 12 + scalar.val * 4 + component.val < 16) := by omega
  have hnot18 : ¬ (18 + axis.val * 12 + scalar.val * 4 + component.val < 18) := by omega
  have hoff : (18 + axis.val * 12 + scalar.val * 4 + component.val) - 18 =
      axis.val * 12 + scalar.val * 4 + component.val := by omega
  have hAxis :
      ((axis.val * 12 + scalar.val * 4 + component.val) / 12) % 3 = axis.val := by
    omega
  have hScalar :
      (((axis.val * 12 + scalar.val * 4 + component.val) % 12) / 4) % 3 = scalar.val := by
    omega
  have hComponent :
      ((axis.val * 12 + scalar.val * 4 + component.val) % 4) % 4 = component.val := by
    omega
  simp [queryFeatures, featureAtNat, geometryIndex, geometryFeatureBlock,
    hIndexLt54, hnot4, hnot8, hnot11, hnot16, hnot18,
    hoff, hAxis, hScalar, hComponent]

theorem target_modality_category_layout (q : TargetQuery) (m : Modality) :
    queryFeatures q ⟨modalityCode m, by cases m <;> decide⟩ = targetModalityFeature q m := by
  cases m <;> cases q.target <;> simp [queryFeatures, featureAtNat,
    modalityCode, targetModalityFeature]

theorem source_modality_category_layout (q : TargetQuery) (m : Modality) :
    queryFeatures q ⟨4 + modalityCode m, by cases m <;> decide⟩ =
      sourceModalityFeature q m := by
  cases m <;> simp [queryFeatures, featureAtNat, modalityCode, modalityAt,
    sourceModalityFeature]

theorem rank_category_layout (q : TargetQuery) (rank : Fin 3) :
    queryFeatures q ⟨8 + rank.val, by omega⟩ = rankFeature q rank := by
  fin_cases rank <;> simp [queryFeatures, featureAtNat, rankFeature]

theorem horizon_unit_category_layout (q : TargetQuery) (unit : HorizonUnit) :
    queryFeatures q ⟨11 + horizonUnitCode unit, by cases unit <;> decide⟩ =
      horizonUnitFeature q unit := by
  cases unit <;> rfl

theorem action_kind_categories_are_schema_v1 (q : TargetQuery) :
    queryFeatures q ⟨16, by decide⟩ = actionKindFeature q .none ∧
    queryFeatures q ⟨17, by decide⟩ = actionKindFeature q .continuousVector := by
  constructor <;> rfl

theorem horizon_encoder_uses_four_value_map (q : TargetQuery) (component : Fin 4) :
    queryFeatures q ⟨54 + component.val, by omega⟩ =
      fourValueMap (normalizedHorizon q) component := by
  fin_cases component <;> simp [queryFeatures, featureAtNat, horizonFeatureBlock,
    normalizedHorizon, fourValueMap]

theorem action_values_and_count_layout (q : TargetQuery) (i : Fin 4) :
    queryFeatures q ⟨58 + i.val, by omega⟩ = continuousActionFeature q i ∧
    queryFeatures q ⟨62, by decide⟩ = actionCountFeature q := by
  fin_cases i <;> simp [queryFeatures, featureAtNat, continuousActionFeature,
    actionCountFeature]

theorem bias_feature_is_one (q : TargetQuery) :
    queryFeatures q ⟨63, by decide⟩ = 1 := by
  rfl

def encodedQuery (q : TargetQuery) (_payload : TargetPayload) : QueryFeatures :=
  queryFeatures q

theorem query_encoder_target_payload_noninterference
    (q : TargetQuery) (payloadA payloadB : TargetPayload) :
    encodedQuery q payloadA = encodedQuery q payloadB := by
  rfl

end

end AMA10.JepaQueryV1Spec
