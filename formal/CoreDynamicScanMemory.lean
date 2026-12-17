import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.Prod
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Lean.Elab.Tactic.Omega

/-!
Finite Lean4 specification for ordered dynamic event segmentation, predictive
scan adjoints, rate objectives, and fixed-slot multi-scale memory.
-/
namespace CoreDynamicScanMemory

structure EventInterval where
  first : Nat
  after : Nat
  deriving DecidableEq, Repr

def EventInterval.contains (interval : EventInterval) (index : Nat) : Prop :=
  interval.first ≤ index ∧ index < interval.after

/- `CoversFrom total cursor segments` states that intervals begin at `cursor`,
   are nonempty, meet at their half-open boundaries, and finish at `total`. -/
inductive CoversFrom (total : Nat) : Nat → List EventInterval → Prop
  | empty {cursor : Nat} (done : cursor = total) : CoversFrom total cursor []
  | cons {cursor : Nat} {interval : EventInterval}
      {rest : List EventInterval}
      (begins_here : interval.first = cursor)
      (nonempty : cursor < interval.after)
      (tail_covers : CoversFrom total interval.after rest) :
      CoversFrom total cursor (interval :: rest)

def EventCover (total : Nat) (segments : List EventInterval) : Prop :=
  CoversFrom total 0 segments

theorem covers_every_index
    {total cursor : Nat} {segments : List EventInterval}
    (cover : CoversFrom total cursor segments) :
    ∀ index, cursor ≤ index → index < total →
      ∃ segment, segment ∈ segments ∧ segment.contains index := by
  induction cover with
  | empty done =>
    intro index hcursor htotal
    omega
  | @cons cursor interval rest begins nonempty tail ih =>
    intro index hcursor htotal
    by_cases hbefore : index < interval.after
    · exact ⟨interval, by simp, by
        constructor
        · rw [begins]
          exact hcursor
        · exact hbefore⟩
    · have hnext : interval.after ≤ index := Nat.le_of_not_gt hbefore
      rcases ih index hnext htotal with ⟨segment, hsegment, hcontains⟩
      exact ⟨segment, by simp [hsegment], hcontains⟩

theorem cover_intervals_start_after_cursor
    {total cursor : Nat} {segments : List EventInterval}
    (cover : CoversFrom total cursor segments) :
    ∀ segment, segment ∈ segments → cursor ≤ segment.first := by
  induction cover with
  | empty done =>
    intro segment hmem
    simp at hmem
  | @cons cursor interval rest begins nonempty tail ih =>
    intro segment hmem
    simp only [List.mem_cons] at hmem
    rcases hmem with heq | htail
    · subst segment
      omega
    · have hstart := ih segment htail
      omega

theorem covers_from_index_has_unique_segment
    {total cursor : Nat} {segments : List EventInterval}
    (cover : CoversFrom total cursor segments)
    {left right : EventInterval} {index : Nat}
    (hleft : left ∈ segments)
    (hright : right ∈ segments)
    (hleftContains : left.contains index)
    (hrightContains : right.contains index) : left = right := by
  induction cover generalizing left right index with
  | empty done =>
    simp at hleft
  | @cons cursor interval rest begins nonempty tail ih =>
    simp only [List.mem_cons] at hleft hright
    rcases hleft with hleft | hleft
    · subst left
      rcases hright with hright | hright
      · subst right
        rfl
      · have hStart := cover_intervals_start_after_cursor tail right hright
        rcases hleftContains with ⟨_, hLeftEnd⟩
        rcases hrightContains with ⟨hRightStart, _⟩
        omega
    · rcases hright with hright | hright
      · subst right
        have hStart := cover_intervals_start_after_cursor tail left hleft
        rcases hleftContains with ⟨hLeftStart, _⟩
        rcases hrightContains with ⟨_, hRightEnd⟩
        omega
      · exact ih hleft hright hleftContains hrightContains

theorem cover_index_has_unique_segment
    {total : Nat} {segments : List EventInterval}
    (cover : EventCover total segments)
    {left right : EventInterval} {index : Nat}
    (hleft : left ∈ segments)
    (hright : right ∈ segments)
    (hleftContains : left.contains index)
    (hrightContains : right.contains index) : left = right := by
  exact covers_from_index_has_unique_segment cover hleft hright
    hleftContains hrightContains

/- The event payload attached to an interval has exactly its interval length.
   `ValidSegmentation` also requires concatenation to reproduce the source event
   stream, so scan equivalence concerns the same ordered events. -/
structure EventSegment (Event : Type) where
  interval : EventInterval
  payload : List Event
  payload_length : payload.length = interval.after - interval.first

def ValidSegmentation {Event : Type} (events : List Event)
    (segments : List (EventSegment Event)) : Prop :=
  EventCover events.length (segments.map EventSegment.interval) ∧
    (segments.map EventSegment.payload).flatten = events

def scanFrom {Event State : Type} (advance : State → Event → State)
    (initial : State) (events : List Event) : State :=
  events.foldl advance initial

theorem scanFrom_append {Event State : Type}
    (advance : State → Event → State) (initial : State)
    (left right : List Event) :
    scanFrom advance initial (left ++ right) =
      scanFrom advance (scanFrom advance initial left) right := by
  simp [scanFrom, List.foldl_append]

def scanSegments {Event State : Type}
    (advance : State → Event → State) : State → List (List Event) → State
  | state, [] => state
  | state, segment :: rest =>
      scanSegments advance (scanFrom advance state segment) rest

theorem ordered_scan_composes_across_segments {Event State : Type}
    (advance : State → Event → State) (initial : State)
    (segments : List (List Event)) :
    scanSegments advance initial segments =
      scanFrom advance initial segments.flatten := by
  induction segments generalizing initial with
  | nil => rfl
  | cons segment rest ih =>
    change scanSegments advance (scanFrom advance initial segment) rest =
      scanFrom advance initial (segment ++ rest.flatten)
    rw [scanFrom_append]
    exact ih (scanFrom advance initial segment)

theorem segmentation_scan_equals_whole_stream
    {Event State : Type} (advance : State → Event → State)
    (initial : State) (events : List Event)
    (segments : List (EventSegment Event))
    (valid : ValidSegmentation events segments) :
    scanSegments advance initial (segments.map EventSegment.payload) =
      scanFrom advance initial events := by
  rw [ordered_scan_composes_across_segments]
  exact congrArg (scanFrom advance initial) valid.2

/- A dynamic vocabulary is represented here as a learned boundary predicate over
   the reversible event stream. The predicate may choose any span lengths; the
   resulting cell payloads still concatenate to exactly the original events. -/
def learnedCellsFrom {Event : Type} (boundaryAfter : Nat → Bool) :
    List Event → Nat → List (List Event)
  | [], _ => []
  | event :: rest, position =>
      if boundaryAfter position then
        [event] :: learnedCellsFrom boundaryAfter rest (position + 1)
      else
        match learnedCellsFrom boundaryAfter rest (position + 1) with
        | [] => [[event]]
        | cell :: cells => (event :: cell) :: cells

theorem dynamic_cells_are_lossless {Event : Type}
    (boundaryAfter : Nat → Bool) (events : List Event) (offset : Nat) :
    (learnedCellsFrom boundaryAfter events offset).flatten = events := by
  induction events generalizing offset with
  | nil => rfl
  | cons event rest ih =>
      simp only [learnedCellsFrom]
      split
      · simp [ih]
      · cases htail : learnedCellsFrom boundaryAfter rest (offset + 1) with
        | nil =>
            have hrest := ih (offset + 1)
            rw [htail] at hrest
            simp at hrest
            rw [hrest]
            rfl
        | cons cell cells =>
            simpa [htail] using ih (offset + 1)

/- The local linearized synaptic update is `y = α ⊙ r + u`. This identity is
   the exact real dot-product transpose relation for its residual-state path. -/
def hadamard {width : Nat} (left right : Fin width → ℝ) : Fin width → ℝ :=
  fun i => left i * right i

def synapticStep {width : Nat} (alpha residual input : Fin width → ℝ) :
    Fin width → ℝ :=
  fun i => alpha i * residual i + input i

def residualCotangent {width : Nat} (alpha cotangent : Fin width → ℝ) :
    Fin width → ℝ :=
  hadamard alpha cotangent

def dot {width : Nat} (left right : Fin width → ℝ) : ℝ :=
  ∑ i : Fin width, left i * right i

theorem synaptic_step_adjoint_dot_identity {width : Nat}
    (alpha residual input cotangent : Fin width → ℝ) :
    dot cotangent (synapticStep alpha residual input) =
      dot (residualCotangent alpha cotangent) residual + dot cotangent input := by
  unfold dot synapticStep residualCotangent hadamard
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i hi
  ring

/- Each slot has a fixed scale label and a fixed-width payload.  The recurrent
   state is fixed width too, so advancing over more events changes values but
   cannot add storage coordinates. -/
structure MultiScaleMemory (α : Type) (scaleCount slotCount slotWidth stateWidth : Nat) where
  slotScale : Fin slotCount → Fin scaleCount
  slots : Fin slotCount → Fin slotWidth → α
  recurrent : Fin stateWidth → α

def memoryWords (_scaleCount slotCount slotWidth stateWidth : Nat) : Nat :=
  slotCount * (slotWidth + 1) + stateWidth

theorem fixed_slot_address_count (slotCount slotWidth : Nat) :
    Fintype.card (Fin slotCount × Fin slotWidth) = slotCount * slotWidth := by
  simp

theorem fixed_memory_word_bound
    {α : Type} {scaleCount slotCount slotWidth stateWidth : Nat}
    (_memory : MultiScaleMemory α scaleCount slotCount slotWidth stateWidth) :
    Fintype.card (Fin slotCount × Fin slotWidth) + slotCount + stateWidth ≤
      memoryWords scaleCount slotCount slotWidth stateWidth := by
  simp [memoryWords, Nat.mul_add]

def replaceSlot {α : Type} {scaleCount slotCount slotWidth stateWidth : Nat}
    (memory : MultiScaleMemory α scaleCount slotCount slotWidth stateWidth)
    (slot : Fin slotCount) (scale : Fin scaleCount)
    (values : Fin slotWidth → α)
    (newRecurrent : Fin stateWidth → α) :
    MultiScaleMemory α scaleCount slotCount slotWidth stateWidth :=
  { slotScale := Function.update memory.slotScale slot scale
    slots := fun s => if s = slot then values else memory.slots s
    recurrent := newRecurrent }

theorem replacement_preserves_fixed_memory_bound
    {α : Type} {scaleCount slotCount slotWidth stateWidth : Nat}
    (memory : MultiScaleMemory α scaleCount slotCount slotWidth stateWidth)
    (slot : Fin slotCount) (scale : Fin scaleCount)
    (values : Fin slotWidth → α) (newRecurrent : Fin stateWidth → α) :
    Fintype.card (Fin slotCount × Fin slotWidth) + slotCount + stateWidth ≤
      memoryWords scaleCount slotCount slotWidth stateWidth := by
  exact fixed_memory_word_bound
    (replaceSlot memory slot scale values newRecurrent)

def memoryScan {Event α : Type} {scaleCount slotCount slotWidth stateWidth : Nat}
    (advance : MultiScaleMemory α scaleCount slotCount slotWidth stateWidth →
      Event → MultiScaleMemory α scaleCount slotCount slotWidth stateWidth)
    (initial : MultiScaleMemory α scaleCount slotCount slotWidth stateWidth)
    (events : List Event) :
    MultiScaleMemory α scaleCount slotCount slotWidth stateWidth :=
  events.foldl advance initial

theorem memory_scan_retains_fixed_capacity
    {Event α : Type} {scaleCount slotCount slotWidth stateWidth : Nat}
    (advance : MultiScaleMemory α scaleCount slotCount slotWidth stateWidth →
      Event → MultiScaleMemory α scaleCount slotCount slotWidth stateWidth)
    (initial : MultiScaleMemory α scaleCount slotCount slotWidth stateWidth)
    (events : List Event) :
    Fintype.card (Fin slotCount × Fin slotWidth) + slotCount + stateWidth ≤
      memoryWords scaleCount slotCount slotWidth stateWidth := by
  exact fixed_memory_word_bound (memoryScan advance initial events)

def fastSummarySlots : Nat := 64
def scalesPerMemory : Nat := 12
def slotsPerScale : Nat := 16
def fixedSummarySlotCount : Nat :=
  fastSummarySlots + scalesPerMemory * slotsPerScale

theorem fixed_summary_slot_count_is_256 : fixedSummarySlotCount = 256 := by
  norm_num [fixedSummarySlotCount, fastSummarySlots, scalesPerMemory,
    slotsPerScale]

/- Capacity assumption: each scale-k summary slot represents at most 2^k
   base supercells; 16 slots are assigned to each of 12 scales (k=0..11).
   One base supercell groups 64 dynamic cells. These are representation
   capacities, not a measured recall or accuracy claim. -/
def summarizedSupercellCapacity : Nat :=
  slotsPerScale * (2 ^ scalesPerMemory - 1)

theorem scale_slots_sum_to_geometric_capacity :
    (Finset.range scalesPerMemory).sum (fun k => slotsPerScale * 2 ^ k) =
      summarizedSupercellCapacity := by
  norm_num [summarizedSupercellCapacity, scalesPerMemory, slotsPerScale,
    Finset.sum_range_succ]

theorem summarized_supercell_capacity_is_65520 :
    summarizedSupercellCapacity = 65520 := by
  norm_num [summarizedSupercellCapacity, scalesPerMemory, slotsPerScale]

def millionCellSupercellDemand : Nat := (1000000 + 63) / 64

theorem million_cells_need_15625_supercells :
    millionCellSupercellDemand = 15625 := by
  norm_num [millionCellSupercellDemand]

theorem million_cells_fit_the_summary_capacity :
    millionCellSupercellDemand ≤ summarizedSupercellCapacity := by
  norm_num [millionCellSupercellDemand, summarizedSupercellCapacity,
    scalesPerMemory, slotsPerScale]

def fixedSummaryStateWords (summaryWidth recurrentStateWidth : Nat) : Nat :=
  fixedSummarySlotCount * (summaryWidth + 1) + recurrentStateWidth

theorem fixed_summary_state_word_bound (summaryWidth recurrentStateWidth : Nat) :
    fixedSummaryStateWords summaryWidth recurrentStateWidth =
      256 * (summaryWidth + 1) + recurrentStateWidth := by
  simp [fixedSummaryStateWords, fixed_summary_slot_count_is_256]

noncomputable section

def meanProbability (cellCount : Nat) (probabilitySum : ℝ) : ℝ :=
  probabilitySum / (cellCount : ℝ)

def targetRate (cellCount : Nat) : ℝ :=
  1 / (cellCount : ℝ)

def softRateLoss (penalty : ℝ) (cellCount : Nat) (probabilitySum : ℝ) : ℝ :=
  penalty *
    (meanProbability cellCount probabilitySum - targetRate cellCount) ^ 2

theorem soft_rate_loss_nonnegative (penalty : ℝ) (cellCount : Nat)
    (probabilitySum : ℝ) (hPenalty : 0 ≤ penalty) :
    0 ≤ softRateLoss penalty cellCount probabilitySum := by
  unfold softRateLoss
  positivity

theorem positive_soft_rate_loss_zero_iff_target
    (penalty : ℝ) (cellCount : Nat) (probabilitySum : ℝ)
    (hPenalty : 0 < penalty) :
    softRateLoss penalty cellCount probabilitySum = 0 ↔
      meanProbability cellCount probabilitySum = targetRate cellCount := by
  unfold softRateLoss
  constructor
  · intro hLoss
    rcases mul_eq_zero.mp hLoss with hPenaltyZero | hSquareZero
    · exact False.elim ((ne_of_gt hPenalty) hPenaltyZero)
    · have hGap :
          meanProbability cellCount probabilitySum - targetRate cellCount = 0 := by
        nlinarith [hSquareZero]
      exact sub_eq_zero.mp hGap
  · intro hRate
    rw [hRate]
    simp

def coordinateSoftRateLoss (penalty : ℝ) (cellCount : Nat)
    (otherProbabilitySum coordinateProbability : ℝ) : ℝ :=
  softRateLoss penalty cellCount (otherProbabilitySum + coordinateProbability)

theorem coordinate_soft_rate_derivative (penalty : ℝ) (cellCount : Nat)
    (otherProbabilitySum coordinateProbability : ℝ) :
    HasDerivAt
      (fun x => coordinateSoftRateLoss penalty cellCount otherProbabilitySum x)
      (2 * penalty *
        (meanProbability cellCount (otherProbabilitySum + coordinateProbability) -
          targetRate cellCount) / (cellCount : ℝ))
      coordinateProbability := by
  let n : ℝ := cellCount
  let gap (x : ℝ) := (otherProbabilitySum + x) / n - 1 / n
  have hsum : HasDerivAt (fun x : ℝ => otherProbabilitySum + x) 1 coordinateProbability :=
    (hasDerivAt_id coordinateProbability).const_add otherProbabilitySum
  have hgap : HasDerivAt gap (1 / n) coordinateProbability := by
    dsimp [gap]
    exact (hsum.div_const n).sub_const (1 / n)
  have hsq := hgap.pow 2
  have hscaled := HasDerivAt.const_mul penalty hsq
  have hfinal : HasDerivAt
      (fun x : ℝ => penalty * gap x ^ 2)
      (penalty * (2 * gap coordinateProbability * (1 / n)))
      coordinateProbability := by
    simpa [mul_comm, mul_left_comm, mul_assoc] using hscaled
  convert hfinal using 1
  all_goals simp [coordinateSoftRateLoss, softRateLoss, meanProbability, targetRate,
    n, gap, div_eq_mul_inv, mul_comm, mul_left_comm]

theorem coordinate_soft_rate_cotangent_positive
    (penalty : ℝ) (cellCount : Nat)
    (otherProbabilitySum coordinateProbability : ℝ)
    (hPenalty : 0 < penalty) (hCellCount : 0 < cellCount)
    (hAboveTarget :
      targetRate cellCount <
        meanProbability cellCount (otherProbabilitySum + coordinateProbability)) :
    0 < 2 * penalty *
      (meanProbability cellCount (otherProbabilitySum + coordinateProbability) -
        targetRate cellCount) / (cellCount : ℝ) := by
  have hCount : (0 : ℝ) < (cellCount : ℝ) := by exact_mod_cast hCellCount
  positivity

theorem segmented_rate_cotangent_aggregation
    (penalty rate reference : ℝ) (cotangents : List ℝ) :
    (cotangents.map (fun localCotangent => penalty * (rate - reference) * localCotangent)).sum =
      penalty * (rate - reference) * cotangents.sum := by
  induction cotangents with
  | nil => simp
  | cons cotangent rest ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [ih]
    ring

theorem soft_rate_segmented_cotangent_aggregation
    (penalty : ℝ) (cellCount : Nat) (probabilitySum : ℝ)
    (cotangents : List ℝ) :
    (cotangents.map (fun localCotangent =>
      (2 * penalty *
        (meanProbability cellCount probabilitySum - targetRate cellCount) /
        (cellCount : ℝ)) * localCotangent)).sum =
      (2 * penalty *
        (meanProbability cellCount probabilitySum - targetRate cellCount) /
        (cellCount : ℝ)) * cotangents.sum := by
  induction cotangents with
  | nil => simp
  | cons cotangent rest ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [ih]
    ring

end
end CoreDynamicScanMemory
