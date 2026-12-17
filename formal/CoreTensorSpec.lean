module

import Mathlib.Tactic.NormNum
import Mathlib.Tactic.IntervalCases

/-!
Arithmetic and payload-layout specification for the from-scratch AMA-10 V5
synaptic predictive model. This file specifies tensor counts and serialization
byte ranges only; it makes no claim about optimization, capability, or runtime
performance.

The order of `globalTensorParameters` and `layerTensorParameters` is the
manifest order. Every parameter is stored as BF16 in the inference checkpoint.
Training master weights and each Adam moment are counted separately as FP32.
-/

namespace AMA10.CoreTensorSpec

def width : Nat := 1024
def nodes : Nat := 1024
def edges : Nat := 8192
def layers : Nat := 16
def ffnWidth : Nat := 3072
def queryWidth : Nat := 32
def vocab : Nat := 320
def architectureSchema : Nat := 5
def maxPositions : Nat := 65536
def positionBasisWidth : Nat := 32
def physicalInputs : Nat := 8
def physicalTargets : Nat := 4
def audioSpectrumWidth : Nat := 771
def positionBasisParameters : Nat := positionBasisWidth * width

def layerTensorParameters : List Nat :=
  [nodes * width, width * nodes,
   width * ffnWidth, ffnWidth * width,
   edges, edges, edges, edges * queryWidth,
   nodes, 2 * nodes]

def globalTensorParameters : List Nat :=
  [vocab * width,
   192 * width,
   80 * width,
   physicalInputs * width,
   positionBasisWidth * width,
   4 * width,
   queryWidth * width,
   width * width,
   width * 192,
   width * 80,
   width * physicalTargets,
   16 * width,
   width * audioSpectrumWidth]

def repeatedLayerParameters : Nat → List Nat
  | 0 => []
  | n + 1 => layerTensorParameters ++ repeatedLayerParameters n

def allTensorParameters : List Nat :=
  globalTensorParameters ++ repeatedLayerParameters layers

def totalParameterCount : Nat := 141675520
def bf16WeightBytes : Nat := 283351040
def fp32MasterBytes : Nat := 566702080
def fp32AdamOneMomentBytes : Nat := 566702080
def fp32AdamTwoMomentsBytes : Nat := 1133404160

theorem architecture_schema_v5 : architectureSchema = 5 := by decide

theorem position_extent : maxPositions = 65536 := by decide

theorem position_basis_width_exact : positionBasisWidth = 32 := by decide

theorem position_basis_parameter_count : positionBasisParameters = 32768 := by
  norm_num [positionBasisParameters, positionBasisWidth, width]

def positionPeriod (band : Nat) : Nat := 2 ^ (band + 1)

theorem position_period_min : positionPeriod 0 = 2 := by
  norm_num [positionPeriod]

theorem position_period_max : positionPeriod 15 = 65536 := by
  norm_num [positionPeriod]

theorem global_tensor_count : globalTensorParameters.length = 13 := by decide

theorem per_layer_tensor_count : layerTensorParameters.length = 10 := by decide

theorem layer_tensor_parameter_sum : layerTensorParameters.sum = 8678400 := by decide

theorem global_tensor_parameter_sum : globalTensorParameters.sum = 2821120 := by decide

theorem repeated_layer_parameter_sum (count : Nat) :
    (repeatedLayerParameters count).sum = count * layerTensorParameters.sum := by
  induction count with
  | zero => simp [repeatedLayerParameters]
  | succ count ih =>
      calc
        (repeatedLayerParameters (count + 1)).sum =
            layerTensorParameters.sum + (repeatedLayerParameters count).sum := by
          simp [repeatedLayerParameters, List.sum_append]
        _ = layerTensorParameters.sum + count * layerTensorParameters.sum := by rw [ih]
        _ = (count + 1) * layerTensorParameters.sum := by
          rw [Nat.add_mul, Nat.one_mul]
          exact Nat.add_comm _ _

theorem repeated_layer_parameter_length (count : Nat) :
    (repeatedLayerParameters count).length = count * 10 := by
  induction count with
  | zero => simp [repeatedLayerParameters]
  | succ count ih =>
      calc
        (repeatedLayerParameters (count + 1)).length =
            10 + (repeatedLayerParameters count).length := by
          simp [repeatedLayerParameters, per_layer_tensor_count]
        _ = 10 + count * 10 := by rw [ih]
        _ = (count + 1) * 10 := by
          rw [Nat.add_mul, Nat.one_mul]
          exact Nat.add_comm _ _

theorem manifest_tensor_count : allTensorParameters.length = 173 := by
  rw [allTensorParameters, List.length_append, repeated_layer_parameter_length,
    global_tensor_count]
  norm_num [layers]

theorem parameter_count_exact : allTensorParameters.sum = totalParameterCount := by
  rw [allTensorParameters, List.sum_append, repeated_layer_parameter_sum]
  norm_num [global_tensor_parameter_sum, layer_tensor_parameter_sum, layers,
    totalParameterCount]

theorem inference_checkpoint_bytes_exact :
    allTensorParameters.sum * 2 = bf16WeightBytes := by
  rw [parameter_count_exact]
  norm_num [totalParameterCount, bf16WeightBytes]

theorem training_master_fp32_bytes_exact :
    allTensorParameters.sum * 4 = fp32MasterBytes := by
  rw [parameter_count_exact]
  norm_num [totalParameterCount, fp32MasterBytes]

theorem one_adam_moment_fp32_bytes_exact :
    allTensorParameters.sum * 4 = fp32AdamOneMomentBytes := by
  rw [parameter_count_exact]
  norm_num [totalParameterCount, fp32AdamOneMomentBytes]

theorem two_adam_moments_fp32_bytes_exact :
    allTensorParameters.sum * 8 = fp32AdamTwoMomentsBytes := by
  rw [parameter_count_exact]
  norm_num [totalParameterCount, fp32AdamTwoMomentsBytes]

structure TensorRange where
  offset : Nat
  bytes : Nat
  deriving DecidableEq, Repr

def placeRanges : Nat → List Nat → List TensorRange
  | _, [] => []
  | offset, bytes :: rest =>
      ⟨offset, bytes⟩ :: placeRanges (offset + bytes) rest

def pairwiseSeparated : List TensorRange → Prop
  | [] => True
  | first :: rest =>
      (∀ later, later ∈ rest → first.offset + first.bytes ≤ later.offset) ∧
        pairwiseSeparated rest

theorem placeRanges_member_starts_at_or_after (base : Nat) :
    ∀ (sizes : List Nat) (range : TensorRange),
      range ∈ placeRanges base sizes → base ≤ range.offset := by
  intro sizes
  induction sizes generalizing base with
  | nil =>
      intro range hmem
      simp [placeRanges] at hmem
  | cons bytes rest ih =>
      intro range hmem
      simp only [placeRanges, List.mem_cons] at hmem
      rcases hmem with hhead | htail
      · cases hhead
        exact Nat.le_refl _
      · have htailBound := ih (base + bytes) range htail
        omega

theorem placed_ranges_do_not_overlap (base : Nat) :
    ∀ sizes : List Nat, pairwiseSeparated (placeRanges base sizes) := by
  intro sizes
  induction sizes generalizing base with
  | nil =>
      simp [placeRanges, pairwiseSeparated]
  | cons bytes rest ih =>
      simp only [placeRanges, pairwiseSeparated]
      constructor
      · intro later hlater
        have hstart := placeRanges_member_starts_at_or_after (base + bytes)
          rest later hlater
        omega
      · exact ih (base + bytes)

theorem manifest_ranges_do_not_overlap (payloadBase : Nat) :
    pairwiseSeparated (placeRanges payloadBase (allTensorParameters.map (· * 2))) := by
  exact placed_ranges_do_not_overlap payloadBase _

theorem placed_range_count (base : Nat) (sizes : List Nat) :
    (placeRanges base sizes).length = sizes.length := by
  induction sizes generalizing base with
  | nil => rfl
  | cons bytes rest ih => simp [placeRanges, ih]

theorem manifest_range_count (payloadBase : Nat) :
    (placeRanges payloadBase (allTensorParameters.map (· * 2))).length = 173 := by
  rw [placed_range_count]
  simp only [List.length_map]
  exact manifest_tensor_count

def placedPayloadBytes (base : Nat) (sizes : List Nat) : Nat :=
  ((placeRanges base sizes).map TensorRange.bytes).sum

theorem placeRanges_preserves_sizes (base : Nat) (sizes : List Nat) :
    (placeRanges base sizes).map TensorRange.bytes = sizes := by
  induction sizes generalizing base with
  | nil => rfl
  | cons bytes rest ih => simp [placeRanges, ih]

theorem sum_map_mul_right (sizes : List Nat) (factor : Nat) :
    (sizes.map (fun size => size * factor)).sum = sizes.sum * factor := by
  induction sizes with
  | nil => simp
  | cons size rest ih =>
      simp [ih, Nat.add_mul]

theorem manifest_payload_size (payloadBase : Nat) :
    placedPayloadBytes payloadBase (allTensorParameters.map (· * 2)) = bf16WeightBytes := by
  unfold placedPayloadBytes
  rw [placeRanges_preserves_sizes, sum_map_mul_right, parameter_count_exact]
  rfl

def checkpointHeaderBytes : Nat := 168
def checkpointEntryBytes : Nat := 48
def checkpointFooterBytes : Nat := 32
def checkpointMetadataBytes : Nat :=
  checkpointHeaderBytes + allTensorParameters.length * checkpointEntryBytes
def checkpointFileBytes : Nat :=
  checkpointMetadataBytes + bf16WeightBytes + checkpointFooterBytes

theorem checkpoint_metadata_bytes_exact : checkpointMetadataBytes = 8472 := by
  unfold checkpointMetadataBytes checkpointHeaderBytes checkpointEntryBytes
  rw [manifest_tensor_count]

theorem checkpoint_file_bytes_exact : checkpointFileBytes = 283359544 := by
  unfold checkpointFileBytes checkpointFooterBytes
  rw [checkpoint_metadata_bytes_exact]
  norm_num [bf16WeightBytes]

end AMA10.CoreTensorSpec
