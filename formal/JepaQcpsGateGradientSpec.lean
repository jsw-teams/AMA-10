module

import AMA10Formal
import JepaQcpsSpec
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.SpecialFunctions.Sigmoid

open scoped BigOperators
open AMA10.JepaQcpsSpec

/-!
Coordinate derivative specification for the Q64 query-conditioned synaptic
edge gate. The derivatives cover the query and all three learned coefficient
families used by the C/OpenCL gate equation.
-/

namespace AMA10.JepaQcpsGateGradientSpec

noncomputable section

abbrev Features := Fin 64 → ℝ

def weightedGateLogit (base : ℝ) (query coeff : Features) : ℝ :=
  base + ∑ j : Fin 64, query j * coeff j

def weightedGate (base : ℝ) (query coeff : Features) : ℝ :=
  Real.sigmoid (weightedGateLogit base query coeff)

def edgeFeatures (u v w : Features) (fast slow : ℝ) : Features :=
  fun j => u j + v j * fast + w j * slow

def qcpsEdgeGate (base : ℝ) (query u v w : Features) (fast slow : ℝ) : ℝ :=
  weightedGate base query (edgeFeatures u v w fast slow)

theorem weighted_gate_query_hasDerivAt
    (base : ℝ) (query coeff : Features) (channel : Fin 64) :
    HasDerivAt
      (fun x => weightedGate base (Function.update query channel x) coeff)
      (weightedGate base query coeff * (1 - weightedGate base query coeff) *
        coeff channel)
      (query channel) := by
  classical
  have hterms : ∀ j ∈ Finset.univ,
      HasDerivAt
        (fun x : ℝ => Function.update query channel x j * coeff j)
        (if j = channel then coeff j else 0) (query channel) := by
    intro j _
    by_cases h : j = channel
    · subst j
      simpa [Function.update] using
        (hasDerivAt_id' (query channel)).mul_const (coeff channel)
    · have hc : HasDerivAt (fun _ : ℝ => query j * coeff j) 0 (query channel) :=
        hasDerivAt_const (query channel) (query j * coeff j)
      simpa [Function.update, h] using hc
  have hsum := HasDerivAt.fun_sum (u := Finset.univ) hterms
  have hsum' : HasDerivAt
      (fun x : ℝ => ∑ j : Fin 64, Function.update query channel x j * coeff j)
      (coeff channel) (query channel) := by
    simpa using hsum
  have hlogit := hsum'.const_add base
  have hgate := (Real.hasDerivAt_sigmoid _).comp (query channel) hlogit
  simpa [weightedGate, weightedGateLogit, Function.comp_def,
    mul_assoc, mul_left_comm, mul_comm] using hgate

theorem weighted_gate_coeff_affine_hasDerivAt
    (base : ℝ) (query coeff : Features) (channel : Fin 64)
    (offset scale x : ℝ) :
    HasDerivAt
      (fun t => weightedGate base query
        (Function.update coeff channel (offset + scale * t)))
      (weightedGate base query
        (Function.update coeff channel (offset + scale * x)) *
        (1 - weightedGate base query
          (Function.update coeff channel (offset + scale * x))) *
        (query channel * scale)) x := by
  classical
  have hlinear : HasDerivAt (fun t : ℝ => offset + scale * t) scale x := by
    simpa [mul_comm] using (hasDerivAt_id' x).const_mul scale |>.const_add offset
  have hterms : ∀ j ∈ Finset.univ,
      HasDerivAt
        (fun t : ℝ => query j * Function.update coeff channel
          (offset + scale * t) j)
        (if j = channel then query j * scale else 0) x := by
    intro j _
    by_cases h : j = channel
    · subst j
      simpa [Function.update] using hlinear.const_mul (query channel)
    · have hc : HasDerivAt (fun _ : ℝ => query j * coeff j) 0 x :=
        hasDerivAt_const x (query j * coeff j)
      simpa [Function.update, h] using hc
  have hsum := HasDerivAt.fun_sum (u := Finset.univ) hterms
  have hsum' : HasDerivAt
      (fun t : ℝ => ∑ j : Fin 64,
        query j * Function.update coeff channel (offset + scale * t) j)
      (query channel * scale) x := by
    simpa [mul_comm, mul_left_comm, mul_assoc] using hsum
  have hlogit := hsum'.const_add base
  have hgate := (Real.hasDerivAt_sigmoid _).comp x hlogit
  simpa [weightedGate, weightedGateLogit, Function.comp_def,
    mul_assoc, mul_left_comm, mul_comm] using hgate

theorem qcps_edge_gate_query_hasDerivAt
    (base : ℝ) (query u v w : Features) (fast slow : ℝ)
    (channel : Fin 64) :
    HasDerivAt
      (fun x => qcpsEdgeGate base (Function.update query channel x) u v w fast slow)
      (qcpsEdgeGate base query u v w fast slow *
        (1 - qcpsEdgeGate base query u v w fast slow) *
        (u channel + v channel * fast + w channel * slow))
      (query channel) := by
  simpa [qcpsEdgeGate, edgeFeatures] using
    weighted_gate_query_hasDerivAt base query
      (edgeFeatures u v w fast slow) channel

def edgeUPath (base : ℝ) (query u v w : Features) (fast slow : ℝ)
    (channel : Fin 64) (x : ℝ) : ℝ :=
  weightedGate base query
    (Function.update (edgeFeatures u v w fast slow) channel
      (v channel * fast + w channel * slow + x))

def edgeVPath (base : ℝ) (query u v w : Features) (fast slow : ℝ)
    (channel : Fin 64) (x : ℝ) : ℝ :=
  weightedGate base query
    (Function.update (edgeFeatures u v w fast slow) channel
      (u channel + w channel * slow + fast * x))

def edgeWPath (base : ℝ) (query u v w : Features) (fast slow : ℝ)
    (channel : Fin 64) (x : ℝ) : ℝ :=
  weightedGate base query
    (Function.update (edgeFeatures u v w fast slow) channel
      (u channel + v channel * fast + slow * x))

@[simp] theorem edgeUPath_at_parameter
    (base : ℝ) (query u v w : Features) (fast slow : ℝ)
    (channel : Fin 64) :
    edgeUPath base query u v w fast slow channel (u channel) =
      qcpsEdgeGate base query u v w fast slow := by
  have hvalue : v channel * fast + w channel * slow + u channel =
      edgeFeatures u v w fast slow channel := by
    unfold edgeFeatures
    ring
  have hupdate : Function.update (edgeFeatures u v w fast slow) channel
      (v channel * fast + w channel * slow + u channel) =
        edgeFeatures u v w fast slow := by
    rw [hvalue]
    exact Function.update_eq_self channel _
  simp [edgeUPath, qcpsEdgeGate, hupdate]

@[simp] theorem edgeVPath_at_parameter
    (base : ℝ) (query u v w : Features) (fast slow : ℝ)
    (channel : Fin 64) :
    edgeVPath base query u v w fast slow channel (v channel) =
      qcpsEdgeGate base query u v w fast slow := by
  have hvalue : u channel + w channel * slow + fast * v channel =
      edgeFeatures u v w fast slow channel := by
    unfold edgeFeatures
    ring
  have hupdate : Function.update (edgeFeatures u v w fast slow) channel
      (u channel + w channel * slow + fast * v channel) =
        edgeFeatures u v w fast slow := by
    rw [hvalue]
    exact Function.update_eq_self channel _
  simp [edgeVPath, qcpsEdgeGate, hupdate]

@[simp] theorem edgeWPath_at_parameter
    (base : ℝ) (query u v w : Features) (fast slow : ℝ)
    (channel : Fin 64) :
    edgeWPath base query u v w fast slow channel (w channel) =
      qcpsEdgeGate base query u v w fast slow := by
  have hvalue : u channel + v channel * fast + slow * w channel =
      edgeFeatures u v w fast slow channel := by
    unfold edgeFeatures
    ring
  have hupdate : Function.update (edgeFeatures u v w fast slow) channel
      (u channel + v channel * fast + slow * w channel) =
        edgeFeatures u v w fast slow := by
    rw [hvalue]
    exact Function.update_eq_self channel _
  simp [edgeWPath, qcpsEdgeGate, hupdate]

theorem qcps_edge_gate_u_hasDerivAt
    (base : ℝ) (query u v w : Features) (fast slow : ℝ)
    (channel : Fin 64) :
    HasDerivAt (fun x => edgeUPath base query u v w fast slow channel x)
      (qcpsEdgeGate base query u v w fast slow *
        (1 - qcpsEdgeGate base query u v w fast slow) *
        query channel)
      (u channel) := by
  have h := weighted_gate_coeff_affine_hasDerivAt base query
    (edgeFeatures u v w fast slow) channel
    (v channel * fast + w channel * slow) 1 (u channel)
  have hpath : HasDerivAt (fun x => edgeUPath base query u v w fast slow channel x)
      (edgeUPath base query u v w fast slow channel (u channel) *
        (1 - edgeUPath base query u v w fast slow channel (u channel)) *
        (query channel * 1)) (u channel) := by
    simpa [edgeUPath] using h
  rw [edgeUPath_at_parameter] at hpath
  simpa using hpath

theorem qcps_edge_gate_v_hasDerivAt
    (base : ℝ) (query u v w : Features) (fast slow : ℝ)
    (channel : Fin 64) :
    HasDerivAt (fun x => edgeVPath base query u v w fast slow channel x)
      (qcpsEdgeGate base query u v w fast slow *
        (1 - qcpsEdgeGate base query u v w fast slow) *
        (query channel * fast))
      (v channel) := by
  have h := weighted_gate_coeff_affine_hasDerivAt base query
    (edgeFeatures u v w fast slow) channel
    (u channel + w channel * slow) fast (v channel)
  have hpath : HasDerivAt (fun x => edgeVPath base query u v w fast slow channel x)
      (edgeVPath base query u v w fast slow channel (v channel) *
        (1 - edgeVPath base query u v w fast slow channel (v channel)) *
        (query channel * fast)) (v channel) := by
    simpa [edgeVPath] using h
  rw [edgeVPath_at_parameter] at hpath
  exact hpath

theorem qcps_edge_gate_w_hasDerivAt
    (base : ℝ) (query u v w : Features) (fast slow : ℝ)
    (channel : Fin 64) :
    HasDerivAt (fun x => edgeWPath base query u v w fast slow channel x)
      (qcpsEdgeGate base query u v w fast slow *
        (1 - qcpsEdgeGate base query u v w fast slow) *
        (query channel * slow))
      (w channel) := by
  have h := weighted_gate_coeff_affine_hasDerivAt base query
    (edgeFeatures u v w fast slow) channel
    (u channel + v channel * fast) slow (w channel)
  have hpath : HasDerivAt (fun x => edgeWPath base query u v w fast slow channel x)
      (edgeWPath base query u v w fast slow channel (w channel) *
        (1 - edgeWPath base query u v w fast slow channel (w channel)) *
        (query channel * slow)) (w channel) := by
    simpa [edgeWPath] using h
  rw [edgeWPath_at_parameter] at hpath
  exact hpath

end

end AMA10.JepaQcpsGateGradientSpec
