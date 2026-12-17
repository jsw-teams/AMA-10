import Lake
open Lake DSL

package ama10Formal

require mathlib from git "https://github.com/leanprover-community/mathlib4.git" @ "v4.36.0"

@[default_target]
lean_lib AMA10Formal where
  roots := #[`AMA10Formal, `UploadProtocol, `JepaCore, `JepaTrainingSpec,
    `JepaAntiCollapseSpec, `JepaResumeSpec, `JepaAnchorSpec, `JepaQcpsSpec,
    `JepaQcpsGradientSpec, `JepaExternalObjectiveSpec,
    `JepaAntiCollapseGradSpec, `JepaQueryV1Spec,
    `JepaCollapseGeometrySpec, `JepaTraceBpttSpec,
    `JepaNodeVjpSpec,
    `JepaQcpsGateGradientSpec, `JepaAntiCollapseV2Spec,
    `JepaSynapticGraphCSpec, `TokenProtocolSpec, `CurrentSamplerTokenSpec,
    `JepaJointUpdateSpec, `TypedMessageProtocolSpec, `CoreTensorSpec,
    `CoreGraphSpec, `CorePredictiveObjective, `CoreStableDynamics,
    `CoreResidualVJP, `CoreSynapticDynamicsVJP,
    `CoreRelationalObjective, `CoreInputProjectionVJP,
    `CoreEventReverse, `CoreEventAdapter, `CoreDynamicCells,
    `CoreDynamicArchitecture, `CoreDynamicJepaPairs]
