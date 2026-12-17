CC      = gcc
CFLAGS  = -O3 -std=c11 -Wall -Wextra -Wno-unused-parameter -Iinclude
LDFLAGS = -lm -lpsapi

CORE_SRCS = \
	memory/ama10_opencl.c \
	memory/ama10_ocl_upload.c \
	kernels/ama10_ocl_kernels.c \
	runtime/ama10_runtime.c \
	runtime/ama10_typed_sft.c \
	runtime/ama10_tool_runtime.c \
	runtime/ama10_bdh.c \
	runtime/ama10_synaptic_graph.c \
	runtime/ama10_laahe.c \
	model/ama10_jepa_core.c \
	model/ama10_jepa_query.c \
	model/ama10_jepa_v224_pairs.c \
	model/ama10_core_vision_pairs.c \
	model/ama10_core_candidate.c \
	model/ama10_core_multitask_data.c \
	model/ama10_core_train_stream_data.c \
	model/ama10_core_predictive_trace.c \
	model/ama10_core_dynamic_decoder.c \
	model/ama10_core_dynamic_jepa.c \
	model/ama10_core_dynamic_generation.c \
	model/ama10_core_dynamic_text_stream.c \
	model/ama10_core_dynamic_text_stream_train.c \
	model/ama10_core_hier_memory.c \
	model/ama10_core_dynamic_params.c \
	model/ama10_core_dynamic_text_step.c \
	model/ama10_core_sample_encoder.c \
	model/ama10_jepa_objective.c \
	model/ama10_jepa_qcps.c \
	model/ama10_jepa_v224_checkpoint.c \
	model/ama10_jepa_v224_eval.c \
	model/ama10_jepa_v224_train.c \
	model/ama10_sha256.c \
	model/ama10_core.c \
	model/ama10_core_loader.c \
	model/ama10_core_layer.c \
	model/ama10_core_model.c \
	model/ama10_core_objective.c \
	model/ama10_core_jepa_head.c \
	model/ama10_core_predictor.c \
	model/ama10_core_residual_vjp.c \
	model/ama10_core_synaptic_vjp.c \
	model/ama10_core_input_projection_vjp.c \
	model/ama10_core_joint_optimizer.c \
	model/ama10_core_dynamic_cells.c \
	model/ama10_core_generation.c \
	model/ama10_core_token_objective.c \
	model/ama10_core_ctc_objective.c \
	model/ama10_core_istft.c \
	model/ama10_core_event_adapter.c \
	model/ama10_core_modality_heads.c \
	model/ama10_core_sequence_bptt.c \
	model/ama10_core_stream_bptt.c \
	model/ama10_core_multitask_trainer.c \
	model/ama10_core_multitask_step.c \
	model/ama10_core_branch_optimizer.c \
	model/ama10_core_event_bptt.c \
	model/ama10_core_vision_eval.c \
	model/ama10_core_vision_train.c \
	model/ama10_core_c2ev_eval.c \
	model/ama10_unified.c \
	model/ama10_multimodal.c

all: build/libama10.dll build/ama10_engine.exe

build/libama10.dll: $(CORE_SRCS)
	$(CC) $(CFLAGS) -shared $(CORE_SRCS) -o $@ $(LDFLAGS)

build/ama10_engine.exe: $(CORE_SRCS) train/ama10_main.c
	$(CC) $(CFLAGS) $(CORE_SRCS) train/ama10_main.c -o $@ $(LDFLAGS)

clean:
	rm -f build/libama10.dll build/ama10_engine.exe
