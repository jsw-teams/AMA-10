/*
 * AMA-10 Pure C11 Native Multimodal Vision, GUI/Embodied Environment,
 * & Real-Time Streaming Speech-In/Speech-Out (16kHz PCM WAV + Barge-In) Header
 * 100% Pure C11 — Zero Python!
 */
#ifndef AMA10_MULTIMODAL_H
#define AMA10_MULTIMODAL_H

#include "ama10_model.h"
#include "ama10_runtime.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AMA10_VIS_IMG_SIZE   56
#define AMA10_VIS_PATCH_SIZE 14
#define AMA10_VIS_GRID       4   /* 4 x 4 = 16 spatial visual tokens */
#define AMA10_VIS_N_TOKENS   16
#define AMA10_VIS_PATCH_DIM  (3 * AMA10_VIS_PATCH_SIZE * AMA10_VIS_PATCH_SIZE) /* 588 */

typedef struct {
    int hidden_size;       /* 1024 */
    int num_classes_mnist; /* 10 */
    int num_classes_gui;   /* 3: left/center/right */
    int num_classes_emb;   /* 3: left/right/stop */
    /* Pure C11 VMM-backed Vision Patch Encoder + Spatial Attention + Heads */
    ama10_vmm_arena_t vmm_vis;
    CUdeviceptr w_patch;   /* [D, 588] */
    CUdeviceptr w_pos;     /* [16, D]  */
    CUdeviceptr w_mlp1;    /* [D, D]   */
    CUdeviceptr w_mlp2;    /* [D, D]   */
    CUdeviceptr w_cls;     /* [16, D] unified multimodal classification/action readout */
    CUdeviceptr d_w_patch, d_w_pos, d_w_mlp1, d_w_mlp2, d_w_cls;
    /* Scratch buffers */
    CUdeviceptr d_patches, d_tok, d_h1, d_pooled, d_logits;
    CUdeviceptr d_dlogits, d_dpooled, d_dh1, d_dtok;
    size_t trainable_elems;
    int opt_step;
    CUdeviceptr opt_qm, opt_sm, opt_qv, opt_sv;
} ama10_vision_module_t;

typedef struct {
    float gui_click_acc;
    float gui_perturb_recovery_acc;
    float embodied_goal_reach_acc;
    int takeover_protocol_verified;
    int screenshots_saved;
} ama10_gui_embodied_report_t;

typedef struct {
    int wavs_written;
    double avg_first_packet_ms;
    double barge_in_stop_ms;
    int barge_in_verified;
} ama10_streaming_voice_report_t;

int ama10_vision_init(ama10_vision_module_t *v, ama10_model_t *m);
void ama10_vision_destroy(ama10_vision_module_t *v);

/* Train & evaluate Pure C11 Vision Bridge on real MNIST + Compositional GUI + Embodied */
float ama10_vision_train_and_eval(
    ama10_vision_module_t *v,
    ama10_model_t *m,
    const ama10_vocab_t *vocab,
    const ama10_vision_dataset_t *ds,
    int steps,
    float *out_mnist_acc,
    ama10_gui_embodied_report_t *out_gui_rep
);

/* Real-time Pure C11 Streaming Speech-In / Speech-Out + 16kHz PCM WAV + Barge-In */
int ama10_run_streaming_voice_eval(
    ama10_model_t *m,
    const ama10_vocab_t *vocab,
    const char *wav_out_dir,
    ama10_streaming_voice_report_t *out_rep
);

/* Save real 16kHz 16-bit mono PCM WAV file in pure C11 */
int ama10_write_wav_pcm16(const char *path, const int16_t *samples, int n_samples, int sample_rate);

/* Save real RGB PPM screenshot in pure C11 */
int ama10_write_ppm_rgb(const char *path, const uint8_t *rgb_chw, int width, int height);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_MULTIMODAL_H */
