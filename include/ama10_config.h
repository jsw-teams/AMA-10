#ifndef AMA10_CONFIG_H
#define AMA10_CONFIG_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Modality stream identifiers */
typedef enum {
    AMA10_MOD_TEXT   = 0, /* Raw UTF-8 byte stream + 8 control tokens (vocab 264) */
    AMA10_MOD_VISION = 1, /* Continuous raw RGB image patches                     */
    AMA10_MOD_AUDIO  = 2  /* Continuous raw audio waveform frames                 */
} AMA10Modality;

/* Control tokens appended immediately after raw UTF-8 bytes 0..255 */
enum {
    AMA10_TOK_BOS         = 256,
    AMA10_TOK_EOS         = 257,
    AMA10_TOK_IMG_START   = 258,
    AMA10_TOK_IMG_END     = 259,
    AMA10_TOK_AUD_START   = 260,
    AMA10_TOK_AUD_END     = 261,
    AMA10_TOK_THINK_START = 262,
    AMA10_TOK_THINK_END   = 263,
    AMA10_VOCAB_SIZE      = 264
};

/* Model scale presets */
typedef enum {
    AMA10_PRESET_MICRO   = 0, /* ~78K   params: instant CPU gradcheck & unit tests */
    AMA10_PRESET_NANO    = 1, /* ~0.95M params: ultra-fast CPU validation runs     */
    AMA10_PRESET_SMALL   = 2, /* ~3.8M  params: 1MB native b1.58 edge candidate    */
    AMA10_PRESET_VAL50M  = 3, /* ~27M   params: scaling-law & distillation study   */
    AMA10_PRESET_EDGE1B  = 4  /* ~1.05B params: production edge any-to-any target  */
} AMA10Preset;

typedef struct {
    int d_model;            /* Latent model dimension (power of 2 for FWHT/QuEST) */
    int n_heads;            /* Query / DeltaNet heads                             */
    int n_kv_heads;         /* GQA KV heads (must divide n_heads)                 */
    int head_dim;           /* d_model / n_heads                                  */
    int d_ff;               /* SwiGLU intermediate dimension                      */
    int n_core_layers;      /* Layers inside Recurrent Core (3:1 GDN:GQA pattern) */
    int recurrent_steps;    /* Recurrent depth R (latent reasoning iterations)    */
    int vocab_size;         /* 264: 256 raw UTF-8 bytes + 8 omni control tokens   */
    int vision_patch_dim;   /* Raw pixel patch dim (e.g., 4*4*3=48 or 16*16*3)    */
    int audio_frame_dim;    /* Raw audio frame dim (e.g., 32 or 320 samples)      */
    int flow_hidden_dim;    /* Hidden dim for Rectified Flow velocity MLP         */
    int flow_steps;         /* Default ODE integration steps for generation       */
    int max_seq_len;        /* Maximum raw omni-stream sequence length            */
    float target_chunk_ratio; /* Target H-Net dynamic chunking ratio (e.g. 0.35)  */
    float ratio_loss_weight;  /* Weight for H-Net ratio-balancing auxiliary loss  */
    int use_qat_ternary;    /* 0=FP32, 1=Native BitNet b1.58 STE QAT              */
    int use_hadamard_quest; /* 0=off,  1=QuEST FWHT pre-rotation before QAT       */
    int use_psdc;           /* 1=AMA-10 Original PS-DC + CLEF, 0=H-Net baseline   */
    uint64_t seed;          /* Deterministic PRNG seed for random weight init     */
} AMA10Config;

static inline AMA10Config ama10_config_preset(AMA10Preset preset) {
    AMA10Config cfg;
    cfg.vocab_size         = AMA10_VOCAB_SIZE;
    cfg.target_chunk_ratio = 0.35f;
    cfg.ratio_loss_weight  = 0.05f;
    cfg.flow_steps         = 8;
    cfg.use_qat_ternary    = 0;
    cfg.use_hadamard_quest = 0;
    cfg.use_psdc           = 1; /* Default: AMA-10 Original PS-DC + CLEF */
    cfg.seed               = 20261221ULL;

    switch (preset) {
        case AMA10_PRESET_MICRO:
            cfg.d_model          = 32;
            cfg.n_heads          = 4;
            cfg.n_kv_heads       = 2;
            cfg.head_dim         = 8;
            cfg.d_ff             = 64;
            cfg.n_core_layers    = 4; /* 3 Gated DeltaNet + 1 GQA */
            cfg.recurrent_steps  = 2;
            cfg.vision_patch_dim = 48; /* 4x4 RGB */
            cfg.audio_frame_dim  = 32;
            cfg.flow_hidden_dim  = 64;
            cfg.max_seq_len      = 128;
            break;
        case AMA10_PRESET_NANO:
            cfg.d_model          = 128;
            cfg.n_heads          = 4;
            cfg.n_kv_heads       = 2;
            cfg.head_dim         = 32;
            cfg.d_ff             = 320;
            cfg.n_core_layers    = 4;
            cfg.recurrent_steps  = 2;
            cfg.vision_patch_dim = 48; /* 4x4 RGB */
            cfg.audio_frame_dim  = 32;
            cfg.flow_hidden_dim  = 192;
            cfg.max_seq_len      = 256;
            break;
        case AMA10_PRESET_SMALL:
            cfg.d_model          = 256;
            cfg.n_heads          = 8;
            cfg.n_kv_heads       = 2;
            cfg.head_dim         = 32;
            cfg.d_ff             = 640;
            cfg.n_core_layers    = 4;
            cfg.recurrent_steps  = 2;
            cfg.vision_patch_dim = 48; /* 4x4 RGB */
            cfg.audio_frame_dim  = 32;
            cfg.flow_hidden_dim  = 384;
            cfg.max_seq_len      = 256;
            break;
        case AMA10_PRESET_VAL50M:
            cfg.d_model          = 512;
            cfg.n_heads          = 8;
            cfg.n_kv_heads       = 2;
            cfg.head_dim         = 64;
            cfg.d_ff             = 1408;
            cfg.n_core_layers    = 8; /* 6 GDN + 2 GQA */
            cfg.recurrent_steps  = 4;
            cfg.vision_patch_dim = 192; /* 8x8 RGB */
            cfg.audio_frame_dim  = 160;
            cfg.flow_hidden_dim  = 512;
            cfg.max_seq_len      = 1024;
            break;
        case AMA10_PRESET_EDGE1B:
        default:
            cfg.d_model          = 1536;
            cfg.n_heads          = 12;
            cfg.n_kv_heads       = 3;
            cfg.head_dim         = 128;
            cfg.d_ff             = 4096;
            cfg.n_core_layers    = 16; /* 12 GDN + 4 GQA */
            cfg.recurrent_steps  = 4;
            cfg.vision_patch_dim = 768; /* 16x16 RGB */
            cfg.audio_frame_dim  = 320;
            cfg.flow_hidden_dim  = 1024;
            cfg.max_seq_len      = 4096;
            break;
    }
    return cfg;
}

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CONFIG_H */
