#ifndef AMA10_CONFIG_H
#define AMA10_CONFIG_H

#include <stdint.h>
#include <stddef.h>

/* Release versioning scheme: YYYY.MM.<update_number> */
#define AMA10_VERSION_STR "2026.12.31"
#define AMA10_MAX_EXPERTS 16

#ifdef __cplusplus
extern "C" {
#endif

/* Modality stream identifiers (Unified Any-to-Any: Text + Vision + Audio + 3D) */
typedef enum {
    AMA10_MOD_TEXT   = 0, /* Raw UTF-8 byte stream + 10 control tokens (vocab 266)    */
    AMA10_MOD_VISION = 1, /* Continuous raw RGB image patches (2D orthonormal DCT)    */
    AMA10_MOD_AUDIO  = 2, /* Continuous raw audio waveform frames (1D orthonormal DCT)*/
    AMA10_MOD_3D     = 3, /* Continuous Morton-ordered 3D XYZRGB point-patches (3D DCT)*/
    AMA10_NUM_MODS   = 4
} AMA10Modality;

/* Out-of-Band Structural Role Channel (Anti-Prompt-Injection Control Plane):
   Physically separated from UTF-8 byte tokens; cannot be spoofed by plaintext strings. */
typedef enum {
    AMA10_ROLE_RAW      = 0, /* Label-free self-supervised natural pretraining stream */
    AMA10_ROLE_EXTERNAL = 1, /* Untrusted external user / sensor input                */
    AMA10_ROLE_MODEL    = 2, /* Model's own generated stream                          */
    AMA10_ROLE_VERIFIED = 3  /* Trusted runtime / verified observation channel        */
} AMA10Role;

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
    AMA10_TOK_3D_START    = 264,
    AMA10_TOK_3D_END      = 265,
    AMA10_VOCAB_SIZE      = 266
};

/* Model scale presets */
typedef enum {
    AMA10_PRESET_MICRO   = 0, /* ~78K   params: instant CPU gradcheck & unit tests */
    AMA10_PRESET_NANO    = 1, /* ~0.95M params: ultra-fast CPU validation runs     */
    AMA10_PRESET_SMALL   = 2, /* ~3.55M params: 1MB native b1.58 edge assistant    */
    AMA10_PRESET_MEDIUM  = 3, /* ~10.2M params: 2.6MB b1.58 edge alignment target  */
    AMA10_PRESET_VAL50M  = 4, /* ~27M   params: scaling-law & distillation study   */
    AMA10_PRESET_EDGE1B  = 5  /* ~1.05B params: production edge any-to-any target  */
} AMA10Preset;

typedef struct {
    int d_model;            /* Latent model dimension (power of 2 for FWHT/QuEST) */
    int n_heads;            /* Query / DeltaNet heads                             */
    int n_kv_heads;         /* GQA KV heads (must divide n_heads)                 */
    int head_dim;           /* d_model / n_heads                                  */
    int d_ff;               /* SwiGLU intermediate dimension                      */
    int n_core_layers;      /* Layers inside Recurrent Core (3:1 GDN:GQA pattern) */
    int recurrent_steps;    /* Recurrent depth R (latent reasoning iterations)    */
    int vocab_size;         /* 266: 256 raw UTF-8 bytes + 10 omni control tokens  */
    int vision_patch_dim;   /* Raw pixel patch dim (e.g., 4*4*3=48 or 16*16*3)    */
    int audio_frame_dim;    /* Raw audio frame dim (e.g., 32 or 320 samples)      */
    int geo3d_patch_dim;    /* 3D spatial patch dim (e.g., 8 pts * 6 XYZRGB = 48) */
    int flow_hidden_dim;    /* Hidden dim for Rectified Flow velocity MLP         */
    int flow_steps;         /* Default ODE integration steps for generation       */
    int max_seq_len;        /* Maximum raw omni-stream sequence length            */
    float target_chunk_ratio; /* Target dynamic chunking ratio (e.g. 0.55)        */
    float ratio_loss_weight;  /* Weight for ratio-balancing auxiliary loss        */
    float jepa_loss_weight;   /* Weight for self-supervised latent chunk JEPA     */
    float mtp_loss_weight;    /* Weight for Multi-Horizon Byte Prediction (MTP-3) */
    int use_qat_ternary;      /* 0=FP32, 1=Native BitNet b1.58 STE QAT            */
    int use_hadamard_quest; /* 0=off,  1=QuEST FWHT pre-rotation before QAT       */
    int use_psdc;           /* 1=AMA-10 Original PS-DC + CLEF, 0=H-Net baseline   */
    int ngram2_buckets;     /* Zero-tokenizer 2-byte FNV-1a hash embedding table  */
    int ngram3_buckets;     /* Zero-tokenizer 3-byte FNV-1a hash embedding table  */
    uint64_t seed;          /* Deterministic PRNG seed for random weight init     */
    int n_byte_dec_layers;  /* Byte-level decoder depth (1=GDN, 2=GDN+FlashGQA!)  */
    int n_byte_enc_layers;  /* Byte-level encoder depth (1=GDN, 2=GDN+FlashGQA!)  */
    int n_experts;          /* 0=dense FFN; >0=Shared + Top-K Concept-MoE in Core */
    int moe_top_k;          /* Active routed experts per concept chunk (e.g. 2)   */
    int moe_d_ff;           /* Hidden width per routed expert SwiGLU (e.g. 512)   */
    int use_inject_jepa;    /* 1=Zero-Init Closed-Loop Inject-JEPA world feedback */
    int use_transfusion;    /* 1=Unified Parallel 2D/1D Spectral-Transfusion Flow */
} AMA10Config;

static inline AMA10Config ama10_config_preset(AMA10Preset preset) {
    AMA10Config cfg;
    cfg.vocab_size         = AMA10_VOCAB_SIZE;
    cfg.target_chunk_ratio = 0.42f; /* True word/morpheme compression enabled by Byte-GDN Enc/Dec U-Net */
    cfg.ratio_loss_weight  = 0.05f;
    cfg.jepa_loss_weight   = 0.15f; /* Label-free latent chunk JEPA alignment */
    cfg.mtp_loss_weight    = 0.30f; /* Multi-Horizon Byte Planning (t+2, t+3) */
    cfg.geo3d_patch_dim    = 48;    /* 8 Morton-ordered 3D points x 6 (x,y,z,r,g,b) */
    cfg.flow_steps         = 8;
    cfg.use_qat_ternary    = 0;
    cfg.use_hadamard_quest = 0;
    cfg.use_psdc           = 1; /* Default: AMA-10 Original PS-DC + CLEF */
    cfg.ngram2_buckets     = 0;
    cfg.ngram3_buckets     = 0;
    cfg.seed               = 20261221ULL;
    cfg.n_byte_dec_layers  = 1;
    cfg.n_byte_enc_layers  = 1;
    cfg.n_experts          = 0;
    cfg.moe_top_k          = 0;
    cfg.moe_d_ff           = 0;
    cfg.use_inject_jepa    = 0;
    cfg.use_transfusion    = 0;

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
            cfg.ngram2_buckets   = 64;
            cfg.ngram3_buckets   = 64;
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
            cfg.ngram2_buckets   = 1024;
            cfg.ngram3_buckets   = 2048;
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
            cfg.ngram2_buckets   = 4096;
            cfg.ngram3_buckets   = 8192;
            break;
        case AMA10_PRESET_MEDIUM:
            cfg.d_model          = 384;
            cfg.n_heads          = 8;
            cfg.n_kv_heads       = 2;
            cfg.head_dim         = 48;
            cfg.d_ff             = 1024;
            cfg.n_core_layers    = 6; /* 1:1 Interleaved: 3 GDN + 3 GQA x R=2 + Byte-GDN Enc/Dec = 14 deep layers */
            cfg.recurrent_steps  = 2;
            cfg.vision_patch_dim = 48; /* 4x4 RGB */
            cfg.audio_frame_dim  = 32;
            cfg.flow_hidden_dim  = 512;
            cfg.max_seq_len      = 512; /* Full multi-sentence multilingual comprehension context */
            cfg.ngram2_buckets   = 2048; /* Compact generalizing MB-Hash (anti-overfitting) */
            cfg.ngram3_buckets   = 4096;
            break;
        case AMA10_PRESET_VAL50M:
            cfg.d_model          = 512;
            cfg.n_heads          = 16;   /* 16 rich heads x 32-dim = exact 1 NVIDIA warp (4x SM occupancy, 2x less VRAM!) */
            cfg.n_kv_heads       = 4;
            cfg.head_dim         = 32;
            cfg.d_ff             = 1408; /* Exact 22x64 SGEMM tile multiple */
            cfg.n_core_layers    = 6;    /* 1:1 Interleaved: 3 GDN + 3 GQA x R=2 + Byte-GDN Enc/Dec = 14 deep layers (fits 100% in 6GB GDDR6!) */
            cfg.recurrent_steps  = 2;
            cfg.vision_patch_dim = 48;   /* 4x4 RGB 50%-overlap Raster Left+Top */
            cfg.audio_frame_dim  = 32;   /* 75%-overlap Hann DCT speech frames */
            cfg.flow_hidden_dim  = 512;
            cfg.max_seq_len      = 512;
            cfg.ngram2_buckets   = 4096;
            cfg.ngram3_buckets   = 8192;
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
            cfg.ngram2_buckets   = 16384;
            cfg.ngram3_buckets   = 32768;
            break;
    }
    return cfg;
}

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CONFIG_H */
