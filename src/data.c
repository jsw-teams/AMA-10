#include "ama10_data.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char AMA10DS_MAGIC[8] = { 'A','M','A','1','0','D','S','1' };

int ama10_dataset_save(const AMA10Dataset *ds, const char *path) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;

    uint32_t ver = 2;
    uint32_t p3d = ds->geo3d_patch_dim;
    uint8_t reserved[32];
    memset(reserved, 0, sizeof(reserved));

    fwrite(AMA10DS_MAGIC, 1, 8, fp);
    fwrite(&ver, sizeof(uint32_t), 1, fp);
    fwrite(&ds->n_records, sizeof(uint32_t), 1, fp);
    fwrite(&ds->vision_patch_dim, sizeof(uint32_t), 1, fp);
    fwrite(&ds->audio_frame_dim, sizeof(uint32_t), 1, fp);
    fwrite(&ds->n_languages, sizeof(uint32_t), 1, fp);
    fwrite(&p3d, sizeof(uint32_t), 1, fp);
    fwrite(reserved, 1, sizeof(reserved), fp);

    /* Placeholder offset table */
    long table_pos = ftell(fp);
    uint64_t *offsets = (uint64_t *)calloc(ds->n_records ? ds->n_records : 1, sizeof(uint64_t));
    fwrite(offsets, sizeof(uint64_t), ds->n_records, fp);

    for (uint32_t i = 0; i < ds->n_records; ++i) {
        offsets[i] = (uint64_t)ftell(fp);
        const AMA10DataRecord *r = &ds->records[i];
        fwrite(&r->lang_id, sizeof(uint16_t), 1, fp);
        fwrite(&r->text_len, sizeof(uint32_t), 1, fp);
        if (r->text_len > 0) fwrite(r->text_bytes, 1, r->text_len, fp);
        fwrite(&r->n_vis, sizeof(uint16_t), 1, fp);
        if (r->n_vis > 0) fwrite(r->vis_patches, sizeof(float), (size_t)r->n_vis * ds->vision_patch_dim, fp);
        fwrite(&r->n_aud, sizeof(uint16_t), 1, fp);
        if (r->n_aud > 0) fwrite(r->aud_frames, sizeof(float), (size_t)r->n_aud * ds->audio_frame_dim, fp);
        fwrite(&r->n_3d, sizeof(uint16_t), 1, fp);
        if (r->n_3d > 0 && p3d > 0) fwrite(r->geo3d_patches, sizeof(float), (size_t)r->n_3d * p3d, fp);
    }

    fseek(fp, table_pos, SEEK_SET);
    fwrite(offsets, sizeof(uint64_t), ds->n_records, fp);
    free(offsets);
    fclose(fp);
    return 0;
}

int ama10_dataset_load(AMA10Dataset *ds, const char *path) {
    memset(ds, 0, sizeof(*ds));
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;

    char magic[8];
    uint32_t ver = 0;
    uint8_t reserved[36];
    if (fread(magic, 1, 8, fp) != 8 || memcmp(magic, AMA10DS_MAGIC, 8) != 0) {
        fclose(fp);
        return -2;
    }
    if (fread(&ver, sizeof(uint32_t), 1, fp) != 1 || (ver != 1 && ver != 2)) {
        fclose(fp);
        return -3;
    }
    if (fread(&ds->n_records, sizeof(uint32_t), 1, fp) != 1 ||
        fread(&ds->vision_patch_dim, sizeof(uint32_t), 1, fp) != 1 ||
        fread(&ds->audio_frame_dim, sizeof(uint32_t), 1, fp) != 1 ||
        fread(&ds->n_languages, sizeof(uint32_t), 1, fp) != 1 ||
        fread(reserved, 1, sizeof(reserved), fp) != sizeof(reserved)) {
        fclose(fp);
        return -4;
    }
    if (ver >= 2) {
        memcpy(&ds->geo3d_patch_dim, reserved, sizeof(uint32_t));
    } else {
        ds->geo3d_patch_dim = 0;
    }

    /* Skip offset table (sequential load) */
    if (fseek(fp, (long)(ds->n_records * sizeof(uint64_t)), SEEK_CUR) != 0) {
        fclose(fp);
        return -5;
    }

    ds->records = (AMA10DataRecord *)calloc(ds->n_records ? ds->n_records : 1, sizeof(AMA10DataRecord));
    for (uint32_t i = 0; i < ds->n_records; ++i) {
        AMA10DataRecord *r = &ds->records[i];
        if (fread(&r->lang_id, sizeof(uint16_t), 1, fp) != 1 ||
            fread(&r->text_len, sizeof(uint32_t), 1, fp) != 1) {
            ama10_dataset_free(ds);
            fclose(fp);
            return -6;
        }
        if (r->text_len > 0) {
            r->text_bytes = (uint8_t *)malloc(r->text_len + 1);
            if (fread(r->text_bytes, 1, r->text_len, fp) != r->text_len) {
                ama10_dataset_free(ds);
                fclose(fp);
                return -7;
            }
            r->text_bytes[r->text_len] = 0;
        }
        if (fread(&r->n_vis, sizeof(uint16_t), 1, fp) != 1) {
            ama10_dataset_free(ds);
            fclose(fp);
            return -8;
        }
        if (r->n_vis > 0) {
            size_t nv = (size_t)r->n_vis * ds->vision_patch_dim;
            r->vis_patches = ama10_alloc_f32(nv);
            if (fread(r->vis_patches, sizeof(float), nv, fp) != nv) {
                ama10_dataset_free(ds);
                fclose(fp);
                return -9;
            }
        }
        if (fread(&r->n_aud, sizeof(uint16_t), 1, fp) != 1) {
            ama10_dataset_free(ds);
            fclose(fp);
            return -10;
        }
        if (r->n_aud > 0) {
            size_t na = (size_t)r->n_aud * ds->audio_frame_dim;
            r->aud_frames = ama10_alloc_f32(na);
            if (fread(r->aud_frames, sizeof(float), na, fp) != na) {
                ama10_dataset_free(ds);
                fclose(fp);
                return -11;
            }
        }
        if (ver >= 2) {
            if (fread(&r->n_3d, sizeof(uint16_t), 1, fp) != 1) {
                ama10_dataset_free(ds);
                fclose(fp);
                return -12;
            }
            if (r->n_3d > 0 && ds->geo3d_patch_dim > 0) {
                size_t n3 = (size_t)r->n_3d * ds->geo3d_patch_dim;
                r->geo3d_patches = ama10_alloc_f32(n3);
                if (fread(r->geo3d_patches, sizeof(float), n3, fp) != n3) {
                    ama10_dataset_free(ds);
                    fclose(fp);
                    return -13;
                }
            }
        }
    }

    fclose(fp);
    return 0;
}

void ama10_dataset_free(AMA10Dataset *ds) {
    if (ds->records) {
        for (uint32_t i = 0; i < ds->n_records; ++i) {
            free(ds->records[i].text_bytes);
            free(ds->records[i].vis_patches);
            free(ds->records[i].aud_frames);
            free(ds->records[i].geo3d_patches);
        }
        free(ds->records);
    }
    memset(ds, 0, sizeof(*ds));
}

void ama10_dataset_make_batch_item_ex(const AMA10Dataset *ds, uint32_t rec_idx,
                                      const AMA10Config *cfg, int force_order,
                                      int *mod, int *toks, int *tgts,
                                      float *vis_in, float *vis_tgt, int *vis_has,
                                      float *aud_in, float *aud_tgt, int *aud_has,
                                      float *geo3d_in, float *geo3d_tgt, int *geo3d_has,
                                      AMA10BatchItem *out_item) {
    int max_T = cfg->max_seq_len;
    int Pv  = cfg->vision_patch_dim;
    int Pa  = cfg->audio_frame_dim;
    int P3d = cfg->geo3d_patch_dim;

    memset(mod, 0, (size_t)max_T * sizeof(int));
    memset(toks, 0, (size_t)max_T * sizeof(int));
    for (int i = 0; i < max_T; ++i) tgts[i] = -1;
    memset(vis_in, 0, (size_t)max_T * (size_t)Pv * sizeof(float));
    memset(vis_tgt, 0, (size_t)max_T * (size_t)Pv * sizeof(float));
    memset(vis_has, 0, (size_t)max_T * sizeof(int));
    memset(aud_in, 0, (size_t)max_T * (size_t)Pa * sizeof(float));
    memset(aud_tgt, 0, (size_t)max_T * (size_t)Pa * sizeof(float));
    memset(aud_has, 0, (size_t)max_T * sizeof(int));
    if (geo3d_in)  memset(geo3d_in,  0, (size_t)max_T * (size_t)P3d * sizeof(float));
    if (geo3d_tgt) memset(geo3d_tgt, 0, (size_t)max_T * (size_t)P3d * sizeof(float));
    if (geo3d_has) memset(geo3d_has, 0, (size_t)max_T * sizeof(int));

    const AMA10DataRecord *r = &ds->records[rec_idx % ds->n_records];
    int has_v = (r->n_vis > 0 && (int)ds->vision_patch_dim == Pv);
    int has_a = (r->n_aud > 0 && (int)ds->audio_frame_dim  == Pa);
    int has_3 = (r->n_3d  > 0 && geo3d_in && geo3d_tgt && geo3d_has && (int)ds->geo3d_patch_dim == P3d);
    int has_media = has_v || has_a || has_3;

    int reserve_media = 0;
    if (has_v) reserve_media += (int)r->n_vis + 2;
    if (has_a) reserve_media += (int)r->n_aud + 2;
    if (has_3) reserve_media += (int)r->n_3d  + 2;
    if (reserve_media > (max_T * 2) / 3) reserve_media = (max_T * 2) / 3;

    int max_text = max_T - reserve_media - 3;
    if (max_text < 4) max_text = 4;
    int copy_txt = (int)r->text_len;
    if (copy_txt > max_text) copy_txt = max_text;

    /* Bidirectional Any-to-Any Alignment (2026.12.29):
       force_order < 0: 50/50 alternation (even=Gen/TTS, odd=Recog/ASR)
       force_order == 0: Text -> Media (conditional synthesis)
       force_order == 1: Media -> Text (photo recognition / speech ASR) */
    int media_first = 0;
    if (has_media) {
        if (force_order == 1)      media_first = 1;
        else if (force_order == 0) media_first = 0;
        else                       media_first = ((rec_idx & 1U) == 1U) ? 1 : 0;
    }

    int pos = 0;
    mod[pos] = AMA10_MOD_TEXT;
    toks[pos++] = AMA10_TOK_BOS;

    if (!media_first) {
        for (int i = 0; i < copy_txt && pos < max_T - 2; ++i) {
            mod[pos] = AMA10_MOD_TEXT;
            toks[pos] = (int)r->text_bytes[i];
            tgts[pos - 1] = toks[pos];
            pos++;
        }
        if (!has_media) {
            mod[pos] = AMA10_MOD_TEXT;
            toks[pos] = AMA10_TOK_EOS;
            tgts[pos - 1] = AMA10_TOK_EOS;
            pos++;
        }
    }

    /* Continuous 1080P Vision tiles */
    if (has_v && pos + 3 < max_T) {
        int nv = (int)r->n_vis;
        if (pos + nv + 3 > max_T) nv = max_T - pos - 3;
        if (nv > 0) {
            mod[pos] = AMA10_MOD_TEXT;
            toks[pos] = AMA10_TOK_IMG_START;
            for (int p = 0; p < nv; ++p) {
                int cur = pos + p;
                int nxt = pos + p + 1;
                vis_has[cur] = 1;
                const float *vp = r->vis_patches + (size_t)p * Pv;
                memcpy(vis_tgt + (size_t)cur * Pv, vp, (size_t)Pv * sizeof(float));
                memcpy(vis_in  + (size_t)nxt * Pv, vp, (size_t)Pv * sizeof(float));
                mod[nxt] = AMA10_MOD_VISION;
            }
            pos += nv + 1;
            if (pos < max_T) {
                mod[pos] = AMA10_MOD_TEXT;
                toks[pos++] = AMA10_TOK_IMG_END;
            }
        }
    }

    /* Continuous 16 kHz Speech Log-Mel frames */
    if (has_a && pos + 3 < max_T) {
        int na = (int)r->n_aud;
        if (pos + na + 3 > max_T) na = max_T - pos - 3;
        if (na > 0) {
            mod[pos] = AMA10_MOD_TEXT;
            toks[pos] = AMA10_TOK_AUD_START;
            for (int f = 0; f < na; ++f) {
                int cur = pos + f;
                int nxt = pos + f + 1;
                aud_has[cur] = 1;
                const float *af = r->aud_frames + (size_t)f * Pa;
                memcpy(aud_tgt + (size_t)cur * Pa, af, (size_t)Pa * sizeof(float));
                memcpy(aud_in  + (size_t)nxt * Pa, af, (size_t)Pa * sizeof(float));
                mod[nxt] = AMA10_MOD_AUDIO;
            }
            pos += na + 1;
            if (pos < max_T) {
                mod[pos] = AMA10_MOD_TEXT;
                toks[pos++] = AMA10_TOK_AUD_END;
            }
        }
    }

    /* Continuous 3D XYZRGB point-patches */
    if (has_3 && pos + 3 < max_T) {
        int n3 = (int)r->n_3d;
        if (pos + n3 + 3 > max_T) n3 = max_T - pos - 3;
        if (n3 > 0) {
            mod[pos] = AMA10_MOD_TEXT;
            toks[pos] = AMA10_TOK_3D_START;
            for (int p = 0; p < n3; ++p) {
                int cur = pos + p;
                int nxt = pos + p + 1;
                geo3d_has[cur] = 1;
                const float *gp = r->geo3d_patches + (size_t)p * P3d;
                memcpy(geo3d_tgt + (size_t)cur * P3d, gp, (size_t)P3d * sizeof(float));
                memcpy(geo3d_in  + (size_t)nxt * P3d, gp, (size_t)P3d * sizeof(float));
                mod[nxt] = AMA10_MOD_3D;
            }
            pos += n3 + 1;
            if (pos < max_T) {
                mod[pos] = AMA10_MOD_TEXT;
                toks[pos++] = AMA10_TOK_3D_END;
            }
        }
    }

    if (media_first && pos < max_T - 2) {
        for (int i = 0; i < copy_txt && pos < max_T - 1; ++i) {
            mod[pos] = AMA10_MOD_TEXT;
            toks[pos] = (int)r->text_bytes[i];
            tgts[pos - 1] = toks[pos];
            pos++;
        }
        if (pos < max_T) {
            mod[pos] = AMA10_MOD_TEXT;
            toks[pos] = AMA10_TOK_EOS;
            tgts[pos - 1] = AMA10_TOK_EOS;
            pos++;
        }
    }

    out_item->T = pos;
    out_item->mod = mod;
    out_item->role = NULL;
    out_item->tokens = toks;
    out_item->target_tokens = tgts;
    out_item->vis_in = vis_in;
    out_item->vis_target = vis_tgt;
    out_item->vis_has_target = vis_has;
    out_item->aud_in = aud_in;
    out_item->aud_target = aud_tgt;
    out_item->aud_has_target = aud_has;
    out_item->geo3d_in = geo3d_in;
    out_item->geo3d_target = geo3d_tgt;
    out_item->geo3d_has_target = geo3d_has;
    out_item->kd_toks = NULL;
    out_item->kd_probs = NULL;
    out_item->kd_len = 0;
    out_item->kd_k = 0;
    out_item->kd_alpha = 0.0f;
}

void ama10_dataset_make_batch_item(const AMA10Dataset *ds, uint32_t rec_idx,
                                   const AMA10Config *cfg,
                                   int *mod, int *toks, int *tgts,
                                   float *vis_in, float *vis_tgt, int *vis_has,
                                   float *aud_in, float *aud_tgt, int *aud_has,
                                   float *geo3d_in, float *geo3d_tgt, int *geo3d_has,
                                   AMA10BatchItem *out_item) {
    ama10_dataset_make_batch_item_ex(ds, rec_idx, cfg, -1,
                                     mod, toks, tgts,
                                     vis_in, vis_tgt, vis_has,
                                     aud_in, aud_tgt, aud_has,
                                     geo3d_in, geo3d_tgt, geo3d_has,
                                     out_item);
}

/* ---------------- Sparse Top-K T2B-KD Teacher Shard (.ama10k) ---------------- */

static const char AMA10KD_MAGIC[8] = { 'A','M','A','1','0','K','D','1' };

int ama10_kd_load(AMA10KDShard *kd, const char *path) {
    memset(kd, 0, sizeof(*kd));
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;

    char magic[8];
    uint64_t blob_sz = 0;
    if (fread(magic, 1, 8, fp) != 8 || memcmp(magic, AMA10KD_MAGIC, 8) != 0) {
        fclose(fp);
        return -2;
    }
    if (fread(&kd->n_records, sizeof(uint32_t), 1, fp) != 1 ||
        fread(&kd->top_k,     sizeof(uint32_t), 1, fp) != 1 ||
        fread(&blob_sz,       sizeof(uint64_t), 1, fp) != 1) {
        fclose(fp);
        return -3;
    }
    if (kd->n_records == 0 || kd->top_k == 0 || kd->top_k > 32) {
        fclose(fp);
        return -4;
    }

    kd->offsets = (uint64_t *)malloc((size_t)kd->n_records * sizeof(uint64_t));
    if (!kd->offsets || fread(kd->offsets, sizeof(uint64_t), kd->n_records, fp) != kd->n_records) {
        ama10_kd_free(kd);
        fclose(fp);
        return -5;
    }

    kd->blob_size = (size_t)blob_sz;
    if (kd->blob_size > 0) {
        kd->blob = (uint8_t *)malloc(kd->blob_size);
        if (!kd->blob || fread(kd->blob, 1, kd->blob_size, fp) != kd->blob_size) {
            ama10_kd_free(kd);
            fclose(fp);
            return -6;
        }
    }
    fclose(fp);
    return 0;
}

void ama10_kd_free(AMA10KDShard *kd) {
    free(kd->offsets);
    free(kd->blob);
    memset(kd, 0, sizeof(*kd));
}

void ama10_kd_attach_item(const AMA10KDShard *kd, uint32_t rec_idx, float alpha, AMA10BatchItem *item) {
    if (!kd || !kd->offsets || !kd->blob || alpha <= 0.0f) return;
    if (rec_idx >= kd->n_records) return;
    uint64_t off = kd->offsets[rec_idx];
    if (off == UINT64_MAX || off + 2 > (uint64_t)kd->blob_size) return;

    uint16_t n_pos = 0;
    memcpy(&n_pos, kd->blob + off, sizeof(uint16_t));
    size_t K = (size_t)kd->top_k;
    size_t pay_len = (size_t)n_pos * K;
    if (off + 2 + 2 * pay_len > (uint64_t)kd->blob_size) return;

    item->kd_toks  = kd->blob + off + 2;
    item->kd_probs = kd->blob + off + 2 + pay_len;
    item->kd_len   = (int)n_pos;
    item->kd_k     = (int)K;
    item->kd_alpha = alpha;
}
