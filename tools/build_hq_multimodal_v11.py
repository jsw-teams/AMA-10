#!/usr/bin/env python3
"""
AMA-10 (2026.12.29) V11-1080P + Database-Aligned Speech Multimodal Corpus Builder

Aligns strictly with production standards:
  1. True 1080P (1920x1080, 16:9) Photo Recognition & Generation (Pv=192, 16x9 = 144 lapped tiles):
     - Ingests real high-resolution photographs framed at native 1920x1080 (zero 50x50 downsampling!)
       from brivangl/midjourney-v6-llava (HD captioned photography) + jxie/flickr8k (strictly disjoint
       train/validation split!).
     - Encodes each 1920x1080 image via the EXACT same 16x9 lapped 160x160 2D-DCT-II transform
       implemented in Pure C11 src/spectral.c (ama10_vision_encode_1080p / ama10_vision_decode_1080p)!
  2. Real Database-Aligned 16 kHz Multilingual Speech (Pa=64 Log-Mel, 64 frames = 1.28s @ 16kHz):
     - Chinese studio speech: carlot/aishell1 (AISHELL-1 16 kHz train vs disjoint test!)
     - English studio speech: openslr/librispeech_asr (clean/train.100 vs disjoint clean/validation!)
     - Exact same 64-bin Mel filterbank (50-7600 Hz, n_fft=512, hop=320) & log10 scaling as src/spectral.c!
     - Paired with verbatim speech transcripts -> trains BOTH ASR (Speech->Text) & TTS (Text->Speech)!
  3. Preserves 100% of V10-Mix's 259,360 Exact-Z Qwen3-1.7B-Base KD text records & V7.1 Val text + 3D.
"""

import io
import math
import os
import random
import struct
import sys
import time
from typing import List

import numpy as np
import pyarrow.parquet as pq
import requests
import soundfile as sf
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_corpus_v2 import hf_headers
from build_corpus_v4 import write_ama10d_v2
from merge_ezkd_shards import read_ama10d_raw, read_ama10k_index, slice_kd_entry


# ---------------- Exact Bit-Compatible 1080P (1920x1080) Lapped 2D-DCT Matching src/spectral.c ----------------

def _build_dct_basis_8xL(L: int) -> np.ndarray:
    s0 = math.sqrt(1.0 / L)
    sk = math.sqrt(2.0 / L)
    norm_scale = math.sqrt(L / 8.0)
    B = np.zeros((8, L), dtype=np.float32)
    n = np.arange(L, dtype=np.float32) + 0.5
    for k in range(8):
        sc = (s0 if k == 0 else sk) / norm_scale
        B[k] = sc * np.cos(math.pi * k * n / L)
    return B


def _build_idct_8x8() -> np.ndarray:
    M = np.zeros((8, 8), dtype=np.float32)
    s0, sk = math.sqrt(1.0 / 8.0), math.sqrt(2.0 / 8.0)
    n = np.arange(8, dtype=np.float32) + 0.5
    for k in range(8):
        M[:, k] = (s0 if k == 0 else sk) * np.cos(math.pi * k * n / 8.0)
    return M


DCT_160_TO_8 = _build_dct_basis_8xL(160)                  # [8, 160] (exact 8x8 DCT-II gain!)
IDCT_8 = _build_idct_8x8()                                 # [8, 8]
T_160_TO_8 = (IDCT_8 @ DCT_160_TO_8).astype(np.float32)    # [8, 160]: direct spatial-canonical projection!


def center_crop_16x9_1080p(img: Image.Image) -> np.ndarray:
    """Aspect-preserving 16:9 crop & Lanczos framing into native 1920x1080 RGB float32 in [-1, 1]."""
    im = img.convert("RGB")
    w, h = im.size
    tgt_ratio = 16.0 / 9.0
    cur_ratio = w / float(max(h, 1))
    if cur_ratio > tgt_ratio:
        new_w = int(round(h * tgt_ratio))
        x0 = (w - new_w) // 2
        im = im.crop((x0, 0, x0 + new_w, h))
    elif cur_ratio < tgt_ratio:
        new_h = int(round(w / tgt_ratio))
        y0 = (h - new_h) // 2
        im = im.crop((0, y0, w, y0 + new_h))
    if im.size != (1920, 1080):
        im = im.resize((1920, 1080), Image.Resampling.LANCZOS)
    return (np.asarray(im, dtype=np.float32) / 127.5) - 1.0  # [1080, 1920, 3]


def encode_1080p_144_tiles(arr_1080p: np.ndarray) -> List[List[float]]:
    """Vectorized exact mirror of ama10_vision_encode_1080p() in src/spectral.c -> 144 tiles x 192 floats."""
    # Pad edges by 20px with edge-replication for 160x160 lapped windows at stride 120
    padded = np.pad(arr_1080p, ((20, 20), (20, 20), (0, 0)), mode="edge")  # [1120, 1960, 3]
    tiles = []
    for gy in range(9):
        y0 = gy * 120
        strip = padded[y0:y0 + 160, :, :]  # [160, 1960, 3]
        # Vertical projection once per row strip: [8, 160] @ [160, 1960*3] -> [8, 1960, 3]
        vproj = np.tensordot(T_160_TO_8, strip, axes=([1], [0]))  # [8, 1960, 3]
        for gx in range(16):
            x0 = gx * 120
            blk = vproj[:, x0:x0 + 160, :]  # [8, 160, 3]
            # Horizontal projection: [8, 8, 3]
            out = np.einsum("ij,kj c->kic", T_160_TO_8, blk) if False else np.tensordot(blk, T_160_TO_8, axes=([1], [1])).transpose(0, 2, 1)
            out = np.clip(out, -1.0, 1.0).astype(np.float32)
            tiles.append(out.reshape(-1).tolist())
    return tiles


# ---------------- Exact Bit-Compatible 16 kHz Log-Mel Matching src/spectral.c ----------------

def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(m: float) -> float:
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def build_mel_fb_exact(n_mels: int = 64, n_fft: int = 512, sr: int = 16000) -> np.ndarray:
    n_bins = n_fft // 2 + 1
    m_lo, m_hi = _hz_to_mel(50.0), _hz_to_mel(sr * 0.475)
    pts = [_mel_to_hz(m_lo + (m_hi - m_lo) * i / (n_mels + 1)) * n_fft / sr for i in range(n_mels + 2)]
    fb = np.zeros((n_mels, n_bins), dtype=np.float32)
    for m in range(n_mels):
        l, c, r = pts[m], pts[m + 1], pts[m + 2]
        for k in range(n_bins):
            fk = float(k)
            if l <= fk <= c and c > l:
                fb[m, k] = (fk - l) / (c - l)
            elif c < fk <= r and r > c:
                fb[m, k] = (r - fk) / (r - c)
        s = float(fb[m].sum())
        if s > 1e-6:
            fb[m] /= s
    return fb


MEL_FB_16K = build_mel_fb_exact(64, 512, 16000)
HANN_512 = (0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(512, dtype=np.float32) / 512.0))).astype(np.float32)


def pcm16k_to_logmel_frames(pcm: np.ndarray, n_frames: int = 64, hop: int = 320, n_fft: int = 512) -> List[List[float]]:
    need = n_fft + (n_frames - 1) * hop
    if len(pcm) < need:
        pcm = np.pad(pcm, (0, need - len(pcm)))
    peak = float(np.max(np.abs(pcm)))
    if peak < 1e-3:
        return []
    pcm = (pcm * (0.75 / peak)).astype(np.float32)
    idx = np.arange(n_frames)[:, None] * hop + np.arange(n_fft)[None, :]
    frames = pcm[idx] * HANN_512[None, :]
    spec = np.abs(np.fft.rfft(frames, n=n_fft, axis=1)).astype(np.float32) * (1.0 / (n_fft / 2))
    mel = spec @ MEL_FB_16K.T
    lm = np.log10(mel + 1e-5)
    return np.clip((lm + 2.0) / 3.0, -1.0, 1.0).astype(np.float32).tolist()


def resample_linear(wav: np.ndarray, src_sr: int, dst_sr: int = 16000) -> np.ndarray:
    if src_sr == dst_sr:
        return wav.astype(np.float32)
    n_out = int(round(len(wav) * dst_sr / src_sr))
    if n_out <= 0:
        return np.zeros(0, dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, len(wav), dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
    return np.interp(x_new, x_old, wav).astype(np.float32)


def download_cached(url: str, local_path: str) -> str:
    if os.path.exists(local_path) and os.path.getsize(local_path) > 10000:
        print(f"  [Cache] Reusing {local_path} ({os.path.getsize(local_path)/1e6:.1f} MB)", flush=True)
        return local_path
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    tmp = local_path + ".part"
    print(f"  [Fetch] Downloading {os.path.basename(local_path)}...", flush=True)
    with requests.get(url, headers=hf_headers(), stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    os.replace(tmp, local_path)
    print(f"  [Fetch] Done {local_path} ({os.path.getsize(local_path)/1e6:.1f} MB)", flush=True)
    return local_path


def load_1080p_parquet_records(parquet_paths: List[str], max_images: int, flips: bool):
    recs = []
    seen = 0
    for pp in parquet_paths:
        pf = pq.ParquetFile(pp)
        for batch in pf.iter_batches(batch_size=64):
            cols = batch.to_pydict()
            img_key = "image" if "image" in cols else next((k for k in cols if "img" in k.lower()), None)
            if not img_key:
                continue
            imgs = cols[img_key]
            cap_keys = [k for k in cols if any(w in k.lower() for w in ("caption", "llava", "prompt", "text", "description"))]
            for i in range(len(imgs)):
                if seen >= max_images:
                    return recs
                im_obj = imgs[i]
                raw = im_obj["bytes"] if isinstance(im_obj, dict) else im_obj
                if not raw:
                    continue
                try:
                    im = Image.open(io.BytesIO(raw)).convert("RGB")
                except Exception:
                    continue
                caps = [str(cols[ck][i]).strip() for ck in cap_keys if cols[ck][i]]
                caps = [c for c in caps if len(c) >= 12]
                if not caps:
                    continue
                arr = center_crop_16x9_1080p(im)
                t_orig = encode_1080p_144_tiles(arr)
                recs.append((0, caps[0][:240].encode("utf-8"), t_orig, [], []))
                if flips:
                    t_flip = encode_1080p_144_tiles(arr[:, ::-1, :].copy())
                    cap2 = caps[1] if len(caps) >= 2 else caps[0]
                    recs.append((0, cap2[:240].encode("utf-8"), t_flip, [], []))
                seen += 1
                if seen % 200 == 0:
                    print(f"    [1080P] Encoded {seen}/{max_images} native 1920x1080 images ({len(recs)} records)...", flush=True)
    return recs


def load_speech_db_records(parquet_paths: List[str], lang_id: int, max_clips: int, multi_crop: bool):
    recs = []
    for pp in parquet_paths:
        pf = pq.ParquetFile(pp)
        for batch in pf.iter_batches(batch_size=128):
            cols = batch.to_pydict()
            aud_key = "audio" if "audio" in cols else next((k for k in cols if "aud" in k.lower() or "wav" in k.lower()), None)
            txt_key = next((k for k in ("text", "transcription", "sentence", "transcript") if k in cols), None)
            if not aud_key or not txt_key:
                continue
            auds, txts = cols[aud_key], cols[txt_key]
            for i in range(len(auds)):
                if len(recs) >= max_clips:
                    return recs
                aobj = auds[i]
                raw = aobj["bytes"] if isinstance(aobj, dict) else aobj
                txt = str(txts[i] or "").strip()
                if not raw or len(txt) < 4:
                    continue
                if lang_id == 0 and txt.isupper():
                    txt = txt[0] + txt[1:].lower()
                if lang_id == 1:
                    txt = txt.replace(" ", "")  # Clean AISHELL-1 character-spaced Chinese transcripts!
                try:
                    wav, sr = sf.read(io.BytesIO(raw), dtype="float32")
                except Exception:
                    continue
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                wav = resample_linear(wav, sr, 16000)
                if len(wav) < 16000:
                    continue
                need = 512 + 63 * 320  # 20,672 samples = 1.292 s @ 16 kHz
                starts = [0]
                if multi_crop and len(wav) >= need + 12000:
                    starts.append((len(wav) - need) // 2)
                if multi_crop and len(wav) >= need + 28000:
                    starts.append(len(wav) - need)
                tb = txt[:240].encode("utf-8")
                for st in starts:
                    if len(recs) >= max_clips:
                        return recs
                    mel = pcm16k_to_logmel_frames(wav[st:st + need], n_frames=64, hop=320, n_fft=512)
                    if mel:
                        recs.append((lang_id, tb, [], mel, []))
    return recs


def main():
    t0 = time.time()
    rng = random.Random(20261229)
    cache_dir = "data/hq_cache"
    os.makedirs(cache_dir, exist_ok=True)

    # 1. Fetch Real HD Photography + Real 16 kHz Studio Speech Databases (AISHELL-1 ZH + LibriSpeech EN)
    fl_val = download_cached(
        "https://huggingface.co/datasets/jxie/flickr8k/resolve/main/data/validation-00000-of-00001-7025a2b596f14b7b.parquet",
        os.path.join(cache_dir, "flickr8k_val.parquet"),
    )
    fl_tr0 = download_cached(
        "https://huggingface.co/datasets/jxie/flickr8k/resolve/main/data/train-00000-of-00002-2f8f6bfa852eac4b.parquet",
        os.path.join(cache_dir, "flickr8k_tr0.parquet"),
    )
    mj_tr0 = download_cached(
        "https://huggingface.co/datasets/brivangl/midjourney-v6-llava/resolve/main/data/train_000.parquet",
        os.path.join(cache_dir, "mj_hd_tr0.parquet"),
    )
    ls_val = download_cached(
        "https://huggingface.co/datasets/openslr/librispeech_asr/resolve/main/clean/validation/0000.parquet",
        os.path.join(cache_dir, "librispeech_val.parquet"),
    )
    ls_tr0 = download_cached(
        "https://huggingface.co/datasets/openslr/librispeech_asr/resolve/main/clean/train.100/0000.parquet",
        os.path.join(cache_dir, "librispeech_tr0.parquet"),
    )
    ai_val = download_cached(
        "https://huggingface.co/datasets/carlot/aishell1/resolve/main/data/test-00000-of-00003-25094929c3ce9a28.parquet",
        os.path.join(cache_dir, "aishell1_test0.parquet"),
    )
    ai_tr0 = download_cached(
        "https://huggingface.co/datasets/carlot/aishell1/resolve/main/data/train-00000-of-00035-6fb65a75a5523acc.parquet",
        os.path.join(cache_dir, "aishell1_tr0.parquet"),
    )
    ai_tr1 = download_cached(
        "https://huggingface.co/datasets/carlot/aishell1/resolve/main/data/train-00001-of-00035-f621cabb0b748abb.parquet",
        os.path.join(cache_dir, "aishell1_tr1.parquet"),
    )

    print("[V11-1080P] Encoding native 1920x1080 (16x9 = 144 lapped tiles, Pv=192)...", flush=True)
    vis_val = load_1080p_parquet_records([fl_val], max_images=120, flips=False)
    vis_tr_mj = load_1080p_parquet_records([mj_tr0], max_images=1600, flips=True)
    vis_tr_fl = load_1080p_parquet_records([fl_tr0], max_images=1800, flips=True)
    vis_tr = vis_tr_mj + vis_tr_fl
    print(f"  Vision 1080P (1920x1080): train={len(vis_tr):,} | val={len(vis_val)}", flush=True)

    print("[V11-SpeechDB] Encoding 16 kHz studio speech (AISHELL-1 ZH + LibriSpeech EN, 64-Mel 1.28s)...", flush=True)
    aud_val_en = load_speech_db_records([ls_val], lang_id=0, max_clips=100, multi_crop=False)
    aud_val_zh = load_speech_db_records([ai_val], lang_id=1, max_clips=100, multi_crop=False)
    aud_val = aud_val_en + aud_val_zh
    aud_tr_en = load_speech_db_records([ls_tr0], lang_id=0, max_clips=10000, multi_crop=True)
    aud_tr_zh = load_speech_db_records([ai_tr0, ai_tr1], lang_id=1, max_clips=10000, multi_crop=True)
    aud_tr = aud_tr_en + aud_tr_zh
    print(f"  Speech DB (16kHz 1.28s): train={len(aud_tr):,} (EN={len(aud_tr_en):,}, ZH={len(aud_tr_zh):,}) | val={len(aud_val)}", flush=True)

    # 2. Build V11-1080P Validation Shard (100% untouched V7.1 Val text + 3D + 1080P Val + AISHELL/LibriSpeech Val!)
    print("[V11-1080P] Writing data/ama10_v11hd_val.ama10d...", flush=True)
    val_old, _, _, p3d, nl = read_ama10d_raw("data/ama10_v71_val.ama10d")
    val_new = []
    n_vt = n_v3 = 0
    for lid, tb, vp, af, g3 in val_old:
        if len(vp) > 0 or len(af) > 0:
            continue
        val_new.append((lid, tb, [], [], g3))
        if len(g3) > 0:
            n_v3 += 1
        else:
            n_vt += 1
    val_new.extend(vis_val)
    val_new.extend(aud_val)
    write_ama10d_v2("data/ama10_v11hd_val.ama10d", val_new, 192, 64, p3d, nl)
    print(f"  V11-HD Val: total={len(val_new):,} (text={n_vt}, vis1080p={len(vis_val)}, speech16k={len(aud_val)}, 3d={n_v3})", flush=True)

    # 3. Build V11-1080P Unified Training Shard (.ama10d + .ama10k preserving ALL 259K Exact-Z KD text!)
    print("[V11-1080P] Merging V10-Mix Exact-Z KD Text + 3D with 1080P Vision & AISHELL/LibriSpeech Speech...", flush=True)
    tr_old, _, _, _, _ = read_ama10d_raw("data/ama10_v10mix_ezkd_train.ama10d")
    fk, _, src_k, offs, bstart = read_ama10k_index("data/ama10_v10mix_ezkd_train.ama10k")
    items = []
    n_tt = n_t3 = 0
    for i, (lid, tb, vp, af, g3) in enumerate(tr_old):
        if len(vp) > 0 or len(af) > 0:
            continue
        if len(g3) > 0:
            items.append(((lid, tb, [], [], g3), b""))
            n_t3 += 1
        else:
            kdb = slice_kd_entry(fk, bstart, int(offs[i]), src_k, src_k)
            items.append(((lid, tb, [], [], []), kdb))
            n_tt += 1
    fk.close()
    for r in vis_tr:
        items.append((r, b""))
    for r in aud_tr:
        items.append((r, b""))

    rng.shuffle(items)
    n_tot = len(items)
    out_ds = "data/ama10_v11hd_train.ama10d"
    out_kd = "data/ama10_v11hd_train.ama10k"
    write_ama10d_v2(out_ds, [it[0] for it in items], 192, 64, p3d, nl)

    offs_out = np.full(n_tot, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    blob_pos = 0
    covered = 0
    for i, (_, kdb) in enumerate(items):
        if kdb:
            offs_out[i] = np.uint64(blob_pos)
            blob_pos += len(kdb)
            covered += 1
    with open(out_kd, "wb") as fo:
        fo.write(b"AMA10KD1")
        fo.write(struct.pack("<IIQ", n_tot, src_k, blob_pos))
        fo.write(offs_out.tobytes())
        for _, kdb in items:
            if kdb:
                fo.write(kdb)

    print(
        f"[V11-1080P DONE] {n_tot:,} unified records (text={n_tt:,} [{covered:,} Exact-Z KD], "
        f"vis1080p={len(vis_tr):,}, speech16k={len(aud_tr):,}, 3d={n_t3:,}) in {time.time()-t0:.1f}s -> {out_ds}",
        flush=True,
    )


if __name__ == "__main__":
    main()
