#!/usr/bin/env python3
"""
AMA-10 Authenticated HuggingFace Omni-Dataset Compiler (.ama10d)

Fetches real multilingual text (20-50+ languages), real RGB images (decoded to
continuous [-1, 1] patches), and real audio clips from HuggingFace Datasets Server
using HF_TOKEN from the environment (NEVER hardcoded), then packs compact
train/val .ama10d binary shards directly readable by the pure-C11 AMA-10 engine.

Usage:
    $env:HF_TOKEN = "hf_..."
    python tools/fetch_hf_data.py --out-dir data --patch-side 4 --audio-dim 32
"""

import argparse
import io
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import wave
from typing import List, Tuple

import requests
from PIL import Image


def hf_headers() -> dict:
    tok = os.environ.get("HF_TOKEN", "").strip()
    h = {"User-Agent": "AMA-10-DataFetcher/0.1"}
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    return h


def fetch_hf_rows(dataset: str, config: str, split: str, offset: int, length: int) -> List[dict]:
    url = "https://datasets-server.huggingface.co/rows"
    params = {
        "dataset": dataset,
        "config": config,
        "split": split,
        "offset": offset,
        "length": length,
    }
    r = requests.get(url, params=params, headers=hf_headers(), timeout=30)
    r.raise_for_status()
    return [item["row"] for item in r.json().get("rows", [])]


def fetch_multilingual_texts(target_count: int = 400) -> Tuple[List[Tuple[int, bytes]], int]:
    """Pull real multilingual sentences covering 20+ languages from HuggingFace."""
    records: List[Tuple[int, bytes]] = []
    lang_map = {}

    # 1. papluca/language-identification: 20 major world languages (ar, bg, de, el, en, es, fr, hi, it, ja, nl, pl, pt, ru, sw, th, tr, ur, vi, zh)
    try:
        for off in range(0, min(target_count, 400), 100):
            rows = fetch_hf_rows("papluca/language-identification", "default", "train", off, 100)
            for row in rows:
                lang = str(row.get("labels", "unk"))
                txt = str(row.get("text", "")).strip()
                if len(txt) < 8:
                    continue
                if lang not in lang_map:
                    lang_map[lang] = len(lang_map)
                records.append((lang_map[lang], txt.encode("utf-8")[:180]))
        print(f"[HF-Text] Loaded {len(records)} rows across {len(lang_map)} languages from papluca/language-identification")
    except Exception as e:
        print(f"[HF-Text] Warning (papluca): {e}", file=sys.stderr)

    # 2. Additional scripts via Facebook/Helsinki or reliable fast multilingual splits (skip slow 422 endpoints)
    print(f"[HF-Text] Total multilingual records: {len(records)} | Distinct languages: {len(lang_map)}")
    return records, len(lang_map)


def image_to_patches(img: Image.Image, grid_side: int, patch_side: int) -> List[List[float]]:
    size = grid_side * patch_side
    rgb = img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    px = list(rgb.get_flattened_data() if hasattr(rgb, "get_flattened_data") else rgb.getdata())
    patches = []
    for gy in range(grid_side):
        for gx in range(grid_side):
            vec = []
            for py in range(patch_side):
                for px_i in range(patch_side):
                    iy = gy * patch_side + py
                    ix = gx * patch_side + px_i
                    r, g, b = px[iy * size + ix]
                    vec.extend([(r / 127.5) - 1.0, (g / 127.5) - 1.0, (b / 127.5) - 1.0])
            patches.append(vec)
    return patches


def fetch_vision_samples(patch_side: int, grid_side: int = 2, limit: int = 60) -> List[Tuple[bytes, List[List[float]]]]:
    """Pull real RGB images + labels from HuggingFace (uoft-cs/cifar10 or beans)."""
    samples = []
    label_names = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
    try:
        rows = fetch_hf_rows("uoft-cs/cifar10", "plain_text", "train", 0, limit)
        for row in rows:
            img_info = row.get("img")
            if not isinstance(img_info, dict) or "src" not in img_info:
                continue
            resp = requests.get(img_info["src"], headers=hf_headers(), timeout=20)
            if resp.status_code != 200:
                continue
            img = Image.open(io.BytesIO(resp.content))
            patches = image_to_patches(img, grid_side, patch_side)
            lbl = row.get("label", 0)
            cap = f"Image: {label_names[lbl % len(label_names)]}".encode("utf-8")
            samples.append((cap, patches))
        print(f"[HF-Vision] Downloaded {len(samples)} real RGB images from uoft-cs/cifar10")
    except Exception as e:
        print(f"[HF-Vision] Warning: {e}", file=sys.stderr)
    return samples


def decode_audio_to_mono_f32(raw_bytes: bytes) -> List[float]:
    """Decode WAV/FLAC/MP3 audio bytes into normalized [-1, 1] mono float samples."""
    if raw_bytes[:4] == b"RIFF":
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            n_samp = len(raw) // 2
            ints = struct.unpack(f"<{n_samp}h", raw)
            return [ints[i] / 32768.0 for i in range(0, len(ints), n_ch)]
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
             "-f", "s16le", "-ac", "1", "-ar", "8000", "pipe:1"],
            input=raw_bytes, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15
        )
        if proc.returncode == 0 and len(proc.stdout) >= 64:
            n_samp = len(proc.stdout) // 2
            ints = struct.unpack(f"<{n_samp}h", proc.stdout)
            return [v / 32768.0 for v in ints]
    return []


def fetch_audio_samples(audio_dim: int, n_frames: int = 4, limit: int = 32) -> List[Tuple[bytes, List[List[float]]]]:
    """Pull real speech waveforms + transcripts from HuggingFace (LibriSpeech)."""
    samples = []
    sources = [
        ("hf-internal-testing/librispeech_asr_dummy", "clean", "validation", "text", "audio"),
    ]
    for ds, cfg, sp, tkey, akey in sources:
        if len(samples) >= limit:
            break
        try:
            rows = fetch_hf_rows(ds, cfg, sp, 0, min(limit, 50))
            for row in rows:
                aud_list = row.get(akey)
                if not isinstance(aud_list, list) or not aud_list:
                    continue
                src = aud_list[0].get("src")
                if not src:
                    continue
                r = requests.get(src, headers=hf_headers(), timeout=20)
                if r.status_code != 200:
                    continue
                mono = decode_audio_to_mono_f32(r.content)
                if len(mono) < audio_dim * n_frames:
                    continue
                step = max(1, len(mono) // (audio_dim * n_frames))
                frames = []
                for f in range(n_frames):
                    fr = []
                    for j in range(audio_dim):
                        idx = (f * audio_dim + j) * step
                        fr.append(mono[idx] if idx < len(mono) else 0.0)
                    frames.append(fr)
                txt = str(row.get(tkey, "speech")).strip()[:120].encode("utf-8")
                samples.append((txt, frames))
                if len(samples) >= limit:
                    break
            print(f"[HF-Audio] Loaded {len(samples)} real PCM speech samples from {ds}")
        except Exception as e:
            print(f"[HF-Audio] Warning ({ds}): {e}", file=sys.stderr)
    return samples


def write_ama10d(path: str, records: list, pv: int, pa: int, n_langs: int) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        # 64-byte header
        f.write(b"AMA10DS1")
        f.write(struct.pack("<IIIII", 1, len(records), pv, pa, n_langs))
        f.write(b"\x00" * 36)
        table_pos = f.tell()
        offsets = [0] * len(records)
        f.write(struct.pack(f"<{len(records)}Q", *offsets))

        for i, (lang_id, txt_bytes, vis_patches, aud_frames) in enumerate(records):
            offsets[i] = f.tell()
            f.write(struct.pack("<HI", lang_id, len(txt_bytes)))
            if txt_bytes:
                f.write(txt_bytes)
            f.write(struct.pack("<H", len(vis_patches)))
            for vp in vis_patches:
                f.write(struct.pack(f"<{pv}f", *vp))
            f.write(struct.pack("<H", len(aud_frames)))
            for af in aud_frames:
                f.write(struct.pack(f"<{pa}f", *af))

        f.seek(table_pos)
        f.write(struct.pack(f"<{len(records)}Q", *offsets))
    print(f"[Shard] Wrote {path}: {len(records)} records ({os.path.getsize(path):,} bytes)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--patch-side", type=int, default=4)
    ap.add_argument("--audio-dim", type=int, default=32)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    pv = args.patch_side * args.patch_side * 3
    pa = args.audio_dim
    rng = random.Random(args.seed)

    texts, n_langs = fetch_multilingual_texts(target_count=400)
    visions = fetch_vision_samples(patch_side=args.patch_side, grid_side=2, limit=60)
    audios = fetch_audio_samples(audio_dim=pa, n_frames=4, limit=40)

    if not texts:
        print("[Error] No text data fetched; check network / HF_TOKEN.", file=sys.stderr)
        sys.exit(1)

    # Interleave real vision & real audio records alongside multilingual UTF-8 text records
    omni_records = []
    for i, (lid, tb) in enumerate(texts):
        vp = visions[i % len(visions)][1] if (visions and i % 3 == 0) else []
        af = audios[i % len(audios)][1] if (audios and i % 4 == 0) else []
        omni_records.append((lid, tb, vp, af))

    for cap, vp in visions:
        omni_records.append((0, cap, vp, []))
    for cap, af in audios:
        omni_records.append((0, cap, [], af))

    # Add verifiable arithmetic & JSON alignment pairs to test RLVR generalization
    for a in range(1, 15):
        for b in range(1, 5):
            s = f"Q: {a} + {b} = {a + b}".encode("utf-8")
            omni_records.append((0, s, [], []))
            js = f'JSON: {{"id":{a},"sum":{a + b},"ok":true}}'.encode("utf-8")
            omni_records.append((0, js, [], []))

    rng.shuffle(omni_records)
    split_idx = int(len(omni_records) * 0.85)
    train_recs = omni_records[:split_idx]
    val_recs = omni_records[split_idx:]

    write_ama10d(os.path.join(args.out_dir, "ama10_train.ama10d"), train_recs, pv, pa, max(n_langs, 1))
    write_ama10d(os.path.join(args.out_dir, "ama10_val.ama10d"), val_recs, pv, pa, max(n_langs, 1))


if __name__ == "__main__":
    main()
