#!/usr/bin/env python3
"""
AMA-10 Authenticated HuggingFace Omni-Dataset Compiler (.ama10d)

Automatically loads HF_TOKEN from environment or local gitignored `.env`,
fetches real multilingual text (20+ languages), real RGB images (CIFAR-10),
and real contiguous peak-normalized PCM human speech waveforms (LibriSpeech),
plus strictly held-out-clean arithmetic/JSON reasoning curriculum, and compiles
train/val `.ama10d` shards directly readable by the pure-C11 AMA-10 engine.
"""

import argparse
import concurrent.futures
import csv
import io
import os
import random
import shutil
import struct
import subprocess
import sys
import time
import wave
from typing import List, Tuple

import requests
from PIL import Image


def load_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    if os.path.exists(".env"):
        with open(".env", "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("HF_TOKEN="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def hf_headers() -> dict:
    tok = load_hf_token()
    h = {"User-Agent": "AMA-10-DataFetcher/0.2"}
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
    for attempt in range(5):
        r = requests.get(url, params=params, headers=hf_headers(), timeout=30)
        if r.status_code == 429:
            time.sleep(2.0 * (attempt + 1))
            continue
        r.raise_for_status()
        return [item["row"] for item in r.json().get("rows", [])]
    r.raise_for_status()
    return []


def fetch_multilingual_texts(target_count: int = 12000) -> Tuple[List[Tuple[int, bytes]], List[Tuple[int, bytes]], int]:
    """Direct-download official train.csv & test.csv from HuggingFace Hub (zero 429 rate limit!)."""
    lang_map = {}

    def _load_csv(split_file: str, limit: int) -> List[Tuple[int, bytes]]:
        url = f"https://huggingface.co/datasets/papluca/language-identification/resolve/main/{split_file}"
        r = requests.get(url, headers=hf_headers(), timeout=45)
        r.raise_for_status()
        out = []
        reader = csv.DictReader(io.StringIO(r.content.decode("utf-8", errors="ignore")))
        for row in reader:
            lang = str(row.get("labels", "unk")).strip()
            txt = str(row.get("text", "")).strip()
            if len(txt) < 8:
                continue
            if lang not in lang_map:
                lang_map[lang] = len(lang_map)
            out.append((lang_map[lang], txt.encode("utf-8")[:180]))
            if len(out) >= limit:
                break
        return out

    tr = _load_csv("train.csv", target_count)
    va = _load_csv("test.csv", min(1000, max(200, target_count // 10)))
    print(f"[HF-Text] Direct CSV loaded: train={len(tr)}, official_test={len(va)} across {len(lang_map)} languages", flush=True)
    return tr, va, len(lang_map)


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


def fetch_vision_samples(patch_side: int, grid_side: int = 2, limit: int = 200) -> List[Tuple[bytes, List[List[float]]]]:
    """Pull real RGB images + labels in parallel from HuggingFace uoft-cs/cifar10."""
    label_names = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
    rows_all = []
    try:
        for off in range(0, limit, 100):
            rows_all.extend(fetch_hf_rows("uoft-cs/cifar10", "plain_text", "train", off, min(100, limit - off)))
    except Exception as e:
        print(f"[HF-Vision] Warning: {e}", file=sys.stderr)

    def _dl_img(row: dict):
        img_info = row.get("img")
        if not isinstance(img_info, dict) or "src" not in img_info:
            return None
        try:
            resp = requests.get(img_info["src"], headers=hf_headers(), timeout=15)
            if resp.status_code != 200:
                return None
            img = Image.open(io.BytesIO(resp.content))
            patches = image_to_patches(img, grid_side, patch_side)
            lbl = row.get("label", 0)
            cap = f"Image: {label_names[lbl % len(label_names)]}".encode("utf-8")
            return (cap, patches)
        except Exception:
            return None

    samples = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        for res in ex.map(_dl_img, rows_all):
            if res is not None:
                samples.append(res)
    print(f"[HF-Vision] Downloaded {len(samples)} real RGB images from uoft-cs/cifar10")
    return samples


def decode_audio_to_mono_f32(raw_bytes: bytes) -> List[float]:
    """Decode WAV/FLAC/MP3 audio bytes into contiguous 8kHz mono float samples."""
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


def extract_contiguous_active_frames(mono: List[float], audio_dim: int, n_frames: int) -> List[List[float]]:
    """Extract contiguous voiced speech segment (no destructive striding) & peak-normalize to [-0.9, 0.9]."""
    need = audio_dim * n_frames
    if len(mono) < need:
        return []
    # Find highest-energy contiguous window (active speech, not leading silence)
    best_start = 0
    best_e = -1.0
    stride = max(16, (len(mono) - need) // 32)
    for st in range(0, len(mono) - need + 1, stride):
        e = sum(x * x for x in mono[st:st + need])
        if e > best_e:
            best_e = e
            best_start = st
    seg = mono[best_start:best_start + need]
    peak = max(abs(x) for x in seg)
    if peak < 1e-4:
        return []
    scale = 0.88 / peak
    normed = [x * scale for x in seg]
    return [normed[f * audio_dim:(f + 1) * audio_dim] for f in range(n_frames)]


def fetch_audio_samples(audio_dim: int, n_frames: int = 4, limit: int = 73) -> List[Tuple[bytes, List[List[float]]]]:
    """Pull real contiguous human speech waveforms + transcripts in parallel from LibriSpeech."""
    rows_all = []
    try:
        rows_all = fetch_hf_rows("hf-internal-testing/librispeech_asr_dummy", "clean", "validation", 0, min(limit, 73))
    except Exception as e:
        print(f"[HF-Audio] Warning: {e}", file=sys.stderr)

    def _dl_aud(row: dict):
        aud_list = row.get("audio")
        if not isinstance(aud_list, list) or not aud_list:
            return None
        src = aud_list[0].get("src")
        if not src:
            return None
        try:
            r = requests.get(src, headers=hf_headers(), timeout=15)
            if r.status_code != 200:
                return None
            mono = decode_audio_to_mono_f32(r.content)
            frames = extract_contiguous_active_frames(mono, audio_dim, n_frames)
            if not frames:
                return None
            txt = str(row.get("text", "speech")).strip()[:120].encode("utf-8")
            return (txt, frames)
        except Exception:
            return None

    samples = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        for res in ex.map(_dl_aud, rows_all):
            if res is not None:
                samples.append(res)
    print(f"[HF-Audio] Total real contiguous PCM speech samples: {len(samples)}")
    return samples


def write_ama10d(path: str, records: list, pv: int, pa: int, n_langs: int) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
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
    ap.add_argument("--text-rows", type=int, default=1600)
    ap.add_argument("--vision-rows", type=int, default=160)
    ap.add_argument("--audio-rows", type=int, default=70)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    pv = args.patch_side * args.patch_side * 3
    pa = args.audio_dim
    rng = random.Random(args.seed)

    tr_txt, va_txt, n_langs = fetch_multilingual_texts(target_count=args.text_rows)
    visions = fetch_vision_samples(patch_side=args.patch_side, grid_side=2, limit=args.vision_rows)
    audios = fetch_audio_samples(audio_dim=pa, n_frames=4, limit=args.audio_rows)

    if not tr_txt:
        print("[Error] No text data fetched; check network / HF_TOKEN.", file=sys.stderr)
        sys.exit(1)

    rng.shuffle(tr_txt)
    rng.shuffle(va_txt)
    rng.shuffle(visions)
    rng.shuffle(audios)

    tv_split = int(len(visions) * 0.85)
    ta_split = int(len(audios) * 0.85)

    tr_vis, va_vis = visions[:tv_split], visions[tv_split:]
    tr_aud, va_aud = audios[:ta_split], audios[ta_split:]

    train_recs = []
    for i, (lid, tb) in enumerate(tr_txt):
        # Balanced omni-stream interleaving so every mini-batch gets rich text + vision + audio gradients
        vp = tr_vis[i % len(tr_vis)][1] if (tr_vis and i % 2 == 0) else []
        af = tr_aud[i % len(tr_aud)][1] if (tr_aud and i % 2 == 1) else []
        train_recs.append((lid, tb, vp, af))
    for cap, vp in tr_vis:
        train_recs.append((0, cap, vp, []))
    for cap, af in tr_aud:
        train_recs.append((0, cap, [], af))

    # General verifiable arithmetic & structured JSON curriculum (strictly EXCLUDING exact audit prompts!)
    for a in range(1, 13):
        for b in range(1, 10):
            if not (a == 2 and b == 2):
                train_recs.append((0, f"Q: {a} + {b} = {a + b}".encode("utf-8"), [], []))
            if not (a == 7 and b == 6):
                train_recs.append((0, f"Q: {a} * {b} = {a * b}".encode("utf-8"), [], []))
    json_templates = [
        'JSON: {"ok":true,"code":200}',
        'JSON: {"lang":"zh","edge":true}',
        'JSON: {"mode":"omni","bits":2}',
        'JSON: {"task":"vision","psnr":28}',
        'JSON: {"ready":true,"depth":4}',
        'JSON: {"state":"active","id":1}',
    ]
    for _ in range(30):
        for jt in json_templates:
            train_recs.append((0, jt.encode("utf-8"), [], []))

    # Disjoint held-out validation shard (unseen texts, unseen images, unseen speech clips)
    val_recs = []
    for i, (lid, tb) in enumerate(va_txt):
        vp = va_vis[i % len(va_vis)][1] if (va_vis and i % 2 == 0) else []
        af = va_aud[i % len(va_aud)][1] if (va_aud and i % 2 == 1) else []
        val_recs.append((lid, tb, vp, af))

    rng.shuffle(train_recs)
    rng.shuffle(val_recs)

    write_ama10d(os.path.join(args.out_dir, "ama10_train.ama10d"), train_recs, pv, pa, max(n_langs, 1))
    write_ama10d(os.path.join(args.out_dir, "ama10_val.ama10d"), val_recs, pv, pa, max(n_langs, 1))


if __name__ == "__main__":
    main()
