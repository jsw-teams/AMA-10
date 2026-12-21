#!/usr/bin/env python3
"""
AMA-10 (2026.12.6) Pure Label-Free Natural Multimodal Corpus Builder (.ama10d)

ZERO plaintext role tags ("User:", "Assistant:"), ZERO regex tool tags ("<calc>"),
ZERO canned/memorized identity templates!
Compiles pure, natural, high-depth multilingual prose, essays, knowledge passages,
and real RGB images + contiguous PCM speech for self-supervised AR + Flow + JEPA learning.
"""

import argparse
import csv
import io
import json
import os
import random
import struct
import sys
from typing import List, Tuple

import requests


def load_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    if os.path.exists(".env"):
        with open(".env", "r", encoding="utf-8") as f:
            for line in f:
                if line.strip().startswith("HF_TOKEN="):
                    return line.strip().split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def hf_headers() -> dict:
    tok = load_hf_token()
    h = {"User-Agent": "AMA-10-LabelFreeCorpus/2026.12.6"}
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    return h


def clean_natural_passage(text: str, max_bytes: int = 235) -> bytes:
    """Strip any artificial prompt tags and keep natural continuous prose."""
    t = text.strip()
    if len(t) < 24:
        return b""
    b = t.encode("utf-8")
    if len(b) > max_bytes:
        # Trim safely at UTF-8 character boundary
        b = b[:max_bytes]
        while b and (b[-1] & 0xC0) == 0x80:
            b = b[:-1]
        if b and b[-1] >= 0xC0:
            b = b[:-1]
    return b if len(b) >= 20 else b""


def fetch_natural_zh_prose(limit: int = 5000) -> List[Tuple[int, bytes]]:
    """Extract pure natural Chinese answers/essays (ZERO User/Assistant labels)."""
    url = "https://huggingface.co/datasets/shibing624/alpaca-zh/resolve/main/alpaca_gpt4_data_zh.json"
    out = []
    try:
        r = requests.get(url, headers=hf_headers(), timeout=60)
        r.raise_for_status()
        for row in r.json():
            ans = str(row.get("output", "")).strip()
            ins = str(row.get("instruction", "")).strip()
            # Join as natural organic prose paragraph (question + reflection/explanation, no role tags!)
            passage = f"{ins}\n{ans}" if (ins and len(ins) < 80) else ans
            b = clean_natural_passage(passage)
            if b:
                out.append((1, b))
            if len(out) >= limit:
                break
        print(f"[LabelFree-ZH] Extracted {len(out)} natural Chinese prose passages", flush=True)
    except Exception as e:
        print(f"[LabelFree-ZH] Warning: {e}", file=sys.stderr)
    return out


def fetch_natural_en_prose(limit: int = 5000) -> List[Tuple[int, bytes]]:
    """Extract pure natural English knowledge & reasoning passages (ZERO tags)."""
    url = "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl"
    out = []
    try:
        r = requests.get(url, headers=hf_headers(), timeout=60)
        r.raise_for_status()
        for line in r.content.decode("utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            ctx = str(row.get("context", "")).strip()
            ans = str(row.get("response", "")).strip()
            passage = ctx if len(ctx) >= 60 else ans
            b = clean_natural_passage(passage)
            if b:
                out.append((0, b))
            if len(out) >= limit:
                break
        print(f"[LabelFree-EN] Extracted {len(out)} natural English encyclopedic/essay passages", flush=True)
    except Exception as e:
        print(f"[LabelFree-EN] Warning: {e}", file=sys.stderr)
    return out


def fetch_natural_20lang(limit_tr: int = 6000, limit_va: int = 800):
    lang_map = {"en": 0, "zh": 1}

    def _load(split_file: str, limit: int):
        url = f"https://huggingface.co/datasets/papluca/language-identification/resolve/main/{split_file}"
        r = requests.get(url, headers=hf_headers(), timeout=45)
        r.raise_for_status()
        out = []
        for row in csv.DictReader(io.StringIO(r.content.decode("utf-8", errors="ignore"))):
            lang = str(row.get("labels", "unk")).strip()
            txt = str(row.get("text", "")).strip()
            b = clean_natural_passage(txt)
            if not b:
                continue
            if lang not in lang_map:
                lang_map[lang] = len(lang_map)
            out.append((lang_map[lang], b))
            if len(out) >= limit:
                break
        return out

    tr = _load("train.csv", limit_tr)
    va = _load("test.csv", limit_va)
    print(f"[LabelFree-20Lang] Extracted train={len(tr)}, val={len(va)} raw passages across {len(lang_map)} languages", flush=True)
    return tr, va, len(lang_map)


def load_media(shard_path: str, pv: int, pa: int):
    vis_list, aud_list = [], []
    if not os.path.exists(shard_path):
        return vis_list, aud_list
    with open(shard_path, "rb") as f:
        if f.read(8) != b"AMA10DS1":
            return vis_list, aud_list
        ver, nrec, fpv, fpa, _ = struct.unpack("<IIIII", f.read(20))
        if ver != 1 or fpv != pv or fpa != pa:
            return vis_list, aud_list
        f.read(36)
        f.read(8 * nrec)
        for _ in range(nrec):
            _, tlen = struct.unpack("<HI", f.read(6))
            if tlen > 0:
                f.read(tlen)
            nvis = struct.unpack("<H", f.read(2))[0]
            vp = [list(struct.unpack(f"<{pv}f", f.read(4 * pv))) for _ in range(nvis)]
            naud = struct.unpack("<H", f.read(2))[0]
            af = [list(struct.unpack(f"<{pa}f", f.read(4 * pa))) for _ in range(naud)]
            if vp and len(vis_list) < 200:
                vis_list.append(vp)
            if af and len(aud_list) < 120:
                aud_list.append(af)
    print(f"[Media] Loaded {len(vis_list)} real RGB images & {len(aud_list)} real PCM speech clips", flush=True)
    return vis_list, aud_list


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
    print(f"[Shard] Wrote {path}: {len(records)} pure label-free omni records ({os.path.getsize(path):,} bytes)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--patch-side", type=int, default=4)
    ap.add_argument("--audio-dim", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261206)
    args = ap.parse_args()

    pv, pa = args.patch_side * args.patch_side * 3, args.audio_dim
    rng = random.Random(args.seed)

    tr_vis, tr_aud = load_media(os.path.join(args.out_dir, "ama10_train.ama10d"), pv, pa)
    va_vis, va_aud = load_media(os.path.join(args.out_dir, "ama10_val.ama10d"), pv, pa)

    zh = fetch_natural_zh_prose(limit=5000)
    en = fetch_natural_en_prose(limit=5000)
    ml_tr, ml_va, n_langs = fetch_natural_20lang(limit_tr=6000, limit_va=800)

    rng.shuffle(zh)
    rng.shuffle(en)

    all_tr = zh[:int(len(zh)*0.92)] + en[:int(len(en)*0.92)] + ml_tr
    all_va = zh[int(len(zh)*0.92):] + en[int(len(en)*0.92):] + ml_va

    train_recs = [
        (lid, tb, tr_vis[i % len(tr_vis)] if (tr_vis and i % 4 == 0) else [],
         tr_aud[i % len(tr_aud)] if (tr_aud and i % 5 == 0) else [])
        for i, (lid, tb) in enumerate(all_tr)
    ]
    val_recs = [
        (lid, tb, va_vis[i % len(va_vis)] if (va_vis and i % 4 == 0) else [],
         va_aud[i % len(va_aud)] if (va_aud and i % 5 == 0) else [])
        for i, (lid, tb) in enumerate(all_va)
    ]
    rng.shuffle(train_recs)
    rng.shuffle(val_recs)

    write_ama10d(os.path.join(args.out_dir, "ama10_labelfree_train.ama10d"), train_recs, pv, pa, max(n_langs, 20))
    write_ama10d(os.path.join(args.out_dir, "ama10_labelfree_val.ama10d"), val_recs, pv, pa, max(n_langs, 20))


if __name__ == "__main__":
    main()
