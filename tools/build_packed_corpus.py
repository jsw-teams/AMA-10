#!/usr/bin/env python3
"""
AMA-10 (2026.12.7) Document-Packed Multi-Paragraph Label-Free Corpus Compiler

Eliminates premature single-sentence <EOS> collapse by packing coherent
same-language multi-paragraph prose documents into full 235-byte continuous
windows across 20 languages + rich Chinese/English literature, essays, science,
and code, interleaved with real RGB images & contiguous PCM human speech.
"""

import argparse
import csv
import io
import json
import os
import random
import struct
import sys
from collections import defaultdict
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
    h = {"User-Agent": "AMA-10-PackedCorpus/2026.12.7"}
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    return h


def pack_documents_to_blocks(docs: List[str], lang_id: int, block_bytes: int = 235, max_blocks: int = 12000) -> List[Tuple[int, bytes]]:
    """Pack continuous natural paragraphs into full ~235-byte UTF-8 blocks (no single-sentence truncation!)."""
    out = []
    buf = bytearray()
    for doc in docs:
        s = doc.strip()
        if len(s) < 20:
            continue
        b = (s + "\n\n").encode("utf-8", errors="ignore")
        buf.extend(b)
        while len(buf) >= block_bytes and len(out) < max_blocks:
            cut = block_bytes
            while cut > 0 and (buf[cut - 1] & 0xC0) == 0x80:
                cut -= 1
            if cut > 0 and buf[cut - 1] >= 0xC0:
                cut -= 1
            if cut < 40:
                break
            out.append((lang_id, bytes(buf[:cut])))
            del buf[:cut]
        if len(out) >= max_blocks:
            break
    return out


def fetch_zh_packed(max_blocks: int = 12000) -> List[Tuple[int, bytes]]:
    """Pull rich Chinese essays, explanations, reflections from GPT-4 Chinese corpora (label-free!)."""
    docs = []
    for url in [
        "https://huggingface.co/datasets/shibing624/alpaca-zh/resolve/main/alpaca_gpt4_data_zh.json",
    ]:
        try:
            r = requests.get(url, headers=hf_headers(), timeout=60)
            r.raise_for_status()
            for row in r.json():
                ins = str(row.get("instruction", "")).strip()
                ans = str(row.get("output", "")).strip()
                if len(ans) >= 40:
                    docs.append(f"{ins}\n{ans}" if ins else ans)
        except Exception as e:
            print(f"[Packed-ZH] Warning: {e}", file=sys.stderr)
    blocks = pack_documents_to_blocks(docs, 1, 235, max_blocks)
    print(f"[Packed-ZH] Packed {len(docs)} Chinese documents -> {len(blocks)} dense 235B blocks", flush=True)
    return blocks


def fetch_en_packed(max_blocks: int = 12000) -> List[Tuple[int, bytes]]:
    """Pull rich English encyclopedic passages, reasoning, and essays (label-free!)."""
    docs = []
    try:
        r = requests.get("https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl",
                         headers=hf_headers(), timeout=60)
        r.raise_for_status()
        for line in r.content.decode("utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            ctx = str(row.get("context", "")).strip()
            ans = str(row.get("response", "")).strip()
            ins = str(row.get("instruction", "")).strip()
            if len(ctx) >= 80:
                docs.append(ctx)
            if len(ans) >= 40:
                docs.append(f"{ins}\n{ans}" if ins else ans)
    except Exception as e:
        print(f"[Packed-EN-Dolly] Warning: {e}", file=sys.stderr)

    try:
        r = requests.get("https://huggingface.co/datasets/yahma/alpaca-cleaned/resolve/main/alpaca_data_cleaned.json",
                         headers=hf_headers(), timeout=60)
        r.raise_for_status()
        for row in r.json()[:15000]:
            ins = str(row.get("instruction", "")).strip()
            ans = str(row.get("output", "")).strip()
            if len(ans) >= 50:
                docs.append(f"{ins}\n{ans}" if ins else ans)
    except Exception as e:
        print(f"[Packed-EN-Alpaca] Warning: {e}", file=sys.stderr)

    blocks = pack_documents_to_blocks(docs, 0, 235, max_blocks)
    print(f"[Packed-EN] Packed {len(docs)} English documents -> {len(blocks)} dense 235B blocks", flush=True)
    return blocks


def fetch_20lang_packed(max_tr_per_lang: int = 450, max_va_per_lang: int = 60):
    lang_map = {"en": 0, "zh": 1}

    def _load(split_file: str, per_lang_cap: int):
        url = f"https://huggingface.co/datasets/papluca/language-identification/resolve/main/{split_file}"
        r = requests.get(url, headers=hf_headers(), timeout=60)
        r.raise_for_status()
        by_lang = defaultdict(list)
        for row in csv.DictReader(io.StringIO(r.content.decode("utf-8", errors="ignore"))):
            lang = str(row.get("labels", "unk")).strip()
            txt = str(row.get("text", "")).strip()
            if len(txt) >= 15:
                by_lang[lang].append(txt)
        blocks = []
        for lang, sents in by_lang.items():
            if lang not in lang_map:
                lang_map[lang] = len(lang_map)
            blocks.extend(pack_documents_to_blocks(sents, lang_map[lang], 235, per_lang_cap))
        return blocks

    tr = _load("train.csv", max_tr_per_lang)
    va = _load("test.csv", max_va_per_lang)
    print(f"[Packed-20Lang] Packed train={len(tr)}, val={len(va)} multi-sentence blocks across {len(lang_map)} languages", flush=True)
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
    print(f"[Shard] Wrote {path}: {len(records)} document-packed records ({os.path.getsize(path):,} bytes)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--patch-side", type=int, default=4)
    ap.add_argument("--audio-dim", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261207)
    args = ap.parse_args()

    pv, pa = args.patch_side * args.patch_side * 3, args.audio_dim
    rng = random.Random(args.seed)

    tr_vis, tr_aud = load_media(os.path.join(args.out_dir, "ama10_train.ama10d"), pv, pa)
    va_vis, va_aud = load_media(os.path.join(args.out_dir, "ama10_val.ama10d"), pv, pa)

    zh = fetch_zh_packed(max_blocks=12000)
    en = fetch_en_packed(max_blocks=12000)
    ml_tr, ml_va, n_langs = fetch_20lang_packed(max_tr_per_lang=450, max_va_per_lang=60)

    rng.shuffle(zh)
    rng.shuffle(en)

    all_tr = zh[:int(len(zh)*0.94)] + en[:int(len(en)*0.94)] + ml_tr
    all_va = zh[int(len(zh)*0.94):] + en[int(len(en)*0.94):] + ml_va

    train_recs = [
        (lid, tb, tr_vis[i % len(tr_vis)] if (tr_vis and i % 5 == 0) else [],
         tr_aud[i % len(tr_aud)] if (tr_aud and i % 6 == 0) else [])
        for i, (lid, tb) in enumerate(all_tr)
    ]
    val_recs = [
        (lid, tb, va_vis[i % len(va_vis)] if (va_vis and i % 4 == 0) else [],
         va_aud[i % len(va_aud)] if (va_aud and i % 5 == 0) else [])
        for i, (lid, tb) in enumerate(all_va)
    ]
    rng.shuffle(train_recs)
    rng.shuffle(val_recs)

    write_ama10d(os.path.join(args.out_dir, "ama10_packed_train.ama10d"), train_recs, pv, pa, max(n_langs, 20))
    write_ama10d(os.path.join(args.out_dir, "ama10_packed_val.ama10d"), val_recs, pv, pa, max(n_langs, 20))


if __name__ == "__main__":
    main()
