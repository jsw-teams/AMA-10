#!/usr/bin/env python3
"""
AMA-10 (2026.12.11) V3 Balanced 20-Language + Boustrophedon 2D Vision + 50%-Overlapped Speech Corpus

1. Reorders 4x4 RGB vision patches into Boustrophedon (Snake) 2D scan order
   [0,1,2,3, 7,6,5,4, 8,9,10,11, 15,14,13,12] so 100% of consecutive patches are spatially adjacent!
2. Preserves all 50%-overlapped contiguous 16-frame LibriSpeech speech clips.
3. Uncaps all 70,000 rows of papluca/language-identification across 20 world languages + rich
   label-free Chinese/English essays & explanations (ZERO "User:"/"Assistant:" tags!).
"""

import csv
import io
import json
import os
import random
import struct
from collections import defaultdict
from typing import List, Tuple

import requests

from build_corpus_v2 import hf_headers, pack_documents, write_ama10d

SNAKE_4X4 = [0, 1, 2, 3, 7, 6, 5, 4, 8, 9, 10, 11, 15, 14, 13, 12]


def read_media_from_shard(path: str):
    vis_recs, aud_recs = [], []
    seen_v, seen_a = set(), set()
    with open(path, "rb") as f:
        assert f.read(8) == b"AMA10DS1"
        ver, nrec, pv, pa, nlang = struct.unpack("<IIIII", f.read(20))
        f.read(36)
        f.read(8 * nrec)
        for _ in range(nrec):
            lid, tlen = struct.unpack("<HI", f.read(6))
            tb = f.read(tlen) if tlen > 0 else b""
            nv = struct.unpack("<H", f.read(2))[0]
            vp = [list(struct.unpack(f"<{pv}f", f.read(4 * pv))) for _ in range(nv)]
            na = struct.unpack("<H", f.read(2))[0]
            af = [list(struct.unpack(f"<{pa}f", f.read(4 * pa))) for _ in range(na)]
            if nv == 16:
                key = (tb, round(vp[0][0], 4), round(vp[15][0], 4))
                if key not in seen_v:
                    seen_v.add(key)
                    snake_vp = [vp[idx] for idx in SNAKE_4X4]
                    vis_recs.append((tb, snake_vp))
            if na == 16:
                key = (tb, round(af[0][0], 4), round(af[15][0], 4))
                if key not in seen_a:
                    seen_a.add(key)
                    aud_recs.append((tb, af))
    return vis_recs, aud_recs, pv, pa


def fetch_uncapped_20lang():
    lang_map = {"en": 0, "zh": 1}

    def _load(split_file: str, cap: int):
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
            b = pack_documents(sents, lang_map[lang], 235, cap)
            blocks.extend(b)
        return blocks

    tr = _load("train.csv", 3000)
    va = _load("test.csv", 120)
    print(f"[V3-20Lang] Uncapped balanced blocks: train={len(tr)}, val={len(va)} across {len(lang_map)} langs", flush=True)
    return tr, va, len(lang_map)


def fetch_rich_zh_en(max_zh: int = 16000, max_en: int = 16000):
    zh_docs, en_docs = [], []
    r = requests.get("https://huggingface.co/datasets/shibing624/alpaca-zh/resolve/main/alpaca_gpt4_data_zh.json",
                     headers=hf_headers(), timeout=60)
    r.raise_for_status()
    for row in r.json():
        ins = str(row.get("instruction", "")).strip()
        ans = str(row.get("output", "")).strip()
        if len(ans) >= 40:
            zh_docs.append(f"{ins}\n{ans}" if ins else ans)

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
            en_docs.append(ctx)
        if len(ans) >= 40:
            en_docs.append(f"{ins}\n{ans}" if ins else ans)

    r = requests.get("https://huggingface.co/datasets/yahma/alpaca-cleaned/resolve/main/alpaca_data_cleaned.json",
                     headers=hf_headers(), timeout=60)
    r.raise_for_status()
    for row in r.json()[:22000]:
        ins = str(row.get("instruction", "")).strip()
        ans = str(row.get("output", "")).strip()
        if len(ans) >= 50:
            en_docs.append(f"{ins}\n{ans}" if ins else ans)

    zh_b = pack_documents(zh_docs, 1, 235, max_zh)
    en_b = pack_documents(en_docs, 0, 235, max_en)
    print(f"[V3-ZH/EN] ZH={len(zh_b)}, EN={len(en_b)}", flush=True)
    return zh_b, en_b


def main():
    rng = random.Random(20261211)
    tr_vis, tr_aud, pv, pa = read_media_from_shard("data/ama10_v21_train.ama10d")
    va_vis, va_aud, _, _   = read_media_from_shard("data/ama10_v21_val.ama10d")
    print(f"[V3-Media] Boustrophedon 4x4 Vision: train={len(tr_vis)}, val={len(va_vis)} | 50%-Overlap Speech: train={len(tr_aud)}, val={len(va_aud)}", flush=True)

    ml_tr, ml_va, n_langs = fetch_uncapped_20lang()
    zh_b, en_b = fetch_rich_zh_en(16000, 16000)
    rng.shuffle(zh_b)
    rng.shuffle(en_b)

    tr_txt = zh_b[:int(len(zh_b) * 0.94)] + en_b[:int(len(en_b) * 0.94)] + ml_tr
    va_txt = zh_b[int(len(zh_b) * 0.94):] + en_b[int(len(en_b) * 0.94):] + ml_va

    train_recs = [(lid, tb, [], []) for (lid, tb) in tr_txt]
    for _ in range(28):
        for cap, vp in tr_vis:
            train_recs.append((0, cap, vp, []))
    for _ in range(28):
        for cap, af in tr_aud:
            train_recs.append((0, cap, [], af))

    val_recs = [(lid, tb, [], []) for (lid, tb) in va_txt]
    for cap, vp in va_vis:
        val_recs.append((0, cap, vp, []))
    for cap, af in va_aud:
        val_recs.append((0, cap, [], af))

    rng.shuffle(train_recs)
    rng.shuffle(val_recs)

    write_ama10d("data/ama10_v3_train.ama10d", train_recs, pv, pa, max(n_langs, 20))
    write_ama10d("data/ama10_v3_val.ama10d",   val_recs,   pv, pa, max(n_langs, 20))


if __name__ == "__main__":
    main()
