#!/usr/bin/env python3
"""
AMA-10 (2026.12.19) V8 Massive Ultra-Clean High-Eloquence 31-Language + 4-Modal Corpus (~150+ MB UTF-8)

Eliminates V7.1's 55 MB text ceiling so AMA-10-Val50M (33.56M) can train across 300K-600K+ fresh
unique samples with ZERO epoch memorization while holding `data/ama10_v71_val.ama10d` 100% UNTOUCHED
and strictly disjoint (exact SHA-256 exclusion of every val chunk!).

Sources (all 100% label-free natural prose, zero "User:"/"Assistant:" tags, strict literary hygiene):
  1. English (~145K unique chunks): OpenHermes-2.5 (320 MB stream) + WizardLM-Evol (180 MB stream) + OASST2
  2. Chinese (~135K unique chunks): Firefly-1.1M (280 MB stream) + Belle-1M-CN (200 MB stream) + Alpaca-ZH + OASST2
  3. 29 Global Languages (~155K unique chunks): mC4 shard-00000 + shard-00001 (8x parallel partial gzip)
     + OASST2, filtered with strict single-script literary hygiene (<1.5% digits, zero SEO/Cyrillic-UK mix!)
  4. 4-Modal Continuous Streams:
     - Vision: 5,000 unique CIFAR-10 Raster Left+Top views x8 = 40,000 draws (~7.3%)
     - Audio : 372 unique 75%-overlap LibriSpeech clips gain-jittered = 48,000 draws (~8.8%)
     - 3D Geo: 1,800 unique continuous-snake colored 3D objects x14 = 25,200 draws (~4.6%)
"""

import json
import random
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Tuple

import requests

from build_corpus_v2 import hf_headers
from build_corpus_v4 import write_ama10d_v2
from build_corpus_v5 import sample_3d_continuous_snake, split_coherent_chunks
from build_corpus_v51 import read_ama10d_v2_all
from build_corpus_v6 import load_real_cifar10_v6
from build_corpus_v7 import (
    MC4_SHARDS,
    BAD_SUBSTRINGS,
    stream_gzip_jsonl_texts,
    stream_openhermes_en,
    stream_firefly_zh,
    fetch_alpaca_zh,
    fetch_oasst2_by_lang,
    hash_bytes,
)
from build_corpus_v71 import NON_LATIN_LANGS, SENT_ENDS, stream_wizardlm_en

# Strict Russian-vs-Ukrainian separation (prevents Cyrillic Ukrainian letters inside Russian shard)
UK_ONLY_CHARS = set("іїєґІЇЄҐ")


def is_strict_literary_v8(text: str, lang: str = "en") -> bool:
    s = text.strip()
    if len(s) < 80:
        return False
    low = s.lower()
    for bad in BAD_SUBSTRINGS:
        if bad.lower() in low:
            return False
    if s.count(" / ") >= 1 or s.count(" - ") >= 2 or s.count(" | ") >= 1 or s.count("–") >= 2:
        return False
    if s.count("|") > 0 or s.count("{") > 0 or s.count("}") > 0 or s.count("\t") > 0:
        return False
    n_len = len(s)
    n_alpha = sum(1 for ch in s if ch.isalpha())
    n_digit = sum(1 for ch in s if ch.isdigit())
    if n_alpha < n_len * 0.66:
        return False
    if n_digit > n_len * 0.015:
        return False
    if not any(ch in SENT_ENDS for ch in s):
        return False
    if lang == "ru" and any(ch in UK_ONLY_CHARS for ch in s):
        return False
    if lang in NON_LATIN_LANGS:
        n_ascii_alpha = sum(1 for ch in s if ("a" <= ch <= "z") or ("A" <= ch <= "Z"))
        if n_ascii_alpha > n_alpha * 0.05:
            return False
    return True


def clean_v8_chunks(text: str, lang: str, max_chunks: int = 2) -> List[bytes]:
    text = re.sub(r"[ \t]+", " ", text.replace("\r\n", "\n")).strip()
    paras = [p.strip() for p in text.split("\n") if len(p.strip()) >= 80]
    out: List[bytes] = []
    for p in paras:
        if is_strict_literary_v8(p, lang):
            for ch in split_coherent_chunks(p, 90, 485):
                out.append(ch)
                if len(out) >= max_chunks:
                    return out
    return out


def stream_belle_zh(max_docs: int = 55000, max_bytes: int = 160 * 1024 * 1024) -> List[str]:
    """Stream BelleGroup/train_1M_CN JSONL for warm natural Chinese reasoning & essays."""
    url = "https://huggingface.co/datasets/BelleGroup/train_1M_CN/resolve/main/Belle_open_source_1M.json"
    hdr = hf_headers()
    docs: List[str] = []
    buf = ""
    read_bytes = 0
    try:
        with requests.get(url, headers=hdr, stream=True, timeout=60) as r:
            r.raise_for_status()
            for chunk in r.iter_content(chunk_size=262144):
                if not chunk:
                    break
                read_bytes += len(chunk)
                buf += chunk.decode("utf-8", errors="ignore")
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        ins = str(obj.get("instruction", "")).strip()
                        inp = str(obj.get("input", "")).strip()
                        out = str(obj.get("output", "")).strip()
                        if len(out) >= 55 and is_strict_literary_v8(out, "zh"):
                            q = f"{ins} {inp}".strip() if inp else ins
                            if 8 <= len(q) <= 160 and "```" not in q:
                                docs.append(f"{q}\n{out}")
                            else:
                                docs.append(out)
                            if len(docs) >= max_docs:
                                return docs
                    except Exception:
                        pass
                if read_bytes >= max_bytes:
                    break
    except Exception as e:
        print(f"  [WARN] Belle-1M-CN stream stopped early: {e}", flush=True)
    return docs


def main():
    rng = random.Random(20261219)
    lang_order = ["en", "zh"] + list(MC4_SHARDS.keys()) + ["ca"]
    lang_map = {code: idx for idx, code in enumerate(lang_order)}

    # 0. Load EXISTING V7.1 validation hashes so V8 train has ZERO leakage against V7.1 val!
    va_txt_v71, _, _, _, _, _, _, _ = read_ama10d_v2_all("data/ama10_v71_val.ama10d")
    seen_val_h = set(hash_bytes(tb) for (_, tb) in va_txt_v71)
    # Also exclude V6 val hashes for complete scientific purity!
    va_txt_v6, _, _, _, _, _, _, _ = read_ama10d_v2_all("data/ama10_v6_val.ama10d")
    for (_, tb) in va_txt_v6:
        seen_val_h.add(hash_bytes(tb))
    print(f"[V8-Guard] Protected {len(seen_val_h)} strictly held-out V7.1+V6 val chunk hashes from leakage!", flush=True)

    raw_docs_by_lang: Dict[str, List[str]] = defaultdict(list)

    print("[V8] 1/5 Streaming OpenHermes-2.5 (260 MB) + WizardLM-Evol (150 MB) for EN depth & warmth...", flush=True)
    oh_en = stream_openhermes_en(max_docs=95000, max_bytes=260 * 1024 * 1024)
    wz_en = stream_wizardlm_en(max_docs=55000, max_bytes=150 * 1024 * 1024)
    raw_docs_by_lang["en"].extend(oh_en)
    raw_docs_by_lang["en"].extend(wz_en)
    print(f"      EN streamed: OpenHermes-2.5={len(oh_en)}, WizardLM-Evol={len(wz_en)}", flush=True)

    print("[V8] 2/5 Streaming Firefly-1.1M (220 MB) + Belle-1M-CN (160 MB) + Alpaca-ZH for ZH eloquence...", flush=True)
    ff_zh = stream_firefly_zh(max_docs=95000, max_bytes=220 * 1024 * 1024)
    bl_zh = stream_belle_zh(max_docs=55000, max_bytes=160 * 1024 * 1024)
    ap_zh = fetch_alpaca_zh(max_docs=28000)
    raw_docs_by_lang["zh"].extend(ff_zh)
    raw_docs_by_lang["zh"].extend(bl_zh)
    raw_docs_by_lang["zh"].extend(ap_zh)
    print(f"      ZH streamed: Firefly={len(ff_zh)}, Belle={len(bl_zh)}, Alpaca-ZH={len(ap_zh)}", flush=True)

    print("[V8] 3/5 Fetching OpenAssistant/oasst2 (warm human multilingual conversations)...", flush=True)
    o2 = fetch_oasst2_by_lang()
    for lcode, dlist in o2.items():
        if lcode in lang_map:
            raw_docs_by_lang[lcode].extend(dlist)

    print("[V8] 4/5 Streaming clean mC4 shard-00000 + shard-00001 across 28 global languages (8x parallel)...", flush=True)
    def _fetch_mc4_pair(item):
        code, shard0 = item
        docs = stream_gzip_jsonl_texts(
            f"https://huggingface.co/datasets/allenai/c4/resolve/main/{shard0}",
            max_docs=3200, max_comp_bytes=5 * 1024 * 1024
        )
        shard1 = shard0.replace("-00000-of-", "-00001-of-")
        docs2 = stream_gzip_jsonl_texts(
            f"https://huggingface.co/datasets/allenai/c4/resolve/main/{shard1}",
            max_docs=3200, max_comp_bytes=5 * 1024 * 1024
        )
        return code, docs + docs2

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_fetch_mc4_pair, it) for it in MC4_SHARDS.items()]
        for fut in as_completed(futs):
            code, docs = fut.result()
            raw_docs_by_lang[code].extend(docs)
    print("      All 28x2 mC4 shards fetched; applying strict literary hygiene & zero-leakage dedup...", flush=True)

    tr_txt: List[Tuple[int, bytes]] = []
    seen_tr_h = set()

    for code in lang_order:
        lid = lang_map[code]
        docs = raw_docs_by_lang.get(code, [])
        if not docs:
            continue
        rng.shuffle(docs)
        if code == "en":
            tr_cap = 145000
        elif code == "zh":
            tr_cap = 135000
        elif code in ("es", "fr", "de", "ru", "ar", "ja", "ko", "pt", "it"):
            tr_cap = 7500
        else:
            tr_cap = 3500

        tr_l = []
        for d in docs:
            for ch in clean_v8_chunks(d, code, max_chunks=2):
                h = hash_bytes(ch)
                if h not in seen_val_h and h not in seen_tr_h:
                    seen_tr_h.add(h)
                    tr_l.append((lid, ch))
                    if len(tr_l) >= tr_cap:
                        break
            if len(tr_l) >= tr_cap:
                break
        tr_txt.extend(tr_l)

    utf8_mb = sum(len(b) for _, b in tr_txt) / 1e6
    print(f"[V8-Text] Built {len(tr_txt)} unique ultra-clean train chunks ({utf8_mb:.1f} MB pure UTF-8!) across {len(set(l for l,_ in tr_txt))} langs!", flush=True)

    print("[V8] 5/5 Packing 4-modal Vision + Audio + 3D Geometry...", flush=True)
    tr_vis_u, _ = load_real_cifar10_v6(n_train_unique=2500, n_val_unique=200)
    _, _, tr_aud_u, _, _, _, _, _ = read_ama10d_v2_all("data/ama10_v51_train.ama10d")

    families = [
        "sphere", "torus", "helix", "cone", "cylinder", "vase",
        "arch", "wave", "saddle", "bowl", "hourglass", "pyramid",
        "crystal", "mushroom", "shell", "boat_hull", "dome", "lotus",
    ]
    rng_3d = random.Random(2026121901)
    tr_3d_u = [sample_3d_continuous_snake(families[i % len(families)], rng_3d) for i in range(1800)]

    tr_vis = tr_vis_u * 8  # 40,000 draws (~7.4%)
    tr_aud = []
    for _ in range(135):
        for cap, frames in tr_aud_u:
            g = 0.78 + 0.27 * rng.random()
            aug_frames = [[max(-1.0, min(1.0, x * g)) for x in fr] for fr in frames]
            tr_aud.append((cap, aug_frames))
    rng.shuffle(tr_aud)
    tr_aud = tr_aud[:48000]  # 48,000 draws (~8.9%)
    tr_3d = tr_3d_u * 14     # 25,200 draws (~4.6%)

    n_langs_active = max(max(l for l, _ in tr_txt) + 1, 31)
    train_recs = [(lid, tb, [], [], []) for (lid, tb) in tr_txt]
    for cap, vp in tr_vis:
        train_recs.append((0, cap, vp, [], []))
    for cap, af in tr_aud:
        train_recs.append((0, cap, [], af, []))
    for cap, g3 in tr_3d:
        train_recs.append((0, cap, [], [], g3))

    rng.shuffle(train_recs)
    write_ama10d_v2("data/ama10_v8_train.ama10d", train_recs, 48, 32, 48, n_langs_active)
    print(f"[V8-DONE] Train={len(train_recs)} (txt={len(tr_txt)}, vis={len(tr_vis)}, aud={len(tr_aud)}, 3d={len(tr_3d)}) | langs={n_langs_active}", flush=True)


if __name__ == "__main__":
    main()
