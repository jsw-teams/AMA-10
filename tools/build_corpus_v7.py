#!/usr/bin/env python3
"""
AMA-10 (2026.12.17) V7 High-Eloquence 31-Language + 4-Modal Clean Pretraining Corpus

Solves V6's 19 MB data-starvation & Epoch-2 overfitting ceiling (train=1.15 vs val=1.87 BPB):
  1. English Deep Reasoning, Empathy & Craft (~50K clean unique chunks, 100% label-free prose):
     - Partial streaming JSON array reader over teknium/OpenHermes-2.5 (~45 MB prefix)
     - OpenAssistant/oasst2 top-ranked English human dialogue
     - allenai/c4 English clean web prose (partial .json.gz stream)
  2. Chinese Literature, Philosophy, Reasoning & Warmth (~45K clean unique chunks):
     - Partial JSONL stream over YeungNLP/firefly-train-1.1M (~55 MB prefix)
     - shibing624/alpaca-zh (GPT-4 quality natural Chinese prose)
     - OpenAssistant/oasst2 Chinese human dialogue
  3. 29 Global Languages Clean Native Prose (~115K clean unique chunks, 3K-5K per language!):
     - Partial gzip streaming (zlib.decompressobj) over 28 verified allenai/c4/multilingual
       .json.gz shards + oasst2 multilingual conversations (31 languages total, ZERO noisy
       papluca e-commerce review snippets!).
  4. Balanced 4-Modal Continuous Streams:
     - Vision: 5,000 unique CIFAR-10 Raster Left+Top 50%-overlap views (20K train draws / 200 test_batch val)
     - Audio : 372 unique 75%-overlap LibriSpeech clips with smooth gain jitter (22K train draws / 66 disjoint val)
     - 3D Geo: 1,080 unique continuous-snake colored 3D objects across 18 families (12K train draws / 90 disjoint val)
  5. Strict Zero-Leakage Document-Level Split + SHA-256 Deduplication between Train and Val.
"""

import gzip
import hashlib
import json
import os
import random
import re
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Tuple

import requests

from build_corpus_v2 import hf_headers
from build_corpus_v4 import write_ama10d_v2
from build_corpus_v5 import sample_3d_continuous_snake, split_coherent_chunks
from build_corpus_v51 import read_ama10d_v2_all
from build_corpus_v6 import load_real_cifar10_v6


MC4_SHARDS = {
    "es": "multilingual/c4-es.tfrecord-00000-of-02048.json.gz",
    "fr": "multilingual/c4-fr.tfrecord-00000-of-02048.json.gz",
    "de": "multilingual/c4-de.tfrecord-00000-of-02048.json.gz",
    "ru": "multilingual/c4-ru.tfrecord-00000-of-04096.json.gz",
    "ar": "multilingual/c4-ar.tfrecord-00000-of-01024.json.gz",
    "ja": "multilingual/c4-ja.tfrecord-00000-of-01024.json.gz",
    "ko": "multilingual/c4-ko.tfrecord-00000-of-01024.json.gz",
    "pt": "multilingual/c4-pt.tfrecord-00000-of-01024.json.gz",
    "it": "multilingual/c4-it.tfrecord-00000-of-01024.json.gz",
    "nl": "multilingual/c4-nl.tfrecord-00000-of-01024.json.gz",
    "pl": "multilingual/c4-pl.tfrecord-00000-of-01024.json.gz",
    "tr": "multilingual/c4-tr.tfrecord-00000-of-01024.json.gz",
    "vi": "multilingual/c4-vi.tfrecord-00000-of-01024.json.gz",
    "id": "multilingual/c4-id.tfrecord-00000-of-01024.json.gz",
    "th": "multilingual/c4-th.tfrecord-00000-of-01024.json.gz",
    "hi": "multilingual/c4-hi.tfrecord-00000-of-01024.json.gz",
    "uk": "multilingual/c4-uk.tfrecord-00000-of-01024.json.gz",
    "cs": "multilingual/c4-cs.tfrecord-00000-of-01024.json.gz",
    "sv": "multilingual/c4-sv.tfrecord-00000-of-01024.json.gz",
    "fa": "multilingual/c4-fa.tfrecord-00000-of-01024.json.gz",
    "el": "multilingual/c4-el.tfrecord-00000-of-01024.json.gz",
    "ro": "multilingual/c4-ro.tfrecord-00000-of-01024.json.gz",
    "hu": "multilingual/c4-hu.tfrecord-00000-of-01024.json.gz",
    "bg": "multilingual/c4-bg.tfrecord-00000-of-01024.json.gz",
    "ur": "multilingual/c4-ur.tfrecord-00000-of-00128.json.gz",
    "sw": "multilingual/c4-sw.tfrecord-00000-of-00032.json.gz",
    "fi": "multilingual/c4-fi.tfrecord-00000-of-01024.json.gz",
    "da": "multilingual/c4-da.tfrecord-00000-of-01024.json.gz",
}

BAD_SUBSTRINGS = (
    "http://", "https://", "www.", "cookie", "privacy policy", "all rights reserved",
    "subscribe", "sign up", "javascript", "terms of service", "click here",
    "```", "function(", "SELECT ", "INSERT INTO", "Copyright", "©",
)


def is_clean_prose(text: str) -> bool:
    s = text.strip()
    if len(s) < 65:
        return False
    low = s.lower()
    for bad in BAD_SUBSTRINGS:
        if bad.lower() in low:
            return False
    # Reject noisy markup/table/digit-heavy garbage
    n_alpha = sum(1 for ch in s if ch.isalpha())
    if n_alpha < len(s) * 0.58:
        return False
    # Reject lines packed with pipes/brackets/tabs
    if s.count("|") > 2 or s.count("{") > 2 or s.count("\t") > 2:
        return False
    return True


def clean_paragraphs(text: str, max_chunks_per_doc: int = 2) -> List[bytes]:
    # Normalize excessive whitespace while preserving natural paragraph breaks
    text = re.sub(r"[ \t]+", " ", text.replace("\r\n", "\n")).strip()
    paras = [p.strip() for p in text.split("\n") if len(p.strip()) >= 65]
    good = []
    for p in paras:
        if is_clean_prose(p):
            for ch in split_coherent_chunks(p, 80, 485):
                good.append(ch)
                if len(good) >= max_chunks_per_doc:
                    return good
    return good


def stream_gzip_jsonl_texts(url: str, max_docs: int, max_comp_bytes: int = 8 * 1024 * 1024) -> List[str]:
    """Stream ONLY the prefix of a remote .json.gz shard via zlib streaming decompression."""
    hdr = hf_headers()
    docs: List[str] = []
    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
    buf = ""
    read_bytes = 0
    try:
        with requests.get(url, headers=hdr, stream=True, timeout=45) as r:
            r.raise_for_status()
            for chunk in r.iter_content(chunk_size=131072):
                if not chunk:
                    break
                read_bytes += len(chunk)
                try:
                    data = decomp.decompress(chunk)
                except zlib.error:
                    break
                buf += data.decode("utf-8", errors="ignore")
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        txt = obj.get("text", "")
                        if isinstance(txt, str) and len(txt) >= 120:
                            docs.append(txt)
                            if len(docs) >= max_docs:
                                return docs
                    except Exception:
                        pass
                if read_bytes >= max_comp_bytes:
                    break
    except Exception as e:
        print(f"  [WARN] Stream failed for {url}: {e}", flush=True)
    return docs


def stream_openhermes_en(max_docs: int = 18000, max_bytes: int = 55 * 1024 * 1024) -> List[str]:
    """Incrementally parse JSON objects from OpenHermes-2.5 array without downloading all 1.9 GB."""
    url = "https://huggingface.co/datasets/teknium/OpenHermes-2.5/resolve/main/openhermes2_5.json"
    hdr = hf_headers()
    dec = json.JSONDecoder()
    docs: List[str] = []
    buf = ""
    started = False
    read_bytes = 0
    try:
        with requests.get(url, headers=hdr, stream=True, timeout=60) as r:
            r.raise_for_status()
            for chunk in r.iter_content(chunk_size=262144):
                if not chunk:
                    break
                read_bytes += len(chunk)
                buf += chunk.decode("utf-8", errors="ignore")
                if not started:
                    idx = buf.find("[")
                    if idx < 0:
                        continue
                    buf = buf[idx + 1 :]
                    started = True
                pos = 0
                blen = len(buf)
                while pos < blen:
                    while pos < blen and buf[pos] in " \t\r\n,":
                        pos += 1
                    if pos >= blen or buf[pos] == "]":
                        break
                    try:
                        obj, end = dec.raw_decode(buf, pos)
                        pos = end
                        convs = obj.get("conversations", [])
                        q, a = "", ""
                        for turn in convs:
                            frm = turn.get("from", "")
                            val = str(turn.get("value", "")).strip()
                            if frm == "human" and not q:
                                q = val
                            elif frm == "gpt" and not a:
                                a = val
                        if a and is_clean_prose(a):
                            if q and 12 <= len(q) <= 180 and "```" not in q and "http" not in q.lower():
                                docs.append(f"{q}\n{a}")
                            else:
                                docs.append(a)
                            if len(docs) >= max_docs:
                                return docs
                    except json.JSONDecodeError:
                        break
                buf = buf[pos:]
                if read_bytes >= max_bytes:
                    break
    except Exception as e:
        print(f"  [WARN] OpenHermes stream stopped early: {e}", flush=True)
    return docs


def stream_firefly_zh(max_docs: int = 32000, max_bytes: int = 65 * 1024 * 1024) -> List[str]:
    """Stream YeungNLP/firefly-train-1.1M JSONL prefix for high-eloquence Chinese prose & dialogue."""
    url = "https://huggingface.co/datasets/YeungNLP/firefly-train-1.1M/resolve/main/firefly-train-1.1M.jsonl"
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
                        inp = str(obj.get("input", "")).strip()
                        tgt = str(obj.get("target", "")).strip()
                        if len(tgt) >= 50 and is_clean_prose(tgt):
                            if 8 <= len(inp) <= 140 and "```" not in inp:
                                docs.append(f"{inp}\n{tgt}")
                            else:
                                docs.append(tgt)
                            if len(docs) >= max_docs:
                                return docs
                    except Exception:
                        pass
                if read_bytes >= max_bytes:
                    break
    except Exception as e:
        print(f"  [WARN] Firefly stream stopped early: {e}", flush=True)
    return docs


def fetch_alpaca_zh(max_docs: int = 20000) -> List[str]:
    url = "https://huggingface.co/datasets/shibing624/alpaca-zh/resolve/main/alpaca_gpt4_data_zh.json"
    docs: List[str] = []
    try:
        r = requests.get(url, headers=hf_headers(), timeout=90)
        r.raise_for_status()
        rows = r.json()
        for obj in rows:
            ins = str(obj.get("instruction", "")).strip()
            inp = str(obj.get("input", "")).strip()
            out = str(obj.get("output", "")).strip()
            if len(out) >= 50 and is_clean_prose(out):
                q = f"{ins} {inp}".strip() if inp else ins
                if 8 <= len(q) <= 160 and "```" not in q:
                    docs.append(f"{q}\n{out}")
                else:
                    docs.append(out)
                if len(docs) >= max_docs:
                    break
    except Exception as e:
        print(f"  [WARN] alpaca-zh fetch failed: {e}", flush=True)
    return docs


def fetch_oasst2_by_lang() -> Dict[str, List[str]]:
    url = "https://huggingface.co/datasets/OpenAssistant/oasst2/resolve/main/2023-11-05_oasst2_ready.messages.jsonl.gz"
    docs_by_lang: Dict[str, List[str]] = defaultdict(list)
    try:
        r = requests.get(url, headers=hf_headers(), timeout=120)
        r.raise_for_status()
        raw_lines = gzip.decompress(r.content).decode("utf-8", errors="ignore").splitlines()
        rows = [json.loads(line) for line in raw_lines if line.strip()]
        by_id = {x["message_id"]: x for x in rows if x.get("message_id")}
        for x in rows:
            if x.get("role") != "assistant" or x.get("rank") not in (0, None):
                continue
            ans = str(x.get("text", "")).strip()
            if not is_clean_prose(ans):
                continue
            lang = str(x.get("lang", "en")).strip().lower()[:2]
            parent = by_id.get(x.get("parent_id"))
            if parent:
                q = str(parent.get("text", "")).strip()
                if 10 <= len(q) <= 180 and "```" not in q:
                    docs_by_lang[lang].append(f"{q}\n{ans}")
                    continue
            docs_by_lang[lang].append(ans)
    except Exception as e:
        print(f"  [WARN] OASST2 fetch failed: {e}", flush=True)
    return docs_by_lang


def build_3d_v7(n_train: int = 1080, n_val: int = 90):
    families = [
        "sphere", "torus", "helix", "cone", "cylinder", "vase",
        "arch", "wave", "saddle", "bowl", "hourglass", "pyramid",
        "crystal", "mushroom", "shell", "boat_hull", "dome", "lotus",
    ]
    rng_tr = random.Random(2026121701)
    rng_va = random.Random(2026121799)
    tr_3d = [sample_3d_continuous_snake(families[i % len(families)], rng_tr) for i in range(n_train)]
    va_3d = [sample_3d_continuous_snake(families[i % len(families)], rng_va) for i in range(n_val)]
    print(f"[V7-3D] Generated {len(tr_3d)} unique train + {len(va_3d)} disjoint val continuous-snake 3D objects", flush=True)
    return tr_3d, va_3d


def hash_bytes(b: bytes) -> bytes:
    return hashlib.sha256(b.strip()).digest()


def main():
    rng = random.Random(20261217)

    # Fixed canonical language ordering (31 languages!)
    lang_order = ["en", "zh"] + list(MC4_SHARDS.keys()) + ["ca"]
    lang_map = {code: idx for idx, code in enumerate(lang_order)}

    raw_docs_by_lang: Dict[str, List[str]] = defaultdict(list)

    print("[V7] 1/5 Streaming OpenHermes-2.5 (EN deep reasoning & warmth)...", flush=True)
    oh_en = stream_openhermes_en(max_docs=22000, max_bytes=60 * 1024 * 1024)
    raw_docs_by_lang["en"].extend(oh_en)
    print(f"      OpenHermes-2.5 EN docs: {len(oh_en)}", flush=True)

    print("[V7] 2/5 Streaming Firefly-1.1M + Alpaca-ZH (ZH literature & insight)...", flush=True)
    ff_zh = stream_firefly_zh(max_docs=32000, max_bytes=65 * 1024 * 1024)
    ap_zh = fetch_alpaca_zh(max_docs=22000)
    raw_docs_by_lang["zh"].extend(ff_zh)
    raw_docs_by_lang["zh"].extend(ap_zh)
    print(f"      Firefly ZH={len(ff_zh)}, Alpaca-ZH={len(ap_zh)}", flush=True)

    print("[V7] 3/5 Fetching OpenAssistant/oasst2 (warm multilingual human dialogues)...", flush=True)
    o2 = fetch_oasst2_by_lang()
    o2_tot = 0
    for lcode, dlist in o2.items():
        if lcode in lang_map:
            raw_docs_by_lang[lcode].extend(dlist)
            o2_tot += len(dlist)
    print(f"      OASST2 added {o2_tot} warm dialogues across {len(o2)} languages", flush=True)

    print("[V7] 4/5 Streaming clean allenai/c4 native prose across EN + 28 global languages (8x parallel)...", flush=True)
    en_c4 = stream_gzip_jsonl_texts(
        "https://huggingface.co/datasets/allenai/c4/resolve/main/en/c4-train.00000-of-01024.json.gz",
        max_docs=9000, max_comp_bytes=12 * 1024 * 1024
    )
    raw_docs_by_lang["en"].extend(en_c4)
    print(f"      mC4 en: {len(en_c4)} docs", flush=True)

    def _fetch_mc4(item):
        code, shard_path = item
        url = f"https://huggingface.co/datasets/allenai/c4/resolve/main/{shard_path}"
        return code, stream_gzip_jsonl_texts(url, max_docs=3200, max_comp_bytes=5 * 1024 * 1024)

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_fetch_mc4, it) for it in MC4_SHARDS.items()]
        for fut in as_completed(futs):
            code, docs = fut.result()
            raw_docs_by_lang[code].extend(docs)
            print(f"      mC4 {code}: {len(docs)} docs (total {code}={len(raw_docs_by_lang[code])})", flush=True)

    # Document-level strict zero-leakage split + chunking + SHA-256 deduplication
    tr_txt: List[Tuple[int, bytes]] = []
    va_txt: List[Tuple[int, bytes]] = []
    seen_val_h = set()
    seen_tr_h = set()

    for code in lang_order:
        lid = lang_map[code]
        docs = raw_docs_by_lang.get(code, [])
        if not docs:
            continue
        rng.shuffle(docs)
        # Hold out clean unseen validation documents first (strict document-level split)
        n_val_docs = 140 if code in ("en", "zh") else 45
        n_val_docs = min(n_val_docs, max(10, len(docs) // 10))
        va_docs = docs[:n_val_docs]
        tr_docs = docs[n_val_docs:]

        val_cap = 160 if code in ("en", "zh") else 40
        tr_cap  = 50000 if code == "en" else (45000 if code == "zh" else 3800)

        va_l = []
        for d in va_docs:
            for ch in clean_paragraphs(d, max_chunks_per_doc=2):
                h = hash_bytes(ch)
                if h not in seen_val_h:
                    seen_val_h.add(h)
                    va_l.append((lid, ch))
                    if len(va_l) >= val_cap:
                        break
            if len(va_l) >= val_cap:
                break

        tr_l = []
        for d in tr_docs:
            for ch in clean_paragraphs(d, max_chunks_per_doc=2):
                h = hash_bytes(ch)
                if h not in seen_val_h and h not in seen_tr_h:
                    seen_tr_h.add(h)
                    tr_l.append((lid, ch))
                    if len(tr_l) >= tr_cap:
                        break
            if len(tr_l) >= tr_cap:
                break

        tr_txt.extend(tr_l)
        va_txt.extend(va_l)

    print(f"[V7-Text] Built {len(tr_txt)} unique train chunks ({sum(len(b) for _,b in tr_txt)/1e6:.1f} MB UTF-8) "
          f"+ {len(va_txt)} strictly disjoint val chunks across {len(set(l for l,_ in va_txt))} languages!", flush=True)

    # 5. Load Vision (5,000 Raster Left+Top CIFAR-10 views), Audio (75%-overlap LibriSpeech), 3D (1,080 objects)
    print("[V7] 5/5 Packing 4-modal Vision + Audio + 3D Geometry...", flush=True)
    tr_vis_u, va_vis = load_real_cifar10_v6(n_train_unique=2500, n_val_unique=200)
    _, _, tr_aud_u, _, pv, pa, p3d, _ = read_ama10d_v2_all("data/ama10_v51_train.ama10d")
    _, _, va_aud,   _, _,  _,  _,   _ = read_ama10d_v2_all("data/ama10_v51_val.ama10d")
    tr_3d_u, va_3d = build_3d_v7(n_train=1080, n_val=90)

    # Balanced continuous draw shares (~8% Vision, ~9% Audio with gain jitter, ~5% 3D)
    tr_vis = tr_vis_u * 4  # 20,000 draws (~7.8%)
    tr_aud = []
    for rep in range(60):
        for cap, frames in tr_aud_u:
            g = 0.78 + 0.27 * rng.random()
            aug_frames = [[max(-1.0, min(1.0, x * g)) for x in fr] for fr in frames]
            tr_aud.append((cap, aug_frames))
    # Cap audio draws cleanly to ~22,000 (~8.5%)
    rng.shuffle(tr_aud)
    tr_aud = tr_aud[:22000]

    tr_3d = tr_3d_u * 11  # 11,880 draws (~4.6%)

    n_langs_active = max(max(l for l, _ in tr_txt + va_txt) + 1, 31)
    train_recs = [(lid, tb, [], [], []) for (lid, tb) in tr_txt]
    for cap, vp in tr_vis:
        train_recs.append((0, cap, vp, [], []))
    for cap, af in tr_aud:
        train_recs.append((0, cap, [], af, []))
    for cap, g3 in tr_3d:
        train_recs.append((0, cap, [], [], g3))

    val_recs = [(lid, tb, [], [], []) for (lid, tb) in va_txt]
    for cap, vp in va_vis:
        val_recs.append((0, cap, vp, [], []))
    for cap, af in va_aud:
        val_recs.append((0, cap, [], af, []))
    for cap, g3 in va_3d:
        val_recs.append((0, cap, [], [], g3))

    rng.shuffle(train_recs)
    rng.shuffle(val_recs)

    write_ama10d_v2("data/ama10_v7_train.ama10d", train_recs, 48, 32, 48, n_langs_active)
    write_ama10d_v2("data/ama10_v7_val.ama10d",   val_recs,   48, 32, 48, n_langs_active)

    print(f"[V7-DONE] Train={len(train_recs)} (txt={len(tr_txt)}, vis={len(tr_vis)}, aud={len(tr_aud)}, 3d={len(tr_3d)}) | "
          f"Val={len(val_recs)} (txt={len(va_txt)}, vis={len(va_vis)}, aud={len(va_aud)}, 3d={len(va_3d)}) | langs={n_langs_active}", flush=True)


if __name__ == "__main__":
    main()
