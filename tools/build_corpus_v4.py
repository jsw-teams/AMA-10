#!/usr/bin/env python3
"""
AMA-10 (2026.12.12) V4 Eloquent Multilingual + Native 3D + Vision + Audio (.ama10d v2) Corpus Compiler

Directly targets the two core gaps identified in 2026.12.11:
  1. Comprehension & Expressiveness (Warmth, Insight, Depth, Coherence):
     - OpenAssistant/oasst1: authentic human-written warm, nuanced, insightful multi-turn prose across
       languages (parent prompt + '\\n' + top-ranked human response, 100% label-free, ZERO tags!).
     - wikimedia/wikipedia: deep, grammatical encyclopedic essays across 15 world languages
       (zh, en, ja, fr, es, de, ru, ar, it, pt, nl, pl, tr, vi, hi).
     - Filtered eloquent Chinese & English essays (alpaca-zh / dolly-15k stripped of dry numbered
       bullet spam, keeping coherent multi-sentence thought & narrative).
     - Light balanced 20-language tail (papluca) so all 20 world languages remain covered.
  2. Native 3D Geometry Modality (P3d = 48 = 8 Morton Z-ordered (x,y,z,r,g,b) points x 16 patches = 128 pts):
     - 18 distinct 3D semantic object families with smooth directional shading, random 3D poses/scales/palettes,
       3D Morton Z-order spatial sorting, and strictly disjoint train (360) vs held-out val (60) objects!
  3. Existing high-fidelity Boustrophedon 4x4 Vision (CIFAR-10) & 50%-Overlapped Contiguous Speech (LibriSpeech).
"""

import concurrent.futures
import csv
import io
import json
import math
import os
import random
import re
import struct
import sys
import time
from collections import defaultdict
from typing import Dict, List, Tuple

import requests

from build_corpus_v2 import hf_headers, fetch_hf_rows, pack_documents

WIKI_LANGS = [
    ("en", 0), ("zh", 1), ("ja", 2), ("fr", 3), ("es", 4),
    ("de", 5), ("ru", 6), ("ar", 7), ("it", 8), ("pt", 9),
    ("nl", 10), ("pl", 11), ("tr", 12), ("vi", 13), ("hi", 14),
]


def read_v3_media(path: str):
    """Load already-verified Boustrophedon 4x4 Vision and 50%-overlapped LibriSpeech Audio from V3 shard."""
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
            if ver >= 2:
                n3 = struct.unpack("<H", f.read(2))[0]
                if n3 > 0:
                    f.read(4 * 48 * n3)
            if nv == 16:
                key = (tb, round(vp[0][0], 4), round(vp[15][0], 4))
                if key not in seen_v:
                    seen_v.add(key)
                    vis_recs.append((tb, vp))
            if na == 16:
                key = (tb, round(af[0][0], 4), round(af[15][0], 4))
                if key not in seen_a:
                    seen_a.add(key)
                    aud_recs.append((tb, af))
    return vis_recs, aud_recs, pv, pa


def is_eloquent_prose(text: str) -> bool:
    """Filter out robotic bullet lists, raw URLs, code dumps, and ultra-dry boilerplate."""
    s = text.strip()
    if len(s) < 60:
        return False
    # Reject heavy numbered listicle spam ("1. ... 2. ... 3. ...")
    if ("1." in s and "2." in s and "3." in s):
        return False
    if s.count("\n- ") >= 3 or s.count("\n* ") >= 3:
        return False
    if "http://" in s or "https://" in s or "```" in s:
        return False
    return True


def fetch_oasst1_label_free(lang_map: Dict[str, int], max_rows: int = 8000) -> Tuple[List[Tuple[int, bytes]], List[Tuple[int, bytes]]]:
    """Pull warm, human-written, insightful Q&A pairs from OpenAssistant/oasst1 (100% label-free)."""
    offsets = list(range(0, max_rows, 100))

    def _pull(off: int):
        try:
            return fetch_hf_rows("OpenAssistant/oasst1", "default", "train", off, 100)
        except Exception:
            return []

    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for chunk in ex.map(_pull, offsets):
            rows.extend(chunk)

    by_id = {}
    for r in rows:
        mid = r.get("message_id")
        if mid:
            by_id[mid] = r

    docs_by_lang = defaultdict(list)
    for r in rows:
        if r.get("role") != "assistant":
            continue
        if r.get("rank") not in (0, None):
            continue
        ans = str(r.get("text", "")).strip()
        if not is_eloquent_prose(ans):
            continue
        pid = r.get("parent_id")
        parent = by_id.get(pid) if pid else None
        lang = str(r.get("lang", "en")).strip().lower()[:2]
        if parent:
            q = str(parent.get("text", "")).strip()
            if len(q) >= 10 and "```" not in q:
                # Natural label-free turn separation via single newline (paired with Out-of-Band Role Channel!)
                docs_by_lang[lang].append(f"{q}\n{ans}")
            else:
                docs_by_lang[lang].append(ans)
        else:
            docs_by_lang[lang].append(ans)

    tr_blocks, va_blocks = [], []
    rng = random.Random(20261212)
    for lang, docs in docs_by_lang.items():
        if lang not in lang_map:
            lang_map[lang] = len(lang_map)
        lid = lang_map[lang]
        rng.shuffle(docs)
        cut = max(1, int(len(docs) * 0.93))
        tr_blocks.extend(pack_documents(docs[:cut], lid, 235, 3500))
        va_blocks.extend(pack_documents(docs[cut:], lid, 235, 160))

    print(f"[V4-OASST1] Human-written warm dialogue blocks: train={len(tr_blocks)}, val={len(va_blocks)} "
          f"across {len(docs_by_lang)} langs", flush=True)
    return tr_blocks, va_blocks


def clean_wiki_text(raw: str) -> str:
    # Keep rich opening & narrative paragraphs, strip short headings/stubs
    paras = [p.strip() for p in raw.split("\n\n") if len(p.strip()) >= 90]
    cleaned = []
    for p in paras[:4]:
        p = re.sub(r"\s+", " ", p).strip()
        if len(p) >= 80 and "http" not in p:
            cleaned.append(p)
    return "\n".join(cleaned)


def fetch_multilingual_wikipedia(lang_map: Dict[str, int]) -> Tuple[List[Tuple[int, bytes]], List[Tuple[int, bytes]]]:
    """Pull rich, coherent encyclopedic essays across 15 world languages from wikimedia/wikipedia."""
    tr_blocks, va_blocks = [], []

    def _fetch_lang(code_lid):
        code, lid = code_lid
        cfg = f"20231101.{code}"
        # More depth for zh, en, ja, fr, es, de, ru, ar; balanced essays for others
        n_pages = 300 if code in ("zh", "en") else (150 if code in ("ja", "fr", "es", "de", "ru", "ar") else 100)
        docs = []
        for off in range(0, n_pages, 50):
            try:
                rows = fetch_hf_rows("wikimedia/wikipedia", cfg, "train", off, 50)
                for r in rows:
                    t = clean_wiki_text(str(r.get("text", "")))
                    if len(t) >= 120:
                        docs.append(t)
            except Exception:
                break
        if not docs:
            return code, [], []
        cut = max(1, int(len(docs) * 0.92))
        cap_tr = 1600 if code in ("zh", "en") else (500 if code in ("ja", "fr", "es", "de", "ru", "ar") else 250)
        cap_va = 90 if code in ("zh", "en") else 45
        return code, pack_documents(docs[:cut], lid, 235, cap_tr), pack_documents(docs[cut:], lid, 235, cap_va)

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        for code, tb, vb in ex.map(_fetch_lang, WIKI_LANGS):
            tr_blocks.extend(tb)
            va_blocks.extend(vb)

    print(f"[V4-Wikipedia] 15-lang rich encyclopedic prose: train={len(tr_blocks)}, val={len(va_blocks)}", flush=True)
    return tr_blocks, va_blocks


def fetch_eloquent_zh_en(max_zh: int = 8000, max_en: int = 8000):
    """Pull cohesive, non-listicle Chinese & English essays and explanations."""
    zh_docs, en_docs = [], []
    try:
        r = requests.get("https://huggingface.co/datasets/shibing624/alpaca-zh/resolve/main/alpaca_gpt4_data_zh.json",
                         headers=hf_headers(), timeout=60)
        r.raise_for_status()
        for row in r.json():
            ins = str(row.get("instruction", "")).strip()
            ans = str(row.get("output", "")).strip()
            if is_eloquent_prose(ans):
                zh_docs.append(f"{ins}\n{ans}" if ins else ans)
    except Exception as e:
        print(f"[V4-ZH] Warning: {e}", file=sys.stderr)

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
            if is_eloquent_prose(ctx):
                en_docs.append(ctx)
            if is_eloquent_prose(ans):
                en_docs.append(f"{ins}\n{ans}" if ins else ans)
    except Exception as e:
        print(f"[V4-EN] Warning: {e}", file=sys.stderr)

    rng = random.Random(20261212)
    rng.shuffle(zh_docs)
    rng.shuffle(en_docs)
    zc = int(len(zh_docs) * 0.94)
    ec = int(len(en_docs) * 0.94)
    zh_tr = pack_documents(zh_docs[:zc], 1, 235, max_zh)
    zh_va = pack_documents(zh_docs[zc:], 1, 235, 320)
    en_tr = pack_documents(en_docs[:ec], 0, 235, max_en)
    en_va = pack_documents(en_docs[ec:], 0, 235, 320)
    print(f"[V4-Eloquent-ZH/EN] ZH tr={len(zh_tr)} va={len(zh_va)} | EN tr={len(en_tr)} va={len(en_va)}", flush=True)
    return zh_tr + en_tr, zh_va + en_va


def fetch_20lang_tail(lang_map: Dict[str, int]):
    """Keep all 20 world languages covered (light weight so rich prose dominates)."""
    def _load(split_file: str, cap: int):
        url = f"https://huggingface.co/datasets/papluca/language-identification/resolve/main/{split_file}"
        r = requests.get(url, headers=hf_headers(), timeout=60)
        r.raise_for_status()
        by_lang = defaultdict(list)
        for row in csv.DictReader(io.StringIO(r.content.decode("utf-8", errors="ignore"))):
            lang = str(row.get("labels", "unk")).strip()
            txt = str(row.get("text", "")).strip()
            if len(txt) >= 30:
                by_lang[lang].append(txt)
        blocks = []
        for lang, sents in by_lang.items():
            if lang not in lang_map:
                lang_map[lang] = len(lang_map)
            blocks.extend(pack_documents(sents, lang_map[lang], 235, cap))
        return blocks

    tr = _load("train.csv", 180)
    va = _load("test.csv", 35)
    print(f"[V4-20Lang-Tail] train={len(tr)}, val={len(va)} across {len(lang_map)} langs", flush=True)
    return tr, va


# ---------------- Native 3D Colored Point-Cloud Generator (Morton Z-Order, 18 Families) ----------------

def morton3d(x: float, y: float, z: float) -> int:
    """Interleave 5-bit quantized (x,y,z) coordinates into 15-bit 3D Morton Z-order curve."""
    qx = max(0, min(31, int((x + 1.0) * 15.5)))
    qy = max(0, min(31, int((y + 1.0) * 15.5)))
    qz = max(0, min(31, int((z + 1.0) * 15.5)))
    code = 0
    for b in range(5):
        code |= ((qx >> b) & 1) << (3 * b)
        code |= ((qy >> b) & 1) << (3 * b + 1)
        code |= ((qz >> b) & 1) << (3 * b + 2)
    return code


def rotate_3d(x: float, y: float, z: float, yaw: float, pitch: float, roll: float):
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    # Yaw around Y
    x1 = x * cy + z * sy
    z1 = -x * sy + z * cy
    y1 = y
    # Pitch around X
    y2 = y1 * cp - z1 * sp
    z2 = y1 * sp + z1 * cp
    x2 = x1
    # Roll around Z
    x3 = x2 * cr - y2 * sr
    y3 = x2 * sr + y2 * cr
    return x3, y3, z2


def shade_color(base_rgb: Tuple[float, float, float], nx: float, ny: float, nz: float) -> Tuple[float, float, float]:
    """Soft directional + ambient shading mapped cleanly to [-1, 1] for visually rich 3D point clouds."""
    ln = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    dot = max(0.0, (nx / ln) * 0.45 + (ny / ln) * 0.78 + (nz / ln) * 0.43)
    lit = 0.42 + 0.58 * dot
    return (
        max(-1.0, min(1.0, base_rgb[0] * lit * 2.0 - 1.0)),
        max(-1.0, min(1.0, base_rgb[1] * lit * 2.0 - 1.0)),
        max(-1.0, min(1.0, base_rgb[2] * lit * 2.0 - 1.0)),
    )


def sample_3d_object(family: str, rng: random.Random, n_pts: int = 128) -> Tuple[bytes, List[List[float]]]:
    """Generate a smooth 128-point colored 3D object sorted in 3D Morton Z-order (16 patches x 8 pts x 6)."""
    palettes = [
        ("cobalt blue", (0.20, 0.48, 0.92)),
        ("warm terracotta", (0.86, 0.42, 0.25)),
        ("emerald jade", (0.18, 0.76, 0.48)),
        ("golden amber", (0.92, 0.72, 0.22)),
        ("ivory marble", (0.88, 0.86, 0.82)),
        ("crimson coral", (0.88, 0.24, 0.34)),
        ("violet amethyst", (0.62, 0.34, 0.86)),
        ("turquoise ocean", (0.16, 0.76, 0.82)),
    ]
    cname, cbase = rng.choice(palettes)
    c2name, c2 = rng.choice(palettes)
    pts = []

    if family == "sphere":
        rad = rng.uniform(0.65, 0.90)
        sx, sy, sz = rng.uniform(0.85, 1.15), rng.uniform(0.85, 1.15), rng.uniform(0.85, 1.15)
        ga = math.pi * (3.0 - math.sqrt(5.0))
        for k in range(n_pts):
            y = 1.0 - (2.0 * k + 1.0) / n_pts
            r_ring = math.sqrt(max(0.0, 1.0 - y * y))
            th = ga * k
            x, z = math.cos(th) * r_ring, math.sin(th) * r_ring
            mix = 0.5 + 0.5 * y
            rgb = (cbase[0] * mix + c2[0] * (1 - mix), cbase[1] * mix + c2[1] * (1 - mix), cbase[2] * mix + c2[2] * (1 - mix))
            pts.append((x * rad * sx, y * rad * sy, z * rad * sz, *shade_color(rgb, x, y, z)))
        desc = f"A smooth three-dimensional {cname} sphere blending softly into {c2name} across its curved surface."

    elif family == "torus":
        R = rng.uniform(0.52, 0.66)
        r = rng.uniform(0.18, 0.28)
        nu, nv = 16, 8
        for iu in range(nu):
            u = 2.0 * math.pi * iu / nu
            for iv in range(nv):
                v = 2.0 * math.pi * iv / nv
                x = (R + r * math.cos(v)) * math.cos(u)
                z = (R + r * math.cos(v)) * math.sin(u)
                y = r * math.sin(v)
                nx, ny, nz = math.cos(v) * math.cos(u), math.sin(v), math.cos(v) * math.sin(u)
                pts.append((x, y, z, *shade_color(cbase, nx, ny, nz)))
        desc = f"A three-dimensional {cname} torus ring with smooth circular curvature and soft metallic highlights."

    elif family == "helix":
        turns = rng.uniform(1.8, 2.8)
        rad = rng.uniform(0.38, 0.58)
        for k in range(n_pts):
            strand = k % 2
            t = (k // 2) / (n_pts // 2 - 1)
            ang = 2.0 * math.pi * turns * t + strand * math.pi
            x = rad * math.cos(ang)
            z = rad * math.sin(ang)
            y = -0.82 + 1.64 * t
            col = cbase if strand == 0 else c2
            pts.append((x, y, z, *shade_color(col, math.cos(ang), 0.3, math.sin(ang))))
        desc = f"A sculptural three-dimensional double helix intertwining {cname} and {c2name} spirals upward."

    elif family == "cone":
        rad = rng.uniform(0.55, 0.80)
        h = rng.uniform(1.2, 1.55)
        for k in range(n_pts):
            t = k / (n_pts - 1)
            ang = 2.0 * math.pi * (k * 0.6180339887 * 7.0)
            rr = rad * (1.0 - t)
            x, z, y = rr * math.cos(ang), rr * math.sin(ang), -0.5 * h + h * t
            col = (0.94, 0.95, 0.98) if t > 0.72 else cbase
            pts.append((x, y, z, *shade_color(col, math.cos(ang), 0.6, math.sin(ang))))
        desc = f"A conical three-dimensional mountain peak in {cname} rising to a bright snow-dusted summit."

    elif family == "pyramid":
        base = rng.uniform(0.65, 0.85)
        h = rng.uniform(1.1, 1.45)
        for k in range(n_pts):
            face = k % 4
            idx = k // 4
            row = int(math.sqrt(idx))
            t = min(1.0, (idx / 31.0))
            u = ((idx * 7) % 11) / 10.0
            s = base * (1.0 - t)
            y = -0.5 * h + h * t
            if face == 0:
                x, z, nx, nz = -s + 2 * s * u, s, 0.0, 1.0
            elif face == 1:
                x, z, nx, nz = s, s - 2 * s * u, 1.0, 0.0
            elif face == 2:
                x, z, nx, nz = s - 2 * s * u, -s, 0.0, -1.0
            else:
                x, z, nx, nz = -s, -s + 2 * s * u, -1.0, 0.0
            pts.append((x, y, z, *shade_color(cbase, nx, 0.5, nz)))
        desc = f"A stepped four-sided three-dimensional {cname} pyramid with crisp angled faces."

    elif family == "cylinder":
        rad = rng.uniform(0.36, 0.54)
        h = rng.uniform(1.2, 1.6)
        nr, na = 8, 16
        for ir in range(nr):
            y = -0.5 * h + h * ir / (nr - 1)
            for ia in range(na):
                a = 2.0 * math.pi * ia / na
                x, z = rad * math.cos(a), rad * math.sin(a)
                pts.append((x, y, z, *shade_color(cbase, math.cos(a), 0.2, math.sin(a))))
        desc = f"An upright cylindrical {cname} architectural column rising smoothly along the vertical axis."

    elif family == "arch":
        span = rng.uniform(0.75, 0.90)
        h = rng.uniform(0.65, 0.85)
        depth = rng.uniform(0.22, 0.34)
        for k in range(n_pts):
            t = (k // 4) / 31.0
            ang = math.pi * t
            d_off = ((k % 4) / 3.0 - 0.5) * 2.0 * depth
            thick = 0.14 if (k % 2 == 0) else 0.0
            x = (span - thick) * math.cos(ang)
            y = (h - thick) * math.sin(ang) - 0.35
            z = d_off
            pts.append((x, y, z, *shade_color(cbase, math.cos(ang), math.sin(ang), 0.3)))
        desc = f"A graceful three-dimensional {cname} stone arch bridge curving smoothly over open space."

    elif family == "chair":
        # Seat (48 pts), backrest (48 pts), 4 legs (32 pts)
        for k in range(48):
            ix, iz = k % 8, k // 8
            x = -0.45 + 0.90 * ix / 7.0
            z = -0.45 + 0.90 * iz / 5.0
            pts.append((x, -0.05, z, *shade_color(cbase, 0.0, 1.0, 0.2)))
        for k in range(48):
            ix, iy = k % 8, k // 8
            x = -0.45 + 0.90 * ix / 7.0
            y = -0.05 + 0.85 * iy / 5.0
            pts.append((x, y, -0.45, *shade_color(c2, 0.0, 0.2, 1.0)))
        corners = [(-0.42, -0.42), (0.42, -0.42), (-0.42, 0.42), (0.42, 0.42)]
        for cx, cz in corners:
            for j in range(8):
                y = -0.08 - 0.72 * j / 7.0
                pts.append((cx, y, cz, *shade_color((0.55, 0.36, 0.20), cx, 0.1, cz)))
        desc = f"A handcrafted three-dimensional wooden chair with a {cname} seat, {c2name} backrest, and four sturdy legs."

    elif family == "table":
        # Tabletop (80 pts) + 4 legs (48 pts)
        for k in range(80):
            ix, iz = k % 10, k // 10
            x = -0.75 + 1.50 * ix / 9.0
            z = -0.50 + 1.00 * iz / 7.0
            pts.append((x, 0.28, z, *shade_color(cbase, 0.0, 1.0, 0.1)))
        for cx, cz in [(-0.68, -0.44), (0.68, -0.44), (-0.68, 0.44), (0.68, 0.44)]:
            for j in range(12):
                y = 0.25 - 0.95 * j / 11.0
                pts.append((cx, y, cz, *shade_color(c2, cx, 0.1, cz)))
        desc = f"A minimalist three-dimensional {cname} dining table supported by four slender {c2name} legs."

    elif family == "airplane":
        # Fuselage (48), swept wings (56), tail (24)
        for k in range(48):
            t = k / 47.0
            z = -0.88 + 1.76 * t
            r = 0.13 * math.sin(math.pi * max(0.05, min(0.95, t)))
            a = k * 1.9
            pts.append((r * math.cos(a), r * math.sin(a), z, *shade_color(cbase, math.cos(a), math.sin(a), 0.2)))
        for k in range(56):
            side = -1.0 if k < 28 else 1.0
            j = k % 28
            u, v = (j // 4) / 6.0, (j % 4) / 3.0
            x = side * (0.10 + 0.78 * u)
            z = -0.05 - 0.35 * u + 0.22 * v
            pts.append((x, 0.0, z, *shade_color(c2, 0.0, 1.0, 0.1)))
        for k in range(24):
            if k < 12:
                y = 0.05 + 0.38 * (k / 11.0)
                z = -0.68 - 0.18 * (k / 11.0)
                pts.append((0.0, y, z, *shade_color(c2, 1.0, 0.2, 0.0)))
            else:
                x = -0.32 + 0.64 * ((k - 12) / 11.0)
                pts.append((x, 0.04, -0.78, *shade_color(c2, 0.0, 1.0, 0.0)))
        desc = f"A sleek three-dimensional {cname} airplane with swept {c2name} wings and a raised vertical tailfin."

    elif family == "sailboat":
        # Curved hull (64), mast (16), triangular sail (48)
        for k in range(64):
            u = (k // 8) / 7.0
            v = (k % 8) / 7.0
            z = -0.80 + 1.60 * u
            w = 0.36 * math.sin(math.pi * u)
            ang = math.pi * v
            x = w * math.cos(ang)
            y = -0.25 - 0.28 * math.sin(ang)
            pts.append((x, y, z, *shade_color(cbase, math.cos(ang), -math.sin(ang), 0.1)))
        for k in range(16):
            y = -0.22 + 1.02 * (k / 15.0)
            pts.append((0.0, y, 0.05, *shade_color((0.55, 0.38, 0.22), 0.5, 0.5, 0.5)))
        for k in range(48):
            row = k // 6
            col = k % 6
            t = row / 7.0
            y = -0.10 + 0.88 * t
            z = 0.05 - 0.65 * (1.0 - t) * (col / 5.0)
            x = 0.10 * math.sin(math.pi * (col / 5.0))
            pts.append((x, y, z, *shade_color((0.95, 0.94, 0.90), 1.0, 0.3, 0.2)))
        desc = f"A classic three-dimensional {cname} sailboat with a curved wooden hull and a billowing white triangular sail."

    elif family == "house":
        # Walls (64), pitched roof (64)
        for k in range(64):
            wall = k // 16
            j = k % 16
            u, v = (j % 4) / 3.0, (j // 4) / 3.0
            y = -0.60 + 0.72 * v
            if wall == 0:
                x, z, nx, nz = -0.55 + 1.10 * u, 0.55, 0.0, 1.0
            elif wall == 1:
                x, z, nx, nz = 0.55, 0.55 - 1.10 * u, 1.0, 0.0
            elif wall == 2:
                x, z, nx, nz = 0.55 - 1.10 * u, -0.55, 0.0, -1.0
            else:
                x, z, nx, nz = -0.55, -0.55 + 1.10 * u, -1.0, 0.0
            pts.append((x, y, z, *shade_color(cbase, nx, 0.2, nz)))
        for k in range(64):
            side = -1.0 if k < 32 else 1.0
            j = k % 32
            u, v = (j // 4) / 7.0, (j % 4) / 3.0
            z = -0.62 + 1.24 * u
            x = side * 0.62 * (1.0 - v)
            y = 0.12 + 0.58 * v
            pts.append((x, y, z, *shade_color(c2, side * 0.7, 0.7, 0.0)))
        desc = f"A cozy three-dimensional cottage with {cname} walls and a steep pitched {c2name} roof."

    elif family == "tree":
        # Trunk (32) + layered canopy (96)
        for k in range(32):
            t = (k // 4) / 7.0
            a = 2.0 * math.pi * (k % 4) / 4.0
            r = 0.14 * (1.0 - 0.3 * t)
            pts.append((r * math.cos(a), -0.85 + 0.85 * t, r * math.sin(a),
                        *shade_color((0.48, 0.30, 0.16), math.cos(a), 0.1, math.sin(a))))
        ga = math.pi * (3.0 - math.sqrt(5.0))
        leaf_col = rng.choice([(0.16, 0.68, 0.28), (0.24, 0.76, 0.34), (0.85, 0.45, 0.16)])
        for k in range(96):
            y0 = 1.0 - (2.0 * k + 1.0) / 96.0
            rr = math.sqrt(max(0.0, 1.0 - y0 * y0))
            th = ga * k
            rad = 0.56 * (0.90 + 0.15 * math.sin(th * 3.0))
            x, y, z = rad * rr * math.cos(th), 0.32 + 0.52 * y0, rad * rr * math.sin(th)
            pts.append((x, y, z, *shade_color(leaf_col, rr * math.cos(th), y0, rr * math.sin(th))))
        desc = "A three-dimensional broadleaf tree with a warm brown trunk supporting a lush rounded canopy of foliage."

    elif family == "vase":
        # Lathed ceramic vase / chalice (16 rings x 8 angles)
        for ir in range(16):
            t = ir / 15.0
            y = -0.78 + 1.56 * t
            rad = 0.24 + 0.28 * math.sin(math.pi * t) + 0.14 * math.sin(2.5 * math.pi * t)
            rad = max(0.14, rad)
            for ia in range(8):
                a = 2.0 * math.pi * ia / 8.0
                x, z = rad * math.cos(a), rad * math.sin(a)
                col = (cbase[0] * (1 - t) + c2[0] * t, cbase[1] * (1 - t) + c2[1] * t, cbase[2] * (1 - t) + c2[2] * t)
                pts.append((x, y, z, *shade_color(col, math.cos(a), 0.3, math.sin(a))))
        desc = f"An artisan lathed three-dimensional ceramic vase transitioning from {cname} to {c2name} glaze."

    elif family == "wave":
        freq = rng.uniform(2.5, 4.2)
        amp = rng.uniform(0.24, 0.42)
        for ix in range(16):
            x = -0.82 + 1.64 * ix / 15.0
            for iz in range(8):
                z = -0.82 + 1.64 * iz / 7.0
                r = math.sqrt(x * x + z * z)
                y = amp * math.cos(freq * r) * math.exp(-0.55 * r * r)
                col = (cbase[0] * (0.5 + y), cbase[1] * (0.5 + y), cbase[2] * (0.5 + y))
                col = (max(0.1, min(0.95, col[0])), max(0.1, min(0.95, col[1])), max(0.1, min(0.95, col[2])))
                pts.append((x, y, z, *shade_color(col, -x * 0.5, 1.0, -z * 0.5)))
        desc = f"A rippling three-dimensional {cname} wave terrain surface radiating outward in smooth concentric crests."

    elif family == "crystal":
        # Faceted octahedron crystal cluster
        verts = [(0, 0.85, 0), (0, -0.85, 0), (0.65, 0, 0), (-0.65, 0, 0), (0, 0, 0.65), (0, 0, -0.65)]
        faces = [
            (0, 2, 4), (0, 4, 3), (0, 3, 5), (0, 5, 2),
            (1, 4, 2), (1, 3, 4), (1, 5, 3), (1, 2, 5),
        ]
        for fi, (a, b, c) in enumerate(faces):
            va, vb, vc = verts[a], verts[b], verts[c]
            for j in range(16):
                u = (j // 4) / 4.0 + 0.08
                v = (j % 4) / 4.0 + 0.08
                if u + v > 0.96:
                    u, v = 1.0 - u, 1.0 - v
                w = max(0.0, 1.0 - u - v)
                x = va[0] * u + vb[0] * v + vc[0] * w
                y = va[1] * u + vb[1] * v + vc[1] * w
                z = va[2] * u + vb[2] * v + vc[2] * w
                pts.append((x, y, z, *shade_color(cbase if fi < 4 else c2, x, y, z)))
        desc = f"A faceted three-dimensional {cname} octahedron crystal reflecting crisp light across eight triangular planes."

    elif family == "car":
        # Lower chassis (72), cabin (40), 4 wheel clusters (16)
        for k in range(72):
            ix, iz = k % 6, k // 6
            x = -0.42 + 0.84 * ix / 5.0
            z = -0.85 + 1.70 * iz / 11.0
            y = -0.18 if (k % 2 == 0) else 0.08
            pts.append((x, y, z, *shade_color(cbase, 0.2 * x, 0.9, 0.2 * z)))
        for k in range(40):
            ix, iz = k % 5, k // 5
            x = -0.34 + 0.68 * ix / 4.0
            z = -0.38 + 0.72 * iz / 7.0
            y = 0.34
            pts.append((x, y, z, *shade_color((0.72, 0.85, 0.96), 0.0, 1.0, 0.2)))
        for wx, wz in [(-0.44, -0.52), (0.44, -0.52), (-0.44, 0.52), (0.44, 0.52)]:
            for j in range(4):
                a = 2.0 * math.pi * j / 4.0
                pts.append((wx, -0.26 + 0.12 * math.sin(a), wz + 0.12 * math.cos(a),
                            *shade_color((0.18, 0.18, 0.20), wx, 0.2, 0.2)))
        desc = f"A streamlined three-dimensional {cname} automobile with a panoramic tinted cabin and four dark wheels."

    else:  # lotus / flower
        n_petals = 8
        for p in range(n_petals):
            base_ang = 2.0 * math.pi * p / n_petals
            for j in range(16):
                t = (j // 2) / 7.0
                side = -1.0 if (j % 2 == 0) else 1.0
                r = 0.12 + 0.72 * t
                spread = side * 0.26 * math.sin(math.pi * t)
                ang = base_ang + spread
                y = -0.25 + 0.55 * math.sin(0.85 * math.pi * t)
                col = (0.95, 0.82, 0.24) if t < 0.2 else cbase
                pts.append((r * math.cos(ang), y, r * math.sin(ang), *shade_color(col, math.cos(ang), 0.7, math.sin(ang))))
        desc = f"A blooming three-dimensional {cname} lotus flower with eight curved petals opening around a golden center."

    # Random smooth 3D pose (Euler rotation + gentle scale)
    yaw = rng.uniform(-math.pi, math.pi)
    pitch = rng.uniform(-0.45, 0.45)
    roll = rng.uniform(-0.25, 0.25)
    sc = rng.uniform(0.88, 1.02)
    rot_pts = []
    for (x, y, z, cr, cg, cb) in pts[:n_pts]:
        rx, ry, rz = rotate_3d(x * sc, y * sc, z * sc, yaw, pitch, roll)
        rx = max(-1.0, min(1.0, rx))
        ry = max(-1.0, min(1.0, ry))
        rz = max(-1.0, min(1.0, rz))
        rot_pts.append((morton3d(rx, ry, rz), rx, ry, rz, cr, cg, cb))

    # Sort by 3D Morton Z-order curve -> adjacent patches are spatially contiguous on the 3D surface!
    rot_pts.sort(key=lambda item: item[0])
    patches = []
    for p in range(16):
        vec = []
        for k in range(8):
            _, rx, ry, rz, cr, cg, cb = rot_pts[p * 8 + k]
            vec.extend([rx, ry, rz, cr, cg, cb])
        patches.append(vec)
    return desc.encode("utf-8"), patches


def build_3d_dataset(n_train: int = 360, n_val: int = 60):
    families = [
        "sphere", "torus", "helix", "cone", "pyramid", "cylinder",
        "arch", "chair", "table", "airplane", "sailboat", "house",
        "tree", "vase", "wave", "crystal", "car", "lotus",
    ]
    rng_tr = random.Random(2026121201)
    rng_va = random.Random(2026121299)
    tr_3d = [sample_3d_object(families[i % len(families)], rng_tr) for i in range(n_train)]
    va_3d = [sample_3d_object(families[i % len(families)], rng_va) for i in range(n_val)]
    print(f"[V4-3D] Generated {len(tr_3d)} train + {len(va_3d)} strictly disjoint val colored 3D objects "
          f"(18 families, 16 Morton patches x 8 XYZRGB pts = 128 pts/obj)", flush=True)
    return tr_3d, va_3d


def write_ama10d_v2(path: str, records: list, pv: int, pa: int, p3d: int, n_langs: int) -> None:
    """Write .ama10d version 2 binary shard (Text + Vision + Audio + 3D)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    nrec = len(records)
    with open(path, "wb") as f:
        f.write(b"AMA10DS1")
        # ver=2, n_records, pv, pa, n_langs, p3d, 32-byte reserved
        f.write(struct.pack("<IIIIII", 2, nrec, pv, pa, n_langs, p3d))
        f.write(b"\x00" * 32)
        table_pos = f.tell()
        f.write(b"\x00" * (8 * nrec))
        offsets = []
        for (lid, tb, vp, af, g3) in records:
            offsets.append(f.tell())
            f.write(struct.pack("<HI", lid, len(tb)))
            if tb:
                f.write(tb)
            f.write(struct.pack("<H", len(vp)))
            for p in vp:
                f.write(struct.pack(f"<{pv}f", *p))
            f.write(struct.pack("<H", len(af)))
            for a in af:
                f.write(struct.pack(f"<{pa}f", *a))
            f.write(struct.pack("<H", len(g3)))
            for g in g3:
                f.write(struct.pack(f"<{p3d}f", *g))
        f.seek(table_pos)
        for off in offsets:
            f.write(struct.pack("<Q", off))
    mb = os.path.getsize(path) / (1024.0 * 1024.0)
    print(f"[Write-V2] {path}: {nrec} records ({mb:.2f} MB | Pv={pv}, Pa={pa}, P3d={p3d}, langs={n_langs})", flush=True)


def main():
    rng = random.Random(20261212)
    lang_map = {code: lid for (code, lid) in WIKI_LANGS}

    tr_vis, tr_aud, pv, pa = read_v3_media("data/ama10_v3_train.ama10d")
    va_vis, va_aud, _, _   = read_v3_media("data/ama10_v3_val.ama10d")
    print(f"[V4-Media] Reused Boustrophedon 4x4 Vision (tr={len(tr_vis)}, va={len(va_vis)}) & "
          f"50%-Overlap Speech (tr={len(tr_aud)}, va={len(va_aud)})", flush=True)

    tr_3d, va_3d = build_3d_dataset(n_train=360, n_val=60)

    oasst_tr, oasst_va = fetch_oasst1_label_free(lang_map, max_rows=8000)
    wiki_tr, wiki_va   = fetch_multilingual_wikipedia(lang_map)
    eloq_tr, eloq_va   = fetch_eloquent_zh_en(max_zh=8000, max_en=8000)
    tail_tr, tail_va   = fetch_20lang_tail(lang_map)

    tr_txt = oasst_tr + wiki_tr + eloq_tr + tail_tr
    va_txt = oasst_va + wiki_va + eloq_va + tail_va
    print(f"[V4-Text] Total eloquent label-free text blocks: train={len(tr_txt)}, val={len(va_txt)} "
          f"across {len(lang_map)} languages", flush=True)

    train_recs = [(lid, tb, [], [], []) for (lid, tb) in tr_txt]
    # Upsample paired Vision, Audio, and 3D evenly (~12% each of total ~48K records)
    for _ in range(22):
        for cap, vp in tr_vis:
            train_recs.append((0, cap, vp, [], []))
    for _ in range(24):
        for cap, af in tr_aud:
            train_recs.append((0, cap, [], af, []))
    for _ in range(15):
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

    n_langs = max(len(lang_map), 20)
    write_ama10d_v2("data/ama10_v4_train.ama10d", train_recs, pv, pa, 48, n_langs)
    write_ama10d_v2("data/ama10_v4_val.ama10d",   val_recs,   pv, pa, 48, n_langs)


if __name__ == "__main__":
    main()
