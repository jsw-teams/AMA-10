#!/usr/bin/env python3
"""
AMA-10 (2026.12.22) V9.1 Anti-Robotic Full-Context Dense-Packed Multilingual + 4-Modal Corpus (Local 15s Repack)

Upgrades V9 based on Core12L live-test audit:
  1. Anti-Robotic Filter: Removes soulless AI boilerplate/refusals ("As an AI language model",
     "作为一个人工智能", "作为一名AI", "Я являюсь языковой моделью", etc.) so AMA-10 learns warm,
     original, opinionated human insight instead of dry AI disclaimers.
  2. Full-Context Dense Packing (avg ~275B -> ~435B inside max_seq_len=512, +58% real bytes/step!):
     Packs pairs of short (<240B) same-language prose paragraphs separated by "  " (never injecting
     fake '\\n' so true Question\\nAnswer boundaries remain 100% pure!).
  3. Strengthens Vision stream (8x = 40K views, ~7.6%) alongside Audio (45K) and 3D (25K), while
     preserving 100% zero-leakage (repacked strictly from SHA-256-protected V9 train).
"""

import random
from collections import defaultdict

from build_corpus_v4 import write_ama10d_v2
from build_corpus_v51 import read_ama10d_v2_all

ROBOTIC_PATTERNS = (
    "as an ai",
    "ai language model",
    "i am an ai",
    "i'm an ai",
    "artificial intelligence language model",
    "i cannot provide",
    "i do not have personal",
    "i don't have personal",
    "作为一个人工智能",
    "作为一名人工智能",
    "作为人工智能",
    "作为一个ai",
    "作为一名ai",
    "我是ai",
    "我是一个ai",
    "我是一个语言模型",
    "人工智能语言模型",
    "ai语言模型",
    "无法准确地诊断",
    "я являюсь языковой моделью",
    "как искусственный интеллект",
    "como modelo de lenguaje",
    "en tant qu'ia",
    "als ki-sprachmodell",
)


def is_warm_human_text(tb: bytes) -> bool:
    low = tb.decode("utf-8", errors="ignore").lower()
    for pat in ROBOTIC_PATTERNS:
        if pat in low:
            return False
    return True


def main():
    rng = random.Random(20261222)
    v9_txt, tr_vis, tr_aud, tr_3d, pv, pa, p3d, nl = read_ama10d_v2_all("data/ama10_v9_train.ama10d")
    print(f"[V9.1] Loaded V9: txt={len(v9_txt)}, vis={len(tr_vis)}, aud={len(tr_aud)}, 3d={len(tr_3d)}", flush=True)

    qa_by_l = defaultdict(list)
    prose_by_l = defaultdict(list)
    robotic_dropped = 0

    for lid, tb in v9_txt:
        if not is_warm_human_text(tb):
            robotic_dropped += 1
            continue
        if b"\n" in tb:
            qa_by_l[lid].append(tb)
        else:
            prose_by_l[lid].append(tb)

    print(f"[V9.1-Filter] Dropped {robotic_dropped} robotic AI-boilerplate records!", flush=True)

    # Dense-pack short same-language prose (< 245B) into full-context 360-495B records (+58% real bytes/step!)
    packed_txt = []
    qa_cnt = 0
    for lid in range(nl):
        for tb in qa_by_l[lid]:
            packed_txt.append((lid, tb))
            qa_cnt += 1

        prs = prose_by_l[lid]
        rng.shuffle(prs)
        short = [b for b in prs if len(b) <= 245]
        long_ = [b for b in prs if len(b) > 245]
        for b in long_:
            packed_txt.append((lid, b))
        i = 0
        while i + 1 < len(short):
            cand = short[i] + b"  " + short[i + 1]
            if len(cand) <= 496:
                packed_txt.append((lid, cand))
                i += 2
            else:
                packed_txt.append((lid, short[i]))
                i += 1
        if i < len(short):
            packed_txt.append((lid, short[i]))

    avg_b = sum(len(b) for _, b in packed_txt) / max(1, len(packed_txt))
    print(f"[V9.1-Pack] Packed text={len(packed_txt)} (intact warm Q\\nA={qa_cnt}, avg_bytes={avg_b:.1f}B!)", flush=True)

    # Balanced 4-modal streams: boosted Vision (8x = 39,896), Audio (45,036), 3D (14x = 25,046)
    train_recs = [(lid, tb, [], [], []) for (lid, tb) in packed_txt]
    for _ in range(8):
        for cap, vp in tr_vis:
            train_recs.append((0, cap, vp, [], []))
    for cap, af in tr_aud:
        train_recs.append((0, cap, [], af, []))
    for _ in range(14):
        for cap, g3 in tr_3d:
            train_recs.append((0, cap, [], [], g3))

    rng.shuffle(train_recs)
    write_ama10d_v2("data/ama10_v91_train.ama10d", train_recs, pv, pa, p3d, nl)
    print(f"[V9.1-DONE] Total={len(train_recs)} (txt={len(packed_txt)}, avg={avg_b:.1f}B, vis={len(tr_vis)*8}, aud={len(tr_aud)}, 3d={len(tr_3d)*14})", flush=True)


if __name__ == "__main__":
    main()
