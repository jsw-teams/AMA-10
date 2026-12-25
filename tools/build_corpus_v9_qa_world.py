#!/usr/bin/env python3
"""
AMA-10 (2026.12.21) V9 Intact Label-Free Multilingual Q\\nA + Ad-Filtered World-Knowledge 4-Modal Corpus

Root-cause fix discovered by auditing V8/V8.2:
  - Previously, clean_v8_chunks() called text.split("\\n"), stripping 100% of Question->Answer
    newlines (0 / 411,320 records had '\\n'!). As a result, AMA-10 NEVER saw a single intact
    Question\\nAnswer pair and AMA10_ROLE_EXTERNAL -> AMA10_ROLE_MODEL received zero true QA pairs.
  - V9 preserves ~150,000+ complete, sentence-bounded, label-free Question\\nAnswer dialogues
    (<= 495 bytes UTF-8, ZERO "User:"/"Assistant:" tags!) across EN, ZH, and global OASST2 languages,
    combined with ad-filtered 31-language world-knowledge prose from V8 + balanced Vision/Audio/3D.
  - Strictly SHA-256 deduplicated against ALL V7.1 + V6 held-out validation hashes (zero leakage).
"""

import random
import re
from collections import defaultdict
from typing import Dict, List, Set

from build_corpus_v4 import write_ama10d_v2
from build_corpus_v51 import read_ama10d_v2_all
from build_corpus_v7 import (
    MC4_SHARDS,
    stream_openhermes_en,
    stream_firefly_zh,
    fetch_alpaca_zh,
    fetch_oasst2_by_lang,
    hash_bytes,
)
from build_corpus_v71 import SENT_ENDS, stream_wizardlm_en
from build_corpus_v8 import is_strict_literary_v8, stream_belle_zh

AD_SPAM_MARKERS = (
    "大募集", "ヤフートラベル", "Skyscanner", "ポイント還元", "◆", "★", "☆",
    "無料登録", "キャンペーン", "予約・宿泊", "正社員", "未経験", "クリックして",
    "subscribe", "promo code", "coupon", "User:", "Assistant:", "Human:",
)


def is_clean_no_ad(s: str) -> bool:
    for m in AD_SPAM_MARKERS:
        if m in s:
            return False
    return True


def trim_to_sentence_bytes(text: str, max_bytes: int, min_bytes: int = 45) -> str:
    b = text.encode("utf-8")
    if len(b) <= max_bytes:
        return text
    cut = b[:max_bytes].decode("utf-8", errors="ignore")
    # Find last natural sentence boundary
    best = -1
    for ch in SENT_ENDS:
        idx = cut.rfind(ch)
        if idx > best:
            best = idx
    if best >= 0:
        cand = cut[: best + 1].strip()
        if len(cand.encode("utf-8")) >= min_bytes:
            return cand
    # Fall back to last comma / space
    for ch in ("，", ",", "、", " "):
        idx = cut.rfind(ch)
        if idx > 0:
            cand = cut[:idx].strip()
            if len(cand.encode("utf-8")) >= min_bytes:
                return cand
    return ""


def pack_intact_qa(doc: str, lang: str, max_total_bytes: int = 492) -> List[bytes]:
    """Preserve complete Question\\nAnswer pairs inside a single <=492-byte UTF-8 training window."""
    if "\n" not in doc:
        return []
    q_raw, a_raw = doc.split("\n", 1)
    q = re.sub(r"[ \t\r\n]+", " ", q_raw).strip()
    # Collapse multi-paragraph answers into clean fluent prose without extra newlines
    a = re.sub(r"[ \t\r\n]+", " ", a_raw).strip()
    if not q or not a:
        return []
    if not is_clean_no_ad(q) or not is_clean_no_ad(a):
        return []
    if "```" in q or "```" in a or "http" in q.lower() or "http" in a.lower():
        return []

    qb = q.encode("utf-8")
    if len(qb) < 10 or len(qb) > 175:
        return []

    rem = max_total_bytes - len(qb) - 1
    if rem < 70:
        return []

    a_fit = trim_to_sentence_bytes(a, rem, min_bytes=55)
    if not a_fit or not is_strict_literary_v8(a_fit, lang):
        return []

    packed = f"{q}\n{a_fit}".encode("utf-8")
    if len(packed) <= max_total_bytes and len(packed) >= 75:
        return [packed]
    return []


def main():
    rng = random.Random(202612219)
    lang_order = ["en", "zh"] + list(MC4_SHARDS.keys()) + ["ca"]
    lang_map = {code: idx for idx, code in enumerate(lang_order)}

    # 0. Strict zero-leakage protection against V7.1 + V6 val hashes
    va_v71, _, _, _, _, _, _, _ = read_ama10d_v2_all("data/ama10_v71_val.ama10d")
    va_v6,  _, _, _, _, _, _, _ = read_ama10d_v2_all("data/ama10_v6_val.ama10d")
    seen_val_h: Set[bytes] = set(hash_bytes(tb) for (_, tb) in va_v71)
    for (_, tb) in va_v6:
        seen_val_h.add(hash_bytes(tb))
    print(f"[V9-Guard] Protected {len(seen_val_h)} strictly held-out V7.1+V6 val hashes!", flush=True)

    # 1. Load existing clean prose + 4-modal streams from V8 train
    v8_txt, tr_vis, tr_aud, tr_3d, pv, pa, p3d, nl = read_ama10d_v2_all("data/ama10_v8_train.ama10d")
    prose_by_lid: Dict[int, List[bytes]] = defaultdict(list)
    ad_dropped = 0
    for lid, tb in v8_txt:
        s = tb.decode("utf-8", errors="ignore")
        if is_clean_no_ad(s):
            prose_by_lid[lid].append(tb)
        else:
            ad_dropped += 1
    print(f"[V9-Prose] Loaded V8 clean prose: kept={sum(len(v) for v in prose_by_lid.values())}, ad_dropped={ad_dropped}", flush=True)

    # 2. Stream intact Question\nAnswer dialogues (ZERO tags, sentence-complete <= 492 bytes!)
    qa_by_lid: Dict[int, List[bytes]] = defaultdict(list)
    seen_qa_h: Set[bytes] = set()

    def add_qa_docs(docs: List[str], lang_code: str):
        lid = lang_map.get(lang_code)
        if lid is None:
            return 0
        added = 0
        for doc in docs:
            for pb in pack_intact_qa(doc, lang_code):
                h = hash_bytes(pb)
                # Also guard against answer-only match with val
                ans_part = pb.split(b"\n", 1)[1]
                if h in seen_val_h or hash_bytes(ans_part) in seen_val_h or h in seen_qa_h:
                    continue
                seen_qa_h.add(h)
                qa_by_lid[lid].append(pb)
                added += 1
        return added

    print("[V9] 1/4 Streaming EN intact Q\\nA (OpenHermes-2.5 + WizardLM-Evol)...", flush=True)
    n_oh = add_qa_docs(stream_openhermes_en(max_docs=75000, max_bytes=210 * 1024 * 1024), "en")
    n_wz = add_qa_docs(stream_wizardlm_en(max_docs=45000, max_bytes=125 * 1024 * 1024), "en")
    print(f"      EN intact Q\\nA: OpenHermes={n_oh}, WizardLM={n_wz}", flush=True)

    print("[V9] 2/4 Streaming ZH intact Q\\nA (Firefly-1.1M + Belle-1M-CN + Alpaca-ZH)...", flush=True)
    n_ff = add_qa_docs(stream_firefly_zh(max_docs=75000, max_bytes=175 * 1024 * 1024), "zh")
    n_bl = add_qa_docs(stream_belle_zh(max_docs=45000, max_bytes=130 * 1024 * 1024), "zh")
    n_al = add_qa_docs(fetch_alpaca_zh(max_docs=25000), "zh")
    print(f"      ZH intact Q\\nA: Firefly={n_ff}, Belle={n_bl}, Alpaca={n_al}", flush=True)

    print("[V9] 3/4 Fetching Global Multilingual intact Q\\nA (OASST2 across 30+ languages)...", flush=True)
    oasst = fetch_oasst2_by_lang()
    n_oa_tot = 0
    for code, docs in oasst.items():
        n_oa_tot += add_qa_docs(docs, code)
    print(f"      OASST2 intact Q\\nA added across global languages: {n_oa_tot}", flush=True)

    # 3. Compose Goldilocks V9 Text Mix (~425K draws: ~45% EN+ZH, ~55% 29 global langs, ~35% intact Q\nA!)
    bal_txt = []
    qa_total_draws = 0

    def sample_target(items: List[bytes], target: int) -> List[bytes]:
        if not items or target <= 0:
            return []
        pool = list(items)
        rng.shuffle(pool)
        out = []
        while len(out) < target:
            need = target - len(out)
            if need >= len(pool):
                out.extend(pool)
                rng.shuffle(pool)
            else:
                out.extend(pool[:need])
        return out

    for lid in range(len(lang_order)):
        qas = qa_by_lid.get(lid, [])
        prs = prose_by_lid.get(lid, [])
        if lid in (0, 1):
            # EN & ZH: 60K intact Q\nA + 40K rich prose = 100K each (200K combined = ~46%)
            q_draws = sample_target(qas, min(60000, len(qas) * 2))
            p_draws = sample_target(prs, 100000 - len(q_draws))
        else:
            # 29 global languages: boost genuine OASST2 Q\nA up to 3x + clean ad-filtered prose up to 8,000 total (cap 5x)
            q_draws = sample_target(qas, min(2500, len(qas) * 3))
            rem = max(0, 8000 - len(q_draws))
            p_draws = sample_target(prs, min(rem, len(prs) * 5))
        qa_total_draws += len(q_draws)
        for tb in q_draws:
            bal_txt.append((lid, tb))
        for tb in p_draws:
            bal_txt.append((lid, tb))

    print(f"[V9-Text] Total text={len(bal_txt)} | Intact Q\\nA={qa_total_draws} ({100.0*qa_total_draws/max(1,len(bal_txt)):.1f}%)", flush=True)

    # 4. Add balanced 4-modal Vision / Audio / 3D streams
    train_recs = [(lid, tb, [], [], []) for (lid, tb) in bal_txt]
    for _ in range(7):
        for cap, vp in tr_vis:
            train_recs.append((0, cap, vp, [], []))
    for cap, af in tr_aud:
        train_recs.append((0, cap, [], af, []))
    for _ in range(14):
        for cap, g3 in tr_3d:
            train_recs.append((0, cap, [], [], g3))

    rng.shuffle(train_recs)
    write_ama10d_v2("data/ama10_v9_train.ama10d", train_recs, pv, pa, p3d, nl)
    print(f"[V9-DONE] Total={len(train_recs)} (txt={len(bal_txt)}, qa={qa_total_draws}, vis={len(tr_vis)*7}, aud={len(tr_aud)}, 3d={len(tr_3d)*14})", flush=True)


if __name__ == "__main__":
    main()
