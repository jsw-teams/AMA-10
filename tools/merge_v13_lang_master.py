#!/usr/bin/env python3
"""
Fast zero-recompute merger for Stage-B Language Comprehension & 31-Lang BPB<=1.25 Sprint:
  - Combines ALL 259,360 balanced 31-language Exact-Z KD records from data/ama10_v10mix_ezkd_train.ama10d/.ama10k
    with ALL unique warm multilingual Q\nA Exact-Z KD records from data/ama10_v12_mind_train.ama10d/.ama10k
    (upweighting warm multilingual Q\nA by 2x -> ~360K 100%-Exact-Z-KD text records!).
  - Zero GPU distillation needed: splices exact cached .ama10k Top-8 byte distributions in < 30s.
"""

import os
import random
import struct
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_corpus_v4 import write_ama10d_v2
from merge_ezkd_shards import read_ama10k_index, slice_kd_entry


def read_text_only_with_kd(ds_path: str, kd_path: str, qa_only: bool = False):
    kd_f, _, kd_k, kd_off, kd_bstart = read_ama10k_index(kd_path)
    K = int(kd_k)
    items = []
    with open(ds_path, "rb") as f:
        assert f.read(8) == b"AMA10DS1"
        ver, n_rec, pv, pa, nl = struct.unpack("<IIIII", f.read(20))
        p3d = struct.unpack("<I", f.read(36)[:4])[0] if ver >= 2 else 0
        f.seek(8 * n_rec, 1)
        for i in range(n_rec):
            lid, tl = struct.unpack("<HI", f.read(6))
            tb = f.read(tl) if tl > 0 else b""
            nv = struct.unpack("<H", f.read(2))[0]
            if nv: f.seek(nv * pv * 4, 1)
            na = struct.unpack("<H", f.read(2))[0]
            if na: f.seek(na * pa * 4, 1)
            n3 = struct.unpack("<H", f.read(2))[0] if ver >= 2 else 0
            if n3: f.seek(n3 * p3d * 4, 1)
            if nv == 0 and na == 0 and n3 == 0 and tl > 0 and int(kd_off[i]) != 0xFFFFFFFFFFFFFFFF:
                if qa_only and b"\n" not in tb:
                    continue
                entry = slice_kd_entry(kd_f, kd_bstart, int(kd_off[i]), K, 8)
                if entry:
                    items.append((lid, tb, entry))
    kd_f.close()
    return items, nl


def main():
    t0 = time.time()
    print("[V13-LangMaster] Reading V10-Mix 31-lang Exact-Z KD shard...", flush=True)
    v10_items, nl = read_text_only_with_kd("data/ama10_v10mix_ezkd_train.ama10d", "data/ama10_v10mix_ezkd_train.ama10k", qa_only=False)
    print(f"  Loaded {len(v10_items)} V10-Mix 31-lang KD records ({time.time()-t0:.1f}s)", flush=True)

    print("[V13-LangMaster] Reading V12-Mind warm multilingual Q\\nA Exact-Z KD shard...", flush=True)
    v12_qa, _ = read_text_only_with_kd("data/ama10_v12_mind_train.ama10d", "data/ama10_v12_mind_train.ama10k", qa_only=True)
    seen = {tb for _, tb, _ in v10_items}
    fresh_qa = [x for x in v12_qa if x[1] not in seen]
    print(f"  Loaded {len(v12_qa)} Q\\nA ({len(fresh_qa)} unique new) ({time.time()-t0:.1f}s)", flush=True)

    # Combine 100% of V10-Mix balanced 31-lang KD + 2x fresh warm Q\nA KD (every single record 100% KD covered!)
    all_items = list(v10_items) + list(fresh_qa) + list(fresh_qa)
    random.Random(20261232).shuffle(all_items)

    lc = Counter(x[0] for x in all_items)
    n_qa = sum(1 for _, tb, _ in all_items if b"\n" in tb)
    print(f"[V13-LangMaster] Merged {len(all_items)} 100%-Exact-Z-KD records | Q\\nA={n_qa} ({100*n_qa/len(all_items):.1f}%) | min_lang={min(lc.values())} | top5={lc.most_common(5)}", flush=True)

    out_ds = "data/ama10_v13_lang_master.ama10d"
    out_kd = "data/ama10_v13_lang_master.ama10k"
    write_ama10d_v2(out_ds, [(lid, tb, [], [], []) for lid, tb, _ in all_items], 192, 64, 48, nl)

    n_total = len(all_items)
    offsets = np.zeros(n_total, dtype=np.uint64)
    pos = 0
    for i, (_, _, entry) in enumerate(all_items):
        offsets[i] = np.uint64(pos)
        pos += len(entry)
    with open(out_kd, "wb") as fp:
        fp.write(b"AMA10KD1")
        fp.write(struct.pack("<IIQ", n_total, 8, pos))
        fp.write(offsets.tobytes())
        for _, _, entry in all_items:
            fp.write(entry)
    print(f"[V13-LangMaster] DONE in {time.time()-t0:.1f}s -> {out_ds} + {out_kd} ({pos/(1024*1024):.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
