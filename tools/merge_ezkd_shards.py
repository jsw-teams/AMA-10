#!/usr/bin/env python3
"""
Merge two paired (.ama10d + .ama10k) Exact-Z T2B-KD v2 shards (e.g., V9.4 mC4/QA + V10 Wiki/Cosmopedia/Aya)
into one unified, deduplicated, zero-forgetting 4-modal Exact-Z KD mega-shard at uniform top_k=8.
"""

import argparse
import hashlib
import os
import random
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_corpus_v4 import write_ama10d_v2


def read_ama10d_raw(path: str):
    """Read every record of an AMA10DS1 (v2) file in exact record-index order."""
    recs = []
    with open(path, "rb") as f:
        magic = f.read(8)
        assert magic == b"AMA10DS1", f"Expected AMA10DS1, got {magic}"
        ver, n_rec, pv, pa, nl = struct.unpack("<IIIII", f.read(20))
        res = f.read(36)
        p3d = struct.unpack("<I", res[:4])[0] if ver >= 2 else 0
        f.read(8 * n_rec)  # skip record offset table
        for _ in range(n_rec):
            lid, tlen = struct.unpack("<HI", f.read(6))
            tb = f.read(tlen) if tlen > 0 else b""
            nv = struct.unpack("<H", f.read(2))[0]
            vp = [list(struct.unpack(f"<{pv}f", f.read(4 * pv))) for _ in range(nv)] if nv else []
            na = struct.unpack("<H", f.read(2))[0]
            af = [list(struct.unpack(f"<{pa}f", f.read(4 * pa))) for _ in range(na)] if na else []
            n3 = struct.unpack("<H", f.read(2))[0] if ver >= 2 else 0
            g3 = [list(struct.unpack(f"<{p3d}f", f.read(4 * p3d))) for _ in range(n3)] if n3 else []
            recs.append((lid, tb, vp, af, g3))
    return recs, pv, pa, p3d, nl


def read_ama10k_index(path: str):
    f = open(path, "rb")
    magic = f.read(8)
    assert magic == b"AMA10KD1", f"Expected AMA10KD1, got {magic}"
    n_rec, top_k, blob_sz = struct.unpack("<IIQ", f.read(16))
    offs = np.frombuffer(f.read(8 * n_rec), dtype=np.uint64).copy()
    blob_start = f.tell()
    return f, n_rec, top_k, offs, blob_start


def slice_kd_entry(f, blob_start: int, off: int, src_k: int, dst_k: int) -> bytes:
    if off == 0xFFFFFFFFFFFFFFFF:
        return b""
    f.seek(blob_start + int(off))
    n_pos = struct.unpack("<H", f.read(2))[0]
    raw_t = f.read(n_pos * src_k)
    raw_p = f.read(n_pos * src_k)
    if src_k == dst_k:
        return struct.pack("<H", n_pos) + raw_t + raw_p
    t_arr = np.frombuffer(raw_t, dtype=np.uint8).reshape(n_pos, src_k)[:, :dst_k]
    p_arr = np.frombuffer(raw_p, dtype=np.uint8).reshape(n_pos, src_k)[:, :dst_k].copy()
    return struct.pack("<H", n_pos) + t_arr.tobytes() + p_arr.tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds1", default="data/ama10_v94_ezkd_train.ama10d")
    ap.add_argument("--kd1", default="data/ama10_v94_ezkd_train.ama10k")
    ap.add_argument("--ds2", default="data/ama10_v10_ezkd_train.ama10d")
    ap.add_argument("--kd2", default="data/ama10_v10_ezkd_train.ama10k")
    ap.add_argument("--out-ds", default="data/ama10_v10mix_ezkd_train.ama10d")
    ap.add_argument("--out-kd", default="data/ama10_v10mix_ezkd_train.ama10k")
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--max-per-shard-text", type=int, default=120000)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(20261228)
    K = args.top_k

    print(f"[MergeKD] Loading {args.ds1} + {args.ds2}...", flush=True)
    r1, pv, pa, p3d, nl = read_ama10d_raw(args.ds1)
    r2, _, _, _, _ = read_ama10d_raw(args.ds2)
    f1, _, k1, o1, b1 = read_ama10k_index(args.kd1)
    f2, _, k2, o2, b2 = read_ama10k_index(args.kd2)

    seen_txt = set()
    items = []  # (rec_tuple, kd_bytes)

    def collect(recs, f, bk, offs, bstart, max_txt, keep_media):
        idxs = list(range(len(recs)))
        rng.shuffle(idxs)
        n_t = 0
        n_v = 0
        n_a = 0
        n_3 = 0
        for i in idxs:
            lid, tb, vp, af, g3 = recs[i]
            is_med = (len(vp) > 0 or len(af) > 0 or len(g3) > 0)
            if is_med:
                if not keep_media:
                    continue
                if len(vp) > 0:
                    if n_v >= 22000:
                        continue
                    n_v += 1
                elif len(af) > 0:
                    if n_a >= 36000:
                        continue
                    n_a += 1
                elif len(g3) > 0:
                    if n_3 >= 12000:
                        continue
                    n_3 += 1
                items.append(((lid, tb, vp, af, g3), b""))
            else:
                if n_t >= max_txt:
                    continue
                h = hashlib.sha256(tb).digest()
                if h in seen_txt:
                    continue
                seen_txt.add(h)
                kdb = slice_kd_entry(f, bstart, int(offs[i]), bk, K)
                items.append(((lid, tb, [], [], []), kdb))
                n_t += 1
        return n_t, n_v, n_a, n_3

    c1 = collect(r1, f1, k1, o1, b1, args.max_per_shard_text, keep_media=True)
    c2 = collect(r2, f2, k2, o2, b2, args.max_per_shard_text, keep_media=True)
    f1.close()
    f2.close()
    print(f"[MergeKD] Shard1 (V9.4): txt={c1[0]}, vis={c1[1]}, aud={c1[2]}, 3d={c1[3]}", flush=True)
    print(f"[MergeKD] Shard2 (V10) : txt={c2[0]}, vis={c2[1]}, aud={c2[2]}, 3d={c2[3]}", flush=True)

    rng.shuffle(items)
    n_tot = len(items)
    write_ama10d_v2(args.out_ds, [it[0] for it in items], pv, pa, p3d, nl)

    offs_out = np.full(n_tot, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    blob_pos = 0
    covered = 0
    for i, (_, kdb) in enumerate(items):
        if kdb:
            offs_out[i] = np.uint64(blob_pos)
            blob_pos += len(kdb)
            covered += 1

    with open(args.out_kd, "wb") as fo:
        fo.write(b"AMA10KD1")
        fo.write(struct.pack("<IIQ", n_tot, K, blob_pos))
        fo.write(offs_out.tobytes())
        for _, kdb in items:
            if kdb:
                fo.write(kdb)

    print(
        f"[MergeKD-DONE] {n_tot:,} unified 4-modal records ({covered:,} Exact-Z KD covered, "
        f"{blob_pos/(1024*1024):.1f} MB) in {time.time()-t0:.1f}s -> {args.out_kd}",
        flush=True,
    )


if __name__ == "__main__":
    main()
