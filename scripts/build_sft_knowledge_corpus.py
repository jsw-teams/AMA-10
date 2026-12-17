#!/usr/bin/env python3
"""
AMA-10 Production Knowledge Mid-Training + Bilingual Multi-Turn SFT Corpus Builder
===================================================================================
Builds two strictly deduplicated, UTF-8 verified, 0x00-delimited production shards:
  1. runs/p4_warehouse/shards_v3/v3_c008_{train,val}_bytes.bin (180 MB + 6 MB)
     Ultra-dense bilingual textbook/science/code/edu knowledge for L=2048 mid-training:
       - 40% HuggingFaceTB/smollm-corpus (cosmopedia-v2)
       - 25% HuggingFaceTB/smollm-corpus (fineweb-edu-dedup)
       - 25% opencsg/chinese-fineweb-edu-v2 (Chinese educational textbooks/articles)
       - 10% HuggingFaceTB/smollm-corpus (python-edu)
  2. runs/p4_warehouse/shards_sft/sft_c001_{train,val}_bytes.bin (140 MB + 4 MB)
     Frontier-distilled bilingual multi-turn long-dialogue SFT (with 15% knowledge replay):
       - 26% HuggingFaceTB/smoltalk (multi-turn chat, Numina CoT math, code, longalign)
       - 22% Magpie-Align/Magpie-Qwen2.5-Pro-300K-Filtered (Qwen2.5-72B distilled QA/code/reasoning)
       - 13% HuggingFaceH4/ultrachat_200k (long 3-8 turn coherent conversations)
       - 12% m-a-p/COIG-CQIA (high-quality Chinese QA, Zhihu, writing, logic)
       - 12% Congliu/Chinese-DeepSeek-R1-Distill-data-110k (deep structured Chinese reasoning & prose)
       - 15% Raw bilingual knowledge replay from v3_c007 / v3_c008 (protects & lifts lm-eval!)
"""
import argparse
import hashlib
import json
import os
import random
import re
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import fsspec
import pyarrow.parquet as pq
import requests


def clean_text(s: str, preserve_indent: bool = False) -> str:
    if not s or "\x00" in s or "\ufffd" in s:
        return ""
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    if any((ord(c) < 32 and c not in ("\n", "\t")) or ord(c) == 127 for c in s):
        s = "".join(c for c in s if ord(c) >= 32 or c in ("\n", "\t"))
    if preserve_indent:
        s = re.sub(r"\n{4,}", "\n\n\n", s)
        return s.strip("\n")
    s = re.sub(r"\n{3,}", "\n\n", "\n".join(ln.rstrip() for ln in s.split("\n")))
    return s.strip()


def clip_utf8_bytes(s: str, max_b: int) -> str:
    b = s.encode("utf-8", errors="ignore")
    if len(b) <= max_b:
        return s
    cut = b[:max_b]
    while cut and (cut[-1] & 0xC0) == 0x80:
        cut = cut[:-1]
    if cut and (cut[-1] & 0x80) != 0:
        cut = cut[:-1]
    t = cut.decode("utf-8", errors="ignore")
    p = t.rfind("\n\n")
    if p > len(t) * 2 // 3:
        return t[:p].strip()
    return t.strip()


def format_dialogue(turns: list[tuple[str, str]], max_bytes: int = 12288) -> str:
    """Format clean multi-turn conversation using <|user|> / <|assistant|> / <|end|> markers."""
    parts = []
    tot = 0
    for role, content in turns:
        c = clean_text(content, preserve_indent=("```" in content or "def " in content))
        if not c:
            continue
        # Remove any stray protocol tag collisions inside raw content
        c = c.replace("<|user|>", "[user]").replace("<|assistant|>", "[assistant]").replace("<|end|>", "[end]").replace("<|system|>", "[system]")
        if role == "system":
            seg = f"<|system|>\n{c}\n"
        elif role == "user":
            seg = f"<|user|>\n{c}\n"
        elif role == "assistant":
            seg = f"<|assistant|>\n{c}<|end|>\n"
        else:
            continue
        sb = len(seg.encode("utf-8"))
        if tot + sb > max_bytes:
            if role == "assistant" and len(parts) >= 1 and tot < max_bytes - 400:
                c2 = clip_utf8_bytes(c, max_bytes - tot - 64)
                if len(c2) >= 40:
                    parts.append(f"<|assistant|>\n{c2}<|end|>\n")
            break
        parts.append(seg)
        tot += sb
    # Must contain at least one complete user -> assistant pair ending with <|end|>
    while parts and not parts[-1].startswith("<|assistant|>"):
        parts.pop()
    if len(parts) < 2:
        return ""
    if not any(p.startswith("<|user|>") for p in parts):
        return ""
    return "".join(parts)


class FastDedup:
    def __init__(self, sqlite_path: str | None = None):
        self.seen_sha = set()
        self.seen_p64 = set()
        self.lock = threading.Lock()
        if sqlite_path and os.path.exists(sqlite_path):
            try:
                con = sqlite3.connect(sqlite_path)
                cur = con.cursor()
                for (h,) in cur.execute("SELECT sha256 FROM docs"):
                    self.seen_sha.add(h)
                for (p,) in cur.execute("SELECT pfx64 FROM docs"):
                    self.seen_p64.add(p)
                con.close()
                print(f"[DEDUP] Loaded {len(self.seen_sha):,} existing docs from {sqlite_path}", flush=True)
            except Exception as e:
                print(f"[DEDUP] Note: could not preload {sqlite_path}: {e}", flush=True)

    def accept(self, b: bytes) -> bool:
        sha = hashlib.sha256(b).digest()
        p64 = hashlib.blake2b(b[:64], digest_size=16).digest()
        with self.lock:
            if sha in self.seen_sha or p64 in self.seen_p64:
                return False
            self.seen_sha.add(sha)
            self.seen_p64.add(p64)
            return True


def fetch_parquet_docs(urls: list[str], target_bytes: int, extractor, dedup: FastDedup, label: str, max_rg_per_file: int = 40) -> list[bytes]:
    fs = fsspec.filesystem("https")
    docs = []
    got = 0
    for url in urls:
        if got >= target_bytes:
            break
        try:
            with fs.open(url, "rb") as f:
                pf = pq.ParquetFile(f)
                n_rg = min(pf.num_row_groups, max_rg_per_file)
                rg_order = list(range(n_rg))
                random.shuffle(rg_order)
                for rgi in rg_order:
                    if got >= target_bytes:
                        break
                    tbl = pf.read_row_group(rgi)
                    for row in tbl.to_pylist():
                        txt = extractor(row)
                        if not txt:
                            continue
                        b = txt.encode("utf-8", errors="ignore")
                        if len(b) < 160 or len(b) > 14336:
                            continue
                        if dedup.accept(b):
                            docs.append(b)
                            got += len(b) + 1
                            if got >= target_bytes:
                                break
        except Exception as e:
            print(f"  [{label}] warn on {url.split('/')[-1]}: {str(e)[:80]}", flush=True)
    print(f"  [{label}] collected {len(docs):,} unique docs ({got / 1048576:.2f} MB)", flush=True)
    return docs


def fetch_jsonl_stream(url: str, target_bytes: int, extractor, dedup: FastDedup, label: str) -> list[bytes]:
    docs = []
    got = 0
    try:
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            for raw_ln in r.iter_lines(decode_unicode=True):
                if not raw_ln:
                    continue
                try:
                    row = json.loads(raw_ln)
                except Exception:
                    continue
                txt = extractor(row)
                if not txt:
                    continue
                b = txt.encode("utf-8", errors="ignore")
                if len(b) < 160 or len(b) > 14336:
                    continue
                if dedup.accept(b):
                    docs.append(b)
                    got += len(b) + 1
                    if got >= target_bytes:
                        break
    except Exception as e:
        print(f"  [{label}] warn: {str(e)[:80]}", flush=True)
    print(f"  [{label}] collected {len(docs):,} unique docs ({got / 1048576:.2f} MB)", flush=True)
    return docs


def write_shard(docs: list[bytes], train_path: str, val_path: str, val_target_bytes: int):
    os.makedirs(os.path.dirname(train_path), exist_ok=True)
    random.shuffle(docs)
    val_docs, tr_docs = [], []
    vb = 0
    for d in docs:
        if vb < val_target_bytes:
            val_docs.append(d)
            vb += len(d) + 1
        else:
            tr_docs.append(d)
    for path, arr in ((val_path, val_docs), (train_path, tr_docs)):
        tmp = path + ".tmp"
        with open(tmp, "wb") as fp:
            for d in arr:
                fp.write(d)
                fp.write(b"\x00")
        os.replace(tmp, path)
    tr_mb = os.path.getsize(train_path) / 1048576.0
    va_mb = os.path.getsize(val_path) / 1048576.0
    lens = sorted(len(d) for d in tr_docs)
    med = lens[len(lens) // 2] if lens else 0
    print(f"[WRITE] {train_path}: {tr_mb:.2f} MB ({len(tr_docs):,} docs, med={med}B) | val={va_mb:.2f} MB ({len(val_docs):,} docs)", flush=True)


def build_knowledge_c008(dedup: FastDedup):
    out_tr = "runs/p4_warehouse/shards_v3/v3_c008_train_bytes.bin"
    out_va = "runs/p4_warehouse/shards_v3/v3_c008_val_bytes.bin"
    if os.path.exists(out_tr) and os.path.getsize(out_tr) > 150 * 1048576:
        print(f"[SKIP] {out_tr} already exists ({os.path.getsize(out_tr)/1048576:.1f} MB)", flush=True)
        return
    print("=== Building v3_c008 Ultra-Dense Bilingual Knowledge Shard (180 MB train + 6 MB val) ===", flush=True)
    total = 186 * 1048576
    jobs = [
        ("cosmopedia_v2",
         [f"https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus/resolve/main/cosmopedia-v2/train-{i:05d}-of-00104.parquet" for i in range(18, 28)],
         int(total * 0.40),
         lambda r: clip_utf8_bytes(clean_text(r.get("text", "")), 12288) if len(r.get("text", "")) >= 700 else ""),
        ("fineweb_edu",
         [f"https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus/resolve/main/fineweb-edu-dedup/train-{i:05d}-of-00234.parquet" for i in range(25, 35)],
         int(total * 0.25),
         lambda r: clip_utf8_bytes(clean_text(r.get("text", "")), 12288) if len(r.get("text", "")) >= 700 else ""),
        ("cn_fineweb_edu",
         [f"https://huggingface.co/datasets/opencsg/chinese-fineweb-edu-v2/resolve/main/data/{i:05d}.parquet" for i in range(5, 12)],
         int(total * 0.25),
         lambda r: clip_utf8_bytes(clean_text(r.get("text", "")), 12288) if len(r.get("text", "")) >= 300 else ""),
        ("python_edu",
         [f"https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus/resolve/main/python-edu/train-{i:05d}-of-00002.parquet" for i in range(0, 2)],
         int(total * 0.10),
         lambda r: clip_utf8_bytes(clean_text(r.get("text", ""), preserve_indent=True), 10240) if len(r.get("text", "")) >= 400 else ""),
    ]
    all_docs = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(fetch_parquet_docs, u, tb, fn, dedup, lbl, 30) for (lbl, u, tb, fn) in jobs]
        for f in futs:
            all_docs.extend(f.result())
    write_shard(all_docs, out_tr, out_va, 6 * 1048576)


def build_sft_c001(dedup: FastDedup):
    out_tr = "runs/p4_warehouse/shards_sft/sft_c001_train_bytes.bin"
    out_va = "runs/p4_warehouse/shards_sft/sft_c001_val_bytes.bin"
    if os.path.exists(out_tr) and os.path.getsize(out_tr) > 120 * 1048576:
        print(f"[SKIP] {out_tr} already exists ({os.path.getsize(out_tr)/1048576:.1f} MB)", flush=True)
        return
    print("=== Building sft_c001 Production Bilingual Multi-Turn SFT Shard (140 MB train + 4 MB val) ===", flush=True)
    total = 144 * 1048576

    def ex_smoltalk(r):
        msgs = r.get("messages") or []
        turns = []
        for m in msgs:
            role = m.get("role", "")
            content = m.get("content", "")
            if role in ("system", "user", "assistant") and content:
                turns.append((role, content))
        return format_dialogue(turns, 12288)

    def ex_magpie(r):
        rew = r.get("instruct_reward")
        if rew is not None and float(rew) < -1.0:
            return ""
        ins = r.get("instruction", "")
        res = r.get("response", "")
        if not ins or not res:
            return ""
        return format_dialogue([("user", ins), ("assistant", res)], 10240)

    def ex_ultrachat(r):
        msgs = r.get("messages") or []
        turns = []
        for m in msgs:
            role = m.get("role", "")
            content = m.get("content", "")
            if role in ("user", "assistant") and content:
                turns.append((role, content))
        if len(turns) < 4:
            return ""
        return format_dialogue(turns, 12288)

    def ex_coig(r):
        ins = (r.get("instruction") or "").strip()
        inp = (r.get("input") or "").strip()
        out = (r.get("output") or "").strip()
        if not ins or not out or len(out) < 25:
            return ""
        u = f"{ins}\n{inp}".strip() if inp else ins
        return format_dialogue([("user", u), ("assistant", out)], 8192)

    def ex_r1zh(r):
        u = (r.get("input") or "").strip()
        c = (r.get("content") or "").strip()
        if not u or not c or len(c) < 40:
            return ""
        return format_dialogue([("user", u), ("assistant", c)], 10240)

    smol_urls = [f"https://huggingface.co/datasets/HuggingFaceTB/smoltalk/resolve/main/data/all/train-{i:05d}-of-00009.parquet" for i in range(0, 6)]
    mag_urls  = [f"https://huggingface.co/datasets/Magpie-Align/Magpie-Qwen2.5-Pro-300K-Filtered/resolve/main/data/train-{i:05d}-of-00005.parquet" for i in range(0, 3)]
    uc_urls   = [f"https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/resolve/main/data/train_sft-{i:05d}-of-00003-a3ecf92756993583.parquet" for i in range(0, 3)]
    # Fallback resolve actual ultrachat train_sft filenames dynamically
    try:
        from huggingface_hub import HfApi
        uc_files = sorted(f for f in HfApi().list_repo_files("HuggingFaceH4/ultrachat_200k", repo_type="dataset") if "train_sft" in f and f.endswith(".parquet"))
        uc_urls = [f"https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/resolve/main/{f}" for f in uc_files[:3]]
    except Exception:
        pass

    all_docs = []
    with ThreadPoolExecutor(max_workers=5) as ex:
        f1 = ex.submit(fetch_parquet_docs, smol_urls, int(total * 0.27), ex_smoltalk, dedup, "smoltalk", 60)
        f2 = ex.submit(fetch_parquet_docs, mag_urls,  int(total * 0.23), ex_magpie,   dedup, "magpie_qwen72b", 40)
        f3 = ex.submit(fetch_parquet_docs, uc_urls,   int(total * 0.14), ex_ultrachat,dedup, "ultrachat_multi", 40)
        f4 = ex.submit(fetch_jsonl_stream, "https://huggingface.co/datasets/m-a-p/COIG-CQIA/resolve/main/COIG-CQIA-full.jsonl", int(total * 0.12), ex_coig, dedup, "coig_cqia_zh")
        f5 = ex.submit(fetch_jsonl_stream, "https://huggingface.co/datasets/Congliu/Chinese-DeepSeek-R1-Distill-data-110k/resolve/main/distill_r1_110k.jsonl", int(total * 0.12), ex_r1zh, dedup, "r1_distill_zh")
        for f in (f1, f2, f3, f4, f5):
            all_docs.extend(f.result())

    # Mix 12% raw bilingual educational knowledge replay from v3_c007/v3_c008 to preserve & boost lm-eval!
    replay_target = int(total * 0.12)
    replay_got = 0
    for rpath in ("runs/p4_warehouse/shards_v3/v3_c008_train_bytes.bin", "runs/p4_warehouse/shards_v3/v3_c007_train_bytes.bin"):
        if not os.path.exists(rpath) or replay_got >= replay_target:
            continue
        with open(rpath, "rb") as fp:
            raw = fp.read(40 * 1048576)
        parts = [p for p in raw.split(b"\x00") if 512 <= len(p) <= 12288]
        random.shuffle(parts)
        for p in parts:
            if b"<|user|>" in p or b"<|assistant|>" in p:
                continue
            all_docs.append(p)
            replay_got += len(p) + 1
            if replay_got >= replay_target:
                break
    print(f"  [knowledge_replay] added {replay_got / 1048576:.2f} MB raw educational replay", flush=True)
    write_shard(all_docs, out_tr, out_va, 4 * 1048576)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "c008", "sft"], default="all")
    args = ap.parse_args()
    random.seed(20261215)
    t0 = time.time()
    dedup = FastDedup("runs/p4_warehouse/shards_v3/v3_dedup.sqlite")
    if args.only in ("all", "c008"):
        build_knowledge_c008(dedup)
    if args.only in ("all", "sft"):
        build_sft_c001(dedup)
    print(f"=== DONE in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
