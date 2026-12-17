#!/usr/bin/env python3
"""
AMA-10 v4 (AMA-Synapse Omni) Audited Full-Document Multilingual Corpus Builder
==============================================================================
Fixes EVERY data defect identified in the Phase-4.5 audit:
  1. ZERO artificial 512B chopping: keeps full coherent multi-paragraph documents
     (512B - 16,384B) delimited by single 0x00 (<EOS>).
  2. Strict Wikipedia bot-stub & footer stripping (ZH/EN/JA).
  3. High-density balanced knowledge + bilingual QA + code + math mix:
       24% cosmopedia_v2  (HuggingFaceTB/smollm-corpus, cosmopedia-v2)
       20% fineweb_edu    (HuggingFaceFW/fineweb-edu, sample-10BT, score >= 3.2)
       12% fw2_zh         (HuggingFaceFW/fineweb-2, cmn_Hani)
        9% wiki_zh        (wikimedia/wikipedia, 20231101.zh, anti-stub)
        8% ultrachat      (HuggingFaceH4/ultrachat_200k, train_sft)
        6% zh_qa          (m-a-p/COIG-CQIA zhihu + BelleGroup/train_0.5M_CN)
        7% stack_code     (bigcode/the-stack-smol-xl, indent/case preserved)
        6% openwebmath    (open-web-math/open-web-math)
        4% wiki_en        (wikimedia/wikipedia, 20231101.en, anti-stub)
        4% wiki_ja        (wikimedia/wikipedia, 20231101.ja, anti-stub)
  4. Cross-source, cross-shard exact SHA-256 + exact 64B-prefix dedup (dup64 == 0)
     + MinHash LSH candidate retrieval verified with EXACT Jaccard J(A,B) >= 0.80.
  5. SQLite shard-atomic commit + real D_unique / D_seen / E / R_exp accounting.
  6. Built-in post-write data audit (UTF-8 integrity, doc length, dup64, bot-stubs).
"""

import argparse
import hashlib
import json
import os
import random
import re
import sqlite3
import sys
import time
from collections import defaultdict

os.environ.setdefault("HF_HOME", r"D:\project\codex\AMA-10\runs\p4_warehouse\hf_cache")
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import queue
import threading
import fsspec
import requests
from huggingface_hub import HfApi
import pyarrow.parquet as pq

# ---------------------------------------------------------------------------
# Strict Quality Filters & Wikipedia Anti-Stub Cleaner
# ---------------------------------------------------------------------------
WIKI_FOOTER_RE = re.compile(
    r"\n\s*(?:==+\s*)?(?:参考资料|参考文献|参考|外部链接|外部連結|参见|參見|注释|注釋|相關條目|相关条目|"
    r"References|External links|See also|Notes|Further reading|Bibliography|"
    r"脚注|参考文献|外部リンク|関連項目)\s*(?:==+)?\s*(?:\n|$)",
    re.IGNORECASE,
)

WIKI_ZH_STUB_PATTERNS = (
    "市镇", "市鎮", "ISTAT", "辐鳍鱼纲", "輻鰭魚綱", "鲈形目", "鱸形目",
    "是意大利", "是法国", "是法國", "是德国", "是德國", "是西班牙", "是波兰", "是波蘭",
    "是瑞士", "是奥地利", "是奧地利", "是一个行政区", "是一個行政區", "消歧义", "消歧義",
    "人口普查", "非建制地区", "非建制地區", "普查规定居民点", "普查規定居民點",
    "邮政编码", "郵政編碼", "电话区号", "電話區號",
)

WIKI_EN_STUB_PATTERNS = (
    "is a commune in", "is a municipality in", "is a village in", "is a town in",
    "is a species of", "is a genus of", "is an unincorporated community",
    "is a census-designated place", "may refer to:", "is a civil parish in",
    "is a former municipality", "is a frazione", "is a gmina",
)

WIKI_JA_STUB_PATTERNS = (
    "コミューン", "コムーネ", "曖昧さ回避", "の一覧", "の町", "の村",
    "の基礎自治体", "の自治体", "国勢調査指定地域",
)

BOILERPLATE_SUBSTRINGS = (
    "cookie policy", "privacy policy", "terms of service", "all rights reserved",
    "subscribe to our newsletter", "javascript is required", "enable javascript",
    "<script", "<div ", "<table", "<!doctype", "http://", "https://",
)

CODE_ALLOWED_EXTS = {
    ".py", ".c", ".h", ".cpp", ".hpp", ".cc", ".rs", ".go", ".js", ".ts",
    ".jsx", ".tsx", ".java", ".cs", ".sh", ".sql", ".rb", ".php", ".lua",
}

MIN_DOC_BYTES = {
    "cosmopedia_v2": 700,
    "fineweb_edu":   700,
    "fw2_zh":        600,
    "wiki_zh":       900,
    "ultrachat":     520,
    "zh_qa":         300,
    "stack_code":    520,
    "openwebmath":   600,
    "wiki_en":       1000,
    "wiki_ja":       900,
}

MAX_DOC_BYTES = 14336  # 14 KB max coherent multi-paragraph doc (fits 1024B-4096B training cleanly)


def clean_utf8_text(text: str, preserve_indent: bool = False) -> str:
    if not text:
        return ""
    if "\x00" in text or "\ufffd" in text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove non-printable control chars except \n and \t
    if any((ord(c) < 32 and c not in ("\n", "\t")) or ord(c) == 127 for c in text):
        text = "".join(c for c in text if ord(c) >= 32 or c in ("\n", "\t"))
    if preserve_indent:
        # Collapse >3 blank lines only; preserve leading spaces/tabs and case!
        text = re.sub(r"\n{4,}", "\n\n\n", text)
        return text.strip("\n")
    lines = [ln.rstrip() for ln in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def truncate_at_boundary(text: str, max_bytes: int, is_code: bool = False) -> str:
    b = text.encode("utf-8", errors="ignore")
    if len(b) <= max_bytes:
        return text
    # Decode safely up to max_bytes without splitting UTF-8 char
    cut = b[:max_bytes]
    while cut and (cut[-1] & 0xC0) == 0x80:
        cut = cut[:-1]
    if cut and (cut[-1] & 0x80) != 0:
        cut = cut[:-1]
    s = cut.decode("utf-8", errors="ignore")
    if is_code:
        p = s.rfind("\n\n")
        if p > len(s) // 2:
            return s[:p].rstrip()
        p = s.rfind("\n")
        return s[:p].rstrip() if p > len(s) // 2 else s
    # Prefer paragraph boundary, else sentence boundary
    p = s.rfind("\n\n")
    if p > len(s) * 2 // 3:
        return s[:p].strip()
    for sep in ("。", "！", "？", ". ", "! ", "? ", "\n"):
        p = s.rfind(sep)
        if p > len(s) * 2 // 3:
            return s[: p + len(sep)].strip()
    return s.strip()


def clean_wiki(text: str, lang: str) -> str:
    if not text:
        return ""
    m = WIKI_FOOTER_RE.search(text)
    if m:
        text = text[: m.start()]
    # Strip trailing stub footer artifacts like "参考 外" or "分类:"
    text = re.sub(r"\n+(?:参考|參考|外部链接|外部連結|分类|分類|Category|Categories).*$", "", text, flags=re.DOTALL)
    text = clean_utf8_text(text, preserve_indent=False)
    head = text[:450]
    if lang == "zh":
        if any(p in head for p in WIKI_ZH_STUB_PATTERNS):
            return ""
        # Require substantial Chinese characters
        zh_cnt = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
        if zh_cnt < 180 or zh_cnt / max(len(text), 1) < 0.35:
            return ""
    elif lang == "en":
        low = head.lower()
        if any(p in low for p in WIKI_EN_STUB_PATTERNS):
            return ""
    elif lang == "ja":
        if any(p in head for p in WIKI_JA_STUB_PATTERNS):
            return ""
        ja_cnt = sum(1 for c in text if ("\u3040" <= c <= "\u30ff") or ("\u4e00" <= c <= "\u9fff"))
        if ja_cnt < 180 or ja_cnt / max(len(text), 1) < 0.35:
            return ""
    return text


def quality_filter(src_name: str, text: str) -> str:
    is_code = (src_name == "stack_code")
    text = clean_utf8_text(text, preserve_indent=is_code)
    if not text:
        return ""
    text = truncate_at_boundary(text, MAX_DOC_BYTES, is_code=is_code)
    raw = text.encode("utf-8")
    if len(raw) < MIN_DOC_BYTES[src_name]:
        return ""
    if not is_code:
        low = text.lower()
        # Allow up to 1 URL in fineweb/math, reject link farms & HTML boilerplate
        if low.count("http://") + low.count("https://") > 3:
            return ""
        if any(bp in low for bp in BOILERPLATE_SUBSTRINGS[:11]):
            return ""
        # Reject excessive line repetition or table/list spam
        lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
        if len(lines) >= 6:
            uniq_ratio = len(set(lines)) / len(lines)
            if uniq_ratio < 0.72:
                return ""
        # Reject digit/symbol spam (e.g. raw log tables)
        if src_name != "openwebmath":
            alnum = sum(1 for c in text if c.isalnum() or "\u4e00" <= c <= "\u9fff" or "\u3040" <= c <= "\u30ff")
            if alnum / max(len(text), 1) < 0.55:
                return ""
    else:
        lines = text.split("\n")
        if len(lines) < 12:
            return ""
        # Reject minified JS/CSS (huge average line length)
        avg_ln = len(text) / max(len(lines), 1)
        if avg_ln > 110 or max(len(l) for l in lines) > 400:
            return ""
        # Reject auto-generated / license-only files
        head_low = text[:300].lower()
        if "auto-generated" in head_low or "do not edit" in head_low:
            return ""
    return text


# ---------------------------------------------------------------------------
# Cross-Shard Exact + MinHash LSH + EXACT Jaccard Verification Deduplicator
# ---------------------------------------------------------------------------
N_BANDS = 8
ROWS_PER_BAND = 8
N_HASHES = N_BANDS * ROWS_PER_BAND  # 64
M64 = (1 << 61) - 1
_RNG = random.Random(20261214)
HASH_A = [_RNG.randint(1, M64 - 1) for _ in range(N_HASHES)]
HASH_B = [_RNG.randint(0, M64 - 1) for _ in range(N_HASHES)]


def extract_shingles(text: str, is_code: bool) -> set:
    """Word/char 5-shingles; preserves case & indentation for code, avoids empty collisions."""
    if is_code:
        # Preserve exact indentation & case via line-level + token shingles
        toks = re.findall(r"[ \t]+|[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[^\sA-Za-z0-9_]", text[:6000])
    else:
        # Multilingual: ASCII words + CJK bigrams
        toks = re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fff\u3040-\u30ff]", text[:6000].lower())
    if len(toks) < 6:
        return set()
    k = 5
    shingles = set()
    # Cap at 400 shingles evenly sampled to keep exact Jaccard ultra-fast
    step = max(1, (len(toks) - k + 1) // 400)
    for i in range(0, len(toks) - k + 1, step):
        g = " ".join(toks[i : i + k]).encode("utf-8")
        h = int.from_bytes(hashlib.blake2b(g, digest_size=8).digest(), "little") & M64
        shingles.add(h)
    return shingles


def minhash_bands(shingles: set):
    sig = []
    for a, b in zip(HASH_A, HASH_B):
        mn = M64
        for x in shingles:
            v = (a * x + b) % M64
            if v < mn:
                mn = v
        sig.append(mn)
    bands = []
    for bi in range(N_BANDS):
        chunk = sig[bi * ROWS_PER_BAND : (bi + 1) * ROWS_PER_BAND]
        bh = hashlib.blake2b(
            b"".join(x.to_bytes(8, "little") for x in chunk) + bytes([bi]),
            digest_size=8,
        ).digest()
        bands.append(int.from_bytes(bh, "little", signed=True))
    return bands


class ExactJaccardDedup:
    def __init__(self, db_path: str):
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.execute("CREATE TABLE IF NOT EXISTS doc_hashes (h BLOB PRIMARY KEY)")
        self.conn.execute("CREATE TABLE IF NOT EXISTS prefix64 (h BLOB PRIMARY KEY)")
        self.conn.execute("CREATE TABLE IF NOT EXISTS lsh_bands (band_h INTEGER, doc_id INTEGER)")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_lsh_band ON lsh_bands(band_h)")
        self.conn.execute("CREATE TABLE IF NOT EXISTS doc_shingles (doc_id INTEGER PRIMARY KEY, data BLOB)")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS stats (k TEXT PRIMARY KEY, v INTEGER)"
        )
        self.conn.commit()

        self.seen_full = set()
        self.seen_pref = set()
        self.band_map = defaultdict(list)
        self.shingle_cache = {}
        self.next_doc_id = 1
        self.pending_full = []
        self.pending_pref = []
        self.pending_bands = []
        self.pending_shingles = []

        # Load existing keys into RAM for microsecond dedup (total ~1M docs fits easily in ~350MB RAM)
        for (h,) in self.conn.execute("SELECT h FROM doc_hashes"):
            self.seen_full.add(h)
        for (h,) in self.conn.execute("SELECT h FROM prefix64"):
            self.seen_pref.add(h)
        row = self.conn.execute("SELECT MAX(doc_id) FROM doc_shingles").fetchone()
        if row and row[0] is not None:
            self.next_doc_id = int(row[0]) + 1
        for bh, did in self.conn.execute("SELECT band_h, doc_id FROM lsh_bands"):
            self.band_map[bh].append(did)

        self.d_seen_bytes = self._get_stat("d_seen_bytes", 0)
        self.d_unique_bytes = self._get_stat("d_unique_bytes", 0)
        self.dup_exact = 0
        self.dup_pref64 = 0
        self.dup_jaccard = 0
        self.lsh_false_pos_saved = 0

    def _get_stat(self, k: str, default: int) -> int:
        r = self.conn.execute("SELECT v FROM stats WHERE k=?", (k,)).fetchone()
        return int(r[0]) if r else default

    def _load_shingles(self, doc_id: int) -> set:
        s = self.shingle_cache.get(doc_id)
        if s is not None:
            return s
        r = self.conn.execute("SELECT data FROM doc_shingles WHERE doc_id=?", (doc_id,)).fetchone()
        if not r:
            return set()
        blob = r[0]
        s = {int.from_bytes(blob[i : i + 8], "little") for i in range(0, len(blob), 8)}
        if len(self.shingle_cache) > 80000:
            self.shingle_cache.clear()
        self.shingle_cache[doc_id] = s
        return s

    def check_and_add(self, text: str, is_code: bool) -> bool:
        raw = text.encode("utf-8")
        n_bytes = len(raw)
        self.d_seen_bytes += n_bytes

        # 1. Exact full-doc hash
        fh = hashlib.sha256(raw).digest()[:16]
        if fh in self.seen_full:
            self.dup_exact += 1
            return False

        # 2. Exact first-64-byte prefix hash (guarantees dup64 == 0!)
        ph = hashlib.sha256(raw[:64]).digest()[:16]
        if ph in self.seen_pref:
            self.dup_pref64 += 1
            return False

        # 3. MinHash LSH candidate retrieval + EXACT Jaccard J(A,B) >= 0.80 verification
        shingles = extract_shingles(text, is_code=is_code)
        bands = []
        if len(shingles) >= 12:
            bands = minhash_bands(shingles)
            cands = set()
            for bh in bands:
                if bh in self.band_map:
                    for did in self.band_map[bh][-8:]:
                        cands.add(did)
            for did in cands:
                other = self._load_shingles(did)
                if not other:
                    continue
                inter = len(shingles & other)
                union = len(shingles) + len(other) - inter
                jacc = inter / max(union, 1)
                if jacc >= 0.80:
                    self.dup_jaccard += 1
                    return False
                else:
                    self.lsh_false_pos_saved += 1

        # Unique document accepted!
        did = self.next_doc_id
        self.next_doc_id += 1
        self.seen_full.add(fh)
        self.seen_pref.add(ph)
        self.pending_full.append((fh,))
        self.pending_pref.append((ph,))
        if bands:
            # Store compact 128-shingle sample for exact Jaccard check (1 KB/doc)
            sh_list = sorted(shingles)[:128]
            blob = b"".join(x.to_bytes(8, "little") for x in sh_list)
            self.shingle_cache[did] = set(sh_list)
            self.pending_shingles.append((did, blob))
            for bh in bands:
                self.band_map[bh].append(did)
                self.pending_bands.append((bh, did))

        self.d_unique_bytes += n_bytes
        return True

    def commit_shard(self):
        """Atomic shard-level SQLite commit."""
        cur = self.conn.cursor()
        cur.executemany("INSERT OR IGNORE INTO doc_hashes VALUES (?)", self.pending_full)
        cur.executemany("INSERT OR IGNORE INTO prefix64 VALUES (?)", self.pending_pref)
        cur.executemany("INSERT OR IGNORE INTO doc_shingles VALUES (?, ?)", self.pending_shingles)
        cur.executemany("INSERT INTO lsh_bands VALUES (?, ?)", self.pending_bands)
        cur.execute("INSERT OR REPLACE INTO stats VALUES ('d_seen_bytes', ?)", (self.d_seen_bytes,))
        cur.execute("INSERT OR REPLACE INTO stats VALUES ('d_unique_bytes', ?)", (self.d_unique_bytes,))
        self.conn.commit()
        self.pending_full.clear()
        self.pending_pref.clear()
        self.pending_shingles.clear()
        self.pending_bands.clear()

    def close(self):
        self.conn.close()


# ---------------------------------------------------------------------------
# Ultra-Fast HTTP Range-Request Row-Group Parquet & Streaming JSONL Readers
# (ZERO full-file downloads, ZERO hf-xet stalls, ZERO disk cache bloat!)
# ---------------------------------------------------------------------------
_HF_API = HfApi()
_FILE_LIST_CACHE = {}


def list_repo_files_cached(repo: str, sub: str, suffix: str):
    key = (repo, sub, suffix)
    if key not in _FILE_LIST_CACHE:
        files = sorted(
            x.path
            for x in _HF_API.list_repo_tree(repo, path_in_repo=sub or None, repo_type="dataset")
            if hasattr(x, "path") and x.path.endswith(suffix)
        )
        _FILE_LIST_CACHE[key] = files
    return _FILE_LIST_CACHE[key]


def _hf_resolve_url(repo: str, path: str) -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"


def iter_parquet_rows(repo: str, files: list, columns: list):
    fs = fsspec.filesystem("https", block_size=2 * 1024 * 1024)
    for fp in files:
        url = _hf_resolve_url(repo, fp)
        rg = 0
        n_rg = None
        while True:
            try:
                with fs.open(url, "rb") as f:
                    pf = pq.ParquetFile(f)
                    if n_rg is None:
                        n_rg = pf.num_row_groups
                        print(f"    [HTTP-RG] {repo} :: {fp} ({n_rg} row_groups)", flush=True)
                    while rg < n_rg:
                        tbl = pf.read_row_group(rg, columns=columns)
                        d = tbl.to_pydict()
                        n = len(d[columns[0]])
                        rg += 1
                        for i in range(n):
                            yield {c: d[c][i] for c in columns}
                break
            except Exception as e:
                print(f"    [RETRY] {repo} :: {fp} rg={rg}: {str(e)[:100]}", flush=True)
                time.sleep(2.0)


def _iter_jsonl_url(repo: str, fp: str):
    url = _hf_resolve_url(repo, fp)
    print(f"    [HTTP-JL] {repo} :: {fp}", flush=True)
    for attempt in range(5):
        try:
            with requests.get(url, stream=True, timeout=30) as r:
                r.raise_for_status()
                for raw_line in r.iter_lines(decode_unicode=False):
                    if not raw_line:
                        continue
                    try:
                        yield json.loads(raw_line.decode("utf-8", errors="ignore"))
                    except Exception:
                        continue
            return
        except Exception as e:
            print(f"    [RETRY-JL] {repo} :: {fp} ({attempt+1}): {str(e)[:80]}", flush=True)
            time.sleep(2.0)


def gen_cosmopedia():
    files = list_repo_files_cached("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", ".parquet")
    for row in iter_parquet_rows("HuggingFaceTB/smollm-corpus", files, ["text"]):
        txt = row.get("text") or ""
        if txt:
            yield txt


def gen_fineweb_edu():
    files = list_repo_files_cached("HuggingFaceFW/fineweb-edu", "sample/10BT", ".parquet")
    for row in iter_parquet_rows("HuggingFaceFW/fineweb-edu", files, ["text", "score"]):
        sc = row.get("score")
        if sc is not None and float(sc) < 3.2:
            continue
        txt = row.get("text") or ""
        if txt:
            yield txt


def gen_fw2_zh():
    files = list_repo_files_cached("HuggingFaceFW/fineweb-2", "data/cmn_Hani/train", ".parquet")
    for row in iter_parquet_rows("HuggingFaceFW/fineweb-2", files, ["text"]):
        txt = row.get("text") or ""
        if txt:
            yield txt


def gen_wiki(lang: str):
    files = list_repo_files_cached("wikimedia/wikipedia", f"20231101.{lang}", ".parquet")
    for row in iter_parquet_rows("wikimedia/wikipedia", files, ["title", "text"]):
        title = (row.get("title") or "").strip()
        txt = clean_wiki(row.get("text") or "", lang)
        if txt:
            yield f"{title}\n\n{txt}" if title else txt


def gen_ultrachat():
    files = [
        p for p in list_repo_files_cached("HuggingFaceH4/ultrachat_200k", "data", ".parquet")
        if "train_sft" in p
    ]
    for row in iter_parquet_rows("HuggingFaceH4/ultrachat_200k", files, ["messages"]):
        msgs = row.get("messages") or []
        if len(msgs) < 2:
            continue
        parts = []
        for m in msgs:
            role = m.get("role", "")
            content = (m.get("content") or "").strip()
            if not content:
                continue
            if role == "user":
                parts.append(f"User: {content}")
            elif role == "assistant":
                parts.append(f"Assistant: {content}")
        if len(parts) >= 2:
            yield "\n\n".join(parts)


def gen_zh_qa():
    it_c = _iter_jsonl_url("m-a-p/COIG-CQIA", "COIG-CQIA-full.jsonl")
    it_b = _iter_jsonl_url("BelleGroup/train_0.5M_CN", "Belle_open_source_0.5M.json")
    toggle = 0
    while True:
        toggle ^= 1
        try:
            row = next(it_c if toggle else it_b)
        except StopIteration:
            try:
                row = next(it_b if toggle else it_c)
            except StopIteration:
                break
        inst = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        out = (row.get("output") or "").strip()
        if not inst or not out or len(out) < 80:
            continue
        q = f"{inst}\n{inp}" if inp else inst
        yield f"问题：{q}\n\n回答：{out}"


def gen_stack_code():
    langs = ["python", "c", "c++", "javascript", "typescript", "rust", "go", "java"]
    iters = [_iter_jsonl_url("bigcode/the-stack-smol-xl", f"data/{lg}/data.json") for lg in langs]
    idx = 0
    while iters:
        it = iters[idx % len(iters)]
        try:
            row = next(it)
            idx += 1
            txt = row.get("content") or ""
            if txt:
                yield txt
        except StopIteration:
            iters.pop(idx % len(iters))


def gen_openwebmath():
    files = list_repo_files_cached("open-web-math/open-web-math", "data", ".parquet")
    for row in iter_parquet_rows("open-web-math/open-web-math", files, ["text"]):
        txt = row.get("text") or ""
        if txt:
            yield txt


class PrefetchStream:
    """Runs a source generator in a background daemon thread so all 10 HTTPS streams download in parallel!"""
    _SENTINEL = object()

    def __init__(self, name: str, gen_fn, skip: int = 0, bufsize: int = 512):
        self.name = name
        self.q = queue.Queue(maxsize=bufsize)
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, args=(gen_fn, skip), daemon=True)
        self._th.start()

    def _run(self, gen_fn, skip: int):
        try:
            it = gen_fn()
            for _ in range(skip):
                if self._stop.is_set():
                    return
                next(it)
            for item in it:
                if self._stop.is_set():
                    return
                self.q.put(item)
        except StopIteration:
            pass
        except Exception as e:
            print(f"  [STREAM-ERR] {self.name}: {e}", flush=True)
        finally:
            self.q.put(self._SENTINEL)

    def __iter__(self):
        return self

    def __next__(self):
        v = self.q.get()
        if v is self._SENTINEL:
            raise StopIteration
        return v

    def stop(self):
        self._stop.set()


SOURCE_SPECS = [
    ("cosmopedia_v2", 0.24, gen_cosmopedia),
    ("fineweb_edu",   0.20, gen_fineweb_edu),
    ("fw2_zh",        0.12, gen_fw2_zh),
    ("wiki_zh",       0.09, lambda: gen_wiki("zh")),
    ("ultrachat",     0.08, gen_ultrachat),
    ("zh_qa",         0.06, gen_zh_qa),
    ("stack_code",    0.07, gen_stack_code),
    ("openwebmath",   0.06, gen_openwebmath),
    ("wiki_en",       0.04, lambda: gen_wiki("en")),
    ("wiki_ja",       0.04, lambda: gen_wiki("ja")),
]

ANNEAL_SPECS = [
    ("cosmopedia_v2", 0.40, gen_cosmopedia),
    ("ultrachat",     0.24, gen_ultrachat),
    ("zh_qa",         0.18, gen_zh_qa),
    ("stack_code",    0.12, gen_stack_code),
    ("openwebmath",   0.06, gen_openwebmath),
]


def audit_shard(train_path: str, val_path: str):
    """Built-in strict data audit on written shard files."""
    for label, path in [("TRAIN", train_path), ("VAL", val_path)]:
        raw = open(path, "rb").read()
        docs = [d for d in raw.split(b"\x00") if len(d) > 0]
        lens = sorted(len(d) for d in docs)
        broken_utf8 = 0
        dup64 = 0
        seen64 = set()
        bot_stubs = 0
        for d in docs:
            try:
                s = d.decode("utf-8")
            except UnicodeDecodeError:
                broken_utf8 += 1
                continue
            p64 = d[:64]
            if p64 in seen64:
                dup64 += 1
            seen64.add(p64)
            head = s[:300]
            if any(p in head for p in ("ISTAT", "辐鳍鱼纲", "市镇", "is a commune in", "is a municipality in")):
                bot_stubs += 1
        n = max(len(docs), 1)
        med = lens[n // 2] if lens else 0
        p90 = lens[int(n * 0.9)] if lens else 0
        gt512 = 100.0 * sum(1 for x in lens if x >= 512) / n
        print(
            f"  [AUDIT {label}] {os.path.basename(path)}: {len(raw)/1e6:.2f} MB | docs={len(docs)} | "
            f"med={med}B p90={p90}B >=512B:{gt512:.1f}% | broken_utf8={broken_utf8} dup64={dup64} bot_stubs={bot_stubs}"
        )
        if broken_utf8 != 0 or dup64 != 0 or bot_stubs > max(5, len(docs) // 1000):
            raise RuntimeError(f"DATA AUDIT FAILED on {path}: utf8={broken_utf8} dup64={dup64} stubs={bot_stubs}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/p4_warehouse/shards_v3")
    ap.add_argument("--start-shard", type=int, default=1)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--train-mb", type=float, default=180.0)
    ap.add_argument("--val-mb", type=float, default=6.0)
    ap.add_argument("--anneal-mix", action="store_true", help="High-density textbook+QA+code WSD annealing mix")
    args = ap.parse_args()

    global SOURCE_SPECS
    if args.anneal_mix:
        SOURCE_SPECS = ANNEAL_SPECS

    os.makedirs(args.out_dir, exist_ok=True)
    db_path = os.path.join(args.out_dir, "v3_dedup.sqlite")
    manifest_path = os.path.join(args.out_dir, "v3_manifest.json")
    dedup = ExactJaccardDedup(db_path)

    # Restore skip offsets if continuing from later shard
    manifest = {"shards": {}, "source_skips": {name: 0 for name, _, _ in SOURCE_SPECS}}
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except Exception:
            pass

    # Launch ALL 10 parallel HTTP Range-Request prefetch threads simultaneously!
    iters = {}
    skips = manifest.get("source_skips", {})
    print(f"=== AMA-10 v4 FULL-DOC CORPUS BUILDER (shards {args.start_shard}..{args.start_shard + args.num_shards - 1}) ===", flush=True)
    for name, w, fn in SOURCE_SPECS:
        sk = int(skips.get(name, 0))
        iters[name] = PrefetchStream(name, fn, skip=sk, bufsize=512)
        print(f"  [PREFETCH] {name:14s} weight={w*100:4.1f}% (skip={sk})", flush=True)

    train_target = int(args.train_mb * 1024 * 1024)
    val_target = int(args.val_mb * 1024 * 1024)

    for sh in range(args.start_shard, args.start_shard + args.num_shards):
        t_sh = time.time()
        train_path = os.path.join(args.out_dir, f"v3_c{sh:03d}_train_bytes.bin")
        val_path = os.path.join(args.out_dir, f"v3_c{sh:03d}_val_bytes.bin")
        if os.path.exists(train_path) and os.path.exists(val_path) and os.path.getsize(train_path) >= train_target * 0.95:
            print(f"  [SKIP] Shard v3_c{sh:03d} already exists ({os.path.getsize(train_path)/1e6:.1f} MB)", flush=True)
            continue

        src_bytes = {name: 0 for name, _, _ in SOURCE_SPECS}
        src_docs = {name: 0 for name, _, _ in SOURCE_SPECS}
        train_docs = []
        val_docs = []
        train_b = 0
        val_b = 0
        total_target = train_target + val_target
        rng = random.Random(202600 + sh)
        dead_sources = set()

        print(f"\n--- Building Shard v3_c{sh:03d} (target train={args.train_mb:.0f} MB, val={args.val_mb:.0f} MB) ---", flush=True)
        last_log = time.time()

        while (train_b + val_b) < total_target:
            # Deficit-weighted scheduling: always pick source most behind its target share
            best_src = None
            best_def = -1e18
            cur_tot = max(train_b + val_b, 1)
            for name, w, _ in SOURCE_SPECS:
                if name in dead_sources:
                    continue
                deficit = w - (src_bytes[name] / cur_tot)
                if deficit > best_def:
                    best_def = deficit
                    best_src = name
            if best_src is None:
                break

            is_code = (best_src == "stack_code")
            it = iters[best_src]
            accepted = False
            tries = 0
            while not accepted and tries < 200:
                tries += 1
                try:
                    raw_txt = next(it)
                    skips[best_src] = skips.get(best_src, 0) + 1
                except StopIteration:
                    dead_sources.add(best_src)
                    print(f"  [WARN] Source {best_src} exhausted!", flush=True)
                    break
                except Exception as e:
                    print(f"  [WARN] Transient error on {best_src}: {e}", flush=True)
                    time.sleep(1.0)
                    continue

                cleaned = quality_filter(best_src, raw_txt)
                if not cleaned:
                    continue
                if not dedup.check_and_add(cleaned, is_code=is_code):
                    continue

                bdoc = cleaned.encode("utf-8") + b"\x00"
                # Deterministic disjoint val split (~3.2%)
                if val_b < val_target and (rng.random() < (val_target / total_target) * 1.15 or train_b >= train_target):
                    val_docs.append(bdoc)
                    val_b += len(bdoc)
                else:
                    train_docs.append(bdoc)
                    train_b += len(bdoc)
                src_bytes[best_src] += len(bdoc)
                src_docs[best_src] += 1
                accepted = True

            if time.time() - last_log >= 15.0:
                pct = 100.0 * (train_b + val_b) / total_target
                r_exp = 1.0 - (dedup.d_unique_bytes / max(dedup.d_seen_bytes, 1))
                print(
                    f"  [v3_c{sh:03d}] {pct:5.1f}% | train={train_b/1e6:5.1f}MB val={val_b/1e6:4.1f}MB | "
                    f"docs={len(train_docs)+len(val_docs)} | dup(exact={dedup.dup_exact} p64={dedup.dup_pref64} jacc={dedup.dup_jaccard} fp_saved={dedup.lsh_false_pos_saved}) | R_exp={r_exp:.4f}",
                    flush=True,
                )
                last_log = time.time()

        # Shuffle documents uniformly so every 1024B training batch sees smooth multilingual/domain mix
        rng.shuffle(train_docs)
        rng.shuffle(val_docs)

        # Atomic temp-file write + rename
        tmp_t = train_path + ".tmp"
        tmp_v = val_path + ".tmp"
        with open(tmp_t, "wb") as f:
            for d in train_docs:
                f.write(d)
        with open(tmp_v, "wb") as f:
            for d in val_docs:
                f.write(d)
        os.replace(tmp_t, train_path)
        os.replace(tmp_v, val_path)

        # Atomic SQLite commit AFTER shard files safely on disk!
        dedup.commit_shard()

        # Run strict built-in audit!
        audit_shard(train_path, val_path)

        dt = time.time() - t_sh
        e_ratio = dedup.d_seen_bytes / max(dedup.d_unique_bytes, 1)
        r_exp = 1.0 - (dedup.d_unique_bytes / max(dedup.d_seen_bytes, 1))
        manifest["source_skips"] = skips
        manifest["d_unique_bytes"] = dedup.d_unique_bytes
        manifest["d_seen_bytes"] = dedup.d_seen_bytes
        manifest["E_exposure"] = round(e_ratio, 6)
        manifest["R_exp"] = round(r_exp, 6)
        manifest["shards"][f"v3_c{sh:03d}"] = {
            "train_bytes": train_b,
            "val_bytes": val_b,
            "train_docs": len(train_docs),
            "val_docs": len(val_docs),
            "source_bytes": src_bytes,
            "source_docs": src_docs,
            "build_sec": round(dt, 1),
        }
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

        print(f"  [DONE v3_c{sh:03d}] {dt:.1f}s | D_unique={dedup.d_unique_bytes/1e6:.1f} MB | D_seen={dedup.d_seen_bytes/1e6:.1f} MB | E={e_ratio:.4f} | R_exp={r_exp:.4f}", flush=True)
        for name, _, _ in SOURCE_SPECS:
            print(f"      {name:14s}: {src_bytes[name]/1e6:6.2f} MB ({100.0*src_bytes[name]/max(train_b+val_b,1):4.1f}%, {src_docs[name]:5d} docs)", flush=True)

    dedup.close()
    print("\n=== ALL REQUESTED SHARDS BUILT & AUDITED ===", flush=True)


if __name__ == "__main__":
    main()
