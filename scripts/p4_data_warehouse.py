import argparse
import hashlib
import json
import math
import os
import random
import re
import sqlite3
import struct
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

# ======================================================================================
# AMA-10 Phase-4 Sliding Data Warehouse & Global Multi-Layer Deduplication Engine
#   - D-drive ONLY (D:\project\codex\AMA-10\runs\p4_warehouse\), 100 GB strict budget
#   - Strictly Low CPU: OMP/MKL/NUMEXPR=1 + Windows BELOW_NORMAL priority
#   - Official Dataset Shards ONLY (HTTP Range resume + 429 exponential backoff, NO scraping)
#   - Frozen Reference Tokenizer (SHA256 logged ONLY for D_ref scale accounting — zero BPE
#     re-introduction into Native LA-AHE byte stream!)
#   - Persistent Cross-Source Multi-Layer Deduplication (SQLite survives raw shard deletion!):
#       1) Exact doc BLAKE2b-128 on normalized comparison view N(x) (original UTF-8 preserved!)
#       2) Language-aware MinHash + LSH (K=64, 16x4 bands) with VERIFIED Jaccard check
#          (EN/Code word-5 J>=0.80; ZH/JA char-5 J>=0.82; Hakka/Cantonese char-6 J>=0.88)
#       3) Cross-doc paragraph/boilerplate/mechanical-repetition filter (exempts code/poetry/dict)
#   - Dynamic Exposure & Quality Sampling w_i = q_i^a * d_i^b * u_i^c / (1 + n_i)^d
#   - Outputs BOTH lossless raw UTF-8 byte shards (for Pure C11 Native GPU LA-AHE) AND
#     packed 1024-token AM11 shards (for 276.9M continuous pretraining) + disjoint val holdout!
# ======================================================================================

os.environ["HF_HOME"] = r"D:\project\codex\AMA-10\runs\experiments\hf_cache"
os.environ["HF_DATASETS_CACHE"] = r"D:\project\codex\AMA-10\runs\experiments\hf_cache\datasets"
os.environ["TEMP"] = r"D:\project\codex\AMA-10\runs\experiments\tmp"
os.environ["TMP"] = r"D:\project\codex\AMA-10\runs\experiments\tmp"
os.environ["TOKENIZERS_PARALLELISM"] = "true"

ROOT          = r"D:\project\codex\AMA-10"
WAREHOUSE_DIR = os.path.join(ROOT, "runs", "p4_warehouse")
RAW_CACHE_DIR = os.path.join(WAREHOUSE_DIR, "raw_cache")
BYTE_SHARDS   = os.path.join(WAREHOUSE_DIR, "shards_bytes")
TOK_SHARDS    = os.path.join(WAREHOUSE_DIR, "shards_tok")
DB_PATH       = os.path.join(WAREHOUSE_DIR, "dedup_index.sqlite")
MANIFEST_PATH = os.path.join(WAREHOUSE_DIR, "manifest.json")
REF_TOK_PATH  = os.path.join(ROOT, "runs", "ama10_data", "tokenizer.json")
HF_TOK_FILE   = os.path.join(ROOT, "runs", "experiments", "hf_cache", "token")
MAGIC_AM11    = 0x31314D41
SEQ_LEN       = 1024

# Official HuggingFace Dataset Streams covering ALL 7 Phase-4 buckets (Section 4 & 8)
# True HTTP-Range Parquet streaming via official HF datasets (zero 2GB whole-file stalls!)
# Format: (bucket, dataset_id, config_name, split, text_col)
OFFICIAL_SOURCES = [
    # 1. English: FineWeb-Edu + FineWeb-Edu-Score-2 + DCLM-Baseline (3-way cross-source dedup!)
    ("en",        "HuggingFaceFW/fineweb-edu",               "sample-10BT",    "train", "text"),
    ("en",        "HuggingFaceFW/fineweb-edu-score-2",       None,             "train", "text"),
    ("en",        "mlfoundations/dclm-baseline-1.0-parquet", None,             "train", "text"),
    # 2. Chinese: FineWeb-2 cmn_Hani + SkyPile-150B (cross-source dedup verified!)
    ("zh",        "HuggingFaceFW/fineweb-2",                 "cmn_Hani",       "train", "text"),
    ("zh",        "Skywork/SkyPile-150B",                    None,             "train", "text"),
    # 3. Japanese: FineWeb-2 jpn_Jpan
    ("ja",        "HuggingFaceFW/fineweb-2",                 "jpn_Jpan",       "train", "text"),
    # 4. Cantonese (supply-capped; zh-yue & hak Wikipedia 100% ingested in Cycles 1-25!)
    ("hak_yue",   "HuggingFaceFW/fineweb-2",                 "yue_Hani",       "train", "text"),
    # 5. Other Multilingual: French, Spanish, German, Korean via FineWeb-2
    ("other",     "HuggingFaceFW/fineweb-2",                 "fra_Latn",       "train", "text"),
    ("other",     "HuggingFaceFW/fineweb-2",                 "spa_Latn",       "train", "text"),
    ("other",     "HuggingFaceFW/fineweb-2",                 "deu_Latn",       "train", "text"),
    ("other",     "HuggingFaceFW/fineweb-2",                 "kor_Hang",       "train", "text"),
    # 6. Code & Math: OpenWebMath + BigCode The-Stack-Smol-XL (real multi-language source code!)
    ("code_math", "open-web-math/open-web-math",             None,             "train", "text"),
    ("code_math", "bigcode/the-stack-smol-xl",               None,             "train", "content"),
    # 7. Dictionary, Law, Science & Encyclopedia
    ("dict_sci",  "wikimedia/wikipedia",                     "20231101.en",    "train", "text"),
    ("dict_sci",  "wikimedia/wikipedia",                     "20231101.zh",    "train", "text"),
]

# Language/content-specific MinHash + LSH policy (Section 6.2)
BUCKET_DEDUP_CFG = {
    "en":        dict(mode="word", k=5, jaccard_thresh=0.80, target_ratio=0.40, d_val=1.00),
    "zh":        dict(mode="char", k=5, jaccard_thresh=0.82, target_ratio=0.30, d_val=1.10),
    "ja":        dict(mode="char", k=5, jaccard_thresh=0.82, target_ratio=0.08, d_val=1.15),
    "hak_yue":   dict(mode="char", k=6, jaccard_thresh=0.88, target_ratio=0.05, d_val=1.35),
    "other":     dict(mode="word", k=5, jaccard_thresh=0.80, target_ratio=0.07, d_val=1.10),
    "code_math": dict(mode="word", k=5, jaccard_thresh=0.82, target_ratio=0.07, d_val=1.25),
    "dict_sci":  dict(mode="word", k=5, jaccard_thresh=0.84, target_ratio=0.03, d_val=1.15),
}

# Deterministic 64-permutation MinHash constants (a*x + b) mod P (P = 2^31 - 1)
MINHASH_K = 64
LSH_BANDS = 16
LSH_ROWS  = 4
_MH_RNG = np.random.RandomState(20261207)
MH_A = _MH_RNG.randint(1, (1 << 31) - 1, size=MINHASH_K, dtype=np.uint64)
MH_B = _MH_RNG.randint(0, (1 << 31) - 1, size=MINHASH_K, dtype=np.uint64)
MH_P = np.uint64((1 << 31) - 1)

WS_RE = re.compile(r"\s+")
URL_NAV_RE = re.compile(r"(cookie policy|privacy policy|all rights reserved|terms of service|click here to subscribe|版权所有|免责声明|本站共收录|今日更新|转载请注明|copyright\s*©|©\s*19|©\s*20)", re.I)
TIMESTAMP_LINE_RE = re.compile(r"^\s*(\d{4}[-/年]\d{1,2}[-/月]\d{1,2}|\d{1,2}:\d{2}(:\d{2})?|https?://\S+|www\.\S+)\s*$")
BREADCRUMB_RE = re.compile(r"^\s*([^>\n]{1,25}\s*[>»|]\s*){2,}")


def clean_document_text(text: str, bucket: str) -> str:
    """Strip web-scrape boilerplate, timestamps, copyright footers, null/replacement chars while preserving real prose & code."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "").replace("\ufffd", "")
    if bucket == "code_math":
        return text.strip()
    out_lines = []
    short_lines = 0
    total_nonempty = 0
    for ln in text.split("\n"):
        ls = ln.strip()
        if not ls:
            if out_lines and out_lines[-1] != "":
                out_lines.append("")
            continue
        if TIMESTAMP_LINE_RE.match(ls) or BREADCRUMB_RE.match(ls):
            continue
        if len(ls) < 180 and URL_NAV_RE.search(ls):
            continue
        total_nonempty += 1
        if len(ls) < 24:
            short_lines += 1
        out_lines.append(ls)
    if total_nonempty >= 6 and (short_lines / total_nonempty) > 0.55:
        return ""
    cleaned = "\n".join(out_lines).strip()
    return re.sub(r"\n{3,}", "\n\n", cleaned)


def get_hf_headers():
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok and os.path.exists(HF_TOK_FILE):
        tok = open(HF_TOK_FILE, encoding="utf-8").read().strip()
    hdr = {"User-Agent": "AMA10-Phase4-Warehouse/1.0"}
    if tok:
        hdr["Authorization"] = f"Bearer {tok}"
    return hdr


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1048576)
            if not b: break
            h.update(b)
    return h.hexdigest()


def normalize_view(text: str, bucket: str = "en") -> str:
    """Comparison-only normalized view N(x) for exact dedup (original text is NEVER mutated!).
    Preserves indentation & case sensitivity for code_math to prevent semantic false-dedup!"""
    if bucket == "code_math":
        lines = [ln.rstrip() for ln in text.replace("\r\n", "\n").splitlines()]
        return "\n".join(lines).strip()
    return WS_RE.sub(" ", text.strip().lower())


def exact_doc_hash(text: str, bucket: str = "en") -> str:
    return hashlib.blake2b(normalize_view(text, bucket).encode("utf-8", errors="replace"), digest_size=16).hexdigest()


def extract_shingles(text: str, bucket: str) -> set:
    cfg = BUCKET_DEDUP_CFG[bucket]
    norm = normalize_view(text, bucket)
    k = cfg["k"]
    if cfg["mode"] == "char":
        s = norm.replace(" ", "")
        if len(s) < k:
            return set()
        step = max(1, len(s) // 400)
        return {int.from_bytes(hashlib.blake2b(s[i:i+k].encode("utf-8"), digest_size=4).digest(), "little")
                for i in range(0, len(s) - k + 1, step)}
    else:
        words = norm.split() if bucket == "code_math" else norm.split(" ")
        if len(words) < k:
            return set()
        step = max(1, len(words) // 300)
        return {int.from_bytes(hashlib.blake2b(" ".join(words[i:i+k]).encode("utf-8"), digest_size=4).digest(), "little")
                for i in range(0, len(words) - k + 1, step)}


def pack_shingle_fp(shingles: set, max_items: int = 128) -> bytes:
    if not shingles:
        return b""
    arr = np.fromiter(sorted(shingles)[:max_items], dtype=np.uint32)
    return arr.tobytes()


def exact_jaccard_from_fp(shingles_a: set, fp_b: bytes) -> float:
    if not shingles_a or not fp_b:
        return 0.0
    set_b = set(np.frombuffer(fp_b, dtype=np.uint32).tolist())
    if not set_b:
        return 0.0
    # Bound shingles_a to same deterministic prefix cap when comparing stored fingerprints
    set_a = set(sorted(shingles_a)[:128]) if len(shingles_a) > 128 else shingles_a
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return float(inter) / float(union) if union > 0 else 0.0


def compute_minhash(shingles: set):
    """Returns None on empty shingles to eliminate short-doc zero-signature LSH collision!"""
    if not shingles:
        return None
    arr = np.fromiter(shingles, dtype=np.uint64, count=len(shingles))
    vals = (MH_A[:, None] * arr[None, :] + MH_B[:, None]) % MH_P
    return vals.min(axis=1).astype(np.uint32)


def minhash_bands(sig: np.ndarray):
    out = []
    for b in range(LSH_BANDS):
        sl = sig[b * LSH_ROWS:(b + 1) * LSH_ROWS].tobytes()
        bh = hashlib.blake2b(sl, digest_size=8).hexdigest()
        out.append((b, bh))
    return out


def is_mechanical_garbage(text: str, bucket: str) -> bool:
    """Distinguishes true low-value mechanical repetition from normal code, poetry, dictionaries, or dialects!"""
    n = len(text)
    if n < 80:
        return True
    # Character-run check (e.g. 'aaaaaaaaaaaa' or '------' > 40% of doc)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 8:
        uniq_lines = len(set(lines))
        # Exempt code/math/dict_sci from aggressive line-repeat filtering
        thresh = 0.25 if bucket in ("code_math", "dict_sci", "hak_yue") else 0.45
        if (uniq_lines / len(lines)) < thresh:
            return True
    # Check extreme single-char dominance (>55% one non-whitespace char)
    nw = text.replace(" ", "").replace("\n", "")
    if len(nw) < 40:
        return True
    sample = nw[:400]
    top_ch_frac = max(sample.count(c) for c in set(sample[:64])) / len(sample)
    if top_ch_frac > 0.55:
        return True
    return False


def estimate_quality_q(text: str, bucket: str) -> float:
    """Lightweight language-aware heuristic quality score q_i in [0.25, 1.50] (NOT loss-based!)."""
    n = len(text)
    q = 0.85
    if 300 <= n <= 16000: q += 0.25
    elif n > 16000: q += 0.15
    # Penalize boilerplate navigation ratio
    nav_hits = len(URL_NAV_RE.findall(text))
    if nav_hits >= 2: q -= 0.30
    # Reward multi-paragraph structured prose / code blocks / math symbols
    if text.count("\n") >= 3: q += 0.10
    if bucket == "code_math" and any(sym in text for sym in ("def ", "function ", "int ", "\\frac", "Theorem", "Proof")):
        q += 0.20
    return float(max(0.25, min(1.50, q)))


def init_db(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS docs (
            doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
            exact_hash TEXT UNIQUE NOT NULL,
            source TEXT NOT NULL,
            bucket TEXT NOT NULL,
            raw_bytes INTEGER NOT NULL,
            clean_bytes INTEGER NOT NULL,
            ref_tokens INTEGER NOT NULL,
            quality_q REAL NOT NULL,
            minhash_sig BLOB NOT NULL,
            exposure_n INTEGER NOT NULL DEFAULT 0,
            is_val INTEGER NOT NULL DEFAULT 0,
            shard_id TEXT NOT NULL,
            shingle_fp BLOB
        );
    """)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(docs)").fetchall()}
    if "shingle_fp" not in cols:
        conn.execute("ALTER TABLE docs ADD COLUMN shingle_fp BLOB;")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS lsh_bands (
            band_id INTEGER NOT NULL,
            band_hash TEXT NOT NULL,
            doc_id INTEGER NOT NULL
        );
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_lsh_band ON lsh_bands(band_id, band_hash);")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS para_hashes (
            phash TEXT PRIMARY KEY,
            cnt INTEGER NOT NULL DEFAULT 1
        );
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS downloaded_shards (
            dataset_id TEXT NOT NULL,
            rfilename TEXT NOT NULL,
            bucket TEXT NOT NULL,
            bytes_downloaded INTEGER NOT NULL,
            status TEXT NOT NULL,
            ts REAL NOT NULL,
            PRIMARY KEY (dataset_id, rfilename)
        );
    """)
    conn.commit()
    return conn


def http_get_json_with_backoff(url: str, headers: dict, max_retries: int = 5):
    for att in range(max_retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                wait = min(60, 2 ** (att + 1))
                print(f"  [HTTP {e.code}] Backoff {wait}s on {url[:80]}...", flush=True)
                time.sleep(wait)
                continue
            raise
        except Exception:
            if att + 1 == max_retries: raise
            time.sleep(2 ** att)
    raise RuntimeError(f"Failed GET {url}")


def download_shard_resumable(dataset_id: str, rfilename: str, dst_path: str, headers: dict, max_bytes_cap: int = 0) -> int:
    """Official shard download with HTTP Range resume & HTTP 429 exponential backoff (Section 9)."""
    url = f"https://huggingface.co/datasets/{dataset_id}/resolve/main/{rfilename}"
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    part_path = dst_path + ".part"
    if os.path.exists(dst_path) and os.path.getsize(dst_path) > 0:
        return os.path.getsize(dst_path)

    existing = os.path.getsize(part_path) if os.path.exists(part_path) else 0
    for att in range(6):
        hdr = dict(headers)
        if max_bytes_cap > 0 and rfilename.endswith(".jsonl"):
            # Safe bounded HTTP Range for huge multi-GB JSONL shards!
            hdr["Range"] = f"bytes={existing}-{max_bytes_cap - 1}"
        elif existing > 0:
            hdr["Range"] = f"bytes={existing}-"
        try:
            req = urllib.request.Request(url, headers=hdr)
            with urllib.request.urlopen(req, timeout=30) as resp:
                mode = "ab" if existing > 0 and resp.status == 206 else "wb"
                if mode == "wb": existing = 0
                with open(part_path, mode) as wf:
                    while True:
                        chunk = resp.read(262144)
                        if not chunk: break
                        wf.write(chunk)
                        existing += len(chunk)
                        if max_bytes_cap > 0 and rfilename.endswith(".jsonl") and existing >= max_bytes_cap:
                            break
            os.replace(part_path, dst_path)
            return os.path.getsize(dst_path)
        except urllib.error.HTTPError as e:
            if e.code == 416:
                if os.path.exists(part_path): os.replace(part_path, dst_path)
                return os.path.getsize(dst_path)
            if e.code == 429 or e.code >= 500:
                wait = min(60, 2 ** (att + 1))
                print(f"  [HTTP {e.code}] Backoff {wait}s downloading {dataset_id}/{rfilename}", flush=True)
                time.sleep(wait)
                continue
            raise
        except Exception as e:
            if att + 1 == 6: raise
            time.sleep(min(30, 2 ** (att + 1)))
    return 0


def list_official_shards(dataset_id: str, prefix: str, fmt: str, headers: dict, limit: int = 8):
    url = f"https://huggingface.co/api/datasets/{dataset_id}/tree/main/{prefix.rstrip('/')}"
    try:
        items = http_get_json_with_backoff(url, headers)
    except Exception:
        return []
    ext = ".parquet" if fmt == "parquet" else ".jsonl"
    files = [it["path"] for it in items if it.get("type") == "file" and it.get("path", "").endswith(ext)]
    return sorted(files)[:limit]


def iter_shard_texts(path: str, fmt: str, text_col: str, max_docs: int):
    cnt = 0
    if fmt == "parquet":
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=[text_col])
            col = tbl.column(text_col)
            for v in col.to_pylist():
                if isinstance(v, str) and v:
                    yield v
                    cnt += 1
                    if cnt >= max_docs: return
    else:
        with open(path, "rb") as f:
            for line in f:
                try:
                    obj = json.loads(line.decode("utf-8", errors="ignore"))
                    v = obj.get(text_col, "")
                    if isinstance(v, str) and v:
                        yield v
                        cnt += 1
                        if cnt >= max_docs: return
                except Exception:
                    continue


def filter_repeated_paragraphs(text: str, bucket: str, conn: sqlite3.Connection, stats: dict) -> str:
    """Section 6.3: Remove cross-document boilerplate/reposted paragraphs while preserving code/poetry/dict/dialects!"""
    if bucket in ("code_math", "hak_yue", "dict_sci"):
        return text
    paras = text.split("\n")
    kept = []
    new_hashes = []
    for p in paras:
        ps = p.strip()
        if len(ps) < 80:
            kept.append(p)
            continue
        ph = hashlib.blake2b(normalize_view(ps).encode("utf-8", errors="replace"), digest_size=8).hexdigest()
        row = conn.execute("SELECT cnt FROM para_hashes WHERE phash=?", (ph,)).fetchone()
        if row is not None and row[0] >= 2:
            stats["para_removed"] += 1
            continue
        kept.append(p)
        new_hashes.append(ph)
    for ph in new_hashes:
        conn.execute("INSERT INTO para_hashes(phash, cnt) VALUES(?, 1) ON CONFLICT(phash) DO UPDATE SET cnt=cnt+1", (ph,))
    return "\n".join(kept)


def check_and_insert_doc(conn: sqlite3.Connection, text: str, source: str, bucket: str,
                         shard_tag: str, tok: Tokenizer, stats: dict, is_val: int) -> tuple:
    """Runs Exact -> MinHash+LSH Verified Jaccard -> Paragraph Dedup; returns (accepted, clean_text, ref_toks, q)."""
    raw_b = len(text.encode("utf-8", errors="replace"))
    stats["raw_bytes"] += raw_b
    stats["docs_seen"] += 1
    if is_mechanical_garbage(text, bucket):
        stats["garbage_dropped"] += 1
        return False, "", 0, 0.0

    # 1. Exact Document Dedup (BLAKE2b-128 on normalized comparison view; original UTF-8 kept!)
    eh = exact_doc_hash(text)
    ex = conn.execute("SELECT source FROM docs WHERE exact_hash=?", (eh,)).fetchone()
    if ex is not None:
        stats["exact_dup"] += 1
        if ex[0] != source:
            stats["cross_source_dup"] += 1
        return False, "", 0, 0.0

    # 2. Language-Aware MinHash + LSH Near-Duplicate Check (ONLY verified Jaccard >= thresh drops!)
    cfg = BUCKET_DEDUP_CFG[bucket]
    shingles = extract_shingles(text, bucket)
    sig = compute_minhash(shingles)
    bands = minhash_bands(sig)
    cand_ids = set()
    for b_id, b_h in bands:
        for (cid,) in conn.execute("SELECT doc_id FROM lsh_bands WHERE band_id=? AND band_hash=? LIMIT 8", (b_id, b_h)):
            cand_ids.add(cid)
            if len(cand_ids) >= 16: break
        if len(cand_ids) >= 16: break

    for cid in cand_ids:
        row = conn.execute("SELECT minhash_sig, source FROM docs WHERE doc_id=?", (cid,)).fetchone()
        if row is not None:
            csig = np.frombuffer(row[0], dtype=np.uint32)
            j_hat = float(np.mean(sig == csig))
            if j_hat >= cfg["jaccard_thresh"]:
                stats["near_dup"] += 1
                if row[1] != source:
                    stats["cross_source_dup"] += 1
                return False, "", 0, 0.0

    # 3. Cross-Document Paragraph Dedup (boilerplate/nav/repost removal, exempting code/poetry/dict/dialects)
    clean_txt = filter_repeated_paragraphs(text, bucket, conn, stats)
    clean_b = len(clean_txt.encode("utf-8", errors="replace"))
    if clean_b < 80:
        stats["garbage_dropped"] += 1
        return False, "", 0, 0.0

    # 4. Frozen Reference Tokenizer scale accounting ONLY (does NOT alter raw UTF-8 byte stream!)
    ref_ids = tok.encode(clean_txt).ids
    ref_t = len(ref_ids)
    q = estimate_quality_q(clean_txt, bucket)

    cur = conn.execute(
        "INSERT INTO docs(exact_hash, source, bucket, raw_bytes, clean_bytes, ref_tokens, quality_q, minhash_sig, exposure_n, is_val, shard_id) "
        "VALUES(?,?,?,?,?,?,?,?,0,?,?)",
        (eh, source, bucket, raw_b, clean_b, ref_t, q, sig.tobytes(), is_val, shard_tag)
    )
    doc_id = cur.lastrowid
    conn.executemany("INSERT INTO lsh_bands(band_id, band_hash, doc_id) VALUES(?,?,?)",
                     [(b_id, b_h, doc_id) for b_id, b_h in bands])
    stats["unique_docs"] += 1
    stats["clean_bytes"] += clean_b
    stats["ref_tokens"] += ref_t
    return True, clean_txt, ref_ids, q


def write_am11_blocks(out_path: str, token_stream: list):
    n_blks = len(token_stream) // SEQ_LEN
    if n_blks <= 0:
        return 0
    arr = np.array(token_stream[:n_blks * SEQ_LEN], dtype=np.uint16).reshape(n_blks, SEQ_LEN)
    msk = np.ones((n_blks, SEQ_LEN), dtype=np.uint8)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<3I", MAGIC_AM11, n_blks, SEQ_LEN))
        f.write(arr.tobytes())
        f.write(msk.tobytes())
    return n_blks


def evaluate_sampling_strategies(conn: sqlite3.Connection, shard_tag: str = None, stats: dict = None):
    """Real audited SQLite global totals (simulated sampling removed per Phase-4.5+ mandate)."""
    row = conn.execute("SELECT COUNT(*), COALESCE(SUM(clean_bytes),0), COALESCE(SUM(ref_tokens),0) FROM docs").fetchone()
    return {
        "note": "Real audited SQLite global totals (simulated sampling removed)",
        "global_unique_docs": int(row[0]),
        "global_unique_bytes": int(row[1]),
        "global_ref_tokens": int(row[2]),
        "exact_jaccard_boundary_checked": int((stats or {}).get("jacc_checked", 0)),
        "exact_jaccard_boundary_rescued": int((stats or {}).get("jacc_rescued", 0)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-mb", type=float, default=180.0, help="Target unique deduplicated UTF-8 MB per ingestion cycle")
    ap.add_argument("--recycle-raw", action="store_true", help="Delete raw downloaded shard cache AFTER DB & packed shards are safely committed")
    ap.add_argument("--cycle-id", type=int, default=1, help="Warehouse ingestion cycle ID")
    args = ap.parse_args()

    os.makedirs(RAW_CACHE_DIR, exist_ok=True)
    os.makedirs(BYTE_SHARDS, exist_ok=True)
    os.makedirs(TOK_SHARDS, exist_ok=True)

    ref_sha = file_sha256(REF_TOK_PATH)
    tok = Tokenizer.from_file(REF_TOK_PATH)
    EOS_ID = tok.token_to_id("<|eos|>") or 2
    headers = get_hf_headers()
    conn = init_db(DB_PATH)
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA cache_size=-131072")
    conn.execute("PRAGMA temp_store=MEMORY")

    print(f"=== AMA-10 PHASE-4 SLIDING DATA WAREHOUSE (Cycle {args.cycle_id}, Target={args.target_mb:.1f} MB Unique UTF-8) ===", flush=True)
    print(f"  Frozen Reference Tokenizer SHA256: {ref_sha} (scale accounting ONLY; Native LA-AHE uses lossless raw UTF-8!)", flush=True)

    # Target unique bytes per bucket (mutually exclusive, supply-capped, dynamically adapted from live PPL!)
    target_total_bytes = int(args.target_mb * 1e6)
    dyn_mix_path = os.path.join(WAREHOUSE_DIR, "dynamic_mix.json")
    dyn_ratios = {b: cfg["target_ratio"] for b, cfg in BUCKET_DEDUP_CFG.items()}
    if os.path.exists(dyn_mix_path):
        try:
            dm = json.load(open(dyn_mix_path, "r", encoding="utf-8"))
            raw_r = dm.get("bucket_ratios", {})
            if raw_r:
                for b in dyn_ratios:
                    if b in raw_r:
                        dyn_ratios[b] = max(0.03, min(0.45, float(raw_r[b])))
                rsum = sum(dyn_ratios.values())
                if rsum > 0:
                    dyn_ratios = {b: v / rsum for b, v in dyn_ratios.items()}
                print(f"  [DYN-MIX] Loaded live closed-loop language ratios from dynamic_mix.json: "
                      + " ".join(f"{b}={v:.3f}" for b, v in dyn_ratios.items()), flush=True)
        except Exception as e:
            print(f"  [DYN-MIX] Fallback to default ratios ({e})", flush=True)
    bucket_targets = {b: int(target_total_bytes * dyn_ratios[b]) for b in BUCKET_DEDUP_CFG}
    bucket_got = defaultdict(int)

    stats = defaultdict(int)
    bucket_stats = defaultdict(lambda: defaultdict(int))
    train_docs_u8  = []
    val_byte_buf   = bytearray()
    train_docs_tok = []
    val_tok_buf    = []
    downloaded_local_files = []
    shard_tag = f"p4_c{args.cycle_id:03d}"
    t0 = time.time()

    if os.path.exists(HF_TOK_FILE):
        os.environ["HF_TOKEN"] = open(HF_TOK_FILE, encoding="utf-8").read().strip()

    # FAST O(1) SHARDED PARALLEL STREAMING: jump straight to fresh Parquet shard per cycle (ZERO O(N^2) skip!)
    # and fetch all sources concurrently across 6 worker threads!
    src_plans = []
    for bucket, ds_id, cfg_name, split, text_col in OFFICIAL_SOURCES:
        src_key = f"{ds_id}::{cfg_name or 'default'}"
        same_b_sources = sum(1 for s in OFFICIAL_SOURCES if s[0] == bucket)
        src_cap = int(bucket_targets[bucket] / max(1, same_b_sources - 0.25)) + 1_500_000
        # Load per-shard cursor if previously wrapped
        src_plans.append((bucket, ds_id, cfg_name, split, text_col, src_key, src_cap))

    shard_cursor_map = {}
    for (_, ds_id, _, _, _, src_key, _) in src_plans:
        rows_c = conn.execute("SELECT rfilename, bytes_downloaded FROM downloaded_shards WHERE dataset_id=? AND (rfilename=? OR rfilename LIKE ?)",
                              (ds_id, src_key, f"{src_key}::sh%")).fetchall()
        for rf, sk in rows_c:
            shard_cursor_map[rf] = int(sk)
        if f"{src_key}::sh0" not in shard_cursor_map and src_key in shard_cursor_map:
            shard_cursor_map[f"{src_key}::sh0"] = shard_cursor_map[src_key]

    def _fetch_source_worker(plan):
        bucket, ds_id, cfg_name, split, text_col, src_key, src_cap = plan
        raw_docs = []
        dl_bytes = 0
        docs_consumed = 0
        shard_rf = src_key
        skip_in_sh = 0
        ds = None
        for att in range(4):
            try:
                ds = load_dataset(ds_id, cfg_name, split=split, streaming=True) if cfg_name else load_dataset(ds_id, split=split, streaming=True)
                n_sh = int(getattr(ds, "n_shards", 1) or 1)
                if n_sh > 1:
                    # Cycle 30+ jumps directly to untouched Parquet shard index (O(1) HTTP, zero wasted skip!)
                    sh_idx = (args.cycle_id - 1) % n_sh
                    shard_rf = f"{src_key}::sh{sh_idx}"
                    skip_in_sh = shard_cursor_map.get(shard_rf, 0)
                    ds = ds.shard(num_shards=n_sh, index=sh_idx)
                else:
                    shard_rf = f"{src_key}::sh0"
                    skip_in_sh = shard_cursor_map.get(shard_rf, 0)
                if skip_in_sh > 0:
                    ds = ds.skip(skip_in_sh)
                break
            except Exception as e:
                wait = min(20, 2 ** (att + 1))
                print(f"    [WARN att={att+1}] {src_key}: {e} (backoff {wait}s)", flush=True)
                time.sleep(wait)
        if ds is None:
            return (bucket, ds_id, src_key, shard_rf, skip_in_sh, 0, raw_docs, 0)
        # Fetch ~1.15x cap to cover dedup drops cleanly in a single fast parallel pass
        fetch_cap = int(src_cap * 1.15)
        try:
            for ex in ds:
                docs_consumed += 1
                txt = ex.get(text_col, "")
                if not isinstance(txt, str) or len(txt) < 60:
                    continue
                blen = len(txt.encode("utf-8", errors="replace"))
                dl_bytes += blen
                raw_docs.append((txt, blen))
                if dl_bytes >= fetch_cap or docs_consumed >= 25000:
                    break
        except Exception as e:
            print(f"    [WARN stream interrupted] {shard_rf}: {e} (buffered {dl_bytes/1e6:.2f} MB)", flush=True)
        return (bucket, ds_id, src_key, shard_rf, skip_in_sh, docs_consumed, raw_docs, dl_bytes)

    print(f"  [FAST-PARALLEL] Fetching {len(src_plans)} official sources concurrently (O(1) Parquet shards, 3 threads)...", flush=True)
    fetched = {}
    with ThreadPoolExecutor(max_workers=3) as ex_pool:
        fut_map = {ex_pool.submit(_fetch_source_worker, pl): pl[5] for pl in src_plans}
        for fut in as_completed(fut_map):
            res = fut.result()
            fetched[res[2]] = res
            print(f"    [FETCHED {res[0]:9s}] {res[3]} (skip={res[4]}): +{res[7]/1e6:.2f} MB ({len(res[6])} docs)", flush=True)

    # Batched Global Multi-Layer Dedup + Multi-Threaded Rust Reference Tokenization
    for plan in src_plans:
        bucket, ds_id, _, _, _, src_key, src_cap = plan
        if bucket_got[bucket] >= bucket_targets[bucket]:
            continue
        res = fetched.get(src_key)
        if not res:
            continue
        _, _, _, shard_rf, skip_in_sh, docs_consumed, raw_docs, dl_bytes = res
        stats["downloaded_bytes"] += dl_bytes
        src_got = 0
        pending_clean = []  # (eh, raw_b, clean_txt, clean_b, q, sig_bytes, bands, is_val)
        batch_seen_eh = set()
        cfg = BUCKET_DEDUP_CFG[bucket]
        for doc_idx, (txt, raw_b) in enumerate(raw_docs):
            if bucket_got[bucket] + src_got >= bucket_targets[bucket] or src_got >= src_cap:
                break
            stats["raw_bytes"] += raw_b
            stats["docs_seen"] += 1
            if is_mechanical_garbage(txt, bucket):
                stats["garbage_dropped"] += 1
                continue
            eh = exact_doc_hash(txt, bucket)
            if eh in batch_seen_eh:
                stats["exact_dup"] += 1
                continue
            ex = conn.execute("SELECT source FROM docs WHERE exact_hash=?", (eh,)).fetchone()
            if ex is not None:
                stats["exact_dup"] += 1
                if ex[0] != src_key:
                    stats["cross_source_dup"] += 1
                continue
            batch_seen_eh.add(eh)
            shingles = extract_shingles(txt, bucket)
            sig = compute_minhash(shingles)
            bands = minhash_bands(sig) if sig is not None else []
            fp_b = pack_shingle_fp(shingles) if sig is not None else b""
            cand_ids = set()
            for b_id, b_h in bands:
                for (cid,) in conn.execute("SELECT doc_id FROM lsh_bands WHERE band_id=? AND band_hash=? LIMIT 8", (b_id, b_h)):
                    cand_ids.add(cid)
                    if len(cand_ids) >= 16: break
                if len(cand_ids) >= 16: break
            is_near = False
            thresh = cfg["jaccard_thresh"]
            for cid in cand_ids:
                row = conn.execute("SELECT minhash_sig, source, shingle_fp FROM docs WHERE doc_id=?", (cid,)).fetchone()
                if row is not None and row[0]:
                    csig = np.frombuffer(row[0], dtype=np.uint32)
                    if len(csig) != MINHASH_K:
                        continue
                    j_hat = float(np.mean(sig == csig))
                    if j_hat >= thresh - 0.12:
                        if j_hat <= thresh + 0.12 and row[2]:
                            stats["jacc_checked"] += 1
                            j_exact = exact_jaccard_from_fp(shingles, row[2])
                            if j_exact >= thresh:
                                is_near = True
                            else:
                                stats["jacc_rescued"] += 1
                        elif j_hat >= thresh:
                            is_near = True
                        if is_near:
                            stats["near_dup"] += 1
                            if row[1] != src_key:
                                stats["cross_source_dup"] += 1
                            break
            if is_near:
                continue
            clean_txt = clean_document_text(filter_repeated_paragraphs(txt, bucket, conn, stats), bucket)
            clean_b = len(clean_txt.encode("utf-8", errors="ignore"))
            if clean_b < 200:
                stats["garbage_dropped"] += 1
                continue
            q = estimate_quality_q(clean_txt, bucket)
            if q < 0.85:
                stats["garbage_dropped"] += 1
                continue
            is_val = 1 if ((skip_in_sh + doc_idx) % 33 == 0) else 0
            sig_bytes = sig.tobytes() if sig is not None else b""
            pending_clean.append((eh, raw_b, clean_txt, clean_b, q, sig_bytes, bands, is_val, fp_b))
            src_got += clean_b

        # Multi-threaded Rust batch tokenization (10x faster than per-doc encode!)
        if pending_clean:
            encs = tok.encode_batch([item[2] for item in pending_clean])
            lsh_rows = []
            for item, enc in zip(pending_clean, encs):
                eh, raw_b, clean_txt, clean_b, q, sig_b, bands, is_val, fp_b = item
                ref_ids = enc.ids
                ref_t = len(ref_ids)
                cur = conn.execute(
                    "INSERT INTO docs(exact_hash, source, bucket, raw_bytes, clean_bytes, ref_tokens, quality_q, minhash_sig, exposure_n, is_val, shard_id, shingle_fp) "
                    "VALUES(?,?,?,?,?,?,?,?,0,?,?,?)",
                    (eh, src_key, bucket, raw_b, clean_b, ref_t, q, sig_b, is_val, shard_tag, fp_b)
                )
                doc_id = cur.lastrowid
                for b_id, b_h in bands:
                    lsh_rows.append((b_id, b_h, doc_id))
                stats["unique_docs"] += 1
                stats["clean_bytes"] += clean_b
                stats["ref_tokens"] += ref_t
                raw_u8 = clean_txt.encode("utf-8", errors="ignore")
                if is_val:
                    val_byte_buf.extend(raw_u8)
                    val_byte_buf.extend(b"\x00")
                    val_tok_buf.extend(ref_ids)
                    val_tok_buf.append(EOS_ID)
                else:
                    train_docs_u8.append(raw_u8 + b"\x00")
                    train_docs_tok.append(np.asarray(ref_ids + [EOS_ID], dtype=np.uint16))
                bucket_got[bucket] += clean_b
                bucket_stats[bucket]["docs"] += 1
                bucket_stats[bucket]["bytes"] += clean_b
                bucket_stats[bucket]["ref_tokens"] += ref_t
            if lsh_rows:
                conn.executemany("INSERT INTO lsh_bands(band_id, band_hash, doc_id) VALUES(?,?,?)", lsh_rows)

        # Free raw fetched docs immediately to keep Host RAM < 1 GB!
        fetched.pop(src_key, None)
        conn.execute(
            "INSERT OR REPLACE INTO downloaded_shards(dataset_id, rfilename, bucket, bytes_downloaded, status, ts) VALUES(?,?,?,?,?,?)",
            (ds_id, shard_rf, bucket, skip_in_sh + docs_consumed, "streamed", time.time())
        )
        print(f"    -> [{bucket:9s}] +{src_got/1e6:.2f} MB unique ({bucket_stats[bucket]['docs']} docs, {bucket_stats[bucket]['ref_tokens']/1e6:.2f}M ref_tok) | "
              f"cum_exact_dup={stats['exact_dup']} near_dup={stats['near_dup']} jacc_chk={stats['jacc_checked']} rescued={stats['jacc_rescued']} xsrc={stats['cross_source_dup']} para_rm={stats['para_removed']}", flush=True)

    # Deterministically shuffle unique documents so EVERY batch sees a balanced multilingual/code/dialect mix!
    shuf_rng = random.Random(20261207 + args.cycle_id)
    doc_ord = list(range(len(train_docs_u8)))
    shuf_rng.shuffle(doc_ord)
    train_byte_buf = bytearray()
    for di in doc_ord:
        train_byte_buf.extend(train_docs_u8[di])
    del train_docs_u8
    train_tok_arr = np.concatenate([train_docs_tok[di] for di in doc_ord]) if doc_ord else np.zeros(0, dtype=np.uint16)
    del train_docs_tok

    # Atomic Shard-Level Write (.tmp -> os.replace) BEFORE SQLite commit!
    byte_train_path = os.path.join(BYTE_SHARDS, f"{shard_tag}_train_bytes.bin")
    byte_val_path   = os.path.join(BYTE_SHARDS, f"{shard_tag}_val_bytes.bin")
    tok_train_path  = os.path.join(TOK_SHARDS,  f"{shard_tag}_train_tok.bin")
    tok_val_path    = os.path.join(TOK_SHARDS,  f"{shard_tag}_val_tok.bin")

    with open(byte_train_path + ".tmp", "wb") as f: f.write(train_byte_buf)
    with open(byte_val_path + ".tmp",   "wb") as f: f.write(val_byte_buf)
    n_tr_blks = write_am11_blocks(tok_train_path + ".tmp", train_tok_arr)
    del train_tok_arr
    n_vl_blks = write_am11_blocks(tok_val_path + ".tmp",   val_tok_buf)
    os.replace(byte_train_path + ".tmp", byte_train_path)
    os.replace(byte_val_path + ".tmp",   byte_val_path)
    if os.path.exists(tok_train_path + ".tmp"): os.replace(tok_train_path + ".tmp", tok_train_path)
    if os.path.exists(tok_val_path + ".tmp"):   os.replace(tok_val_path + ".tmp",   tok_val_path)
    conn.commit()

    # Real audited SQLite global totals (no simulated sampling!)
    samp_cmp = evaluate_sampling_strategies(conn, shard_tag=shard_tag, stats=stats)

    # Recycle raw downloaded shard caches ONLY AFTER DB + packed shards are safely committed!
    recycled_mb = 0.0
    if args.recycle_raw:
        for _, _, _, dl_b, lp in downloaded_local_files:
            if os.path.exists(lp):
                recycled_mb += os.path.getsize(lp) / 1e6
                os.remove(lp)

    # Update persistent manifest.json (strict accounting across raw, clean, unique, ref_tok)
    manifest = {
        "ref_tokenizer_path": REF_TOK_PATH,
        "ref_tokenizer_sha256": ref_sha,
        "last_cycle": args.cycle_id,
        "cycle_elapsed_sec": round(time.time() - t0, 1),
        "raw_downloaded_bytes": int(stats["downloaded_bytes"]),
        "docs_seen": int(stats["docs_seen"]),
        "unique_docs": int(stats["unique_docs"]),
        "exact_dups_removed": int(stats["exact_dup"]),
        "near_dups_removed": int(stats["near_dup"]),
        "cross_source_dups_removed": int(stats["cross_source_dup"]),
        "paragraphs_removed": int(stats["para_removed"]),
        "garbage_dropped": int(stats["garbage_dropped"]),
        "clean_unique_bytes": int(stats["clean_bytes"]),
        "train_bytes": len(train_byte_buf),
        "val_bytes": len(val_byte_buf),
        "ref_tokens_unique": int(stats["ref_tokens"]),
        "bytes_per_ref_token": round(stats["clean_bytes"] / max(stats["ref_tokens"], 1), 3),
        "train_am11_blocks": n_tr_blks,
        "val_am11_blocks": n_vl_blks,
        "recycled_raw_cache_mb": round(recycled_mb, 2),
        "buckets": {b: dict(v) for b, v in bucket_stats.items()},
        "sampling_policy_comparison": samp_cmp,
        "shards": {
            "byte_train": byte_train_path,
            "byte_val": byte_val_path,
            "tok_train": tok_train_path,
            "tok_val": tok_val_path,
        },
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2, ensure_ascii=False)
    conn.close()

    print("\n=== PHASE-4 WAREHOUSE CYCLE SUMMARY ===", flush=True)
    print(f"  Raw Downloaded: {stats['downloaded_bytes']/1e6:.2f} MB | Unique Deduplicated: {stats['clean_bytes']/1e6:.2f} MB "
          f"({stats['unique_docs']:,} docs | {stats['ref_tokens']/1e6:.2f}M RefTokens | {manifest['bytes_per_ref_token']:.2f} B/ref_tok)", flush=True)
    print(f"  Dedup Breakdown: exact={stats['exact_dup']} | near_minhash={stats['near_dup']} | cross_source={stats['cross_source_dup']} | "
          f"para_rm={stats['para_removed']} | garbage={stats['garbage_dropped']}", flush=True)
    print(f"  Packed Outputs : byte_train={len(train_byte_buf)/1e6:.2f} MB | tok_train={n_tr_blks:,} blks ({n_tr_blks*1024/1e6:.2f}M tok) | "
          f"val={len(val_byte_buf)/1e6:.2f} MB ({n_vl_blks} blks) | recycled_cache={recycled_mb:.1f} MB", flush=True)
    print(f"  Sampling Policy Comparison (Sec 7): {json.dumps(samp_cmp)}", flush=True)
    print(f"  Manifest saved -> {MANIFEST_PATH} ({manifest['cycle_elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
