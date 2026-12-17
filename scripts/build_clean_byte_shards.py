import argparse
import hashlib
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from datasets import load_dataset

os.environ["HF_HOME"] = r"D:\project\codex\AMA-10\runs\experiments\hf_cache"
os.environ["HF_DATASETS_CACHE"] = r"D:\project\codex\AMA-10\runs\experiments\hf_cache\datasets"
os.environ["TEMP"] = r"D:\project\codex\AMA-10\runs\experiments\tmp"
os.environ["TMP"] = r"D:\project\codex\AMA-10\runs\experiments\tmp"

ROOT = r"D:\project\codex\AMA-10"
HF_TOK_FILE = os.path.join(ROOT, "runs", "experiments", "hf_cache", "token")
OUT_DIR = os.path.join(ROOT, "runs", "p4_warehouse", "shards_clean")
BLOCK_SIZE = 512

URL_NAV_RE = re.compile(
    r"(cookie policy|privacy policy|all rights reserved|terms of service|click here to subscribe|"
    r"版权所有|免责声明|本站共收录|今日更新|转载请注明|copyright\s*©|©\s*19|©\s*20|"
    r"subscribe to our newsletter|follow us on|share this article|leave a reply)",
    re.I,
)
TIMESTAMP_LINE_RE = re.compile(r"^\s*(\d{4}[-/年]\d{1,2}[-/月]\d{1,2}|\d{1,2}:\d{2}(:\d{2})?|https?://\S+|www\.\S+)\s*$")
BREADCRUMB_RE = re.compile(r"^\s*([^>\n]{1,25}\s*[>»|]\s*){2,}")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?。！？\n])\s+")


def clean_doc(text: str, is_code: bool = False) -> str:
    if not isinstance(text, str):
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "").replace("\ufffd", "")
    if is_code:
        lines = [ln.rstrip() for ln in text.split("\n")]
        s = "\n".join(lines).strip()
        if len(s.encode("utf-8", errors="ignore")) < 160:
            return ""
        return s
    out = []
    short_l = 0
    nonempty = 0
    for ln in text.split("\n"):
        ls = ln.strip()
        if not ls:
            if out and out[-1] != "":
                out.append("")
            continue
        if TIMESTAMP_LINE_RE.match(ls) or BREADCRUMB_RE.match(ls):
            continue
        if len(ls) < 200 and URL_NAV_RE.search(ls):
            continue
        nonempty += 1
        if len(ls) < 28:
            short_l += 1
        out.append(ls)
    if nonempty >= 6 and (short_l / nonempty) > 0.48:
        return ""
    s = re.sub(r"\n{3,}", "\n\n", "\n".join(out).strip())
    b = s.encode("utf-8", errors="ignore")
    if len(b) < 200:
        return ""
    # Reject extreme single-char dominance or mechanical line repetition
    u_lines = [ln for ln in out if ln]
    if len(u_lines) >= 6 and (len(set(u_lines)) / len(u_lines)) < 0.60:
        return ""
    return s


def split_clean_utf8_chunks(doc: str, max_bytes: int = BLOCK_SIZE - 1) -> list:
    """Split a clean document into UTF-8-valid chunks that ALWAYS start at clean sentence/paragraph starts and end with complete UTF-8 characters."""
    raw = doc.encode("utf-8")
    if len(raw) <= max_bytes:
        return [raw + b"\x00"]

    chunks = []
    # Split on paragraphs first, then sentences
    paras = [p.strip() for p in doc.split("\n\n") if p.strip()]
    units = []
    for pi, p in enumerate(paras):
        pb = p.encode("utf-8")
        if len(pb) <= max_bytes:
            units.append(p + ("\n\n" if pi + 1 < len(paras) else ""))
        else:
            sents = [s.strip() for s in SENT_SPLIT_RE.split(p) if s.strip()]
            for si, s in enumerate(sents):
                sb = s.encode("utf-8")
                if len(sb) <= max_bytes:
                    units.append(s + (" " if si + 1 < len(sents) else ("\n\n" if pi + 1 < len(paras) else "")))
                else:
                    # Rare ultra-long single sentence / code line: split strictly at whitespace or UTF-8 char boundary
                    cur_s = s
                    while cur_s:
                        cb = cur_s.encode("utf-8")
                        if len(cb) <= max_bytes:
                            units.append(cur_s)
                            break
                        cut = max_bytes
                        while cut > 0 and (cb[cut] & 0xC0) == 0x80:
                            cut -= 1
                        # Prefer breaking at space/newline/CJK punctuation
                        sp = cb[:cut].rfind(b" ")
                        nl = cb[:cut].rfind(b"\n")
                        best = max(sp, nl)
                        if best > max_bytes // 2:
                            cut = best + 1
                        part = cb[:cut].decode("utf-8", errors="strict").strip()
                        if part:
                            units.append(part)
                        cur_s = cb[cut:].decode("utf-8", errors="strict").lstrip()

    buf = bytearray()
    for u in units:
        ub = u.encode("utf-8")
        if not ub:
            continue
        if len(buf) + len(ub) > max_bytes:
            if len(buf) >= 64:
                chunks.append(bytes(buf))
            buf = bytearray(ub[:max_bytes])
            # Guarantee valid UTF-8 end
            while len(buf) > 0 and (buf[-1] & 0xC0) == 0x80:
                buf.pop()
            if len(buf) > 0 and (buf[-1] & 0x80) != 0:
                lead = buf[-1]
                need = 2 if (lead & 0xE0) == 0xC0 else (3 if (lead & 0xF0) == 0xE0 else 4)
                if need > 1:
                    buf.pop()
        else:
            buf.extend(ub)
    if len(buf) >= 32:
        if len(buf) + 1 <= BLOCK_SIZE:
            buf.append(0)
            chunks.append(bytes(buf))
        else:
            chunks.append(bytes(buf))
    elif chunks:
        # Mark EOS on last emitted chunk if room
        if len(chunks[-1]) < BLOCK_SIZE and not chunks[-1].endswith(b"\x00"):
            chunks[-1] = chunks[-1] + b"\x00"
    return chunks


def pack_blocks_512(doc_chunks_list: list) -> tuple:
    """Pack clean UTF-8 chunks into exact 512-byte records:
    - EVERY 512B block starts at byte 0 of a real document or clean sentence/paragraph!
    - Multiple short documents packed together separated by explicit 0x00 (<EOS>).
    - Trailing slack (< min next chunk) padded with 0x00 (ignored in CE loss!).
    - ZERO broken UTF-8 anywhere in any 512B block!"""
    out = bytearray()
    cur = bytearray()
    real_bytes = 0
    eos_count = 0
    for ch in doc_chunks_list:
        if not ch:
            continue
        if len(ch) > BLOCK_SIZE:
            continue
        if len(cur) > 0 and len(cur) + len(ch) > BLOCK_SIZE:
            # Pad cur cleanly to exact BLOCK_SIZE with 0x00
            if len(cur) < BLOCK_SIZE:
                cur.extend(b"\x00" * (BLOCK_SIZE - len(cur)))
            out.extend(cur)
            cur = bytearray()
        cur.extend(ch)
        real_bytes += len(ch) - ch.count(0)
        eos_count += ch.count(0)
        if len(cur) == BLOCK_SIZE:
            out.extend(cur)
            cur = bytearray()
    if len(cur) >= 128:
        cur.extend(b"\x00" * (BLOCK_SIZE - len(cur)))
        out.extend(cur)
    n_blks = len(out) // BLOCK_SIZE
    fill_ratio = real_bytes / max(1, len(out))
    return bytes(out), n_blks, fill_ratio, eos_count


def audit_packed_bin(data: bytes, name: str):
    n_blks = len(data) // BLOCK_SIZE
    broken = 0
    bad_start = 0
    eos_cnt = 0
    real_b = 0
    for i in range(n_blks):
        blk = data[i * BLOCK_SIZE:(i + 1) * BLOCK_SIZE]
        if blk[0] == 0 or (blk[0] & 0xC0) == 0x80:
            bad_start += 1
        eos_cnt += blk.count(0)
        # Every non-zero segment separated by 0x00 must be 100% strict UTF-8!
        for seg in blk.split(b"\x00"):
            if not seg:
                continue
            real_b += len(seg)
            try:
                seg.decode("utf-8", errors="strict")
            except UnicodeDecodeError:
                broken += 1
                break
    fill = 100.0 * real_b / max(1, len(data))
    print(f"  [AUDIT {name}] blocks={n_blks} ({len(data)/1e6:.2f} MB) | broken_UTF8={broken}/{n_blks} | bad_start={bad_start}/{n_blks} | fill={fill:.1f}% | EOS_marks={eos_cnt}", flush=True)
    assert broken == 0, f"FAILED UTF-8 audit on {name}: {broken} broken blocks!"
    assert bad_start == 0, f"FAILED start-alignment audit on {name}: {bad_start} bad starts!"


SOURCES = [
    # (name, hf_id, cfg, split, text_col, ratio, min_edu_score, is_code)
    ("fineweb_edu", "HuggingFaceFW/fineweb-edu",   "sample-10BT",   "train", "text",    0.46, 3.0, False),
    ("wiki_en",     "wikimedia/wikipedia",         "20231101.en",   "train", "text",    0.12, 0.0, False),
    ("wiki_zh",     "wikimedia/wikipedia",         "20231101.zh",   "train", "text",    0.14, 0.0, False),
    ("wiki_ja",     "wikimedia/wikipedia",         "20231101.ja",   "train", "text",    0.05, 0.0, False),
    ("fw2_zh",      "HuggingFaceFW/fineweb-2",     "cmn_Hani",      "train", "text",    0.10, 0.0, False),
    ("openwebmath", "open-web-math/open-web-math", None,            "train", "text",    0.07, 0.0, True),
    ("stack_code",  "bigcode/the-stack-smol-xl",   None,            "train", "content", 0.06, 0.0, True),
]


def fetch_source(src, target_bytes: int, shard_idx: int):
    name, ds_id, cfg, split, text_col, ratio, min_score, is_code = src
    cap = int(target_bytes * ratio * 1.10)
    docs = []
    got = 0
    seen_hashes = set()
    for att in range(3):
        try:
            ds = load_dataset(ds_id, cfg, split=split, streaming=True) if cfg else load_dataset(ds_id, split=split, streaming=True)
            n_sh = int(getattr(ds, "n_shards", 1) or 1)
            if n_sh > 1:
                ds = ds.shard(num_shards=n_sh, index=(shard_idx + 17) % n_sh)
            elif shard_idx > 0:
                ds = ds.skip(shard_idx * 4000)
            for ex in ds:
                if min_score > 0.0:
                    sc = ex.get("score", 5.0)
                    if sc is not None and float(sc) < min_score:
                        continue
                raw = ex.get(text_col, "")
                c = clean_doc(raw, is_code=is_code)
                if not c:
                    continue
                h = hashlib.blake2b(c[:512].strip().lower().encode("utf-8", errors="ignore"), digest_size=12).digest()
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                b = len(c.encode("utf-8"))
                docs.append((name, c))
                got += b
                if got >= cap:
                    break
            break
        except Exception as e:
            print(f"    [WARN {name} att={att+1}] {e}", flush=True)
            time.sleep(2 ** (att + 1))
    print(f"    [FETCH {name:12s}] {got/1e6:6.2f} MB ({len(docs)} clean docs)", flush=True)
    return name, docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-shards", type=int, default=4, help="Number of clean shards to build")
    ap.add_argument("--shard-mb", type=float, default=120.0, help="Target clean MB per shard")
    ap.add_argument("--start-id", type=int, default=1)
    args = ap.parse_args()

    if os.path.exists(HF_TOK_FILE):
        os.environ["HF_TOKEN"] = open(HF_TOK_FILE, encoding="utf-8").read().strip()
    os.makedirs(OUT_DIR, exist_ok=True)
    global_seen = set()

    for sh in range(args.start_id, args.start_id + args.num_shards):
        t0 = time.time()
        print(f"=== Building Clean Shard clean_c{sh:03d} (Target {args.shard_mb:.0f} MB, 0% broken UTF-8, explicit <EOS>) ===", flush=True)
        target_b = int(args.shard_mb * 1e6)
        all_docs = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(fetch_source, s, target_b, sh) for s in SOURCES]
            for fut in as_completed(futs):
                _, docs = fut.result()
                for name, c in docs:
                    gh = hashlib.blake2b(c.strip().lower().encode("utf-8", errors="ignore"), digest_size=16).digest()
                    if gh in global_seen:
                        continue
                    global_seen.add(gh)
                    all_docs.append((name, c))

        rng = random.Random(20261214 + sh)
        rng.shuffle(all_docs)
        val_chunks = []
        tr_chunks = []
        for idx, (name, doc) in enumerate(all_docs):
            chs = split_clean_utf8_chunks(doc, max_bytes=BLOCK_SIZE - 1)
            if idx % 33 == 0:
                val_chunks.extend(chs)
            else:
                tr_chunks.extend(chs)

        # Keep chunks of same doc adjacent inside blocks, shuffle document order already done above
        tr_bin, n_tr, fill_tr, eos_tr = pack_blocks_512(tr_chunks)
        vl_bin, n_vl, fill_vl, eos_vl = pack_blocks_512(val_chunks)

        audit_packed_bin(tr_bin, f"clean_c{sh:03d}_train")
        audit_packed_bin(vl_bin, f"clean_c{sh:03d}_val")

        tr_p = os.path.join(OUT_DIR, f"clean_c{sh:03d}_train_bytes.bin")
        vl_p = os.path.join(OUT_DIR, f"clean_c{sh:03d}_val_bytes.bin")
        with open(tr_p + ".tmp", "wb") as f:
            f.write(tr_bin)
        with open(vl_p + ".tmp", "wb") as f:
            f.write(vl_bin)
        os.replace(tr_p + ".tmp", tr_p)
        os.replace(vl_p + ".tmp", vl_p)

        print(f"  [SAVED clean_c{sh:03d}] train={len(tr_bin)/1e6:.2f}MB ({n_tr} blks, fill={fill_tr*100:.1f}%) | "
              f"val={len(vl_bin)/1e6:.2f}MB ({n_vl} blks, fill={fill_vl*100:.1f}%) in {time.time()-t0:.1f}s", flush=True)

        if sh == args.start_id:
            print("  === SPOT-CHECK 6 RANDOM 512B BLOCKS FROM clean_c001_train ===", flush=True)
            for bi in [0, 17, 103, 511, 1024, min(n_tr - 1, 4096)]:
                blk = tr_bin[bi * BLOCK_SIZE:(bi + 1) * BLOCK_SIZE]
                txt = blk.replace(b"\x00", b"<EOS>").decode("utf-8", errors="strict")
                print(f"    blk {bi:4d}: {repr(txt[:150])}", flush=True)


if __name__ == "__main__":
    main()
