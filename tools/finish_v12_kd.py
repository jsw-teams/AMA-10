#!/usr/bin/env python3
"""
Fast Exact-Z KD finisher for already-built data/ama10_v12_mind_train.ama10d:
  - Copies all matching cached Exact-Z entries from data/ama10_v11hd_train.ama10k in O(1) via exact UTF-8 match.
  - Distills all remaining text records (the 66K fresh multilingual Q\nA pairs) with Qwen/Qwen3-1.7B,
    guarding against Qwen3's padded lm_head vocab indices (icid >= len(id_to_bytes)).
"""

import os
import struct
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_t2b_kd_shard import build_exact_byte_vocab, load_hf_token, quantize_top_k
from merge_ezkd_shards import read_ama10k_index, slice_kd_entry


def scan_text_records_fast(path: str):
    """Stream .ama10d without unpacking media float arrays (takes < 1 second!)."""
    out = []
    with open(path, "rb") as f:
        assert f.read(8) == b"AMA10DS1"
        ver, n_rec, pv, pa, nl = struct.unpack("<IIIII", f.read(20))
        res = f.read(36)
        p3d = struct.unpack("<I", res[:4])[0] if ver >= 2 else 0
        f.seek(8 * n_rec, 1)
        for i in range(n_rec):
            lid, tlen = struct.unpack("<HI", f.read(6))
            tb = f.read(tlen) if tlen > 0 else b""
            nv = struct.unpack("<H", f.read(2))[0]
            if nv: f.seek(nv * pv * 4, 1)
            na = struct.unpack("<H", f.read(2))[0]
            if na: f.seek(na * pa * 4, 1)
            n3 = struct.unpack("<H", f.read(2))[0] if ver >= 2 else 0
            if n3: f.seek(n3 * p3d * 4, 1)
            is_txt = (nv == 0 and na == 0 and n3 == 0 and tlen > 0)
            out.append((i, tb, is_txt))
    return n_rec, out


def main():
    t_all = time.time()
    print("[KD-V12] Fast-scanning V11 & V12 shards...", flush=True)
    _, v11_meta = scan_text_records_fast("data/ama10_v11hd_train.ama10d")
    v11_kd_f, _, v11_kd_k, v11_kd_off, v11_kd_bstart = read_ama10k_index("data/ama10_v11hd_train.ama10k")
    K = int(v11_kd_k)

    v11_map = {}
    for i, tb, is_txt in v11_meta:
        if is_txt and int(v11_kd_off[i]) != 0xFFFFFFFFFFFFFFFF:
            v11_map[tb] = int(v11_kd_off[i])

    n_total, v12_meta = scan_text_records_fast("data/ama10_v12_mind_train.ama10d")
    offsets = np.full(n_total, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    blob_chunks = []
    blob_pos = 0
    copied = 0
    to_distill = []
    for rec_idx, tb, is_txt in v12_meta:
        if not is_txt:
            continue
        old_off = v11_map.get(tb)
        if old_off is not None:
            entry = slice_kd_entry(v11_kd_f, v11_kd_bstart, old_off, K, K)
            if entry:
                offsets[rec_idx] = np.uint64(blob_pos)
                blob_chunks.append(entry)
                blob_pos += len(entry)
                copied += 1
                continue
        to_distill.append((rec_idx, tb))
    v11_kd_f.close()
    print(f"[KD-V12] Matched & copied {copied} cached Exact-Z KD entries in {time.time()-t_all:.1f}s; distilling {len(to_distill)} fresh Q\\nA...", flush=True)

    hf_tok = load_hf_token()
    teacher_name = "Qwen/Qwen3-1.7B"
    tokenizer = AutoTokenizer.from_pretrained(teacher_name, token=hf_tok or None)
    model = AutoModelForCausalLM.from_pretrained(
        teacher_name,
        dtype=torch.float16,
        device_map="cuda",
        use_kernels=False,
        token=hf_tok or None,
    )
    model.eval()
    id_to_bytes = build_exact_byte_vocab(tokenizer)
    vocab_n = len(id_to_bytes)
    eot_ids = tokenizer.encode("<|endoftext|>", add_special_tokens=False)
    bos_id = eot_ids[0] if eot_ids else (tokenizer.bos_token_id or tokenizer.eos_token_id)

    tok_items = []
    for rec_idx, raw_b in to_distill:
        try:
            s = raw_b.decode("utf-8", errors="strict")
            ids = tokenizer.encode(s, add_special_tokens=False)
            if not ids or len(ids) > 460:
                continue
            if any(w < 0 or w >= vocab_n for w in ids):
                continue
            if b"".join(id_to_bytes[w] for w in ids) != raw_b:
                continue
            tok_items.append((rec_idx, raw_b, ids))
        except Exception:
            continue
    tok_items.sort(key=lambda x: len(x[2]))
    print(f"[KD-V12] Byte-exact Q\\nA tokenized: {len(tok_items)}/{len(to_distill)} (vocab={vocab_n})", flush=True)

    C = 256
    start = 0
    done = 0
    t0 = time.time()
    with torch.inference_mode():
        while start < len(tok_items):
            cur_len = len(tok_items[start][2])
            bsz = 16 if cur_len <= 110 else (8 if cur_len <= 200 else 4)
            batch = tok_items[start : start + bsz]
            start += len(batch)
            max_len = max(len(x[2]) for x in batch) + 1
            inp = torch.full((len(batch), max_len), bos_id, dtype=torch.long, device="cuda")
            attn = torch.zeros((len(batch), max_len), dtype=torch.long, device="cuda")
            for bi, (_, _, ids) in enumerate(batch):
                seq = [bos_id] + ids
                inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device="cuda")
                attn[bi, : len(seq)] = 1

            hidden = model.model(input_ids=inp, attention_mask=attn, use_cache=False).last_hidden_state
            for bi, (rec_idx, raw_b, ids) in enumerate(batch):
                L_tok = len(ids)
                logits_f = model.lm_head(hidden[bi, :L_tok, :]).float()
                log_z = torch.logsumexp(logits_f, dim=-1, keepdim=True)
                top_v, top_i = torch.topk(logits_f, k=C, dim=-1)
                top_p = torch.exp(top_v - log_z)
                tgt_t = torch.tensor(ids, dtype=torch.long, device="cuda")
                gt_v = logits_f.gather(1, tgt_t.unsqueeze(1)).squeeze(1)
                gt_p = torch.exp(gt_v - log_z.squeeze(1))

                top_i_cpu = top_i.cpu().numpy()
                top_p_cpu = top_p.cpu().numpy()
                gt_p_cpu = gt_p.cpu().numpy()
                del logits_f, log_z, top_v, top_i, top_p, tgt_t, gt_v, gt_p

                n_pos = len(raw_b)
                tok_arr = bytearray(n_pos * K)
                prb_arr = bytearray(n_pos * K)
                b_cursor = 0
                for j, w_j in enumerate(ids):
                    wb = id_to_bytes[w_j]
                    cids = top_i_cpu[j]
                    cprs = top_p_cpu[j]
                    gpj = float(gt_p_cpu[j])
                    gt_in_top = False
                    cand_bp = []
                    for cid, cp in zip(cids, cprs):
                        icid = int(cid)
                        if icid < 0 or icid >= vocab_n:
                            continue
                        if icid == w_j:
                            gt_in_top = True
                        cand_bp.append((id_to_bytes[icid], float(cp)))
                    if not gt_in_top:
                        cand_bp.append((wb, max(gpj, 1e-7)))

                    for m in range(len(wb)):
                        pref = wb[:m]
                        bdist = {}
                        for cb, cp in cand_bp:
                            if len(cb) > m and (m == 0 or cb[:m] == pref):
                                nb = cb[m]
                                bdist[nb] = bdist.get(nb, 0.0) + cp
                        tot_m = sum(bdist.values())
                        if m >= 1 and len(bdist) <= 1 and tot_m < 0.02:
                            b_cursor += 1
                            continue
                        tk, pk = quantize_top_k(bdist, K)
                        off_k = b_cursor * K
                        tok_arr[off_k : off_k + K] = tk
                        prb_arr[off_k : off_k + K] = pk
                        b_cursor += 1

                entry = struct.pack("<H", n_pos) + bytes(tok_arr) + bytes(prb_arr)
                offsets[rec_idx] = np.uint64(blob_pos)
                blob_chunks.append(entry)
                blob_pos += len(entry)
                done += 1

            if done % 5000 < len(batch) or start >= len(tok_items):
                el = time.time() - t0
                rate = done / max(el, 1e-3)
                eta = (len(tok_items) - done) / max(rate, 1e-3)
                print(f"  [KD-V12] {done}/{len(tok_items)} ({100.0*done/max(len(tok_items),1):.1f}%) | {rate:.1f} rec/s | ETA={eta/60:.1f} min", flush=True)

    out_kd = "data/ama10_v12_mind_train.ama10k"
    print(f"[KD-V12] Writing Exact-Z KD shard -> {out_kd} ({blob_pos/(1024*1024):.1f} MB)...", flush=True)
    with open(out_kd, "wb") as fp:
        fp.write(b"AMA10KD1")
        fp.write(struct.pack("<IIQ", n_total, K, blob_pos))
        fp.write(offsets.tobytes())
        for chunk in blob_chunks:
            fp.write(chunk)
    print(f"[KD-V12] DONE in {(time.time()-t_all)/60:.1f} min! Covered {copied + done}/{n_total} records -> {out_kd}", flush=True)


if __name__ == "__main__":
    main()
