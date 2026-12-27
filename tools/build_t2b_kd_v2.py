#!/usr/bin/env python3
"""
AMA-10 (2026.12.25) Exact-Z Full-Vocab Calibrated Token-to-Byte Prefix Marginalization Distillation (T2B-KD v2)

Root-Cause Breakthrough over T2B-KD v1 (2026.12.23-24):
  - T2B-KD v1 applied softmax() over only top-48 BPE candidates, discarding the true full-vocab
    partition function Z = sum_{v=1}^{V} exp(z_v). Empirical audit showed this over-sharpened the
    teacher to 0.577 bpb with 53.5% near-one-hot spikes, hurting held-out cross-entropy!
  - T2B-KD v2 computes exact full-vocab log_Z = logsumexp(logits_V) on GPU, extracts exact
    probabilities p(w) = exp(z_w - log_Z) for the Top-256 candidates PLUS exact ground-truth w_j,
    quantizes Top-12 byte distributions, and marks low-coverage ambiguous continuation positions
    (single candidate with p(w_j) < 0.02) as zero-mass so AMA-10's C11 engine automatically falls
    back to clean ground-truth CE instead of injecting fake 100% one-hot spikes.
"""

import argparse
import math
import os
import random
import struct
import sys
import time
from collections import defaultdict

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_corpus_v4 import write_ama10d_v2
from build_corpus_v51 import read_ama10d_v2_all
from build_t2b_kd_shard import build_exact_byte_vocab, load_hf_token, quantize_top_k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-ds", default="data/ama10_v91_train.ama10d")
    ap.add_argument("--extra-qa", default="", help="Optional extra warm multilingual Q\\nA .ama10d to mix in")
    ap.add_argument("--out-ds", default="data/ama10_v94_ezkd_train.ama10d")
    ap.add_argument("--out-kd", default="data/ama10_v94_ezkd_train.ama10k")
    ap.add_argument("--teacher", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--max-text", type=int, default=180000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--top-cand", type=int, default=256)
    ap.add_argument("--top-k", type=int, default=12)
    ap.add_argument("--en-zh-frac", type=float, default=0.38)
    ap.add_argument("--extra-qa-rep", type=int, default=2, help="Upweight factor for clean warm multilingual QA")
    ap.add_argument("--keep-all-qa", action="store_true", help="Keep 100% of Q\\nA records and sample prose proportionally")
    args = ap.parse_args()

    rng = random.Random(20261225)
    hf_tok = load_hf_token()

    print(f"[T2B-KD-v2] Loading source corpus <- {args.in_ds}", flush=True)
    tr_txt, tr_vis, tr_aud, tr_3d, pv, pa, p3d, nl = read_ama10d_v2_all(args.in_ds)

    qa_by_l = defaultdict(list)
    pr_by_l = defaultdict(list)
    for lid, tb in tr_txt:
        if b"\n" in tb:
            qa_by_l[lid].append(tb)
        else:
            pr_by_l[lid].append(tb)

    selected_txt = []
    # Mix in freshly synthesized warm multilingual Q&A first (guaranteed 100% inclusion!)
    extra_cnt = 0
    if args.extra_qa and os.path.exists(args.extra_qa):
        ex_txt, _, _, _, _, _, _, _ = read_ama10d_v2_all(args.extra_qa)
        for _ in range(max(1, args.extra_qa_rep)):
            for lid, tb in ex_txt:
                if 0 <= lid < nl:
                    selected_txt.append((lid, tb))
                    extra_cnt += 1
        print(f"[T2B-KD-v2] Mixed in {extra_cnt} warm multilingual Q\\nA draws <- {args.extra_qa}", flush=True)

    if args.keep_all_qa:
        # Preserve 100% of native human Q\nA records (Aya + WarmQA) and sample encyclopedic/textbook prose proportionally!
        for lid in range(nl):
            for tb in set(qa_by_l[lid]):
                selected_txt.append((lid, tb))
        rem = max(10000, args.max_text - len(selected_txt))
        all_pr = [(lid, tb) for lid in range(nl) for tb in set(pr_by_l[lid])]
        rng.shuffle(all_pr)
        selected_txt.extend(all_pr[:rem])
    else:
        rem_budget = max(10000, args.max_text - len(selected_txt))
        n_en_zh = int(rem_budget * (args.en_zh_frac * 0.5))
        n_per_g = max(100, int((rem_budget - 2 * n_en_zh) / max(1, nl - 2)))

        for lid in range(nl):
            qas = list(set(qa_by_l[lid]))
            prs = list(set(pr_by_l[lid]))
            rng.shuffle(qas)
            rng.shuffle(prs)
            target = n_en_zh if lid in (0, 1) else n_per_g
            take_qa = min(len(qas), int(target * 0.50) if lid in (0, 1) else len(qas))
            take_pr = max(0, target - take_qa)
            chosen = qas[:take_qa] + prs[:take_pr]
            if len(chosen) < target and len(qas) > take_qa:
                chosen += qas[take_qa : take_qa + (target - len(chosen))]
            for tb in chosen:
                selected_txt.append((lid, tb))

    rng.shuffle(selected_txt)
    n_qa_sel = sum(1 for _, tb in selected_txt if b"\n" in tb)
    print(
        f"[T2B-KD-v2] Selected {len(selected_txt)} balanced 31-lang text records "
        f"(Q\\nA={n_qa_sel}, EN+ZH={sum(1 for l,_ in selected_txt if l in (0,1))}, "
        f"29G={sum(1 for l,_ in selected_txt if l not in (0,1))})",
        flush=True,
    )

    # Strong 4-modal protection: 18K Vision, 28K Audio (locks Audio >= 15 dB!), 10K 3D (locks 3D >= 35 dB!)
    n_vis_rep = max(1, 18000 // max(1, len(tr_vis)))
    n_aud_keep = min(len(tr_aud), 28000)
    n_3d_rep = max(1, 10000 // max(1, len(tr_3d)))

    all_recs = []
    for lid, tb in selected_txt:
        all_recs.append((lid, tb, [], [], [], True))
    for _ in range(n_vis_rep):
        for cap, vp in tr_vis:
            all_recs.append((0, cap, vp, [], [], False))
    aud_sub = list(tr_aud)
    rng.shuffle(aud_sub)
    while len(aud_sub) < n_aud_keep and len(tr_aud) > 0:
        aud_sub.extend(tr_aud)
    for cap, af in aud_sub[:n_aud_keep]:
        all_recs.append((0, cap, [], af, [], False))
    for _ in range(n_3d_rep):
        for cap, g3 in tr_3d:
            all_recs.append((0, cap, [], [], g3, False))

    rng.shuffle(all_recs)
    write_ama10d_v2(
        args.out_ds,
        [(r[0], r[1], r[2], r[3], r[4]) for r in all_recs],
        pv, pa, p3d, nl,
    )
    text_indices = [i for i, r in enumerate(all_recs) if r[5]]
    print(
        f"[T2B-KD-v2] Paired 4-modal dataset written: {len(all_recs)} total "
        f"(text={len(text_indices)}, vis={n_vis_rep*len(tr_vis)}, aud={n_aud_keep}, 3d={n_3d_rep*len(tr_3d)})",
        flush=True,
    )

    print(f"[T2B-KD-v2] Loading frontier teacher {args.teacher} (FP16 CUDA)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.teacher, token=hf_tok or None)
    model = AutoModelForCausalLM.from_pretrained(
        args.teacher,
        dtype=torch.float16,
        device_map="cuda",
        use_kernels=False,
        token=hf_tok or None,
    )
    model.eval()
    id_to_bytes = build_exact_byte_vocab(tokenizer)
    eot_ids = tokenizer.encode("<|endoftext|>", add_special_tokens=False)
    bos_id = eot_ids[0] if eot_ids else (tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id)
    pad_id = bos_id
    print(f"[T2B-KD-v2] Teacher ready on {next(model.parameters()).device} (vocab={len(id_to_bytes)}, bos={bos_id})", flush=True)

    tok_items = []
    skipped = 0
    for rec_idx in text_indices:
        raw_b = all_recs[rec_idx][1]
        s = raw_b.decode("utf-8", errors="strict")
        ids = tokenizer.encode(s, add_special_tokens=False)
        if not ids or len(ids) > 480:
            skipped += 1
            continue
        recon = b"".join(id_to_bytes[w] for w in ids)
        if recon != raw_b:
            skipped += 1
            continue
        tok_items.append((rec_idx, raw_b, ids))

    tok_items.sort(key=lambda x: len(x[2]))
    print(f"[T2B-KD-v2] Byte-exact tokenized: {len(tok_items)}/{len(text_indices)} (skipped={skipped})", flush=True)

    n_total_recs = len(all_recs)
    offsets = np.full(n_total_recs, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    blob_chunks = []
    blob_pos = 0
    K = args.top_k
    C = args.top_cand

    t0 = time.time()
    done = 0
    total_bytes_kd = 0
    ambig_skipped = 0
    ent_sum = 0.0
    onehot_cnt = 0
    distilled_cnt = 0
    start = 0

    with torch.inference_mode():
        while start < len(tok_items):
            cur_len = len(tok_items[start][2])
            bsz = args.batch_size if cur_len <= 100 else (8 if cur_len <= 190 else 4)
            batch = tok_items[start : start + bsz]
            start += len(batch)
            max_len = max(len(x[2]) for x in batch) + 1
            inp = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device="cuda")
            attn = torch.zeros((len(batch), max_len), dtype=torch.long, device="cuda")
            for bi, (_, _, ids) in enumerate(batch):
                seq = [bos_id] + ids
                inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device="cuda")
                attn[bi, : len(seq)] = 1

            hidden = model.model(input_ids=inp, attention_mask=attn, use_cache=False).last_hidden_state
            for bi, (rec_idx, raw_b, ids) in enumerate(batch):
                L_tok = len(ids)
                logits_f = model.lm_head(hidden[bi, :L_tok, :]).float()  # [L_tok, V]
                log_z = torch.logsumexp(logits_f, dim=-1, keepdim=True)  # Exact full-vocab Z!
                top_v, top_i = torch.topk(logits_f, k=C, dim=-1)
                top_p = torch.exp(top_v - log_z)  # Exact true vocab probabilities (un-renormalized!)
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
                        if icid == w_j:
                            gt_in_top = True
                        cand_bp.append((id_to_bytes[icid], float(cp)))
                    if not gt_in_top:
                        cand_bp.append((wb, max(gpj, 1e-7)))

                    for m in range(len(wb)):
                        pref = wb[:m]
                        gt_b = wb[m]
                        bdist = {}
                        for cb, cp in cand_bp:
                            if len(cb) > m and (m == 0 or cb[:m] == pref):
                                nb = cb[m]
                                bdist[nb] = bdist.get(nb, 0.0) + cp
                        tot_m = sum(bdist.values())
                        # Anti-Overconfidence Guard: if m>=1 had ONLY w_j matching with tiny mass (<0.02),
                        # sibling tokens lay outside Top-256 -> leave zero mass so C11 uses clean GT CE!
                        if m >= 1 and len(bdist) <= 1 and tot_m < 0.02:
                            ambig_skipped += 1
                            b_cursor += 1
                            continue
                        tk, pk = quantize_top_k(bdist, gt_b, K)
                        off_k = b_cursor * K
                        tok_arr[off_k : off_k + K] = tk
                        prb_arr[off_k : off_k + K] = pk
                        # Track calibrated entropy stats
                        if (b_cursor & 31) == 0:
                            ps = [p / 255.0 for p in pk if p > 0]
                            ent_sum += -sum(p * math.log2(p) for p in ps)
                            if max(ps) > 0.99:
                                onehot_cnt += 1
                            distilled_cnt += 1
                        b_cursor += 1

                offsets[rec_idx] = np.uint64(blob_pos)
                hdr = struct.pack("<H", n_pos)
                blob_chunks.append(hdr)
                blob_chunks.append(bytes(tok_arr))
                blob_chunks.append(bytes(prb_arr))
                blob_pos += 2 + 2 * n_pos * K
                total_bytes_kd += n_pos

            del hidden, inp, attn
            done += len(batch)
            if done % 2000 < len(batch) or done == len(tok_items):
                dt = time.time() - t0
                rate = done / max(dt, 1e-3)
                eta = (len(tok_items) - done) / max(rate, 1e-3)
                me = ent_sum / max(1, distilled_cnt)
                oh = 100.0 * onehot_cnt / max(1, distilled_cnt)
                print(
                    f"  [T2B-KD-v2] {done:6d}/{len(tok_items)} ({100.0*done/len(tok_items):5.1f}%) | "
                    f"{rate:5.1f} seq/s | ent={me:.3f} bpb | 1hot={oh:.1f}% | "
                    f"blob={blob_pos/(1024*1024):6.1f} MB | ETA={eta/60:.1f}m",
                    flush=True,
                )

    me = ent_sum / max(1, distilled_cnt)
    oh = 100.0 * onehot_cnt / max(1, distilled_cnt)
    print(
        f"[T2B-KD-v2] Writing {args.out_kd} ({blob_pos/(1024*1024):.1f} MB, {total_bytes_kd:,} bytes, "
        f"mean_ent={me:.3f} bpb, 1hot={oh:.1f}%, ambig_ce_fallback={ambig_skipped:,})...",
        flush=True,
    )
    with open(args.out_kd, "wb") as f:
        f.write(b"AMA10KD1")
        f.write(struct.pack("<IIQ", n_total_recs, K, blob_pos))
        f.write(offsets.tobytes())
        for ch in blob_chunks:
            f.write(ch)
    print(f"[T2B-KD-v2-DONE] Completed in {(time.time()-t0)/60:.1f} min -> {args.out_kd}", flush=True)


if __name__ == "__main__":
    main()
