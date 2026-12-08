import glob
import math
import os
import struct
import sys
import time
import wave
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# ======================================================================================
# AMA-10 Phase-4 Section 12 & 14: Repetition Degeneration, Continuity & Modality Audit
#   - Exact R_n = 1 - |UniqueNgrams_n(y)| / (|y| - n + 1) for n in (2, 3, 4, 8)
#     at fixed generation lengths L in (64, 128), across EN/ZH/JA/Hakka/Cantonese/Code
#   - Reports N/A if |y| < n; tracks periodic loops, abnormal EOS, mean output entropy (bits)
#   - ZERO repetition_penalty / no_repeat_ngram / hardcoded suppression!
#   - Section 14 exact independent multimodal accounting (images/pixels, audio sec/samples)
# Strictly low CPU: OMP/MKL/NUMEXPR=1, torch.set_num_threads(1), BELOW_NORMAL priority.
# ======================================================================================

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
except Exception:
    pass

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ngram_rep_rate(seq, n: int):
    if len(seq) < n:
        return None
    total = len(seq) - n + 1
    uniq = len({tuple(seq[i:i + n]) for i in range(total)})
    return 1.0 - (uniq / total)


def has_periodic_loop(seq, min_period=2, max_period=16, min_reps=3) -> bool:
    L = len(seq)
    for p in range(min_period, max_period + 1):
        need = p * min_reps
        if L < need: continue
        for s in range(0, L - need + 1):
            blk = seq[s:s + p]
            if all(seq[s + k * p:s + (k + 1) * p] == blk for k in range(1, min_reps)):
                return True
    return False


def audit_multimodal_datasets():
    """Section 14: Exact independent modality counts (NEVER converted to text tokens!)."""
    vis_path = r"D:\project\codex\AMA-10\runs\ama10_data\train_vision.bin"
    wav_dir  = r"D:\project\codex\AMA-10\runs\ama10_data\voice_wavs"
    n_imgs, img_px = 0, 0
    if os.path.exists(vis_path):
        with open(vis_path, "rb") as f:
            hdr = f.read(16)
            if len(hdr) == 16:
                magic, n_imgs, h, w = struct.unpack("<4I", hdr)
                img_px = n_imgs * h * w
    wavs = glob.glob(os.path.join(wav_dir, "*.wav"))
    tot_samples, tot_sec = 0, 0.0
    for wp in wavs:
        try:
            with wave.open(wp, "rb") as wf:
                nf = wf.getnframes()
                sr = wf.getframerate()
                tot_samples += nf
                tot_sec += nf / max(sr, 1)
        except Exception:
            pass
    print(f"  [Section 14 Multimodal Exact Accounting] Vision: {n_imgs:,} unique images ({img_px:,} px, 0 text tokens claimed) | "
          f"Audio: {len(wavs)} WAVs ({tot_sec:.2f}s, {tot_samples:,} PCM samples, 0 text tokens claimed)", flush=True)


def main():
    model_dir = sys.argv[1] if len(sys.argv) > 1 else r"D:\project\codex\AMA-10\runs\experiments\hf_r12b"
    label     = sys.argv[2] if len(sys.argv) > 2 else os.path.basename(model_dir)
    print(f"=== PHASE-4 SECTION 12 REPETITION & CONTINUITY AUDIT: [{label}] ===", flush=True)
    audit_multimodal_datasets()

    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, use_kernels=False).to(DEVICE).eval()

    # 12 diverse unseen natural-language continuation prompts (NO tags, NO repetition_penalty!)
    prompts = [
        ("EN",  "In modern computer architecture, memory hierarchy bridges the gap between processor speed and main memory latency by"),
        ("EN",  "Photosynthesis is the biochemical process through which green plants and cyanobacteria convert sunlight into"),
        ("ZH",  "在现代人工智能系统中，大规模无重复基础预训练之所以决定模型的语言泛化上限，是因为"),
        ("ZH",  "从物理学角度来看，地球围绕太阳公转的轨道稳定运行主要依赖于万有引力与角动量守恒，具体而言"),
        ("JA",  "現代のオペレーティングシステムにおいて、仮想記憶管理とキャッシュの局所性が重要な理由は"),
        ("JA",  "機械学習モデルが未知の文章に対して自然な続きを生成するためには、データ多様性と"),
        ("HAK", "客家话保留了大量中古汉语个声调同词汇，日常交流中大家常讲"),
        ("YUE", "喺人工智能研究入面，想要模型真正理解唔同语言同方言，最重要嘅系"),
        ("CODE","def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr) // 2\n"),
        ("CODE","int binary_search(const int *a, int n, int target) {\n    int lo = 0, hi = n - 1;\n"),
        ("MATH","To prove that the sum of the first n positive integers equals n(n+1)/2 by mathematical induction, we first check"),
        ("MIX", "User: Explain in one paragraph why deduplicating web text improves language model generalization.\nAssistant: "),
    ]

    for gen_len in (64, 128):
        r_acc = {2: [], 3: [], 4: [], 8: []}
        loops = 0
        abn_eos = 0
        ent_list = []
        by_lang = {}
        with torch.no_grad():
            for lang, pr in prompts:
                ids = tok.encode(pr, return_tensors="pt").to(DEVICE)
                cur = ids
                out_ids = []
                ents = []
                ended_early = False
                for _ in range(gen_len):
                    lg = model(cur).logits[0, -1].float()
                    probs = F.softmax(lg, dim=-1)
                    ent_bits = -(probs * probs.clamp_min(1e-12).log2()).sum().item()
                    ents.append(ent_bits)
                    nxt = int(lg.argmax().item())
                    if nxt in (2, 6):
                        ended_early = True
                        break
                    out_ids.append(nxt)
                    cur = torch.cat([cur, torch.tensor([[nxt]], device=DEVICE)], dim=1)
                    if cur.size(1) > 512: cur = cur[:, -512:]
                if ended_early and len(out_ids) < 8:
                    abn_eos += 1
                if has_periodic_loop(out_ids):
                    loops += 1
                ent_list.append(float(np.mean(ents)) if ents else 0.0)
                for n in (2, 3, 4, 8):
                    rn = ngram_rep_rate(out_ids, n)
                    if rn is not None:
                        r_acc[n].append(rn)
                r4_s = ngram_rep_rate(out_ids, 4)
                by_lang.setdefault(lang, []).append(r4_s if r4_s is not None else 0.0)
                if gen_len == 64 and lang in ("EN", "ZH", "CODE", "YUE"):
                    txt = tok.decode(out_ids, skip_special_tokens=True).replace("\n", "\\n")
                    print(f"    [Sample L=64 {lang:4s}] R4={(r4_s if r4_s is not None else -1):.3f} | ent={np.mean(ents):.2f}b | {txt[:115]}", flush=True)

        fmt_r = " | ".join(f"R{n}={np.mean(r_acc[n]):.3f} (N={len(r_acc[n])})" if r_acc[n] else f"R{n}=N/A" for n in (2, 3, 4, 8))
        lang_r4 = " ".join(f"{k}:{np.mean(v):.2f}" for k, v in by_lang.items())
        print(f"  [Greedy L={gen_len:3d}, NO penalty] {fmt_r} | LoopRate={loops}/{len(prompts)} ({100*loops/len(prompts):.1f}%) | "
              f"AbnEOS={abn_eos} | MeanEnt={np.mean(ent_list):.2f} bits | PerLangR4=[{lang_r4}]", flush=True)


if __name__ == "__main__":
    main()
