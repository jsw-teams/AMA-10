"""
AMA-10 Pure C11 OpenCL Official lm-eval 0.4.x Online Benchmark Harness
- Evaluates REAL official HuggingFace lm-eval tasks (lambada_openai, hellaswag, piqa, arc_easy, boolq)
  directly through Pure C11 OpenCL src/build/libama10.dll (ZERO PyTorch reimplementation, ZERO fake scores).
- Computes exact lossless UTF-8 byte-level conditional log-likelihood:
    log P(cont | ctx) = sum_{t=0}^{len(cont)-1} log P(cont[t] | ctx, cont[<t])
"""
import argparse
import ctypes
import json
import os
import sys
import time
from typing import List, Tuple

os.environ.setdefault("HF_HOME", r"D:\project\codex\AMA-10\runs\p4_warehouse\hf_cache")
os.environ["HF_HUB_DISABLE_XET"] = "1"

import lm_eval
from lm_eval.api.model import LM


class AMA10OpenCLLM(LM):
    def __init__(self, ckpt_path: str, dll_path: str = None, max_byte_len: int = 512, platform: int = 0, device: int = 0):
        super().__init__()
        if dll_path is None:
            dll_path = os.path.abspath(os.path.join("src", "build", "libama10.dll"))
        self.lib = ctypes.CDLL(dll_path)
        self.lib.ama10_unified_open_handle.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        self.lib.ama10_unified_open_handle.restype = ctypes.c_void_p
        self.lib.ama10_unified_close_handle.argtypes = [ctypes.c_void_p]
        self.lib.ama10_unified_close_handle.restype = None
        self.lib.ama10_unified_score_continuation.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        self.lib.ama10_unified_score_continuation.restype = ctypes.c_float
        self.lib.ama10_unified_generate_handle.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_uint64,
        ]
        self.lib.ama10_unified_generate_handle.restype = ctypes.c_int

        self.ckpt_path = os.path.abspath(ckpt_path)
        self.max_byte_len = max_byte_len
        self.handle = self.lib.ama10_unified_open_handle(
            self.ckpt_path.encode("utf-8"), max_byte_len, platform, device
        )
        if not self.handle:
            raise RuntimeError(f"Failed to open Pure C11 OpenCL AMU1 checkpoint: {self.ckpt_path}")

    def close(self):
        if getattr(self, "handle", None):
            self.lib.ama10_unified_close_handle(self.handle)
            self.handle = None

    def __del__(self):
        self.close()

    def _score_pair(self, ctx_str: str, cont_str: str) -> Tuple[float, bool]:
        ctx_b = ctx_str.encode("utf-8", errors="ignore")
        cont_b = cont_str.encode("utf-8", errors="ignore")
        if len(cont_b) == 0:
            return 0.0, True
        if len(ctx_b) == 0:
            ctx_b = b"\n"
        greedy = ctypes.c_int(0)
        ll = float(
            self.lib.ama10_unified_score_continuation(
                self.handle,
                ctx_b,
                len(ctx_b),
                cont_b,
                len(cont_b),
                ctypes.byref(greedy),
            )
        )
        return ll, bool(greedy.value)

    def loglikelihood(self, requests) -> List[Tuple[float, bool]]:
        out = []
        for req in requests:
            ctx, cont = req.args
            out.append(self._score_pair(ctx, cont))
        return out

    def loglikelihood_rolling(self, requests) -> List[Tuple[float]]:
        out = []
        for req in requests:
            (text,) = req.args
            b = text.encode("utf-8", errors="ignore")
            if len(b) <= 1:
                out.append((0.0,))
                continue
            total_ll = 0.0
            step = max(64, self.max_byte_len // 2)
            pos = 0
            while pos + 1 < len(b):
                end = min(len(b), pos + self.max_byte_len)
                ctx_end = pos + 1 if pos == 0 else min(end - 1, pos + step)
                ctx_b = b[max(0, ctx_end - (self.max_byte_len - (end - ctx_end))):ctx_end]
                cont_b = b[ctx_end:end]
                greedy = ctypes.c_int(0)
                total_ll += float(
                    self.lib.ama10_unified_score_continuation(
                        self.handle, ctx_b, len(ctx_b), cont_b, len(cont_b), ctypes.byref(greedy)
                    )
                )
                if end == len(b):
                    break
                pos = end - step
            out.append((total_ll,))
        return out

    def generate_until(self, requests) -> List[str]:
        out = []
        for req in requests:
            ctx, gen_kwargs = req.args
            until = gen_kwargs.get("until", ["\n"])
            if isinstance(until, str):
                until = [until]
            max_gen = int(gen_kwargs.get("max_gen_toks", 64)) * 3
            max_gen = min(max(32, max_gen), 256)
            ctx_b = ctx.encode("utf-8", errors="ignore")
            buf = ctypes.create_string_buffer(max_gen + 1)
            n = self.lib.ama10_unified_generate_handle(
                self.handle, ctx_b, len(ctx_b), buf, max_gen, ctypes.c_float(0.0), ctypes.c_uint64(20261213)
            )
            txt = buf.raw[: max(0, n)].decode("utf-8", errors="replace")
            for stop in until:
                if stop and stop in txt:
                    txt = txt.split(stop)[0]
            out.append(txt)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/p4_warehouse/checkpoints/protected_baseline.ama")
    ap.add_argument("--tasks", default="piqa,arc_easy,sciq,boolq,hellaswag,lambada_openai,winogrande")
    ap.add_argument("--limit", type=int, default=200, help="Eval samples per task (0 = full split)")
    ap.add_argument("--max-byte-len", type=int, default=1024)
    ap.add_argument("--platform", type=int, default=0)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out", default="runs/locked_eval/lm_eval_opencl.json")
    args = ap.parse_args()

    t0 = time.time()
    model = AMA10OpenCLLM(args.ckpt, max_byte_len=args.max_byte_len, platform=args.platform, device=args.device)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    limit = None if args.limit <= 0 else args.limit
    print(f"[LM-EVAL OpenCL] ckpt={args.ckpt} | tasks={tasks} | limit={limit}", flush=True)
    res = lm_eval.simple_evaluate(model=model, tasks=tasks, limit=limit)
    model.close()

    summary = {"ckpt": args.ckpt, "limit": limit, "elapsed_s": round(time.time() - t0, 1), "results": res.get("results", {})}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
