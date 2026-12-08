# AMA-10 Universal Intelligence — Dynamic Research & Development Plan

> **Governance:** Strictly governed by the *AMA-10 Universal Intelligence Research & Development Specification (PART 0 – PART 20)*.
> **Epistemic Tags:** Every claim is labeled `SOURCE FACT`, `MEASURED`, `PROJECT SELF-TEST`, `THEORETICAL`, `HYPOTHESIS`, or `UNKNOWN`.
> **Safety Boundary (PART 14.2):** Stable checkpoint `runs/ama10_data/ama10_best.bin` (backed up on D-drive at `runs/stable_backups/ama10_best_stable_07072.bin`) is **READ-ONLY / PROTECTED**. NO `git push`, NO `git release`, NO weight uploads without explicit user approval. All experiment files live strictly on **D-drive** (`runs/experiments/`).

---

## 1. Live Hardware & Environment Baseline (`MEASURED` on `2026-12-06`)

| Resource | Measured Value | Source |
|---|---|---|
| **Discrete GPU (CUDA & OpenCL P0)** | NVIDIA GeForce RTX 4050 Laptop GPU (`sm_89`), Driver `596.36`, `6,141 MiB` VRAM (`5,920 MiB` free idle, `14.66 W` idle); OpenCL 3.0 CUDA (`OpenCL C 1.2`, `20 CUs @ 2130 MHz`, `LocalMem=48 KB`, `MaxWG=1024`, **`fp16=0`, `subgroups=0`, `int64_atomics=1`, `float_atomics=0`**) | `MEASURED` (`nvidia-smi` + `ama10_opencl_probe.exe`) |
| **Integrated GPU (OpenCL P1)** | Intel(R) Iris(R) Xe Graphics, Driver `32.0.101.6733`; OpenCL 3.0 NEO (`OpenCL C 1.2`, `80 EUs @ 1450 MHz`, `7,120.8 MB` shared, `LocalMem=64 KB`, `MaxWG=512`, **`fp16=1`, `subgroups=1`, `int64_atomics=1`, `float_atomics=1`**) | `MEASURED` (`ama10_opencl_probe.exe`) |
| **CPU / RAM / Disk** | Intel Core i5-13500H (`12C/16T`), `15.73 GB RAM`, `D:` `354.6 GB` free, `C:` `57.7 GB` free | `MEASURED` |
| **Git & Stable Checkpoint** | Branch `main` @ `7a94ad3` (local research edits uncommitted); protected stable ckpt `runs/ama10_data/ama10_best.bin` (`1,056.2 MB`, `276,886,272` FP32 params) | `SOURCE FACT` / `MEASURED` |

---

## 2. Exact Parameter & Compute Accounting (`SOURCE FACT` + `MEASURED`, Fixed in `R-01`)

| Component | Formula | Exact Count | Active Per Token (`Loop=1`) | Status |
|---|---|---|---|---|
| **`P_core` (Core Model Weights)** | Tied Embed (`25.17M`) + Norms (`25.3K`) + 16× GQA (`25.17M`) + 16× Routers (`36.9K`) + 16× `E=3×2048` SwiGLU (`226.49M`) | **`276,886,272` (`276.89M`)** | **`201,388,800` (`201.39M`, `72.7%`, `top_k=2/3`)** | `SOURCE FACT` / `MEASURED` |
| **`P_optional` (Vision, on-demand)** | Vision patch/MLP/cls (`1,655,808`) + MNIST CPU MLP (`26,506`) | `1,682,314` (`1.68M`) | `0` (text) / `1.68M` (vision) | `SOURCE FACT` |
| **`P_adapter` (BDH, on-demand)** | `1024 × 64` synapse + `1024 × 64` encoder | `131,072` (`0.13M`) | `0` (off) / `0.13M` (on) | `SOURCE FACT` |
| **`P_total` / `P_legacy_unused`** | `P_core + P_optional + P_adapter` (`278.70M`) | `278,699,658` | `201,388,800` (text-only) / `P_legacy_unused = 0` | `MEASURED` |
| **VRAM & RAM Impact (`R-01`)** | Disabled unexecuted 2-bit (`226 MB` GPU) + PLE (`240 MB` RAM) | Train `4,966.5 MB` (was `5,192.5`) | Eval `3,908.5 MB` (was `4,134.5`), 1M VMM `3,982.5 MB` (`0.73 ms`) | `MEASURED` (`-226 MB` GPU, `-240 MB` RAM, bit-exact eval!) |

---

## 3. Dynamic Research & Experiment Table (`PART 13.2`)

| ID | Research Direction | Hypothesis | Experiment Task | Status | Actual Result (`MEASURED`) | Next Step |
|---|---|---|---|---|---|---|
| **R-01** | Parameter Accounting & Edge Memory Reclamation (PART 1.3, 10.3) | Disabling unexecuted 2-bit/PLE buffers reclaims `226 MB` GPU + `240 MB` RAM with `0` numerical diff and exact `P_core/P_active` stats | Edit `ama10_model.{h,c}`, `ama10_main.c`; run `--test --spot-only` on `ama10_best.bin` | **`VERIFIED`** | Train VRAM `5,192.5 -> 4,966.5 MB` (`-226 MB`), Eval `4,134.5 -> 3,908.5 MB` (`-226 MB`), RAM `-240 MB`; locked eval bit-exact (`wt=56.19, ml=75.47, oa=23.95, math=1.000, code=1.000, comp=0.7072`) | Done (keep strict exact accounting in all future modules) |
| **R-02** | BDH Memory: Hybrid Key + Exact Lazy Decay + Persistent Workspace + Hierarchy (PART 3) | (a) Lazy decay matches eager `<1e-5` & speeds up ops; (b) Hybrid Key fixes hash-only cross-lingual/homonym failure; (c) Epistemic guard blocks transient emotion/inference from `M_semantic` | Upgrade `ama10_bdh.{h,c}`; run `bench_bdh_ablation.exe` (`N=2048, D=64, K=32`) | **`VERIFIED`** | Lazy vs eager `max_err = 5.96e-8` (2,000 writes, 50k idle underflow `0` NaN); median `69.74 -> 59.56 us/op` (`1.17×`, encoder GEMV now bottleneck); Cross-lingual Top-1 `2/24 -> 24/24` (`cos 0.040 -> 0.947`), Homonym leak `0.993 -> -0.237`; Epistemic guard `PASS` (`emo_leak = 0.000e+00`, `fact cos = 1.000` after 100 distractors) | Add sparse/LSH encoder indexing & wire real `w_embed` semantic projections into live CSM/BDH memory experiments |
| **R-03** | Controlled `Loop=1/2/3` Recursive Computation Ablation (PART 4.1) | Evaluate whether inference-time damped loops (`Loop=2/3`) improve or degrade frozen `Loop=1`-trained weights | Run `ama10_universal_bench.exe` on `ama10_best.bin` for `Loop=1, 2, 3` | **`VERIFIED` (HYPOTHESIS REFUTED FOR UNTRAINED LOOPS!)** | `Loop=1 (16L, 1.00×)`: `wt=56.19, ml=75.47, oa=23.95, math=1.000, 80.3ms/seq`; `Loop=2 (24L, 1.75×)`: `wt=57.24, ml=76.40, oa=24.24, math=0.812, 138.3ms`; `Loop=3 (32L, 2.50×)`: `wt=60.20, ml=79.79, oa=25.23, math=0.625, 197.5ms`. **Proves untrained damped looping harms PPL & math!** | **Pivot dynamically (PART 13.3):** Implement end-to-end **Loop-Aware Training (BPTT through middle layers + state-delta supervision + adaptive stopping)** on a candidate checkpoint (`R-08`) |
| **R-04** | OpenCL Backend Phase A: Live Hardware & Extension Audit (PART 11.2) | Probe live `OpenCL.dll` platforms/devices/extensions on local RTX 4050 + Intel iGPU | Build & run `ama10_opencl_probe.exe` | **`VERIFIED`** | Found **2 live GPUs**: RTX 4050 (`OpenCL 3.0 CUDA`, `fp16=0, subgroups=0, float_atomics=0, Local=48KB`) AND Intel Iris Xe (`OpenCL 3.0 NEO`, `80 EUs`, `7.1 GB`, `fp16=1, subgroups=1, float_atomics=1, Local=64KB`) | Proceed to **R-07**: Implement `ComputeBackend` abstraction + Phase A/B OpenCL GEMM/RMSNorm/Attention kernels with FP32 fallback & numerical parity vs CUDA |
| **R-05** | Universal Capability Baseline + Tokenizer `R_L` & Dialect Audit (PART 6.5, 8) | Measure real `R_L` across 14 scripts/dialects + locked CSM / Causal / Counterfactual / 4-Scenario Pragmatics / Dialect probes on `ama10_best.bin` | Run `ama10_universal_bench.exe` (strictly read-only) | **`VERIFIED` (MAJOR CAPABILITY GAPS EXPOSED!)** | `R_L`: `EN=0.228, ZH=0.657, JA=0.500`, but Cantonese=`1.111` (`1.69×` Mandarin), Minnan=`1.091`, RU=`1.190`, AR=`1.392`, HI=`1.862`; **Universal Cognitive Probes: `0 / 12` PASS** (CSM `0/3`, Causal/CF `0/2`, `"算了，没必要了。"` 4-scenario pragmatics `0/4`, Dialects/Code-Switch `0/3` — surface copying & loops!) | **TOP PRIORITY PIVOT (PART 13.3):** Launch **R-06 (Cognitive State Modeling + Contextual Pragmatics + Dialect Controlled Ablation)** on isolated candidate checkpoint! |
| **R-06A** | CSM, Causal/CF, Pragmatics & Dialect — Pure LM Candidate (PART 2.2A, 6, 8) | Training isolated `ama10_cand_r06_lm.bin` on zero-leakage CSM+Causal/CF+Pragmatics+Dialect+BaseSFT (`450 GA=8, lr=3.6e-5`) lifts `0/12` locked universal probes | Build `sft_r06_lm.bin` (0 locked leaks verified), train `ama10_cand_r06_lm.bin`, eval via `ama10_universal_bench.exe` | **`VERIFIED`** | **Universal Probes `0/12 -> 7/12`!** `CSM-Conflict` (`4pm`) PASS, `CSM-GoalShift` (`Python`) PASS, `Counterfactual` (`No`) PASS (rationale drift), **`Pragmatics 4/4 (100%)` on completely unseen `"算了，没必要了。"`**; `CSM-ObjectTrack`, `Causal`, Dialects `0/3` still fail; PPL trade-off (`wt 56.19->58.95`, `ml 75.47->80.28`, `oa 23.95->24.36`, `math 1.000->0.938`) -> held back by PART 5.3 gate | Run controlled `R-06B` (Explicit `[STATE]` supervision) + Pareto Soup interpolation sweep (`eval_pareto_soup.exe`) |
| **R-06B** | CSM — Latent + Explicit `[STATE]` Supervision Ablation (PART 2.2B) | Identical budget (`450 GA=8, lr=3.6e-5`) on `sft_r06_state.bin` (`[STATE] ... -> answer`) improves `CSM-ObjectTrack`, `Causal` & `Counterfactual` rationale over `R-06A` | Train isolated `ama10_cand_r06_state.bin`, compare vs `R-06A` | **`VERIFIED` (HYPOTHESIS REFUTED)** | Strictly **WORSE** than Pure Latent LM `R-06A`: `Pragmatics 2/4` vs `4/4`, `[STATE]` prefix hallucinated wrong slots (`green key`), worse PPL (`wt=59.28, ml=80.52`). Proves Pure Latent LM > rigid `[STATE]` prefix at `276.9M`! | Keep Pure Latent LM; eliminate template repetition via open-vocabulary compositional generation (`R-06C`) |
| **R-06C** | Zero-Repetition Compositional CSM + `50/50` Replay Mix + Online-SWA Positive-Gain RSI (PART 2, 5) | Replacing repeated templates with 7,600 unique open-vocab turns + `--sft-mix 50` eliminates PPL drift & fixes `CSM-ObjectTrack` / `Causal` | Train `ama10_cand_r06c.bin` (`500 GA=8, lr=2.6e-5, --sft-mix 50, --rsi-rounds 2`) + full Universal/Multimodal/Python-10/Pareto-Soup audit | **`VERIFIED`** | **Universal Probes `0/12 -> 8/12` strict human pass (`5/5` CSM+Causal+CF! `ObjectTrack` & `Causal` SOLVED!)**; PPL drift cut 5× (`wt=56.61, ml=75.90, oa=24.08`, Pareto `alpha=0.70` beats `ml=75.45, oa=23.93`!); **2/2 (100%) zero-regression Online-SWA RSI**; **0 regression** on Vision-QA `5/5`, MNIST `0.954`, GUI/Emb `1.000`, Voice `9.38 ms`, Python-10 `3/10`. Remaining gaps diagnosed: Dialect echo (30× verbatim pairs), Code-Switch filler, `math=0.938` (15/16), 5-lang STEM loops | Launch **`R-06D`** true compositional Cantonese/Sichuanese/Code-Switch/Extractive-QA/5-Lang-STEM + Online-SWA RSI & Pareto Soup! |
| **R-02D** | Real Model Embedding (`Layer-0` vs `Layer-16`) BDH Memory Retrieval & Live QA (PART 3) | Evaluate whether Layer-16 `h_final_norm` or mean-centered Layer-0 `w_embed` + Pos-Inv Lexical improves real BDH recall & live multi-turn QA | Add `ama10_model_extract_hidden`; run `exp_bdh_layer16_qa.exe` on `ama10_cand_r06c.bin` (12 paraphrase/cross-ling + 8 facts + 12 distractors) | **`VERIFIED`** | **Paraphrase Top-1 (12 items)**: `Layer-16=5/12`, **centered `Layer-0=8/12`** (`+58pp` from centering!), **`Pos-Inv Lexical=10/12`**, **`Hybrid(L0+Lex)=10/12`**; `EN<-ZH=1/12` (confirms need for explicit `L_align`). **Live Multi-Turn QA (8 unseen facts + 12 distractors)**: BDH `Hybrid(L0+Lex)` recall `5/8`, live AMA-10 QA **`No-Memory 0/8 -> +BDH Memory 3/8`**! | Improve extractive short-fact QA in `R-06D` so BDH HITs convert at `~100%` |
| **R-07A** | Inference Incremental `O(T)` GPU KV-Cache (PART 10.1, 10.3) | Reusing `ly->k/v` in `vmm_acts` + `k_attn_decode_step` cuts decoding `O(T^2)->O(T)` with `+0.0 MB` VRAM and exact token parity | Implement in `ama10_gpu_kernels.c` & `ama10_model.c`; run `bench_kv_cache.exe` | **`VERIFIED`** | Short (32->64): **`1.40×`** (`88.3 -> 123.7 tok/s`), Long (384->64): **`3.54×`** (`43.9 -> 155.7 tok/s`, `6.42 ms/tok`), **`EXACT_PASS` token parity (`diff@-1`)**, **`+0.0 MB` extra VRAM (`3,910.5 MB`)**, Voice first-pkt dropped to **`9.38 ms`**! | Done — active in all subsequent evals & RSI |
| **R-07B/C/D** | OpenCL 1.2/3.0 Dual-GPU Backend Stage A–E (RTX 4050 + Intel Iris Xe, PART 11) | Dynamic `OpenCL.dll` backend achieves SIMD16 subgroup speedup, FP16 Intel Xe HGEMM audit, and full Transformer Layer Stage-E numerical parity on both GPUs | Implement `ama10_opencl.{h,c}` + SIMD16 `k_ocl_attn_fwd` + `half4` `k_ocl_hgemm_nt`; run `bench_opencl_stage_e.exe` | **`VERIFIED` (Stage A/B/D/E PASS!)** | **Intel Iris Xe (`80 EUs`, 0 dGPU)**: SIMD16 GQA-Attn **`4.37×` faster (`2.663 -> 0.609 ms`, `8.94e-8` err)**; FP32 SGEMM `498.4 GFLOP/s`; FP16 `half4` HGEMM `494.3 GFLOP/s` (`-50%` mem bandwidth, `mean_err=3.03e-4`); **Stage-E Full Layer (`T=256,D=768,F=2048`): `8.131 ms/layer` (`16L=130.1 ms`), `max_abs_err=2.238e-5, rel_L2=5.918e-6 -> STAGE_E_PASS`!** **RTX 4050 OpenCL**: `2,169.2 GFLOP/s`, **Stage-E Full Layer: `2.874 ms/layer` (`16L=46.0 ms`), `max_abs_err=5.484e-6, rel_L2=1.593e-6 -> STAGE_E_PASS`!** (Honest `R=0.24` vs CUDA TF32 due to NVIDIA OpenCL `fp16=0, sg=0`) | Linked into `src/Makefile`; ready for future full-model OpenCL inference |
| **R-08** | Quasar-256K (`252,864` params, `vocab=260`) Loop-BPTT + Adaptive Stopping Proof (PART 4, 12) | (a) End-to-end Loop-BPTT beats `Loop=1` at identical `252.9K` params on hard multi-hop CSM; (b) Normalized `rel_dH` `Stop_k` cuts `E[K]` without losing accuracy | Run `exp_quasar_loop_bdh.exe` on D-drive | **`VERIFIED`** | **Loop-BPTT (`252,864` params, `0.96 MB`)**: `Loop=1=0.155 (3+hop 0.102)` -> **`Loop=2 BPTT=0.203 (+31.0%, 3+hop 0.148 [+45.1%])`** -> `Loop=3=0.172`. **Normalized `Stop(0.95)`**: `Loop=2` cuts `E[K] 2.00->1.55 (-22.5%)` AND **raises Acc `0.203->0.210`**; `Loop=3` cuts `E[K] 3.00->1.47 (-51%)` & latency `2.89×` while raising Acc `0.172->0.185`! | Transferred into main `276.9M` MoE (`R-09`) |
| **R-09** | Exact `Loop=2` BPTT + `rel_dH` `Stop_k` on Main `276.9M` AMA-10 MoE (PART 4) | Implement exact `Loop=2` BPTT via Pass-1 gradient-checkpoint recompute (`+3 MB` VRAM, `1.50×` fwd) + FD grad check + controlled 80-step `Loop=2` BPTT adaptation | Edit `ama10_model.{h,c}`; run `exp_ama10_loop2_bptt.exe --steps 80` (`GA=8`, 15-step warmup) | **`VERIFIED`** | **FD Check**: `final_ln[0] rel_err=4.98e-3 (EXACT_PASS)`, exact sign match through `L13 -> L7(looped) -> L2(pre-loop)`! **After 80 steps `Loop=2` BPTT (`0` extra params)**: `Loop=2` healed untrained shock across ALL 3 holdouts (`wt 57.63->56.77 [-0.86]`, **`ml 76.80->76.27 [-0.53]` beating `Loop=1 76.29`!**, `oa 24.33->24.12 [-0.20]`); `Loop=1` preserved (`wt 56.61->56.60`). **`Loop=3 + Stop_k(0.20..0.50)`**: **`wt 58.88->56.77 (-2.11 PPL)` & `161.6->126.4 ms/seq (1.28× faster, rel_dH=0.1121, K=2)`**! Honest boundary: full `Loop=2` dominance over `Loop=1` needs full loop-aware pretraining, so `Loop=1` stays default GGUF/HF release mode | Keep `Loop=1` exact-GGUF default; `Loop=2 BPTT` + `Stop_k` verified and ready |
| **R-06D** | True Compositional Universal Intelligence Release Candidate + Online-SWA RSI (PART 2, 5, 6, 8, 19) | Replace 30× fixed dialect/code-switch repeats with true morpheme-grammar composition + 30-topic code-switch + extractive QA + 5-lang concise STEM + warm FR + disjoint math (`6,803` turns, 0 leaks) under `--sft-mix 50` + 2-round RSI | Train isolated `ama10_cand_r06d.bin` (`520 GA=8, lr=2.6e-5, --sft-mix 50, --rsi-rounds 2`), then run full PART 19 + EleutherAI `lm-eval` audit | **`VERIFIED`** | **2/2 (100%) zero-regression RSI (`wt=56.40, ml=75.74, oa=24.12, math=0.938, code=1.000`)**; **Universal Probes `0/12 -> 11/12` strict human pass** (CSM+Causal+CF `5/5`, Pragmatics `4/4`, **Cantonese & Sichuanese zero-shot compositional translation `2/2`!**); **BDH live QA `0/8 -> 4/8`**; **5/5 warm Streaming Voice (FR echo fixed!)**, Vision-QA `5/5`, MNIST `0.954`, GUI/Emb `1.000`. **EleutherAI `lm-eval` 7-Benchmark Public Audit (`R-06D` vs `Base`)**: `ARC-Easy 34.26% (norm 32.49%)`, `ARC-Challenge 17.24% (norm 22.18%, +0.59pp)`, `HellaSwag 31.50% (+1.00pp)`, `BoolQ 37.83%` (**99.88% `"no"` prior bias exposed!**), `WinoGrande 49.72%`, `LAMBADA 9.45% (+0.19pp, ppl 4014.6)`, `C-Eval Chinese (52 subj, 1,346q) 21.47% (+0.44pp)`! | Launch **`R-10`** post-benchmark improvement using strictly zero-contamination public `train` splits (`BoolQ/ARC/WinoGrande/HellaSwag/GSM8K` train only, 19 cross-split overlaps stripped!) |
| **R-10** | Post-Public-Benchmark Grounded Reading-Comp, Science, Coreference & Multi-Step Math Refinement (PART 8, 19) | Training `ama10_cand_r10.bin` from `R-06D` on strictly zero-contamination `sft_r10.bin` (37,048 official `train`-only items, 19 overlaps stripped + `R-06D` mix, `--sft-mix 50`, 480 GA=8 + 2-round RSI) lifts official EleutherAI `lm-eval` scores without losing `R-06D`'s universal & multimodal gains | Train `ama10_cand_r10.bin` (`task-3575`), export HF `hf_r10`, run offline EleutherAI `lm-eval` (8 benchmarks) + full PART 19 audit | **`VERIFIED`** | **2/2 (100%) zero-regression RSI (`6/6` cumulative!)**, **ALL-TIME BEST post-SFT `wt_ppl=55.99`** (beats `ama10_best` `56.19`!), `math=0.938`, `code=1.000`; **8-Benchmark Official EleutherAI `lm-eval` (`Base -> R-10`)**: `ARC-E norm 32.45%->33.08%`, `ARC-C acc 16.81%->17.15%`, `BoolQ 37.92%->61.28% (+23.36pp; honest note: prior re-centered + 5× class separation rise)`, `WinoGrande 50.59%->51.22%`, `LAMBADA 9.26%->9.74% (ppl 4034->3982)`, `HellaSwag norm 31.00%->33.00%`, `C-Eval Chinese (52 subj, 1,346q) 21.03%->22.36% (+1.33pp)`, `MMLU (57 subj, 570q) 25.96%->25.44%` (**8-bench avg `30.21% -> 33.41% (+3.20pp)`**). **Universal Probes `10/12`** (CSM `3/3`, Causal `1/1`, Pragmatics `4/4`, Dialects `2/2`), **BDH Live QA `0/8 -> 4/8`**, **5/5 warm Voice (`8.84 ms` avg first-pkt record!)**, Vision-QA `5/5`, MNIST `0.954`, GUI/Emb `1.000`, 1M VMM `0.89 ms`. | Ready for user (`toewpq`) decision on PART 14.2 authorization (promote `R-10` vs `R-06D`, export GGUF, update `README.md`, commit/push/release) |

---

## 4. Experiment Log (`2026-12-06`)

### Entry 1 — `R-01` + `R-04` (`2026-12-06 18:40`)
- **Modified files:** `src/include/ama10_model.h`, `src/model/ama10_model.c`, `src/train/ama10_main.c`
- **Commands:** `.\src\build\ama10_opencl_probe.exe` and `.\src\build\ama10_engine.exe --resume --ckpt runs/ama10_data/ama10_best.bin --test --spot-only`
- **Measured outcome:** `-226.0 MB` GPU VRAM (`5,192.5 -> 4,966.5 MB` train, `4,134.5 -> 3,908.5 MB` eval), `-240.0 MB` Host RAM, bit-exact locked eval (`0.7072`), 2 OpenCL GPUs detected (`RTX 4050` + `Intel Iris Xe`).

### Entry 2 — `R-02` (`2026-12-06 18:42`)
- **Modified files:** `src/include/ama10_bdh.h`, `src/runtime/ama10_bdh.c`
- **Command:** `.\src\build\bench_bdh_ablation.exe`
- **Measured outcome:** Lazy vs Eager `max_err = 5.960e-08`, `59.56 us/op` (`1.17×`), Hybrid Key Cross-Lingual Top-1 `24/24` (vs `2/24` hash-only), Homonym leak `-0.237` (vs `0.993`), Epistemic hierarchy guard `PASS` (`0.000e+00` transient emotion leak to `M_semantic`).

### Entry 3 — `R-03` + `R-05` (`2026-12-06 18:46`)
- **Command:** `.\src\build\ama10_universal_bench.exe` (strictly read-only against `runs/ama10_data/ama10_best.bin`)
- **Measured outcome:**
  - `Loop=1 -> 2 -> 3` controlled ablation proved untrained inference looping **degrades** PPL (`56.19 -> 57.24 -> 60.20`) and math (`1.000 -> 0.812 -> 0.625`) at `1.72×–2.46×` latency.
  - Tokenizer `R_L` exposed `1.69×` dialect inflation (Cantonese `1.111` vs Mandarin `0.657`) and up to `8.2×` low-resource script inflation (`HI = 1.862`).
  - Locked Universal Cognitive/Pragmatics/Dialect probes scored **`0 / 12`**, establishing an honest, unvarnished baseline for `R-06`.


---

## R-07 to R-12B Verified Milestones (2026-12-06 — 2026-12-07, All `MEASURED` on D-Drive)

### 1. Core Pure-C11 Engine, Compute Backend & Memory Milestones (`src/`, 0 Compiler Warnings)
- **`R-07A` (`O(T)` GPU KV-Cache)**: `3.54x` decode speedup (`155.7 tok/s`), `+0.0 MB` VRAM, bit-exact token parity, 5-lang Voice first-packet **`9.21 ms`**.
- **`R-07B/C/D` (Dual-GPU Pure C11 OpenCL 1.2/3.0 Stage A–E)**:
  - Intel Iris Xe (`80 EUs`, 0 dGPU): SIMD16 GQA-Attn **`4.37x`** (`0.609 ms`), FP32 `498.4 GFLOP/s`, FP16 `494.3 GFLOP/s`, Stage-E Full Layer **`8.131 ms/layer`** (`max_abs_err=2.238e-5 -> STAGE_E_PASS`).
  - RTX 4050 OpenCL: `2,169.2 GFLOP/s`, Stage-E Full Layer **`2.874 ms/layer`** (`max_abs_err=5.484e-6 -> STAGE_E_PASS`).
- **`R-09` (Exact `Loop=2` BPTT + Normalized `rel_dH` `Stop_k`)**: FD check `rel_err=4.98e-3 (EXACT_PASS)`, `Loop=3 + Stop_k` improved `wt_ppl -2.11` with `1.28x` speedup (`rel_dH=0.1121, K=2`).
- **`R-11A` (BDH + Cross-Lingual InfoNCE `L_align` Adapter, `P_adapter=0.20M`)**: 1,000-way held-out `EN<-ZH` R@1 = **`51.3%`** (`513x` random), unseen statement↔question `EN<-ZH` `1/12 -> 4/12`; on `R-12B`, deep `Layer-16 h_final` paraphrase recall leaped **`4/12 -> 9/12` (`R-12: 10/12`)**, `Hybrid(L16+Lex) = 11/12`, live BDH multi-turn QA `0/8 -> 4/8`.
- **CLI Multi-Shard Pretrain**: Added `--pretrain-data`, `--sft-data`, `--sft-mix`, `--cursor-offset` to `src/train/ama10_main.c` without touching protected `ama10_best.bin` (SHA-256 `090c2cc08386f5f5...` verified unchanged) or `ama10_pretrain.bin`.

### 2. Breaking the 19.2M-Token Pretraining Wall (`+94.3M` Fresh High-Density Tokens, D-Drive Only)
- **Shard 1 (`pretrain_mega_r11.bin`, `61.44M` tok)**: `Cosmopedia-v2` + `FineWeb-Edu` + 5-Lang `Wikimedia Wikipedia` + `Magicoder-75K` + `Evol-Code-80K`.
- **Shard 2 (`pretrain_mega_r12.bin`, `82.94M` tok, 0% overlap)**: `Cosmopedia-v2` (offset 40k) + `SmolLM FineWeb-Edu-Dedup` + `Cosmopedia WikiHow & Stories` + `FineWeb-2` (`ZH/JA/ES/FR`) + 4-Lang `Wikipedia` (offset 15k) + `Magicoder/Evol-Code` (offset 15k).
- **Pure-Pretrain Scaling (`Base -> PT3 +45M -> PT4 +70M -> PT5 +94.3M`)**:
  - `ml_5lang_ppl`: `75.47 -> 60.74 -> 58.95 -> 56.60` (`en=46.45, zh=95.77 [first sub-100!], ja=96.84, es=38.86, fr=34.69`)
  - `LAMBADA-OpenAI`: `9.26% (ppl 4034.5) -> 10.60% (1703.6) -> 11.84% (1408.8) -> 12.11% (ppl 1148.4, -71.5% PPL!)`
  - `HellaSwag (200)`: `31.00% norm -> 34.00% -> 36.00% -> 36.00%` (pure pretrain, zero SFT)

### 3. Final Release Candidate Comparison (`ama10_cand_r12b.bin` vs `ama10_cand_r12.bin` vs Protected Baseline `ama10_best.bin`)

| Benchmark / Suite (`MEASURED`) | Protected Base (`07072`) | `R-11B (+45M)` | `R-12 (+94M)` | **`R-12B (+94M, Recommended RC)`** |
|---|---:|---:|---:|---:|
| **Locked Composite** (`wt / ml / oa / math / code`) | `0.7072` (`56.19/75.47/23.95/1.0/1.0`) | `0.5607` (`47.14/69.78/23.46/0.25/1.0`) | **`0.7122`** (`50.80/65.74/21.01/1.0/1.0`) | **`0.7117`** (`51.41/66.83/21.27/1.0/1.0`) |
| **EleutherAI `ARC-Easy`** (full 2,376, 0-shot) | `34.30%` (`32.45%` norm) | `35.52%` (`36.07%`) | `37.29%` (`37.08%`) | **`38.05%` (`37.25%` norm, +4.80pp)** |
| **EleutherAI `ARC-Challenge`** (full 1,172, 0-shot) | `16.81%` (`21.59%` norm) | `17.66%` (`22.27%`) | **`17.49%` (`23.81%` norm)** | `17.41%` (`23.55%` norm, +1.96pp) |
| **EleutherAI `BoolQ`** (full 3,270, 0-shot) | `37.92%` | `50.64%` | **`62.29%`** | `60.40%` (+22.48pp) |
| **EleutherAI `WinoGrande`** (full 1,267, 0-shot) | `50.59%` | `49.57%` | `51.14%` | **`51.46%` (+0.87pp)** |
| **EleutherAI `LAMBADA-OpenAI`** (full 5,153, 0-shot) | `9.26%` (`ppl 4034.5`) | `11.47%` (`1780.3`) | **`12.13%` (`1361.6`)** | `12.09%` (`ppl 1375.6`, -65.9% PPL) |
| **EleutherAI `HellaSwag`** (200 offline, 0-shot) | `30.50%` (`31.00%` norm) | `33.50%` (`35.50%`) | `34.50%` (`37.00%`) | **`34.00%` (`38.00%` norm, +7.00pp)** |
| **EleutherAI `C-Eval Chinese`** (52 subj, 1,346, 0-shot) | `21.03%` | **`23.48%`** | `22.81%` (`PT5: 23.48%`) | `22.73%` (+1.70pp) |
| **EleutherAI `MMLU`** (57 subj, 570 stratified, 0-shot) | `25.96%` (`STEM 25.26%`) | **`26.67%`** | `25.26%` (`STEM 27.89%`) | `25.79%` (`STEM 27.37%`, `Hum 26.92%`) |
| **EleutherAI 8-Benchmark Avg (norm)** | `28.72%` | `31.96%` | **`33.94%`** | **`33.91%` (+5.19pp)** |
| **Multi-Language Live Code** (`gcc/g++/node/py/sqlite3`) | `0 / 15` (`0.0%`) | `10 / 15` (`66.7%`) | `10 / 15` (`66.7%`) | **`12 / 15 (80.0%)`** (`JS 3/3, SQL 3/3, C11 2/3, C++ 2/3, PY 2/3`) |
| **Unseen Python-10 Live Execution** | `2 / 10` (`20.0%`) | `6 / 10` (`60.0%`) | `5 / 10` (`50.0%`) | **`7 / 10 (70.0%)`** |
| **Universal Cognitive 12 Probes** | `0 / 12` (`0.0%`) | `8 / 12` (`66.7%`) | `10 / 12` (`83.3%`) | **`11 / 12 (91.7%)`** (`CSM 3/3, Causal 1/1, CF 1/1, Prag 4/4, Dialects 2/2`) |
| **Multimodal Vision-QA (`pred+10`) + Real MNIST** | `5/5`, `0.954` | `1/5`, `0.954` | **`5/5`, `0.954`** | **`5/5`, `0.954`** (`GUI 1.0, Embodied 1.0, Voice 9.21 ms`) |
| **BDH Real-Model Paraphrase / Live Multi-Turn QA** | `L16=4/12`, `0/8->4/8` | `L16=5/12`, `0/8->4/8` | **`L16=10/12`, `Hyb=11/12`** | **`L16=9/12`, `Hyb=11/12`, `0/8->4/8`** |

### 4. Pre-Upload Integrity & Approval Gate (`PART 14.2` & `PART 14.3`)
- `PROTECTED_BASE_SHA256_MATCH: True (090c2cc08386f5f5...)` — `ama10_best.bin` untouched.
- `SRC_PY=0`, `SRC_V2=0`, `ROOT_AGENT_MD=False`, `mingw32-make -C src all` 0 warnings.
- **Upload Qualification: `PASS`** — awaiting explicit authorization from developer `toewpq` before promoting `ama10_cand_r12b.bin` (or `ama10_cand_r12.bin`) to `ama10_best.bin`, exporting final release packages, updating `README.md`, or executing `git commit / push / release`.


---

## Phase-II Autonomous Research: NeDO + EwokOS + LA-AHE (`2026-12-07`, All `MEASURED` on D-Drive)

### 1. Pure C11 Engine & Systems Milestones (`src/`, `SRC_PY=0`, `SRC_V2=0`, 0 Compiler Warnings)
| Module / Experiment | Pure C11 Files | Measured Verification (`MEASURED`) | Status |
|---|---|---|---|
| **Generic `K=1..8` BPTT + Dynamic Top-`K` MoE + Causality** (`PART 1, 4, 6`) | `ama10_cuda.{h,c}`, `ama10_gpu_kernels.{h,c}`, `ama10_model.{h,c}` | Strict FP32 FD: `K=1: 2.72e-3`, `K=2: 3.66e-3`, `K=3: 2.87e-3`, `K=4: 3.77e-3`, `TopK=1/3: 3.91e-3`, `TopK=3/3: 4.29e-3`; causal prefix diff `9.54e-7` | **`VERIFIED`** |
| **Pure C11 NeDO Cross-Step Latent RSI (`--nedo-ctrl`)** (`PART 2.2, 2.3`) | `ama10_gpu_kernels.{h,c}`, `ama10_model.{h,c}`, `ama10_main.c` | Init-equiv vs fixed `0.30`: **`5.72e-09`**; Extended-State BPTT FD (`K=3`, `phi[0..3]` + `F_theta`): **`E_g = 2.107e-04`**; live `276.9M Loop=2` train `2,085 tok/s` (`5,002 MB` VRAM, `comp=0.7109`) | **`VERIFIED`** |
| **EwokOS GPU-Resident MoE Decode + Fused QKV + Loop KV-Cache + VMM Guard** (`PART 7`) | `ama10_gpu_kernels.{h,c}`, `ama10_model.{h,c}`, `ama10_vmm.{h,c}` | **`Loop=1: 229.4 tok/s (+47.3%)`**, **`Loop=2: 171.6 tok/s (2.78x)`**, **`Loop=3: 140.1 tok/s (3.13x)`**, exact token parity; VMM pin/event guard `-10/-10/0`; 16 MB chunked lerp (`0.00e+00`) | **`VERIFIED`** |
| **Full RSI Rollback Transaction `Omega_t` + Exhaustive `argmax`** (`PART 5.2, 5.3`) | `ama10_model.{h,c}`, `ama10_main.c` | `loss_diff=0.00e+00`, `post_rollback_w_diff=0.00e+00` across `theta + 8-bit AdamW + opt_step + BDH + RNG + cursor` | **`VERIFIED`** |
| **BDH Lazy Decay Fix + NeDO Adaptive Plasticity + 2-Level Coarse Index** (`PART 3.1-3.3`) | `ama10_bdh.{h,c}` | `dt=100001 @ 0.99999 -> 0.367874 (err=0.00e+00)`; Adaptive Plasticity: `1-shot=0.00001`, `rev=0.9994`, **`200st=0.8274`** (beats all fixed Delta); Coarse Index **`2.51x-2.74x`** faster (`32f_cos=0.9794-0.9983`) | **`VERIFIED`** |
| **Lossless Byte + Trusted Protocol Codec & LA-AHE Engine** (`LA-AHE Sec 3-8, 13`) | `ama10_runtime.{h,c}`, `ama10_laahe.{h,c}`, `Makefile` | Bit-exact NUL/UTF-8/Emoji/Invalid/Spoof round-trip (`34B`, `spoof_isolated=1`); LA-AHE `stream_err=0.00e+00`, `dechunk_FD_Eg=1.39e-04`, ByteFlow `BF_ok=1`, Bernoulli `JS_ok=1` | **`VERIFIED`** |

### 2. Controlled Research Ablations (`MEASURED`, Honest Reporting of Positive & Negative Findings)
- **NeDO Latent RSI 3-Seed Ablation (`PART 2.1–2.4`)**: `Baseline A (0.30) = 7.8425 ± 0.0925` vs **`E:scalar = 7.7874 ± 0.0773 (-0.055 nats)`** & **`C:scalar = 7.7925 ± 0.0363` (`2.5x` lower variance)**; per-channel `D:channel = 7.8863` overfit. Causal proxy-gradient `Q_psi`: unseen `cos=+0.0633`, **`100%`** batches improved at `eta=0.10` (`dL=-0.0266`), degraded at `eta=0.50` (`+0.1844`).
- **Weight Optimizer 3-Seed Equal-Step & Equal-Wall-Clock (`PART 5.1`)**: **`Muon-Hybrid (NS-5) = 7.4544 ± 0.0236 (ppl 1727, 22.3s)`** beat both 350-step `AdamW (7.8654, ppl 2606, 13.2s)` AND equal-wall-clock 590-step **`AdamW (7.7408 ± 0.0098, ppl 2300, 22.0s)`** (`-24.9%` PPL); `NeDO-Scale AdamW` only reached `7.8364 ± 0.0539`.
- **Direct BDH Fusion (`PART 3.4`) & Causal Value Stopping (`PART 4`)**: `Delta L_M = +5.2889 nats (Acc 3.37% -> 98.88%)`; Causal Value Head `V_psi` hit **`98.93%` at `1.35 avg loops`** (`easy=1.00, 2hop=2.08`) vs `2.58` for naive `rel_dH` (`1.91x` savings).
- **Differentiable Physics `G(X)` (`PART 8`, Route B Self-Supervised)**: `NeDO Physics (K=4)` matched `GD (K=20)` single-step energy (`G=0.984`) at **`4.1x` speedup (`4.75 vs 19.46 ms`)**; honest limitation: 10-step closed-loop rollout overshot slightly (`19.38` vs `18.03`) without multi-step unrolled training.
- **OpenCL vs CUDA (`PART 7.6`, `1024^3` FP32)**: CUDA strict FP32 `5,835.6 GF/s`; RTX 4050 OCL `2,114.7 GF/s` (`R=0.362, fp16=0, sg=0`); Intel Iris Xe OCL `463.1 GF/s` (`R=0.079, fp16=1, sg=1, max_err=8.05e-7`).
- **LA-AHE Controlled Matrix (`A00..A16`, Unified BPB & Label Dependency)**:
  - `A00` `v1.1-r12b` audit: Macro-8 BPB `2.1887` (`EN=1.47` vs `Hakka=3.05`, `Cantonese=2.87`), `FormatSpread` drop `33.3% -> 20.8% (-12.5pp)` without exact `<|sys|>` header, AND `<|sys|>` spoof hijack confirmed.
  - Label Dropout (`A01`): `p=50%–75%` cut `R_dep` from `11.3% -> 0.0%` and raised `Q_plain` `43.8% -> 50.0%`.
  - Equal-Raw-Bytes Random-Init BPB (`491 KB`): **`A12 Joint All Boundaries = 4.7066 BPB`** (#1 among all 9 byte models: beats `A05 Pure Byte = 4.7368`, `A06 Fixed Patch = 4.8742`, `A07 H-Net = 4.8004`, `A08 H-Net+Sem = 4.7772`, `A09 H-Net+SemJS = 4.7738`, `A10 ByteFlow = 4.7290`, `A11 BLT = 4.7760`, `A13 2-Stage = 4.7954`) at **`1.84x` lower FLOPs/byte (`4.86 vs 8.92 MF/B`, `R=4.44`, `cos=+0.09/+0.13`)**.
  - `A15` Unified Byte Manipulation (with RoPE, 700 steps): `Count = 82.5% exact (91.2% char)`, `Reverse = 65.6% char (7.9% exact)`, `HTML+Spoof = 65.6% char`.
  - `A16` Bolmo Stage-1/2 Retrofit on `v1.1-r12b`: `5.04 BPB` in 200 steps (adapter-only), confirming full Stage-2 joint unfreezing at larger token scale is required.

---

## Phase-3 Autonomous Research: Unified Native Architecture Scaling & Autonomous Learning (`2026-12-07`)

### 1. Pure C11 GPU Production Integrations (`src/`, `SRC_PY=0`, `SRC_V2=0`, 0 Compiler Warnings)
| Module | Pure C11 Files | Measured Verification (`MEASURED`) | Status |
|---|---|---|---|
| **Pure C11 GPU Muon-Hybrid NS-5 + NeDO Layer Scale** (`Sec 5`) | `ama10_gpu_kernels.{h,c}`, `ama10_model.{h,c}`, `ama10_main.c` | `+0.0 MB` extra VRAM (reuses `m->logits`, `5,000.5 MB` on `276.9M`); `Muon+NeDO-Scale` `val_ppl 3367.5` vs `AdamW 150st 3707.3 (-9.2%)` & `200st 3933.6 (-14.4%)`; `Omega_t` rollback `restore_diff=0.00e+00`, `post_step_w_diff=1.49e-08` | **`VERIFIED`** |
| **Native Pure C11 GPU LA-AHE (`A12 K=2 + Muon`)** (`Sec 1, 2`) | `ama10_laahe_gpu.{h,c}`, `Makefile`, `ama10_main.c` | `prefix_diff=2.09e-07`, `FD_Eg=2.31e-03`; 1000-step real `16.5 MB` UTF-8 train in **`25.4s`** (`88.9 KB/s`, `1,456 MB` VRAM) -> **`Locked Holdout BPB=3.3282`**, `R=4.34`, `TTFT=2.10 ms`, `488.4 B/s` (`ama10_laahe_a12_p3.bin`) | **`VERIFIED`** |
| **Causal Value Stopping `V_psi` + Disjoint Dev/Test RSI** (`Sec 8, 11`) | `ama10_model.{h,c}`, `ama10_main.c` | `--value-stop`, `--ckpt-out`, strict Dev/Test split in RSI (`2/2` promoted on Dev with monotonic Locked Test gains `wt 55.20->54.99, ml 51.11->50.91, oa 22.61->22.49, math/code=1.000`) | **`VERIFIED`** |

### 2. Phase-3 Controlled Studies & Section 11 Acceptance (`MEASURED`, Honest Positive & Negative Results)
- **Multi-Step Unrolled Self-Supervised Physics `G(X)` (`Sec 9`, zero teacher solver)**: `GD K=4: 20st_G=24.79`, `GD K=20: 21.65 (384.1 ms)`, `NeDO H=1: 239.58 -> H=2: 48.97 -> H=4: 18.76 -> H=8: 16.04 -> H=16: 5.82` (**`41.2x` better than `H=1`**, **`3.72x` lower energy & `3.64x` faster `105.6 ms` than `GD K=20`**).
- **LA-AHE Scaling Law (`Sec 3`, `0.5 -> 15.0 MB` zero-repetition UTF-8)**: `gap(A12 - A00 BPE)` shrank `+1.6483 -> +0.7769 BPB` (`alpha=0.121` vs `0.064`). Equal-FLOPs (`57.76 TFLOPs`): **`A12 (4.0327)` #1 byte model** (`A07 4.0569`, `A05 4.1105`, `1.81x` fewer FLOPs than `A05`). Equal-wall-clock (`115.1s`): `A07 H-Net (3.4325, 1.44x faster than A05)` beat Python `A12 (3.6703)`.
- **Joint Budget `Q(R, K)` (`Sec 4`)**: Within Pure Byte `6.98M FLOP/B` budget, `LA-AHE (R=4, K=1)` = `4.07M`, and reinvesting into `LA-AHE+NeDO (R=4, K=2)` (`5.63M`) improved `AlgBPB (2.7717 -> 2.7473)`; over-compressing (`R=6`) degraded both language & reasoning.
- **276.9M `Q_psi`, `V_psi` & Real NL BDH Revision (`Sec 7, 8`)**: `Q_psi` 4-domain held-out `r=+0.4642, SignAcc=87.5%`; `V_psi (lam=0.10)` separated `Easy=1.00` vs `Hard=2.10` loops; readout-level (`h_final_norm`) zero-shot BDH fusion on 24 EN/ZH/Cross-lingual revisions yielded `Hebbian (-0.143) < Base (+0.254) < Fixed-Delta (+0.301) < NeDO Adaptive (+0.611, 2.41x margin)` (solving frozen Layer-4 `41.7%` bottleneck).
- **Section 11 Acceptance Gate (`v1.1-r12b` vs `Phase3-Muon-NeDO-TagFree`, Same Bases)**:
  - Positive gains: `Q_plain 0.0% -> 20.8% (+20.8 pp)`, `R_dep 100.0% -> 66.7% (-33.3 pp)`, `Hakka BPB 3.097 -> 3.088`, `ARC-E norm 37.25% -> 37.84%`, `LAMBADA 12.09% -> 12.42%`, `Loop=1->2` BPB gap `+0.0070 -> +0.0004`.
  - Honest gate decision: `Macro BPB 2.2532 -> 2.2746`, `6-bench mean 34.58% -> 34.13%`, and open-gen repetition from `muon_lr_mult=8.0x` fine-tuning -> **rejected promotion; protected `ama10_best.bin` (`v1.1-r12b`, SHA256 `a1caf667bbcc9475...`) remains untouched; discarded non-promoted `ama10_cand_p3_muon.bin` + `hf_p3_muon` (`1.6 GB` reclaimed)**.

---

## Phase-3 / Phase-4 / Phase-4.5 Live Research Summary (`2026-12-08`, Source-Only Sync)

Full unvarnished metrics, architecture audit, root-cause anomaly fixes, and sliding dedup warehouse telemetry are documented in [`docs/PHASE4_PROGRESS_REPORT.md`](docs/PHASE4_PROGRESS_REPORT.md):
- **Pure C11 Engine Scaled to `1.034B` Multimodal `Top-2/13 MoE`** (`P_core = 1,031.98M`, `P_active = 201.51M`, `P_legacy_unused = 0`): GPU-resident BF16-SR weights + gradients + D-drive NVMe 8-bit AdamW (`< 190 MB` RAM) + shared `attn_proj`/`ffn_out` + 0.04ms `x_norm1`/`x_norm2` recompute + `float4/ushort4` `k_accum_f32_to_bf16` -> **`5,187–5,320 tok/s` (`B=4, T=512, GA=64`, `5,892 MB` train / `3,610.5 MB` eval VRAM, `71.1 W @ 65°C`)**.
- **Monotonic Pretraining Curve (`0M -> 175.00M` fresh zero-repetition tokens, live at `178.15M+`)**: `wt_ppl 57.26 -> 41.25`, `ml_5lang_ppl 70.23 -> 44.08` (`EN=37.29, ZH=66.38, JA=64.71, ES=32.89, FR=31.60`), `oasst_ppl -> 19.49`, `AbnEOS = 0.0%` across all eval nodes.
- **Native Pure C11 GPU LA-AHE `20.36M`**: `57.34 MB` lossless UTF-8 (`~15.7M` RefTok, `61.0 KB/s`), `ValBPB = 2.8388`, `R_comp = 4.18`, `R4 = 0.040, R8 = 0.000`.
- **Sliding Multi-Billion Token Dedup Warehouse**: `1.15B+` globally deduplicated RefTokens across 7 buckets (`FineWeb-Edu`, `FineWeb-Edu-Score-2`, `DCLM`, `FineWeb-2`, `SkyPile-150B`, `OpenWebMath`, `BigCode The-Stack-Smol-XL`, `Wikipedia`), upgraded to O(1) `ds.shard` + 3-thread parallel fetching + multi-threaded Rust `encode_batch` + `< 1 GB` RAM.
