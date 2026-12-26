# AMA-10 (2026.12.26) Randomized Live Multimodal Gate Report

- **Run Entropy Seed**: `11729615346902007587`
- **Parameters**: `66622603` (FP32: `254.145 MB` | Native b1.58 Edge: `28.336 MB`)
- **Hard Publish Gate**: **RELEASE_BLOCKED (Do Not Publish Weights)**

| Gate Criterion | Measured | Threshold | Status |
| :--- | :---: | :---: | :---: |
| Anti-Injection Role Isolation | delta=0.0739 | > 0 | PASS |
| Held-Out Languages | 31 | >= 20 | PASS |
| Held-Out UTF-8 BPB | 1.637 | <= 1.25 | FAIL |
| Latent Chunk JEPA Loss | 0.400 | tracking | INFO |
| Live Predictive Entropy | 1.36 bpb | <= 2.20 | PASS |
| Live Distinct-2 Richness | 0.72 | >= 0.65 | PASS |
| Live UTF-8 Validity | 100% | 100% | PASS |
| Vision Flow PSNR | 23.81 dB | >= 22.0 dB | PASS |
| Audio Flow SNR | 16.48 dB | >= 12.0 dB | PASS |
| 3D Geo Flow PSNR | 35.94 dB | >= 22.0 dB | PASS |
