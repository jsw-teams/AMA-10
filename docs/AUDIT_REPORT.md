# AMA-10 (2026.12.11) Randomized Live Multimodal Gate Report

- **Run Entropy Seed**: `17004957473707182414`
- **Parameters**: `21211608` (FP32: `80.916 MB` | Native b1.58 Edge: `21.852 MB`)
- **Hard Publish Gate**: **RELEASE_BLOCKED (Do Not Publish Weights)**

| Gate Criterion | Measured | Threshold | Status |
| :--- | :---: | :---: | :---: |
| Anti-Injection Role Isolation | delta=0.5162 | > 0 | PASS |
| Held-Out Languages | 20 | >= 20 | PASS |
| Held-Out UTF-8 BPB | 2.623 | <= 1.25 | FAIL |
| Latent Chunk JEPA Loss | 0.385 | tracking | INFO |
| Live Predictive Entropy | 2.46 bpb | <= 2.20 | FAIL |
| Live Distinct-2 Richness | 0.74 | >= 0.65 | PASS |
| Live UTF-8 Validity | 100% | 100% | PASS |
| Vision Flow PSNR | 16.43 dB | >= 22.0 dB | FAIL |
| Audio Flow SNR | 5.00 dB | >= 12.0 dB | FAIL |
