# Multimodal training data shortlist

**Catalog re-screened against official source pages on 2026-12-02.** The list is for your review, not an acquisition approval. I did not download, mirror, or convert any dataset, and I have not evaluated whether its terms authorize this project. The dataset descriptions below are source-reported; they are not independent quality audits.

## Current shortlist

| Priority | Dataset and current release | Modality / task | Why it fits and what to watch | AMA-10 ingestion |
| --- | --- | --- | --- | --- |
| 1 | [NVIDIA Nemotron Image Training v3](https://huggingface.co/datasets/nvidia/Nemotron-Image-Training-v3), created 2026-04-28 | Images + conversation JSONL; 76 subsets, about 6.9M samples / 39.56B answer tokens; image QA, OCR, charts, diagrams and other VLM tasks | Best current broad image-instruction candidate in this review. The card says the source mix includes human and synthetic data, while labels are synthetic; preserve subset/source IDs and treat generated answers as training labels, not evaluation ground truth. Media are referenced by paths/URLs, so annotations alone are not the paired images. | **Not supported.** Needs a media resolver, image preprocessing, conversation parser, and image-conditioned loss path. |
| 2 | [DanQing100M](https://github.com/deepglint/DanQing), released 2026-01-13/15 | Chinese image-text pretraining; 100M pairs, image-caption alignment; source images largely from 2024–2025 web data | Strong Chinese-centered image-text candidate and newer than older caption sets. The Hugging Face release contains image URLs and captions; the full image collection is about 12 TB and hosted separately. The `recaption` field is generated—keep it distinct from original captions and do not present it as human ground truth. | **Not supported.** Needs image retrieval by user-approved paths, failed-fetch accounting, image checksums, and image-text training. |
| 3 | [NVIDIA Nemotron VLM Dataset v2](https://huggingface.co/datasets/nvidia/Nemotron-VLM-Dataset-v2), released 2025-10 | Images + video QA; 8M additional samples, including image reasoning, OCR and video QA | Useful instruction-tuning mixture when video QA is required alongside images. The source describes machine-generated reasoning/annotation and multilingual OCR; record the exact subsets and keep synthetic rationales out of locked evaluation. This is not the newest image-only release; v3 above is newer for image tasks. | **Not supported.** Needs video frame/audio extraction, timestamps, media references, and multimodal conversation targets. |
| 4 | [NVIDIA PhysicalAI Human-1M 100K subset](https://huggingface.co/datasets/nvidia/PhysicalAI-Human-1M-100K), 100K-hour released subset | Real egocentric video + dense language, time-aligned actions, head/hand pose | High-quality real-world work/manipulation demonstrations. The source describes human review plus quantitative quality gates. It is focused on physical work and hand-object interaction, so use it for that capability slice, not as a general video distribution. | **Not supported.** Requires synchronized video/pose loading and action-aligned objectives. |
| 5 | [HumanNet Ego](https://github.com/DAGroup-PKU/HumanNet), released 2026-11-11 | Egocentric video + language and motion annotations; about 200K hours | A very recent, large real-world human-activity source. It is embodied-learning focused; sample by task, viewpoint, scene and source, and avoid letting its scale dominate general video training. | **Not supported.** Requires video and motion loaders plus temporal evaluation. |
| 6 | [NVIDIA Granary-v2](https://huggingface.co/datasets/nvidia/Granary-v2), cleaned release updated November 2026 | Real speech audio + generated transcript, translation, ITN, caption, code-switching and speech-QA targets; 48 languages | Most current multilingual speech option found in this pass. The updated card reports 419,974 source-speech hours and 154,961 hours passing its stricter `high_quality` gate. Crucial version detail: the first upload included 43,088 hours that should have been removed; use the cleaned current revision, never revision `81402b75`. The Hub contains manifests, not audio; labels are pipeline-generated and should not replace human-verified evaluation transcripts. | **Not supported.** Needs source-audio assembly, manifest/audio joins, decoding, resampling, feature extraction, and speech targets. |
| 7 | [Meta PLM-Video-Human](https://ai.meta.com/datasets/plm-data/) | Human-annotated/verified fine-grained video QA, region captioning and temporal localization | Useful quality-focused video instruction/evaluation source for detailed actions and temporal grounding. Keep its human-annotated split separate from PLM synthetic data. It is a specialized supplement rather than a general video pretraining corpus. | **Not supported.** Needs frame/region/timestamp inputs and task-specific scoring. |

## Latest but not yet selectable

[HowToNarrate](https://aclanthology.org/2026.acl-long.1815/) is a recent synchronized video-narration dataset reported as 156.2 hours with time-aligned human-authored narration. Its official repository still says that it is preparing the data files for public access, so I have not counted it as an available training source. Re-check the official release before adding it to a future approved list.

## Practical capability cases (re-screened 2026-12-02)

These candidates cover concrete outcomes beyond static image/video question answering. They are different data types: some provide training examples, while others provide executable environments and trustworthy evaluation signals. They are all **not supported** by the current text-only AMA-10 runner.

| Capability | Candidate and current release | Real task evidence | Training/evaluation role and anti-cheating checks |
| --- | --- | --- | --- |
| Coding: fix real repository bugs | [SWE-Gym](https://github.com/SWE-Gym/SWE-Gym), ICML 2025; 2.4K tasks across 11 Python repositories | Real software engineering issues, repository snapshots, runnable environments, tests, and agent/environment interaction trajectories. | Strongest practical coding training candidate found in this pass: use reviewed issue-to-patch trajectories and test feedback. **Patch the upstream git shortcut before use**; SWE-Gym explicitly warns that it can enable reward hacking. Keep SWE-bench Verified or another task-disjoint executable suite locked for evaluation; never train on that evaluation split. |
| Draw/generate images from prompts | [DanQing100M](https://github.com/deepglint/DanQing), released 2026-01 | 100M Chinese image-text pairs; supports learning prompt-to-image alignment when actual images are paired with captions. | Base image-generation data candidate, not a finished art-quality test or multi-turn image-editing trajectory set. Preserve original caption versus generated `recaption`; measure generated images on held-out prompts with blind human review. The 12 TB full image collection and URL-based release need media-join and integrity checks. |
| Improve image-generation quality | [HPD v3 / HPSv3](https://github.com/MizzenAI/HPSv3), ICCV 2025 | 1.08M prompt-image pairs and 1.17M annotated pairwise preferences spanning generated images and real photographs. | Use for human-preference/reward alignment or reward-model training, **not as a substitute for base prompt-image generation data**. Keep its test split out of training and avoid prompt/image overlap with the final held-out evaluation. |
| Operate a desktop through screenshots and actions | [OSWorld 2.1](https://github.com/xlang-ai/OSWorld-V2/releases), active release `osworld-v2.1` (2026-09-16) | 108 long-horizon desktop tasks with versioned task files, assets, mock websites and executable environment evaluation. The release lineage explicitly fixed reward-hacking issues in 14 tasks and improved fairness/robustness in 31. | Best current desktop-operation evaluation environment in this pass; it can also produce auditable trajectories when agents interact with the environment, but it is not a ready-made corpus of expert demonstrations. Pin matching task/assets/runtime versions. Release 2.1 notes a Task029 startup timeout; validate or exclude it and record that choice. Score final machine state, not the agent's claim that it succeeded. |
| Operate real objects with a robot | [AGIBOT WORLD 2026](https://huggingface.co/datasets/agibot-world/AgiBotWorld2026), current dataset page updated 2026-10; latest publisher release is Theme 4, Physical Reasoning (2026-10-22) | Real robot image/video, state/action episodes and task annotations. Theme 4 includes state-dependent tasks such as restocking a minibar and searching drawers; it pairs high-level QA with low-level action trajectories. Theme 3 adds 11,430 real-world trajectories, including successful and failed policy rollouts plus human corrections. | Strong real-operation candidate for embodied/action models. The failure and intervention records help train error recognition and recovery, not just imitate successful paths. Keep episodes and task variants disjoint across train/evaluation; verify physical outcomes against episode annotations/environment state instead of accepting generated explanations as proof. The source reports 736,502 rows and 17.5 TB for the current full dataset page; those figures are publisher-reported, not an independent audit. |

### Acceptance examples for these capabilities

- **Coding:** apply the patch in a clean, pinned repository image; run hidden tests; reject attempts to alter/bypass the evaluator or manipulate task state outside the allowed workspace. Record test pass/fail and the exact environment hash.
- **Image generation:** use prompt-disjoint evaluation; score instruction fidelity, composition, detail and text rendering with blind raters plus deterministic checks where available. Do not use training captions or generated recaptions as the answer key.
- **Desktop operation:** start from a fresh environment snapshot and verify the resulting application/file state with independent checkers. Preserve screenshots, action logs, tool errors and final-state evidence; detect attempts to alter checkers, exploit stale state, or claim completion without making the requested change.
- **Physical operation:** evaluate on held-out episodes/tasks with synchronized video, robot state and action channels. Include recovery from disturbances and human handoff, and measure task completion from observed state rather than model narration.

These are proposed acceptance cases, not evidence that AMA-10 currently passes them. The existing verifier-hardening work in this repository prevents candidate-supplied expected answers and test results from serving as their own ground truth, but it does not replace independent task environments or held-out evaluation.

## Text-only companion data

For the language backbone, [FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) remains a raw multilingual pretraining candidate and [Aya Collection](https://huggingface.co/datasets/CohereLabs/aya_collection) remains an instruction-SFT candidate. They are text sources; they do not satisfy image, video, or audio training requirements. The existing `scripts/train_ama10.py` can ingest reviewed text exports in its documented JSONL formats.

## Recommended review sequence

1. Review each source and subset yourself; mark the exact version, sub-configs, language/task scope, and whether you authorize its use. No source is approved by appearing on this list.
2. Start with a **small but genuine shard** from each selected modality, preserving media, source IDs, and all annotation provenance. Confirm that the sample is actually decodable before planning scale.
3. Build split boundaries by source document, speaker, video, or collection episode before generating any chunks or instruction variants. Keep a separate, locked real-media test set.
4. Audit sample quality and distribution per language/task: missing media, corrupt files, transcript/answer quality, duplicate media, generated versus human labels, duration/resolution, and source concentration. Report excluded counts; do not silently drop or synthesize replacements.
5. Run exact and near-duplicate checks across modalities and splits. Current text runner checks exact normalized text/SFT prompt overlaps and exact `agent.md` matches only; it does not check media hashes, near duplicates, partial overlap, or semantic contamination.
6. Do not flatten media into textual placeholders. The current executable training runner is text-only; none of the multimodal candidates above can currently be used for genuine multimodal training in this repository.

## Currently supported text input formats

Raw causal pretraining JSONL:

```json
{"id":"source-row-001","text":"...","language":"zh","split":"train"}
{"id":"source-row-002","text":"...","language":"zh","split":"validation"}
```

Supervised instruction JSONL:

```json
{"id":"source-row-001","prompt":"...","response":"...","language":"zh","split":"train"}
{"id":"source-row-002","prompt":"...","response":"...","language":"zh","split":"validation"}
```

Use one objective format per file. An existing `agent.md` may be passed separately as text training data; its agreed instruction wrapper has not been implemented yet.
