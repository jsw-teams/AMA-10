"""Data-driven AMA-10 training from an explicit train/validation JSONL corpus.

This entrypoint never substitutes built-in examples or downloads datasets. It is
intended for local, provenance-tracked corpora and refuses to silently truncate
examples or use evaluation rows for tokenizer training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, Iterator, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.config import load_ama10_config
from src.data.document_ingest import markdown_text_to_samples
from src.data.multilingual_tokenizer import MultilingualTokenizer
from src.data.offline_packing import MultimodalSample, OfflineParallelPacker
from src.data.training_corpus import (
    CorpusScan,
    TrainingRecord,
    iter_training_jsonl,
    records_to_samples,
    reject_external_training_document_overlap,
    scan_training_jsonl,
)
from src.eval.edge_profiler import EdgeHardwareProfiler
from src.modeling.ama10 import AMA10Model
from src.train.trainer import AMA10Trainer


def _sample_tokenizer_corpus(
    dataset_path: Path,
    cfg_languages: List[str],
    sample_cap_per_language: int,
    seed: int,
) -> Dict[str, List[str]]:
    """Reservoir-sample only training rows for tokenizer BPE learning."""
    rng = random.Random(seed)
    samples: Dict[str, List[str]] = {lang: [] for lang in cfg_languages}
    seen: Dict[str, int] = {lang: 0 for lang in cfg_languages}
    for record in iter_training_jsonl(dataset_path, "train", cfg_languages):
        lang = record.language
        seen[lang] += 1
        text = (
            (record.text or "")
            if record.objective == "pretrain"
            else f"{record.prompt}\n{record.response}"
        )
        bucket = samples[lang]
        if len(bucket) < sample_cap_per_language:
            bucket.append(text)
        else:
            pick = rng.randrange(seen[lang])
            if pick < sample_cap_per_language:
                bucket[pick] = text
    return {lang: rows for lang, rows in samples.items() if rows}


def _packed_batch_iterator(
    dataset_path: Path,
    split: str,
    tokenizer: MultilingualTokenizer,
    languages: List[str],
    seq_len: int,
    micro_batch_size: int,
    records_per_pack: int,
    seed: int,
    extra_train_samples: List[MultimodalSample] | None = None,
) -> Iterator[Dict[str, torch.Tensor]]:
    packer = OfflineParallelPacker(tokenizer, seq_len=seq_len, num_workers=1)
    buffer: List[TrainingRecord] = []
    rng = random.Random(seed)

    def emit(records: List[TrainingRecord], include_extra: bool = False):
        samples = records_to_samples(records, tokenizer, seq_len)
        if include_extra and extra_train_samples:
            samples.extend(extra_train_samples)
        packed = packer.pack(samples)
        rng.shuffle(packed)
        for start in range(0, len(packed), micro_batch_size):
            yield OfflineParallelPacker.collate_packed(packed[start : start + micro_batch_size])

    first_buffer = True
    for record in iter_training_jsonl(dataset_path, split, languages):
        buffer.append(record)
        if len(buffer) >= records_per_pack:
            yield from emit(buffer, include_extra=(split == "train" and first_buffer))
            first_buffer = False
            buffer = []
    if buffer:
        yield from emit(buffer, include_extra=(split == "train" and first_buffer))
    elif split == "train" and first_buffer and extra_train_samples:
        # A user may supply only agent.md alongside a structurally valid corpus;
        # train records are still required, so this is a defensive path only.
        packed = packer.pack(extra_train_samples)
        for start in range(0, len(packed), micro_batch_size):
            yield OfflineParallelPacker.collate_packed(packed[start : start + micro_batch_size])


def _evaluate_validation(
    model: AMA10Model,
    batches: Iterator[Dict[str, torch.Tensor]],
    trainer: AMA10Trainer,
) -> Dict[str, float | int]:
    was_training = model.training
    model.eval()
    weighted_nll = 0.0
    token_count = 0
    with torch.no_grad():
        for batch in batches:
            moved = trainer._to_device(batch)
            labels = moved["labels"]
            mask = moved["loss_mask"]
            valid = (labels[:, 1:] != -100) & (mask[:, 1:] > 0)
            n_tokens = int(valid.sum().item())
            if n_tokens == 0:
                continue
            with trainer._autocast():
                out = model(
                    input_ids=moved["input_ids"],
                    modality_ids=moved.get("modality_ids"),
                    doc_ids=moved.get("doc_ids"),
                    labels=labels,
                    loss_mask=mask,
                )
            if not torch.isfinite(out["lm_loss"].detach()):
                raise FloatingPointError("Validation target-token NLL is non-finite")
            weighted_nll += float(out["lm_loss"].detach().float().cpu().item()) * n_tokens
            token_count += n_tokens
    if was_training:
        model.train()
    if token_count == 0:
        raise ValueError("Validation split produced no unmasked target tokens")
    mean_nll = weighted_nll / token_count
    return {"target_token_nll": mean_nll, "target_tokens": token_count}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AMA-10 from an explicit, split text JSONL corpus.")
    parser.add_argument("--config", required=True, help="AMA-10 config; production-sized model recommended")
    parser.add_argument(
        "--dataset-jsonl",
        required=True,
        help="Local JSONL with either raw text rows or prompt/response rows and explicit splits",
    )
    parser.add_argument("--output-dir", required=True, help="New or empty directory for run artifacts")
    parser.add_argument("--agent-md", help="Optional existing UTF-8 Markdown training document")
    parser.add_argument("--agent-language", default="en")
    parser.add_argument("--tokenizer-merges", type=int, required=True)
    parser.add_argument("--tokenizer-samples-per-language", type=int, default=10000)
    parser.add_argument("--records-per-pack", type=int, default=256)
    parser.add_argument("--max-steps", type=int, help="Defaults to config.training.max_steps")
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--device", default="cuda", help="Defaults to CUDA; pass cpu explicitly for a slow run")
    args = parser.parse_args()

    dataset_path = Path(args.dataset_jsonl)
    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error(f"Output directory must be empty: {output_dir}")
    if args.records_per_pack < 1 or args.tokenizer_samples_per_language < 1:
        parser.error("records-per-pack and tokenizer-samples-per-language must be positive")
    if args.log_interval < 1:
        parser.error("log-interval must be positive")

    cfg = load_ama10_config(args.config)
    scan: CorpusScan = scan_training_jsonl(dataset_path, cfg.tokenizer.languages)
    if args.agent_md and args.agent_language not in cfg.tokenizer.languages:
        parser.error(f"agent language {args.agent_language!r} is not configured")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable; choose --device cpu explicitly for a slow run")
    if args.tokenizer_merges < 1:
        parser.error("tokenizer-merges must be positive")
    if cfg.training.seq_len < 2:
        parser.error("training.seq_len must be at least 2")

    agent_path = Path(args.agent_md) if args.agent_md else None
    agent_text = None
    agent_sha256 = None
    if args.agent_md:
        if agent_path is None or not agent_path.is_file():
            parser.error(f"agent Markdown file not found: {args.agent_md}")
        agent_bytes = agent_path.read_bytes()
        agent_sha256 = hashlib.sha256(agent_bytes).hexdigest()
        try:
            agent_text = agent_bytes.decode("utf-8").replace("\r\n", "\n").strip()
        except UnicodeDecodeError as exc:
            parser.error(f"agent Markdown file must be UTF-8: {exc}")
        if not agent_text.strip():
            parser.error("agent Markdown file is empty")
        try:
            reject_external_training_document_overlap(
                dataset_path,
                agent_text,
                cfg.tokenizer.languages,
            )
        except ValueError as exc:
            parser.error(str(exc))

    device = torch.device(args.device)
    if device.type == "cuda":
        est_counts = EdgeHardwareProfiler(cfg)._estimate_param_counts(None)
        # FP32 parameters, gradients and Adam moments; omits activations and runtime allocations.
        optimizer_floor_gb = est_counts["gpu_resident"] * 16 / (1024**3)
        free_gb, _ = torch.cuda.mem_get_info(device)
        free_gb /= 1024**3
        if optimizer_floor_gb > free_gb:
            parser.error(
                f"Config-derived optimizer memory floor is {optimizer_floor_gb:.1f} GiB, "
                f"but only {free_gb:.1f} GiB is free; no tokenizer or model was initialized. "
                "This estimate excludes activations and is not a fit guarantee."
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    corpora = _sample_tokenizer_corpus(
        dataset_path,
        cfg.tokenizer.languages,
        args.tokenizer_samples_per_language,
        cfg.seed,
    )
    if agent_text is not None:
        corpora.setdefault(args.agent_language, []).append(agent_text)

    tokenizer = MultilingualTokenizer(
        languages=cfg.tokenizer.languages,
        vocab_size=cfg.tokenizer.vocab_size,
        audio_vocab_size=cfg.tokenizer.audio_vocab_size,
    )
    merges_trained = tokenizer.train_from_corpora(
        corpora,
        num_merges=args.tokenizer_merges,
    )
    tokenizer.save(output_dir / "tokenizer.json")

    seq_len = cfg.training.seq_len
    agent_samples = (
        markdown_text_to_samples(
            content=agent_text,
            source_name=agent_path.name,
            tokenizer=tokenizer,
            seq_len=seq_len,
            language=args.agent_language,
        )
        if agent_text is not None and agent_path is not None
        else []
    )
    train_batches = _packed_batch_iterator(
        dataset_path,
        "train",
        tokenizer,
        cfg.tokenizer.languages,
        seq_len,
        cfg.training.micro_batch_size,
        args.records_per_pack,
        cfg.seed,
        extra_train_samples=agent_samples,
    )
    validation_batches = _packed_batch_iterator(
        dataset_path,
        "validation",
        tokenizer,
        cfg.tokenizer.languages,
        seq_len,
        cfg.training.micro_batch_size,
        args.records_per_pack,
        cfg.seed,
    )

    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
    model = AMA10Model(cfg, auto_init=True).to(device)
    trainer = AMA10Trainer(model, cfg, device=device)
    steps = args.max_steps if args.max_steps is not None else cfg.training.max_steps
    if steps < 1:
        parser.error("max-steps must be positive")
    cfg.training.max_steps = steps
    trainer.scheduler.max_steps = max(1, steps)

    initial_validation = _evaluate_validation(model, validation_batches, trainer)
    grad_accum = max(1, cfg.training.grad_accum_steps)
    train_iterator = train_batches
    optimizer_started = time.perf_counter()
    for update_idx in range(steps):
        recent = None
        for _ in range(grad_accum):
            try:
                batch = next(train_iterator)
            except StopIteration:
                train_iterator = iter(
                    _packed_batch_iterator(
                        dataset_path,
                        "train",
                        tokenizer,
                        cfg.tokenizer.languages,
                        seq_len,
                        cfg.training.micro_batch_size,
                        args.records_per_pack,
                        cfg.seed + update_idx + 1,
                        extra_train_samples=agent_samples,
                    )
                )
                try:
                    batch = next(train_iterator)
                except StopIteration as exc:
                    raise RuntimeError("Training split produced no usable batches") from exc
            recent = trainer.train_micro_step(batch)
        if recent is None or not recent.optimizer_updated:
            raise RuntimeError("Configured training batch did not produce an optimizer update")
        if trainer.global_step % args.log_interval == 0 or trainer.global_step == 1:
            print(json.dumps({
                "step": trainer.global_step,
                "micro_step": trainer.micro_step,
                "loss": recent.loss,
                "lr_multiplier": recent.lr_mult,
                "grad_norm": recent.grad_norm,
            }, ensure_ascii=False), flush=True)

    final_validation = _evaluate_validation(
        model,
        _packed_batch_iterator(
            dataset_path,
            "validation",
            tokenizer,
            cfg.tokenizer.languages,
            seq_len,
            cfg.training.micro_batch_size,
            args.records_per_pack,
            cfg.seed,
        ),
        trainer,
    )
    final_dataset_sha256 = _sha256(dataset_path)
    if final_dataset_sha256 != scan.sha256:
        raise RuntimeError("Training corpus changed during the run; refusing to write a provenance report")
    trainer.save_checkpoint(output_dir / "checkpoint.pt")
    elapsed_s = time.perf_counter() - optimizer_started
    report = {
        "run_type": f"external_jsonl_text_{scan.objective}_from_scratch",
        "dataset_path": str(dataset_path.resolve()),
        "dataset_sha256": scan.sha256,
        "dataset_counts": scan.counts,
        "objective": scan.objective,
        "agent_md_path": str(agent_path.resolve()) if agent_path else None,
        "agent_md_sha256": agent_sha256,
        "agent_md_training_chunks": len(agent_samples),
        "tokenizer_merges_trained": merges_trained,
        "tokenizer_sampling_cap_per_language": args.tokenizer_samples_per_language,
        "model_config_path": str(Path(args.config).resolve()),
        "parameters": model.count_parameters(),
        "device": str(device),
        "training_steps": trainer.global_step,
        "micro_steps": trainer.micro_step,
        "gradient_accumulation_steps": grad_accum,
        "initial_validation": initial_validation,
        "final_validation": final_validation,
        "elapsed_training_seconds": elapsed_s,
        "checkpoint_path": str((output_dir / "checkpoint.pt").resolve()),
        "tokenizer_path": str((output_dir / "tokenizer.json").resolve()),
        "validation_provenance": "Explicit validation rows; exact normalized content and SFT prompt overlap across splits are rejected. Semantic independence is not established by this check.",
        "claims": "Validation target-token NLL only; no capability or production-readiness claim.",
    }
    (output_dir / "training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
