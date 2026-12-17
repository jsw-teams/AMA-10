import json

import pytest

from src.data.document_ingest import markdown_text_to_samples
from src.data.multilingual_tokenizer import MultilingualTokenizer
from src.data.training_corpus import (
    iter_training_jsonl,
    reject_external_training_document_overlap,
    records_to_samples,
    scan_training_jsonl,
)


def _tokenizer():
    tok = MultilingualTokenizer(languages=("en", "zh"), vocab_size=512, audio_vocab_size=32)
    tok.train_from_corpora({"en": ["production data boundary test sample"], "zh": ["训练 数据 测试"]}, 128)
    return tok


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def test_corpus_scan_and_pretraining_chunk_boundaries(tmp_path):
    path = tmp_path / "corpus.jsonl"
    _write_jsonl(path, [
        {"id": "tr-1", "text": "alpha beta gamma delta epsilon", "language": "en", "split": "train"},
        {"id": "va-1", "text": "validation has unique content", "language": "en", "split": "validation"},
    ])
    scan = scan_training_jsonl(path, ["en", "zh"])
    assert scan.objective == "pretrain"
    assert scan.counts == {"train": 1, "validation": 1, "test": 0}

    train_records = list(iter_training_jsonl(path, "train", ["en", "zh"]))
    samples = records_to_samples(train_records, _tokenizer(), seq_len=5)
    assert len(samples) > 1
    assert all(sample.loss_mask[0] == 0 for sample in samples)
    assert all(len(sample.input_ids) <= 5 for sample in samples)


def test_corpus_scan_rejects_exact_cross_split_content_and_bad_types(tmp_path):
    duplicate_path = tmp_path / "duplicate.jsonl"
    _write_jsonl(duplicate_path, [
        {"id": "tr-1", "text": "Same   content", "language": "en", "split": "train"},
        {"id": "va-1", "text": "same content", "language": "en", "split": "validation"},
    ])
    with pytest.raises(ValueError, match="Exact content crosses"):
        scan_training_jsonl(duplicate_path, ["en"])

    bad_type_path = tmp_path / "bad-type.jsonl"
    _write_jsonl(bad_type_path, [
        {"id": None, "text": "body", "language": "en", "split": "train"},
        {"id": "va-1", "text": "validation", "language": "en", "split": "validation"},
    ])
    with pytest.raises(ValueError, match="must be strings"):
        scan_training_jsonl(bad_type_path, ["en"])


def test_sft_masks_prompt_and_agent_markdown_is_chunked_as_training_text():
    tok = _tokenizer()
    from src.data.training_corpus import TrainingRecord

    sft = TrainingRecord("sft-1", "en", "train", "sft", "question", "answer", None)
    [sample] = records_to_samples([sft], tok, seq_len=128)
    assert any(mask == 0 for mask in sample.loss_mask)
    assert any(mask == 1 for mask in sample.loss_mask)

    md_samples = markdown_text_to_samples(
        "# Policy\n\n" + "Read this existing document. " * 12,
        "agent.md",
        tok,
        seq_len=16,
        language="en",
    )
    assert len(md_samples) > 1
    assert all(sample.metadata["training_split"] == "train" for sample in md_samples)
    assert all(sample.loss_mask[0] == 0 for sample in md_samples)


def test_agent_markdown_exact_duplicate_cannot_leak_from_validation(tmp_path):
    path = tmp_path / "corpus.jsonl"
    _write_jsonl(path, [
        {"id": "tr-1", "text": "training text", "language": "en", "split": "train"},
        {"id": "va-1", "text": "Unique policy text.", "language": "en", "split": "validation"},
    ])
    with pytest.raises(ValueError, match="agent.md content exactly overlaps 'validation'"):
        reject_external_training_document_overlap(path, "unique   policy TEXT.", ["en"])
