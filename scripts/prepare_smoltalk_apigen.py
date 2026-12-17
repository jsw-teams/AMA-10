#!/usr/bin/env python3
"""Convert the pinned SmolTalk APIGen parquet shard to typed-SFT records.

The conversion retains each row's user request and function schema, normalizes
single calls to the AMU tool envelope, and represents parallel calls as one
`batch` request whose arguments are the original JSON call array. It does not
execute calls or create tool results that are absent from the source data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path


PROTOCOL = """Select zero or more available functions for the request. Keep the function name and JSON arguments faithful to the request. If no function is needed, answer normally. For one function, output exactly one JSON object with this shape: {\"ama10_tool\":{\"name\":\"FUNCTION_NAME\",\"arguments\":\"JSON_ARGUMENTS\"}}; `arguments` is a string containing compact JSON. For multiple independent function calls, use `name` equal to `batch` and set `arguments` to a JSON array of objects with `name` and `arguments` fields. Emit no other text when requesting a function."""

STRUCTURAL_LINE = {
    "system": re.compile(r"(?m)^<\|user\|>\s*$"),
    "user": re.compile(r"(?m)^<\|assistant\|>\s*$"),
}
END_MARKER = "<|end|>"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tool_schema(system_text: str) -> str:
    start = system_text.find("<tools>")
    end = system_text.find("</tools>", start + 7) if start >= 0 else -1
    if start < 0 or end < 0:
        raise ValueError("system message has no complete <tools> schema block")
    return system_text[start : end + len("</tools>")]


def normalize_assistant(text: str) -> tuple[str, str]:
    stripped = text.strip()
    open_tag, close_tag = "<tool_call>", "</tool_call>"
    if not (stripped.startswith(open_tag) and stripped.endswith(close_tag)):
        return text, "plain"
    raw = stripped[len(open_tag) : -len(close_tag)].strip()
    calls = json.loads(raw)
    if not isinstance(calls, list):
        raise ValueError("tool_call payload must be a JSON array")
    if not calls:
        raise ValueError("empty tool_call array has no executable target")
    normalized = []
    for call in calls:
        if not isinstance(call, dict):
            raise ValueError("tool call entry must be an object")
        name, arguments = call.get("name"), call.get("arguments")
        if not isinstance(name, str) or not name:
            raise ValueError("tool call requires a nonempty name")
        # APIGen uses an omitted arguments field for parameterless functions.
        arguments = call.get("arguments", {})
        json.dumps(arguments, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        normalized.append({"name": name, "arguments": arguments})
    if len(normalized) == 1:
        name = normalized[0]["name"]
        arguments = json.dumps(
            normalized[0]["arguments"], ensure_ascii=False, separators=(",", ":"), allow_nan=False
        )
        kind = "single_call"
    else:
        name = "batch"
        arguments = json.dumps(normalized, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        kind = "multi_call"
    body = json.dumps(
        {"ama10_tool": {"name": name, "arguments": arguments}},
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return body, kind


def record_bytes(messages: list[dict]) -> tuple[bytes, str]:
    if not isinstance(messages, list):
        raise ValueError("messages must be a list")
    by_role: dict[str, str] = {}
    for item in messages:
        if not isinstance(item, dict):
            raise ValueError("message must be an object")
        role, content = item.get("role"), item.get("content")
        if role in ("system", "user", "assistant") and isinstance(content, str):
            if role in by_role:
                raise ValueError(f"duplicate {role} message")
            by_role[role] = content
    if set(by_role) != {"system", "user", "assistant"}:
        raise ValueError("row must contain one system, one user, and one assistant message")
    schema = tool_schema(by_role["system"])
    system = PROTOCOL + "\n" + schema
    assistant, kind = normalize_assistant(by_role["assistant"])
    # NUL is meaningful in a small number of code/data prompts but cannot be
    # stored as a delimiter inside this NUL-delimited record format.
    system = system.replace("\x00", "\\u0000")
    user = by_role["user"].replace("\x00", "\\u0000")
    assistant = assistant.replace("\x00", "\\u0000")
    for role, content in (("system", system), ("user", by_role["user"])):
        if STRUCTURAL_LINE[role].search(content):
            raise ValueError(f"{role} content collides with the typed role boundary")
    if END_MARKER in assistant:
        raise ValueError("assistant target collides with the typed end marker")
    record = (
        "<|system|>\n" + system + "\n" +
        "<|user|>\n" + user + "\n" +
        "<|assistant|>\n" + assistant + END_MARKER
    )
    return record.encode("utf-8", errors="strict"), kind


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="runs/multimodal_prod/smoltalk_apigen_train.parquet")
    parser.add_argument("--source-manifest", default="runs/multimodal_prod/smoltalk_apigen_train.parquet.source.json")
    parser.add_argument("--output", default="runs/multimodal_prod/smoltalk_apigen_train_records.bin")
    parser.add_argument("--manifest", default="runs/multimodal_prod/smoltalk_apigen_train_records.source.json")
    args = parser.parse_args()

    source = Path(args.input)
    source_manifest = Path(args.source_manifest)
    output = Path(args.output)
    manifest_out = Path(args.manifest)
    stage = Path(str(output) + ".tmp")
    stage_manifest = Path(str(manifest_out) + ".tmp")
    for path in (source, source_manifest):
        if not path.is_file():
            parser.error(f"required input is missing: {path}")
    for path in (output, manifest_out, stage, stage_manifest):
        if path.exists():
            parser.error(f"refusing to overwrite existing path: {path}")

    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:
        parser.error(f"pyarrow is required to read the parquet shard: {exc}")

    source_info = json.loads(source_manifest.read_text(encoding="utf-8-sig"))
    actual_sha = sha256_file(source)
    if source_info.get("sha256") != actual_sha:
        parser.error("source parquet SHA-256 does not match its pinned source manifest")

    counts = {"rows": 0, "single_call": 0, "multi_call": 0, "plain": 0, "rejected": 0}
    reject_reasons: dict[str, int] = {}
    out_hash = hashlib.sha256()
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with stage.open("xb") as dst:
            parquet_file = parquet.ParquetFile(source)
            for batch in parquet_file.iter_batches(columns=["messages"], batch_size=256):
                for row in batch.column(0).to_pylist():
                    counts["rows"] += 1
                    try:
                        record, kind = record_bytes(row)
                    except (ValueError, TypeError, json.JSONDecodeError, UnicodeError) as exc:
                        counts["rejected"] += 1
                        reason = str(exc)
                        reject_reasons[reason] = reject_reasons.get(reason, 0) + 1
                        continue
                    dst.write(record)
                    dst.write(b"\0")
                    out_hash.update(record)
                    out_hash.update(b"\0")
                    counts[kind] += 1
        metadata = {
            "dataset": source_info.get("dataset"),
            "config": source_info.get("config"),
            "split": source_info.get("split"),
            "revision": source_info.get("revision"),
            "source_file": source_info.get("file"),
            "source_sha256": actual_sha,
            "output_sha256": out_hash.hexdigest(),
            "output_bytes": stage.stat().st_size,
            "counts": counts,
            "reject_reasons": reject_reasons,
            "serialization": "NUL-delimited UTF-8 typed SFT records; assistant calls use ama10_tool JSON envelope",
        }
        with stage_manifest.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(stage, output)
        os.replace(stage_manifest, manifest_out)
    except Exception:
        for path in (stage, stage_manifest):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        raise

    print(json.dumps(metadata, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
