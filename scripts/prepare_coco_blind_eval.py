"""Build a separate, split-bound COCO caption development and final-test pack.

No training command reads C2EV.  The source Flickr8k 400-record block is kept
unchanged and labeled historical_diagnostic_only because old MMB2 logs show it
was reviewed repeatedly.  Dataset access happens only in ``main`` after the
caller provides an exact immutable Hub commit SHA; ``--self-test`` is offline.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import io
import json
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from urllib.parse import quote, urlsplit

from PIL import Image


DATASET_ALIAS = "lmms-lab/COCO-Caption"
DATASET_ID = "lmms-lab-encoder/COCO-Caption"
DATASET_SPLIT = "val"
AUTHORIZED_DATASET_REVISION = "c3213b54e173ae86517d481de17f31439d6f8c72"
OUT_PATH = Path("runs/multimodal_prod/coco_blind_v3.c2ev")
V224_PATH = Path("runs/multimodal_prod/vision_flickr224.bin")
RUNS_DIR = Path("runs")
HF_CACHE_ROOT = Path("runs/p4_warehouse/hf_cache")
VAL_SHARD_CACHE_NAME = "coco-caption-val"
MAX_RUNS_BYTES = 100_000_000_000
HF_CACHE_METADATA_RESERVE_BYTES = 256 * 1024 * 1024
SHARD_DOWNLOAD_RETRIES = 8
SHARD_CONNECT_TIMEOUT_SECONDS = 30
SHARD_RETRY_WINDOW_SECONDS = 7200
LOCAL_PARQUET_BATCH_ROWS = 128
SMOKE_PREFLIGHT_ROWS = 8
DEV_COUNT = 2000
FINAL_TEST_COUNT = 2000
IMAGE_H = 224
IMAGE_W = 224
PIXEL_BYTES = IMAGE_H * IMAGE_W * 3
MAX_REF_COUNT = 64
REF_COUNT = MAX_REF_COUNT
REF_BYTES = 512
SOURCE_QUESTION_MAX_BYTES = 256
HEADER = struct.Struct("<4s9I")
HEADER_BYTES = HEADER.size
RECORD_PREFIX_BYTES = 8 + 4
MAX_RECORD_BYTES = RECORD_PREFIX_BYTES + PIXEL_BYTES + REF_COUNT * REF_BYTES
MAGIC = b"C2EV"
SCHEMA_VERSION = 3
TRAIN_PHASH_MAX_DISTANCE = 4
FOOTER_LIMIT = 8 * 1024 * 1024
SIDECAR_MAX_BYTES = 16 * 1024 * 1024
KNOWN_VAL_PARQUET_MANIFESTS = {
    AUTHORIZED_DATASET_REVISION: {
        "file_count": 13,
        "total_bytes": 6_633_414_736,
        "paths": tuple(
            f"data/val-{index:05d}-of-00013.parquet" for index in range(13)
        ),
    },
}

_PHASH_BASIS = tuple(
    tuple(math.cos(math.pi * (x + 0.5) * u / 32.0) for x in range(32))
    for u in range(8)
)


@dataclass(frozen=True)
class ValParquetShard:
    path: str
    size: int
    lfs_sha256: str | None


class LFSChecksumMismatch(ValueError):
    """A complete shard payload disagrees with the pinned Hub LFS digest."""


def stable_id_key(record_id: int) -> bytes:
    if not isinstance(record_id, int) or record_id < 0:
        raise ValueError("COCO stable id must be a nonnegative integer")
    return hashlib.sha256(str(record_id).encode("ascii")).digest()


def _pack_ref(text: object) -> bytes:
    if not isinstance(text, str):
        raise ValueError("reference caption is not a string")
    if "\x00" in text:
        raise ValueError("reference caption contains embedded NUL")
    raw = text.strip().encode("utf-8", errors="strict")
    if not raw or len(raw) >= REF_BYTES:
        raise ValueError("reference caption is empty or exceeds fixed slot capacity")
    return raw + b"\x00" * (REF_BYTES - len(raw))


def _source_question_bytes(question: object) -> bytes:
    if not isinstance(question, str) or "\x00" in question or not question.strip():
        raise ValueError("COCO source question must be a nonempty UTF-8 string")
    raw = question.encode("utf-8", errors="strict")
    if len(raw) > SOURCE_QUESTION_MAX_BYTES:
        raise ValueError("COCO source question exceeds footer/runtime capacity")
    return raw


def _check_source_question_consistency(canonical: str | None,
                                       candidate: str) -> str:
    _source_question_bytes(candidate)
    if canonical is not None and candidate != canonical:
        raise ValueError("COCO source question changed within the pinned val split")
    return candidate


def _validate_footer_source_question(footer: dict) -> None:
    raw = _source_question_bytes(footer.get("source_question"))
    expected = hashlib.sha256(raw).hexdigest()
    if footer.get("source_question_sha256") != expected:
        raise ValueError("C2EV source question SHA-256 mismatch")


def _image_to_rgb224(value: object) -> bytes:
    if isinstance(value, Image.Image):
        image = value
        return image.convert("RGB").resize(
            (IMAGE_W, IMAGE_H), Image.Resampling.BICUBIC
        ).tobytes()
    if isinstance(value, dict):
        raw = value.get("bytes")
        path = value.get("path")
        if raw is not None:
            with Image.open(io.BytesIO(raw)) as image:
                return image.convert("RGB").resize(
                    (IMAGE_W, IMAGE_H), Image.Resampling.BICUBIC
                ).tobytes()
        if path:
            with Image.open(path) as image:
                return image.convert("RGB").resize(
                    (IMAGE_W, IMAGE_H), Image.Resampling.BICUBIC
                ).tobytes()
    if isinstance(value, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(value)) as image:
            return image.convert("RGB").resize(
                (IMAGE_W, IMAGE_H), Image.Resampling.BICUBIC
            ).tobytes()
    raise ValueError("COCO row has no decodable image field")


def phash64_rgb(rgb: bytes) -> int:
    """64-bit DCT median hash over 32x32 area-averaged weighted luminance."""
    if len(rgb) != PIXEL_BYTES:
        raise ValueError("pHash input must be 224x224 RGB-HWC")
    image = Image.frombytes("RGB", (IMAGE_W, IMAGE_H), rgb)
    channels = [channel.resize((32, 32), Image.Resampling.BOX) for channel in image.split()]
    channel_data = [list(channel.tobytes()) for channel in channels]
    gray = [[(77 * channel_data[0][y * 32 + x] +
              150 * channel_data[1][y * 32 + x] +
              29 * channel_data[2][y * 32 + x]) / 256.0
             for x in range(32)] for y in range(32)]
    horizontal = [[
        sum(gray[y][x] * _PHASH_BASIS[u][x] for x in range(32))
        for u in range(8)] for y in range(32)]
    coeff = [[
        sum(horizontal[y][u] * _PHASH_BASIS[v][y] for y in range(32))
        for u in range(8)] for v in range(8)]
    flat = [coeff[v][u] for v in range(8) for u in range(8)]
    ac = sorted(flat[1:])
    median = ac[31]
    result = 0
    for i in range(64):
        if flat[i] > median:
            result |= 1 << i
    return result


def _hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _phash_bands(value: int) -> tuple[int, int, int, int]:
    return tuple((value >> (16 * i)) & 0xFFFF for i in range(4))


def build_phash_band_index(hashes: list[int]) -> dict[int, set[int]]:
    """Four 16-bit bands; Hamming<=4 implies at least one band differs <=1."""
    index: dict[int, set[int]] = {}
    for item_index, value in enumerate(hashes):
        for band_index, band in enumerate(_phash_bands(value)):
            key = (band_index << 16) | band
            index.setdefault(key, set()).add(item_index)
    return index


def has_near_phash(value: int, train_hashes: list[int], index: dict[int, set[int]],
                   max_distance: int = TRAIN_PHASH_MAX_DISTANCE) -> bool:
    candidates: set[int] = set()
    for band_index, band in enumerate(_phash_bands(value)):
        base = band_index << 16
        for bit in range(16):
            candidates.update(index.get(base | (band ^ (1 << bit)), ()))
        candidates.update(index.get(base | band, ()))
    return any(_hamming64(value, train_hashes[i]) <= max_distance for i in candidates)


def _read_exact_train_signatures(v224_path: Path) -> tuple[list[bytes], list[int], str]:
    if not v224_path.is_file():
        raise FileNotFoundError(v224_path)
    with v224_path.open("rb") as f:
        header = f.read(24)
        if len(header) != 24:
            raise ValueError("V224 header is truncated")
        magic, n_train, n_test, height, width, cap_len = struct.unpack("<4s5I", header)
        if (magic, height, width, cap_len) != (b"V224", IMAGE_H, IMAGE_W, 128):
            raise ValueError("V224 training pack header does not match 224x224 RGB/128")
        if n_train != 12000 or n_test != 400:
            raise ValueError(f"expected V224 12000+400 records, found {n_train}+{n_test}")
        record_bytes = PIXEL_BYTES + cap_len
        expected_size = 24 + (n_train + n_test) * record_bytes
        if v224_path.stat().st_size != expected_size:
            raise ValueError("V224 byte size does not match its header")
        all_bytes = hashlib.sha256()
        all_bytes.update(header)
        exact: list[bytes] = []
        hashes: list[int] = []
        for _ in range(n_train):
            record = f.read(record_bytes)
            if len(record) != record_bytes:
                raise EOFError("V224 train block ended early")
            all_bytes.update(record)
            rgb = record[:PIXEL_BYTES]
            exact.append(hashlib.sha256(rgb).digest())
            hashes.append(phash64_rgb(rgb))
        # The held-out bytes are deliberately not read or interpreted here.
        return exact, hashes, all_bytes.hexdigest()


def _runs_bytes(root: Path = RUNS_DIR) -> int:
    if not root.exists():
        return 0
    total = 0
    for path in root.rglob("*"):
        if path.is_file():
            total += path.stat().st_size
    return total


def _expected_pack_bytes(dev_count: int = DEV_COUNT,
                         final_count: int = FINAL_TEST_COUNT,
                         footer_limit: int = FOOTER_LIMIT) -> int:
    # Peak includes the embedded footer and its independently staged JSON sidecar.
    return (HEADER_BYTES + (dev_count + final_count) * MAX_RECORD_BYTES +
            footer_limit + SIDECAR_MAX_BYTES)


def _record_bytes(ref_count: int) -> int:
    if not isinstance(ref_count, int) or not 1 <= ref_count <= MAX_REF_COUNT:
        raise ValueError("C2EV per-record reference count is outside the format bound")
    return RECORD_PREFIX_BYTES + PIXEL_BYTES + ref_count * REF_BYTES


def _records_bytes(records: list[tuple[int, bytes, tuple[bytes, ...]]]) -> int:
    return sum(_record_bytes(len(refs)) for _, _, refs in records)


def _configure_hf_cache() -> Path:
    """Place all Hugging Face caches under the budgeted runs/ tree."""
    runs_root = RUNS_DIR.resolve()
    cache_root = HF_CACHE_ROOT.resolve()
    if not cache_root.is_relative_to(runs_root):
        raise ValueError("Hugging Face cache root must resolve inside runs/")
    defaults = {
        "HF_HOME": cache_root,
        "HF_HUB_CACHE": cache_root / "hub",
        "HF_DATASETS_CACHE": cache_root / "datasets",
    }
    for name, default_path in defaults.items():
        configured = os.environ.get(name)
        if configured:
            effective = Path(configured).expanduser().resolve()
            if not effective.is_relative_to(cache_root):
                raise ValueError(
                    f"{name} must remain inside the budgeted Hugging Face cache root"
                )
        else:
            effective = default_path
            os.environ[name] = str(effective)
        effective.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)
    return cache_root


def _is_val_parquet_path(path: str) -> bool:
    # The pinned dataset stores splits directly under data/. Restricting the
    # entire relative path prevents nested test/val-* or train/val-* entries.
    return re.fullmatch(r"data/val-\d{5}-of-\d{5}\.parquet", path) is not None


def _field(obj, name: str):
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _lfs_sha256(lfs: object, path: str) -> str | None:
    if lfs is None:
        return None
    value = _field(lfs, "sha256") or _field(lfs, "oid")
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"Hub LFS checksum has an invalid type for {path}")
    value = value.lower()
    if value.startswith("sha256:"):
        value = value[7:]
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"Hub LFS checksum is not SHA-256 for {path}")
    return value


def _select_val_parquet_shards(siblings, revision: str) -> tuple[list[ValParquetShard], int]:
    """Select only immutable-revision val parquet entries with complete sizes."""
    shards: list[ValParquetShard] = []
    seen_paths: set[str] = set()
    for sibling in siblings:
        path = _field(sibling, "rfilename")
        if not isinstance(path, str) or not _is_val_parquet_path(path):
            continue
        normalized = PurePosixPath(path)
        if normalized.is_absolute() or "\\" in path or ".." in normalized.parts:
            raise ValueError(f"Hub returned an unsafe parquet path: {path}")
        if path in seen_paths:
            raise ValueError(f"duplicate val parquet entry in Hub metadata: {path}")
        seen_paths.add(path)
        size = _field(sibling, "size")
        lfs = _field(sibling, "lfs")
        if size is None:
            size = _field(lfs, "size")
        if not isinstance(size, int) or size < 0:
            raise ValueError(f"Hub metadata has no usable byte size for {path}")
        shards.append(ValParquetShard(path, size, _lfs_sha256(lfs, path)))
    if not shards:
        raise ValueError(
            f"Hub metadata contains no {DATASET_SPLIT!r} parquet files at revision {revision}"
        )
    shards.sort(key=lambda shard: shard.path)
    total_bytes = sum(shard.size for shard in shards)
    known = KNOWN_VAL_PARQUET_MANIFESTS.get(revision)
    if known:
        expected_paths = known["paths"]
        actual_paths = tuple(shard.path for shard in shards)
        if (len(shards), total_bytes) != (known["file_count"], known["total_bytes"]) or \
                actual_paths != expected_paths:
            raise ValueError(
                "Hub val parquet metadata differs from the verified pinned revision: "
                f"expected {len(expected_paths)} exact paths/"
                f"{known['total_bytes']} bytes, found {len(shards)} paths/"
                f"{total_bytes} bytes"
            )
    return shards, total_bytes


def _val_parquet_sizes(siblings, revision: str) -> tuple[int, int]:
    shards, total_bytes = _select_val_parquet_shards(siblings, revision)
    return len(shards), total_bytes


def _query_val_parquet_shards(revision: str) -> tuple[list[ValParquetShard], int]:
    """Query exact immutable-revision val file entries before any data transfer."""
    try:
        from huggingface_hub import HfApi

        info = HfApi().dataset_info(
            repo_id=DATASET_ID, revision=revision, files_metadata=True
        )
        return _select_val_parquet_shards(info.siblings, revision)
    except Exception as exc:
        raise RuntimeError(
            f"cannot verify exact {DATASET_SPLIT} parquet metadata for revision {revision}; "
            "refusing transfer before storage preflight"
        ) from exc


def _query_local_val_parquet_shards(
    revision: str, cache_root: Path, manifest: dict | None = None,
) -> tuple[list[ValParquetShard], int]:
    """Build pinned val metadata from a complete local shard cache only."""
    known = manifest or KNOWN_VAL_PARQUET_MANIFESTS.get(revision)
    if known is None:
        raise ValueError("offline cache-only mode requires a pinned local manifest")
    cache_dir = _shard_cache_dir(cache_root, revision)
    if not cache_dir.is_dir():
        raise FileNotFoundError(cache_dir)
    expected_paths = tuple(known["paths"])
    actual_paths = tuple(sorted(
        path.relative_to(cache_dir).as_posix()
        for path in cache_dir.rglob("*.parquet") if path.is_file()
    ))
    if actual_paths != tuple(sorted(expected_paths)):
        raise ValueError("offline val cache does not match the pinned shard path inventory")
    partials = [path for path in cache_dir.rglob("*.part") if path.is_file()]
    if partials:
        raise ValueError("offline val cache contains unfinished .part shards")
    siblings = []
    for relative in expected_paths:
        shard = ValParquetShard(relative, 0, None)
        path = _shard_local_path(cache_dir, shard)
        size = path.stat().st_size
        if size <= 0:
            raise ValueError(f"offline val shard is empty: {relative}")
        siblings.append({"rfilename": relative, "size": size})
    return _select_val_parquet_shards(siblings, revision)


def _shard_cache_dir(cache_root: Path, revision: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("shard cache requires a normalized exact commit SHA")
    return cache_root / VAL_SHARD_CACHE_NAME / revision / DATASET_SPLIT


def _shard_local_path(cache_dir: Path, shard: ValParquetShard) -> Path:
    relative = PurePosixPath(shard.path)
    if relative.is_absolute() or "\\" in shard.path or ".." in relative.parts or \
            not _is_val_parquet_path(shard.path):
        raise ValueError(f"refusing non-val or unsafe shard path: {shard.path}")
    target = cache_dir.joinpath(*relative.parts)
    if not target.resolve().is_relative_to(cache_dir.resolve()):
        raise ValueError(f"resolved parquet shard escaped cache root: {shard.path}")
    return target


def _resolve_shard_url(revision: str, shard_path: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", revision) or not _is_val_parquet_path(shard_path):
        raise ValueError("resolve URL requires exact revision and a val parquet path")
    relative = PurePosixPath(shard_path)
    if relative.is_absolute() or "\\" in shard_path or ".." in relative.parts:
        raise ValueError("resolve URL path is unsafe")
    return (f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{revision}/"
            f"{quote(shard_path, safe='/')}?download=true")


def _curl_download_command(curl_executable: str,
                           force_ipv4: bool = False) -> list[str]:
    """Keep signed transfer URLs and authorization material off the process argv."""
    command = [curl_executable, "--config", "-"]
    if force_ipv4:
        command.append("--ipv4")
    return command


def _curl_config(url: str, part_path: Path, expected_bytes: int,
                 force_ipv4: bool = False) -> bytes:
    """Build an ephemeral curl config consumed through stdin, never persisted."""
    if expected_bytes <= 0:
        raise ValueError("parquet shard expected byte count must be positive")
    def quoted(value: str) -> str:
        # Curl's config syntax accepts quoted strings with backslash escapes.
        return json.dumps(value, ensure_ascii=False)

    lines = [
        f"url = {quoted(url)}",
        "fail",
        "location",
        "silent",
        f"retry = {SHARD_DOWNLOAD_RETRIES}",
        "retry-all-errors",
        "retry-delay = 2",
        f"retry-max-time = {SHARD_RETRY_WINDOW_SECONDS}",
        f"connect-timeout = {SHARD_CONNECT_TIMEOUT_SECONDS}",
        f"max-filesize = {expected_bytes}",
        'continue-at = "-"',
        f"output = {quoted(str(part_path))}",
        'header = "Accept-Encoding: identity"',
    ]
    if force_ipv4:
        lines.append("ipv4")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _require_curl_resume_support(curl_executable: str) -> None:
    try:
        result = subprocess.run(
            [curl_executable, "--version"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, check=False,
        )
    except OSError as exc:
        raise RuntimeError("curl.exe is required for resumable COCO shard downloads") from exc
    match = re.search(r"curl\s+(\d+)\.(\d+)\.(\d+)", result.stdout.splitlines()[0]
                      if result.stdout else "")
    if result.returncode != 0 or not match or \
            tuple(map(int, match.groups())) < (7, 71, 0):
        raise RuntimeError(
            "curl.exe 7.71.0+ is required for retry-all-errors support"
        )


def _resolve_shard_transfer_url(revision: str, shard: ValParquetShard) -> str:
    """Resolve a pinned Hub file to its short-lived HTTPS transfer location.

    The Hub client reads a temporary HF_TOKEN through its normal auth handling.
    Neither token nor the signed location is returned in command arguments,
    logs, or persistent files.
    """
    base_url = _resolve_shard_url(revision, shard.path)
    try:
        from huggingface_hub.file_download import get_hf_file_metadata

        metadata = get_hf_file_metadata(base_url)
        location = _field(metadata, "location")
        resolved_size = _field(metadata, "size")
    except Exception:
        raise RuntimeError(
            f"cannot resolve pinned val shard transfer metadata for {shard.path}"
        ) from None
    if resolved_size is not None and resolved_size != shard.size:
        raise ValueError(f"resolved byte size differs from pinned metadata for {shard.path}")
    if not isinstance(location, str):
        raise ValueError(f"Hub returned no transfer location for {shard.path}")
    try:
        parsed = urlsplit(location)
    except ValueError:
        raise ValueError(f"Hub returned an invalid transfer location for {shard.path}") from None
    if parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password:
        raise ValueError(f"Hub returned an unsafe transfer location for {shard.path}")
    return location


def _verify_shard_file(path: Path, shard: ValParquetShard) -> None:
    if not path.is_file() or path.stat().st_size != shard.size:
        raise ValueError(
            f"COCO shard size mismatch for {shard.path}: "
            f"expected {shard.size} bytes"
        )
    if shard.lfs_sha256 and _sha256_file(path) != shard.lfs_sha256:
        raise LFSChecksumMismatch(f"COCO shard LFS SHA-256 mismatch for {shard.path}")


def _download_val_parquet_shards(
    shards: list[ValParquetShard], revision: str, cache_root: Path,
    curl_executable: str | None = None, runner=subprocess.run,
    curl_version_check=None, transfer_url_resolver=None,
) -> list[Path]:
    """Sequentially resume and verify only pinned val parquet shards."""
    if not shards:
        raise ValueError("no val parquet shards were selected")
    cache_dir = _shard_cache_dir(cache_root, revision)
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_paths: list[Path] = []
    for index, shard in enumerate(shards, 1):
        final_path = _shard_local_path(cache_dir, shard)
        part_path = final_path.with_suffix(final_path.suffix + ".part")
        final_path.parent.mkdir(parents=True, exist_ok=True)
        if final_path.exists():
            _verify_shard_file(final_path, shard)
            local_paths.append(final_path)
            continue
        url = None
        bad_full_part_redownloads = 0
        while True:
            part_bytes = part_path.stat().st_size if part_path.exists() else 0
            if part_bytes > shard.size:
                raise ValueError(f"resume part exceeds expected size for {shard.path}")
            if part_bytes != shard.size:
                if not curl_executable:
                    curl_executable = shutil.which("curl.exe")
                    if not curl_executable:
                        raise RuntimeError(
                            "curl.exe is required for resumable COCO shard downloads"
                        )
                    (curl_version_check or _require_curl_resume_support)(curl_executable)
                if url is None:
                    url = (transfer_url_resolver or _resolve_shard_transfer_url)(
                        revision, shard
                    )
                last_returncode = -1
                complete_part = False
                for force_ipv4 in (False, True):
                    command = _curl_download_command(
                        curl_executable, force_ipv4=force_ipv4
                    )
                    config = _curl_config(
                        url, part_path, shard.size, force_ipv4=force_ipv4,
                    )
                    result = runner(command, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, check=False, input=config)
                    last_returncode = result.returncode
                    if part_path.is_file() and part_path.stat().st_size == shard.size:
                        complete_part = True
                        break
                if not complete_part:
                    raise RuntimeError(
                        f"curl.exe failed for val shard {shard.path} "
                        f"(exit {last_returncode}); resumable .part was preserved"
                    )
            try:
                _verify_shard_file(part_path, shard)
                break
            except LFSChecksumMismatch:
                part_path.unlink()
                if bad_full_part_redownloads >= 1:
                    raise ValueError(
                        f"COCO shard LFS SHA-256 mismatch after one full re-download: "
                        f"{shard.path}"
                    ) from None
                bad_full_part_redownloads += 1
        os.replace(part_path, final_path)
        local_paths.append(final_path)
        print(f"[C2EV] verified val shard {index}/{len(shards)} "
              f"{shard.path} ({shard.size} bytes)", flush=True)
    return local_paths


def _load_pyarrow_parquet():
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise RuntimeError(
            "PyArrow is required to stream the locally cached COCO parquet shards; "
            "install it before starting transfers"
        ) from exc
    return parquet


def _load_pyarrow_dataset():
    try:
        import pyarrow.dataset as dataset
    except ImportError as exc:
        raise RuntimeError(
            "PyArrow dataset scanning is required to load selected COCO captions "
            "without materializing unselected labels"
        ) from exc
    return dataset


def _arrow_type_name(arrow_type) -> str:
    return str(arrow_type).strip().lower()


def _arrow_is_string_type(arrow_type) -> bool:
    type_name = type(arrow_type).__name__.lower()
    return type_name in {"stringtype", "largestringtype"} or \
        _arrow_type_name(arrow_type) in {"string", "utf8", "large_string", "large_utf8"}


def _arrow_is_integer_type(arrow_type) -> bool:
    type_name = type(arrow_type).__name__.lower()
    return type_name in {
        "int8type", "int16type", "int32type", "int64type",
        "uint8type", "uint16type", "uint32type", "uint64type",
    } or _arrow_type_name(arrow_type) in {
        "int8", "int16", "int32", "int64",
        "uint8", "uint16", "uint32", "uint64",
    }


def _arrow_is_list_string_type(arrow_type) -> bool:
    type_name = type(arrow_type).__name__.lower()
    type_text = _arrow_type_name(arrow_type)
    value_type = getattr(arrow_type, "value_type", None)
    is_list = ("listtype" in type_name or
               type_text.startswith(("list<", "large_list<", "fixed_size_list<")))
    return is_list and value_type is not None and _arrow_is_string_type(value_type)


def _schema_field_type(schema, name: str):
    try:
        field = schema.field(name)
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    return getattr(field, "type", None)


def _iter_local_parquet_rows(paths, parquet_module=None, columns=None):
    if parquet_module is None:
        parquet_module = _load_pyarrow_parquet()
    if not paths:
        raise ValueError("local val parquet path list is empty")
    selected_columns = list(columns) if columns is not None else None
    required_columns = set(selected_columns) if selected_columns is not None else {
        "question", "image", "answer", "id"
    }
    for path in paths:
        local_path = Path(path)
        if not local_path.is_file():
            raise FileNotFoundError(local_path)
        parquet_file = parquet_module.ParquetFile(str(local_path))
        schema = getattr(parquet_file, "schema_arrow", None)
        if schema is not None:
            columns = set(getattr(schema, "names", ()))
            if not required_columns.issubset(columns):
                raise ValueError(
                    f"local COCO parquet lacks required columns: {local_path.name}"
                )
        elif required_columns:
            raise ValueError(f"local COCO parquet has no Arrow schema: {local_path.name}")
        for batch in parquet_file.iter_batches(
                batch_size=LOCAL_PARQUET_BATCH_ROWS, columns=selected_columns):
            for row in batch.to_pylist():
                yield row


def _iter_selected_caption_rows(paths, selected_ids: set[int], dataset_module=None):
    """Yield only ID-filtered caption rows after the split is already fixed."""
    if not paths or not selected_ids:
        raise ValueError("selected-caption scan requires paths and selected IDs")
    if dataset_module is None:
        dataset_module = _load_pyarrow_dataset()
    source = dataset_module.dataset([str(Path(path)) for path in paths], format="parquet")
    predicate = dataset_module.field("id").isin(sorted(selected_ids))
    scanner = source.scanner(
        columns=["id", "answer"],
        filter=predicate,
        batch_size=LOCAL_PARQUET_BATCH_ROWS,
    )
    for batch in scanner.to_batches():
        for row in batch.to_pylist():
            record_id = row.get("id")
            if record_id not in selected_ids:
                raise ValueError("Arrow caption filter yielded an unselected COCO ID")
            yield row


def _build_peak_reserve(val_parquet_bytes: int) -> tuple[int, int, int, int]:
    """Return finalized shard-cache, resumable-part, pack, and peak reserves."""
    if val_parquet_bytes <= 0:
        raise ValueError("val parquet byte total must be positive")
    cache_cap = val_parquet_bytes + HF_CACHE_METADATA_RESERVE_BYTES
    # Reserve a complete source corpus for .part files on top of finalized
    # shards; transfers are sequential, so this is a conservative bound.
    part_reserve = val_parquet_bytes
    pack_reserve = _expected_pack_bytes()
    return cache_cap, part_reserve, pack_reserve, cache_cap + part_reserve + pack_reserve


def _require_budget(current_bytes: int, staged_bytes: int,
                    budget: int = MAX_RUNS_BYTES) -> None:
    if min(current_bytes, staged_bytes, budget) < 0 or current_bytes + staged_bytes > budget:
        raise ValueError(
            f"COCO shards, resumable part, C2EV pack and sidecar exceed runs budget: "
            f"{current_bytes + staged_bytes} > {budget} bytes"
        )


def _write_record(f, record_id: int, rgb: bytes, refs: tuple[bytes, ...]) -> None:
    if len(rgb) != PIXEL_BYTES or not 1 <= len(refs) <= MAX_REF_COUNT:
        raise ValueError("C2EV record has wrong RGB or reference count")
    f.write(struct.pack("<Q", record_id))
    f.write(struct.pack("<I", len(refs)))
    f.write(rgb)
    for ref in refs:
        if len(ref) != REF_BYTES:
            raise ValueError("C2EV reference has wrong fixed slot size")
        f.write(ref)


def _record_body(records: list[tuple[int, bytes, tuple[bytes, ...]]]) -> bytes:
    out = io.BytesIO()
    for record_id, rgb, refs in records:
        _write_record(out, record_id, rgb, refs)
    return out.getvalue()


def _validate_reference_slots(ref_blob, ref_count: int) -> None:
    if not 1 <= ref_count <= MAX_REF_COUNT or len(ref_blob) != ref_count * REF_BYTES:
        raise ValueError("C2EV record reference count or payload length is invalid")
    ref_blob = bytes(ref_blob)
    for index in range(ref_count):
        slot = ref_blob[index * REF_BYTES:(index + 1) * REF_BYTES]
        nul = slot.find(b"\x00")
        if nul <= 0 or any(slot[nul + 1:]):
            raise ValueError("C2EV record contains an invalid fixed-capacity caption slot")
        try:
            slot[:nul].decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            raise ValueError("C2EV caption slot is not valid UTF-8") from None


def _validate_record_block_bytes(body, record_count: int) -> tuple[int, int]:
    view = memoryview(body)
    offset = 0
    counts = []
    for _ in range(record_count):
        if len(view) - offset < RECORD_PREFIX_BYTES + PIXEL_BYTES:
            raise ValueError("C2EV variable record block is truncated")
        ref_count = struct.unpack_from("<I", view, offset + 8)[0]
        size = _record_bytes(ref_count)
        if size > len(view) - offset:
            raise ValueError("C2EV variable record extends beyond its split block")
        refs_offset = offset + RECORD_PREFIX_BYTES + PIXEL_BYTES
        _validate_reference_slots(view[refs_offset:offset + size], ref_count)
        counts.append(ref_count)
        offset += size
    if offset != len(view) or not counts:
        raise ValueError("C2EV variable record count does not match split byte length")
    return min(counts), max(counts)


def _read_validate_record_block(fp, record_count: int, block_bytes: int,
                                body_hash, split_hash) -> tuple[int, int]:
    start = fp.tell()
    counts = []
    for _ in range(record_count):
        prefix = fp.read(RECORD_PREFIX_BYTES)
        if len(prefix) != RECORD_PREFIX_BYTES:
            raise EOFError("C2EV variable record prefix is truncated")
        ref_count = struct.unpack_from("<I", prefix, 8)[0]
        record_size = _record_bytes(ref_count)
        rgb = fp.read(PIXEL_BYTES)
        ref_blob = fp.read(ref_count * REF_BYTES)
        if len(rgb) != PIXEL_BYTES or len(ref_blob) != ref_count * REF_BYTES:
            raise EOFError("C2EV variable record payload is truncated")
        _validate_reference_slots(ref_blob, ref_count)
        for piece in (prefix, rgb, ref_blob):
            body_hash.update(piece)
            split_hash.update(piece)
        counts.append(ref_count)
    if fp.tell() - start != block_bytes or not counts:
        raise ValueError("C2EV record count does not match split byte length")
    return min(counts), max(counts)


def _add_record_layout_metadata(footer: dict,
                                dev_records: list[tuple[int, bytes, tuple[bytes, ...]]],
                                test_records: list[tuple[int, bytes, tuple[bytes, ...]]]) -> None:
    counts = [len(record[2]) for record in dev_records + test_records]
    if not counts or any(count < 1 or count > MAX_REF_COUNT for count in counts):
        raise ValueError("C2EV selected records exceed the bounded reference count")
    footer["max_reference_count"] = MAX_REF_COUNT
    footer["selected_reference_count_min"] = min(counts)
    footer["selected_reference_count_max"] = max(counts)
    footer["dev_records_bytes"] = _records_bytes(dev_records)
    footer["final_test_records_bytes"] = _records_bytes(test_records)


def _validate_footer_record_layout(footer: dict, body_bytes: int) -> tuple[int, int]:
    dev_bytes = footer.get("dev_records_bytes")
    final_bytes = footer.get("final_test_records_bytes")
    min_refs = footer.get("selected_reference_count_min")
    max_refs = footer.get("selected_reference_count_max")
    if (footer.get("max_reference_count") != MAX_REF_COUNT or
            type(dev_bytes) is not int or type(final_bytes) is not int or
            type(min_refs) is not int or type(max_refs) is not int or
            dev_bytes <= 0 or final_bytes <= 0 or dev_bytes + final_bytes != body_bytes or
            not 1 <= min_refs <= max_refs <= MAX_REF_COUNT):
        raise ValueError("C2EV footer variable-reference layout is invalid")
    return dev_bytes, final_bytes


def _records_sha256(records: list[tuple[int, bytes, tuple[bytes, ...]]]) -> str:
    digest = hashlib.sha256()
    for record_id, rgb, refs in records:
        digest.update(struct.pack("<Q", record_id))
        digest.update(struct.pack("<I", len(refs)))
        digest.update(rgb)
        for ref in refs:
            digest.update(ref)
    return digest.hexdigest()


def _make_footer(revision: str, train_pack_sha256: str, source_question: str,
                 source_rows_scanned: int, eligible_count: int,
                 exact_rejects: int, near_rejects: int,
                 duplicate_ids: int, duplicate_rgb: int,
                 invalid_rows: int,
                 val_parquet_file_count: int, val_parquet_bytes: int,
                 dev_records: list[tuple[int, bytes, tuple[bytes, ...]]],
                 test_records: list[tuple[int, bytes, tuple[bytes, ...]]],
                 body_sha256: str) -> dict:
    source_question_raw = _source_question_bytes(source_question)
    selected_ref_counts = [len(record[2]) for record in dev_records + test_records]
    if not selected_ref_counts or any(
            count < 1 or count > MAX_REF_COUNT for count in selected_ref_counts):
        raise ValueError("selected C2EV records have unsupported reference cardinality")
    return {
        "format": "C2EV",
        "schema_version": SCHEMA_VERSION,
        "dataset_alias": DATASET_ALIAS,
        "dataset_id": DATASET_ID,
        "source_revision": revision,
        "source_split": DATASET_SPLIT,
        "source_question": source_question,
        "source_question_sha256": hashlib.sha256(source_question_raw).hexdigest(),
        "source_val_parquet_file_count": val_parquet_file_count,
        "source_val_parquet_bytes": val_parquet_bytes,
        "max_reference_count": MAX_REF_COUNT,
        "selected_reference_count_min": min(selected_ref_counts),
        "selected_reference_count_max": max(selected_ref_counts),
        "dev_records_bytes": _records_bytes(dev_records),
        "final_test_records_bytes": _records_bytes(test_records),
        "source_rows_scanned": source_rows_scanned,
        "eligible_after_train_dedup": eligible_count,
        "dev_count": len(dev_records),
        "final_test_count": len(test_records),
        "dev_ids_sha256": _ids_sha256(dev_records),
        "final_test_ids_sha256": _ids_sha256(test_records),
        "record_payload_sha256": body_sha256,
        "dev_payload_sha256": _records_sha256(dev_records),
        "final_test_payload_sha256": _records_sha256(test_records),
        "train_v224_train_block_sha256": train_pack_sha256,
        "train_exact_rgb_rejects": exact_rejects,
        "train_phash_hamming_le4_rejects": near_rejects,
        "phash_algorithm": "32x32 BOX area-average RGB, weighted luma (77,150,29)/256, 8x8 low-frequency DCT median, 64-bit; reject Hamming<=4",
        "source_duplicate_ids": duplicate_ids,
        "source_duplicate_rgb": duplicate_rgb,
        "invalid_source_rows": invalid_rows,
        "split_protocol": "sort eligible rows by SHA256(decimal COCO id); first 2000 development, next 2000 sealed final-test",
        "final_test_role": "sealed_final_test",
        "flickr8k_400_role": "historical_diagnostic_only",
        "training_access": "no AMA-10 training or JEPA sampler reads C2EV",
    }


def _ids_sha256(records: list[tuple[int, bytes, tuple[bytes, ...]]]) -> str:
    digest = hashlib.sha256()
    for record_id, _, _ in sorted(records, key=lambda r: stable_id_key(r[0])):
        digest.update(struct.pack("<Q", record_id))
    return digest.hexdigest()


def _build_pack_bytes(dev_records: list[tuple[int, bytes, tuple[bytes, ...]]],
                      test_records: list[tuple[int, bytes, tuple[bytes, ...]]],
                      footer: dict) -> bytes:
    body = _record_body(dev_records + test_records)
    footer = dict(footer)
    _add_record_layout_metadata(footer, dev_records, test_records)
    footer["record_payload_sha256"] = hashlib.sha256(body).hexdigest()
    footer["dev_payload_sha256"] = _records_sha256(dev_records)
    footer["final_test_payload_sha256"] = _records_sha256(test_records)
    footer_bytes = json.dumps(footer, ensure_ascii=False, sort_keys=True,
                              separators=(",", ":")).encode("utf-8")
    if len(footer_bytes) > FOOTER_LIMIT:
        raise ValueError("C2EV footer exceeds fixed storage preflight bound")
    header = HEADER.pack(MAGIC, SCHEMA_VERSION, IMAGE_W, IMAGE_H,
                         len(dev_records), len(test_records), REF_COUNT,
                         REF_BYTES, 0, len(footer_bytes))
    return header + body + footer_bytes


def _validate_pack_bytes(blob: bytes, expected_revision: str | None = None) -> dict:
    if len(blob) < HEADER_BYTES:
        raise ValueError("C2EV file is shorter than its header")
    (magic, version, width, height, dev_n, test_n, refs_n, cap_bytes,
     record_bytes, footer_bytes) = HEADER.unpack_from(blob, 0)
    if (magic, version, width, height, refs_n, cap_bytes, record_bytes) != (
            MAGIC, SCHEMA_VERSION, IMAGE_W, IMAGE_H, REF_COUNT, REF_BYTES, 0):
        raise ValueError("C2EV header schema or dimensions are invalid")
    if footer_bytes > FOOTER_LIMIT or HEADER_BYTES + footer_bytes > len(blob):
        raise ValueError("C2EV file size does not match its header")
    body_n = len(blob) - HEADER_BYTES - footer_bytes
    body = blob[HEADER_BYTES:HEADER_BYTES + body_n]
    footer_raw = blob[HEADER_BYTES + body_n:]
    footer = json.loads(footer_raw.decode("utf-8", errors="strict"))
    if footer.get("format") != "C2EV" or footer.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("C2EV footer identity is invalid")
    _validate_footer_source_question(footer)
    if footer.get("dev_count") != dev_n or footer.get("final_test_count") != test_n:
        raise ValueError("C2EV header/footer counts differ")
    dev_bytes, final_bytes = _validate_footer_record_layout(footer, body_n)
    dev_body = body[:dev_bytes]
    final_body = body[dev_bytes:]
    dev_ref_min, dev_ref_max = _validate_record_block_bytes(dev_body, dev_n)
    final_ref_min, final_ref_max = _validate_record_block_bytes(final_body, test_n)
    if (min(dev_ref_min, final_ref_min) != footer["selected_reference_count_min"] or
            max(dev_ref_max, final_ref_max) != footer["selected_reference_count_max"]):
        raise ValueError("C2EV footer reference count range differs from record data")
    if hashlib.sha256(body).hexdigest() != footer.get("record_payload_sha256"):
        raise ValueError("C2EV record payload SHA-256 mismatch")
    if hashlib.sha256(dev_body).hexdigest() != footer.get("dev_payload_sha256"):
        raise ValueError("C2EV development payload SHA-256 mismatch")
    if hashlib.sha256(final_body).hexdigest() != footer.get("final_test_payload_sha256"):
        raise ValueError("C2EV sealed final-test payload SHA-256 mismatch")
    if footer.get("final_test_role") != "sealed_final_test" or \
            footer.get("flickr8k_400_role") != "historical_diagnostic_only":
        raise ValueError("C2EV split roles are invalid")
    if expected_revision and footer.get("source_revision") != expected_revision:
        raise ValueError("existing C2EV pack was created from a different source revision")
    return footer


def _write_pack_atomic(output: Path, sidecar: Path,
                       dev_records: list[tuple[int, bytes, tuple[bytes, ...]]],
                       test_records: list[tuple[int, bytes, tuple[bytes, ...]]],
                       footer: dict) -> str:
    output.parent.mkdir(parents=True, exist_ok=True)
    footer = dict(footer)
    _add_record_layout_metadata(footer, dev_records, test_records)
    footer["record_payload_sha256"] = _records_sha256(dev_records + test_records)
    footer["dev_payload_sha256"] = _records_sha256(dev_records)
    footer["final_test_payload_sha256"] = _records_sha256(test_records)
    footer_bytes = json.dumps(footer, ensure_ascii=False, sort_keys=True,
                              separators=(",", ":")).encode("utf-8")
    if len(footer_bytes) > FOOTER_LIMIT:
        raise ValueError("C2EV footer exceeds fixed storage preflight bound")
    header = HEADER.pack(MAGIC, SCHEMA_VERSION, IMAGE_W, IMAGE_H,
                         len(dev_records), len(test_records), REF_COUNT,
                         REF_BYTES, 0, len(footer_bytes))
    fd, tmp_name = tempfile.mkstemp(prefix=output.name + ".", suffix=".tmp",
                                    dir=output.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(header)
            for record in dev_records + test_records:
                _write_record(f, *record)
            f.write(footer_bytes)
            f.flush()
            os.fsync(f.fileno())
        _validate_pack_file(tmp_path, footer.get("source_revision"))
        os.replace(tmp_path, output)
        pack_sha = _sha256_file(output)
        manifest = dict(footer)
        manifest["pack_sha256"] = pack_sha
        sidecar_tmp = sidecar.with_suffix(sidecar.suffix + ".tmp")
        sidecar_tmp.write_text(json.dumps(manifest, ensure_ascii=False,
                                          sort_keys=True, indent=2) + "\n",
                               encoding="utf-8")
        with sidecar_tmp.open("rb+") as f:
            os.fsync(f.fileno())
        os.replace(sidecar_tmp, sidecar)
        return pack_sha
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _validate_existing(output: Path, sidecar: Path, revision: str) -> dict:
    footer = _validate_pack_file(output, revision)
    pack_sha = _sha256_file(output)
    manifest = dict(footer)
    manifest["pack_sha256"] = pack_sha
    sidecar_tmp = sidecar.with_suffix(sidecar.suffix + ".tmp")
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar_tmp.write_text(json.dumps(manifest, ensure_ascii=False,
                                      sort_keys=True, indent=2) + "\n",
                           encoding="utf-8")
    with sidecar_tmp.open("rb+") as f:
        os.fsync(f.fileno())
    os.replace(sidecar_tmp, sidecar)
    return manifest


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_pack_file(path: Path, expected_revision: str | None = None) -> dict:
    with path.open("rb") as f:
        header_raw = f.read(HEADER_BYTES)
        if len(header_raw) != HEADER_BYTES:
            raise ValueError("C2EV file is shorter than its header")
        (magic, version, width, height, dev_n, test_n, refs_n, cap_bytes,
         record_bytes, footer_bytes) = HEADER.unpack(header_raw)
        if (magic, version, width, height, refs_n, cap_bytes, record_bytes) != (
                MAGIC, SCHEMA_VERSION, IMAGE_W, IMAGE_H, REF_COUNT, REF_BYTES, 0):
            raise ValueError("C2EV header schema or dimensions are invalid")
        file_bytes = path.stat().st_size
        if footer_bytes > FOOTER_LIMIT or HEADER_BYTES + footer_bytes > file_bytes:
            raise ValueError("C2EV file size does not match its header")
        footer_offset = file_bytes - footer_bytes
        body_n = footer_offset - HEADER_BYTES
        f.seek(footer_offset)
        footer_raw = f.read(footer_bytes)
        if len(footer_raw) != footer_bytes:
            raise EOFError("C2EV footer is truncated")
        footer = json.loads(footer_raw.decode("utf-8", errors="strict"))
        if footer.get("format") != "C2EV" or footer.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("C2EV footer identity is invalid")
        _validate_footer_source_question(footer)
        if footer.get("dev_count") != dev_n or footer.get("final_test_count") != test_n:
            raise ValueError("C2EV header/footer counts differ")
        dev_bytes, final_bytes = _validate_footer_record_layout(footer, body_n)
        if dev_bytes + final_bytes != body_n:
            raise ValueError("C2EV split body lengths differ from file size")
        body_hash = hashlib.sha256()
        dev_hash = hashlib.sha256()
        final_hash = hashlib.sha256()
        f.seek(HEADER_BYTES)
        dev_ref_min, dev_ref_max = _read_validate_record_block(
            f, dev_n, dev_bytes, body_hash, dev_hash
        )
        final_ref_min, final_ref_max = _read_validate_record_block(
            f, test_n, final_bytes, body_hash, final_hash
        )
    if (min(dev_ref_min, final_ref_min) != footer["selected_reference_count_min"] or
            max(dev_ref_max, final_ref_max) != footer["selected_reference_count_max"]):
        raise ValueError("C2EV footer reference count range differs from record data")
    if body_hash.hexdigest() != footer.get("record_payload_sha256"):
        raise ValueError("C2EV record payload SHA-256 mismatch")
    if dev_hash.hexdigest() != footer.get("dev_payload_sha256"):
        raise ValueError("C2EV development payload SHA-256 mismatch")
    if final_hash.hexdigest() != footer.get("final_test_payload_sha256"):
        raise ValueError("C2EV sealed final-test payload SHA-256 mismatch")
    if footer.get("final_test_role") != "sealed_final_test" or \
            footer.get("flickr8k_400_role") != "historical_diagnostic_only":
        raise ValueError("C2EV split roles are invalid")
    if expected_revision and footer.get("source_revision") != expected_revision:
        raise ValueError("existing C2EV pack was created from a different source revision")
    return footer


def _caption_refs(row: dict) -> tuple[bytes, ...]:
    answers = row.get("answer")
    if not isinstance(answers, (list, tuple)) or not 1 <= len(answers) <= MAX_REF_COUNT:
        count = len(answers) if isinstance(answers, (list, tuple)) else -1
        raise ValueError(
            "COCO selected row must have 1..64 reference captions "
            f"(value_type={type(answers).__name__}, item_count={count})"
        )
    return tuple(_pack_ref(x) for x in answers)


def _smoke_preflight_parquet(path: Path, parquet_module=None,
                             sample_rows: int = SMOKE_PREFLIGHT_ROWS) -> int:
    """Validate real schema and a bounded set of rows before corpus scanning."""
    if sample_rows <= 0:
        raise ValueError("smoke preflight row count must be positive")
    if parquet_module is None:
        parquet_module = _load_pyarrow_parquet()
    parquet_file = parquet_module.ParquetFile(str(path))
    schema = getattr(parquet_file, "schema_arrow", None)
    if schema is None:
        raise ValueError(f"local val shard has no Arrow schema: {path.name}")
    columns = set(getattr(schema, "names", ()))
    required = {"question", "image", "answer", "id"}
    if not required.issubset(columns):
        raise ValueError(f"local val shard lacks required columns: {path.name}")
    if not _arrow_is_string_type(_schema_field_type(schema, "question")):
        raise ValueError(f"local val shard question column is not string: {path.name}")
    if not _arrow_is_integer_type(_schema_field_type(schema, "id")):
        raise ValueError(f"local val shard id column is not integer: {path.name}")
    if not _arrow_is_list_string_type(_schema_field_type(schema, "answer")):
        raise ValueError(f"local val shard answer column is not list<string>: {path.name}")
    checked = 0
    canonical_question = None
    for batch in parquet_file.iter_batches(
            batch_size=sample_rows, columns=["id", "image", "question"]):
        for row in batch.to_pylist():
            record_id = row.get("id")
            if type(record_id) is not int or record_id < 0:
                raise ValueError("COCO smoke row id must be a nonnegative integer")
            _image_to_rgb224(row.get("image"))
            canonical_question = _check_source_question_consistency(
                canonical_question, row.get("question")
            )
            checked += 1
            if checked >= sample_rows:
                return checked
    minimum_rows = min(sample_rows, 3)
    if checked < minimum_rows:
        raise ValueError(
            f"first local val shard has only {checked} readable smoke rows; "
            f"need at least {minimum_rows}: {path.name}"
        )
    # A small shard can contain fewer rows than the requested sample; all of
    # those rows were checked, with a three-row minimum when available.
    return checked


def _gather_candidates(revision: str, train_pack: Path,
                       local_parquet_paths: list[Path], parquet_module=None,
                       dataset_module=None,
                       train_signature_reader=None, dev_count: int = DEV_COUNT,
                       final_test_count: int = FINAL_TEST_COUNT):
    signature_reader = train_signature_reader or _read_exact_train_signatures
    train_exact, train_phashes, train_sha = signature_reader(train_pack)
    exact_set = set(train_exact)
    phash_index = build_phash_band_index(train_phashes)
    rows = _iter_local_parquet_rows(
        local_parquet_paths, parquet_module, columns=["id", "image", "question"]
    )
    seen_ids: set[int] = set()
    source_ids_seen: set[int] = set()
    duplicate_source_ids: set[int] = set()
    seen_rgb_sha: set[bytes] = set()
    heap: list[tuple[int, int, int, bytes, bytes]] = []
    scanned = exact_rejects = near_rejects = duplicate_ids = duplicate_rgb = invalid = 0
    eligible_count = 0
    needed = dev_count + final_test_count
    canonical_question = None
    for row in rows:
        scanned += 1
        try:
            record_id = row.get("id")
            if type(record_id) is not int or record_id < 0:
                raise ValueError("missing stable numeric id")
            if record_id in source_ids_seen:
                duplicate_ids += 1
                duplicate_source_ids.add(record_id)
            else:
                source_ids_seen.add(record_id)
            image = row.get("image")
            rgb = _image_to_rgb224(image)
            source_question = row.get("question")
            _source_question_bytes(source_question)
        except (ValueError, TypeError, OSError, UnicodeError):
            invalid += 1
            continue
        canonical_question = _check_source_question_consistency(
            canonical_question, source_question
        )
        if record_id in seen_ids:
            continue
        seen_ids.add(record_id)
        rgb_sha = hashlib.sha256(rgb).digest()
        if rgb_sha in exact_set:
            exact_rejects += 1
            continue
        p_hash = phash64_rgb(rgb)
        if has_near_phash(p_hash, train_phashes, phash_index):
            near_rejects += 1
            continue
        if rgb_sha in seen_rgb_sha:
            duplicate_rgb += 1
            continue
        seen_rgb_sha.add(rgb_sha)
        eligible_count += 1
        key = int.from_bytes(stable_id_key(record_id), "big")
        item = (-key, -record_id, record_id, rgb, rgb_sha)
        if len(heap) < needed:
            heapq.heappush(heap, item)
        elif key < -heap[0][0]:
            heapq.heapreplace(heap, item)
        if scanned % 1000 == 0:
            print(f"[C2EV] scanned={scanned} eligible_heap={len(heap)}/{needed}", flush=True)
    if invalid / max(1, scanned) > 0.01:
        raise ValueError(f"source row failure rate exceeds 1%: {invalid}/{scanned}")
    if len(heap) < needed:
        raise ValueError(f"only {len(heap)} eligible rows; need exactly {needed}")
    selected = sorted(heap, key=lambda x: (-x[0], -x[1]))
    selected_ids = {item[2] for item in selected}
    if selected_ids.intersection(duplicate_source_ids):
        raise ValueError("selected COCO stable ID is duplicated; captions are ambiguous")
    answers_by_id: dict[int, tuple[bytes, ...]] = {}
    for row in _iter_selected_caption_rows(
            local_parquet_paths, selected_ids, dataset_module):
        record_id = row.get("id")
        if record_id in answers_by_id:
            raise ValueError("Arrow caption filter returned a duplicate selected COCO ID")
        answers_by_id[record_id] = _caption_refs(row)
    if set(answers_by_id) != selected_ids:
        raise ValueError("caption pass did not recover every selected COCO row")
    records = [
        (item[2], item[3], answers_by_id[item[2]]) for item in selected
    ]
    dev_records = records[:dev_count]
    test_records = records[dev_count:]
    stats = {
        "source_rows_scanned": scanned,
        "eligible_after_train_dedup": eligible_count,
        "train_exact_rgb_rejects": exact_rejects,
        "train_phash_hamming_le4_rejects": near_rejects,
        "source_duplicate_ids": duplicate_ids,
        "source_duplicate_rgb": duplicate_rgb,
        "invalid_source_rows": invalid,
        "train_v224_train_block_sha256": train_sha,
        "source_question": canonical_question,
    }
    return dev_records, test_records, stats


def _validate_revision(value: str | None) -> str:
    if not value or not re.fullmatch(r"[0-9a-fA-F]{40}", value):
        raise ValueError("--revision must be an exact 40-hex-digit Hub commit SHA")
    revision = value.lower()
    if revision != AUTHORIZED_DATASET_REVISION:
        raise ValueError(
            "--revision must equal the explicitly authorized COCO val revision "
            f"{AUTHORIZED_DATASET_REVISION}"
        )
    return revision


def _self_test() -> None:
    if _validate_revision(AUTHORIZED_DATASET_REVISION) != AUTHORIZED_DATASET_REVISION:
        raise AssertionError("authorized production revision did not validate")
    try:
        _validate_revision("2" * 40)
    except ValueError:
        pass
    else:
        raise AssertionError("production accepted a non-authorized dataset revision")

    # Stable selection must be independent of source row order.
    ids = list(range(5000, 9001))
    ordered_a = sorted(ids, key=lambda i: stable_id_key(i))
    ordered_b = sorted(reversed(ids), key=lambda i: stable_id_key(i))
    if ordered_a != ordered_b or len(set(ordered_a[:DEV_COUNT + FINAL_TEST_COUNT])) != 4000:
        raise AssertionError("SHA256 stable ID split is not deterministic")
    if ordered_a[:DEV_COUNT] == ordered_a[DEV_COUNT:DEV_COUNT + DEV_COUNT]:
        raise AssertionError("development and final-test ID blocks unexpectedly match")

    # Verify the exact split sizes and write/parse a local C2EV pack.
    rgb0 = bytes(PIXEL_BYTES)
    rgb1 = bytes([16]) * PIXEL_BYTES
    refs0 = tuple(_pack_ref(f"reference caption {i}") for i in range(5))
    refs1 = tuple(_pack_ref(f"another reference {i}") for i in range(6))
    dev = [(ordered_a[i], rgb0, refs0) for i in range(2)]
    test = [(ordered_a[i + 2], rgb1, refs1) for i in range(2)]
    body_sha = hashlib.sha256(_record_body(dev + test)).hexdigest()
    fixture_question = "Describe the visible scene in this synthetic fixture."
    footer = {
        "format": "C2EV", "schema_version": SCHEMA_VERSION,
        "source_revision": "1" * 40, "dev_count": len(dev),
        "final_test_count": len(test), "record_payload_sha256": body_sha,
        "source_question": fixture_question,
        "source_question_sha256": hashlib.sha256(
            _source_question_bytes(fixture_question)
        ).hexdigest(),
        "final_test_role": "sealed_final_test",
        "flickr8k_400_role": "historical_diagnostic_only",
    }
    blob = _build_pack_bytes(dev, test, footer)
    parsed = _validate_pack_bytes(blob, "1" * 40)
    if parsed["final_test_role"] != "sealed_final_test" or \
            parsed["flickr8k_400_role"] != "historical_diagnostic_only":
        raise AssertionError("split roles did not survive C2EV roundtrip")
    if parsed.get("dev_payload_sha256") != _records_sha256(dev) or \
            parsed.get("final_test_payload_sha256") != _records_sha256(test):
        raise AssertionError("C2EV v3 split payload hashes do not match their blocks")
    if (parsed.get("selected_reference_count_min") != 5 or
            parsed.get("selected_reference_count_max") != 6 or
            parsed.get("dev_records_bytes") != _records_bytes(dev) or
            parsed.get("final_test_records_bytes") != _records_bytes(test)):
        raise AssertionError("C2EV v3 variable-reference metadata is incorrect")
    if (parsed.get("source_question") != fixture_question or
            parsed.get("source_question_sha256") != hashlib.sha256(
                _source_question_bytes(fixture_question)
            ).hexdigest()):
        raise AssertionError("source question/hash did not survive footer roundtrip")
    body_bytes = _records_bytes(dev) + _records_bytes(test)
    if len(blob) != HEADER_BYTES + body_bytes + HEADER.unpack_from(blob)[-1]:
        raise AssertionError("C2EV record/footer offsets are invalid")
    if (struct.unpack_from("<I", blob, HEADER_BYTES + 8)[0] != 5 or
            struct.unpack_from("<I", blob, HEADER_BYTES + _records_bytes(dev) + 8)[0] != 6):
        raise AssertionError("C2EV v3 per-record reference counts are not encoded")
    for field in ("dev_payload_sha256", "final_test_payload_sha256",
                  "source_question_sha256"):
        tampered_footer = dict(parsed)
        tampered_footer[field] = "0" * 64
        tampered_bytes = json.dumps(tampered_footer, ensure_ascii=False,
                                    sort_keys=True, separators=(",", ":")).encode("utf-8")
        tampered_blob = blob[:HEADER_BYTES + body_bytes] + tampered_bytes
        tampered_header = list(HEADER.unpack_from(blob, 0))
        tampered_header[-1] = len(tampered_bytes)
        tampered_blob = HEADER.pack(*tampered_header) + tampered_blob[HEADER_BYTES:]
        try:
            _validate_pack_bytes(tampered_blob, "1" * 40)
        except ValueError:
            pass
        else:
            raise AssertionError(f"C2EV accepted a tampered {field}")
    with tempfile.TemporaryDirectory(prefix="ama10_c2ev_selftest_") as temp_dir:
        pack_path = Path(temp_dir) / "fixture.c2ev"
        manifest_path = Path(temp_dir) / "fixture.c2ev.json"
        pack_sha = _write_pack_atomic(pack_path, manifest_path, dev, test, footer)
        restored = _validate_existing(pack_path, manifest_path, "1" * 40)
        if (restored.get("pack_sha256") != pack_sha or not manifest_path.is_file() or
                restored.get("source_question") != fixture_question or
                restored.get("source_question_sha256") != footer["source_question_sha256"]):
            raise AssertionError("atomic pack/sidecar write and recovery failed")

    # Train signatures use exact RGB plus <=4 DCT pHash, and four-band lookup
    # always finds candidates whose total Hamming distance is at most four.
    ph0 = phash64_rgb(rgb0)
    ph1 = phash64_rgb(rgb1)
    band_index = build_phash_band_index([ph0, ph1])
    if not has_near_phash(ph0, [ph0, ph1], band_index, 0):
        raise AssertionError("exact pHash lookup missed its candidate")
    near = ph0 ^ 0x000000000000000F
    near_index = build_phash_band_index([ph0])
    if not has_near_phash(near, [ph0], near_index, 4):
        raise AssertionError("four-band lookup missed a Hamming-4 candidate")
    try:
        _pack_ref("bad\x00caption")
    except ValueError:
        pass
    else:
        raise AssertionError("embedded NUL reference was accepted")
    if (len(_caption_refs({"answer": ["a"] * 5})) != 5 or
            len(_caption_refs({"answer": ["a"] * 6})) != 6):
        raise AssertionError("variable reference cardinalities were not preserved")
    try:
        _caption_refs({"answer": ["a"] * (MAX_REF_COUNT + 1)})
    except ValueError:
        pass
    else:
        raise AssertionError("more than 64 references were accepted")

    # The V224 source reader consumes only the declared training block.
    class CountingBytesIO(io.BytesIO):
        max_read_end = 0
        def read(self, n=-1):
            start = self.tell()
            data = super().read(n)
            self.max_read_end = max(self.max_read_end, start + len(data))
            return data

    n_train, n_test, cap_len = 2, 1, 128
    train_record = bytes(PIXEL_BYTES) + b"\x00" * cap_len
    test_record = b"\xA5" * (PIXEL_BYTES + cap_len)
    v224_blob = struct.pack("<4s5I", b"V224", n_train, n_test,
                            IMAGE_H, IMAGE_W, cap_len) + train_record * n_train + test_record
    counted = CountingBytesIO(v224_blob)
    header = counted.read(24)
    _, read_train, read_test, _, _, _ = struct.unpack("<4s5I", header)
    for _ in range(read_train):
        counted.read(PIXEL_BYTES + cap_len)
    if counted.max_read_end != 24 + n_train * (PIXEL_BYTES + cap_len):
        raise AssertionError("V224 train signature read crossed into historical held-out bytes")

    # Hub metadata parsing is pinned to the exact verified parquet manifest.
    pinned_revision = AUTHORIZED_DATASET_REVISION
    parquet_total = KNOWN_VAL_PARQUET_MANIFESTS[pinned_revision]["total_bytes"]
    metadata = [
        {"rfilename": f"data/val-{i:05d}-of-00013.parquet",
         "size": 1 if i < 12 else parquet_total - 12,
         "lfs": {"sha256": ("A" * 64) if i == 0 else None}}
        for i in range(13)
    ]
    metadata[0] = SimpleNamespace(
        rfilename="data/val-00000-of-00013.parquet", size=1,
        lfs=SimpleNamespace(sha256="A" * 64, size=1),
    )
    test_total = 13_275_135_708 - parquet_total
    metadata.extend([
        {"rfilename": "data/test-00000-of-00001.parquet", "size": test_total},
        {"rfilename": "data/train-00000-of-00001.parquet", "size": 99},
        {"rfilename": "test/val-00000-of-00013.parquet", "size": 17},
        {"rfilename": "train/val-00000-of-00013.parquet", "size": 19},
    ])
    if (_is_val_parquet_path("test/val-00000-of-00013.parquet") or
            _is_val_parquet_path("train/val-00000-of-00013.parquet")):
        raise AssertionError("nested test/train val-like parquet path was accepted")
    if _val_parquet_sizes(metadata, pinned_revision) != (13, parquet_total):
        raise AssertionError("test/train parquet bytes leaked into pinned val metadata")
    selected_shards, selected_total = _select_val_parquet_shards(metadata, pinned_revision)
    if (len(selected_shards) != 13 or selected_total != parquet_total or
            any(not _is_val_parquet_path(shard.path) for shard in selected_shards) or
            selected_shards[0].lfs_sha256 != "a" * 64):
        raise AssertionError("val sibling selection or LFS checksum parsing failed")
    try:
        _val_parquet_sizes([{"rfilename": "data/val-00000.parquet"}], "2" * 40)
    except ValueError:
        pass
    else:
        raise AssertionError("missing revision metadata was accepted")
    altered_paths = list(metadata)
    altered_paths[0] = {
        "rfilename": "data/val-99999-of-00013.parquet",
        "size": metadata[0].size,
        "lfs": metadata[0].lfs,
    }
    try:
        _select_val_parquet_shards(altered_paths, pinned_revision)
    except ValueError:
        pass
    else:
        raise AssertionError("pinned revision accepted a changed val path inventory")

    # Offline production mode derives metadata only from a complete local
    # manifest and refuses unfinished parts without consulting Hub APIs.
    with tempfile.TemporaryDirectory(prefix="ama10_offline_manifest_test_") as temp_dir:
        offline_revision = "3" * 40
        offline_root = Path(temp_dir) / "hf_cache"
        offline_path = "data/val-00000-of-00001.parquet"
        offline_manifest = {
            "file_count": 1, "total_bytes": 6, "paths": (offline_path,)
        }
        offline_cache = _shard_cache_dir(offline_root, offline_revision)
        offline_file = _shard_local_path(
            offline_cache, ValParquetShard(offline_path, 0, None)
        )
        offline_file.parent.mkdir(parents=True, exist_ok=True)
        offline_file.write_bytes(b"local!")
        offline_shards, offline_total = _query_local_val_parquet_shards(
            offline_revision, offline_root, offline_manifest
        )
        if (len(offline_shards) != 1 or offline_total != 6 or
                offline_shards[0].path != offline_path):
            raise AssertionError("offline pinned manifest did not use local shard metadata")
        offline_part = offline_file.with_suffix(offline_file.suffix + ".part")
        offline_part.write_bytes(b"x")
        try:
            _query_local_val_parquet_shards(
                offline_revision, offline_root, offline_manifest
            )
        except ValueError:
            pass
        else:
            raise AssertionError("offline cache accepted an unfinished part shard")

    # The exact-revision Hub metadata URL stays separate from argv. Signed
    # transfer locations are provided only through transient curl-config stdin.
    shard_url = _resolve_shard_url(
        pinned_revision, "data/val-00000-of-00013.parquet"
    )
    expected_shard_url = (
        "https://huggingface.co/datasets/lmms-lab-encoder/COCO-Caption/resolve/"
        "c3213b54e173ae86517d481de17f31439d6f8c72/"
        "data/val-00000-of-00013.parquet?download=true"
    )
    part_path = Path("runs/p4_warehouse/hf_cache/selftest/val.parquet.part")
    curl_cmd = _curl_download_command("curl.exe")
    curl_cmd_v4 = _curl_download_command("curl.exe", force_ipv4=True)
    curl_cfg = _curl_config(
        "https://signed.invalid/val.parquet?signature=synthetic-only",
        part_path, 12345,
    ).decode("utf-8")
    curl_cfg_v4 = _curl_config(
        "https://signed.invalid/val.parquet?signature=synthetic-only",
        part_path, 12345, force_ipv4=True,
    ).decode("utf-8")
    if (shard_url != expected_shard_url or
            "test-" in shard_url or curl_cmd != ["curl.exe", "--config", "-"] or
            curl_cmd_v4[-1] != "--ipv4" or
            "continue-at = \"-\"" not in curl_cfg or
            "retry-all-errors" not in curl_cfg or
            "max-filesize = 12345" not in curl_cfg or
            "--config" not in curl_cmd or "signed.invalid" in " ".join(curl_cmd) or
            "ipv4" not in curl_cfg_v4 or
            "HF_TOKEN" in " ".join(curl_cmd + curl_cmd_v4 + [curl_cfg, curl_cfg_v4]) or
            re.search(r"\bhf_[A-Za-z0-9]{20,}\b",
                      " ".join(curl_cmd + curl_cmd_v4 + [curl_cfg, curl_cfg_v4]),
                      re.IGNORECASE)):
        raise AssertionError("curl resume/transient-config/IPv4 construction changed")

    # Exercise the local PyArrow row iterator without requiring PyArrow or
    # network in this offline self-test.
    class FakeBatch:
        def __init__(self, rows):
            self.rows = rows
        def to_pylist(self):
            return self.rows

    class FakeSchema:
        names = ["question", "image", "answer", "id"]

    class FakeParquetFile:
        def __init__(self, path):
            opened.append(Path(path).name)
            self.schema_arrow = FakeSchema()
        def iter_batches(self, batch_size, columns=None):
            if batch_size != LOCAL_PARQUET_BATCH_ROWS:
                raise AssertionError("local parquet batch size changed")
            del columns
            yield FakeBatch([{"id": 31, "image": {"bytes": b"val"},
                              "answer": [], "question": "fixture"}])
            yield FakeBatch([{"id": 32, "image": {"bytes": b"val2"},
                              "answer": [], "question": "fixture"}])

    class FakeParquetModule:
        @staticmethod
        def ParquetFile(path):
            return FakeParquetFile(path)

    with tempfile.TemporaryDirectory(prefix="ama10_local_parquet_test_") as temp_dir:
        opened: list[str] = []
        val_paths = []
        for shard in selected_shards[:2]:
            local_path = Path(temp_dir) / PurePosixPath(shard.path).name
            local_path.write_bytes(b"synthetic parquet placeholder")
            val_paths.append(local_path)
        rows = list(_iter_local_parquet_rows(val_paths, FakeParquetModule))
        if (len(rows) != 4 or [row["id"] for row in rows] != [31, 32, 31, 32] or
                len(opened) != 2 or any("test-" in name for name in opened)):
            raise AssertionError("local parquet row iterator or val-only path flow failed")

    # Smoke validation reads only synthetic rows but exercises the same
    # schema/ID/caption/image checks used before the full corpus scan.
    image_buffer = io.BytesIO()
    Image.new("RGB", (3, 2), (20, 40, 60)).save(image_buffer, format="PNG")
    smoke_image = image_buffer.getvalue()
    smoke_rows = [
        {"question": "Describe the visible scene in this image.",
         "id": 100 + i, "image": {"bytes": smoke_image},
         "answer": [f"caption {i} reference {j}" for j in range(5 + (i % 2))]}
        for i in range(SMOKE_PREFLIGHT_ROWS)
    ]

    class FakeSmokeParquetFile:
        def __init__(self, rows, columns):
            self.rows = rows
            self.schema_arrow = FakeSmokeSchema(columns)
        def iter_batches(self, batch_size, columns=None):
            if batch_size != SMOKE_PREFLIGHT_ROWS:
                raise AssertionError("smoke preflight batch size changed")
            if columns != ["id", "image", "question"]:
                raise AssertionError("smoke preflight materialized answer values")
            yield FakeBatch([
                {key: row[key] for key in columns}
                for row in self.rows[:batch_size]
            ])

    class FakeStringType:
        def __str__(self):
            return "string"

    class FakeInt64Type:
        def __str__(self):
            return "int64"

    class FakeListStringType:
        value_type = FakeStringType()
        def __str__(self):
            return "list<item: string>"

    class FakeListIntType:
        value_type = FakeInt64Type()
        def __str__(self):
            return "list<item: int64>"

    class FakeSmokeSchema:
        def __init__(self, names):
            self.names = names
        def field(self, name):
            types = {
                "question": FakeStringType(),
                "id": FakeInt64Type(),
                "answer": FakeListStringType(),
                "image": SimpleNamespace(__str__=lambda _self: "struct<bytes: binary, path: string>"),
            }
            if name not in self.names:
                raise KeyError(name)
            if name == "answer" and FakeSmokeParquetModule.answer_type_is_invalid:
                return SimpleNamespace(type=FakeListIntType())
            return SimpleNamespace(type=types[name])

    class FakeSmokeParquetModule:
        rows = smoke_rows
        columns = ["question", "image", "answer", "id"]
        answer_type_is_invalid = False
        @classmethod
        def ParquetFile(cls, _path):
            return FakeSmokeParquetFile(cls.rows, cls.columns)

    smoke_count = _smoke_preflight_parquet(
        Path("synthetic-first-val-shard.parquet"), FakeSmokeParquetModule
    )
    if smoke_count != SMOKE_PREFLIGHT_ROWS:
        raise AssertionError("smoke preflight did not validate its bounded row sample")
    FakeSmokeParquetModule.rows = [dict(row) for row in smoke_rows]
    FakeSmokeParquetModule.rows[-1]["question"] = "A different question."
    try:
        _smoke_preflight_parquet(
            Path("synthetic-first-val-shard.parquet"), FakeSmokeParquetModule
        )
    except ValueError:
        pass
    else:
        raise AssertionError("smoke preflight accepted a changed source question")
    FakeSmokeParquetModule.rows = [
        {"question": "Describe the visible scene in this image.",
         "id": 101, "image": {"bytes": smoke_image},
         "answer": ["only four captions"] * 4}
    ]
    try:
        _smoke_preflight_parquet(
            Path("synthetic-first-val-shard.parquet"), FakeSmokeParquetModule
        )
    except ValueError:
        pass
    else:
        raise AssertionError("smoke preflight accepted a row without five captions")
    FakeSmokeParquetModule.rows = smoke_rows
    FakeSmokeParquetModule.columns = ["question", "image", "id"]
    try:
        _smoke_preflight_parquet(
            Path("synthetic-first-val-shard.parquet"), FakeSmokeParquetModule
        )
    except ValueError:
        pass
    else:
        raise AssertionError("smoke preflight accepted a missing answers column")
    FakeSmokeParquetModule.columns = ["question", "image", "answer", "id"]
    FakeSmokeParquetModule.answer_type_is_invalid = True
    try:
        _smoke_preflight_parquet(
            Path("synthetic-first-val-shard.parquet"), FakeSmokeParquetModule
        )
    except ValueError:
        pass
    else:
        raise AssertionError("smoke preflight accepted a non-list<string> answer field")
    FakeSmokeParquetModule.answer_type_is_invalid = False
    FakeSmokeParquetModule.rows = [
        {"question": "Describe the visible scene in this image.",
         "id": 101, "image": {"bytes": b"not an image"},
         "answer": ["caption"] * 5}
    ]
    try:
        _smoke_preflight_parquet(
            Path("synthetic-first-val-shard.parquet"), FakeSmokeParquetModule
        )
    except (OSError, ValueError):
        pass
    else:
        raise AssertionError("smoke preflight accepted an undecodable image")
    FakeSmokeParquetModule.rows = [
        {"question": "Describe the visible scene in this image.",
         "id": -1, "image": {"bytes": smoke_image},
         "answer": ["caption"] * 5}
    ]
    try:
        _smoke_preflight_parquet(
            Path("synthetic-first-val-shard.parquet"), FakeSmokeParquetModule
        )
    except ValueError:
        pass
    else:
        raise AssertionError("smoke preflight accepted an invalid stable ID")

    # Run the complete candidate scanner over a tiny synthetic fixture: a
    # prompt variation anywhere in valid rows must abort the whole scan.
    scan_images = []
    for color in ((40, 80, 120), (180, 90, 30), (10, 200, 70)):
        buffer = io.BytesIO()
        Image.new("RGB", (4, 3), color).save(buffer, format="PNG")
        scan_images.append(buffer.getvalue())
    scan_question = "Describe the visible scene in this synthetic fixture."
    scan_rows = [
        {"id": index + 1, "question": scan_question,
         "image": {"bytes": scan_images[index]},
         "answer": [f"synthetic reference {index}-{ref}"
                    for ref in range(5 + (index % 2))]}
        for index in range(3)
    ]
    scan_expected_ids = sorted(
        (row["id"] for row in scan_rows), key=stable_id_key
    )[:2]
    for row in scan_rows:
        if row["id"] == scan_expected_ids[0]:
            row["answer"] = [f"selected fixture zero {i}" for i in range(5)]
        elif row["id"] == scan_expected_ids[1]:
            row["answer"] = [f"selected fixture one {i}" for i in range(6)]
        else:
            row["answer"] = ["unselected fixture"] * (MAX_REF_COUNT + 1)

    class GuardedScanRow(dict):
        def __init__(self, values, selected_ids):
            super().__init__(values)
            self.selected_ids = selected_ids
        def __getitem__(self, key):
            if key == "answer" and dict.__getitem__(self, "id") not in self.selected_ids:
                raise AssertionError("unselected answer payload was materialized")
            return dict.__getitem__(self, key)

    scan_rows = [
        GuardedScanRow(row, set(scan_expected_ids)) for row in scan_rows
    ]
    unselected_scan_row = next(
        row for row in scan_rows if row["id"] not in set(scan_expected_ids)
    )
    # A label value on an unselected row must not change its split eligibility.
    unselected_scan_row["answer"] = ["unselected fixture"] * (MAX_REF_COUNT + 1)

    class FakeScanParquetFile:
        schema_arrow = SimpleNamespace(names=["question", "image", "answer", "id"])
        rows = scan_rows
        def iter_batches(self, batch_size, columns=None):
            if batch_size != LOCAL_PARQUET_BATCH_ROWS:
                raise AssertionError("candidate scan batch size changed")
            if columns != ["id", "image", "question"]:
                raise AssertionError("selection scan attempted to read caption labels")
            yield FakeBatch([
                {key: row[key] for key in columns}
                for row in self.rows
            ])

    class FakeScanParquetModule:
        @staticmethod
        def ParquetFile(_path):
            return FakeScanParquetFile()

    class FakeScanField:
        def __init__(self, name):
            self.name = name
        def isin(self, values):
            return (self.name, frozenset(values))

    class FakeCaptionScanner:
        def __init__(self, rows):
            self.rows = rows
        def to_batches(self):
            yield FakeBatch(self.rows)

    class FakeCaptionDataset:
        def scanner(self, columns, filter, batch_size):
            if columns != ["id", "answer"] or batch_size != LOCAL_PARQUET_BATCH_ROWS:
                raise AssertionError("caption scanner projection/batch size changed")
            field_name, selected = filter
            if field_name != "id":
                raise AssertionError("caption scanner is not filtered by stable ID")
            output_rows = []
            for row in FakeScanParquetFile.rows:
                if row["id"] in selected:
                    FakeScanDatasetModule.materialized_answer_ids.append(row["id"])
                    output_rows.append({key: row[key] for key in columns})
            return FakeCaptionScanner(output_rows)

    class FakeScanDatasetModule:
        materialized_answer_ids = []
        @staticmethod
        def field(name):
            return FakeScanField(name)
        @staticmethod
        def dataset(paths, format):
            if len(paths) != 1 or format != "parquet":
                raise AssertionError("caption scan used an unexpected source set")
            return FakeCaptionDataset()

    with tempfile.TemporaryDirectory(prefix="ama10_question_scan_test_") as temp_dir:
        scan_path = Path(temp_dir) / "val.parquet"
        scan_path.write_bytes(b"synthetic parquet placeholder")
        scan_dev, scan_final, scan_stats = _gather_candidates(
            "1" * 40, Path("unused-v224.bin"), [scan_path], FakeScanParquetModule,
            dataset_module=FakeScanDatasetModule,
            train_signature_reader=lambda _path: ([], [], "0" * 64),
            dev_count=1, final_test_count=1,
        )
        if ([scan_dev[0][0], scan_final[0][0]] != scan_expected_ids or
                scan_stats.get("source_question") != scan_question or
                set(FakeScanDatasetModule.materialized_answer_ids) !=
                set(scan_expected_ids)):
            raise AssertionError("candidate scan did not preserve the canonical prompt")
        selected_by_id = {row["id"]: tuple(_pack_ref(x) for x in row["answer"])
                          for row in scan_rows if row["id"] in set(scan_expected_ids)}
        for record in scan_dev + scan_final:
            if record[2] != selected_by_id[record[0]]:
                raise AssertionError("selected IDs were paired with different answer rows")
        if {len(record[2]) for record in scan_dev + scan_final} != {5, 6}:
            raise AssertionError("selected caption records did not retain 5 and 6 references")
        changed_question_rows = [dict(row) for row in scan_rows]
        changed_question_rows[-1]["question"] = "A different valid prompt."
        FakeScanParquetFile.rows = changed_question_rows
        try:
            _gather_candidates(
                "1" * 40, Path("unused-v224.bin"), [scan_path], FakeScanParquetModule,
                dataset_module=FakeScanDatasetModule,
                train_signature_reader=lambda _path: ([], [], "0" * 64),
                dev_count=1, final_test_count=1,
            )
        except ValueError:
            pass
        else:
            raise AssertionError("full candidate scan accepted a prompt variation")

    # Simulate a failed first-family transfer and an IPv4 resume. The injected
    # runner writes only synthetic bytes and performs no network access.
    resume_bytes = b"abcdef"
    resume_shard = ValParquetShard(
        "data/val-00000-of-00013.parquet", len(resume_bytes),
        hashlib.sha256(resume_bytes).hexdigest(),
    )
    with tempfile.TemporaryDirectory(prefix="ama10_curl_resume_test_") as temp_dir:
        cache_root = Path(temp_dir) / "hf_cache"
        cache_dir = _shard_cache_dir(cache_root, pinned_revision)
        resume_target = _shard_local_path(cache_dir, resume_shard)
        resume_part = resume_target.with_suffix(resume_target.suffix + ".part")
        resume_part.parent.mkdir(parents=True)
        resume_part.write_bytes(b"ab")
        resume_calls = []

        def fake_curl_runner(command, **kwargs):
            resume_calls.append((command, kwargs.get("input", b"")))
            config_text = kwargs.get("input", b"").decode("utf-8")
            if "output = " not in config_text or "signed.invalid" not in config_text or \
                    "HF_TOKEN" in config_text:
                raise AssertionError("fake curl lacked ephemeral config or exposed a token")
            output_path = resume_part
            if "--ipv4" in command:
                if output_path.read_bytes() != b"abcd":
                    raise AssertionError("IPv4 fallback did not resume the existing .part")
                with output_path.open("ab") as f:
                    f.write(b"ef")
                return SimpleNamespace(returncode=0)
            with output_path.open("ab") as f:
                f.write(b"cd")
            return SimpleNamespace(returncode=56)

        local_shards = _download_val_parquet_shards(
            [resume_shard], pinned_revision, cache_root,
            curl_executable="curl.exe", runner=fake_curl_runner,
            curl_version_check=lambda _exe: None,
            transfer_url_resolver=lambda _revision, _shard:
                "https://signed.invalid/val.parquet?signature=synthetic-only",
        )
        if (len(resume_calls) != 2 or "--ipv4" not in resume_calls[1][0] or
                local_shards != [resume_target] or
                resume_target.read_bytes() != resume_bytes or resume_part.exists()):
            raise AssertionError("synthetic resumable shard download/finalize failed")

    with tempfile.TemporaryDirectory(prefix="ama10_short_part_preserve_test_") as temp_dir:
        cache_root = Path(temp_dir) / "hf_cache"
        cache_dir = _shard_cache_dir(cache_root, pinned_revision)
        target = _shard_local_path(cache_dir, resume_shard)
        part = target.with_suffix(target.suffix + ".part")
        part.parent.mkdir(parents=True)
        part.write_bytes(b"ab")

        def short_curl_runner(command, **_kwargs):
            if "--ipv4" not in command:
                with part.open("ab") as f:
                    f.write(b"cd")
            return SimpleNamespace(returncode=56)

        try:
            _download_val_parquet_shards(
                [resume_shard], pinned_revision, cache_root,
                curl_executable="curl.exe", runner=short_curl_runner,
                transfer_url_resolver=lambda _revision, _shard:
                    "https://signed.invalid/val.parquet?signature=synthetic-only",
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError("failed short transfer unexpectedly finalized")
        if target.exists() or not part.exists() or part.read_bytes() != b"abcd":
            raise AssertionError("short failed transfer did not preserve resumable bytes")

    # A complete stale .part with a bad LFS hash is discarded and fetched
    # again once; a second complete hash failure stops and removes the bad part.
    expected_payload = b"abcdef"
    expected_shard = ValParquetShard(
        "data/val-00000-of-00013.parquet", len(expected_payload),
        hashlib.sha256(expected_payload).hexdigest(),
    )
    with tempfile.TemporaryDirectory(prefix="ama10_bad_part_retry_test_") as temp_dir:
        cache_root = Path(temp_dir) / "hf_cache"
        cache_dir = _shard_cache_dir(cache_root, pinned_revision)
        target = _shard_local_path(cache_dir, expected_shard)
        part = target.with_suffix(target.suffix + ".part")
        part.parent.mkdir(parents=True)
        part.write_bytes(b"xxxxxx")
        calls = []

        def repair_curl_runner(command, **kwargs):
            calls.append(command)
            if part.exists():
                raise AssertionError("bad full .part was not discarded before re-download")
            part.write_bytes(expected_payload)
            return SimpleNamespace(returncode=0)

        repaired = _download_val_parquet_shards(
            [expected_shard], pinned_revision, cache_root,
            curl_executable="curl.exe", runner=repair_curl_runner,
            transfer_url_resolver=lambda _revision, _shard:
                "https://signed.invalid/val.parquet?signature=synthetic-only",
        )
        if len(calls) != 1 or repaired != [target] or target.read_bytes() != expected_payload:
            raise AssertionError("full corrupt .part was not repaired atomically")

    with tempfile.TemporaryDirectory(prefix="ama10_bad_hash_limit_test_") as temp_dir:
        cache_root = Path(temp_dir) / "hf_cache"
        cache_dir = _shard_cache_dir(cache_root, pinned_revision)
        target = _shard_local_path(cache_dir, expected_shard)
        part = target.with_suffix(target.suffix + ".part")
        part.parent.mkdir(parents=True)
        calls = []

        def always_bad_curl_runner(_command, **_kwargs):
            calls.append(1)
            part.write_bytes(b"badbad")
            return SimpleNamespace(returncode=0)

        try:
            _download_val_parquet_shards(
                [expected_shard], pinned_revision, cache_root,
                curl_executable="curl.exe", runner=always_bad_curl_runner,
                transfer_url_resolver=lambda _revision, _shard:
                    "https://signed.invalid/val.parquet?signature=synthetic-only",
            )
        except ValueError:
            pass
        else:
            raise AssertionError("bad full shard was downloaded more than once")
        if len(calls) != 2 or part.exists() or target.exists():
            raise AssertionError("bad full .part retry limit/cleanup changed")

    # Cache cap + a full-corpus temporary margin + pack + sidecar fit exactly
    # at the boundary and fail one byte above it, without touching disk.
    cache_cap, part_margin, pack_sidecar, reserve = _build_peak_reserve(parquet_total)
    if (cache_cap != parquet_total + HF_CACHE_METADATA_RESERVE_BYTES or
            part_margin != parquet_total or pack_sidecar != _expected_pack_bytes() or
            reserve != cache_cap + part_margin + pack_sidecar):
        raise AssertionError("streaming storage reserve components do not add up")
    _require_budget(MAX_RUNS_BYTES - reserve, reserve)
    try:
        _require_budget(MAX_RUNS_BYTES - reserve + 1, reserve)
    except ValueError:
        pass
    else:
        raise AssertionError("100 GB cache/temporary/pack budget overflow was accepted")
    print("[C2EV-SELF-TEST] PASS authorized revision, stable SHA256 split, selected-only captions, canonical source question/hash, exact+pHash dedup, V224 train-only read, roles, pinned parquet metadata, cache/temp/pack 100 GB boundary")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run offline local checks only")
    parser.add_argument("--offline-cache-only", action="store_true",
                        help="use only the complete pinned local val-shard cache")
    parser.add_argument("--revision", help=(
        "exact authorized COCO val commit SHA "
        f"({AUTHORIZED_DATASET_REVISION})"
    ))
    parser.add_argument("--train-pack", type=Path, default=V224_PATH)
    parser.add_argument("--output", type=Path, default=OUT_PATH)
    args = parser.parse_args()
    if args.self_test:
        _self_test()
        return 0
    revision = _validate_revision(args.revision)
    if args.train_pack.resolve() == args.output.resolve():
        raise ValueError("C2EV output must be separate from the V224 training pack")
    if not args.output.resolve().is_relative_to(RUNS_DIR.resolve()):
        raise ValueError("C2EV output must remain under runs/ to enforce the storage budget")
    sidecar = args.output.with_suffix(args.output.suffix + ".json")
    if args.output.exists():
        manifest = _validate_existing(args.output, sidecar, revision)
        print(f"[C2EV] already validated {manifest['dev_count']} dev + "
              f"{manifest['final_test_count']} sealed final-test records; "
              f"pack_sha256={manifest['pack_sha256']}", flush=True)
        return 0
    cache_root = _configure_hf_cache()
    parquet_module = _load_pyarrow_parquet()
    dataset_module = _load_pyarrow_dataset()
    if args.offline_cache_only:
        val_shards, val_parquet_bytes = _query_local_val_parquet_shards(
            revision, cache_root
        )
    else:
        val_shards, val_parquet_bytes = _query_val_parquet_shards(revision)
    val_file_count = len(val_shards)
    cache_cap, part_reserve, pack_reserve, peak_reserve = _build_peak_reserve(val_parquet_bytes)
    current_bytes = _runs_bytes()
    _require_budget(current_bytes, peak_reserve)
    print(
        f"[C2EV] storage preflight current={current_bytes} B, "
        f"cache_cap={cache_cap} B, part_reserve={part_reserve} B, "
        f"pack+sidecar={pack_reserve} B, peak_bound={current_bytes + peak_reserve}/"
        f"{MAX_RUNS_BYTES} B; val_parquets={val_file_count}, "
        f"val_bytes={val_parquet_bytes}, hf_cache={cache_root}",
        flush=True,
    )
    if args.offline_cache_only:
        cache_dir = _shard_cache_dir(cache_root, revision)
        first_shard_paths = [_shard_local_path(cache_dir, val_shards[0])]
        _verify_shard_file(first_shard_paths[0], val_shards[0])
    else:
        first_shard_paths = _download_val_parquet_shards(
            val_shards[:1], revision, cache_root
        )
    smoke_rows = _smoke_preflight_parquet(first_shard_paths[0], parquet_module)
    print(f"[C2EV] first val shard schema+row smoke preflight passed ({smoke_rows} rows)",
          flush=True)
    if args.offline_cache_only:
        remaining_paths = [
            _shard_local_path(cache_dir, shard) for shard in val_shards[1:]
        ]
        for shard, path in zip(val_shards[1:], remaining_paths):
            _verify_shard_file(path, shard)
    else:
        remaining_paths = (_download_val_parquet_shards(
            val_shards[1:], revision, cache_root
        ) if len(val_shards) > 1 else [])
    local_parquet_paths = first_shard_paths + remaining_paths
    dev_records, test_records, stats = _gather_candidates(
        revision, args.train_pack, local_parquet_paths, parquet_module,
        dataset_module=dataset_module,
    )
    body_sha = hashlib.sha256(_record_body(dev_records + test_records)).hexdigest()
    footer = _make_footer(revision, stats["train_v224_train_block_sha256"],
        stats["source_question"],
        stats["source_rows_scanned"], stats["eligible_after_train_dedup"],
        stats["train_exact_rgb_rejects"], stats["train_phash_hamming_le4_rejects"],
        stats["source_duplicate_ids"], stats["source_duplicate_rgb"],
        stats["invalid_source_rows"], val_file_count, val_parquet_bytes,
        dev_records, test_records, body_sha)
    pack_sha = _write_pack_atomic(args.output, sidecar, dev_records, test_records, footer)
    print(f"[C2EV] wrote {args.output}: dev={len(dev_records)} sealed_final_test={len(test_records)} "
          f"exact_rejects={stats['train_exact_rgb_rejects']} "
          f"phash_le4_rejects={stats['train_phash_hamming_le4_rejects']} "
          f"pack_sha256={pack_sha}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
