"""Expand V224 training data with pinned, train-only image-caption sources.

The 400 held-out records are copied byte-for-byte. Pack and manifest changes are
committed together through a hash-verified journal so interrupted commits can
finish or restore the prior pair. A fixed 100 GB decimal budget includes the
staged pack and transaction metadata at peak.
"""
import argparse
import hashlib
import io
import json
import os
import re
import secrets
import stat
import struct
import sys
import tempfile
from pathlib import Path

from PIL import Image


OUT_PATH = Path("runs/multimodal_prod/vision_flickr224.bin")
MANIFEST_PATH = Path("runs/multimodal_prod/vision_caption_expansion.json")
RUNS_PATH = Path("runs")
BASE_TRAIN = 3200
EXPECTED_TEST = 400
TARGET_FLICKR_TRAIN = 6000
TARGET_CC3M_TRAIN = 6000
TARGET_TRAIN = TARGET_FLICKR_TRAIN + TARGET_CC3M_TRAIN
IMAGE_H = 224
IMAGE_W = 224
CAP_LEN = 128
HEADER_BYTES = 24
PIXEL_BYTES = IMAGE_H * IMAGE_W * 3
RECORD_BYTES = PIXEL_BYTES + CAP_LEN
RUNS_BUDGET_BYTES = 100_000_000_000  # 100 GB, decimal.
MANIFEST_MAX_BYTES = 16 * 1024
JOURNAL_MAX_BYTES = 16 * 1024
REVISION_RE = re.compile(r"^[0-9a-fA-F]{40}$")
TXN_ID_RE = re.compile(r"^[0-9a-f]{24}$")
HELDOUT_ROLE = "development_diagnostic_only"


class SimulatedCrash(RuntimeError):
    """Used only by the offline transaction self-test."""


def _sha256_file(path, chunk_bytes=4 * 1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as src:
        while True:
            block = src.read(chunk_bytes)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _sha256_stream(stream, count):
    digest = hashlib.sha256()
    remaining = count
    while remaining:
        block = stream.read(min(4 * 1024 * 1024, remaining))
        if not block:
            raise EOFError(f"file ended with {remaining} bytes left")
        digest.update(block)
        remaining -= len(block)
    return digest.hexdigest()


def _row_image(row):
    value = None
    for key in ("image", "jpg", "jpeg", "png"):
        if row.get(key) is not None:
            value = row[key]
            break
    if value is None:
        raise ValueError("dataset row has no image field")

    if isinstance(value, Image.Image):
        img = value
    elif isinstance(value, dict):
        raw = value.get("bytes")
        path = value.get("path")
        if raw is not None:
            img = Image.open(io.BytesIO(raw))
        elif path:
            img = Image.open(path)
        else:
            raise ValueError("image mapping has neither bytes nor path")
    elif isinstance(value, (bytes, bytearray, memoryview)):
        img = Image.open(io.BytesIO(value))
    else:
        raise TypeError(f"unsupported image value: {type(value).__name__}")
    return img.convert("RGB").resize((IMAGE_W, IMAGE_H), Image.Resampling.BICUBIC)


def _row_caption(row, keys):
    value = None
    for key in keys:
        candidate = row.get(key)
        if isinstance(candidate, (list, tuple)):
            candidate = next((item for item in candidate if item), None)
        if candidate:
            value = candidate
            break
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if not isinstance(value, str):
        return None
    return " ".join(value.split())


def _pack_caption(text, min_chars=1):
    if not text or len(text) < min_chars or len(text) > 1000:
        return None
    if "\x00" in text:
        raise ValueError("caption contains embedded NUL")
    raw = text.encode("utf-8", errors="replace")[: CAP_LEN - 1]
    while raw:
        try:
            raw.decode("utf-8")
            break
        except UnicodeDecodeError as exc:
            raw = raw[: exc.start]
    if not raw:
        return None
    return raw + b"\x00" * (CAP_LEN - len(raw))


def _copy_exact(src, dst, count):
    remaining = count
    while remaining:
        chunk = src.read(min(4 * 1024 * 1024, remaining))
        if not chunk:
            raise EOFError(f"source ended with {remaining} bytes left")
        dst.write(chunk)
        remaining -= len(chunk)


def _header(path):
    with Path(path).open("rb") as src:
        raw = src.read(HEADER_BYTES)
    if len(raw) != HEADER_BYTES:
        raise ValueError("V224 header is truncated")
    values = struct.unpack("<4s5I", raw)
    magic, n_train, n_test, height, width, cap_len = values
    if magic != b"V224" or (height, width, cap_len) != (IMAGE_H, IMAGE_W, CAP_LEN):
        raise ValueError(f"unexpected V224 header: {values}")
    return n_train, n_test, height, width, cap_len


def _record_file_size(n_train, n_test):
    if n_train < 0 or n_test < 0:
        raise ValueError("negative V224 record count")
    return HEADER_BYTES + (n_train + n_test) * RECORD_BYTES


def _read_and_validate_source(path=OUT_PATH):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    n_train, n_test, _, _, _ = _header(path)
    if n_train != BASE_TRAIN or n_test != EXPECTED_TEST:
        raise ValueError(
            f"expected the original {BASE_TRAIN}+{EXPECTED_TEST} pack; found {n_train}+{n_test}"
        )
    expected_size = _record_file_size(n_train, n_test)
    if path.stat().st_size != expected_size:
        raise ValueError("V224 file size does not match its header")

    known_hashes = set()
    with path.open("rb") as src:
        src.seek(HEADER_BYTES)
        for _ in range(n_train + n_test):
            rgb = src.read(PIXEL_BYTES)
            cap = src.read(CAP_LEN)
            if len(rgb) != PIXEL_BYTES or len(cap) != CAP_LEN:
                raise EOFError("V224 record is truncated")
            known_hashes.add(hashlib.sha256(rgb).digest())
        src.seek(HEADER_BYTES + n_train * RECORD_BYTES)
        test_blob = src.read(n_test * RECORD_BYTES)
    if len(test_blob) != n_test * RECORD_BYTES:
        raise EOFError("V224 held-out block is truncated")
    return n_train, n_test, known_hashes, test_blob


def _validate_pack_manifest(pack_path, manifest_path, expected_train=None, expected_test=None):
    pack_path = Path(pack_path)
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    n_train, n_test, height, width, cap_len = _header(pack_path)
    if manifest.get("format") != "V224":
        raise ValueError("manifest format is not V224")
    heldout_role = manifest.get("heldout_role", HELDOUT_ROLE)
    if heldout_role != HELDOUT_ROLE:
        raise ValueError("the existing Flickr held-out split is diagnostic-only, not a final blind test")
    manifest.setdefault("heldout_role", HELDOUT_ROLE)
    if manifest.get("train_count") != n_train or manifest.get("test_count") != n_test:
        raise ValueError("V224 header counts do not match the manifest")
    if expected_train is not None and n_train != expected_train:
        raise ValueError(f"expected {expected_train} training records; found {n_train}")
    if expected_test is not None and n_test != expected_test:
        raise ValueError(f"expected {expected_test} held-out records; found {n_test}")
    expected_size = HEADER_BYTES + (n_train + n_test) * (height * width * 3 + cap_len)
    if pack_path.stat().st_size != expected_size:
        raise ValueError("V224 file size does not match its header")
    heldout_offset = HEADER_BYTES + n_train * RECORD_BYTES
    with pack_path.open("rb") as src:
        src.seek(heldout_offset)
        heldout_hash = _sha256_stream(src, n_test * RECORD_BYTES)
    if manifest.get("heldout_records_sha256") != heldout_hash:
        raise ValueError("held-out V224 records do not match the manifest")
    pack_hash = manifest.get("pack_sha256")
    if pack_hash is not None and (not isinstance(pack_hash, str) or _sha256_file(pack_path) != pack_hash):
        raise ValueError("V224 pack SHA256 does not match the manifest")
    return manifest


def _validate_expanded_pack(pack_path=OUT_PATH, manifest_path=MANIFEST_PATH,
                            expected_train=TARGET_TRAIN, expected_test=EXPECTED_TEST):
    return _validate_pack_manifest(pack_path, manifest_path, expected_train, expected_test)


def _runs_bytes(root=RUNS_PATH):
    root = Path(root)
    if not root.exists():
        return 0
    total = 0
    for base, dirs, files in os.walk(root, followlinks=False):
        base_path = Path(base)
        dirs[:] = [name for name in dirs if not (base_path / name).is_symlink()]
        for name in files:
            file_path = base_path / name
            try:
                info = file_path.lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode):
                total += info.st_size
    return total


def _budget_required_bytes(current_runs_bytes, staged_pack_bytes,
                           staged_manifest_bytes=MANIFEST_MAX_BYTES,
                           journal_bytes=JOURNAL_MAX_BYTES):
    if min(current_runs_bytes, staged_pack_bytes, staged_manifest_bytes, journal_bytes) < 0:
        raise ValueError("budget sizes must be non-negative")
    # During journal replacement, old and .new journal coexist. Prior pack and
    # manifest move to same-directory backups, so they add no bytes at peak.
    return current_runs_bytes + staged_pack_bytes + staged_manifest_bytes + 2 * journal_bytes


def _preflight_budget(current_runs_bytes, staged_pack_bytes,
                      staged_manifest_bytes=MANIFEST_MAX_BYTES,
                      journal_bytes=JOURNAL_MAX_BYTES):
    required = _budget_required_bytes(current_runs_bytes, staged_pack_bytes,
                                      staged_manifest_bytes, journal_bytes)
    if required > RUNS_BUDGET_BYTES:
        raise OSError(
            f"runs/ peak would be {required} bytes, above the {RUNS_BUDGET_BYTES}-byte limit"
        )
    return required


def _sync_file(path):
    with Path(path).open("rb") as src:
        os.fsync(src.fileno())


def _sync_dir(path):
    # Directory fsync is available on POSIX; Windows may not expose it.
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _journal_path(pack_path):
    pack_path = Path(pack_path)
    return pack_path.with_name(pack_path.name + ".txn.json")


def _txn_paths(pack_path, manifest_path, txn_id):
    pack_path = Path(pack_path)
    manifest_path = Path(manifest_path)
    parent = pack_path.parent
    return {
        "stage_pack": parent / f".{pack_path.name}.{txn_id}.new",
        "stage_manifest": parent / f".{manifest_path.name}.{txn_id}.new",
        "backup_pack": parent / f".{pack_path.name}.{txn_id}.old",
        "backup_manifest": parent / f".{manifest_path.name}.{txn_id}.old",
        "journal_tmp": parent / f".{pack_path.name}.{txn_id}.journal-new",
    }


def _safe_hash(path):
    path = Path(path)
    if not path.exists():
        return None
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"transaction path is not a regular file: {path.name}")
    return _sha256_file(path)


def _atomic_write_json(path, obj, temp_path=None, max_bytes=JOURNAL_MAX_BYTES):
    path = Path(path)
    temp_path = Path(temp_path) if temp_path else path.with_name(path.name + ".new")
    raw = (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    if len(raw) > max_bytes:
        raise ValueError(f"JSON metadata exceeds {max_bytes} bytes")
    with temp_path.open("wb") as dst:
        dst.write(raw)
        dst.flush()
        os.fsync(dst.fileno())
    os.replace(temp_path, path)
    _sync_dir(path.parent)
    return len(raw)


def _journal_data(pack_path, manifest_path, txn_id):
    path = _journal_path(pack_path)
    if not path.exists():
        return None
    journal = json.loads(path.read_text(encoding="utf-8"))
    if journal.get("format") != "V224-TXN-1" or journal.get("txn_id") != txn_id:
        raise ValueError("transaction journal identity is invalid")
    if not TXN_ID_RE.fullmatch(txn_id):
        raise ValueError("transaction id is invalid")
    for key in ("old_pack_sha256", "new_pack_sha256", "new_manifest_sha256"):
        value = journal.get(key)
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError(f"transaction journal has invalid {key}")
    old_manifest = journal.get("old_manifest_sha256")
    if old_manifest is not None and (not isinstance(old_manifest, str) or
                                     not re.fullmatch(r"[0-9a-f]{64}", old_manifest)):
        raise ValueError("transaction journal has invalid old_manifest_sha256")
    return journal


def _journal_matches_pair(pack_path, manifest_path, journal):
    return (
        _safe_hash(pack_path) == journal["new_pack_sha256"] and
        _safe_hash(manifest_path) == journal["new_manifest_sha256"]
    )


def _cleanup_transaction(pack_path, manifest_path, txn_id):
    artifacts = _txn_paths(pack_path, manifest_path, txn_id)
    for key in ("stage_pack", "stage_manifest", "backup_pack", "backup_manifest", "journal_tmp"):
        artifacts[key].unlink(missing_ok=True)
    _journal_path(pack_path).unlink(missing_ok=True)
    _sync_dir(Path(pack_path).parent)


def _recover_transaction(pack_path=OUT_PATH, manifest_path=MANIFEST_PATH):
    pack_path = Path(pack_path)
    manifest_path = Path(manifest_path)
    journal_path = _journal_path(pack_path)
    if not journal_path.exists():
        return "none"
    journal = json.loads(journal_path.read_text(encoding="utf-8"))
    txn_id = journal.get("txn_id")
    if not isinstance(txn_id, str) or not TXN_ID_RE.fullmatch(txn_id):
        raise ValueError("refusing to recover an invalid V224 transaction journal")
    journal = _journal_data(pack_path, manifest_path, txn_id)
    paths = _txn_paths(pack_path, manifest_path, txn_id)

    def matches(path, digest):
        if digest is None:
            return not path.exists()
        return _safe_hash(path) == digest

    # Finish only when both new files still exist either at their destinations
    # or in staging. Each rename is individually atomic and replayable.
    can_finish = (
        matches(pack_path, journal["new_pack_sha256"]) or
        matches(paths["stage_pack"], journal["new_pack_sha256"])
    ) and (
        matches(manifest_path, journal["new_manifest_sha256"]) or
        matches(paths["stage_manifest"], journal["new_manifest_sha256"])
    )
    if can_finish:
        for target, staged, backup, old_digest, new_digest in (
            (pack_path, paths["stage_pack"], paths["backup_pack"],
             journal["old_pack_sha256"], journal["new_pack_sha256"]),
            (manifest_path, paths["stage_manifest"], paths["backup_manifest"],
             journal["old_manifest_sha256"], journal["new_manifest_sha256"]),
        ):
            if matches(target, new_digest):
                continue
            if not matches(staged, new_digest):
                raise ValueError("transaction lost a staged V224 file; refusing to overwrite")
            if target.exists():
                if not matches(target, old_digest):
                    raise ValueError("transaction destination has an unknown hash; refusing to overwrite")
                if backup.exists():
                    if not matches(backup, old_digest):
                        raise ValueError("transaction backup hash is invalid")
                    target.unlink()
                else:
                    os.replace(target, backup)
            os.replace(staged, target)
            _sync_dir(target.parent)
        try:
            _validate_pack_manifest(pack_path, manifest_path)
        except Exception:
            # A staged pair that hashes correctly but fails format validation
            # cannot be committed; use intact old files if they are available.
            return _rollback_transaction(pack_path, manifest_path, journal, paths, txn_id)
        _cleanup_transaction(pack_path, manifest_path, txn_id)
        return "finished"

    return _rollback_transaction(pack_path, manifest_path, journal, paths, txn_id)


def _rollback_transaction(pack_path, manifest_path, journal, paths, txn_id):
    def old_available(target, backup, digest):
        if digest is None:
            return not target.exists() or _safe_hash(target) == journal.get("new_manifest_sha256")
        return _safe_hash(target) == digest or _safe_hash(backup) == digest

    if not old_available(pack_path, paths["backup_pack"], journal["old_pack_sha256"]):
        raise ValueError("old V224 pack is unavailable; refusing unsafe recovery")
    if not old_available(manifest_path, paths["backup_manifest"], journal["old_manifest_sha256"]):
        raise ValueError("old V224 manifest is unavailable; refusing unsafe recovery")

    for target, backup, old_digest, new_digest in (
        (pack_path, paths["backup_pack"], journal["old_pack_sha256"], journal["new_pack_sha256"]),
        (manifest_path, paths["backup_manifest"], journal["old_manifest_sha256"], journal["new_manifest_sha256"]),
    ):
        if old_digest is None:
            if target.exists():
                if _safe_hash(target) != new_digest:
                    raise ValueError("unexpected V224 manifest during rollback")
                target.unlink()
            continue
        if _safe_hash(target) == old_digest:
            continue
        if _safe_hash(backup) != old_digest:
            raise ValueError("V224 rollback backup is missing or corrupt")
        if target.exists():
            if _safe_hash(target) != new_digest:
                raise ValueError("unexpected V224 target during rollback")
            target.unlink()
        os.replace(backup, target)
        _sync_dir(target.parent)

    if _safe_hash(pack_path) != journal["old_pack_sha256"]:
        raise ValueError("V224 pack rollback verification failed")
    if journal["old_manifest_sha256"] is not None and \
            _safe_hash(manifest_path) != journal["old_manifest_sha256"]:
        raise ValueError("V224 manifest rollback verification failed")
    _cleanup_transaction(pack_path, manifest_path, txn_id)
    return "rolled_back"


def _commit_pair(staged_pack, staged_manifest, pack_path=OUT_PATH,
                 manifest_path=MANIFEST_PATH, fault_after=None):
    staged_pack = Path(staged_pack)
    staged_manifest = Path(staged_manifest)
    pack_path = Path(pack_path)
    manifest_path = Path(manifest_path)
    if staged_pack.parent.resolve() != pack_path.parent.resolve() or \
            staged_manifest.parent.resolve() != manifest_path.parent.resolve() or \
            pack_path.parent.resolve() != manifest_path.parent.resolve():
        raise ValueError("V224 transaction files must share the output directory")
    _validate_pack_manifest(staged_pack, staged_manifest)
    txn_id = secrets.token_hex(12)
    paths = _txn_paths(pack_path, manifest_path, txn_id)
    for path in paths.values():
        if path.exists():
            raise FileExistsError(path)
    journal_path = _journal_path(pack_path)
    if journal_path.exists():
        _recover_transaction(pack_path, manifest_path)
        if journal_path.exists():
            raise RuntimeError("an earlier V224 transaction is still unresolved")

    new_pack_hash = _sha256_file(staged_pack)
    new_manifest_hash = _sha256_file(staged_manifest)
    old_pack_hash = _safe_hash(pack_path)
    old_manifest_hash = _safe_hash(manifest_path)
    if old_pack_hash is None:
        raise FileNotFoundError("an existing V224 pack is required for transactional replacement")

    os.replace(staged_pack, paths["stage_pack"])
    os.replace(staged_manifest, paths["stage_manifest"])
    journal = {
        "format": "V224-TXN-1",
        "txn_id": txn_id,
        "old_pack_sha256": old_pack_hash,
        "old_manifest_sha256": old_manifest_hash,
        "new_pack_sha256": new_pack_hash,
        "new_manifest_sha256": new_manifest_hash,
    }
    journal_bytes = _atomic_write_json(journal_path, journal, paths["journal_tmp"])
    if journal_bytes > JOURNAL_MAX_BYTES:
        raise ValueError("V224 transaction journal exceeds its preflight size bound")
    _sync_dir(pack_path.parent)
    if fault_after == "journal":
        raise SimulatedCrash("after journal")

    if pack_path.exists():
        os.replace(pack_path, paths["backup_pack"])
        _sync_dir(pack_path.parent)
    if fault_after == "backup_pack":
        raise SimulatedCrash("after pack backup")

    if manifest_path.exists():
        os.replace(manifest_path, paths["backup_manifest"])
        _sync_dir(manifest_path.parent)
    if fault_after == "backup_manifest":
        raise SimulatedCrash("after manifest backup")

    os.replace(paths["stage_pack"], pack_path)
    _sync_dir(pack_path.parent)
    if fault_after == "install_pack":
        raise SimulatedCrash("after pack install")

    os.replace(paths["stage_manifest"], manifest_path)
    _sync_dir(manifest_path.parent)
    if fault_after == "install_manifest":
        raise SimulatedCrash("after manifest install")

    _validate_pack_manifest(pack_path, manifest_path)
    _cleanup_transaction(pack_path, manifest_path, txn_id)


def _validate_revision(dataset_name, revision):
    if not isinstance(revision, str) or not REVISION_RE.fullmatch(revision):
        raise ValueError(
            f"{dataset_name} revision must be a pinned 40-character commit SHA"
        )
    return revision.lower()


def _load_train_stream(dataset_name, revision):
    from datasets import load_dataset

    return load_dataset(dataset_name, split="train", streaming=True, revision=revision)


def _new_stage_path(parent, prefix, suffix):
    fd, name = tempfile.mkstemp(prefix=prefix, suffix=suffix, dir=parent)
    os.close(fd)
    return Path(name)


def _source_stats():
    return {
        "rows_seen": 0,
        "images_added": 0,
        "duplicate_images_skipped": 0,
        "filtered_caption_rows": 0,
        "malformed_rows": 0,
        "malformed_errors": {},
    }


def _record_malformed(stats, exc):
    stats["malformed_rows"] += 1
    name = type(exc).__name__
    stats["malformed_errors"][name] = stats["malformed_errors"].get(name, 0) + 1


def _build_expanded_pack(pack_path, out_path, n_train, n_test, known_hashes,
                         test_blob, flickr_revision, cc3m_revision):
    needed_flickr = TARGET_FLICKR_TRAIN - n_train
    if needed_flickr < 0:
        raise ValueError("existing training set is already larger than the Flickr target")
    flickr_stats = _source_stats()
    cc3m_stats = _source_stats()
    flickr_added = 0
    cc3m_added = 0

    with Path(pack_path).open("rb") as src, Path(out_path).open("wb") as dst:
        dst.write(b"\x00" * HEADER_BYTES)
        src.seek(HEADER_BYTES)
        _copy_exact(src, dst, n_train * RECORD_BYTES)

        print(f"[VIS EXPAND] Flickr8k train: adding {needed_flickr} unique images.", flush=True)
        for row in _load_train_stream("jxie/flickr8k", flickr_revision):
            flickr_stats["rows_seen"] += 1
            try:
                caption = _row_caption(row, ("caption_0", "caption", "text"))
                cap_blob = _pack_caption(caption)
                if cap_blob is None:
                    flickr_stats["filtered_caption_rows"] += 1
                    continue
                rgb = _row_image(row).tobytes()
            except Exception as exc:
                _record_malformed(flickr_stats, exc)
                continue
            digest = hashlib.sha256(rgb).digest()
            if digest in known_hashes:
                flickr_stats["duplicate_images_skipped"] += 1
                continue
            known_hashes.add(digest)
            dst.write(rgb)
            dst.write(cap_blob)
            flickr_added += 1
            flickr_stats["images_added"] += 1
            if flickr_added % 500 == 0:
                print(f"  [VIS Flickr8k] +{flickr_added}/{needed_flickr}", flush=True)
            if flickr_added >= needed_flickr:
                break
        if flickr_added != needed_flickr:
            raise RuntimeError(
                f"Flickr8k yielded {flickr_added}/{needed_flickr} unique train images; "
                f"malformed_rows={flickr_stats['malformed_rows']}"
            )

        print(f"[VIS EXPAND] CC3M train: adding {TARGET_CC3M_TRAIN} unique images.", flush=True)
        for row in _load_train_stream("pixparse/cc3m-wds", cc3m_revision):
            cc3m_stats["rows_seen"] += 1
            try:
                caption = _row_caption(row, ("txt", "caption", "text"))
                if not caption or len(caption) < 12 or len(caption.split()) < 2:
                    cc3m_stats["filtered_caption_rows"] += 1
                    continue
                folded = caption.casefold()
                if "http://" in folded or "https://" in folded:
                    cc3m_stats["filtered_caption_rows"] += 1
                    continue
                cap_blob = _pack_caption(caption, min_chars=12)
                if cap_blob is None:
                    cc3m_stats["filtered_caption_rows"] += 1
                    continue
                rgb = _row_image(row).tobytes()
            except Exception as exc:
                _record_malformed(cc3m_stats, exc)
                continue
            digest = hashlib.sha256(rgb).digest()
            if digest in known_hashes:
                cc3m_stats["duplicate_images_skipped"] += 1
                continue
            known_hashes.add(digest)
            dst.write(rgb)
            dst.write(cap_blob)
            cc3m_added += 1
            cc3m_stats["images_added"] += 1
            if cc3m_added % 500 == 0:
                print(f"  [VIS CC3M] +{cc3m_added}/{TARGET_CC3M_TRAIN}", flush=True)
            if cc3m_added >= TARGET_CC3M_TRAIN:
                break
        if cc3m_added != TARGET_CC3M_TRAIN:
            raise RuntimeError(
                f"CC3M yielded {cc3m_added}/{TARGET_CC3M_TRAIN} unique train images; "
                f"malformed_rows={cc3m_stats['malformed_rows']}"
            )

        new_train = n_train + flickr_added + cc3m_added
        dst.write(test_blob)
        dst.seek(0)
        dst.write(struct.pack("<4s5I", b"V224", new_train, n_test, IMAGE_H, IMAGE_W, CAP_LEN))
        dst.flush()
        os.fsync(dst.fileno())

    if Path(out_path).stat().st_size != _record_file_size(new_train, n_test):
        raise ValueError("expanded V224 file size does not match the new header")
    return new_train, flickr_added, cc3m_added, flickr_stats, cc3m_stats


def _make_manifest(pack_path, train_count, test_count, test_blob,
                   flickr_added, cc3m_added, flickr_revision, cc3m_revision,
                   flickr_stats, cc3m_stats):
    total_duplicates = (
        flickr_stats["duplicate_images_skipped"] +
        cc3m_stats["duplicate_images_skipped"]
    )
    total_filtered = (
        flickr_stats["filtered_caption_rows"] +
        cc3m_stats["filtered_caption_rows"]
    )
    return {
        "format": "V224",
        "heldout_role": HELDOUT_ROLE,
        "train_count": train_count,
        "test_count": test_count,
        "flickr8k_train_added": flickr_added,
        "cc3m_train_added": cc3m_added,
        "heldout_records_sha256": hashlib.sha256(test_blob).hexdigest(),
        "pack_sha256": _sha256_file(pack_path),
        "duplicate_images_skipped": total_duplicates,
        "captions_filtered": total_filtered,
        "source_revisions": {
            "jxie/flickr8k": flickr_revision,
            "pixparse/cc3m-wds": cc3m_revision,
        },
        "source_row_counts": {
            "jxie/flickr8k": flickr_stats,
            "pixparse/cc3m-wds": cc3m_stats,
        },
        "sources": ["jxie/flickr8k:train", "pixparse/cc3m-wds:train"],
    }


def _make_test_pack(path, train_count=2, test_count=1, salt=b"x"):
    path = Path(path)
    records = []
    for index in range(train_count + test_count):
        rgb = bytes([((index + salt[0]) % 251)]) * PIXEL_BYTES
        caption = _pack_caption(f"record {index}")
        records.append(rgb + caption)
    with path.open("wb") as dst:
        dst.write(struct.pack("<4s5I", b"V224", train_count, test_count,
                              IMAGE_H, IMAGE_W, CAP_LEN))
        for record in records:
            dst.write(record)
        dst.flush()
        os.fsync(dst.fileno())
    heldout = b"".join(records[train_count:])
    return heldout


def _write_test_manifest(path, pack_path, train_count, test_count, heldout):
    manifest = {
        "format": "V224",
        "train_count": train_count,
        "test_count": test_count,
        "heldout_records_sha256": hashlib.sha256(heldout).hexdigest(),
        "pack_sha256": _sha256_file(pack_path),
    }
    Path(path).write_text(json.dumps(manifest), encoding="utf-8")


def _expect_raises(fn, expected=Exception):
    try:
        fn()
    except expected:
        return
    raise AssertionError(f"expected {expected.__name__}")


def _run_self_test():
    try:
        _pack_caption("text\x00tail")
    except ValueError:
        pass
    else:
        raise AssertionError("embedded NUL caption was accepted")

    with tempfile.TemporaryDirectory(prefix="ama10_v224_selftest_") as temp:
        root = Path(temp)
        pack = root / "vision.bin"
        manifest = root / "manifest.json"
        stage_pack = root / "stage.bin"
        stage_manifest = root / "stage.json"

        heldout = _make_test_pack(pack, 2, 1, b"a")
        _write_test_manifest(manifest, pack, 2, 1, heldout)
        _validate_expanded_pack(pack, manifest, expected_train=2, expected_test=1)
        bad_manifest = root / "bad_manifest.json"
        bad_manifest.write_text(json.dumps({"format": "V224", "train_count": 2,
                                           "test_count": 1,
                                           "heldout_records_sha256": "0" * 64}),
                                encoding="utf-8")
        _expect_raises(lambda: _validate_pack_manifest(pack, bad_manifest))

        old_pack_bytes = pack.read_bytes()
        old_manifest_bytes = manifest.read_bytes()
        fault_points = ("journal", "backup_pack", "backup_manifest", "install_pack", "install_manifest")
        for fault_index, fault in enumerate(fault_points):
            pack.write_bytes(old_pack_bytes)
            manifest.write_bytes(old_manifest_bytes)
            new_heldout = _make_test_pack(stage_pack, 2, 1, bytes([65 + fault_index]))
            _write_test_manifest(stage_manifest, stage_pack, 2, 1, new_heldout)
            try:
                _commit_pair(stage_pack, stage_manifest, pack, manifest, fault_after=fault)
            except SimulatedCrash:
                pass
            else:
                raise AssertionError(f"fault injection {fault} did not stop the commit")
            state = _recover_transaction(pack, manifest)
            if state != "finished":
                raise AssertionError(f"recovery after {fault} returned {state}")
            _validate_expanded_pack(pack, manifest, expected_train=2, expected_test=1)
            if pack.read_bytes() == old_pack_bytes:
                raise AssertionError(
                    f"recovery after {fault} did not finish the new pack; "
                    f"old={hashlib.sha256(old_pack_bytes).hexdigest()} "
                    f"current={_sha256_file(pack)}"
                )
            old_pack_bytes = pack.read_bytes()
            old_manifest_bytes = manifest.read_bytes()

        # If one staged new component is lost before installation, recovery
        # must restore the previous pair from same-directory backups.
        pack.write_bytes(old_pack_bytes)
        manifest.write_bytes(old_manifest_bytes)
        new_heldout = _make_test_pack(stage_pack, 2, 1, b"c")
        _write_test_manifest(stage_manifest, stage_pack, 2, 1, new_heldout)
        try:
            _commit_pair(stage_pack, stage_manifest, pack, manifest, fault_after="backup_pack")
        except SimulatedCrash:
            pass
        else:
            raise AssertionError("rollback setup did not stop at the requested point")
        journal = json.loads(_journal_path(pack).read_text(encoding="utf-8"))
        paths = _txn_paths(pack, manifest, journal["txn_id"])
        paths["stage_pack"].unlink()
        state = _recover_transaction(pack, manifest)
        if state != "rolled_back":
            raise AssertionError(f"missing-stage recovery returned {state}")
        if pack.read_bytes() != old_pack_bytes or manifest.read_bytes() != old_manifest_bytes:
            raise AssertionError("rollback did not restore the previous pack/manifest pair")

    limit = RUNS_BUDGET_BYTES
    if _budget_required_bytes(limit - 10, 5, 3, 1) != limit:
        raise AssertionError("exact 100 GB budget boundary calculation failed")
    _expect_raises(lambda: _preflight_budget(limit - 10, 6, 3, 1), OSError)
    if _budget_required_bytes(100, 20, 30, 40) != 230:
        raise AssertionError("temporary peak budget calculation failed")

    print("[VIS-EXPAND-SELF-TEST] PASS NUL rejection, expanded pack/manifest validation, "
          "5 finish-recovery states, rollback recovery, exact 100 GB peak budget")
    return 0


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true",
                        help="run local transaction, pack, caption, and budget checks only")
    parser.add_argument("--flickr-revision", default=os.environ.get("AMA10_FLICKR8K_REVISION"),
                        help="pinned 40-character jxie/flickr8k commit SHA")
    parser.add_argument("--cc3m-revision", default=os.environ.get("AMA10_CC3M_REVISION"),
                        help="pinned 40-character pixparse/cc3m-wds commit SHA")
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    if args.self_test:
        return _run_self_test()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    recovery = _recover_transaction(OUT_PATH, MANIFEST_PATH)
    if recovery != "none":
        print(f"[VIS EXPAND] recovered interrupted pack/manifest transaction: {recovery}", flush=True)

    if OUT_PATH.is_file() and MANIFEST_PATH.is_file():
        try:
            _validate_expanded_pack()
        except ValueError as exc:
            n_train, n_test, *_ = _header(OUT_PATH)
            if n_train == TARGET_TRAIN and n_test == EXPECTED_TEST:
                raise ValueError(f"already-expanded V224 pack failed manifest validation: {exc}") from exc
        else:
            print("[VIS EXPAND] existing 12,000+400 pack matches its manifest; no changes made.", flush=True)
            return 0

    flickr_revision = _validate_revision("jxie/flickr8k", args.flickr_revision)
    cc3m_revision = _validate_revision("pixparse/cc3m-wds", args.cc3m_revision)
    n_train, n_test, known_hashes, test_blob = _read_and_validate_source()
    if n_test != EXPECTED_TEST:
        raise ValueError("the held-out V224 split does not match the expected count")
    expected_pack_bytes = _record_file_size(TARGET_TRAIN, n_test)
    before_bytes = _runs_bytes(RUNS_PATH)
    peak = _preflight_budget(before_bytes, expected_pack_bytes)
    print(f"[VIS EXPAND] preflight runs={before_bytes} bytes, peak_bound={peak} bytes, "
          f"limit={RUNS_BUDGET_BYTES} bytes", flush=True)

    stage_pack = _new_stage_path(OUT_PATH.parent, ".vision_flickr224_expand_", ".tmp")
    stage_manifest = _new_stage_path(MANIFEST_PATH.parent, ".vision_caption_expand_", ".tmp")
    try:
        new_train, flickr_added, cc3m_added, flickr_stats, cc3m_stats = _build_expanded_pack(
            OUT_PATH, stage_pack, n_train, n_test, known_hashes, test_blob,
            flickr_revision, cc3m_revision
        )
        manifest = _make_manifest(
            stage_pack, new_train, n_test, test_blob, flickr_added, cc3m_added,
            flickr_revision, cc3m_revision, flickr_stats, cc3m_stats
        )
        raw_manifest = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        if len(raw_manifest) > MANIFEST_MAX_BYTES:
            raise ValueError("expansion manifest exceeds its preflight size bound")
        with stage_manifest.open("wb") as dst:
            dst.write(raw_manifest)
            dst.flush()
            os.fsync(dst.fileno())
        _validate_expanded_pack(stage_pack, stage_manifest)

        current_with_stages = _runs_bytes(RUNS_PATH)
        _preflight_budget(current_with_stages, 0, 0, JOURNAL_MAX_BYTES)
        _commit_pair(stage_pack, stage_manifest, OUT_PATH, MANIFEST_PATH)
        final_manifest = _validate_expanded_pack()
        print(
            f"[VIS EXPAND] committed {final_manifest['train_count']} train + "
            f"{final_manifest['test_count']} unchanged test "
            f"({OUT_PATH.stat().st_size / 1e9:.2f} GB); "
            f"malformed_rows Flickr8k={flickr_stats['malformed_rows']} "
            f"CC3M={cc3m_stats['malformed_rows']}; "
            f"test SHA256={final_manifest['heldout_records_sha256']}",
            flush=True,
        )
    finally:
        stage_pack.unlink(missing_ok=True)
        stage_manifest.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[VIS EXPAND] ERROR: {exc}", file=sys.stderr, flush=True)
        raise
