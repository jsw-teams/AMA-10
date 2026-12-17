"""Expand the A80S training split from official LibriSpeech train partitions.

The script resumes from the existing train records, deduplicates complete binary
records, then scans the remaining train.clean.100 shards and train.clean.360.
All 204 held-out test records are copied byte-for-byte; no test audio is used for
training. The output is replaced only after the selected records have been built.
"""
import os
import hashlib
import shutil
import struct
import sys
import tempfile
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_prod_multimodal_data import (
    decode_audio_bytes,
    resample_linear,
    trim_silence,
    wav_to_logmel80,
)

A80S_PATH = os.path.join("runs", "multimodal_prod", "speech_continuous_mel80.bin")
TARGET_ADD = 1500
BASE_TRAIN = 1556
TARGET_TRAIN = BASE_TRAIN + TARGET_ADD


def main():
    with open(A80S_PATH, "rb") as f:
        magic = f.read(4)
        assert magic == b"A80S", f"Unexpected magic {magic}"
        n_train, n_test, max_fr, n_mels, txt_len = struct.unpack("<5I", f.read(20))
        rec_bytes = 8 + txt_len + max_fr * n_mels * 4
        print(f"[EXPAND] Existing A80S: n_train={n_train}, n_test={n_test}, rec_bytes={rec_bytes}", flush=True)
        if n_train >= TARGET_TRAIN:
            print(f"[EXPAND] Already expanded (n_train={n_train}). Exiting.", flush=True)
            return
        remaining_add = TARGET_TRAIN - n_train
        train_blob = f.read(n_train * rec_bytes)
        test_blob = f.read(n_test * rec_bytes)

    existing_hashes = {
        hashlib.sha256(train_blob[offset : offset + rec_bytes]).digest()
        for offset in range(0, len(train_blob), rec_bytes)
    }
    new_recs = []
    tmp_dl = tempfile.mkdtemp(prefix="ama10_libri_exp_")
    try:
        shard_paths = [f"all/train.clean.100/{shard_i:04d}.parquet" for shard_i in range(6, 14)]
        shard_paths.extend(f"all/train.clean.360/{shard_i:04d}.parquet" for shard_i in range(48))
        for pq_name in shard_paths:
            if len(new_recs) >= remaining_add:
                break
            try:
                pq_path = hf_hub_download(
                    "openslr/librispeech_asr",
                    filename=pq_name,
                    repo_type="dataset",
                    revision="refs/convert/parquet",
                    local_dir=tmp_dl,
                )
            except Exception as e:
                print(f"  [WARN] Shard {pq_name} unavailable ({e}); continuing to next train shard.", flush=True)
                continue
            tbl = pq.read_table(pq_path)
            cols = tbl.to_pydict()
            n_rows = len(cols["audio"])
            added = 0
            for idx in range(n_rows):
                if len(new_recs) >= remaining_add:
                    break
                txt = (cols["text"][idx] or "").strip().lower()
                if not txt or len(txt) > 140:
                    continue
                aud_obj = cols["audio"][idx]
                raw_b = aud_obj["bytes"] if isinstance(aud_obj, dict) else aud_obj
                wav, sr = decode_audio_bytes(raw_b)
                wav = trim_silence(resample_linear(wav, sr, 16000), 16000)
                if len(wav) < 8000 or len(wav) > int(3.2 * 16000):
                    continue
                mel, n_fr = wav_to_logmel80(wav, max_fr)
                tb = txt.encode("utf-8", errors="ignore")[: txt_len - 1]
                tb = tb + b"\x00" * (txt_len - len(tb))
                spk = int(cols["speaker_id"][idx]) if "speaker_id" in cols else 1
                if spk == 0:
                    spk = 1
                record = struct.pack("<2I", n_fr, spk) + tb + mel.tobytes()
                digest = hashlib.sha256(record).digest()
                if digest in existing_hashes:
                    continue
                existing_hashes.add(digest)
                new_recs.append(record)
                added += 1
            print(f"  [LibriSpeech {pq_name}] +{added} clips (total added={len(new_recs)}/{remaining_add})", flush=True)
            try:
                os.remove(pq_path)
            except OSError:
                pass
    finally:
        shutil.rmtree(tmp_dl, ignore_errors=True)

    if not new_recs:
        print("[EXPAND] No new clips added.", flush=True)
        return

    new_n_train = n_train + len(new_recs)
    tmp_p = A80S_PATH + ".tmp"
    with open(tmp_p, "wb") as f:
        f.write(b"A80S")
        f.write(struct.pack("<5I", new_n_train, n_test, max_fr, n_mels, txt_len))
        f.write(train_blob)
        for rb in new_recs:
            f.write(rb)
        f.write(test_blob)
    os.replace(tmp_p, A80S_PATH)
    print(f"[EXPAND] Atomically updated {A80S_PATH}: {new_n_train} train + {n_test} test ({os.path.getsize(A80S_PATH)/1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
