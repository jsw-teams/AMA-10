"""
AMA-10 Real External Multimodal Dataset Packer (Pure C11 Binary Packs, <120 MB total)
- Vision  : Official CIFAR-10 (real 32x32 RGB photographs, official train vs held-out test_batch)
- Speech  : Official Google Mini Speech Commands (real 16kHz human WAV voices, STRICTLY DISJOINT UNSEEN SPEAKERS test split!)
- Video/Physics: Symplectic-integrated 2D nonlinear spring+gravity+bounce RGB video rollouts (held-out unseen initial conditions)
Automatically removes raw downloaded archives after packing to keep storage << 100 GB.
"""
import io
import math
import os
import struct
import tarfile
import urllib.request
import wave
import zipfile
import numpy as np

OUT_DIR = os.path.join("runs", "multimodal_data")
os.makedirs(OUT_DIR, exist_ok=True)


def download_file(url: str, dst: str):
    if os.path.exists(dst) and os.path.getsize(dst) > 1024 * 1024:
        print(f"  [CACHE] Using existing {dst}")
        return
    print(f"  [DL] Downloading {url} -> {dst} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "AMA10-Multimodal/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(dst, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0))
        got = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
    print(f"  [DL] Finished {dst} ({got / 1048576.0:.1f} MB)")


def pack_cifar10():
    out_path = os.path.join(OUT_DIR, "vision_cifar10.bin")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 10_000_000:
        print(f"[VISION] Already packed: {out_path}")
        return
    tar_path = os.path.join(OUT_DIR, "cifar-10-binary.tar.gz")
    download_file("https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz", tar_path)

    classes = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
    train_per_cls = {c: [] for c in range(10)}
    test_per_cls = {c: [] for c in range(10)}
    REC_SZ = 3073  # 1 label + 3072 RGB CHW

    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            bn = os.path.basename(m.name)
            if bn.startswith("data_batch_") and bn.endswith(".bin"):
                raw = tf.extractfile(m).read()
                n = len(raw) // REC_SZ
                for i in range(n):
                    lbl = raw[i * REC_SZ]
                    if len(train_per_cls[lbl]) < 400:
                        train_per_cls[lbl].append(raw[i * REC_SZ + 1 : (i + 1) * REC_SZ])
            elif bn == "test_batch.bin":
                raw = tf.extractfile(m).read()
                n = len(raw) // REC_SZ
                for i in range(n):
                    lbl = raw[i * REC_SZ]
                    if len(test_per_cls[lbl]) < 100:
                        test_per_cls[lbl].append(raw[i * REC_SZ + 1 : (i + 1) * REC_SZ])

    # Interleave classes cleanly so batches are balanced
    train_recs, test_recs = [], []
    for k in range(400):
        for c in range(10):
            train_recs.append((c, train_per_cls[c][k]))
    for k in range(100):
        for c in range(10):
            test_recs.append((c, test_per_cls[c][k]))

    with open(out_path, "wb") as fp:
        fp.write(b"AMV1")
        fp.write(struct.pack("<IIII", len(train_recs), len(test_recs), 10, 32))
        for nm in classes:
            b = nm.encode("ascii")[:15]
            fp.write(b + b"\x00" * (16 - len(b)))
        for lbl, rgb in train_recs:
            fp.write(struct.pack("<B", lbl))
            fp.write(rgb)
        for lbl, rgb in test_recs:
            fp.write(struct.pack("<B", lbl))
            fp.write(rgb)

    os.remove(tar_path)
    print(f"[VISION] Packed real CIFAR-10 -> {out_path} ({len(train_recs)} train, {len(test_recs)} held-out test, {os.path.getsize(out_path)/1048576.0:.2f} MB)")


def pack_speech_commands():
    out_path = os.path.join(OUT_DIR, "speech_commands.bin")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 50_000_000:
        print(f"[SPEECH] Already packed: {out_path}")
        return
    zip_path = os.path.join(OUT_DIR, "mini_speech_commands.zip")
    download_file("http://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip", zip_path)

    words = ["down", "go", "left", "no", "right", "stop", "up", "yes"]
    word_to_id = {w: i for i, w in enumerate(words)}
    train_per_cls = {c: [] for c in range(8)}
    test_per_cls = {c: [] for c in range(8)}

    # Strict speaker-disjoint split using deterministic speaker hash bucket (<20% -> test, >=20% -> train)
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = sorted(zf.namelist())
        for nm in names:
            if not nm.endswith(".wav") or "__MACOSX" in nm or os.path.basename(nm).startswith("._"):
                continue
            parts = nm.replace("\\", "/").split("/")
            if len(parts) < 2:
                continue
            w = parts[-2]
            if w not in word_to_id:
                continue
            lbl = word_to_id[w]
            bn = parts[-1]
            spk = bn.split("_nohash_")[0]
            # Deterministic hash of speaker ID -> strictly disjoint speakers between train & test!
            h = 2166136261
            for ch in spk.encode("ascii", errors="ignore"):
                h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
            is_test = (h % 100) < 22

            if is_test and len(test_per_cls[lbl]) >= 80:
                continue
            if (not is_test) and len(train_per_cls[lbl]) >= 300:
                continue

            raw = zf.read(nm)
            with wave.open(io.BytesIO(raw), "rb") as wf:
                if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != 16000:
                    continue
                frames = wf.readframes(wf.getnframes())
            arr = np.frombuffer(frames, dtype=np.int16)
            if len(arr) < 16000:
                padded = np.zeros(16000, dtype=np.int16)
                padded[: len(arr)] = arr
                arr = padded
            else:
                arr = arr[:16000]
            if is_test:
                test_per_cls[lbl].append(arr.tobytes())
            else:
                train_per_cls[lbl].append(arr.tobytes())

    n_tr_min = min(len(v) for v in train_per_cls.values())
    n_te_min = min(len(v) for v in test_per_cls.values())
    train_recs, test_recs = [], []
    for k in range(n_tr_min):
        for c in range(8):
            train_recs.append((c, train_per_cls[c][k]))
    for k in range(n_te_min):
        for c in range(8):
            test_recs.append((c, test_per_cls[c][k]))

    with open(out_path, "wb") as fp:
        fp.write(b"AMS1")
        fp.write(struct.pack("<IIII", len(train_recs), len(test_recs), 8, 16000))
        for w in words:
            b = w.encode("ascii")[:15]
            fp.write(b + b"\x00" * (16 - len(b)))
        for lbl, pcm in train_recs:
            fp.write(struct.pack("<B", lbl))
            fp.write(pcm)
        for lbl, pcm in test_recs:
            fp.write(struct.pack("<B", lbl))
            fp.write(pcm)

    os.remove(zip_path)
    print(f"[SPEECH] Packed real human Speech Commands -> {out_path} ({len(train_recs)} train, {len(test_recs)} unseen-speaker test, {os.path.getsize(out_path)/1048576.0:.2f} MB)")


def pack_physics_video():
    out_path = os.path.join(OUT_DIR, "video_physics.bin")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 2_000_000:
        print(f"[VIDEO/PHYSICS] Already packed: {out_path}")
        return
    rng = np.random.default_rng(20261213)
    N_TR, N_TE, N_FR, SZ = 512, 128, 8, 16
    dt = 0.12

    def make_seq(is_test: bool):
        mass = float(rng.uniform(0.7, 1.8))
        k_sp = float(rng.uniform(1.5, 5.5))
        g_gr = float(rng.uniform(3.0, 9.81))
        # Distinct initial condition range for held-out test generalization
        if is_test:
            x, y = float(rng.uniform(-0.85, 0.85)), float(rng.uniform(0.15, 0.90))
            vx, vy = float(rng.uniform(-1.2, 1.2)), float(rng.uniform(-0.8, 0.8))
        else:
            x, y = float(rng.uniform(-0.75, 0.75)), float(rng.uniform(-0.20, 0.85))
            vx, vy = float(rng.uniform(-1.0, 1.0)), float(rng.uniform(-0.6, 0.6))
        states = []
        frames = np.zeros((N_FR, 3, SZ, SZ), dtype=np.uint8)
        for t in range(N_FR):
            states.append((x, y, vx, vy))
            # Render 16x16 RGB frame showing moving physical body (color encodes mass/spring)
            cx = (x + 1.2) / 2.4 * (SZ - 3) + 1.0
            cy = (1.2 - y) / 2.4 * (SZ - 3) + 1.0
            r_col = min(255, int(110 + mass * 70))
            g_col = min(255, int(70 + k_sp * 30))
            b_col = min(255, int(80 + g_gr * 15))
            frames[t, 0, :, :] = 14
            frames[t, 1, :, :] = 16
            frames[t, 2, :, :] = 22
            for py in range(SZ):
                for px in range(SZ):
                    d2 = (px - cx) ** 2 + (py - cy) ** 2
                    if d2 <= 5.5:
                        w = max(0.0, 1.0 - d2 / 6.0)
                        frames[t, 0, py, px] = int(14 + w * (r_col - 14))
                        frames[t, 1, py, px] = int(16 + w * (g_col - 16))
                        frames[t, 2, py, px] = int(22 + w * (b_col - 22))
            # Symplectic Euler step: F = -k*pos - (0, m*g)
            ax = (-k_sp * x) / mass
            ay = (-k_sp * y - mass * g_gr * 0.15) / mass
            vx = vx + dt * ax
            vy = vy + dt * ay
            x = max(-1.1, min(1.1, x + dt * vx))
            y = max(-1.1, min(1.1, y + dt * vy))
            if abs(x) >= 1.09:
                vx = -0.85 * vx
            if abs(y) >= 1.09:
                vy = -0.85 * vy
        return (mass, k_sp, g_gr, dt), states, frames

    with open(out_path, "wb") as fp:
        fp.write(b"AMP1")
        fp.write(struct.pack("<IIII", N_TR, N_TE, N_FR, SZ))
        for i in range(N_TR + N_TE):
            params, states, frames = make_seq(i >= N_TR)
            fp.write(struct.pack("<4f", *params))
            for st in states:
                fp.write(struct.pack("<4f", *st))
            fp.write(frames.tobytes())
    print(f"[VIDEO/PHYSICS] Packed symplectic rollout dataset -> {out_path} ({N_TR} train, {N_TE} held-out test, {os.path.getsize(out_path)/1048576.0:.2f} MB)")


if __name__ == "__main__":
    pack_cifar10()
    pack_speech_commands()
    pack_physics_video()
    print("=== ALL REAL MULTIMODAL BINARY PACKS READY ===")
