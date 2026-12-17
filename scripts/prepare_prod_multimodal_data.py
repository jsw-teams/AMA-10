"""
AMA-10 Production-Grade Multimodal Dataset Packer (CPU-Only, Streaming, Storage-Controlled <= 1.5 GB)
Replaces toy 32x32 CIFAR-10 / 16x16 Video / 12-word Command ASR / Formant Buzzer TTS with REAL production data:
  1. Vision (128x128 RGB + Real Natural Captions): jxie/flickr8k (streaming, train/val/test split)
     Binary format V128: magic "V128" | u32 n_train | u32 n_test | u32 H=128 | u32 W=128 | u32 cap_len=128
       followed by (n_train + n_test) records of [uint8 RGB 128*128*3 (49152B)][char caption[128]]
  2. Continuous Human Speech (ASR + Studio Neural TTS): keithito/lj_speech + librispeech_asr (clean)
     Binary format A80S: magic "A80S" | u32 n_train | u32 n_test | u32 max_frames=256 | u32 n_mels=80 | u32 txt_len=160
       followed by (n_train + n_test) records of:
       [u32 n_frames][u32 spk_id (0=LJStudio, >0=LibriUnseen)][char text[160]][float32 mel[max_frames*80]]
     Plus saves 16 real unseen-speaker 16kHz PCM WAV test clips into runs/multimodal_prod/test_wavs/ for personal listening & live VAD!
  3. High-Res Video & Physics (64x64 RGB, 8 frames, ZERO leaked simulator constants):
     Binary format P64R: magic "P64R" | u32 n_train | u32 n_test | u32 n_fr=8 | u32 H=64 | u32 W=64
       followed by records of [float32 params[4] (eval GT only, ZEROED in model input!)][float32 states[8*4]][uint8 rgb[8*64*64*3]]
"""
import io
import math
import os
import shutil
import struct
import sys
import tempfile
import wave
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from PIL import Image
from datasets import load_dataset
from huggingface_hub import hf_hub_download


OUT_DIR = os.path.join("runs", "multimodal_prod")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "test_wavs"), exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "test_imgs"), exist_ok=True)


def build_mel_filterbank(sr=16000, n_fft=512, n_mels=80, fmin=50.0, fmax=7600.0):
    def hz_to_mel(hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)
    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    m_pts = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_pts = mel_to_hz(m_pts)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        b0, b1, b2 = bins[m - 1], bins[m], bins[m + 1]
        if b1 <= b0:
            b1 = b0 + 1
        if b2 <= b1:
            b2 = b1 + 1
        for k in range(b0, min(b1, fb.shape[1])):
            fb[m - 1, k] = (k - b0) / float(b1 - b0)
        for k in range(b1, min(b2, fb.shape[1])):
            fb[m - 1, k] = (b2 - k) / float(b2 - b1)
    return fb


MEL_FB = build_mel_filterbank(16000, 512, 80, 50.0, 7600.0)
HANN_512 = np.hanning(512).astype(np.float32)


def resample_linear(wav: np.ndarray, src_sr: int, dst_sr: int = 16000) -> np.ndarray:
    if src_sr == dst_sr:
        return wav.astype(np.float32)
    n_out = int(round(len(wav) * (dst_sr / float(src_sr))))
    if n_out <= 1:
        return np.zeros(1, dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, len(wav), dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
    return np.interp(x_new, x_old, wav).astype(np.float32)


def wav_to_logmel80_and_stft(wav: np.ndarray, max_frames: int = 256):
    """Exact 16kHz, n_fft=512, hop=200 (12.5ms) 80-band Log-Mel + 257-bin Complex STFT (logmag, cos, sin) for Vocos-iSTFTNet!"""
    wav = wav.astype(np.float32)
    mx = float(np.max(np.abs(wav))) if len(wav) else 0.0
    if mx > 1e-5:
        wav = wav / mx * 0.95
    hop = 200
    n_fft = 512
    if len(wav) < n_fft:
        wav = np.pad(wav, (0, n_fft - len(wav)))
    n_fr = min(max_frames, 1 + (len(wav) - n_fft) // hop)
    mel_out = np.full((max_frames, 80), -11.512925, dtype=np.float32)
    lmag_out = np.full((max_frames, 257), -11.512925, dtype=np.float32)
    cos_out = np.zeros((max_frames, 257), dtype=np.float32)
    sin_out = np.zeros((max_frames, 257), dtype=np.float32)
    for f in range(n_fr):
        seg = wav[f * hop : f * hop + n_fft] * HANN_512
        spec = np.fft.rfft(seg)
        mag = np.abs(spec).astype(np.float32)
        mel = np.dot(MEL_FB, mag)
        mel_out[f] = np.log(np.maximum(mel, 1e-5))
        lmag_out[f] = np.log(np.maximum(mag, 1e-5))
        inv_m = 1.0 / np.maximum(mag, 1e-6)
        cos_out[f] = (spec.real.astype(np.float32)) * inv_m
        sin_out[f] = (spec.imag.astype(np.float32)) * inv_m
    return mel_out, lmag_out, cos_out, sin_out, n_fr


def wav_to_logmel80(wav: np.ndarray, max_frames: int = 256):
    mel, _, _, _, n_fr = wav_to_logmel80_and_stft(wav, max_frames)
    return mel, n_fr


def write_wav_pcm16(path: str, wav: np.ndarray, sr: int = 16000):
    pcm = np.clip(wav * 32767.0, -32768.0, 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def pack_vision_flickr8k(n_train: int = 3200, n_test: int = 400):
    out_p = os.path.join(OUT_DIR, "vision_flickr224.bin")
    if os.path.exists(out_p) and os.path.getsize(out_p) > 200_000_000:
        print(f"[VIS] Already packed: {out_p} ({os.path.getsize(out_p)/1e6:.1f} MB)", flush=True)
        return
    print(f"[VIS] Streaming jxie/flickr8k -> 224x224 RGB + Real Captions ({n_train} train / {n_test} test)...", flush=True)
    ds_tr = load_dataset("jxie/flickr8k", split="train", streaming=True)
    ds_te = load_dataset("jxie/flickr8k", split="test", streaming=True)
    recs = []
    img_saved = 0
    for split_name, ds, limit in [("train", ds_tr, n_train), ("test", ds_te, n_test)]:
        cnt = 0
        for row in ds:
            if cnt >= limit:
                break
            img = row["image"]
            if not isinstance(img, Image.Image):
                img = Image.open(io.BytesIO(img))
            img = img.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
            arr = np.asarray(img, dtype=np.uint8)
            cap = (row.get("caption_0") or row.get("caption") or "").strip()
            if not cap:
                continue
            cap_b = cap.encode("utf-8", errors="ignore")[:127]
            cap_pad = cap_b + b"\x00" * (128 - len(cap_b))
            recs.append((arr.tobytes(), cap_pad))
            if split_name == "test" and img_saved < 8:
                img.save(os.path.join(OUT_DIR, "test_imgs", f"flickr_test_{img_saved:02d}.png"))
                with open(os.path.join(OUT_DIR, "test_imgs", f"flickr_test_{img_saved:02d}.ppm"), "wb") as pf:
                    pf.write(b"P6\n224 224\n255\n")
                    pf.write(arr.tobytes())
                with open(os.path.join(OUT_DIR, "test_imgs", f"flickr_test_{img_saved:02d}.txt"), "w", encoding="utf-8") as tf:
                    tf.write(cap + "\n")
                img_saved += 1
            cnt += 1
            if cnt % 500 == 0:
                print(f"  [VIS {split_name}] {cnt}/{limit}", flush=True)
    n_tr_actual = min(n_train, len(recs))
    n_te_actual = max(0, len(recs) - n_tr_actual)
    tmp_p = out_p + ".tmp"
    with open(tmp_p, "wb") as f:
        f.write(b"V224")
        f.write(struct.pack("<5I", n_tr_actual, n_te_actual, 224, 224, 128))
        for rgb_b, cap_b in recs:
            f.write(rgb_b)
            f.write(cap_b)
    os.replace(tmp_p, out_p)
    print(f"[VIS] Packed {out_p}: {n_tr_actual} train + {n_te_actual} test ({os.path.getsize(out_p)/1e6:.1f} MB)", flush=True)


def decode_audio_bytes(raw_bytes: bytes):
    wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return wav, int(sr)


def trim_silence(wav: np.ndarray, sr: int = 16000, thresh_ratio: float = 0.03, pad_ms: int = 30) -> np.ndarray:
    """Trim leading/trailing silence so character-to-Mel acoustic alignment starts & ends cleanly on real speech."""
    if len(wav) < sr // 4:
        return wav
    hop = sr // 100  # 10ms frames
    n_f = len(wav) // hop
    if n_f < 4:
        return wav
    rms = np.sqrt(np.mean(wav[:n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-12)
    thr = max(0.004, float(np.max(rms)) * thresh_ratio)
    act = np.where(rms >= thr)[0]
    if len(act) == 0:
        return wav
    pad_f = max(1, pad_ms // 10)
    i0 = max(0, (int(act[0]) - pad_f) * hop)
    i1 = min(len(wav), (int(act[-1]) + 1 + pad_f) * hop)
    return wav[i0:i1]


def pack_speech_continuous(n_lj_train: int = 1200, n_lj_test: int = 100, n_libri_train: int = 800, n_libri_test: int = 200, force_rebuild: bool = False):
    out_p = os.path.join(OUT_DIR, "speech_continuous_mel80.bin")
    voc_p = os.path.join(OUT_DIR, "ljspeech_vocos_stft.bin")
    if (not force_rebuild) and os.path.exists(out_p) and os.path.getsize(out_p) > 120_000_000 and os.path.exists(voc_p) and os.path.getsize(voc_p) > 200_000_000:
        print(f"[AUD] Already packed: {out_p} + {voc_p}", flush=True)
        return
    print("[AUD] Downloading Parquet keithito/lj_speech (silence-trimmed studio TTS/ASR) + openslr/librispeech_asr (multi-speaker ASR)...", flush=True)
    max_fr = 256
    vocos_fr = 160
    train_recs, test_recs, vocos_recs = [], [], []
    wav_saved = 0
    tmp_dl = tempfile.mkdtemp(prefix="ama10_speech_pq_")
    try:
        # 1. Studio single-speaker LJSpeech (ideal for crisp Vocos-iSTFTNet Neural TTS & ASR!)
        lj_cnt = 0
        for shard_i in range(8):
            if lj_cnt >= n_lj_train + n_lj_test:
                break
            pq_path = hf_hub_download(
                "keithito/lj_speech",
                filename=f"main/train/{shard_i:04d}.parquet",
                repo_type="dataset",
                revision="refs/convert/parquet",
                local_dir=tmp_dl,
            )
            tbl = pq.read_table(pq_path)
            cols = tbl.to_pydict()
            n_rows = len(cols["audio"])
            txt_col = cols.get("normalized_text") or cols.get("text")
            for idx in range(n_rows):
                if lj_cnt >= n_lj_train + n_lj_test:
                    break
                txt = (txt_col[idx] or "").strip().lower()
                if not txt or len(txt) > 140:
                    continue
                aud_obj = cols["audio"][idx]
                raw_b = aud_obj["bytes"] if isinstance(aud_obj, dict) else aud_obj
                wav, sr = decode_audio_bytes(raw_b)
                wav = trim_silence(resample_linear(wav, sr, 16000), 16000)
                if len(wav) < 8000 or len(wav) > int(3.2 * 16000):
                    continue
                mel, lmag, cph, sph, n_fr = wav_to_logmel80_and_stft(wav, max_fr)
                tb = txt.encode("utf-8", errors="ignore")[:159]
                tb = tb + b"\x00" * (160 - len(tb))
                rec = (n_fr, 0, tb, mel.tobytes())
                if lj_cnt < n_lj_train:
                    train_recs.append(rec)
                    if len(vocos_recs) < 720:
                        vf = min(n_fr, vocos_fr)
                        vocos_recs.append((vf, mel[:vocos_fr].tobytes(), lmag[:vocos_fr].tobytes(), cph[:vocos_fr].tobytes(), sph[:vocos_fr].tobytes()))
                else:
                    test_recs.append(rec)
                    if len(vocos_recs) < 800 and len(vocos_recs) >= 720:
                        vf = min(n_fr, vocos_fr)
                        vocos_recs.append((vf, mel[:vocos_fr].tobytes(), lmag[:vocos_fr].tobytes(), cph[:vocos_fr].tobytes(), sph[:vocos_fr].tobytes()))
                    if wav_saved < 8:
                        write_wav_pcm16(os.path.join(OUT_DIR, "test_wavs", f"lj_test_{wav_saved:02d}.wav"), wav, 16000)
                        with open(os.path.join(OUT_DIR, "test_wavs", f"lj_test_{wav_saved:02d}.txt"), "w", encoding="utf-8") as tf:
                            tf.write(txt + "\n")
                        wav_saved += 1
                lj_cnt += 1
                if lj_cnt % 500 == 0:
                    print(f"  [AUD LJSpeech] {lj_cnt}/{n_lj_train + n_lj_test}", flush=True)
            try:
                os.remove(pq_path)
            except OSError:
                pass

        # Write Vocos-iSTFTNet studio complex STFT pack (VOCO)
        if vocos_recs:
            vtmp = voc_p + ".tmp"
            v_tr = min(720, len(vocos_recs))
            v_te = max(0, len(vocos_recs) - v_tr)
            with open(vtmp, "wb") as f:
                f.write(b"VOCO")
                f.write(struct.pack("<5I", v_tr, v_te, vocos_fr, 80, 257))
                for vf, mb, lb, cb, sb in vocos_recs:
                    f.write(struct.pack("<I", vf))
                    f.write(mb); f.write(lb); f.write(cb); f.write(sb)
            os.replace(vtmp, voc_p)
            print(f"[VOCOS] Packed {voc_p}: {v_tr} train + {v_te} test ({os.path.getsize(voc_p)/1e6:.1f} MB)", flush=True)

        # 2. Multi-speaker LibriSpeech clean (scan 6 shards for diverse speakers <= 3.2s after silence trim!)
        for split_tag, pq_name, limit, is_test in [
            ("train0", "all/train.clean.100/0000.parquet", n_libri_train, False),
            ("train1", "all/train.clean.100/0001.parquet", n_libri_train, False),
            ("train2", "all/train.clean.100/0002.parquet", n_libri_train, False),
            ("train3", "all/train.clean.100/0003.parquet", n_libri_train, False),
            ("train4", "all/train.clean.100/0004.parquet", n_libri_train, False),
            ("train5", "all/train.clean.100/0005.parquet", n_libri_train, False),
            ("test",   "all/test.clean/0000.parquet",      n_libri_test,  True),
        ]:
            if (not is_test and len(train_recs) >= n_lj_train + n_libri_train):
                continue
            pq_path = hf_hub_download("openslr/librispeech_asr", filename=pq_name, repo_type="dataset", local_dir=tmp_dl)
            tbl = pq.read_table(pq_path)
            cols = tbl.to_pydict()
            n_rows = len(cols["audio"])
            added = 0
            for idx in range(n_rows):
                if is_test and added >= limit:
                    break
                if (not is_test) and len(train_recs) >= n_lj_train + n_libri_train:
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
                tb = txt.encode("utf-8", errors="ignore")[:159]
                tb = tb + b"\x00" * (160 - len(tb))
                spk = int(cols["speaker_id"][idx]) if "speaker_id" in cols else (2 if is_test else 1)
                if is_test:
                    test_recs.append((n_fr, spk or 2, tb, mel.tobytes()))
                    if wav_saved < 16:
                        write_wav_pcm16(os.path.join(OUT_DIR, "test_wavs", f"libri_unseen_{wav_saved:02d}.wav"), wav, 16000)
                        with open(os.path.join(OUT_DIR, "test_wavs", f"libri_unseen_{wav_saved:02d}.txt"), "w", encoding="utf-8") as tf:
                            tf.write(txt + "\n")
                        wav_saved += 1
                else:
                    train_recs.append((n_fr, spk or 1, tb, mel.tobytes()))
                added += 1
            print(f"  [AUD LibriSpeech {split_tag}] +{added} clips", flush=True)
            try:
                os.remove(pq_path)
            except OSError:
                pass
    finally:
        shutil.rmtree(tmp_dl, ignore_errors=True)

    tmp_p = out_p + ".tmp"
    with open(tmp_p, "wb") as f:
        f.write(b"A80S")
        f.write(struct.pack("<5I", len(train_recs), len(test_recs), max_fr, 80, 160))
        for n_fr, spk, tb, mb in train_recs + test_recs:
            f.write(struct.pack("<2I", n_fr, spk))
            f.write(tb)
            f.write(mb)
    os.replace(tmp_p, out_p)
    print(f"[AUD] Packed {out_p}: {len(train_recs)} train + {len(test_recs)} test ({os.path.getsize(out_p)/1e6:.1f} MB)", flush=True)


def pack_video_physics_64rgb(n_train: int = 800, n_test: int = 160):
    out_p = os.path.join(OUT_DIR, "video_physics_64rgb.bin")
    if os.path.exists(out_p) and os.path.getsize(out_p) > 50_000_000:
        print(f"[VID] Already packed: {out_p} ({os.path.getsize(out_p)/1e6:.1f} MB)", flush=True)
        return
    print(f"[VID] Generating 64x64 RGB multi-body symplectic physics videos ({n_train} train / {n_test} test)...", flush=True)
    rng = np.random.default_rng(20261214)
    H, W, n_fr = 64, 64, 8
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    xn = (xx / (W - 1.0)) * 2.0 - 1.0
    yn = (yy / (H - 1.0)) * 2.0 - 1.0
    tmp_p = out_p + ".tmp"
    with open(tmp_p, "wb") as f:
        f.write(b"P64R")
        f.write(struct.pack("<5I", n_train, n_test, n_fr, H, W))
        for idx in range(n_train + n_test):
            mass = float(rng.uniform(0.7, 1.8))
            k_sp = float(rng.uniform(0.8, 3.2))
            g_gr = float(rng.uniform(0.2, 1.5))
            dt = 0.08
            x = float(rng.uniform(-0.6, 0.6))
            y = float(rng.uniform(-0.5, 0.4))
            vx = float(rng.uniform(-0.9, 0.9))
            vy = float(rng.uniform(-0.7, 0.7))
            color = rng.uniform(0.45, 1.0, size=3).astype(np.float32)
            bg = rng.uniform(0.03, 0.12, size=3).astype(np.float32)
            states = np.zeros((n_fr, 4), dtype=np.float32)
            frames = np.zeros((n_fr, H, W, 3), dtype=np.uint8)
            for t in range(n_fr):
                states[t] = [x, y, vx, vy]
                dist2 = (xn - x) ** 2 + (yn - y) ** 2
                blob = np.exp(-dist2 / (2.0 * 0.11 * 0.11)).astype(np.float32)[:, :, None]
                img = np.clip(bg[None, None, :] + blob * color[None, None, :], 0.0, 1.0)
                frames[t] = (img * 255.0).astype(np.uint8)
                # Symplectic Euler step (hidden par[0..3] NEVER given to model!)
                ax = -(k_sp / mass) * x
                ay = -(k_sp / mass) * y - 0.15 * g_gr
                vx += dt * ax
                vy += dt * ay
                x += dt * vx
                y += dt * vy
            f.write(struct.pack("<4f", mass, k_sp, g_gr, dt))
            f.write(states.tobytes())
            f.write(frames.tobytes())
    os.replace(tmp_p, out_p)
    print(f"[VID] Packed {out_p}: {n_train} train + {n_test} test ({os.path.getsize(out_p)/1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    pack_video_physics_64rgb()
    pack_vision_flickr8k()
    pack_speech_continuous()
    print("[DONE] All production multimodal datasets packed cleanly!", flush=True)
