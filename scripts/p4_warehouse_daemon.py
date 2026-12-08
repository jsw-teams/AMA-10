import argparse
import os
import subprocess
import sys
import time

# ======================================================================================
# AMA-10 Phase-4.5 Continuous Sliding Multi-Billion Token Warehouse Daemon (FAST MODE)
#   - Full-speed multi-threaded Python ingestion & Rust batch tokenization (no CPU cap)
#   - Continuously invokes p4_data_warehouse.py for cycles start_cycle..end_cycle
#   - Enforces strict D-drive storage budget (default <= 55 GB in runs/p4_warehouse/):
#     recycles ONLY shards strictly older than the active trainer's .stream_state shard!
#   - NEVER deletes dedup_index.sqlite so global dedup holds across billions of tokens!
# ======================================================================================

ROOT = r"D:\project\codex\AMA-10"
WH_DIR = os.path.join(ROOT, "runs", "p4_warehouse")
TOK_DIR = os.path.join(WH_DIR, "shards_tok")
BYTE_DIR = os.path.join(WH_DIR, "shards_bytes")
STATE_FILE = os.path.join(WH_DIR, "checkpoints", "ama10_p4_1b_mm.bin.stream_state")
WH_SCRIPT = os.path.join(ROOT, "runs", "experiments", "p4_data_warehouse.py")


def dir_size_gb(path: str) -> float:
    tot = 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                tot += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return tot / (1024.0 ** 3)


def read_active_shard_id() -> int:
    if not os.path.exists(STATE_FILE):
        return 1
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            parts = f.read().strip().split()
            if parts:
                return int(parts[0])
    except Exception:
        pass
    return 1


def recycle_consumed_shards(max_gb: float, keep_recent: int = 2) -> None:
    cur_gb = dir_size_gb(WH_DIR)
    if cur_gb <= max_gb:
        return
    active_shard = read_active_shard_id()
    safe_cutoff = active_shard - keep_recent
    if safe_cutoff < 1:
        return
    for cid in range(1, safe_cutoff + 1):
        for folder, suffix in ((TOK_DIR, f"p4_c{cid:03d}_train_tok.bin"), (BYTE_DIR, f"p4_c{cid:03d}_train_bytes.bin")):
            fp = os.path.join(folder, suffix)
            if os.path.exists(fp):
                sz = os.path.getsize(fp) / 1e6
                try:
                    os.remove(fp)
                    print(f"[DAEMON-GC] Recycled fully-consumed shard {suffix} ({sz:.1f} MB; SQLite dedup retained)", flush=True)
                except OSError:
                    pass
        if dir_size_gb(WH_DIR) <= max_gb * 0.85:
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-cycle", type=int, default=5)
    ap.add_argument("--end-cycle", type=int, default=20)
    ap.add_argument("--target-mb", type=float, default=150.0)
    ap.add_argument("--max-gb", type=float, default=55.0)
    args = ap.parse_args()

    print(f"=== AMA-10 CONTINUOUS SLIDING WAREHOUSE DAEMON (cycles {args.start_cycle}..{args.end_cycle}, "
          f"{args.target_mb:.0f} MB/cycle, cap={args.max_gb:.1f} GB) ===", flush=True)
    for cid in range(args.start_cycle, args.end_cycle + 1):
        tok_out = os.path.join(TOK_DIR, f"p4_c{cid:03d}_train_tok.bin")
        if os.path.exists(tok_out):
            print(f"[DAEMON] Cycle {cid} already exists ({tok_out}), skipping.", flush=True)
            continue
        recycle_consumed_shards(args.max_gb)
        wh_gb = dir_size_gb(WH_DIR)
        print(f"[DAEMON] Launching Cycle {cid} (target={args.target_mb:.0f} MB | warehouse={wh_gb:.2f}/{args.max_gb:.1f} GB | active_trainer_shard={read_active_shard_id()})...", flush=True)
        t0 = time.time()
        cmd = [sys.executable, "-u", WH_SCRIPT, "--cycle-id", str(cid), "--target-mb", str(args.target_mb), "--recycle-raw"]
        rc = subprocess.call(cmd)
        print(f"[DAEMON] Cycle {cid} finished rc={rc} in {time.time() - t0:.1f}s (warehouse={dir_size_gb(WH_DIR):.2f} GB)", flush=True)
        if rc != 0:
            time.sleep(15)


if __name__ == "__main__":
    main()
