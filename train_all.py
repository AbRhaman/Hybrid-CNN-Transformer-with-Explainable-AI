"""Build the deduplicated data, all leakage-protocol partitions and train every
run in kidney_lib.run_matrix(). Safe to stop and restart: finished runs are
skipped. The notebook reads splits/ and runs/ written here.

    python train_all.py            # everything
    python train_all.py --only-splits
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import kidney_lib as kl

ROOT = Path(__file__).resolve().parent
DATA_DIR, CACHE_DIR = ROOT / "data", ROOT / "data" / "cache"
SPLIT_DIR, RUN_DIR = ROOT / "splits", ROOT / "runs"
SPLIT_SEED = 42


def build_partitions():
    df = kl.find_images(DATA_DIR / "kagglehub")
    assert len(df) == 12446, len(df)
    images, hashes, md5 = kl.build_cache(df, CACHE_DIR)
    keep = kl.dedup_mask(md5, df["y"].to_numpy())
    data = df[keep].reset_index(drop=True)
    data["md5"] = md5[keep]
    data["phash"] = [f"{h:016x}" for h in hashes[keep]]
    y = data["y"].to_numpy()
    for proto, th in kl.PROTOCOLS.items():
        data[f"group_{proto}"] = kl.group_by_hash(hashes[keep], th)
        data[f"part_{proto}"] = kl.make_partition(y, data[f"group_{proto}"].to_numpy(), SPLIT_SEED)
    SPLIT_DIR.mkdir(exist_ok=True)
    out = data.drop(columns=["path"]).assign(file=data["path"].map(lambda p: Path(p).name))
    out.to_csv(SPLIT_DIR / "partitions.csv", index=False)
    return images[keep], data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-splits", action="store_true")
    args = ap.parse_args()
    images, data = build_partitions()
    y = data["y"].to_numpy()
    print(f"{len(data)} images after MD5 deduplication", flush=True)
    if args.only_splits:
        return
    cfg = kl.TrainConfig()
    runs = kl.run_matrix()
    kl.keep_awake(True)
    t0 = time.time()
    try:
        for i, (proto, arch, loss, fold) in enumerate(runs, 1):
            split = kl.fold_split(data[f"part_{proto}"].to_numpy(), fold)
            r = kl.train_run(proto, arch, loss, fold, images, y, split, RUN_DIR, cfg, verbose=False)
            print(f"[{i}/{len(runs)}] {r['name']}: val macro-F1 {r['best_val_macro_f1']:.3f}, "
                  f"{r['epochs_run']} epochs, {r['minutes']:.1f} min, total {(time.time() - t0) / 3600:.2f} h",
                  flush=True)
    finally:
        kl.keep_awake(False)


if __name__ == "__main__":
    sys.exit(main())
