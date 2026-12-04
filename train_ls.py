"""Robustness check for the overfitting question: the hybrid trained with
weighted cross-entropy plus label smoothing (0.1), pHash <= 4, all 5 folds,
otherwise identical to the main study. Writes to runs_ls/ and never touches
runs/. Safe to stop and restart."""
import sys
from pathlib import Path

import kidney_lib as kl
import train_all

RUN_DIR = Path(__file__).resolve().parent / "runs_ls"


def main():
    images, data = train_all.build_partitions()
    y = data["y"].to_numpy()
    part = data[f"part_{kl.MAIN_PROTOCOL}"].to_numpy()
    kl.keep_awake(True)
    try:
        for fold in range(kl.N_FOLDS):
            r = kl.train_run(kl.MAIN_PROTOCOL, "hybrid", "wce_ls", fold, images, y, kl.fold_split(part, fold),
                             RUN_DIR, kl.TrainConfig(), verbose=False)
            print(f"{r['name']}: best val macro-F1 {r['best_val_macro_f1']:.3f} at epoch {r['best_epoch']}, "
                  f"{r['epochs_run']} epochs, {r['minutes']:.1f} min", flush=True)
    finally:
        kl.keep_awake(False)


if __name__ == "__main__":
    sys.exit(main())
