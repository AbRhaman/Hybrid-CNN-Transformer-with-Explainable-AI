"""Retrain the four main models (pHash <= 4, weighted CE, fold 0) with the
same seed and settings as the main study, logging train/validation accuracy
and loss every epoch for the learning-curve figures. Writes to runs_curves/
and never touches runs/. Safe to stop and restart."""
import sys
from pathlib import Path

import kidney_lib as kl
import train_all

RUN_DIR = Path(__file__).resolve().parent / "runs_curves"


def main():
    images, data = train_all.build_partitions()
    y = data["y"].to_numpy()
    split = kl.fold_split(data[f"part_{kl.MAIN_PROTOCOL}"].to_numpy(), 0)
    kl.keep_awake(True)
    try:
        for arch in ("cnn", "vit", "hybrid", "convnext"):
            r = kl.train_run(kl.MAIN_PROTOCOL, arch, "wce", 0, images, y, split, RUN_DIR, kl.TrainConfig(),
                             verbose=False)
            print(f"{r['name']}: best val macro-F1 {r['best_val_macro_f1']:.3f} at epoch {r['best_epoch']}, "
                  f"{r['epochs_run']} epochs, {r['minutes']:.1f} min", flush=True)
    finally:
        kl.keep_awake(False)


if __name__ == "__main__":
    sys.exit(main())
