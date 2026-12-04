"""Compare the hybrid trained with and without label smoothing (overfitting
robustness check). Writes outputs/robustness_label_smoothing.csv and a
learning-curve figure for fold 0."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import kidney_lib as kl

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
MAIN = kl.MAIN_PROTOCOL
COLS = ["accuracy", "macro_f1", "mcc", "roc_auc_macro", "Stone_f1", "Tumor_f1", "ece", "brier"]


def main():
    runs = kl.load_runs(ROOT / "runs")
    runs.update(kl.load_runs(ROOT / "runs_ls"))
    rows, preds = [], {}
    for loss, label in [("wce", "Weighted CE"), ("wce_ls", "Weighted CE + label smoothing 0.1")]:
        _, y, p = kl.ensemble_probs(runs, MAIN, "hybrid", loss)
        _, _, p_raw = kl.ensemble_probs(runs, MAIN, "hybrid", loss, calibrated=False)
        m, m_raw = kl.full_metrics(y, p), kl.full_metrics(y, p_raw)
        folds = [kl.full_metrics(runs[(MAIN, "hybrid", loss, k)]["y_test"],
                                 kl.calibrated_probs(runs[(MAIN, "hybrid", loss, k)])[1])["macro_f1"]
                 for k in range(kl.N_FOLDS)]
        best_epochs = [runs[(MAIN, "hybrid", loss, k)]["meta"]["best_epoch"] for k in range(kl.N_FOLDS)]
        rows.append({"training": label, **{c: m[c] for c in COLS}, "ece_uncalibrated": m_raw["ece"],
                     "fold_macro_f1_mean": np.mean(folds), "fold_macro_f1_sd": np.std(folds, ddof=1),
                     "best_epoch_median": float(np.median(best_epochs))})
        preds[loss] = p.argmax(1)
    tab = pd.DataFrame(rows)
    mc = kl.mcnemar_exact(y, preds["wce"], preds["wce_ls"])
    tab["mcnemar_p_vs_wce"] = [np.nan, mc["p_value"]]
    tab.to_csv(OUT / "robustness_label_smoothing.csv", index=False)
    print(tab.round(4).T.to_string())
    print("McNemar:", mc)

    h_ls = json.loads((ROOT / "runs_ls" / f"{kl.run_name(MAIN, 'hybrid', 'wce_ls', 0)}.json").read_text())["history"]
    h_wce = json.loads((ROOT / "runs_curves" / f"{kl.run_name(MAIN, 'hybrid', 'wce', 0)}.json").read_text())["history"]
    for name, h in [("wce", h_wce), ("wce_ls", h_ls)]:
        vl = [e["val_loss"] for e in h]
        print(f"{name}: val loss min at epoch {int(np.argmin(vl)) + 1}, min {min(vl):.3f}, last {vl[-1]:.3f}, "
              f"val acc last {h[-1]['val_acc']:.3f}, train acc last {h[-1]['train_acc']:.4f}")


def figure():
    import paper_figures as pf  # same style and colours as the other figures
    h = {name: json.loads((ROOT / d / f"{kl.run_name(MAIN, 'hybrid', name, 0)}.json").read_text())["history"]
         for name, d in [("wce", "runs_curves"), ("wce_ls", "runs_ls")]}
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    peaks = []
    for name, col, ls, label in [("wce", pf.COLORS["hybrid"], "-", "Weighted CE"),
                                 ("wce_ls", pf.INK, "--", "Weighted CE + label smoothing 0.1")]:
        e = [r["epoch"] for r in h[name]]
        vl = np.array([r["val_loss"] for r in h[name]])
        axes[0].plot(e, vl / vl.min(), color=col, ls=ls, lw=2, marker="o", ms=4)
        peaks.append(vl[np.argmin(vl):].max() / vl.min())
        axes[1].plot(e, [r["val_acc"] for r in h[name]], color=col, ls=ls, lw=2, marker="o", ms=4, label=label)
    axes[0].axhline(1, color=pf.MUTED, lw=1, ls=":")
    axes[0].set_ylabel("Validation loss / its minimum")
    axes[0].set_title(f"(a) Validation loss rise: peak {peaks[0]:.2f}x vs {peaks[1]:.2f}x", loc="left")
    axes[1].set_ylabel("Validation accuracy")
    axes[1].set_title("(b) Validation accuracy", loc="left")
    for ax in axes:
        ax.set_xlabel("Epoch")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    h_, l_ = axes[1].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=2, fontsize=8.5)
    pf.save(fig, "robustness_label_smoothing_hybrid")


if __name__ == "__main__":
    main()
    figure()
