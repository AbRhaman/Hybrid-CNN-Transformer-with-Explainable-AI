"""Publication figures from the finished runs: one file per figure, 300 dpi,
in outputs/paper_figures/. Reads runs/ (main study) and runs_curves/
(learning curves). Run parts separately:

    python paper_figures.py basic     # confusion, ROC, PR, comparisons (CPU)
    python paper_figures.py errors    # misclassified examples (CPU)
    python paper_figures.py tsne      # feature t-SNE (needs the GPU)
    python paper_figures.py curves    # learning curves (needs runs_curves/)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, confusion_matrix, precision_recall_curve, roc_curve

import kidney_lib as kl
from kidney_lib import CLASSES

ROOT = Path(__file__).resolve().parent
RUN_DIR, CURVE_DIR, OUT = ROOT / "runs", ROOT / "runs_curves", ROOT / "outputs"
FIG = OUT / "paper_figures"
FIG.mkdir(parents=True, exist_ok=True)
MAIN, LOSS = kl.MAIN_PROTOCOL, "wce"
ARCHS = ["cnn", "vit", "hybrid", "convnext"]
NAMES = {"cnn": "EfficientNet-B0", "vit": "ViT-Small", "hybrid": "Hybrid (B0 + ViT)",
         "convnext": "ConvNeXt-Tiny", "late_fusion": "Late fusion (B0, ViT)"}
COLORS = {"cnn": "#2a78d6", "vit": "#eb6834", "hybrid": "#1baf7a", "convnext": "#eda100", "late_fusion": "#e87ba4"}
# Classes reuse the categorical slots in fixed order; line styles are the second cue.
CLASS_COLORS = dict(zip(CLASSES, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]))
CLASS_STYLES = dict(zip(CLASSES, ["-", "--", "-.", ":"]))
MUTED, INK = "#8c8b85", "#2b2b29"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("saved", name)


def ensembles():
    runs = kl.load_runs(RUN_DIR)
    runs.update(kl.late_fusion_runs(runs, MAIN, LOSS))
    out = {}
    for a in ARCHS + ["late_fusion"]:
        ids, y, p = kl.ensemble_probs(runs, MAIN, a, LOSS)
        out[a] = (ids, y, p)
    return runs, out


def confusion_figs(ens):
    for a in ARCHS:
        _, y, p = ens[a]
        cm = confusion_matrix(y, p.argmax(1), labels=range(4))
        pct = cm / cm.sum(1, keepdims=True)
        fig, ax = plt.subplots(figsize=(4.4, 4.0))
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
        ax.grid(False)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{cm[i, j]}\n{100 * pct[i, j]:.1f}%", ha="center", va="center", fontsize=9,
                        color="white" if pct[i, j] > 0.55 else INK)
        ax.set_xticks(range(4), CLASSES)
        ax.set_yticks(range(4), CLASSES)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(f"{NAMES[a]} (n = {len(y):,})")
        save(fig, f"confusion_{a}")


def _zoom(ax, curves, x0, x1, y0, y1, loc):
    ins = ax.inset_axes(loc)
    for x, yv, kw in curves:
        ins.plot(x, yv, **kw)
    ins.set_xlim(x0, x1)
    ins.set_ylim(y0, y1)
    ins.tick_params(labelsize=7)
    ins.grid(True)
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=MUTED, lw=1))
    for sp in ins.spines.values():
        sp.set_edgecolor(MUTED)


def roc_pr_figs(ens):
    for a in ARCHS:
        _, y, p = ens[a]
        fig, ax = plt.subplots(figsize=(4.8, 4.4))
        curves = []
        for c, name in enumerate(CLASSES):
            fpr, tpr, _ = roc_curve(y == c, p[:, c])
            kw = dict(color=CLASS_COLORS[name], ls=CLASS_STYLES[name], lw=2)
            ax.plot(fpr, tpr, label=f"{name} (AUC = {auc(fpr, tpr):.3f})", **kw)
            curves.append((fpr, tpr, kw))
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":")
        _zoom(ax, curves, 0, 0.15, 0.80, 1.005, [0.42, 0.42, 0.53, 0.34])
        ax.set_xlabel("False positive rate (1 - specificity)")
        ax.set_ylabel("True positive rate (sensitivity)")
        ax.set_title(f"ROC, {NAMES[a]}")
        ax.legend(loc="lower right", fontsize=8)
        save(fig, f"roc_{a}")

        fig, ax = plt.subplots(figsize=(4.8, 4.4))
        for c, name in enumerate(CLASSES):
            prec, rec, _ = precision_recall_curve(y == c, p[:, c])
            ap = average_precision_score(y == c, p[:, c])
            ax.plot(rec, prec, color=CLASS_COLORS[name], ls=CLASS_STYLES[name], lw=2, label=f"{name} (AP = {ap:.3f})")
            ax.axhline((y == c).mean(), color=CLASS_COLORS[name], lw=0.8, alpha=0.5)
        ax.set_xlabel("Recall (sensitivity)")
        ax.set_ylabel("Precision")
        ax.set_ylim(0, 1.02)
        ax.set_title(f"Precision-recall, {NAMES[a]}")
        ax.legend(loc="lower left", fontsize=8)
        ax.text(0.99, 0.02, "thin lines = class prevalence (chance level)", transform=ax.transAxes,
                ha="right", fontsize=7, color=MUTED)
        save(fig, f"pr_{a}")


def roc_comparison(ens):
    grid = np.linspace(0, 1, 501)
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    curves = []
    for a in ARCHS + ["late_fusion"]:
        _, y, p = ens[a]
        tprs, aucs = [], []
        for c in range(4):
            fpr, tpr, _ = roc_curve(y == c, p[:, c])
            tprs.append(np.interp(grid, fpr, tpr))
            aucs.append(auc(fpr, tpr))
        mean_tpr = np.mean(tprs, 0)
        mean_tpr[0] = 0
        kw = dict(color=COLORS[a], lw=2, ls="--" if a == "late_fusion" else "-")
        ax.plot(grid, mean_tpr, label=f"{NAMES[a]} (AUC = {np.mean(aucs):.3f})", **kw)
        curves.append((grid, mean_tpr, kw))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":")
    _zoom(ax, curves, 0, 0.15, 0.80, 1.005, [0.42, 0.42, 0.53, 0.34])
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Macro-average ROC, all models")
    ax.legend(loc="lower right", fontsize=7.5, title="AUC = mean of 4 one-vs-rest AUCs", title_fontsize=7)
    save(fig, "roc_comparison")


def ci_comparison():
    ci = pd.read_csv(OUT / "metrics_ensemble_ci95.csv")
    ci = ci[ci["loss"] == LOSS]
    order = [NAMES[a] for a in ["cnn", "late_fusion", "vit", "hybrid", "convnext"]]
    color_of = {NAMES[a]: COLORS[a] for a in NAMES}
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0), sharey=True)
    for ax, metric, label in zip(axes, ["accuracy", "macro_f1"], ["Accuracy", "Macro F1"]):
        d = ci[ci["metric"] == metric].set_index("model").loc[order]
        yy = np.arange(len(order))
        for i, (m, r) in enumerate(d.iterrows()):
            ax.plot([r["ci_low"], r["ci_high"]], [i, i], color=color_of[m], lw=2.2, solid_capstyle="round")
            ax.plot(r["estimate"], i, "o", color=color_of[m], ms=8, mec="white", mew=2)
            ax.text(r["ci_high"] + 0.006, i, f"{r['estimate']:.3f}", va="center", fontsize=8, color=INK)
        ax.set_yticks(yy, order)
        ax.set_xlabel(f"{label} (95% CI)")
        ax.set_xlim(0.70, 1.04)
        ax.grid(axis="y", visible=False)
    axes[0].set_title("Test performance with group-bootstrap 95% CI", loc="left")
    fig.tight_layout()
    save(fig, "model_comparison_ci")


def per_class_f1():
    pc = pd.read_csv(OUT / "metrics_per_class.csv")
    pc = pc[pc["loss"] == LOSS]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    offs = np.linspace(-0.24, 0.24, len(ARCHS))
    for j, a in enumerate(ARCHS):
        d = pc[pc["model"] == NAMES[a]].set_index("class").loc[CLASSES]
        ax.scatter(d["f1"], np.arange(4) + offs[j], s=55, color=COLORS[a], edgecolor="white", linewidth=1.5,
                   zorder=3, label=NAMES[a])
    for i in range(4):
        ax.axhline(i, color="#e6e5e0", lw=0.8, zorder=1)
    ax.set_yticks(range(4), CLASSES)
    ax.invert_yaxis()
    ax.set_xlim(0.75, 1.01)
    ax.set_xlabel("F1 score on the test set")
    ax.grid(axis="y", visible=False)
    ax.set_title("Per-class F1 of the fold ensembles", loc="left")
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    save(fig, "per_class_f1")


def fold_variability():
    f = pd.read_csv(OUT / "metrics_per_fold_model.csv")
    f = f[(f["protocol"] == MAIN) & (f["loss"] == LOSS)]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for i, a in enumerate(ARCHS):
        v = f[f["arch"] == a]["macro_f1"].to_numpy()
        ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=36, color=COLORS[a],
                   edgecolor="white", linewidth=1, zorder=3)
        ax.plot([i - 0.25, i + 0.25], [v.mean()] * 2, color=INK, lw=2)
        ax.text(i + 0.28, v.mean(), f"{v.mean():.3f}\n± {v.std(ddof=1):.3f}", va="center", fontsize=8)
    ax.set_xticks(range(len(ARCHS)), [NAMES[a].replace(" (", "\n(") for a in ARCHS], fontsize=8.5)
    ax.set_xlim(-0.5, len(ARCHS) - 0.3)
    ax.set_ylabel("Test macro F1 (single fold model)")
    ax.set_title("Variation across the five folds (bar = mean)", loc="left")
    save(fig, "fold_variability")


def class_distribution():
    d = pd.read_csv(ROOT / "splits" / "partitions.csv")
    dedup = pd.read_csv(OUT / "dataset_deduplication.csv").set_index("label").loc[CLASSES]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axes[0]
    x = np.arange(4)
    ax.bar(x - 0.2, dedup["raw_images"], 0.38, color="#cfcec8", edgecolor="white", linewidth=2, label="Raw")
    ax.bar(x + 0.2, dedup["kept"], 0.38, color="#5f5e5a", edgecolor="white", linewidth=2, label="After MD5 dedup")
    for i, (r, k) in enumerate(zip(dedup["raw_images"], dedup["kept"])):
        ax.text(i + 0.2, k + 60, f"{k:,}", ha="center", fontsize=8)
    ax.set_xticks(x, CLASSES)
    ax.set_ylabel("Images")
    ax.set_title("(a) Class counts", loc="left")
    ax.legend(fontsize=8)
    ax = axes[1]
    parts = ["test", "f0", "f1", "f2", "f3", "f4"]
    ct = pd.crosstab(d[f"part_{MAIN}"], d["label"]).loc[parts, CLASSES]
    share = ct.div(ct.sum(1), axis=0)
    left = np.zeros(len(parts))
    for c in CLASSES:
        ax.barh(range(len(parts)), share[c], left=left, color=CLASS_COLORS[c], edgecolor="white", linewidth=2, label=c)
        left += share[c].to_numpy()
    ax.set_yticks(range(len(parts)), [f"{'Test' if p == 'test' else 'Fold ' + p[1]} (n = {ct.loc[p].sum():,})" for p in parts])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of images")
    ax.set_title("(b) Class balance per split part (pHash ≤ 4)", loc="left")
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "class_distribution")


def error_examples(ens):
    import train_all
    images, _ = train_all.build_partitions()
    ids, y, p = ens["hybrid"]
    pred = p.argmax(1)
    wrong = np.nonzero(pred != y)[0]
    wrong = wrong[np.argsort(-p[wrong, pred[wrong]])][:10]
    fig, axes = plt.subplots(2, 5, figsize=(10, 5.0), gridspec_kw={"hspace": 0.32, "wspace": 0.05})
    fig.subplots_adjust(left=0.01, right=0.99, top=0.85, bottom=0.01)
    for ax, k in zip(axes.ravel(), wrong):
        ax.imshow(images[ids[k]], cmap="gray")
        ax.set_title(f"True: {CLASSES[y[k]]}\nPredicted: {CLASSES[pred[k]]} ({p[k, pred[k]]:.2f})", fontsize=8.5)
        ax.axis("off")
    fig.suptitle(f"Most confident errors of the hybrid ensemble ({len(np.nonzero(pred != y)[0])} errors in {len(y):,} test images)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    save(fig, "error_examples_hybrid")


def tsne_figs(runs):
    import torch
    from sklearn.manifold import TSNE
    import train_all
    images, data = train_all.build_partitions()
    y_all = data["y"].to_numpy()
    for a in ARCHS:
        k = max(range(kl.N_FOLDS), key=lambda f: runs[(MAIN, a, LOSS, f)]["meta"]["best_val_macro_f1"])
        model = kl.load_model(RUN_DIR, MAIN, a, LOSS, k)
        ids = runs[(MAIN, a, LOSS, k)]["test_ids"]
        feats = []
        with torch.no_grad():
            for i in range(0, len(ids), 64):
                x = kl.make_batch(images, ids[i:i + 64]).expand(-1, 3, -1, -1)
                with torch.autocast(kl.DEVICE.type, dtype=torch.float16):
                    f = torch.cat([m((x - getattr(model, f"{n}_mean")) / getattr(model, f"{n}_std"))
                                   for n, m in model.branches.items()], 1)
                feats.append(f.float().cpu().numpy())
        del model
        torch.cuda.empty_cache()
        emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=42).fit_transform(np.concatenate(feats))
        fig, ax = plt.subplots(figsize=(4.8, 4.4))
        for c, name in enumerate(CLASSES):
            m = y_all[ids] == c
            ax.scatter(emb[m, 0], emb[m, 1], s=6, color=CLASS_COLORS[name], label=name, alpha=0.8, linewidths=0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(f"t-SNE of test features, {NAMES[a]}")
        ax.legend(markerscale=3, fontsize=8, loc="best")
        save(fig, f"tsne_{a}")


def tsne_groups(runs):
    """Hybrid test features: the three largest scan groups highlighted, plus the
    share of images whose nearest feature-space neighbour is from the same group."""
    import torch
    from sklearn.manifold import TSNE
    from sklearn.neighbors import NearestNeighbors
    import train_all
    images, data = train_all.build_partitions()
    y_all, g_all = data["y"].to_numpy(), data[f"group_{MAIN}"].to_numpy()
    a = "hybrid"
    k = max(range(kl.N_FOLDS), key=lambda f: runs[(MAIN, a, LOSS, f)]["meta"]["best_val_macro_f1"])
    model = kl.load_model(RUN_DIR, MAIN, a, LOSS, k)
    ids = runs[(MAIN, a, LOSS, k)]["test_ids"]
    feats = []
    with torch.no_grad():
        for i in range(0, len(ids), 64):
            x = kl.make_batch(images, ids[i:i + 64]).expand(-1, 3, -1, -1)
            with torch.autocast(kl.DEVICE.type, dtype=torch.float16):
                f = torch.cat([m((x - getattr(model, f"{n}_mean")) / getattr(model, f"{n}_std"))
                               for n, m in model.branches.items()], 1)
            feats.append(f.float().cpu().numpy())
    feats = np.concatenate(feats)
    y, g = y_all[ids], g_all[ids]
    nn = NearestNeighbors(n_neighbors=2, metric="cosine").fit(feats)
    j = nn.kneighbors(feats, return_distance=False)[:, 1]
    same_group, same_class = (g[j] == g).mean(), (y[j] == y).mean()
    print(f"nearest neighbour: same scan group {same_group:.3f}, same class {same_class:.3f}, groups {len(np.unique(g))}")
    emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=42).fit_transform(feats)
    sizes = pd.Series(g).value_counts()
    top = sizes.index[:3]
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    rest = ~np.isin(g, top)
    ax.scatter(emb[rest, 0], emb[rest, 1], s=5, color="#cfcec8", linewidths=0, label="Other scan groups")
    for i, (grp, col) in enumerate(zip(top, ["#2a78d6", "#eb6834", "#1baf7a"])):
        m = g == grp
        ax.scatter(emb[m, 0], emb[m, 1], s=9, color=col, linewidths=0,
                   label=f"Scan group {i + 1}: {m.sum()} slices, {CLASSES[np.bincount(y[m]).argmax()]}")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title("t-SNE of hybrid test features, by scan group", loc="left")
    ax.text(0, -0.04, f"Nearest neighbour in feature space is from the same scan group for {100 * same_group:.1f}% "
            f"of test images ({len(np.unique(g))} groups)", transform=ax.transAxes, fontsize=7.5, color=MUTED, va="top")
    ax.legend(markerscale=2.5, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=1)
    save(fig, "tsne_hybrid_by_scan_group")


def curve_figs():
    for a in ARCHS:
        f = CURVE_DIR / f"{kl.run_name(MAIN, a, LOSS, 0)}.json"
        if not f.exists():
            print("missing", f.name)
            continue
        r = json.loads(f.read_text())
        h = pd.DataFrame(r["history"])
        best = r["best_epoch"]
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2))
        for ax, (tr, va, label) in zip(axes, [("train_acc", "val_acc", "Accuracy"), ("train_loss", "val_loss", "Loss")]):
            ax.plot(h["epoch"], h[tr], color=COLORS[a], lw=2, marker="o", ms=4, label="Training")
            ax.plot(h["epoch"], h[va], color=INK, lw=2, ls="--", marker="s", ms=4, label="Validation")
            ax.axvline(best, color=MUTED, lw=1, ls=":")
            ax.text(best, ax.get_ylim()[1], " best epoch", va="top", fontsize=7.5, color=MUTED)
            ax.set_xlabel("Epoch")
            ax.set_ylabel(label)
            ax.legend(fontsize=8)
        axes[0].set_title(f"{NAMES[a]}: accuracy", loc="left")
        axes[1].set_title(f"{NAMES[a]}: weighted cross-entropy loss", loc="left")
        fig.tight_layout()
        save(fig, f"learning_curves_{a}")


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else "basic"
    if part == "curves":
        return curve_figs()
    runs, ens = ensembles()
    if part == "basic":
        confusion_figs(ens)
        roc_pr_figs(ens)
        roc_comparison(ens)
        ci_comparison()
        per_class_f1()
        fold_variability()
        class_distribution()
    elif part == "errors":
        error_examples(ens)
    elif part == "tsne":
        tsne_figs(runs)
    elif part == "tsne_groups":
        tsne_groups(runs)


if __name__ == "__main__":
    main()
