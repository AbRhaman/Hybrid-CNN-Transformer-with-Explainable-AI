"""Shared code for kidney_disease_classification.ipynb (version 2).

Images are cached once as a uint8 array and held in RAM. Batches are built by
indexing that array and augmented on the GPU, so no DataLoader workers are
needed. This avoids Windows multiprocessing problems inside Jupyter and keeps
a 4 GB GPU busy.

Version 2 adds, relative to version 1:
- MD5 exact deduplication before any split.
- A held-out test set plus group-aware 5-fold cross-validation on the rest,
  for every leakage protocol (random, pHash distance 0, 2 and 4).
- Training with warmup + cosine schedule, EMA weights and flip TTA.
- A capacity-matched single model (ConvNeXt-Tiny) and late fusion as controls.
- Calibration (ECE, temperature scaling), MCC, kappa, PR-AUC, specificity,
  group-bootstrap confidence intervals.
- Occlusion maps for every model, a randomisation sanity check and shortcut
  tests that mask everything outside the body.
"""
from __future__ import annotations

import copy
import ctypes
import hashlib
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import binomtest, spearmanr
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.preprocessing import label_binarize

CLASSES = ["Normal", "Cyst", "Tumor", "Stone"]
N_CLASSES = len(CLASSES)
IMG_SIZE = 224
BACKBONES = {
    "cnn": "efficientnet_b0.ra_in1k",
    "vit": "vit_small_patch16_224.augreg_in21k_ft_in1k",
    "convnext": "convnext_tiny.fb_in1k",
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Leakage protocols, from no control to the strictest. Each value is the pHash
# Hamming distance used to group images; None means every image is its own group.
PROTOCOLS = {"random": None, "phash0": 0, "phash2": 2, "phash4": 4}
MAIN_PROTOCOL = "phash4"
TEST_FRACTION = 0.15
N_FOLDS = 5


# --------------------------------------------------------------------------
# Data and preprocessing
# --------------------------------------------------------------------------
def find_images(root) -> pd.DataFrame:
    """Index every image under root. The class is the parent folder name."""
    rows = []
    for p in sorted(Path(root).rglob("*")):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p.parent.name in CLASSES:
            rows.append({"path": str(p), "label": p.parent.name,
                         "y": CLASSES.index(p.parent.name)})
    return pd.DataFrame(rows)


def _load_one(path: str):
    raw = Path(path).read_bytes()
    with Image.open(path) as im:
        gray = im.convert("L")
        h = imagehash.phash(gray, hash_size=8)
        small = gray.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        return np.asarray(small, dtype=np.uint8), int(str(h), 16), hashlib.md5(raw).hexdigest()


def build_cache(df: pd.DataFrame, cache_dir, workers: int = 8):
    """Resize images to 224x224 and compute pHash and MD5, once.

    Returns (images, phash, md5) aligned with df.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    files = [cache_dir / f for f in ("images_224.npy", "phash.npy", "md5.npy")]
    if all(f.exists() for f in files):
        images, hashes, md5 = (np.load(f, allow_pickle=True) for f in files)
        if len(images) == len(df) == len(md5):
            return images, hashes, md5
    with ThreadPoolExecutor(workers) as ex:
        out = list(ex.map(_load_one, df["path"]))
    images = np.stack([o[0] for o in out])
    hashes = np.array([o[1] for o in out], dtype=np.uint64)
    md5 = np.array([o[2] for o in out], dtype=object)
    for f, a in zip(files, (images, hashes, md5)):
        np.save(f, a)
    return images, hashes, md5


def dedup_mask(md5, y) -> np.ndarray:
    """Keep the first copy of every byte-identical file. Raises if two copies
    carry different labels, since that would be a labelling error."""
    s = pd.Series(md5)
    conflicts = pd.Series(y).groupby(s.values).nunique()
    if (conflicts > 1).any():
        raise ValueError(f"{(conflicts > 1).sum()} MD5 groups have mixed labels")
    return ~s.duplicated(keep="first").to_numpy()


def group_by_hash(hashes: np.ndarray, threshold: int | None) -> np.ndarray:
    """Connected components of images whose pHash distance is <= threshold.
    threshold=None gives every image its own group (no leakage control)."""
    n = len(hashes)
    if threshold is None:
        return np.arange(n)
    rows, cols = [], []
    for i in range(n - 1):
        d = np.bitwise_count(hashes[i + 1:] ^ hashes[i])
        j = np.nonzero(d <= threshold)[0] + i + 1
        if len(j):
            rows.append(np.full(len(j), i))
            cols.append(j)
    if not rows:
        return np.arange(n)
    r, c = np.concatenate(rows), np.concatenate(cols)
    graph = coo_matrix((np.ones(len(r), dtype=bool), (r, c)), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def threshold_table(hashes, y, thresholds) -> pd.DataFrame:
    """How grouping behaves at each pHash threshold, used to choose one."""
    rows = []
    y = np.asarray(y)
    for t in thresholds:
        g = pd.Series(group_by_hash(hashes, t))
        sizes = g.value_counts()
        mixed = pd.Series(y).groupby(g).nunique()
        rows.append({"threshold": t, "groups": len(sizes),
                     "largest_group": int(sizes.max()),
                     "largest_group_pct": round(100 * sizes.max() / len(g), 2),
                     "images_in_groups_of_2+": int(sizes[sizes > 1].sum()),
                     "mixed_class_groups": int((mixed > 1).sum())})
    return pd.DataFrame(rows)


def assign_bins(y, groups, fractions, seed: int = 42, iters: int = 200_000) -> np.ndarray:
    """Assign whole groups to bins so every class is split close to `fractions`.

    A seeded local search moves and swaps groups to minimise the squared gap
    between each bin's class counts and its target. Only labels and group
    sizes are used, never model results. Returns a bin index per image.
    """
    y = np.asarray(y)
    fractions = np.asarray(fractions, dtype=float)
    k = len(fractions)
    _, inv = np.unique(groups, return_inverse=True)
    n_groups = inv.max() + 1
    counts = np.zeros((n_groups, N_CLASSES))
    np.add.at(counts, (inv, y), 1)
    totals = counts.sum(0)
    target = fractions[:, None] * totals

    rng = np.random.default_rng(seed)
    assign = rng.choice(k, size=n_groups, p=fractions / fractions.sum())
    load = np.stack([counts[assign == s].sum(0) for s in range(k)])

    def cost(m):
        return (((m - target) / totals) ** 2).sum()

    best = cost(load)
    for _ in range(iters):
        g = rng.integers(n_groups)
        trial = load.copy()
        trial[assign[g]] -= counts[g]
        h = None
        if rng.random() < 0.5:  # move g to another bin
            new = (assign[g] + rng.integers(1, k)) % k
        else:                   # swap g with a group in another bin
            h = rng.integers(n_groups)
            if assign[h] == assign[g]:
                continue
            new = assign[h]
            trial[new] -= counts[h]
            trial[assign[g]] += counts[h]
        trial[new] += counts[g]
        c = cost(trial)
        if c < best:
            best, load = c, trial
            if h is not None:
                assign[h] = assign[g]
            assign[g] = new
    return assign[inv]


def make_partition(y, groups, seed: int = 42) -> np.ndarray:
    """Held-out test (15%) plus five cross-validation folds (17% each).

    Returns labels 'test', 'f0' ... 'f4'. A group never spans two labels.
    """
    fractions = [TEST_FRACTION] + [(1 - TEST_FRACTION) / N_FOLDS] * N_FOLDS
    names = np.array(["test"] + [f"f{i}" for i in range(N_FOLDS)])
    return names[assign_bins(y, groups, fractions, seed)]


def fold_split(partition, fold: int) -> np.ndarray:
    """train / val / test labels for one cross-validation fold."""
    p = np.asarray(partition)
    out = np.where(p == "test", "test", np.where(p == f"f{fold}", "val", "train"))
    return out.astype(str)


def partition_balance(partition, y) -> pd.DataFrame:
    """Share of each class that lands in each part, in percent."""
    ct = pd.crosstab(pd.Series(partition, name="part"),
                     pd.Series(np.asarray(CLASSES)[y], name="class"))[CLASSES]
    return (100 * ct / ct.sum(0)).round(1)


def leak_rate(train_mask, test_mask, groups) -> float:
    """Share of test images whose group also has an image in training."""
    groups = np.asarray(groups)
    seen = set(groups[train_mask])
    return float(np.mean([g in seen for g in groups[test_mask]]))


def make_batch(images, ids) -> torch.Tensor:
    """uint8 images -> float tensor in [0, 1], shape (B, 1, H, W), on device."""
    x = torch.from_numpy(images[ids]).to(DEVICE, non_blocking=True)
    return x.float().div_(255).unsqueeze(1)


def gpu_augment(x, gen, max_deg=10.0, scale=0.10, shift=0.06, contrast=0.15, brightness=0.10):
    """Training-only augmentation: horizontal flip, small rotation, small
    scale and shift, contrast and brightness change.

    Vertical flips are left out because they produce anatomically implausible
    slices.
    """
    b, dev = x.size(0), x.device

    def u(*shape):
        return torch.rand(*shape, device=dev, generator=gen) * 2 - 1

    ang = u(b) * math.radians(max_deg)
    flip = (torch.rand(b, device=dev, generator=gen) < 0.5).float() * 2 - 1
    s = 1 + u(b) * scale
    cos, sin = ang.cos() / s, ang.sin() / s
    theta = torch.zeros(b, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 1] = cos * flip, -sin
    theta[:, 1, 0], theta[:, 1, 1] = sin * flip, cos
    theta[:, :, 2] = u(b, 2) * shift * 2
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    c = 1 + u(b, 1, 1, 1) * contrast
    m = x.mean(dim=(2, 3), keepdim=True)
    x = (x - m) * c + m + u(b, 1, 1, 1) * brightness
    return x.clamp_(0, 1)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
class KidneyNet(nn.Module):
    """One backbone, or EfficientNet-B0 + ViT-Small fused before one head.

    arch: 'cnn' (EfficientNet-B0), 'vit' (ViT-Small), 'hybrid' (both, feature
    concatenation) or 'convnext' (ConvNeXt-Tiny, a single model with about the
    hybrid's parameter count, used to separate fusion from capacity).
    Input is grey or RGB in [0, 1]. Each backbone applies its own pretrained
    normalisation.
    """

    def __init__(self, arch: str, pretrained: bool = True):
        super().__init__()
        assert arch in {"cnn", "vit", "hybrid", "convnext"}
        self.arch = arch
        parts = {"hybrid": ["cnn", "vit"]}.get(arch, [arch])
        self.branches = nn.ModuleDict()
        dim = 0
        for name in parts:
            m = timm.create_model(BACKBONES[name], pretrained=pretrained, num_classes=0)
            cfg = timm.data.resolve_model_data_config(m)
            self.register_buffer(f"{name}_mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1))
            self.register_buffer(f"{name}_std", torch.tensor(cfg["std"]).view(1, 3, 1, 1))
            self.branches[name] = m
            dim += m.num_features
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.2), nn.Linear(dim, N_CLASSES))

    @property
    def cnn(self):
        return self.branches["cnn"] if "cnn" in self.branches else None

    @property
    def vit(self):
        return self.branches["vit"] if "vit" in self.branches else None

    def forward(self, x):
        if x.size(1) == 1:
            x = x.expand(-1, 3, -1, -1)
        feats = [m((x - getattr(self, f"{n}_mean")) / getattr(self, f"{n}_std"))
                 for n, m in self.branches.items()]
        return self.head(torch.cat(feats, dim=1))


def n_params(model) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


class FocalLoss(nn.Module):
    """Multi-class focal loss. With alpha set to the class weights, the only
    difference from weighted cross-entropy is the focusing term."""

    def __init__(self, alpha=None, gamma: float = 2.0):
        super().__init__()
        self.register_buffer("alpha", alpha)
        self.gamma = gamma

    def forward(self, logits, target):
        logp = F.log_softmax(logits.float(), dim=1)
        logp_t = logp.gather(1, target[:, None]).squeeze(1)
        loss = -((1 - logp_t.exp()) ** self.gamma) * logp_t
        if self.alpha is not None:
            w = self.alpha[target]
            return (w * loss).sum() / w.sum()
        return loss.mean()


def class_weights(y_train) -> torch.Tensor:
    counts = np.bincount(y_train, minlength=N_CLASSES).astype(float)
    return torch.tensor(len(y_train) / (N_CLASSES * counts), dtype=torch.float32)


def make_loss(name: str, y_train, gamma: float = 2.0) -> nn.Module:
    w = class_weights(y_train).to(DEVICE)
    if name == "wce":
        return nn.CrossEntropyLoss(weight=w)
    if name == "wce_ls":  # robustness check: weighted CE with label smoothing 0.1
        return nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    if name == "focal":
        return FocalLoss(alpha=w, gamma=gamma).to(DEVICE)
    raise ValueError(name)


class EMA:
    """Exponential moving average of a model's weights. Validation and test
    use the EMA copy, which is far less noisy from epoch to epoch."""

    def __init__(self, model, decay: float):
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.decay, self.steps = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        d = min(self.decay, (1 + self.steps) / (10 + self.steps))
        for e, p in zip(self.model.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(p.detach(), alpha=1 - d)
            else:
                e.copy_(p)


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
@dataclass
class TrainConfig:
    epochs: int = 25
    patience: int = 6
    warmup_epochs: float = 1.0
    batch_size: int = 32
    eval_batch_size: int = 64
    lr: float = 1e-4
    weight_decay: float = 0.05
    ema_decay: float = 0.998
    gamma: float = 2.0
    max_train_batches: int | None = None  # smoke tests only


def keep_awake(on: bool = True):
    """Ask Windows not to idle-sleep while this thread trains. It lasts only as
    long as the process and changes no system setting."""
    if sys.platform == "win32":
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0)
        ctypes.windll.kernel32.SetThreadExecutionState(flags)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_logits(model, images, ids, batch_size: int = 64, tta: bool = True) -> np.ndarray:
    """Logits, averaged over the image and its horizontal flip when tta=True."""
    model.eval()
    out = []
    for i in range(0, len(ids), batch_size):
        x = make_batch(images, ids[i:i + batch_size])
        with torch.autocast(DEVICE.type, dtype=torch.float16):
            z = model(x).float()
            if tta:
                z = (z + model(x.flip(-1)).float()) / 2
        out.append(z.cpu())
    return torch.cat(out).numpy()


def softmax(z, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64) / temperature
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def run_name(protocol, arch, loss, fold) -> str:
    return f"{protocol}__{arch}__{loss}__f{fold}"


def train_run(protocol, arch, loss_name, fold, images, y, split, run_dir,
              cfg: TrainConfig, pretrained=True, verbose=True) -> dict:
    """Train one fold of one configuration. Finished runs are skipped, so a
    stopped experiment continues from the next unfinished run.

    split holds 'train' / 'val' / 'test' per image. Saves the EMA checkpoint
    with the best validation macro-F1, and TTA logits for validation and test.
    """
    run_dir = Path(run_dir)
    (run_dir / "ckpt").mkdir(parents=True, exist_ok=True)
    name = run_name(protocol, arch, loss_name, fold)
    done_f, ckpt_f = run_dir / f"{name}.json", run_dir / "ckpt" / f"{name}.pt"
    if done_f.exists():
        return json.loads(done_f.read_text())

    seed = 42 + 1000 * fold
    set_seed(seed)
    torch.backends.cudnn.benchmark = True
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    y, split = np.asarray(y), np.asarray(split)
    tr, va, te = (np.nonzero(split == s)[0] for s in ("train", "val", "test"))

    model = KidneyNet(arch, pretrained=pretrained).to(DEVICE)
    ema = EMA(model, cfg.ema_decay)
    criterion = make_loss(loss_name, y[tr], cfg.gamma)
    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    no_decay = [p for n, p in model.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr)
    steps_per_epoch = len(tr) // cfg.batch_size
    if cfg.max_train_batches:
        steps_per_epoch = min(steps_per_epoch, cfg.max_train_batches)
    total_steps = cfg.epochs * steps_per_epoch
    warm = max(1, int(cfg.warmup_epochs * steps_per_epoch))
    def lr_factor(step):  # linear warmup, then cosine decay to zero
        if step < warm:
            return (step + 1) / warm
        progress = min(1.0, (step - warm) / max(1, total_steps - warm))
        return 0.5 * (1 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    scaler = torch.amp.GradScaler(DEVICE.type)
    rng = np.random.default_rng(seed)

    best, bad, history, t0 = -1.0, 0, [], time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        order = rng.permutation(tr)
        n_batches, total, correct, seen = 0, 0.0, 0, 0
        for i in range(0, len(order) - cfg.batch_size + 1, cfg.batch_size):
            ids = order[i:i + cfg.batch_size]
            x = gpu_augment(make_batch(images, ids), gen)
            t = torch.from_numpy(y[ids]).to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE.type, dtype=torch.float16):
                logits = model(x)
            loss = criterion(logits.float(), t)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(model)
            total += loss.item()
            correct += int((logits.argmax(1) == t).sum())
            seen += len(ids)
            n_batches += 1
            if cfg.max_train_batches and n_batches >= cfg.max_train_batches:
                break

        z_va = predict_logits(ema.model, images, va, cfg.eval_batch_size, tta=False)
        val_pred = z_va.argmax(1)
        val_f1 = f1_score(y[va], val_pred, average="macro")
        with torch.no_grad():
            val_loss = criterion(torch.from_numpy(z_va).float().to(DEVICE),
                                 torch.from_numpy(y[va]).to(DEVICE)).item()
        # train metrics are on augmented batches with the live weights; validation uses the EMA weights
        history.append({"epoch": epoch, "train_loss": total / max(n_batches, 1),
                        "train_acc": correct / max(seen, 1), "val_loss": float(val_loss),
                        "val_acc": float((val_pred == y[va]).mean()),
                        "val_macro_f1": float(val_f1), "seconds": time.time() - t0})
        line = (f"{name} ep{epoch:02d} loss={total / max(n_batches, 1):.4f} "
                f"valF1={val_f1:.4f} t={time.time() - t0:.0f}s")
        with open(run_dir / "train.log", "a", encoding="utf-8") as log:
            log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {line}\n")
        if verbose:
            print("  " + line, flush=True)
        if val_f1 > best:
            best, bad = val_f1, 0
            torch.save(ema.model.state_dict(), ckpt_f)
        else:
            bad += 1
            if bad >= cfg.patience:
                break

    model.load_state_dict(torch.load(ckpt_f, map_location=DEVICE))
    np.savez_compressed(
        run_dir / f"{name}.npz",
        val_ids=va, y_val=y[va], z_val=predict_logits(model, images, va, cfg.eval_batch_size),
        test_ids=te, y_test=y[te], z_test=predict_logits(model, images, te, cfg.eval_batch_size))
    result = {"name": name, "protocol": protocol, "arch": arch, "loss": loss_name,
              "fold": fold, "seed": seed, "best_val_macro_f1": float(best),
              "best_epoch": int(np.argmax([h["val_macro_f1"] for h in history]) + 1),
              "epochs_run": len(history), "minutes": (time.time() - t0) / 60,
              "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
              "params_M": n_params(model),
              "peak_gpu_mb": torch.cuda.max_memory_allocated() / 1e6 if DEVICE.type == "cuda" else 0,
              "config": asdict(cfg), "history": history}
    done_f.write_text(json.dumps(result, indent=1))  # written last: marks the run done
    del model, ema, opt, scaler
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return result


def run_matrix() -> list[tuple]:
    """Every training run, most important first.

    1. Main study: strict grouping, 3 models x 2 losses x 5 folds.
    2. Capacity control: ConvNeXt-Tiny, weighted CE, 5 folds.
    3. Leakage ladder (RQ1): the same 3 models on looser protocols, 3 folds,
       weighted CE, plus focal loss on the random protocol.
    """
    archs = ["cnn", "vit", "hybrid"]
    runs = [(MAIN_PROTOCOL, a, l, k) for a in archs for l in ("wce", "focal") for k in range(N_FOLDS)]
    runs += [(MAIN_PROTOCOL, "convnext", "wce", k) for k in range(N_FOLDS)]
    for p in ("random", "phash0", "phash2"):
        runs += [(p, a, "wce", k) for a in archs for k in range(3)]
    runs += [("random", a, "focal", k) for a in archs for k in range(3)]
    return runs


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def load_runs(run_dir) -> dict:
    """Completed runs only, keyed by (protocol, arch, loss, fold)."""
    runs = {}
    for f in sorted(Path(run_dir).glob("*.json")):
        r = json.loads(f.read_text())
        z = np.load(f.with_suffix(".npz"))
        runs[(r["protocol"], r["arch"], r["loss"], r["fold"])] = {
            **{k: z[k] for k in z.files}, "meta": r}
    return runs


def fit_temperature(z_val, y_val) -> float:
    """Temperature that minimises validation NLL (Guo et al., 2017)."""
    z = torch.tensor(z_val, dtype=torch.float64)
    t = torch.tensor(np.asarray(y_val))
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z / log_t.exp(), t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp())


def ece(y, p, bins: int = 15) -> float:
    """Expected calibration error of the top-class confidence."""
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(total)


def reliability(y, p, bins: int = 10) -> pd.DataFrame:
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            rows.append({"bin_mid": (lo + hi) / 2, "confidence": conf[m].mean(),
                         "accuracy": (pred[m] == y[m]).mean(), "n": int(m.sum())})
    return pd.DataFrame(rows)


def full_metrics(y, p) -> dict:
    """Every metric reported in the study, from labels and probabilities."""
    y, p = np.asarray(y), np.asarray(p)
    pred = p.argmax(1)
    yb = label_binarize(y, classes=range(N_CLASSES))
    prec, rec, f1, _ = precision_recall_fscore_support(y, pred, labels=range(N_CLASSES), zero_division=0)
    cm = confusion_matrix(y, pred, labels=range(N_CLASSES))
    row = {"accuracy": accuracy_score(y, pred),
           "balanced_accuracy": balanced_accuracy_score(y, pred),
           "macro_precision": prec.mean(), "macro_recall": rec.mean(),
           "macro_f1": f1.mean(), "weighted_f1": f1_score(y, pred, average="weighted"),
           "mcc": matthews_corrcoef(y, pred), "kappa": cohen_kappa_score(y, pred),
           "roc_auc_macro": roc_auc_score(yb, p, average="macro"),
           "pr_auc_macro": average_precision_score(yb, p, average="macro"),
           "ece": ece(y, p), "brier": float(((p - yb) ** 2).sum(1).mean())}
    for i, c in enumerate(CLASSES):
        tn = cm.sum() - cm[i].sum() - cm[:, i].sum() + cm[i, i]
        fp = cm[:, i].sum() - cm[i, i]
        row[f"{c}_precision"], row[f"{c}_recall"], row[f"{c}_f1"] = prec[i], rec[i], f1[i]
        row[f"{c}_specificity"] = tn / (tn + fp) if tn + fp else np.nan
    return row


def calibrated_probs(run) -> tuple[np.ndarray, np.ndarray, float]:
    """Validation and test probabilities after temperature scaling fitted on
    that fold's validation set (never on test)."""
    t = fit_temperature(run["z_val"], run["y_val"])
    return softmax(run["z_val"], t), softmax(run["z_test"], t), t


def fold_table(runs, calibrated: bool = True) -> pd.DataFrame:
    """Held-out test metrics of every single fold model."""
    rows = []
    for (proto, arch, loss, fold), r in runs.items():
        _, p_test, t = calibrated_probs(r) if calibrated else (None, softmax(r["z_test"]), 1.0)
        rows.append({"protocol": proto, "arch": arch, "loss": loss, "fold": fold,
                     "temperature": t, **full_metrics(r["y_test"], p_test)})
    return pd.DataFrame(rows)


def cv_table(runs) -> pd.DataFrame:
    """Cross-validation metrics: each fold model on its own validation fold.
    Early stopping used the same fold, so these are slightly optimistic."""
    rows = []
    for (proto, arch, loss, fold), r in runs.items():
        rows.append({"protocol": proto, "arch": arch, "loss": loss, "fold": fold,
                     **full_metrics(r["y_val"], softmax(r["z_val"]))})
    return pd.DataFrame(rows)


def ensemble_probs(runs, protocol, arch, loss, folds=None, calibrated=True):
    """Mean calibrated test probabilities over fold models (as in
    Muhammad & Abrahim, 2026). Returns (test_ids, y_test, p)."""
    keys = [k for k in runs if k[:3] == (protocol, arch, loss) and (folds is None or k[3] in folds)]
    if not keys:
        raise KeyError((protocol, arch, loss))
    ref = runs[keys[0]]
    ps = []
    for k in keys:
        assert np.array_equal(runs[k]["test_ids"], ref["test_ids"])
        ps.append(calibrated_probs(runs[k])[1] if calibrated else softmax(runs[k]["z_test"]))
    return ref["test_ids"], ref["y_test"], np.mean(ps, axis=0)


def late_fusion_runs(runs, protocol=MAIN_PROTOCOL, loss="wce", a="cnn", b="vit") -> dict:
    """Average the calibrated probabilities of two separately trained models,
    fold by fold. Same parameters as the two models, no feature fusion."""
    out = {}
    for k in range(N_FOLDS):
        ra, rb = runs.get((protocol, a, loss, k)), runs.get((protocol, b, loss, k))
        if ra is None or rb is None:
            continue
        ta, tb = fit_temperature(ra["z_val"], ra["y_val"]), fit_temperature(rb["z_val"], rb["y_val"])
        out[(protocol, "late_fusion", loss, k)] = {
            "test_ids": ra["test_ids"], "y_test": ra["y_test"],
            "val_ids": ra["val_ids"], "y_val": ra["y_val"],
            # log of averaged probabilities acts as logits at temperature 1
            "z_val": np.log((softmax(ra["z_val"], ta) + softmax(rb["z_val"], tb)) / 2 + 1e-12),
            "z_test": np.log((softmax(ra["z_test"], ta) + softmax(rb["z_test"], tb)) / 2 + 1e-12),
            "meta": {"arch": "late_fusion"}}
    return out


def summarise(table, keys=("protocol", "arch", "loss"), cols=None) -> pd.DataFrame:
    """Mean +/- SD across folds, as text ready for a results table."""
    cols = cols or [c for c in table.columns if c not in {*keys, "fold", "temperature"}]
    g = table.groupby(list(keys))
    mean, std = g[cols].mean(), g[cols].std(ddof=1).fillna(0)
    out = mean.map(lambda v: f"{v:.4f}") + " ± " + std.map(lambda v: f"{v:.4f}")
    out.insert(0, "n_folds", g.size())
    return out


def group_bootstrap(y, p, groups, metrics=("accuracy", "macro_f1", "roc_auc_macro", "Stone_f1"),
                    n_boot: int = 2000, seed: int = 42) -> pd.DataFrame:
    """95% CI by resampling whole pHash groups, so near-duplicate slices move
    together and the CI reflects how few independent scans the test set has."""
    y, p, groups = np.asarray(y), np.asarray(p), np.asarray(groups)
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    members = {g: np.nonzero(groups == g)[0] for g in uniq}
    point = full_metrics(y, p)
    draws = {m: [] for m in metrics}
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.choice(uniq, size=len(uniq))])
        if len(np.unique(y[idx])) < N_CLASSES:
            continue
        r = full_metrics(y[idx], p[idx])
        for m in metrics:
            draws[m].append(r[m])
    def pct(v, q):
        return float(np.percentile(v, q)) if len(v) else float("nan")

    return pd.DataFrame({m: {"estimate": point[m], "ci_low": pct(draws[m], 2.5),
                             "ci_high": pct(draws[m], 97.5), "n_boot": len(draws[m])}
                         for m in metrics}).T


def mcnemar_exact(y, pred_a, pred_b) -> dict:
    """Exact McNemar test on paired predictions over the same test images."""
    a_ok, b_ok = pred_a == y, pred_b == y
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    p = 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue
    return {"a_only_correct": b, "b_only_correct": c, "p_value": float(p)}


def holm(pvalues) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def mcnemar_table(runs, archs, losses, protocol=MAIN_PROTOCOL) -> pd.DataFrame:
    """McNemar on the held-out test for every model pair: once for the fold
    ensembles and once per fold. Holm-corrected within each of the two families."""
    rows = []
    for loss in losses:
        for a, b in combinations(archs, 2):
            try:
                ids, y, pa = ensemble_probs(runs, protocol, a, loss)
                _, _, pb = ensemble_probs(runs, protocol, b, loss)
            except KeyError:
                continue
            rows.append({"family": "ensemble", "loss": loss, "model_a": a, "model_b": b, "fold": "all",
                         "acc_a": (pa.argmax(1) == y).mean(), "acc_b": (pb.argmax(1) == y).mean(),
                         **mcnemar_exact(y, pa.argmax(1), pb.argmax(1))})
            for k in range(N_FOLDS):
                ra, rb = runs.get((protocol, a, loss, k)), runs.get((protocol, b, loss, k))
                if ra is None or rb is None:
                    continue
                pa_k, pb_k = calibrated_probs(ra)[1].argmax(1), calibrated_probs(rb)[1].argmax(1)
                rows.append({"family": "per_fold", "loss": loss, "model_a": a, "model_b": b, "fold": k,
                             "acc_a": (pa_k == ra["y_test"]).mean(), "acc_b": (pb_k == rb["y_test"]).mean(),
                             **mcnemar_exact(ra["y_test"], pa_k, pb_k)})
    df = pd.DataFrame(rows)
    if len(df):
        df["p_holm"] = np.nan
        for fam, idx in df.groupby("family").groups.items():
            df.loc[idx, "p_holm"] = holm(df.loc[idx, "p_value"])
        df["significant_0.05"] = df["p_holm"] < 0.05
    return df


# --------------------------------------------------------------------------
# Explainability
# --------------------------------------------------------------------------
def load_model(run_dir, protocol, arch, loss, fold, pretrained=False) -> KidneyNet:
    model = KidneyNet(arch, pretrained=pretrained).to(DEVICE)
    f = Path(run_dir) / "ckpt" / f"{run_name(protocol, arch, loss, fold)}.pt"
    model.load_state_dict(torch.load(f, map_location=DEVICE))
    return model.eval()


def _unit(maps):
    lo = maps.amin(dim=(1, 2), keepdim=True)
    hi = maps.amax(dim=(1, 2), keepdim=True)
    return (maps - lo) / (hi - lo + 1e-8)


def _cam_layer(model):
    if model.arch in {"cnn", "hybrid"}:
        return model.cnn.bn2
    if model.arch == "convnext":
        return model.branches["convnext"].stages[-1]
    raise ValueError("Grad-CAM needs a convolutional branch")


def grad_cam(model, x, target) -> torch.Tensor:
    """Grad-CAM on the last convolutional stage. In the hybrid this explains
    the CNN branch only; attention_rollout covers its ViT branch."""
    store = {}

    def hook(_, __, out):
        store["a"] = out
        out.register_hook(lambda g: store.__setitem__("g", g))

    handle = _cam_layer(model).register_forward_hook(hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(x.clone().requires_grad_(True))
        logits.gather(1, target[:, None]).sum().backward()
    finally:
        handle.remove()
    weights = store["g"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * store["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
    return _unit(cam[:, 0].detach())


@torch.no_grad()
def attention_rollout(model, x) -> torch.Tensor:
    """Attention rollout (Abnar & Zuidema, 2020) from the CLS token of the
    ViT branch (ViT-Small, or the hybrid's ViT branch)."""
    vit = model.vit
    maps, handles = [], []
    for blk in vit.blocks:
        blk.attn.fused_attn = False  # the fused kernel never exposes attention
        handles.append(blk.attn.attn_drop.register_forward_hook(
            lambda _, __, out: maps.append(out.detach())))
    try:
        model(x)
    finally:
        for h in handles:
            h.remove()
        for blk in vit.blocks:
            blk.attn.fused_attn = True
    tokens = maps[0].size(-1)
    eye = torch.eye(tokens, device=x.device)
    roll = eye.expand(x.size(0), -1, -1)
    for a in maps:
        a = 0.5 * a.mean(1) + 0.5 * eye
        roll = (a / a.sum(-1, keepdim=True)) @ roll
    side = int(math.sqrt(tokens - 1))
    cls = roll[:, 0, 1:].reshape(-1, 1, side, side)
    cls = F.interpolate(cls, size=x.shape[-2:], mode="bilinear", align_corners=False)
    return _unit(cls[:, 0])


def blur_fill(x, sigma: float = 8.0) -> torch.Tensor:
    """Heavily blurred copy of x, used to fill removed pixels, so removed
    regions look like out-of-focus tissue rather than black holes."""
    radius = int(3 * sigma)
    t = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = (k / k.sum()).view(1, 1, 1, -1).repeat(x.size(1), 1, 1, 1)
    out = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="reflect"), k, groups=x.size(1))
    return F.conv2d(F.pad(out, (0, 0, radius, radius), mode="reflect"),
                    k.transpose(2, 3), groups=x.size(1))


@torch.no_grad()
def occlusion(model, x, target, patch: int = 16, batch: int = 64) -> torch.Tensor:
    """Model-agnostic map: drop in true-class probability when each 16x16
    patch is replaced by its blurred version. Explains the whole model, so it
    covers both branches of the hybrid and allows a like-for-like comparison."""
    b, _, h, w = x.shape
    fill = blur_fill(x)
    gh, gw = h // patch, w // patch
    with torch.autocast(DEVICE.type, dtype=torch.float16):
        base = model(x).float().softmax(1).gather(1, target[:, None])[:, 0]
    drops = torch.zeros(b, gh * gw, device=x.device)
    positions = [(i, j) for i in range(gh) for j in range(gw)]
    for n in range(b):
        xi, fi = x[n:n + 1], fill[n:n + 1]
        for s in range(0, len(positions), batch):
            chunk = positions[s:s + batch]
            xs = xi.repeat(len(chunk), 1, 1, 1)
            for m, (i, j) in enumerate(chunk):
                sl = (slice(None), slice(i * patch, (i + 1) * patch), slice(j * patch, (j + 1) * patch))
                xs[m][sl] = fi[0][sl]
            with torch.autocast(DEVICE.type, dtype=torch.float16):
                p = model(xs).float().softmax(1)[:, target[n]]
            drops[n, s:s + len(chunk)] = base[n] - p
    maps = drops.view(b, 1, gh, gw).clamp_min(0)
    maps = F.interpolate(maps, size=(h, w), mode="bilinear", align_corners=False)
    return _unit(maps[:, 0])


METHODS = {"gradcam": "Grad-CAM", "rollout": "Attention rollout", "occlusion": "Occlusion"}


def methods_for(arch) -> list[str]:
    return {"cnn": ["gradcam", "occlusion"], "vit": ["rollout", "occlusion"],
            "hybrid": ["gradcam", "rollout", "occlusion"],
            "convnext": ["gradcam", "occlusion"]}[arch]


def explain(model, x, target, method) -> torch.Tensor:
    if method == "gradcam":
        return grad_cam(model, x, target)
    if method == "rollout":
        return attention_rollout(model, x)
    if method == "occlusion":
        return occlusion(model, x, target)
    raise ValueError(method)


@torch.no_grad()
def perturbation_curve(model, x, target, sal, fill, steps: int = 20,
                       most_first: bool = True) -> np.ndarray:
    """Confidence in the target class as pixels are replaced by `fill`, in
    steps of 1/steps of the image. most_first=True is MoRF (the deletion
    test), False is LeRF. Returns shape (B, steps + 1)."""
    b, _, h, w = x.shape
    sal = sal + 1e-6 * torch.rand_like(sal)  # break ties in flat maps
    rank = sal.flatten(1).argsort(dim=1, descending=most_first).argsort(dim=1)
    curves = []
    for k in range(steps + 1):
        gone = (rank < int(round(k / steps * h * w))).view(b, 1, h, w)
        xk = torch.where(gone, fill, x)
        with torch.autocast(DEVICE.type, dtype=torch.float16):
            p = model(xk).float().softmax(1)
        if not torch.isfinite(p).all():  # float16 overflow on odd inputs: redo in float32
            p = model(xk).float().softmax(1)
        curves.append(p.gather(1, target[:, None])[:, 0])
    return torch.stack(curves, 1).cpu().numpy()


def curve_auc(curves: np.ndarray) -> np.ndarray:
    return np.trapezoid(curves, dx=1 / (curves.shape[1] - 1), axis=1)


def pick_explain_ids(y, correct, ids, per_class: int, seed: int = 42) -> np.ndarray:
    """The same number of correctly classified test images from each class."""
    rng = np.random.default_rng(seed)
    chosen = []
    for c in range(N_CLASSES):
        pool = ids[(y == c) & correct]
        chosen.append(rng.choice(pool, size=min(per_class, len(pool)), replace=False))
    return np.concatenate(chosen)


def faithfulness(model, images, y_all, ids, methods, batch_size=16, steps=20, seed=42) -> dict:
    """MoRF and LeRF curves per method, plus a random order, all with the same
    blurred fill. Score per image = AUC(LeRF) - AUC(MoRF), higher is better
    (Samek et al., 2017). Returns {method: {"morf", "lerf"}, "random": ...}."""
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    out = {m: {"morf": [], "lerf": []} for m in methods}
    out["random"] = []
    for i in range(0, len(ids), batch_size):
        b = ids[i:i + batch_size]
        x = make_batch(images, b).expand(-1, 3, -1, -1).contiguous()
        t = torch.from_numpy(np.asarray(y_all)[b]).to(DEVICE)
        fill = blur_fill(x)
        for m in methods:
            s = explain(model, x, t, m)
            out[m]["morf"].append(perturbation_curve(model, x, t, s, fill, steps, True))
            out[m]["lerf"].append(perturbation_curve(model, x, t, s, fill, steps, False))
        noise = torch.rand(x.shape[0], *x.shape[-2:], device=DEVICE, generator=gen)
        out["random"].append(perturbation_curve(model, x, t, noise, fill, steps, True))
    for m in methods:
        out[m] = {k: np.concatenate(v) for k, v in out[m].items()}
    out["random"] = np.concatenate(out["random"])
    return out


def randomisation_check(model, arch, images, y_all, ids, methods, batch_size=16) -> dict:
    """Model-parameter randomisation test (Adebayo et al., 2018): Spearman
    correlation between maps of the trained model and of the same
    architecture with random weights. A faithful method gives low correlation."""
    rand = KidneyNet(arch, pretrained=False).to(DEVICE).eval()
    out = {m: [] for m in methods}
    for i in range(0, len(ids), batch_size):
        b = ids[i:i + batch_size]
        x = make_batch(images, b).expand(-1, 3, -1, -1).contiguous()
        t = torch.from_numpy(np.asarray(y_all)[b]).to(DEVICE)
        for m in methods:
            a = F.avg_pool2d(explain(model, x, t, m)[:, None], 8)[:, 0].flatten(1).cpu().numpy()
            r = F.avg_pool2d(explain(rand, x, t, m)[:, None], 8)[:, 0].flatten(1).cpu().numpy()
            out[m] += [spearmanr(a[j], r[j]).statistic for j in range(len(b))]
    del rand
    return {m: np.nan_to_num(np.array(v)) for m, v in out.items()}


# --------------------------------------------------------------------------
# Shortcut tests
# --------------------------------------------------------------------------
def body_mask(img: np.ndarray, thresh: int = 8) -> np.ndarray:
    """Approximate mask of the patient's body in a CT slice.

    Pixels above a low threshold are closed, then opened (which detaches the
    thin scanner table), the largest connected region is kept and its convex
    hull filled, so dark fat and bowel gas inside the body are included.
    Everything outside is table, air or text. Checked visually in section 8.
    """
    from matplotlib.path import Path as MPath
    from scipy.spatial import ConvexHull

    m = ndimage.binary_closing(img > thresh, iterations=2)
    m = ndimage.binary_opening(m, iterations=4)
    lab, n = ndimage.label(m)
    if n == 0:
        return np.ones_like(img, dtype=bool)
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    comp = lab == (np.argmax(sizes) + 1)
    pts = np.argwhere(comp)
    if len(pts) < 3:
        return np.ones_like(img, dtype=bool)
    hull = pts[ConvexHull(pts).vertices]
    rr, cc = np.mgrid[:img.shape[0], :img.shape[1]]
    inside = MPath(hull).contains_points(np.c_[rr.ravel(), cc.ravel()], radius=1)
    return inside.reshape(img.shape) | comp


def body_masks(images, ids) -> np.ndarray:
    return np.stack([body_mask(images[i]) for i in ids])


@torch.no_grad()
def masked_accuracy(model, images, y_all, ids, masks, batch_size=64) -> dict:
    """Accuracy on the original images, with everything outside the body set
    to black, and with only the body removed (blurred). If the model relied on
    the table or background, the second number would fall and the third
    would stay high."""
    y_all = np.asarray(y_all)
    res = {"original": [], "outside_body_removed": [], "body_removed": []}
    for i in range(0, len(ids), batch_size):
        b = ids[i:i + batch_size]
        x = make_batch(images, b)
        m = torch.from_numpy(masks[i:i + batch_size]).to(DEVICE)[:, None]
        variants = {"original": x, "outside_body_removed": x * m,
                    "body_removed": torch.where(m, blur_fill(x, 16.0), x)}
        for k, v in variants.items():
            with torch.autocast(DEVICE.type, dtype=torch.float16):
                res[k].append(model(v).float().argmax(1).cpu().numpy())
    return {k: float((np.concatenate(v) == y_all[ids]).mean()) for k, v in res.items()}


def saliency_inside_body(sal: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Share of each map's total saliency that falls inside the body mask."""
    s = sal.reshape(len(sal), -1)
    m = masks.reshape(len(masks), -1)
    return (s * m).sum(1) / (s.sum(1) + 1e-8)
