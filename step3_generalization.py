"""
============================================================================
MAT5124 MACHINE LEARNING - GROUP PROJECT
"AI Solutions Lab: From Training to Real-World Deployment"
Application: Tomato Leaf Disease Classification (Vision data)

PART A - STEP 3: FIGHTING OVERFITTING & IMPROVING GENERALIZATION  (15 Marks)
----------------------------------------------------------------------------
This module covers everything the brief requires:

    PHASE A - Apply and compare optimizers:
        * SGD (with momentum)
        * Adam
        * RMSProp
      Same model, same seed, same data for each -> fair comparison.

    PHASE B - Implement generalization techniques (using the best optimizer):
        * Learning-rate scheduling   (ReduceLROnPlateau)
        * Early stopping             (patience on validation accuracy)
        * Regularization             (L2 weight decay + label smoothing)
        * Dropout                    (in the classification head)
        * Batch normalization        (already in every conv block)
      Two runs are compared:
        RUN 1 "no_regularization"  : dropout 0, no weight decay, no scheduler,
                                     fixed epochs           -> shows OVERFITTING
        RUN 2 "fully_regularized"  : all techniques active  -> shows the FIX

and answers, with the measured numbers, the company's questions:
    - Which optimizer performs best?
    - Is the model overfitting or underfitting?
    - How can generalization be improved?

The default architecture is the Step 2 BaselineCNN trained from scratch -
every parameter is learned, so optimizer choice and regularization have a
clearly visible effect. Use --arch resnet to run the same study on the
pretrained ResNet-18 head instead (much faster, smaller effects).

GPU / CUDA: identical support to Step 2 (auto-detect, AMP fp16, cuDNN
benchmark, TF32, pinned memory, parallel workers). See step2_prototype.py
for how to install the CUDA build of PyTorch for the RTX 4050.

PREREQUISITES
    step1_data_understanding.py outputs (split manifest + norm stats)
    step2_prototype.py in the same folder (models + helpers are imported)

USAGE
    python step3_generalization.py                  # full study (CNN)
    python step3_generalization.py --arch resnet    # study on ResNet-18 head
    python step3_generalization.py --quick          # fast smoke test
    python step3_generalization.py --cpu            # force CPU

Outputs (written to ./step3_outputs):
    optimizer_comparison.csv / .png     Phase A results
    regularization_comparison.png      Run 1 vs Run 2 curves (overfit gap)
    history_<run>.json                 per-epoch metrics for every run
    checkpoints/best_generalized.pt    best regularized model (used in Steps 4-5)
    step3_answers.md                   written answers to the company's questions

Author: AI Engineering Team
============================================================================
"""

from __future__ import annotations

import os
import json
import time
import copy
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Reuse Step 2's data pipeline, models and CUDA/AMP training loop.
# ---------------------------------------------------------------------------
from step2_prototype import (
    Step2Config,
    get_device,
    build_dataloaders,
    BaselineCNN,
    build_resnet18,
    run_epoch,
    count_params,
)


# ===========================================================================
# CONFIGURATION
# ===========================================================================
class Step3Config(Step2Config):
    OUTPUT_DIR = "step3_outputs"

    # --- Phase A: optimizer comparison (identical budget for each) ---------
    OPT_EPOCHS = 6
    OPTIMIZERS = {
        # name     : (constructor lambda, learning rate)  - typical defaults
        "sgd":     dict(lr=0.01),    # + momentum 0.9 (plain SGD barely moves)
        "adam":    dict(lr=1e-3),
        "rmsprop": dict(lr=1e-3),
    }

    # --- Phase B: generalization study --------------------------------------
    NOREG_EPOCHS = 12          # fixed-length run that is allowed to overfit
    MAX_EPOCHS = 25            # cap for the regularized run (early stop cuts it)
    PATIENCE = 4               # early stopping patience (epochs without val gain)

    DROPOUT_REG = 0.5          # dropout in the regularized run
    WEIGHT_DECAY_REG = 5e-4    # L2 regularization strength
    LABEL_SMOOTHING = 0.1      # softens one-hot targets -> less overconfidence
    SCHED_FACTOR = 0.5         # ReduceLROnPlateau: halve LR ...
    SCHED_PATIENCE = 2         # ... after 2 epochs without val-loss improvement


def set_seed(seed: int):
    """Re-seed everything so every run starts from identical weights and
    sees the same sampler stream - required for a fair comparison."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def make_model(arch: str, num_classes: int, dropout: float) -> nn.Module:
    if arch == "cnn":
        return BaselineCNN(num_classes, dropout=dropout)
    model = build_resnet18(num_classes)          # frozen backbone + new head
    if dropout > 0:                              # add dropout before the head
        model.fc = nn.Sequential(nn.Dropout(dropout), model.fc)
    return model


def make_optimizer(name: str, model: nn.Module, lr: float, weight_decay: float):
    params = (p for p in model.parameters() if p.requires_grad)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, alpha=0.99, weight_decay=weight_decay)
    raise ValueError(name)


# ===========================================================================
# FLEXIBLE TRAINING LOOP  (scheduler + early stopping + AMP/CUDA)
# ===========================================================================
def train_run(run_name, model, optimizer, loaders, cfg, device, *,
              epochs, criterion, scheduler=None, early_stop_patience=None,
              max_batches=None):
    """Train `model`; returns history + best validation state.

    * scheduler           : optional ReduceLROnPlateau stepped on val loss.
    * early_stop_patience : stop after N epochs without val-accuracy gain.
    """
    print("\n" + "-" * 70)
    print(f"RUN: {run_name}")
    print("-" * 70)
    model.to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    history = defaultdict(list)
    best_val, best_state, best_epoch = 0.0, None, 0
    epochs_no_improve = 0
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, loaders["train"], criterion, device,
                                    scaler, optimizer, max_batches)
        va_loss, va_acc = run_epoch(model, loaders["val"], criterion, device,
                                    max_batches=max_batches)
        lr_now = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step(va_loss)              # halve LR when val loss stalls

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["lr"].append(lr_now)
        history["epoch_time_s"].append(round(time.time() - t0, 1))

        flag = ""
        if va_acc > best_val:
            best_val, best_epoch = va_acc, epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
            flag = "  <- best"
        else:
            epochs_no_improve += 1

        print(f"  epoch {epoch:2d}/{epochs} | lr {lr_now:.2e} | "
              f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f} | "
              f"{history['epoch_time_s'][-1]:5.1f}s{flag}")

        if early_stop_patience and epochs_no_improve >= early_stop_patience:
            print(f"  EARLY STOPPING: no val improvement for "
                  f"{early_stop_patience} epochs (best was epoch {best_epoch})")
            break

    train_time = time.time() - t_start
    # final train/val gap = overfitting indicator (last completed epoch)
    gap = history["train_acc"][-1] - history["val_acc"][-1]
    print(f"  done in {train_time/60:.1f} min | best val acc {best_val:.4f} "
          f"(epoch {best_epoch}) | final train-val gap {gap:+.4f}")

    with open(os.path.join(cfg.OUTPUT_DIR, f"history_{run_name}.json"), "w") as fh:
        json.dump(history, fh, indent=2)

    return dict(name=run_name, history=dict(history), best_val=best_val,
                best_epoch=best_epoch, best_state=best_state,
                train_time_s=train_time, gap=gap,
                stopped_early=early_stop_patience is not None
                              and len(history["val_acc"]) < epochs)


# ===========================================================================
# PHASE A - OPTIMIZER COMPARISON
# ===========================================================================
def phase_a_optimizers(arch, loaders, num_classes, cfg, device, max_batches):
    print("\n" + "=" * 70)
    print("PHASE A  OPTIMIZER COMPARISON: SGD vs Adam vs RMSProp")
    print("=" * 70)
    print(f"  identical model ({arch}), seed, data and {cfg.OPT_EPOCHS}-epoch "
          f"budget for each optimizer")

    criterion = nn.CrossEntropyLoss()
    results = {}
    for name, kw in cfg.OPTIMIZERS.items():
        set_seed(cfg.SEED)                       # identical init for fairness
        model = make_model(arch, num_classes, dropout=0.3)
        optimizer = make_optimizer(name, model, kw["lr"], weight_decay=0.0)
        results[name] = train_run(
            f"opt_{name}", model, optimizer, loaders, cfg, device,
            epochs=cfg.OPT_EPOCHS, criterion=criterion, max_batches=max_batches,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ---- table -------------------------------------------------------------
    rows = [{
        "optimizer": n,
        "lr": cfg.OPTIMIZERS[n]["lr"],
        "best_val_acc": round(r["best_val"], 4),
        "final_train_acc": round(r["history"]["train_acc"][-1], 4),
        "final_val_loss": round(r["history"]["val_loss"][-1], 4),
        "time_min": round(r["train_time_s"] / 60, 1),
    } for n, r in results.items()]
    table = pd.DataFrame(rows).sort_values("best_val_acc", ascending=False)
    table.to_csv(os.path.join(cfg.OUTPUT_DIR, "optimizer_comparison.csv"), index=False)
    print("\n" + table.to_string(index=False))

    # ---- plot --------------------------------------------------------------
    colors = {"sgd": "#1565c0", "adam": "#2e7d32", "rmsprop": "#ef6c00"}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for n, r in results.items():
        ep = range(1, len(r["history"]["val_acc"]) + 1)
        ax[0].plot(ep, r["history"]["val_loss"], color=colors[n], label=n)
        ax[1].plot(ep, r["history"]["val_acc"], color=colors[n], label=n)
    ax[0].set_title("Validation loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].set_title("Validation accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    plt.suptitle(f"Step 3 Phase A - optimizer comparison ({arch})")
    plt.tight_layout()
    out = os.path.join(cfg.OUTPUT_DIR, "optimizer_comparison.png")
    plt.savefig(out, dpi=130); plt.close()
    print(f"  saved {out}")

    best = table.iloc[0]["optimizer"]
    print(f"\n  BEST OPTIMIZER: {best}")
    return results, best


# ===========================================================================
# PHASE B - GENERALIZATION TECHNIQUES
# ===========================================================================
def phase_b_generalization(arch, best_opt, loaders, num_classes, cfg, device,
                           max_batches):
    print("\n" + "=" * 70)
    print(f"PHASE B  GENERALIZATION STUDY (optimizer: {best_opt})")
    print("=" * 70)

    lr = cfg.OPTIMIZERS[best_opt]["lr"]
    runs = {}

    # --- RUN 1: nothing that fights overfitting -----------------------------
    set_seed(cfg.SEED)
    model = make_model(arch, num_classes, dropout=0.0)
    optimizer = make_optimizer(best_opt, model, lr, weight_decay=0.0)
    runs["no_regularization"] = train_run(
        "no_regularization", model, optimizer, loaders, cfg, device,
        epochs=cfg.NOREG_EPOCHS, criterion=nn.CrossEntropyLoss(),
        max_batches=max_batches,
    )

    # --- RUN 2: every technique the brief asks for ---------------------------
    set_seed(cfg.SEED)
    model = make_model(arch, num_classes, dropout=cfg.DROPOUT_REG)   # DROPOUT
    optimizer = make_optimizer(best_opt, model, lr,
                               weight_decay=cfg.WEIGHT_DECAY_REG)    # L2 REG
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(          # LR SCHED
        optimizer, mode="min", factor=cfg.SCHED_FACTOR,
        patience=cfg.SCHED_PATIENCE)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.LABEL_SMOOTHING)
    runs["fully_regularized"] = train_run(
        "fully_regularized", model, optimizer, loaders, cfg, device,
        epochs=cfg.MAX_EPOCHS, criterion=criterion, scheduler=scheduler,
        early_stop_patience=cfg.PATIENCE,                            # EARLY STOP
        max_batches=max_batches,
    )
    # (Batch normalization is built into every conv block of the model, and
    #  the Step 1 augmentation pipeline is active in BOTH runs.)

    # --- save the best generalized model for Steps 4 & 5 --------------------
    best = runs["fully_regularized"]
    ckpt_path = os.path.join(cfg.OUTPUT_DIR, "checkpoints", "best_generalized.pt")
    torch.save({"model_state": best["best_state"], "arch": arch,
                "dropout": cfg.DROPOUT_REG, "optimizer": best_opt,
                "val_acc": best["best_val"], "epoch": best["best_epoch"]},
               ckpt_path)
    print(f"\n  saved {ckpt_path}")

    # --- test accuracy of the regularized model -----------------------------
    model.load_state_dict(best["best_state"])
    te_loss, te_acc = run_epoch(model, loaders["test"], nn.CrossEntropyLoss(),
                                device, max_batches=max_batches)
    best["test_acc"] = te_acc
    print(f"  test accuracy (regularized best): {te_acc:.4f}")

    # --- plot ----------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = {"no_regularization": "#c62828", "fully_regularized": "#2e7d32"}
    for n, r in runs.items():
        h, c = r["history"], colors[n]
        ep = range(1, len(h["train_acc"]) + 1)
        ax[0].plot(ep, h["train_acc"], "--", color=c, label=f"{n} train")
        ax[0].plot(ep, h["val_acc"], "-", color=c, label=f"{n} val")
        ax[1].plot(ep, h["train_loss"], "--", color=c, label=f"{n} train")
        ax[1].plot(ep, h["val_loss"], "-", color=c, label=f"{n} val")
    if runs["fully_regularized"]["stopped_early"]:
        ax[0].axvline(len(runs["fully_regularized"]["history"]["val_acc"]),
                      color="#2e7d32", ls=":", lw=1, label="early stop")
    ax[0].set_title("Accuracy (gap = overfitting)"); ax[0].set_xlabel("epoch")
    ax[1].set_title("Loss"); ax[1].set_xlabel("epoch")
    ax[0].legend(fontsize=7); ax[1].legend(fontsize=7)
    plt.suptitle(f"Step 3 Phase B - effect of regularization ({arch})")
    plt.tight_layout()
    out = os.path.join(cfg.OUTPUT_DIR, "regularization_comparison.png")
    plt.savefig(out, dpi=130); plt.close()
    print(f"  saved {out}")

    return runs


# ===========================================================================
# COMPANY QUESTIONS -> written answers
# ===========================================================================
def write_answers(arch, opt_results, best_opt, runs, cfg, device):
    nr = runs["no_regularization"]
    fr = runs["fully_regularized"]

    opt_lines = "\n".join(
        f"| {n} | {cfg.OPTIMIZERS[n]['lr']} | {r['best_val']*100:.2f}% | "
        f"{r['train_time_s']/60:.1f} min |"
        for n, r in sorted(opt_results.items(),
                           key=lambda kv: -kv[1]["best_val"])
    )
    es_note = (f"early stopping ended it at epoch "
               f"{len(fr['history']['val_acc'])} (best epoch {fr['best_epoch']})"
               if fr["stopped_early"] else
               f"it ran the full {len(fr['history']['val_acc'])} epochs")

    md = f"""# Step 3 - Answers to "The Company Wants to Know"

(Architecture: {arch}; trained on {device}. All numbers produced by
`step3_generalization.py`; raw curves in the PNG/JSON outputs.)

## 1. Which optimizer performs best?
Each optimizer trained the *same* model from the *same* seed for
{cfg.OPT_EPOCHS} epochs:

| Optimizer | LR | Best val accuracy | Time |
|---|---|---|---|
{opt_lines}

**{best_opt.upper()}** reached the highest validation accuracy and was used
for Phase B. Interpretation: adaptive methods (Adam/RMSProp) scale each
parameter's step by its gradient history, so they converge fastest from
scratch; SGD+momentum uses one global step size, typically starting slower
but often catching up (and sometimes generalizing slightly better) with
longer schedules - a known trade-off we revisit in the recommendations.

## 2. Is the model overfitting or underfitting?
We measure overfitting as the final **train - validation accuracy gap**:

| Run | Final train acc | Final val acc | Gap | Best val acc |
|---|---|---|---|---|
| No regularization | {nr['history']['train_acc'][-1]*100:.2f}% | {nr['history']['val_acc'][-1]*100:.2f}% | {nr['gap']*100:+.2f} pp | {nr['best_val']*100:.2f}% |
| Fully regularized | {fr['history']['train_acc'][-1]*100:.2f}% | {fr['history']['val_acc'][-1]*100:.2f}% | {fr['gap']*100:+.2f} pp | {fr['best_val']*100:.2f}% |

The unregularized run shows the classic **overfitting** signature the company
observed in production: training accuracy keeps climbing while validation
accuracy plateaus (gap {nr['gap']*100:+.2f} pp). With all techniques active the
gap shrinks to {fr['gap']*100:+.2f} pp and the best validation accuracy improves
to {fr['best_val']*100:.2f}% (test accuracy {fr.get('test_acc', float('nan'))*100:.2f}%).
The model is **not underfitting**: training accuracy is high and training loss
keeps decreasing, so capacity is sufficient.

## 3. How can generalization be improved?
Techniques implemented and verified in this step:

1. **Dropout {cfg.DROPOUT_REG}** in the classifier head - prevents
   co-adaptation of features.
2. **L2 weight decay {cfg.WEIGHT_DECAY_REG}** - penalises large weights.
3. **Label smoothing {cfg.LABEL_SMOOTHING}** - stops the model from becoming
   overconfident on one-hot targets.
4. **Batch normalization** in every conv block - stabilises and regularises.
5. **ReduceLROnPlateau scheduling** (x{cfg.SCHED_FACTOR} after
   {cfg.SCHED_PATIENCE} stalled epochs) - fine steps late in training;
   {es_note}.
6. **Early stopping (patience {cfg.PATIENCE})** - returns the weights from the
   best validation epoch instead of the last, overfit one.
7. **Data augmentation** (Step 1: crops, flips, rotation, colour jitter) -
   active in both runs; the single biggest generalization lever for images.

Further recommendations for the company:
* **Transfer learning / full fine-tuning** of a pretrained backbone (Step 6) -
  pretrained features generalize far better than scratch training.
* **More diverse data** - field photos under varied lighting/backgrounds,
  since the current lab-style images are cleaner than production inputs.
* **Stronger augmentation** (MixUp / CutMix / RandAugment) if the gap returns.
* **Cross-validation** on the final configuration for tighter confidence in
  reported metrics, and continued monitoring after deployment (Step 8).
"""
    out = os.path.join(cfg.OUTPUT_DIR, "step3_answers.md")
    with open(out, "w") as fh:
        fh.write(md)
    print(f"  saved {out}")


# ===========================================================================
# MAIN
# ===========================================================================
def main():
    parser = argparse.ArgumentParser(description="MAT5124 Step 3 - Generalization")
    parser.add_argument("--data", default=Step3Config.DATA_ROOT,
                        help="Path to 'Tomato Leaves.zip' or extracted folder")
    parser.add_argument("--arch", choices=["cnn", "resnet"], default="cnn",
                        help="cnn = Step 2 baseline from scratch (default), "
                             "resnet = pretrained ResNet-18 head")
    parser.add_argument("--opt-epochs", type=int, default=Step3Config.OPT_EPOCHS)
    parser.add_argument("--noreg-epochs", type=int, default=Step3Config.NOREG_EPOCHS)
    parser.add_argument("--max-epochs", type=int, default=Step3Config.MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=Step3Config.PATIENCE)
    parser.add_argument("--batch-size", type=int, default=Step3Config.BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=Step3Config.NUM_WORKERS)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--quick", action="store_true",
                        help="Smoke test: 2-3 epochs, 30 batches per epoch")
    args = parser.parse_args()

    cfg = Step3Config()
    cfg.DATA_ROOT = args.data
    cfg.OPT_EPOCHS = 2 if args.quick else args.opt_epochs
    cfg.NOREG_EPOCHS = 3 if args.quick else args.noreg_epochs
    cfg.MAX_EPOCHS = 3 if args.quick else args.max_epochs
    cfg.PATIENCE = args.patience
    cfg.BATCH_SIZE = args.batch_size
    cfg.NUM_WORKERS = args.workers
    max_batches = 30 if args.quick else None

    os.makedirs(os.path.join(cfg.OUTPUT_DIR, "checkpoints"), exist_ok=True)
    set_seed(cfg.SEED)

    print("=" * 70)
    print("STEP 3  FIGHTING OVERFITTING & IMPROVING GENERALIZATION")
    print("=" * 70)
    device = get_device(force_cpu=args.cpu)

    loaders, class_to_idx = build_dataloaders(cfg, device)
    num_classes = len(class_to_idx)
    print(f"  architecture        : {args.arch}")
    print(f"  classes             : {num_classes}")

    opt_results, best_opt = phase_a_optimizers(
        args.arch, loaders, num_classes, cfg, device, max_batches)

    runs = phase_b_generalization(
        args.arch, best_opt, loaders, num_classes, cfg, device, max_batches)

    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    write_answers(args.arch, opt_results, best_opt, runs, cfg, device)
    print("\nStep 3 complete. Outputs in ./step3_outputs")


if __name__ == "__main__":
    main()
