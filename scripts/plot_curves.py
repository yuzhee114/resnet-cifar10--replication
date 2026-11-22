#!/usr/bin/env python
"""Training curves for the ResNet-56 seeds.

    python scripts/plot_curves.py --exp-dir 王梓嫣2260031827progress/2026-11-14-resnet56-a

Reads seed*/epoch_metrics.csv (written by trainer.py --log-csv) and produces
figures/resnet56_training_curves.png with three panels: training loss,
validation loss and validation accuracy, one line per seed.
"""
import argparse
import csv
import glob
import os

# matplotlib insists on a writable cache directory; keep it inside the repo so
# the scripts also work with a read-only home directory.
os.environ.setdefault(
    "MPLCONFIGDIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".mplcache"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# CJK-capable font so Chinese titles/labels render on Windows.
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
DEFAULT_EXP = "王梓嫣2260031827progress/2026-11-14-resnet56-a"


def load_run(path):
    epochs, tr_loss, tr_acc, va_loss, va_acc = [], [], [], [], []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                epochs.append(int(row["epoch"]))
                tr_loss.append(float(row["train_loss"]))
                tr_acc.append(float(row["train_acc"]))
                va_loss.append(float(row["val_loss"]))
                va_acc.append(float(row["val_acc"]))
            except (KeyError, ValueError):
                continue
    return epochs, tr_loss, tr_acc, va_loss, va_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", default=DEFAULT_EXP)
    ap.add_argument("--out", default=None)
    ap.add_argument("--arch", default="resnet56")
    args = ap.parse_args()

    runs = {}
    pattern = os.path.join(args.exp_dir, "seed*", "epoch_metrics.csv")
    for path in sorted(glob.glob(pattern)):
        seed = os.path.basename(os.path.dirname(path))
        data = load_run(path)
        if data[0]:
            runs[seed] = data

    if not runs:
        print("no epoch_metrics.csv found under", args.exp_dir)
        return 1

    out = args.out or os.path.join(args.exp_dir, "figures",
                                   "{}_training_curves.png".format(args.arch))
    os.makedirs(os.path.dirname(out), exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
    panels = [(1, "Training loss"), (3, "Validation loss"),
              (4, "Validation accuracy (%)")]

    for i, (seed_name, data) in enumerate(sorted(runs.items())):
        color = PALETTE[i % len(PALETTE)]
        label = "seed " + seed_name.replace("seed", "")
        for j, (idx, _title) in enumerate(panels):
            axes[j].plot(data[0], data[idx], color=color, lw=1.4, label=label)

    for j, (_idx, title) in enumerate(panels):
        ax = axes[j]
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3, ls="--", lw=0.7)
        # the two learning-rate drops mandated by the paper
        for m in (82, 123):
            ax.axvline(m, color="gray", ls=":", lw=0.9, alpha=0.7)
        ax.legend(fontsize=8, frameon=False)

    axes[2].set_ylim(0, 100)
    fig.suptitle("ResNet-56 on CIFAR-10 - {} seed(s), 164 epochs, "
                 "LR x0.1 at epoch 82 and 123".format(len(runs)), fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=170)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
