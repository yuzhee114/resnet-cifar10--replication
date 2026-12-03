#!/usr/bin/env python
"""Depth comparison: CIFAR-10 test error vs. network depth.

    python scripts/plot_depth.py --runs logs/runs.csv --out results/figures/depth_comparison.png

Plots Table 6 of He et al. (2016) as the reference curve and overlays every run
found in the consolidated log or in progress folders, with error bars when more than one
seed is available. ResNet-1202 is left out of the axis range (its 19.4 M
parameters would squash the curve); the paper value is annotated instead.
"""
import argparse
import collections
import csv
import glob
import os
import statistics

# matplotlib insists on a writable cache directory; keep it inside the repo so
# the scripts also work with a read-only home directory.
os.environ.setdefault(
    "MPLCONFIGDIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".mplcache"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402

# CJK-capable font so Chinese titles/labels render on Windows.
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DEFAULT_EXP = "王梓嫣2260031827progress/2026-11-14-resnet56-a"

# Table 6 of He et al. (2016): model -> (params in M, test error %)
PAPER = {
    "resnet20": (0.27, 8.75),
    "resnet32": (0.46, 7.51),
    "resnet44": (0.66, 7.17),
    "resnet56": (0.85, 6.97),
    "resnet110": (1.70, 6.43),
    "resnet1202": (19.4, 7.93),
}
DEPTH = {k: int("".join(ch for ch in k if ch.isdigit())) for k in PAPER}


def collect(run_csvs):
    """arch -> list of test errors, from every run_metrics.csv found."""
    runs = collections.defaultdict(list)
    for path in run_csvs:
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh):
                arch = (row.get("arch") or "").strip()
                err = (row.get("test_err") or "").strip()
                if arch and err:
                    try:
                        runs[arch].append(float(err))
                    except ValueError:
                        pass
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", default=DEFAULT_EXP)
    ap.add_argument("--extra-runs", nargs="*", default=[],
                    help="additional folders to scan for run_metrics.csv "
                         "(e.g. other group members' progress folders)")
    ap.add_argument("--runs", nargs="+", default=[], help="run summary CSV files")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    run_csvs = list(args.runs)
    for root in [args.exp_dir] + list(args.extra_runs):
        run_csvs += glob.glob(os.path.join(root, "**", "run_metrics.csv"), recursive=True)
    runs = collect(run_csvs)

    out = args.out or os.path.join(args.exp_dir, "figures", "depth_comparison.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    keys = sorted((k for k in PAPER if DEPTH[k] <= 110), key=lambda k: DEPTH[k])
    depths = [DEPTH[k] for k in keys]
    paper_err = [PAPER[k][1] for k in keys]

    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    ax.plot(depths, paper_err, "s--", color="#555555", ms=6, lw=1.3,
            label="He et al. (2016), Table 6")

    ours = []
    for arch, errs in sorted(runs.items()):
        d = DEPTH.get(arch)
        if d is None or d > 110:
            continue
        mean = statistics.fmean(errs)
        std = statistics.stdev(errs) if len(errs) > 1 else 0.0
        ours.append((d, mean, std, len(errs), arch))

    if ours:
        ax.errorbar([o[0] for o in ours], [o[1] for o in ours],
                    yerr=[o[2] for o in ours], fmt="o", color="#d62728",
                    ms=8, capsize=4, lw=1.2, elinewidth=1.2,
                    label=r"this group (mean $\pm$ sd)")

    for d, mean, _std, n, arch in ours:
        note = "{} (n={})".format(arch.replace("resnet", "ResNet-"), n)
        ax.annotate(note, (d, mean), textcoords="offset points", xytext=(8, -14),
                    fontsize=7.5, color="#d62728")

    ax.text(0.02, 0.02, "ResNet-1202: 7.93% (paper), off-scale",
            transform=ax.transAxes, fontsize=7.5, color="#555555")

    ax.set_xscale("log")
    ax.set_xticks(depths)
    ax.set_xticklabels([str(d) for d in depths])
    # a log axis would otherwise add its own 3x10^2 / 4x10^4 minor tick labels
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())

    ax.set_xlabel("Number of layers")
    ax.set_ylabel("CIFAR-10 test error (%)")
    ax.grid(alpha=0.3, ls="--", lw=0.7)
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    ax.set_title("Depth vs. test error (log x-axis)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    print("wrote", out)
    for d, mean, std, n, arch in ours:
        print("  {:10s} depth={:4d}  err={:.2f} +- {:.2f}  (n={})".format(
            arch, d, mean, std, n))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
