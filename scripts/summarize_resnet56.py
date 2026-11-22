#!/usr/bin/env python
"""Aggregate the ResNet-56 seeds into a mean ± sd table.

    python scripts/summarize_resnet56.py --exp-dir 王梓嫣2260031827progress/2026-11-14-resnet56-a

Writes
    <exp-dir>/results/per_seed.csv   one row per finished seed
    <exp-dir>/results/summary.csv    mean ± sd across seeds

Both are plain CSV so they can be pasted into the group report or imported by
scripts/summarize.py of the group repository.
"""
import argparse
import csv
import glob
import os
import statistics

PAPER = {"resnet20": (0.27, 8.75), "resnet32": (0.46, 7.51),
         "resnet44": (0.66, 7.17), "resnet56": (0.85, 6.97),
         "resnet110": (1.70, 6.43), "resnet1202": (19.4, 7.93)}


def load(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        if not (r.get("test_err") or "").strip():
            continue
        out.append({
            "seed": r.get("seed", "?"),
            "best_val": r.get("best_val", ""),
            "test_acc": r.get("test_acc", ""),
            "test_err": float(r["test_err"]),
            "minutes": r.get("minutes", ""),
            "arch": r.get("arch", ""),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", default="王梓嫣2260031827progress/2026-11-14-resnet56-a")
    ap.add_argument("--arch", default="resnet56")
    args = ap.parse_args()

    rows = []
    for path in sorted(glob.glob(os.path.join(args.exp_dir, "seed*", "run_metrics.csv"))):
        rows += load(path)
    if not rows:
        print("no finished runs found under", args.exp_dir)
        return 1

    rows.sort(key=lambda r: int(r["seed"]) if str(r["seed"]).isdigit() else 0)
    errs = [r["test_err"] for r in rows]
    mean = statistics.fmean(errs)
    std = statistics.stdev(errs) if len(errs) > 1 else 0.0
    params, paper = PAPER.get(args.arch, ("", ""))

    outdir = os.path.join(args.exp_dir, "results")
    os.makedirs(outdir, exist_ok=True)

    per_seed = os.path.join(outdir, "per_seed.csv")
    with open(per_seed, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["seed", "best_val", "test_acc",
                                           "test_err", "minutes", "arch"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in w.fieldnames})

    summary = os.path.join(outdir, "summary.csv")
    with open(summary, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "params_M", "paper_err", "n_seeds",
                    "our_err_mean", "our_err_std", "delta_abs", "delta_rel_pct"])
        w.writerow([args.arch, params, paper, len(errs),
                    "{:.3f}".format(mean), "{:.3f}".format(std),
                    "{:+.3f}".format(mean - paper),
                    "{:+.1f}".format((mean - paper) / paper * 100.0)])

    print("per-seed results for {}".format(args.arch))
    print("  {:>4}  {:>9}  {:>9}  {:>9}  {:>9}".format(
        "seed", "best_val", "test_acc", "test_err", "minutes"))
    for r in rows:
        print("  {:>4}  {:>9}  {:>9}  {:>9}  {:>9}".format(
            r["seed"], r["best_val"], r["test_acc"],
            "{:.3f}".format(r["test_err"]), r["minutes"]))

    print()
    print("  paper (Table 6)      {:.2f}%".format(paper))
    print("  ours, {} seed(s)     {:.2f} +- {:.2f}%".format(len(errs), mean, std))
    print("  delta vs paper       {:+.2f} pp".format(mean - paper))
    if len(errs) < 3:
        print("  note: fewer than 3 seeds, the sd is preliminary")
    print()
    print("wrote", per_seed)
    print("wrote", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
