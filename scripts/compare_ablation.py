#!/usr/bin/env python
"""Paired comparison: baseline (augmentation on) vs ablation (augmentation off).

    python scripts/compare_ablation.py

Reads the two one-row-per-run CSVs written by ``trainer.py --run-csv``:

    logs/runs.csv         baseline arm, augmentation on
    logs/runs_noaug.csv   ablated arm, ``--no-augmentation``

pairs the runs on the seed index (seed 0/1/2 in both arms), and writes

    results/ablation_summary.csv   per-seed table plus arm means and sd
    results/figures/ablation.png   validation accuracy per epoch, both arms

Only the augmentation switch differs between the arms, so the paired gap is
attributable to augmentation alone -- the single-factor design the assignment
asks for.  Pairing on the seed matters: the two arms share weight-init and data
order per seed, so the paired difference cancels most of the run-to-run noise.
"""
import argparse
import csv
import glob
import os
import statistics

ARCH = "resnet20"
BASELINE_RUNS = "logs/runs.csv"
ABLATION_RUNS = "logs/runs_noaug.csv"
OUT_CSV = "results/ablation_summary.csv"
OUT_FIG = "results/figures/ablation.png"
BASELINE_CURVES = "logs/{arch}_seed{seed}.csv"
ABLATION_CURVES = "logs/{arch}_noaug_seed{seed}.csv"


def load_runs(path, arch=ARCH):
    """Return {seed: test_err} for one arm; empty dict if the file is absent."""
    runs = {}
    if not os.path.exists(path):
        return runs
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            if (row.get("arch") or "").strip() != arch:
                continue
            seed = (row.get("seed") or "").strip()
            err = (row.get("test_err") or "").strip()
            if seed == "" or err == "":
                continue  # unfinished run, or one without a test evaluation
            runs[int(seed)] = float(err)
    return runs


def load_curve(path):
    """Return (epochs, val_acc) from a per-epoch CSV; empty if absent."""
    epochs, acc = [], []
    if not os.path.exists(path):
        return epochs, acc
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                value = float(row["val_acc"])
                loss = float(row["val_loss"])
            except (KeyError, ValueError):
                continue
            # A diverged run logs `nan` for the losses while val_acc falls back
            # to the random-guess rate; drop those epochs so one broken seed
            # cannot drag the mean down.
            if value != value or loss != loss:
                continue
            epochs.append(int(row["epoch"]))
            acc.append(value)
    return epochs, acc


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arch", default=ARCH)
    parser.add_argument("--baseline", default=BASELINE_RUNS)
    parser.add_argument("--ablation", default=ABLATION_RUNS)
    parser.add_argument("--out", default=OUT_CSV)
    parser.add_argument("--fig", default=OUT_FIG)
    args = parser.parse_args()

    base = load_runs(args.baseline, args.arch)
    abl = load_runs(args.ablation, args.arch)
    if not base:
        print("missing baseline runs in {} - run the baseline arm first".format(args.baseline))
        return 1
    if not abl:
        print("missing ablation runs in {} - run:\n"
              "  python trainer.py --arch={} --epochs=164 --no-augmentation "
              "--seed=0 --log-csv logs/{}_noaug_seed0.csv "
              "--run-csv {}".format(args.ablation, args.arch, args.arch, args.ablation))
        return 1

    seeds = sorted(set(base) & set(abl))
    if not seeds:
        print("no seed appears in both arms; cannot form a paired comparison")
        return 1
    missing = sorted(set(base) - set(abl)) + sorted(set(abl) - set(base))

    rows, deltas = [], []
    for seed in seeds:
        delta = abl[seed] - base[seed]
        deltas.append(delta)
        rows.append({"seed": seed, "baseline_err": "{:.3f}".format(base[seed]),
                     "ablation_err": "{:.3f}".format(abl[seed]),
                     "delta_pp": "{:+.3f}".format(delta)})

    b = [base[s] for s in seeds]
    a = [abl[s] for s in seeds]
    n = len(seeds)
    b_mean, a_mean = statistics.fmean(b), statistics.fmean(a)
    d_mean = statistics.fmean(deltas)
    b_sd = statistics.stdev(b) if n > 1 else 0.0
    a_sd = statistics.stdev(a) if n > 1 else 0.0
    d_sd = statistics.stdev(deltas) if n > 1 else 0.0
    rel = d_mean / b_mean * 100.0 if b_mean else float("nan")

    parent = os.path.dirname(args.out)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "seed", "baseline_err", "ablation_err", "delta_pp"])
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow({"seed": "mean",
                         "baseline_err": "{:.3f}".format(b_mean),
                         "ablation_err": "{:.3f}".format(a_mean),
                         "delta_pp": "{:+.3f}".format(d_mean)})
        writer.writerow({"seed": "sd",
                         "baseline_err": "{:.3f}".format(b_sd),
                         "ablation_err": "{:.3f}".format(a_sd),
                         "delta_pp": "{:.3f}".format(d_sd)})

    print("{:<6} {:>13} {:>13} {:>10}".format(
        "seed", "baseline", "no-aug", "delta"))
    for row in rows:
        print("{:<6} {:>13} {:>13} {:>10}".format(
            row["seed"], row["baseline_err"], row["ablation_err"], row["delta_pp"]))
    print("{:<6} {:>13} {:>13} {:>10}".format(
        "mean", "{:.3f}".format(b_mean), "{:.3f}".format(a_mean),
        "{:+.3f}".format(d_mean)))
    print("{:<6} {:>13} {:>13} {:>10}".format(
        "sd", "{:.3f}".format(b_sd), "{:.3f}".format(a_sd), "{:.3f}".format(d_sd)))
    print("\naugmentation accounts for {:+.2f} pp of test error ({:+.1f}% relative), "
          "paired over {} seed(s)".format(d_mean, rel, n))
    print("written {}".format(args.out))

    if n < 3:
        print("warning: only {} paired seed(s); the report needs at least 3".format(n))
    if missing:
        print("warning: seeds present in one arm only: {}".format(missing))

    # --- figure: validation accuracy per epoch, both arms -------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # noqa: BLE001
        print("matplotlib unavailable ({}), skipping the figure".format(exc))
        return 0

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, pattern, colour in (
            ("baseline (aug on)", BASELINE_CURVES, "C0"),
            ("no augmentation", ABLATION_CURVES, "C1")):
        curves = []
        for seed in seeds:
            ep, acc = load_curve(pattern.format(arch=args.arch, seed=seed))
            if not ep:
                continue
            curves.append(dict(zip(ep, acc)))
            ax.plot(ep, acc, color=colour, alpha=0.25, linewidth=0.8)
        if curves:
            # Average over whichever seeds still have a finite value at that
            # epoch: a seed that diverged stops contributing instead of
            # pulling the mean towards the random-guess floor.
            all_epochs = sorted({e for c in curves for e in c})
            mean_ep, mean_acc = [], []
            for epoch in all_epochs:
                values = [c[epoch] for c in curves if epoch in c]
                if values:
                    mean_ep.append(epoch)
                    mean_acc.append(statistics.fmean(values))
            ax.plot(mean_ep, mean_acc, color=colour, linewidth=2,
                    label="{} (mean of {})".format(label, len(curves)))
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation accuracy (%)")
    ax.set_title("ResNet-20 on CIFAR-10: data augmentation ablation")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    parent = os.path.dirname(args.fig)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fig.savefig(args.fig, dpi=150)
    print("written {}".format(args.fig))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
