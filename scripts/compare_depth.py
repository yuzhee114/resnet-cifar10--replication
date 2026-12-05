#!/usr/bin/env python
"""Depth comparison between the group's ResNet-20 (A) and ResNet-56 (B) runs.

    python scripts/compare_depth.py --runs logs/runs.csv

Writes
    results/depth_comparison.csv            per-model table: paper vs ours
    results/checks/depth_significance.csv   the 20 -> 56 improvement and its test
    results/figures/depth_comparison.png    annotated figure

Why the significance test matters: with three seeds per model the comparison
"is ResNet-56 better than ResNet-20" has to survive the seed-to-seed spread, and
the spread of ResNet-56 is about four times the spread of ResNet-20 here. The
script therefore reports the improvement together with its standard error, a
Welch t statistic and a 95% confidence interval, so the figure does not suggest
a precision the data does not have.

No SciPy: the Student-t CDF is integrated numerically, which is accurate enough
at these degrees of freedom and keeps the script dependency-free.
"""
import argparse
import collections
import csv
import math
import os
import statistics
import tempfile

# matplotlib needs a writable cache dir; prefer the system temp so that running
# this from the repository does not leave a cache directory behind.
_cache = os.path.join(tempfile.gettempdir(), "mplcache-resnet-repl")
try:
    os.makedirs(_cache, exist_ok=True)
except OSError:
    _cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".mplcache")
os.environ.setdefault("MPLCONFIGDIR", _cache)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# Table 6 of He et al. (2016)
PAPER = {
    "resnet20": (0.27, 8.75),
    "resnet32": (0.46, 7.51),
    "resnet44": (0.66, 7.17),
    "resnet56": (0.85, 6.97),
    "resnet110": (1.70, 6.43),
    "resnet1202": (19.4, 7.93),
}
DEPTH = {k: int("".join(c for c in k if c.isdigit())) for k in PAPER}


# ---------------------------------------------------------------- statistics
def t_pdf(x, df):
    return (math.gamma((df + 1) / 2.0) /
            (math.sqrt(df * math.pi) * math.gamma(df / 2.0)) *
            (1.0 + x * x / df) ** (-(df + 1) / 2.0))


def t_cdf(t, df, steps=20000):
    """Two-sided tail probability is computed from this by the caller."""
    if t <= 0:
        return 0.5
    h = t / steps
    s = t_pdf(0.0, df) + t_pdf(t, df)
    for i in range(1, steps):
        s += (4 if i % 2 else 2) * t_pdf(i * h, df)
    return 0.5 + s * h / 3.0


def t_ppf_two_sided(alpha, df):
    """Critical value c with P(|T| <= c) = 1 - alpha, by bisection."""
    target = 1.0 - alpha / 2.0
    lo, hi = 0.0, 50.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if t_cdf(mid, df) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def welch(a, b):
    """Welch t test for mean(a) - mean(b), returns dict."""
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    va, vb = statistics.variance(a), statistics.variance(b)
    na, nb = len(a), len(b)
    se = math.sqrt(va / na + vb / nb)
    t = (ma - mb) / se
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    p = 2.0 * (1.0 - t_cdf(abs(t), df))
    crit = t_ppf_two_sided(0.05, df)
    return {"mean_a": ma, "mean_b": mb, "diff": ma - mb, "se": se, "t": t,
            "df": df, "p": p, "ci_lo": (ma - mb) - crit * se,
            "ci_hi": (ma - mb) + crit * se}


# ------------------------------------------------------------------- loading
def load_runs(path):
    runs = collections.defaultdict(list)
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            arch = (row.get("arch") or "").strip()
            err = (row.get("test_err") or "").strip()
            if arch and err:
                runs[arch].append(float(err))
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="logs/runs.csv")
    ap.add_argument("--model-a", default="resnet20", help="shallower model (A)")
    ap.add_argument("--model-b", default="resnet56", help="deeper model (B)")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    runs = load_runs(args.runs)
    for m in (args.model_a, args.model_b):
        if m not in runs:
            raise SystemExit("no runs for {} in {}".format(m, args.runs))

    models = []
    for arch in sorted(runs, key=lambda a: DEPTH.get(a, 999)):
        errs = runs[arch]
        params, paper = PAPER.get(arch, ("", ""))
        mean = statistics.fmean(errs)
        sd = statistics.stdev(errs) if len(errs) > 1 else 0.0
        models.append({"arch": arch, "depth": DEPTH.get(arch, ""),
                       "params": params, "paper": paper, "n": len(errs),
                       "mean": mean, "sd": sd, "errs": errs})

    # improvement from the shallower to the deeper model
    by_arch = {m["arch"]: m for m in models}
    a, b = by_arch[args.model_a], by_arch[args.model_b]
    test = welch(a["errs"], b["errs"])
    paper_impr = a["paper"] - b["paper"]
    our_impr = test["diff"]

    # ------------------------------------------------------------ tables
    comp_dir = args.out_dir
    checks_dir = os.path.join(args.out_dir, "checks")
    os.makedirs(comp_dir, exist_ok=True)
    os.makedirs(checks_dir, exist_ok=True)

    depth_csv = os.path.join(comp_dir, "depth_comparison.csv")
    with open(depth_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "depth", "params_M", "paper_err", "n_seeds",
                    "our_mean", "our_sd", "delta_vs_paper",
                    "improvement_vs_previous_depth"])
        prev = None
        for m in models:
            delta = "" if m["paper"] == "" else "{:+.3f}".format(m["mean"] - m["paper"])
            impr = "" if prev is None else "{:+.3f}".format(prev["mean"] - m["mean"])
            w.writerow([m["arch"], m["depth"], m["params"], m["paper"], m["n"],
                        "{:.3f}".format(m["mean"]), "{:.3f}".format(m["sd"]),
                        delta, impr])
            prev = m

    sig_csv = os.path.join(checks_dir, "depth_significance.csv")
    with open(sig_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["comparison", "paper_improvement_pp", "our_improvement_pp",
                    "se_diff_pp", "t", "df", "p_value", "ci95_low", "ci95_high",
                    "significant_at_5pct", "ci_contains_paper_improvement"])
        w.writerow([
            "{}->{}".format(args.model_a, args.model_b),
            "{:.3f}".format(paper_impr),
            "{:.3f}".format(our_impr),
            "{:.3f}".format(test["se"]),
            "{:.2f}".format(test["t"]),
            "{:.2f}".format(test["df"]),
            "{:.3f}".format(test["p"]),
            "{:.2f}".format(test["ci_lo"]),
            "{:.2f}".format(test["ci_hi"]),
            "yes" if test["p"] < 0.05 else "no",
            "yes" if test["ci_lo"] <= paper_impr <= test["ci_hi"] else "no",
        ])

    # ------------------------------------------------------------ figure
    depths = [m["depth"] for m in models] + \
             [DEPTH[k] for k in PAPER if DEPTH[k] <= 110 and DEPTH[k] not in
              [m["depth"] for m in models]]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    pk = sorted((k for k in PAPER if DEPTH[k] <= 110), key=lambda k: DEPTH[k])
    ax.plot([DEPTH[k] for k in pk], [PAPER[k][1] for k in pk], "s--",
            color="#555555", ms=6, lw=1.3, label="He et al. (2016), Table 6")

    xs = [m["depth"] for m in models]
    ys = [m["mean"] for m in models]
    es = [m["sd"] for m in models]
    ax.errorbar(xs, ys, yerr=es, fmt="o", color="#d62728", ms=8, capsize=4,
                lw=1.2, elinewidth=1.2, label="this group (mean $\\pm$ sd)")

    for m, x, y in zip(models, xs, ys):
        ax.annotate("{} (n={})\n{:.2f}%".format(
            m["arch"].replace("resnet", "ResNet-"), m["n"], m["mean"]),
            (x, y), textcoords="offset points", xytext=(10, 10),
            fontsize=7.5, color="#d62728")

    # the two improvements side by side: measured vs paper
    ax.annotate("", xy=(b["depth"], b["mean"]), xytext=(a["depth"], a["mean"]),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.6,
                                shrinkA=6, shrinkB=6))
    ax.text(b["depth"] - 1, (a["mean"] + b["mean"]) / 2.0,
            "ours −{:.2f} pp".format(our_impr), ha="right", va="center",
            fontsize=8, color="#d62728")
    ax.text(b["depth"] + 0.6, (a["paper"] + b["paper"]) / 2.0,
            "paper −{:.2f} pp".format(paper_impr), ha="left", va="center",
            fontsize=8, color="#555555")

    ax.set_xscale("log")
    ax.set_xticks(sorted({DEPTH[k] for k in PAPER if DEPTH[k] <= 110}))
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlabel("Number of layers")
    ax.set_ylabel("CIFAR-10 test error (%)")
    ax.grid(alpha=0.3, ls="--", lw=0.7)
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    ax.set_title("Depth vs. test error: measured improvement vs. paper", fontsize=11)
    fig.tight_layout()

    fig_path = os.path.join(args.out_dir, "figures", "depth_comparison.png")
    os.makedirs(os.path.dirname(fig_path), exist_ok=True)
    fig.savefig(fig_path, dpi=170)

    # ------------------------------------------------------------ report
    print("per model")
    for m in models:
        print("  {:9s} depth={:3d}  paper={:>5}  ours={:.2f} +- {:.2f} (n={})  "
              "delta={:+.2f} pp".format(m["arch"], m["depth"], m["paper"],
                                        m["mean"], m["sd"], m["n"],
                                        m["mean"] - m["paper"]))
    print()
    print("{} -> {} improvement".format(args.model_a, args.model_b))
    print("  paper : {:.2f} pp  ({:.2f} -> {:.2f})".format(paper_impr, a["paper"], b["paper"]))
    print("  ours  : {:.2f} pp  ({:.2f} -> {:.2f})".format(our_impr, test["mean_a"], test["mean_b"]))
    print("  se    : {:.2f} pp   t={:.2f}  df={:.2f}  p={:.3f}".format(
        test["se"], test["t"], test["df"], test["p"]))
    print("  95% CI of our improvement: [{:.2f}, {:.2f}]".format(test["ci_lo"], test["ci_hi"]))
    print("  significant at 5%: {}".format("yes" if test["p"] < 0.05 else "no"))
    print("  CI contains the paper's {:.2f} pp: {}".format(
        paper_impr, "yes" if test["ci_lo"] <= paper_impr <= test["ci_hi"] else "no"))
    print()
    print("wrote", depth_csv)
    print("wrote", sig_csv)
    print("wrote", fig_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
