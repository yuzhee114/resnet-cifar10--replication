#!/usr/bin/env python
"""Sample GPU state while a training run is in progress and estimate the ETA.

    python scripts/monitor.py --exp-dir 王梓嫣2260031827progress/2026-11-14-resnet56-a --epochs 164

Appends one row per sample to <exp-dir>/results/gpu_samples.csv and prints a
one-line status every interval.  Written because this laptop's RTX 2060
thermally throttles from ~900 MHz down to 300 MHz under sustained load, which
turns a 3 h run into a 30 h run; the samples document when that happens.
"""
import argparse
import csv
import glob
import os
import subprocess
import time

QUERY = "clocks.sm,utilization.gpu,power.draw,temperature.gpu,memory.used"


def gpu_sample():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=" + QUERY, "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, timeout=10).decode().strip()
        clock, util, power, temp, mem = [p.strip() for p in out.split(",")]
        return clock, util, power, temp, mem
    except Exception:  # noqa: BLE001
        return "", "", "", "", ""


def progress(exp_dir):
    """(finished_epochs, mean_secs_per_epoch) from the newest epoch CSV."""
    best = (0, 0.0, "")
    for path in glob.glob(os.path.join(exp_dir, "seed*", "epoch_metrics.csv")):
        try:
            rows = list(csv.DictReader(open(path, newline="")))
        except OSError:
            continue
        if len(rows) > best[0]:
            secs = [float(r["secs"]) for r in rows if r.get("secs")]
            mean = sum(secs) / len(secs) if secs else 0.0
            best = (len(rows), mean, os.path.basename(os.path.dirname(path)))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", default="王梓嫣2260031827progress/2026-11-14-resnet56-a")
    ap.add_argument("--epochs", type=int, default=164)
    ap.add_argument("--interval", type=float, default=60.0)
    ap.add_argument("--seeds", type=int, default=1,
                    help="how many seeds still have to run (for the total ETA)")
    args = ap.parse_args()

    outdir = os.path.join(args.exp_dir, "results")
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "gpu_samples.csv")
    new = not os.path.exists(path)
    fh = open(path, "a", newline="")
    writer = csv.writer(fh)
    if new:
        writer.writerow(["timestamp", "sm_clock_mhz", "util_pct", "power_w",
                         "temp_c", "mem_used_mb", "finished_epochs",
                         "secs_per_epoch"])

    while True:
        clock, util, power, temp, mem = gpu_sample()
        done, secs, seed = progress(args.exp_dir)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        writer.writerow([stamp, clock, util, power, temp, mem, done,
                         "{:.1f}".format(secs) if secs else ""])
        fh.flush()

        if done and secs:
            left = (args.epochs - done) * secs
            total_left = left + (args.seeds - 1) * args.epochs * secs
            eta = "ETA seed {}: {:.1f} h, all left: {:.1f} h".format(
                seed, left / 3600.0, total_left / 3600.0)
        else:
            eta = "no epoch finished yet"
        print("{} | {} MHz {:>3}% {:>5} W {:>3}C | {:3d}/{} epochs {:.1f}s/ep | {}".format(
            stamp, clock or "?", util or "?", power or "?", temp or "?",
            done, args.epochs, secs, eta), flush=True)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
