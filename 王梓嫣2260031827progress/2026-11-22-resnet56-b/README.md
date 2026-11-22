# ResNet-56 depth experiment — week 2 (seeds 1 and 2)

王梓嫣 · 16–22 November 2026

This folder continues `2026-11-14-resnet56-a`. That folder reported seed 0 of the
ResNet-56 depth experiment; this week the remaining two seeds were finished, so
the three-seed result can now be reported. The runs here are the only new
artefacts — seed 0 stays where it is and is not duplicated.

## Experimental setup

Nothing in the recipe changed: the group trainer is used unmodified, batch size
128, SGD with initial learning rate 0.1, momentum 0.9 and weight decay 0.0001,
45,000 training and 5,000 validation images, random horizontal flips and 32×32
padded random crops, learning rate divided by 10 after epoch 82 and after
epoch 123, no warm-up, 164 epochs. The checkpoint with the highest validation
accuracy is evaluated once on the official 10,000-image test set.

Environment: Windows 11, Python 3.10.9, PyTorch 2.5.1+cu121, torchvision
0.20.1+cu121, NumPy 1.26.4, NVIDIA GeForce RTX 2060 (6 GB), cuDNN deterministic,
`num_workers=0`.

## Results

| Seed | Folder | Best epoch | Validation acc. | Test acc. | Test error | Wall clock |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | `2026-11-14-resnet56-a` | 149 | 92.760% | 92.540% | 7.460% | 253.8 min |
| 1 | here | 125 | 92.660% | 91.580% | 8.420% | 170.1 min |
| 2 | here | 155 | 91.000% | 90.710% | 9.290% | 168.2 min |

**Mean test error 8.39% ± 0.92 pp (n = 3)**, against 6.97% in Table 6 of
He et al. (2016) and 6.61% for the upstream PyTorch implementation.

## Why 8.39% and not ~7%

Three separate checks were run before blaming the recipe, because a mean that
far from the paper invites the question.

1. **The evaluation path is sound.** The released upstream checkpoint
   (`resnet56-4bfd9763.th`) was scored on exactly the same test loader and gives
   **6.610%**, i.e. the number the upstream README reports. Data, transforms and
   evaluation therefore agree with the reference implementation, so the gap
   comes from training, not from the harness. See `results/pipeline_check.csv`.

2. **The spread is not a model-selection artefact.** Every run also saves the
   last-epoch model, which involves no selection at all. On the test set the two
   checkpoints differ by at most 0.20 pp:

   | Seed | Selected on 5k val | Last epoch | Difference |
   | --- | --- | --- | --- |
   | 0 | 92.540% | 92.580% | +0.040 pp |
   | 1 | 91.580% | 91.780% | +0.200 pp |
   | 2 | 90.710% | 90.730% | +0.020 pp |

   The three runs therefore differ **as models** (92.58 / 91.78 / 90.73), not as
   selections. See `results/checkpoint_selection.csv`.

3. **Run-to-run spread is a property of this recipe.** The group's two ResNet-20
   seeds already differ by 0.49 pp. ResNet-56 shows a wider tail: 1.85 pp across
   three runs, which puts the standard error of the mean at 0.53 pp. With n = 3
   the mean is therefore only known to about ±0.5 pp.

On top of the variance there is a systematic offset that applies to every model
in this replication and is visible on ResNet-20 as well (+0.38 pp there):

- **Fewer updates.** 45,000 images at batch size 128 give 352 iterations per
  epoch, so 164 epochs is 57,728 updates, about 10% short of the 64,000 the
  paper's schedule is defined on.
- **Normalisation.** The trainer uses fixed per-channel mean and standard
  deviation; the paper describes subtracting the per-pixel mean.

Both apply identically to every depth, so the comparison across depths stays
fair, which is what the depth experiment is for.

## Reproduction

Seeds 1 and 2 were produced with

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_resnet56_seeds.ps1 -Seeds 1,2
```

run from the repository root, which expands to the same `trainer.py` command
documented in `2026-11-14-resnet56-a`, once per seed, from inside `seedN/`.

The three-seed aggregates and the figures were produced from both folders:

```powershell
python scripts/summarize_resnet56.py --exp-dir 王梓嫣2260031827progress/2026-11-22-resnet56-b `
    --extra-seeds 王梓嫣2260031827progress/2026-11-14-resnet56-a
python scripts/plot_curves.py --exp-dir 王梓嫣2260031827progress/2026-11-22-resnet56-b `
    --extra-seeds 王梓嫣2260031827progress/2026-11-14-resnet56-a
python scripts/plot_depth.py --exp-dir 王梓嫣2260031827progress/2026-11-22-resnet56-b `
    --extra-runs 王梓嫣2260031827progress/2026-11-14-resnet56-a
```

> **Note on the shipped scripts.** The `summarize_resnet56.py` and
> `plot_curves.py` committed to the group repository are the week-1 versions and do
> not accept `--extra-seeds`. To regenerate the aggregates, copy `seed0/` from
> `2026-11-14-resnet56-a/` into this folder first, or merge the two
> `results/per_seed.csv` files by hand; `plot_depth.py` does accept `--extra-runs`.

## Files

| Path | Content |
| --- | --- |
| `seed1/`, `seed2/` | this week's runs: `config.json`, `epoch_metrics.csv`, `run_metrics.csv`, `final_evaluation.txt`, `status.log` |
| `results/per_seed.csv` | per-seed table for all three seeds |
| `results/summary.csv` | mean ± sd and the delta to Table 6 |
| `results/checkpoint_selection.csv` | selected vs last-epoch checkpoint on the test set |
| `results/pipeline_check.csv` | upstream released weights through this test loader |
| `figures/resnet56_training_curves.png` | training/validation curves of the three seeds |
| `figures/depth_comparison.png` | test error vs depth, paper curve plus the measured point |

## Status

All three seeds are complete; nothing is pending for this experiment. The
trainer and model code are unchanged from the previous week's package, so no new
code archive is shipped with this folder.
