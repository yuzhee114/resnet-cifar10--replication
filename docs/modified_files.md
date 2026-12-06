# Files changed relative to the starting commit

Base commit: `d5489e8995e81e91ce6b1d69dcc98ad579b0b153`
(`akamaster/pytorch_resnet_cifar10`, `master`, 2021-07-20) — the commit recorded in
`README.md` and in `logs/runs.csv`.

Regenerate this inventory at any time with:

```bat
git diff --name-status d5489e8..HEAD
```

Totals: **2 modified**, **6 removed**, **57 added**.

## Modified upstream files (2)

| File | What changed |
|---|---|
| `trainer.py` | Added `--seed` (deterministic RNG, cuDNN deterministic), `--val-split` (45k/5k split as in the paper), the iteration-based learning-rate schedule (`--lr-milestones`, `--warmup-iters`), per-epoch logging (`--log-csv`), per-run logging (`--log-csv`/`--run-csv`) and configuration dump (`--config-out`), and the opt-in `--no-augmentation` switch used by the extension. Behaviour without the new flags is unchanged. |
| `README.md` | Added reproduction metadata (upstream repository, starting commit, licence, note on the untracked weights), installation and run instructions, the deviations table, the runtime/results table, the ablation section and the description of `logs/`. |

## Removed upstream files (6)

These are the checkpoints released in the upstream repository. They are no longer
tracked (see `.gitignore`) because they are binary model weights; they are
re-obtained with `python scripts/download_pretrained.py`.

```
pretrained_models/resnet20-12fca82f.th
pretrained_models/resnet32-d509ac18.th
pretrained_models/resnet44-014dd654.th
pretrained_models/resnet56-4bfd9763.th
pretrained_models/resnet110-1d1ed7c2.th
pretrained_models/resnet1202-f3b1deed.th
```

## Added files (57)

### Repository root (4)

```
.gitattributes        line-ending normalisation
.gitignore            ignores data/, save_*/, pretrained_models/, *.th, __pycache__/, /*.zip
env.md                environment record (hardware, driver, library versions, seeds)
requirements.txt      pinned dependencies (torch, torchvision, numpy, matplotlib)
```

### docs/ (5)

```
docs/modified_files.md
docs/weekly/2260031672_赵禹喆_2026-11-07_Weekly_Progress.docx
docs/weekly/2260031672_赵禹喆_2026-11-13_Weekly_Progress.docx
docs/weekly/2260031827_王梓嫣_2026-11-14_Weekly_Progress.docx
docs/weekly/2260031827_王梓嫣_2026-11-22_Weekly_Progress.docx
```

### logs/ (28)

Per-epoch metrics (`.csv`) and resolved configuration (`.json`) of the nine runs:

```
logs/resnet20_seed0.csv          logs/resnet20_seed0.json
logs/resnet20_seed1.csv          logs/resnet20_seed1.json
logs/resnet20_seed2.csv          logs/resnet20_seed2.json
logs/resnet56_seed0.csv          logs/resnet56_seed0.json
logs/resnet56_seed1.csv          logs/resnet56_seed1.json
logs/resnet56_seed2.csv          logs/resnet56_seed2.json
logs/resnet20_noaug_seed0.csv    logs/resnet20_noaug_seed0.json
logs/resnet20_noaug_seed1.csv    logs/resnet20_noaug_seed1.json
logs/resnet20_noaug_seed2.csv    logs/resnet20_noaug_seed2.json
```

One final-evaluation record per run (`logs/eval/`) and the two run-level tables:

```
logs/runs.csv                    logs/runs_noaug.csv
logs/eval/resnet20_seed0.txt     logs/eval/resnet56_seed0.txt
logs/eval/resnet20_seed1.txt     logs/eval/resnet56_seed1.txt
logs/eval/resnet20_seed2.txt     logs/eval/resnet56_seed2.txt
logs/eval/resnet20_noaug_seed0.txt
logs/eval/resnet20_noaug_seed2.txt
```

### results/ (10)

```
results/summary.csv                              paper vs ours, ResNet-20 and ResNet-56
results/depth_comparison.csv                     depth trend table
results/depth_comparison.md                      depth comparison write-up incl. Welch test
results/ablation_summary.csv                     per-seed and paired ablation table
results/checks/resnet56_pipeline_check.csv       released weights through our test loader
results/checks/resnet56_checkpoint_selection.csv selected vs last-epoch checkpoint
results/checks/depth_significance.csv            Welch test and confidence interval
results/figures/resnet56_training_curves.png
results/figures/depth_comparison.png
results/figures/ablation.png
```

### scripts/ (10)

```
scripts/download_pretrained.py      fetches the released checkpoints (MD5-checked)
scripts/run_sweep.ps1               runs the model/seed sweep, restartable
scripts/summarize.py                writes results/summary.csv from logs/runs.csv
scripts/run_resnet56_seeds.ps1      runs the ResNet-56 seeds
scripts/summarize_resnet56.py       ResNet-56 per-seed table
scripts/plot_curves.py              training-curve figure
scripts/plot_depth.py               depth-comparison figure
scripts/compare_depth.py            depth comparison and Welch test
scripts/extract_final_eval.py       extracts the evaluation tail of a console log
scripts/compare_ablation.py         paired baseline-vs-no-augmentation comparison
```
