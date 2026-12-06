# ResNet-CIFAR10 Replication (MIAE01)

Course project: reproducing He et al., *Deep Residual Learning for Image
Recognition* (CVPR 2016, arXiv:1512.03385) on CIFAR-10.

## Reproduction Metadata

- Upstream repository: https://github.com/akamaster/pytorch_resnet_cifar10
- Starting commit: d5489e8995e81e91ce6b1d69dcc98ad579b0b153 (2021-07-20)
- Upstream history imported on 2026-11-08 (`git fetch upstream` + merge)
- Original author: Yerlan Idelbayev — BSD-2-Clause License (see LICENSE)
- Note on repository size: `pretrained_models/*.th` exist only in the inherited
  upstream history. They are untracked at HEAD and ignored via `.gitignore`;
  weights are re-obtained with `scripts/download_pretrained.py`.
- Files modified/added by this group: [docs/modified_files.md](docs/modified_files.md)
  (2 modified, 6 removed, 57 added — regenerate with `git diff --name-status d5489e8..HEAD`)

---


# Proper ResNet Implementation for CIFAR10/CIFAR100 in Pytorch
[Torchvision model zoo](https://github.com/pytorch/vision/tree/master/torchvision/models) provides number of implementations of various state-of-the-art architectures, however, most of them are defined and implemented for ImageNet.
Usually it is straightforward to use the provided models on other datasets, but some cases require manual setup.

For instance, very few pytorch repositories with ResNets on CIFAR10 provides the implementation as described in the [original paper](https://arxiv.org/abs/1512.03385). If you just use the torchvision's models on CIFAR10 you'll get the model **that differs in number of layers and parameters**. This is unacceptable if you want to directly compare ResNet-s on CIFAR10 with the original paper.
The purpose of this repo is to provide a valid pytorch implementation of ResNet-s for CIFAR10 as described in the original paper. The following models are provided:

| Name      | # layers | # params| Test err(paper) | Test err(this impl.)|
|-----------|---------:|--------:|:-----------------:|:---------------------:|
|[ResNet20](https://github.com/akamaster/pytorch_resnet_cifar10/raw/master/pretrained_models/resnet20-12fca82f.th)   |    20    | 0.27M   | 8.75%| **8.27%**|
|[ResNet32](https://github.com/akamaster/pytorch_resnet_cifar10/raw/master/pretrained_models/resnet32-d509ac18.th)  |    32    | 0.46M   | 7.51%| **7.37%**|
|[ResNet44](https://github.com/akamaster/pytorch_resnet_cifar10/raw/master/pretrained_models/resnet44-014dd654.th)   |    44    | 0.66M   | 7.17%| **6.90%**|
|[ResNet56](https://github.com/akamaster/pytorch_resnet_cifar10/raw/master/pretrained_models/resnet56-4bfd9763.th)   |    56    | 0.85M   | 6.97%| **6.61%**|
|[ResNet110](https://github.com/akamaster/pytorch_resnet_cifar10/raw/master/pretrained_models/resnet110-1d1ed7c2.th)  |   110    |  1.7M   | 6.43%| **6.32%**|
|[ResNet1202](https://github.com/akamaster/pytorch_resnet_cifar10/raw/master/pretrained_models/resnet1202-f3b1deed.th) |  1202    | 19.4M   | 7.93%| **6.18%**|

This implementation matches description of the original paper, with comparable or better test error.

## How to run?
```bash
git clone https://github.com/akamaster/pytorch_resnet_cifar10
cd pytorch_resnet_cifar10
chmod +x run.sh && ./run.sh
```

## Details of training
Our implementation follows the paper in straightforward manner with some caveats: **First**, the training in the paper uses 45k/5k train/validation split on the train data, and selects the best performing model based on the performance on the validation set. We *do not perform* validation testing; if you need to compare your results on ResNet head-to-head to the orginal paper keep this in mind. **Second**, if you want to train ResNet1202 keep in mind that you need 16GB memory on GPU.

## Pretrained models for download
1. [ResNet20, 8.27% err](https://github.com/akamaster/pytorch_resnet_cifar10/raw/master/pretrained_models/resnet20.th)
2. [ResNet32, 7.37% err](https://github.com/akamaster/pytorch_resnet_cifar10/raw/master/pretrained_models/resnet32.th)
3. [ResNet44, 6.90% err](https://github.com/akamaster/pytorch_resnet_cifar10/raw/master/pretrained_models/resnet44.th)
4. [ResNet56, 6.61% err](https://github.com/akamaster/pytorch_resnet_cifar10/raw/master/pretrained_models/resnet56.th)
5. [ResNet110, 6.32% err](https://github.com/akamaster/pytorch_resnet_cifar10/raw/master/pretrained_models/resnet110.th)
6. [ResNet1202, 6.18% err](https://github.com/akamaster/pytorch_resnet_cifar10/raw/master/pretrained_models/resnet1202.th)

If you find this implementation useful and want to cite/mention this page, here is a bibtex citation:

```bibtex
@misc{Idelbayev18a,
  author       = "Yerlan Idelbayev",
  title        = "Proper {ResNet} Implementation for {CIFAR10/CIFAR100} in {PyTorch}",
  howpublished = "\url{https://github.com/akamaster/pytorch_resnet_cifar10}",
  note         = "Accessed: 20xx-xx-xx"
}

```

## Environment

| Item | Value |
|---|---|
| OS | Windows 11 |
| Python | 3.11.18 (`conda` environment `resnet-cifar10-replication`) |
| torch / torchvision | 2.5.1+cu121 / 0.20.1+cu121 |
| GPU | NVIDIA GeForce RTX 2060, 6 GB, driver 621.47 |

Full record: [env.md](env.md).

## Installation

```bat
git clone https://github.com/yuzhee114/resnet-cifar10--replication.git
cd resnet-cifar10-replication

conda create -n resnet-cifar10-replication python=3.11 -y
conda activate resnet-cifar10-replication

pip install -r requirements.txt
```

## Data

CIFAR-10 is downloaded by `torchvision` into `./data` on the first run and is
ignored by git.

- archive: `data/cifar-10-python.tar.gz`, 170 498 071 bytes
- MD5: `c58f30108f718f92721af3b95e74349a`

## Pretrained weights

The released checkpoints are not tracked by git:

```bat
python scripts/download_pretrained.py
```

## Reproducing Table 6

The paper trains for 64k iterations with batch size 128. This trainer holds out
5,000 of the 50,000 training images for validation, so an epoch is 352 iterations
instead of the paper's 391: 164 epochs is therefore **57,728 updates, about 90% of
the paper's budget**. The learning rate still drops at 50% and 75% of the run
(epochs 82 and 123), so the shape of the schedule is unchanged. The budget is kept
fixed at 164 epochs so that every member's runs stay comparable; see *Known
deviations* below.

```bat
python trainer.py --arch=resnet20 --epochs=164 --lr-milestones=82,123 ^
    --seed=0 --val-split=5000 -j 2 --save-dir=save_resnet20_s0 ^
    --log-csv=logs/resnet20_seed0.csv --config-out=logs/resnet20_seed0.json ^
    --run-csv=logs/runs.csv
```

ResNet-110 and ResNet-1202 additionally use the paper's warm-up:

```bat
python trainer.py --arch=resnet110 --epochs=164 --lr-milestones=82,123 ^
    --warmup-iters=400 --seed=0 --val-split=5000 -j 2 ^
    --save-dir=save_resnet110_s0 --log-csv=logs/resnet110_seed0.csv ^
    --run-csv=logs/runs.csv
```

ResNet-1202 (19.4 M parameters) requires about 16 GB of VRAM and is not run on
this 6 GB GPU.

### Known deviations from the paper

| Deviation | Effect |
|---|---|
| 57,728 optimisation steps instead of 64,000 | About 10% less training; applies to every run, so depth and ablation comparisons stay fair. |
| Normalisation uses the fixed ImageNet per-channel mean/std (`0.485/0.456/0.406`, `0.229/0.224/0.225`) of the upstream trainer, not the paper's per-pixel mean subtraction | Inherited from the reference implementation; present in every run. |
| Checkpoints are selected on the 5,000-image validation split, as in the paper | Comparable; the test set is never used for selection. |

All models, three seeds, and the aggregation of the runs into
`results/summary.csv`:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_sweep.ps1
python scripts/summarize.py
```

`scripts/run_sweep.ps1` skips runs whose per-epoch CSV is already complete, so
it can be restarted after an interruption.

## Outputs

Every run prints one line per epoch and ends with a single result line:

```
RESULT arch=resnet20 seed=0 epochs=164 best_val=<val> test_acc=<acc> test_err=<err>
```

`test_err` is the test-set classification error in percent, i.e. the quantity
reported in Table 6 of the paper.

## Runtime and results

| Model | Params | Test err, paper (Table 6) | Test err, ours (mean ± std) | Wall clock, 164 epochs |
|---|---|---|---|---|
| ResNet-20 | 0.27 M | 8.75 | 8.94 ± 0.26 (3 seeds) | 293–296 min (macOS CPU); ≈75 min on RTX 2060, extrapolated from 27.4 s/epoch |
| ResNet-56 | 0.85 M | 6.97 | 8.39 ± 0.92 (3 seeds) | 168–254 min (RTX 2060) |
| ResNet-1202 | 19.4 M | 7.93 | not reproduced — needs 16 GB of VRAM, this GPU has 6 GB | – |

ResNet-32, ResNet-44 and ResNet-110 were not attempted; the depth comparison in
this repository is built on the two depths the group ran end to end.

Every finished run is stored as `logs/<arch>_seed<S>.csv` (per-epoch metrics) and
`.json` (resolved configuration). `logs/runs.csv` holds one row per run, and
`logs/eval/<arch>_seed<S>.txt` keeps the final evaluation output. Running
`python scripts/summarize.py` regenerates `results/summary.csv` from `logs/runs.csv`.

The ResNet-56 gap of +1.42 pp is analysed in `results/checks/`: the released
upstream checkpoint scores 6.61% through the same test loader, so the evaluation
path is verified, and `resnet56_checkpoint_selection.csv` shows the spread is not
an artefact of validation-based selection. The depth comparison itself, with a
Welch test on the 20 → 56 improvement (0.55 pp, p = 0.41, 95% CI [−1.52, 2.62]),
is written up in [results/depth_comparison.md](results/depth_comparison.md);
training curves and the depth figure are in `results/figures/`.

## Data-augmentation ablation (extension)

The extension changes exactly one factor of the baseline recipe: same trainer,
same seeds, same 164-epoch budget, same 45k/5k split and the same
validation-based selection, with the two random augmentations (32×32 random crop
with padding 4, and random horizontal flip) switched off. The switch is opt-in,
so every run that does not pass it is unchanged.

```bat
python trainer.py --arch=resnet20 --epochs=164 --lr-milestones=82,123 ^
    --no-augmentation --seed=0 --val-split=5000 -j 0 ^
    --save-dir save_noaug/seed0 --log-csv logs/resnet20_noaug_seed0.csv ^
    --config-out logs/resnet20_noaug_seed0.json --run-csv logs/runs_noaug.csv
```

| Arm | seed 0 | seed 1 | seed 2 | mean ± sd |
|---|---|---|---|---|
| augmentation on (baseline) | 9.13 | 8.64 | 9.05 | 8.94 ± 0.26 |
| augmentation off | 16.02 | 16.31 | 16.62 | 16.32 ± 0.30 |
| paired difference | +6.89 | +7.67 | +7.57 | **+7.38 ± 0.42** |

The paired difference is +7.38 pp (+82.5% relative), and it is the two random
augmentations that carry it rather than the optimiser: without them the network
reaches 100% training accuracy at a training loss near 1e-3 while validation
accuracy stalls around 84%, so what is lost is regularisation, not capacity.
`python scripts/compare_ablation.py` regenerates `results/ablation_summary.csv`
and `results/figures/ablation.png`.

Two runs of this arm were affected by the machine rather than the recipe, and both
are visible in the run records: seed 1 diverged to NaN at epoch 116 and reports its
best checkpoint (epoch 114), and seed 2 was resumed from epoch 151 after a GPU
driver reset, so its `minutes` field covers only the resumed segment.

## Logs

| Path | Content |
|---|---|
| `logs/<arch>_seed<S>.csv` | per-epoch train/val loss and accuracy, learning rate, wall-clock |
| `logs/<arch>_seed<S>.json` | resolved configuration, torch/CUDA versions, GPU name, split sizes |
| `logs/runs.csv` | one row per finished run: test error, wall-clock, git commit |
| `logs/runs_noaug.csv` | the same, for the no-augmentation arm |
| `results/summary.csv` | mean ± std per model, written by `scripts/summarize.py` |
| `results/ablation_summary.csv` | per-seed and paired baseline-vs-ablation table |
| `logs/eval/<arch>_seed<S>.txt` | final test-set evaluation output of a run |
| `results/checks/` | upstream-weight pipeline check and checkpoint-selection check |
| `results/figures/` | training curves and the depth comparison |

Checkpoints (`save_*/`, `*.th`) and `data/` are ignored by git.
