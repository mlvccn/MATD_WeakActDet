# README

## Official code of "Motion-Appearance Tubelet Discrimination Network for Weakly-Supervised Spatio-Temporal Action Detection"

[![Python](https://img.shields.io/badge/Python-3.8-blue)](https://www.python.org/) [![PyTorch](https://img.shields.io/badge/PyTorch-1.12.1-blue)](https://pytorch.org/) [![CUDA](https://img.shields.io/badge/CUDA-11.3-green)](https://developer.nvidia.com/cuda-toolkit)

## Introduction

**MATD** localizes actions in space and time using video-level action labels for training. Its two main modules construct local action tubelets and aggregate their frame features.

- **MAT** builds local action tubelets by adaptively combining motion consistency and appearance similarity when linking proposals across frames.
- **TFD** estimates frame-level actionness and uncertainty to weight the features aggregated within each tubelet.

![MATD framework showing proposal extraction, MAT tubelet construction, TFD feature weighting, and action classification](assets/matd_framework.jpg)

## Table of contents

- [Installation](#installation)
- [Dataset](#dataset)
- [Models](#models)
- [Training and Evaluation](#training-and-evaluation)
- [Quantitative Results](#quantitative-results)
- [Qualitative Results](#qualitative-results)
- [Citation](#citation)
- [Contact](#contact)
- [Acknowledgement](#acknowledgement)
- [License](#license)

## Installation

Run the commands from the repository root on a machine with an NVIDIA GPU, a compatible driver, Conda, and Git. This setup uses Python 3.8, PyTorch 1.12.1, and CUDA 11.3. Building Detectron2 from source requires a C++ compiler and a CUDA toolkit that matches the PyTorch build.

```bash
conda create -n matd python=3.8 pip
conda activate matd
python -m pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 \
  --extra-index-url https://download.pytorch.org/whl/cu113
python -m pip install numpy==1.24.4 scipy==1.10.1 Pillow==10.4.0 tqdm==4.67.3
python -m pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git@v0.6'
```

Check that PyTorch can access CUDA.

```bash
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

## Dataset

Table 4 of the paper describes the two benchmarks.

| Dataset | Classes | Videos | Action instances | Train videos | Test videos | Mean video length | Annotated boxes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UCF101-24 | 24 | 3,207 | 4,458 | 2,284 | 910 | 6.9 s | 574k |
| J-HMDB-21 (Split 0) | 21 | 928 | 928 | 660 | 268 | 1.2 s | 32k |

### J-HMDB-21

Prepare the RGB frames, optical flow, split lists, and ground-truth annotation pickle. The pipeline reads the ground-truth pickle for evaluation. Each ROI file contains proposals for the corresponding RGB frame.

```text
data/jhmdb/
├── train.txt
├── test.txt
├── JHMDB-GT.pkl
└── <class>/<video>/
    ├── rgb/00001.jpg
    ├── flow/
    │   ├── u/00001.jpg
    │   └── v/00001.jpg
    └── rois/00001.npy
```

Use one line per video in `train.txt` and `test.txt`, with the fields `index class split video_path`. For example, `0 brush_hair train brush_hair/example_video`. To prepare Split 0, run [prepare_paper_splits.py](scripts/prepare_paper_splits.py) on a source directory that already contains RGB frames and optical flow.

```bash
python scripts/prepare_paper_splits.py jhmdb /path/to/preprocessed/jhmdb \
  /path/to/JHMDB-GT.pkl ./data/jhmdb
ln -s /path/to/JHMDB-GT.pkl ./data/jhmdb/JHMDB-GT.pkl
```

### UCF101-24

Use the same per-video layout under `data/ucf24/`. Prepare the split lists from the first split in the UCF101-24 annotation pickle.

```bash
python scripts/prepare_paper_splits.py ucf24 /path/to/preprocessed/ucf24 \
  /path/to/UCF101v2-GT.pkl ./data/ucf24
ln -s /path/to/UCF101v2-GT.pkl ./data/ucf24/UCF101v2-GT.pkl
```

## Models

Place the Stage-1 proposal scorer and the RGB and optical-flow backbone checkpoints in the following layout. The launcher trains and saves the Stage-2 checkpoints.

```text
data/ckpts/
├── jhmdb/stage1_best.pt
├── ucf24/stage1_best.pt
├── spatial_cnn.pth.tar
└── motion_cnn.pth.tar
```

## Training and Evaluation

### 1. Prepare proposals

If proposals are missing, generate them for the listed videos with the Faster R-CNN region proposal network. The example uses J-HMDB-21. For UCF101-24, use `--dataset ucf24 --dataroot_dir ./data/ucf24`. Pass `--rpn-weights /path/to/model.pkl` to use a local Detectron2 checkpoint.

```bash
CUDA_VISIBLE_DEVICES=0 python train_stage2.py --stage 0 --dataset jhmdb \
  --dataroot_dir ./data/jhmdb --stage0_target_only --missing-rois-only
```

### 2. Train and evaluate on the paper splits

The [experiment launcher](scripts/run_paper_experiments.py) builds local tubelets, trains the two-stream Stage-2 model, and evaluates the final epoch on the annotation split. The examples use four GPUs with a batch size of two per GPU. For a single GPU, set `CUDA_VISIBLE_DEVICES=0` and `--nproc 1` to reach an effective batch size of eight through gradient accumulation.

**UCF101-24**

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/run_paper_experiments.py ucf24 \
  --data-root ./data/ucf24 --gt-pkl ./data/ucf24/UCF101v2-GT.pkl \
  --stage1-ckpt ./data/ckpts/ucf24/stage1_best.pt \
  --spatial-ckpt ./data/ckpts/spatial_cnn.pth.tar \
  --motion-ckpt ./data/ckpts/motion_cnn.pth.tar \
  --output ./experiments/paper_ucf24 --nproc 4 --microbatch 2 \
  --paper-architecture --variant baseline
```

**J-HMDB-21**

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/run_paper_experiments.py jhmdb \
  --data-root ./data/jhmdb --gt-pkl ./data/jhmdb/JHMDB-GT.pkl \
  --stage1-ckpt ./data/ckpts/jhmdb/stage1_best.pt \
  --spatial-ckpt ./data/ckpts/spatial_cnn.pth.tar \
  --motion-ckpt ./data/ckpts/motion_cnn.pth.tar \
  --output ./experiments/paper_jhmdb --nproc 4 --microbatch 2 \
  --paper-architecture --variant baseline
```

The release baseline fixes the MAT fusion coefficients $(\beta_1, \beta_2, b)$ to $(2, 2, -1)$. Equation 11 in the paper defines them as learnable scalars. Each run writes its settings to `baseline/paper_config.json` and its evaluation to `baseline/detection_results/paper_tubes_tube_eval.json` under its output directory.

### 3. Evaluate saved predictions

To recompute Video-mAP, use the same tube IoU and AP settings as the experiment launcher. The example uses J-HMDB-21 at IoU 0.5. For UCF101-24, use the corresponding paths and `--iou-thres 0.2`.

```bash
python evaluate_tubes.py \
  --gt-pkl ./data/jhmdb/JHMDB-GT.pkl \
  --det-pkl ./experiments/paper_jhmdb/baseline/detection_results/paper_tubes.pkl \
  --data-root ./data/jhmdb --split test \
  --iou-thres 0.5 --norm-method 224 --tube-iou-mode area_union --ap-mode mean_precision
```

### J-HMDB-21 release preset

Use the standalone J-HMDB-21 launcher below for the release preset. This launcher evaluates each epoch on `test.txt` with frame-set tube IoU and VOC AP, then selects the highest-scoring checkpoint.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_jhmdb_pipeline.py \
  --exp-name matd_jhmdb \
  --base-exp-dir ./experiments \
  --data-root ./data/jhmdb \
  --gt-pkl ./data/jhmdb/JHMDB-GT.pkl \
  --stage1-ckpt ./data/ckpts/jhmdb/stage1_best.pt \
  --spatial-ckpt ./data/ckpts/spatial_cnn.pth.tar \
  --motion-ckpt ./data/ckpts/motion_cnn.pth.tar \
  --nproc 1
```

Outputs are saved under `experiments/matd_jhmdb/`. The selected checkpoint is `ckpts/jhmdb/stage2_best_map.pt`, and the epoch scores are listed in `detection_results/jhmdb_full_pipeline_map_sweep.json`.

## Quantitative Results

### Experimental settings

The paper uses a two-stream backbone pretrained on UCF101 and trains with video-level action labels. Each input clip contains 6 frames at 224 × 224, with 300 region proposals and 7 × 7 RoI features. Training uses Adam for 10 epochs, a batch size of 8, a base learning rate of 0.0001, and an NMS threshold of 0.3. The MAT motion prediction coefficient $\gamma$ is 0.3, and the TFD loss weight $\lambda_{\mathrm{ctr}}$ is 1.0. The experiments use four NVIDIA RTX 3090 GPUs.

At inference, local tubelets from each video are linked into complete action tubes. The paper evaluates Video-mAP at tube IoU 0.2 on UCF101-24 and 0.5 on J-HMDB-21. Its tube IoU sums intersection and union areas across the frames covered by either tube. For each class, AP averages the highest precision at each distinct recall value. Video-mAP averages AP across classes.

### Comparison with prior methods

Table 5 reports Video-mAP in percent. With the same two-stream backbone, MATD improves on DAT-detector by 1.8 percentage points on UCF101-24 and 1.6 points on J-HMDB-21.

| Method | Venue | Backbone | UCF101-24 @0.2 | J-HMDB-21 @0.5 |
| --- | --- | --- | ---: | ---: |
| **Fully supervised** | | | | |
| TACNet | CVPR 2019 | ResNet-50 | 52.9 | 73.4 |
| YOWO | arXiv 2019 | ResNeXt-101 | 48.8 | 58.1 |
| MOC | ECCV 2020 | DLA-34 | 53.8 | 70.2 |
| ACAR-Net | CVPR 2021 | SlowFast-R50 | — | 80.1 |
| TubeR | CVPR 2022 | I3D | 58.4 | 82.3 |
| STDet | TIP 2024 | SlowFast-R50 | 79.2 | — |
| STMixer-T | TPAMI 2024 | CSN-152 | 87.1 | 87.0 |
| **Weakly supervised with an offline object detector** | | | | |
| GuessWA | CVIU 2020 | VGG | 45.8 | 35.8 |
| UAWS | ECCV 2020 | SlowFast-R50 | 61.7 | — |
| GLNet | TMM 2020 | I3D | 45.5 | 50.8 |
| **Weakly supervised without an offline object detector** | | | | |
| PL | BMVC 2017 | — | 37.4 | — |
| VideoLSTM | CVIU 2018 | VGG | 36.9 | — |
| FLEX | NeurIPS 2018 | I3D | 43.9 | — |
| DAT-detector | PR 2024 | Two-stream | 48.1 | 36.6 |
| **MATD** | — | Two-stream | **49.9** | **38.2** |

### Module and component ablations

Tables 6–8 report Video-mAP in percent. Gains are measured in percentage points relative to the first row of each table.

**MAT and TFD (Table 6)**

| MAT | TFD | UCF101-24 @0.2 | Gain | J-HMDB-21 @0.5 | Gain |
| :---: | :---: | ---: | ---: | ---: | ---: |
| — | — | 45.2 | — | 34.3 | — |
| ✓ | — | 47.5 | +2.3 | 36.2 | +1.9 |
| — | ✓ | 47.9 | +2.7 | 36.7 | +2.4 |
| ✓ | ✓ | **49.9** | +4.7 | **38.2** | +3.9 |

**MAT components (Table 7)**

Rows without motion consistency use the IoU between adjacent-frame proposals. The appearance-only row gives this IoU and appearance similarity equal weight.

| Motion consistency | Appearance consistency | Adaptive fusion | UCF101-24 @0.2 | Gain | J-HMDB-21 @0.5 | Gain |
| :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| — | — | — | 47.9 | — | 36.7 | — |
| ✓ | — | — | 48.5 | +0.6 | 37.2 | +0.5 |
| — | ✓ | — | 48.7 | +0.8 | 37.4 | +0.7 |
| ✓ | ✓ | — | 49.2 | +1.3 | 37.7 | +1.0 |
| ✓ | ✓ | ✓ | **49.9** | +2.0 | **38.2** | +1.5 |

**TFD components (Table 8)**

| Actionness | Uncertainty | Local temporal regularization | UCF101-24 @0.2 | Gain | J-HMDB-21 @0.5 | Gain |
| :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| — | — | — | 47.5 | — | 36.2 | — |
| ✓ | — | — | 48.4 | +0.9 | 37.0 | +0.8 |
| — | ✓ | — | 48.1 | +0.6 | 36.7 | +0.5 |
| ✓ | ✓ | — | 49.2 | +1.7 | 37.7 | +1.5 |
| ✓ | ✓ | ✓ | **49.9** | +2.4 | **38.2** | +2.0 |

Section 4.6.1 reports about 8 hours per UCF101-24 training run and 1 hour per J-HMDB-21 run. The 10 module-ablation runs per dataset total about 90 hours.

### Hyperparameter sensitivity

Tables 9 and 10 vary the MAT motion prediction coefficient $\gamma$ and the TFD temporal regularization weight $\lambda_{\mathrm{ctr}}$. Both datasets reach their highest reported Video-mAP at $\gamma = 0.3$ and $\lambda_{\mathrm{ctr}} = 1.0$.

**Motion prediction coefficient (Table 9)**

| $\gamma$ | UCF101-24 @0.2 | J-HMDB-21 @0.5 |
| ---: | ---: | ---: |
| 0.0 | 48.6 | 37.3 |
| 0.1 | 49.3 | 37.8 |
| **0.3** | **49.9** | **38.2** |
| 0.5 | 49.6 | 38.0 |
| 0.7 | 49.3 | 37.7 |
| 0.9 | 49.0 | 37.5 |
| 1.0 | 48.8 | 37.3 |

**Temporal regularization weight (Table 10)**

| $\lambda_{\mathrm{ctr}}$ | UCF101-24 @0.2 | J-HMDB-21 @0.5 |
| ---: | ---: | ---: |
| 0.0 | 49.2 | 37.7 |
| 0.1 | 49.4 | 37.9 |
| 0.5 | 49.7 | 38.1 |
| **1.0** | **49.9** | **38.2** |
| 2.0 | 49.8 | 38.1 |
| 5.0 | 49.5 | 37.8 |
| 10.0 | 49.1 | 37.5 |

## Qualitative Results

### Qualitative visualization on UCF101-24

Figure 3 compares DAT-detector (top) with MATD (bottom). MATD maintains the two actor tracks through the overlap in the sixth frame. Blue and orange boxes mark different action instances.

![DAT-detector and MATD detections on UCF101-24](assets/matd_qualitative_ucf24.png)

### Qualitative visualization on J-HMDB-21

Figure 4 compares DAT-detector (top) with MATD (bottom) on a fast-motion clip. MATD maintains the action tube across the actor's movement.

![DAT-detector and MATD detections on J-HMDB-21](assets/matd_qualitative_jhmdb.png)

### Failure cases

Blue boxes show MATD predictions and red boxes show ground truth. In the UCF101-24 basketball clip (Figure 5), the predicted action starts early. In the J-HMDB-21 jump clip (Figure 6), the predicted tube breaks at frame 4 as the actor moves quickly and blends into the background.

![UCF101-24 basketball failure case](assets/matd_failure_ucf24.png)

![J-HMDB-21 jump failure case](assets/matd_failure_jhmdb.png)

## Citation

Cite *Motion-Appearance Tubelet Discrimination Network for Weakly-Supervised Spatio-Temporal Action Detection* when using MATD.

## Contact

<!-- Add the project contact here. -->

## Acknowledgement

MATD builds on [DAT-detector](https://github.com/lee-jiyoung/dat-detector) and the [two-stream action recognition backbone](https://github.com/jeffreyyihuang/two-stream-action-recognition).

## License

<!-- Add the project license here. -->
