[English](README.md) | [简体中文](README_zh-CN.md)

# CSOT-FM — AAAI 2027

## Class-Structured Optimal Transport Flow Matching for Joint Classification of Hyperspectral and LiDAR Data

**Official PyTorch implementation of our paper accepted at AAAI 2027.**

**Yuechen Zhao\*¹, Quan Zhang\*¹, Weilong Zhu¹, Yongquan Feng†¹, Dongzi Wang², Yuanxi Peng¹**

¹ College of Computer Science and Technology, National University of Defense Technology, China<br>
² Key Laboratory, Engineering University of PAP, China

\* Equal contribution. † Corresponding author.

[Code](https://github.com/ZhangQuan-hub/CSOT-FM) · [Installation](#installation) · [Datasets](#datasets) · [Usage](#usage) · [Citation](#citation)

## Overview

Hyperspectral imagery (HSI) and LiDAR provide complementary spectral and structural information. Existing discriminative methods often struggle to characterize class-specific distributions and mixed pixels near class boundaries.

We propose **Class-Structured Optimal Transport Flow Matching (CSOT-FM)**, which formulates joint HSI–LiDAR classification as a continuous distribution transport problem under class-structured constraints.

### Highlights

- **Class-Discriminative Optimal Transport Flow:** establishes within-class correspondences between unimodal features and shared fused targets through optimal transport, and learns continuous transport paths with a velocity network.
- **Distributional Transition Modeling:** constructs transition distributions between neighboring classes to improve the representation of ambiguous boundary pixels.
- **Three-step feature refinement:** refines each modality using three midpoint RK2 steps, followed by dynamic fusion and classification.
- **Four benchmark datasets:** evaluated on MUUFL, Houston 2013, Augsburg, and Trento.

The overall training objective is:

$$
\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{cls}} + \lambda_{\mathrm{CD}}\mathcal{L}_{\mathrm{CD}} + \lambda_{\mathrm{DT}}\mathcal{L}_{\mathrm{DT}}.
$$

## Results

Results reported in the paper are **mean ± standard deviation over five independent runs**, using **20 training and 10 validation pixels per class**, with the remaining labeled pixels for testing.

| Dataset | Classes | OA (%) | AA (%) | κ × 100 |
| --- | ---: | ---: | ---: | ---: |
| MUUFL | 11 | **85.82 ± 0.71** | **87.55 ± 0.97** | **81.69 ± 0.93** |
| Houston 2013 | 15 | **94.61 ± 1.27** | **95.44 ± 1.02** | **94.17 ± 1.38** |
| Augsburg | 7 | **86.90 ± 2.21** | **80.94 ± 0.69** | **81.97 ± 2.87** |
| Trento | 6 | **98.79 ± 0.43** | **98.20 ± 0.37** | **98.39 ± 0.57** |

On MUUFL, the paper reports **0.474 M parameters** and **13.68 M FLOPs**.

## Installation

The paper uses **Ubuntu 22.04, Python 3.10, and PyTorch 2.9.1**.

### Clone the repository

Datasets and model weights are managed with [Git LFS](https://git-lfs.com/). Install Git LFS before cloning:

```bash
git lfs install
git clone https://github.com/ZhangQuan-hub/CSOT-FM.git
cd CSOT-FM
git lfs pull
```

### Set up the environment

```bash
conda create -n csot-fm python=3.10 -y
conda activate csot-fm
python -m pip install numpy scipy scikit-learn matplotlib
```

Install **PyTorch 2.9.1** with a CPU/CUDA version appropriate for your system using the [official instructions](https://pytorch.org/get-started/previous-versions/).

## Datasets

Organize the MATLAB data files as follows:

```text
DATASETS/
├── Houston/
│   ├── houston_hsi.mat
│   ├── houston_lidar.mat
│   └── houston_gt.mat
├── Trento/
│   ├── trento_hsi.mat
│   ├── trento_lidar.mat
│   └── trento_gt.mat
├── MUUFL/
│   ├── muufl_hsi.mat
│   ├── muufl_lidar.mat
│   └── muufl_gt.mat
└── Augsburg/
    ├── HSI_data.mat
    ├── LiDAR_data.mat
    ├── SAR_data.mat
    └── All_Label.mat
```

Use `--data_path /path/to/DATASETS` to specify a different data root. Dataset names accepted by the CLI are `MUUFL`, `Houston`, `Augsburg`, and `Trento`.

Please comply with the original dataset providers' usage conditions and cite the corresponding datasets.

## Usage

Run the following commands from the repository root.

### Training and evaluation

Example training command with the numerical hyperparameters stated in the paper:

```bash
python train_flow.py \
  --dataset MUUFL --modalities hsi,lidar --device cuda:0 \
  --num_runs 5 --patch_size 7 --batch_size 64 --epochs 200 \
  --lr 1e-4 --weight_decay 1e-4 --semantic_dim 128 \
  --ode_steps 3 --lambda_cd 0.5 --lambda_dt 0.1 \
  --lambda_p 30 --ot_epsilon 30 --beta_margin 0.2 \
  --boundary_topk 2 --lambda0 0.5 \
  --trainval_finetune_epochs 0
```

Replace `MUUFL` with `Houston`, `Augsburg`, or `Trento` to train on another dataset. Use `--device cpu` to run on CPU. The multiline command uses Bash syntax and can also be entered on one line.

The script performs training, validation, and test evaluation, reporting **OA**, **AA**, **Kappa**, and per-class accuracy. Logs, model weights, and result summaries are saved to:

```text
result/<Dataset>_flow_<ablation>_<timestamp>/
```

Saved model weights for the four datasets are also provided in `checkpoints/` through Git LFS.

For the full list of arguments:

```bash
python train_flow.py --help
```

### Classification maps

Add `--gen_map` to the training command to save a prediction map for labeled pixels in the experiment directory.

### Dataset visualization and class legends

```bash
python visual.py --dataset all
python generate_legends.py --dataset all
```

Dataset visualizations are saved under `visual_outputs/`, and class legends under `class_legends/`. To visualize an individual dataset or choose a custom output location:

```bash
python visual.py --dataset Trento --save_dir ./trento_figures
python generate_legends.py --dataset MUUFL --output ./class_legends/muufl.png
```

For headless environments, prefix plotting commands with `MPLBACKEND=Agg`.

## Repository structure

```text
CSOT-FM/
├── flow.py               # Model and class-structured transport losses
├── train_flow.py         # Training, validation, and testing
├── dataset.py            # Data loading and preprocessing
├── visual.py             # Dataset and classification-map visualization
├── generate_legends.py   # Class-color legend generation
├── DATASETS/             # Benchmark data (Git LFS)
├── checkpoints/          # Model weights (Git LFS)
├── README.md             # English documentation
├── README_zh-CN.md       # Chinese documentation
└── LICENSE
```

## Citation

If you find our work useful, please cite:

```bibtex
@inproceedings{zhao2027csotfm,
  title     = {Class-Structured Optimal Transport Flow Matching for Joint Classification of Hyperspectral and LiDAR Data},
  author    = {Zhao, Yuechen and Zhang, Quan and Zhu, Weilong and Feng, Yongquan and Wang, Dongzi and Peng, Yuanxi},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgments

This work was supported by the Postgraduate Scientific Research Innovation Project of Hunan Province under Grant **XJQZB2026009**. We thank the dataset providers and the authors of related methods for their contributions.

## License and contact

The code is released under the [MIT License](LICENSE). Dataset usage remains subject to the original providers' terms.

For implementation questions, please open a [GitHub issue](https://github.com/ZhangQuan-hub/CSOT-FM/issues). For academic correspondence, contact **Yongquan Feng** at `fengyongquan12@nudt.edu.cn`.
