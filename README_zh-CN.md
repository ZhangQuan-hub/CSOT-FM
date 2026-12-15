[English](README.md) | [简体中文](README_zh-CN.md)

# 🌈 CSOT-FM — AAAI 2027

**Class-Structured Optimal Transport Flow Matching for Joint Classification of Hyperspectral and LiDAR Data**

**面向高光谱与 LiDAR 联合分类的类别结构最优传输流匹配**

[![arXiv](https://img.shields.io/badge/arXiv-2612.21439-b31b1b.svg?logo=arxiv)](https://arxiv.org/abs/2612.21439)

## 🎉 最新消息

我们的论文已被 **AAAI 2027 接收**！本仓库提供 CSOT-FM 的官方 PyTorch 实现。

[代码仓库](https://github.com/ZhangQuan-hub/CSOT-FM) · [环境安装](#installation) · [数据准备](#datasets) · [使用方法](#usage) · [引用](#citation)

## 🔍 方法简介

高光谱图像（HSI）与激光雷达（LiDAR）数据提供互补的光谱和结构信息，能够自然协同以提升多模态联合分类性能。现有方法主要依赖判别式决策边界，难以刻画类别特定的分布，也难以准确表征边界区域中的混合像素。针对这一问题，我们提出面向 HSI–LiDAR 联合分类的类别结构最优传输流匹配（CSOT-FM），将该任务重新表述为连续分布传输问题。具体而言，我们采用类别级最优传输，在单模态 HSI、LiDAR 样本与同类融合特征之间建立对应关系，并利用速度网络学习类别级连续传输过程。此外，我们为边界像素选择候选邻近类别，并显式构建这些像素与邻近类别分布之间的连续过渡区域，以增强边界样本的表征。在四个数据集上的实验表明，精确的类别级建模能够有效提升模型性能。

<a name="installation"></a>

## 🛠️ 环境安装

论文使用的实验环境为 **Ubuntu 22.04、Python 3.10、PyTorch 2.9.1**。

### 📥 克隆仓库

数据集与模型权重使用 [Git LFS](https://git-lfs.com/) 管理，请在克隆前安装 Git LFS：

```bash
git lfs install
git clone https://github.com/ZhangQuan-hub/CSOT-FM.git
cd CSOT-FM
git lfs pull
```

### 🐍 创建运行环境

```bash
conda create -n csot-fm python=3.10 -y
conda activate csot-fm
python -m pip install numpy scipy scikit-learn matplotlib
```

请根据系统与 CUDA 环境，按照 [PyTorch 官方说明](https://pytorch.org/get-started/previous-versions/) 安装适用的 **PyTorch 2.9.1** CPU/CUDA 版本。

<a name="datasets"></a>

## 🗂️ 数据准备

请按以下结构组织 MATLAB 数据文件：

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

可通过 `--data_path /path/to/DATASETS` 指定其他数据根目录。命令行支持的数据集名称为 `MUUFL`、`Houston`、`Augsburg` 和 `Trento`。

请遵守原始数据提供方的使用条件，并引用对应数据集。

<a name="usage"></a>

## 🚀 使用方法

以下命令均在仓库根目录执行。

### 🏋️ 训练与评估

训练命令示例：

```bash
python train_flow.py \
  --dataset MUUFL --modalities hsi,lidar --device cuda:0 \
  --num_runs 5 --patch_size 7 --batch_size 64 --epochs 200 \
  --lr 1e-4
```

在其他数据集上训练时，将 `MUUFL` 替换为 `Houston`、`Augsburg` 或 `Trento`。使用 `--device cpu` 可在 CPU 上运行。上述多行命令适用于 Bash，也可合并为一行执行。

脚本会完成训练、验证和测试，输出 **OA、AA、Kappa** 及各类别准确率。日志、模型权重和结果汇总保存在：

```text
result/<Dataset>_flow_<ablation>_<timestamp>/
```

仓库的 `checkpoints/` 目录还通过 Git LFS 提供了四个数据集的保存权重。

查看完整参数列表：

```bash
python train_flow.py --help
```

### 🖼️ 预测分类图

在训练命令中添加 `--gen_map`，即可在实验目录中为有标签像素保存预测分类图。

### 🎨 数据集可视化与类别图例

```bash
python visual.py --dataset all
python generate_legends.py --dataset all
```

数据集可视化默认保存到 `visual_outputs/`，类别图例默认保存到 `class_legends/`。也可以选择单个数据集或自定义输出位置：

```bash
python visual.py --dataset Trento --save_dir ./trento_figures
python generate_legends.py --dataset MUUFL --output ./class_legends/muufl.png
```

无图形界面的环境可在绘图命令前添加 `MPLBACKEND=Agg`。

## 📁 仓库结构

```text
CSOT-FM/
├── flow.py               # 模型与类别结构传输损失
├── train_flow.py         # 训练、验证与测试
├── dataset.py            # 数据加载与预处理
├── visual.py             # 数据集与预测分类图可视化
├── generate_legends.py   # 类别颜色图例生成
├── DATASETS/             # 基准数据集（Git LFS）
├── checkpoints/          # 模型权重（Git LFS）
├── README.md             # 英文说明
├── README_zh-CN.md       # 中文说明
└── LICENSE
```

<a name="citation"></a>

## 📚 引用

如果本工作对您的研究有帮助，欢迎引用：

```bibtex
@inproceedings{zhao2027csotfm,
  title     = {Class-Structured Optimal Transport Flow Matching for Joint Classification of Hyperspectral and LiDAR Data},
  author    = {Zhao, Yuechen and Zhang, Quan and Zhu, Weilong and Feng, Yongquan and Wang, Dongzi and Peng, Yuanxi},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## 📝 许可证与联系

代码使用 [MIT 许可证](LICENSE)。数据集仍须遵守原始提供方的使用条款。

实现问题请提交 [GitHub Issue](https://github.com/ZhangQuan-hub/CSOT-FM/issues)。
