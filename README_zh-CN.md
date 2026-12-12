[English](README.md) | [简体中文](README_zh-CN.md)

# CSOT-FM — AAAI 2027

## Class-Structured Optimal Transport Flow Matching for Joint Classification of Hyperspectral and LiDAR Data

### 面向高光谱与 LiDAR 联合分类的类别结构最优传输流匹配

**本仓库为论文的官方 PyTorch 实现，论文已被 AAAI 2027 接收。**

**Yuechen Zhao\*¹、Quan Zhang\*¹、Weilong Zhu¹、Yongquan Feng†¹、Dongzi Wang²、Yuanxi Peng¹**

¹ 国防科技大学计算机学院，中国<br>
² 武警工程大学重点实验室，中国

\* 共同第一作者。† 通讯作者。

[代码仓库](https://github.com/ZhangQuan-hub/CSOT-FM) · [环境安装](#环境安装) · [数据准备](#数据准备) · [使用方法](#使用方法) · [引用](#引用)

## 方法简介

高光谱图像（HSI）和 LiDAR 数据提供互补的光谱与结构信息。现有判别式方法往往难以充分刻画类别特定的分布，以及类别边界附近的混合像素。

我们提出**类别结构最优传输流匹配（CSOT-FM）**，将 HSI–LiDAR 联合分类表述为类别结构约束下的连续分布传输问题。

### 方法特点

- **类别判别最优传输流**：通过类内最优传输，在单模态特征与共享融合目标之间建立对应关系，并利用速度网络学习连续传输路径。
- **分布过渡建模**：构建邻近类别之间的过渡分布，增强易混淆边界像素的表征能力。
- **三步特征细化**：每个模态通过 3 步中点法（Midpoint RK2）更新特征，再进行动态融合与分类。
- **四个基准数据集**：在 MUUFL、Houston 2013、Augsburg 和 Trento 上进行实验验证。

整体训练目标为：

$$
\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{cls}} + \lambda_{\mathrm{CD}}\mathcal{L}_{\mathrm{CD}} + \lambda_{\mathrm{DT}}\mathcal{L}_{\mathrm{DT}}.
$$

## 实验结果

论文对每个类别选取 **20 个训练像素、10 个验证像素**，其余有标签像素用于测试。以下为论文报告的 **5 次独立运行的均值 ± 标准差**。

| 数据集 | 类别数 | OA（%） | AA（%） | κ × 100 |
| --- | ---: | ---: | ---: | ---: |
| MUUFL | 11 | **85.82 ± 0.71** | **87.55 ± 0.97** | **81.69 ± 0.93** |
| Houston 2013 | 15 | **94.61 ± 1.27** | **95.44 ± 1.02** | **94.17 ± 1.38** |
| Augsburg | 7 | **86.90 ± 2.21** | **80.94 ± 0.69** | **81.97 ± 2.87** |
| Trento | 6 | **98.79 ± 0.43** | **98.20 ± 0.37** | **98.39 ± 0.57** |

论文在 MUUFL 上报告的参数量为 **0.474 M**，计算量为 **13.68 M FLOPs**。

## 环境安装

论文使用的实验环境为 **Ubuntu 22.04、Python 3.10、PyTorch 2.9.1**。

### 克隆仓库

数据集与模型权重使用 [Git LFS](https://git-lfs.com/) 管理，请在克隆前安装 Git LFS：

```bash
git lfs install
git clone https://github.com/ZhangQuan-hub/CSOT-FM.git
cd CSOT-FM
git lfs pull
```

### 创建运行环境

```bash
conda create -n csot-fm python=3.10 -y
conda activate csot-fm
python -m pip install numpy scipy scikit-learn matplotlib
```

请根据系统与 CUDA 环境，按照 [PyTorch 官方说明](https://pytorch.org/get-started/previous-versions/) 安装适用的 **PyTorch 2.9.1** CPU/CUDA 版本。

## 数据准备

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

## 使用方法

以下命令均在仓库根目录执行。

### 训练与评估

以下训练示例指定了论文中的数值超参数：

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

### 预测分类图

在训练命令中添加 `--gen_map`，即可在实验目录中为有标签像素保存预测分类图。

### 数据集可视化与类别图例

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

## 仓库结构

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

## 引用

如果本工作对您的研究有帮助，欢迎引用：

```bibtex
@inproceedings{zhao2027csotfm,
  title     = {Class-Structured Optimal Transport Flow Matching for Joint Classification of Hyperspectral and LiDAR Data},
  author    = {Zhao, Yuechen and Zhang, Quan and Zhu, Weilong and Feng, Yongquan and Wang, Dongzi and Peng, Yuanxi},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## 致谢

本研究获得湖南省研究生科研创新项目资助，项目编号为 **XJQZB2026009**。感谢数据提供方及相关方法作者作出的贡献。

## 许可证与联系

代码使用 [MIT 许可证](LICENSE)。数据集仍须遵守原始提供方的使用条款。

实现问题请提交 [GitHub Issue](https://github.com/ZhangQuan-hub/CSOT-FM/issues)。学术交流可联系通讯作者 **Yongquan Feng**：`fengyongquan12@nudt.edu.cn`。
