# Flow

Flow 使用类别结构最优传输流匹配（CSOT-FM）对双模态遥感图像做像素分类。模型结合分类、类内最优传输流匹配和分布过渡损失训练，推理时用固定步长 ODE 更新两路特征，再融合并分类。

## 环境准备

在项目根目录执行下文的命令。如果已有安装了依赖的环境，直接激活即可。新建 Conda 环境可使用以下命令。

```bash
conda create -n flow python=3.11
conda activate flow
python -m pip install numpy scipy scikit-learn matplotlib
```

再根据操作系统和运行设备安装 PyTorch。仅用 CPU 时选择 CPU 版本，使用 NVIDIA GPU 时选择与驱动兼容的 CUDA 版本。[PyTorch 官方安装页面](https://pytorch.org/get-started/locally/)

## 数据集

训练和数据集可视化默认读取项目中的 `DATASETS/`。使用其他位置时，用 `--data_path` 指定包含各数据集子目录的根目录。数据集名称和文件名按下表填写。

| 子目录 | `.mat` 文件 | 训练支持的模态组合 |
| --- | --- | --- |
| `Houston/` | `houston_hsi.mat`、`houston_lidar.mat`、`houston_gt.mat` | HSI + LiDAR |
| `Trento/` | `trento_hsi.mat`、`trento_lidar.mat`、`trento_gt.mat` | HSI + LiDAR |
| `MUUFL/` | `muufl_hsi.mat`、`muufl_lidar.mat`、`muufl_gt.mat` | HSI + LiDAR |
| `Augsburg/` | `HSI_data.mat`、`LiDAR_data.mat`、`SAR_data.mat`、`All_Label.mat` | HSI + LiDAR、HSI + SAR、LiDAR + SAR |

训练默认每类抽取 20 个训练像素和 10 个验证像素，其余标注像素用于测试。归一化统计量来自训练像素。

运行训练或数据集绘图前，按上表备齐所选数据集的 `.mat` 文件。类别图例直接使用脚本内置的类别和配色。

## 训练与评估

[train_flow.py](train_flow.py) 是唯一的训练入口。首次运行可以用 Trento 在 CPU 上完成一轮训练、验证和测试。

```bash
python train_flow.py --dataset Trento --device cpu --num_runs 1 --epochs 1 --warmup_epochs 0 --trainval_finetune_epochs 0 --no_tta
```

以下是常规训练的示例。

```bash
python train_flow.py --dataset Trento --device cuda:0
```

| 参数 | 默认值 | 用途 |
| --- | --- | --- |
| `--dataset` | `MUUFL` | 选择数据集。 |
| `--device` | `cuda:1` | 单卡可指定 `cuda:0`，也可直接指定 `cpu`。CUDA 不可用时会回退到 CPU。 |
| `--patch_size`、`--batch_size` | `7`、`64` | 控制图像块边长和批大小。 |
| `--num_runs`、`--seed` | `5`、`255` | 设置重复次数与起始随机种子，每次运行的种子递增 1。 |
| `--epochs`、`--warmup_epochs` | `200`、`20` | 设置训练轮数和仅使用分类损失的预热轮数。 |
| `--selection_metric` | `OA` | 选择验证集指标，可用 `OA`、`AA` 或 `Kappa`。 |
| `--trainval_finetune_epochs` | `40` | 选定权重后，合并训练与验证样本进行微调。设为 `0` 可跳过。 |

训练产物保存在 `result/<数据集>_flow_<消融配置>_<时间戳>/`。其中 `.log` 记录训练过程及验证和测试指标，`.pth` 保存每次运行的权重及跨运行最佳权重，`.mat` 保存总体准确率（OA）、平均类别准确率（AA）、Kappa 和各类别准确率的汇总。

## 可视化

### 数据集图

[visual.py](visual.py) 生成高光谱伪彩色图、LiDAR/DSM 图、带局部放大的真实标签图和总览图。默认保存到 `visual_outputs/<数据集>/`，可用 `--save_dir` 更改目录。

```bash
python visual.py --dataset Trento --save_dir ./trento_figures
```

四个数据集的文件齐全后，可以批量生成数据集图。

```bash
python visual.py --dataset all
```

### 类别图例

[generate_legends.py](generate_legends.py) 生成独立的类别图例 PNG，默认保存到 `class_legends/`。`--output-dir` 更改输出目录，`--output` 用于指定单个数据集的输出文件。

```bash
python generate_legends.py --dataset all
python generate_legends.py --dataset MUUFL --output ./class_legends/muufl.png
```

### 预测分类图

训练时加 `--gen_map`，脚本会使用测试 OA 最高的那次运行的权重，对有真实标签的像素位置生成预测图，并将 `*_map_*.png` 保存到对应的实验目录。

```bash
python train_flow.py --dataset Trento --device cuda:0 --gen_map
```

