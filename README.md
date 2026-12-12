Flow2 使用类别结构最优传输流匹配（CSOT-FM）对双模态遥感图像做像素分类。模型训练结合分类损失、类内最优传输流匹配和分布过渡损失，推理时用固定步长 ODE 更新模态特征。

## 绘图

在 `classification_demo2` 根目录启动 `fusion` 环境。绘图使用 Matplotlib，数据集可视化默认读取本地 `DATASETS/`。

```bash
conda activate fusion

# 数据集伪彩色图、LiDAR/DSM、真实标签和 Augsburg SAR
MPLBACKEND=Agg python visual.py --dataset all

# 四个数据集的类别颜色图例
MPLBACKEND=Agg python generate_dataset_legends.py --dataset all

# 使用脚本内置的历史指标复现 ρ₀ 敏感性图
MPLBACKEND=Agg python parameter_sensitivity_reproduction.py

# 在训练结束后用测试 OA 最高的一次运行的权重生成分类图
MPLBACKEND=Agg python train_flow.py --dataset Trento --device cuda:2 --gen_map
MPLBACKEND=Agg python train_flow_backbone.py --dataset Trento --backbone resnet --device cuda:2 --gen_map
```

独立绘图默认输出到 `visual_outputs/`、`class_legends/` 和 `Result_Sensitivity/`。预测分类图保存在对应的 `result/<实验目录>/`。
