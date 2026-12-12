# -*- coding:utf-8 -*-
"""
HSI + LiDAR 多模态数据加载器
支持: Houston, Trento, MUUFL, Augsburg
"""

import numpy as np
import scipy.io as sio
import os
import torch
import torch.utils.data as Data
import random
from typing import Tuple, Optional


DEFAULT_DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "DATASETS")


def setup_seed(seed: int):
    """设置全局随机种子以确保可复现性"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =============================================================================
# 数据加载
# =============================================================================
def load_data(
    dataset: str, 
    data_path: str = DEFAULT_DATA_PATH,
    seed: int = 42,
    train_per_class: int = 20,
    val_per_class: int = 10
):
    """
    加载 HSI + LiDAR 多模态数据
    
    Args:
        dataset: 数据集名称 (Houston, Trento, MUUFL)
        data_path: 数据集根目录
        seed: 随机种子，用于训练/测试集划分的可复现性
        train_per_class: 每类训练样本数量 (默认20)
        val_per_class: 每类验证样本数量 (默认10)
    
    Returns:
        HSI_data: (H, W, C) 高光谱图像
        LiDAR_data: (H, W, 1) LiDAR/DSM 数据
        Train_data: (H, W) 训练标签掩码
        Val_data: (H, W) 验证标签掩码
        Test_data: (H, W) 测试标签掩码
        GT: (H, W) 完整标签
    """
    # 设置随机种子，确保训练/测试划分可复现
    setup_seed(seed)
    
    if dataset == 'Houston':
        HSI_data = sio.loadmat(os.path.join(data_path, 'Houston/houston_hsi.mat'))
        HSI_data = HSI_data[list(HSI_data.keys())[-1]]
        
        LiDAR_data = sio.loadmat(os.path.join(data_path, 'Houston/houston_lidar.mat'))
        LiDAR_data = LiDAR_data[list(LiDAR_data.keys())[-1]]
        
        GT = sio.loadmat(os.path.join(data_path, 'Houston/houston_gt.mat'))
        GT = GT[list(GT.keys())[-1]]

    elif dataset == 'Trento':
        HSI_data = sio.loadmat(os.path.join(data_path, 'Trento/trento_hsi.mat'))
        HSI_data = HSI_data[list(HSI_data.keys())[-1]]
        
        LiDAR_data = sio.loadmat(os.path.join(data_path, 'Trento/trento_lidar.mat'))
        LiDAR_data = LiDAR_data[list(LiDAR_data.keys())[-1]]
        
        GT = sio.loadmat(os.path.join(data_path, 'Trento/trento_gt.mat'))
        GT = GT[list(GT.keys())[-1]]

    elif dataset == 'MUUFL':
        HSI_data = sio.loadmat(os.path.join(data_path, 'MUUFL/muufl_hsi.mat'))
        HSI_data = HSI_data[list(HSI_data.keys())[-1]]
        
        LiDAR_data = sio.loadmat(os.path.join(data_path, 'MUUFL/muufl_lidar.mat'))
        LiDAR_data = LiDAR_data[list(LiDAR_data.keys())[-1]]
        
        GT = sio.loadmat(os.path.join(data_path, 'MUUFL/muufl_gt.mat'))
        GT = GT[list(GT.keys())[-1]]
        GT[GT == -1] = 0  # 处理无效标签

    elif dataset == 'Augsburg':
        HSI_data = sio.loadmat(os.path.join(data_path, 'Augsburg/HSI_data.mat'))
        HSI_data = HSI_data['HSI_data']

        LiDAR_data = sio.loadmat(os.path.join(data_path, 'Augsburg/LiDAR_data.mat'))
        LiDAR_data = LiDAR_data['LiDAR_data']

        GT = sio.loadmat(os.path.join(data_path, 'Augsburg/All_Label.mat'))
        GT = GT['All_Label'].astype(np.int64)

    else:
        raise ValueError(f"Unknown dataset: {dataset}. Supported: Houston, Trento, MUUFL, Augsburg")
    
    # 统一 LiDAR 为 3D 张量 (H, W, 1)
    if LiDAR_data.ndim == 2:
        LiDAR_data = np.expand_dims(LiDAR_data, axis=-1)
    
    # 划分训练集、验证集、测试集
    Train_data, Val_data, Test_data = pixel_select_with_val(
        GT, train_per_class=train_per_class, val_per_class=val_per_class
    )
    
    # 打印数据集详细信息
    classes = np.unique(GT)
    classes = classes[classes > 0]
    n_classes = len(classes)
    
    print("=" * 60)
    print(f"[Dataset] {dataset}")
    print("=" * 60)
    print(f"  HSI shape:   {HSI_data.shape} (H, W, C)")
    print(f"  LiDAR shape: {LiDAR_data.shape} (H, W, 1)")
    print(f"  GT shape:    {GT.shape} (H, W)")
    print(f"  Classes:     {n_classes} (labels: {list(classes)})")
    print("-" * 60)
    print(f"  Train samples:  {np.sum(Train_data > 0):,} ({train_per_class} per class)")
    print(f"  Val samples:    {np.sum(Val_data > 0):,} ({val_per_class} per class)")
    print(f"  Test samples:   {np.sum(Test_data > 0):,} (remaining)")
    print(f"  Total labeled:  {np.sum(GT > 0):,}")
    print("=" * 60)
    
    return HSI_data.astype(np.float32), LiDAR_data.astype(np.float32), Train_data, Val_data, Test_data, GT



# =============================================================================
# 数据预处理 (无数据泄露版本)
# =============================================================================
def compute_norm_stats(
    X: np.ndarray, 
    train_mask: np.ndarray, 
    norm_type: int = 1
) -> Tuple[np.ndarray, np.ndarray]:
    """
    仅使用训练像素计算归一化统计量 (防止数据泄露)
    
    Args:
        X: (H, W, C) 原始数据
        train_mask: (H, W) 训练像素掩码 (>0 为训练像素)
        norm_type: 1=Z-Score, 2=Min-Max
    
    Returns:
        stats1, stats2: 统计量 (mean/std 或 min/max)
    """
    H, W, C = X.shape
    mask = train_mask > 0  # Boolean mask
    
    stats1 = np.zeros(C, dtype=np.float32)  # mean 或 min
    stats2 = np.zeros(C, dtype=np.float32)  # std 或 max
    
    for i in range(C):
        band = X[:, :, i]
        train_pixels = band[mask]  # 仅提取训练像素
        
        if norm_type == 1:  # Z-Score
            stats1[i] = np.mean(train_pixels)
            stats2[i] = np.std(train_pixels)
        elif norm_type == 2:  # Min-Max
            stats1[i] = np.min(train_pixels)
            stats2[i] = np.max(train_pixels)
    
    return stats1, stats2


def normalize(
    X: np.ndarray, 
    norm_type: int = 1,
    stats: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    train_mask: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    数据标准化 (无数据泄露版本)
    
    Args:
        X: (H, W, C) 原始数据
        norm_type: 1=Z-Score, 2=Min-Max
        stats: 预计算的统计量 (mean/std 或 min/max)，若为 None 则从 train_mask 计算
        train_mask: (H, W) 训练像素掩码，仅当 stats=None 时使用
    
    Returns:
        x: (H, W, C) 归一化后的数据
    """
    x = np.zeros(shape=X.shape, dtype='float32')
    eps = 1e-6  # 数值稳定性
    
    # 计算或使用预计算的统计量
    if stats is not None:
        stats1, stats2 = stats
    elif train_mask is not None:
        stats1, stats2 = compute_norm_stats(X, train_mask, norm_type)
    else:
        # 向后兼容: 无 mask 时使用全局统计量 (会有数据泄露警告)
        print("[WARNING] normalize() called without train_mask - potential data leakage!")
        stats1 = np.zeros(X.shape[2], dtype=np.float32)
        stats2 = np.zeros(X.shape[2], dtype=np.float32)
        for i in range(X.shape[2]):
            if norm_type == 1:
                stats1[i] = np.mean(X[:, :, i])
                stats2[i] = np.std(X[:, :, i])
            else:
                stats1[i] = np.min(X[:, :, i])
                stats2[i] = np.max(X[:, :, i])
    
    # 应用归一化
    if norm_type == 1:  # Z-Score 标准化
        for i in range(X.shape[2]):
            x[:, :, i] = (X[:, :, i] - stats1[i]) / (stats2[i] + eps)
    
    elif norm_type == 2:  # Min-Max 归一化 [0, 1]
        for i in range(X.shape[2]):
            range_val = stats2[i] - stats1[i]
            x[:, :, i] = (X[:, :, i] - stats1[i]) / (range_val + eps)
    
    return x


# =============================================================================
# 训练/测试集划分
# =============================================================================
def pixel_select_with_val(
    Y: np.ndarray, 
    train_per_class: int = 20,
    val_per_class: int = 10
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    划分训练集、验证集、测试集像素
    
    Args:
        Y: (H, W) 标签图
        train_per_class: 每类训练样本数量 (默认20)
        val_per_class: 每类验证样本数量 (默认10)
    
    Returns:
        train_pixels: (H, W) 训练像素掩码
        val_pixels: (H, W) 验证像素掩码
        test_pixels: (H, W) 测试像素掩码
    """
    train_pixels = np.zeros_like(Y)
    val_pixels = np.zeros_like(Y)
    test_pixels = Y.copy()
    
    kinds = np.unique(Y)
    kinds = kinds[kinds > 0]  # 排除背景类0
    
    for label in kinds:
        # 找到该类别的所有像素位置
        positions = np.where(Y == label)
        n_samples = len(positions[0])
        indices = list(range(n_samples))
        random.shuffle(indices)
        
        # 确定训练和验证样本数量
        n_train = min(train_per_class, n_samples - 2)  # 至少保留2个用于val和test
        n_train = max(1, n_train)
        
        n_val = min(val_per_class, n_samples - n_train - 1)  # 至少保留1个用于test
        n_val = max(1, n_val)
        
        # 划分索引
        train_indices = indices[:n_train]
        val_indices = indices[n_train:n_train + n_val]
        # test_indices = indices[n_train + n_val:]  # 隐式：剩余的都是测试集
        
        # 设置训练像素
        for idx in train_indices:
            r, c = positions[0][idx], positions[1][idx]
            train_pixels[r, c] = label
            test_pixels[r, c] = 0
        
        # 设置验证像素
        for idx in val_indices:
            r, c = positions[0][idx], positions[1][idx]
            val_pixels[r, c] = label
            test_pixels[r, c] = 0
    
    return train_pixels, val_pixels, test_pixels


def pixel_select(
    Y: np.ndarray, 
    train_ratio: Optional[float] = None,
    train_per_class: Optional[int] = 20
) -> Tuple[np.ndarray, np.ndarray]:
    """
    按比例或固定数量随机划分训练/测试像素 (向后兼容)
    
    Args:
        Y: (H, W) 标签图
        train_ratio: 训练集比例 (如果指定，优先使用)
        train_per_class: 每类训练样本数量 (默认20)
    
    Returns:
        train_pixels: (H, W) 训练像素掩码
        test_pixels: (H, W) 测试像素掩码
    """
    test_pixels = Y.copy()
    kinds = np.unique(Y)
    kinds = kinds[kinds > 0]  # 排除背景类0
    
    for label in kinds:
        num = np.sum(Y == label)
        
        # 确定训练样本数量
        if train_ratio is not None:
            train_num = max(1, int(round(num * train_ratio)))
        else:
            train_num = min(train_per_class, num - 1)  # 保证至少有1个测试样本
            train_num = max(1, train_num)  # 至少1个训练样本
        
        # 找到该类别的所有像素位置
        positions = np.where(Y == label)
        indices = list(range(len(positions[0])))
        
        # 随机选择训练样本
        train_indices = random.sample(indices, min(train_num, len(indices)))
        
        # 将训练样本从测试集中移除
        for idx in train_indices:
            test_pixels[positions[0][idx], positions[1][idx]] = 0
    
    train_pixels = Y - test_pixels
    return train_pixels, test_pixels


# =============================================================================
# Patch 提取
# =============================================================================
def get_image_cubes(
    hsi_data: np.ndarray,
    lidar_data: np.ndarray,
    pixels_select: np.ndarray,
    patch_size: int = 11  # [修复] 默认改为网络支持的奇数 11
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    提取以标记像素为中心的 HSI 和 LiDAR patch
        hsi_data: (H, W, C_hsi) HSI 数据
        lidar_data: (H, W, C_lidar) LiDAR 数据
        pixels_select: (H, W) 标签掩码
        patch_size: patch 边长 (偶数或奇数)
    """
    H, W, C_hsi = hsi_data.shape
    C_lidar = lidar_data.shape[2]
    
    # 对于偶数 patch_size，使用 patch_size // 2 作为半边长
    # 对于奇数 patch_size，使用 patch_size // 2 作为半边长（自动向下取整）
    margin = patch_size // 2
    
    # Padding 边界 (使用反射填充)，确保足够的边界
    hsi_padded = np.pad(hsi_data, ((margin, margin), (margin, margin), (0, 0)), mode='reflect')
    lidar_padded = np.pad(lidar_data, ((margin, margin), (margin, margin), (0, 0)), mode='reflect')
    
    # 找到所有标记像素
    labeled_positions = np.where(pixels_select > 0)
    n_samples = len(labeled_positions[0])
    
    # 预分配数组
    hsi_cubes = np.zeros((n_samples, C_hsi, patch_size, patch_size), dtype=np.float32)
    lidar_cubes = np.zeros((n_samples, C_lidar, patch_size, patch_size), dtype=np.float32)
    labels = np.zeros(n_samples, dtype=np.int64)
    
    for idx, (r, c) in enumerate(zip(labeled_positions[0], labeled_positions[1])):
        # 在 padded 图像中的位置
        r_pad, c_pad = r + margin, c + margin
        
        # 提取 patch - 确保大小精确为 patch_size x patch_size
        if patch_size % 2 == 0:  # 偶数
            hsi_patch = hsi_padded[r_pad - margin : r_pad + margin, 
                                   c_pad - margin : c_pad + margin, :]
            lidar_patch = lidar_padded[r_pad - margin : r_pad + margin,
                                       c_pad - margin : c_pad + margin, :]
        else:  # 奇数
            hsi_patch = hsi_padded[r_pad - margin : r_pad + margin + 1, 
                                   c_pad - margin : c_pad + margin + 1, :]
            lidar_patch = lidar_padded[r_pad - margin : r_pad + margin + 1,
                                       c_pad - margin : c_pad + margin + 1, :]
        
        # 转换为 (C, H, W) 格式
        hsi_cubes[idx] = hsi_patch.transpose(2, 0, 1)
        lidar_cubes[idx] = lidar_patch.transpose(2, 0, 1)
        # [修复] 标签从 0 开始索引 (真实标签 1~K 映射到 0~K-1)，防止 PyTorch CrossEntropy 越界报错
        labels[idx] = pixels_select[r, c] - 1
    
    return hsi_cubes, lidar_cubes, labels


# =============================================================================
# DataLoader 生成
# =============================================================================
def create_dataloaders(
    dataset_name: str,
    data_path: str = DEFAULT_DATA_PATH,
    patch_size: int = 11,  # [修复] 默认改为奇数 11 匹配模型架构
    batch_size: int = 64,
    train_ratio: float = 0.1,
    num_workers: int = 4,
    seed: int = 42
) -> Tuple[Data.DataLoader, Data.DataLoader, int, int]:
    """
    创建训练和测试 DataLoader
    
    Args:
        dataset_name: 数据集名称
        data_path: 数据集路径
        patch_size: patch 大小
        batch_size: 批量大小
        train_ratio: 训练集比例
        num_workers: DataLoader 工作线程数
        seed: 随机种子，用于训练/测试集划分的可复现性
    
    Returns:
        train_loader, test_loader, n_hsi_bands, n_classes
    """
    # 1. 加载数据 (种子会在 load_data 内部设置)
    # [修复] 正确接收 6 个返回值 (增加 val_pixels，避免解包 ValueError 崩溃)
    hsi_data, lidar_data, train_pixels, val_pixels, test_pixels, gt = load_data(dataset_name, data_path, seed=seed)
    
    # 2. 标准化 (使用训练集像素计算统计量，防止数据泄露)
    hsi_norm = normalize(hsi_data, norm_type=1, train_mask=train_pixels)  # Z-Score
    lidar_norm = normalize(lidar_data, norm_type=1, train_mask=train_pixels)
    
    # 3. 提取 Patch
    x_train_hsi, x_train_lidar, y_train = get_image_cubes(
        hsi_norm, lidar_norm, train_pixels, patch_size
    )
    x_test_hsi, x_test_lidar, y_test = get_image_cubes(
        hsi_norm, lidar_norm, test_pixels, patch_size
    )
    
    print(f"[Dataset] Train: {len(y_train)}, Test: {len(y_test)}")
    
    # 4. 转换为 Tensor
    train_dataset = Data.TensorDataset(
        torch.from_numpy(x_train_hsi),
        torch.from_numpy(x_train_lidar),
        torch.from_numpy(y_train)
    )
    test_dataset = Data.TensorDataset(
        torch.from_numpy(x_test_hsi),
        torch.from_numpy(x_test_lidar),
        torch.from_numpy(y_test)
    )
    
    # 5. 创建 DataLoader
    train_loader = Data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True
    )
    test_loader = Data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    n_hsi_bands = hsi_data.shape[2]
    n_classes = len(np.unique(gt)) - 1  # 排除背景0
    
    return train_loader, test_loader, n_hsi_bands, n_classes


# =============================================================================
# 简化的全图数据加载 (用于验证脚本)
# =============================================================================
def load_full_image(
    dataset_name: str,
    data_path: str = DEFAULT_DATA_PATH,
    train_mask: Optional[np.ndarray] = None,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    加载完整图像用于验证 (无数据泄露版本)
    
    Args:
        dataset_name: 数据集名称
        data_path: 数据集路径
        train_mask: 训练像素掩码，用于计算归一化统计量。若为 None 则使用默认划分。
        seed: 随机种子，用于训练/测试集划分的可复现性
    
    Returns:
        hsi_norm: (H, W, C) 标准化后的 HSI
        lidar_norm: (H, W, 1) 标准化后的 LiDAR  
        gt: (H, W) 标签
        train_pixels: (H, W) 训练掩码
        test_pixels: (H, W) 测试掩码
    """
    # [修复] 正确接收 6 个返回值 (增加 val_pixels，避免解包 ValueError 崩溃)
    hsi_data, lidar_data, train_pixels, val_pixels, test_pixels, gt = load_data(dataset_name, data_path, seed=seed)
    
    # 使用训练掩码计算归一化统计量 (防止数据泄露)
    mask_for_norm = train_mask if train_mask is not None else train_pixels
    hsi_norm = normalize(hsi_data, norm_type=1, train_mask=mask_for_norm)
    lidar_norm = normalize(lidar_data, norm_type=1, train_mask=mask_for_norm)
    
    return hsi_norm, lidar_norm, gt, train_pixels, test_pixels
