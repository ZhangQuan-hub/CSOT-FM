# -*- coding: utf-8 -*-
"""Visualize HSI pseudocolor, LiDAR/DSM, SAR, and GT maps."""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import ConnectionPatch
from torch.utils.data import DataLoader, Dataset

from dataset import DEFAULT_DATA_PATH, load_data


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SAVE_DIR = os.path.join(ROOT_DIR, "visual_outputs")


# Common false-color bands used in HSI-LiDAR papers for these datasets.
# Indices are 0-based.
PSEUDOCOLOR_BANDS: Dict[str, Tuple[int, int, int]] = {
    "Houston": (59, 39, 19),
    # Trento is rendered closer to the paper-style pseudo-color by using
    # RGB = (red, NIR, green), which makes vegetation appear green.
    "Trento": (25, 41, 14),
    "MUUFL": (47, 31, 15),
    # Augsburg HSI pseudo-color is often shown using the 20th, 15th, and
    # 10th bands in the literature. Indices here are 0-based.
    "Augsburg": (19, 14, 9),
}


GT_PALETTES: Dict[str, List[Tuple[int, int, int]]] = {
    "Houston": [
        (0, 0, 0),
        (58, 78, 168),    # Health grass
        (78, 112, 193),   # Stressed grass
        (69, 115, 206),   # Synthetic grass
        (66, 152, 219),   # Trees
        (84, 192, 229),   # Soil
        (106, 196, 194),  # Water
        (131, 204, 133),  # Residential
        (181, 222, 43),   # Commercial
        (247, 240, 0),    # Road
        (241, 193, 20),   # Highway
        (245, 146, 28),   # Railway
        (247, 78, 32),    # Parking lot 1
        (252, 45, 28),    # Parking lot 2
        (209, 34, 34),    # Tennis court
        (128, 13, 13),    # Running track
    ],
    "Trento": [
        (0, 0, 0),
        (72, 96, 181),    # Apple trees
        (80, 191, 229),   # Buildings
        (154, 209, 108),  # Ground
        (255, 204, 20),   # Woods
        (255, 66, 43),    # Vineyard
        (136, 24, 20),    # Roads
    ],
    "MUUFL": [
        (0, 0, 0),
        # MUUFL label order in this project:
        # 1 Trees, 2 Mostly grass, 3 Mixed ground surface, 4 Dirt and sand,
        # 5 Road, 6 Water, 7 Building shadow, 8 Building,
        # 9 Sidewalk, 10 Yellow curb, 11 Cloth panels
        (0, 132, 0),      # Trees
        (24, 255, 0),     # Mostly grass
        (61, 234, 238),   # Mixed ground surface
        (255, 191, 0),    # Dirt and sand
        (255, 12, 61),    # Road
        (20, 20, 210),    # Water
        (100, 20, 230),   # Building shadow
        (248, 136, 170),  # Building
        (210, 118, 0),    # Sidewalk
        (251, 247, 23),   # Yellow curb
        (208, 30, 112),   # Cloth panels
    ],
    "Augsburg": [
        (0, 0, 0),
        (63, 92, 181),    # Forest
        (74, 166, 210),   # Residential area
        (112, 196, 131),  # Industrial area
        (214, 225, 74),   # Low plants
        (247, 191, 70),   # Allotment
        (240, 110, 72),   # Commercial area
        (166, 58, 72),    # Water
    ],
}


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def percentile_stretch(img: np.ndarray, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    img = img.astype(np.float32)
    out = np.zeros_like(img, dtype=np.float32)
    for c in range(img.shape[2]):
        band = img[:, :, c]
        lo, hi = np.percentile(band, [low, high])
        if hi <= lo:
            out[:, :, c] = 0.0
        else:
            out[:, :, c] = np.clip((band - lo) / (hi - lo), 0.0, 1.0)
    return out


def build_pseudocolor(hsi: np.ndarray, dataset: str) -> np.ndarray:
    bands = PSEUDOCOLOR_BANDS[dataset]
    rgb = hsi[:, :, list(bands)]
    rgb = percentile_stretch(rgb)

    if dataset == "Trento":
        # Push Trento toward the common paper rendering: dark green crops,
        # bright roads/buildings, and overall lower-key contrast.
        r = rgb[:, :, 0]
        g = rgb[:, :, 1]
        b = rgb[:, :, 2]

        pseudo = np.stack(
            [
                np.clip(0.82 * r + 0.18 * b, 0.0, 1.0),
                np.clip(1.18 * g, 0.0, 1.0),
                np.clip(0.72 * b + 0.12 * r, 0.0, 1.0),
            ],
            axis=-1,
        )
        pseudo = np.power(np.clip(pseudo, 0.0, 1.0), 1.12)
        return pseudo

    if dataset == "MUUFL":
        # Match the paper-style appearance: bright green vegetation with
        # magenta/purple man-made structures and darker shadows.
        r = rgb[:, :, 0]
        g = rgb[:, :, 1]
        b = rgb[:, :, 2]

        pseudo = np.stack(
            [
                np.clip(0.78 * r + 0.34 * b, 0.0, 1.0),
                np.clip(1.28 * r + 0.18 * g, 0.0, 1.0),
                np.clip(0.58 * g + 0.92 * b, 0.0, 1.0),
            ],
            axis=-1,
        )
        pseudo = np.power(np.clip(pseudo, 0.0, 1.0), 0.9)
        return pseudo

    return rgb


def build_sar_gray(sar: np.ndarray) -> np.ndarray:
    if sar.ndim != 3:
        raise ValueError("SAR data must be H x W x C for visualization.")

    # For Augsburg, the paper-style rendering is a grayscale SAR intensity map.
    # We stretch each channel first, then average them to form a stable intensity view.
    sar = percentile_stretch(sar.astype(np.float32))
    gray = sar.mean(axis=2)
    return np.power(np.clip(gray, 0.0, 1.0), 1.1)


def build_dsm(lidar: np.ndarray) -> np.ndarray:
    if lidar.ndim == 3 and lidar.shape[2] > 1:
        dsm = lidar.mean(axis=2)
    elif lidar.ndim == 3:
        dsm = lidar[:, :, 0]
    else:
        dsm = lidar
    dsm = dsm.astype(np.float32)
    lo, hi = np.percentile(dsm, [1.0, 99.0])
    if hi <= lo:
        return np.zeros_like(dsm, dtype=np.float32)
    return np.clip((dsm - lo) / (hi - lo), 0.0, 1.0)


def build_gt_rgb(gt: np.ndarray, dataset: str) -> np.ndarray:
    palette = np.array(GT_PALETTES[dataset], dtype=np.uint8)
    if palette.shape[0] <= int(gt.max()):
        raise ValueError(f"Palette for {dataset} has insufficient colors.")
    return palette[gt]


def get_gt_cmap(dataset: str) -> ListedColormap:
    palette = np.array(GT_PALETTES[dataset], dtype=np.float32) / 255.0
    return ListedColormap(palette)


class _ClassificationMapDataset(Dataset):
    def __init__(self, hsi, lidar, coords, patch_size):
        self.coords = coords
        self.patch_size = patch_size
        margin = patch_size // 2
        padding = ((margin, margin), (margin, margin), (0, 0))
        self.hsi = np.pad(hsi, padding, mode="reflect")
        self.lidar = np.pad(lidar, padding, mode="reflect")

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, index):
        row, col = self.coords[index]
        row_slice = slice(row, row + self.patch_size)
        col_slice = slice(col, col + self.patch_size)
        return (
            torch.from_numpy(self.hsi[row_slice, col_slice].transpose(2, 0, 1)).float(),
            torch.from_numpy(self.lidar[row_slice, col_slice].transpose(2, 0, 1)).float(),
            row,
            col,
        )


@torch.no_grad()
def generate_classification_map(
    model: torch.nn.Module,
    hsi: np.ndarray,
    lidar: np.ndarray,
    gt: np.ndarray,
    *,
    dataset_name: str,
    patch_size: int,
    save_path: str,
    device: torch.device,
) -> None:
    """Run inference at labeled positions and save a dataset-colored map."""
    model.eval()
    coords = np.argwhere(gt > 0)
    if not len(coords):
        return
    patches = _ClassificationMapDataset(hsi, lidar, coords, patch_size)
    loader = DataLoader(patches, batch_size=256, num_workers=4, pin_memory=device.type == "cuda")
    prediction_map = np.zeros_like(gt, dtype=np.int32)
    for hsi_batch, lidar_batch, rows, cols in loader:
        predictions = model(hsi_batch.to(device), lidar_batch.to(device)).argmax(1).cpu().numpy()
        prediction_map[rows.numpy(), cols.numpy()] = predictions + 1

    height, width = gt.shape
    fig, ax = plt.subplots(figsize=(width / 100, height / 100), dpi=100)
    ax.set_facecolor("black")
    ax.imshow(
        prediction_map,
        cmap=get_gt_cmap(dataset_name),
        interpolation="nearest",
        vmin=0,
        vmax=int(gt.max()),
    )
    ax.axis("off")
    fig.tight_layout(pad=0)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0, facecolor="black")
    plt.close(fig)


def _default_zoom_size(gt: np.ndarray) -> Tuple[int, int]:
    h, w = gt.shape
    if w >= h:
        return max(28, h // 8), max(56, w // 12)
    return max(40, h // 4), max(40, w // 4)


def _fixed_zoom_window(dataset: str, gt: np.ndarray) -> Tuple[int, int, int, int] | None:
    h, w = gt.shape
    presets = {
        "Houston": (0.1947, 0.0715, 140, 170),
        "Trento": (0.08, 0.77, 80, 116),
        "MUUFL": (0.40, 0.49, 36, 58),
        "Augsburg": (0.57, 0.28, 40, 48),
    }
    if dataset not in presets:
        return None

    row_ratio, col_ratio, box_h, box_w = presets[dataset]
    box_h = int(min(box_h, h))
    box_w = int(min(box_w, w))
    row = int(round(row_ratio * h))
    col = int(round(col_ratio * w))
    row = max(0, min(row, h - box_h))
    col = max(0, min(col, w - box_w))
    return row, col, box_h, box_w


def _select_zoom_window(gt: np.ndarray, box_h: int, box_w: int) -> Tuple[int, int, int, int]:
    h, w = gt.shape
    box_h = int(max(8, min(box_h, h)))
    box_w = int(max(8, min(box_w, w)))
    labels = gt.astype(np.int64)
    classes = np.unique(labels)
    classes = classes[classes > 0]
    if classes.size == 0:
        return 0, 0, box_h, box_w

    counts = []
    for cls in classes:
        mask = (labels == cls).astype(np.int32)
        sat = np.pad(mask.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)), mode="constant")
        win = (
            sat[box_h:, box_w:]
            - sat[:-box_h, box_w:]
            - sat[box_h:, :-box_w]
            + sat[:-box_h, :-box_w]
        )
        counts.append(win)

    stack = np.stack(counts, axis=0)
    density = stack.sum(axis=0).astype(np.float32)
    diversity = (stack > 0).sum(axis=0).astype(np.float32)
    normalized_density = density / float(box_h * box_w)
    score = normalized_density + diversity * 0.8
    row, col = np.unravel_index(np.argmax(score), score.shape)
    return int(row), int(col), box_h, box_w


def _resolve_zoom_window(
    gt: np.ndarray,
    dataset: str,
    zoom_size: Tuple[int, int] | None,
) -> Tuple[int, int, int, int]:
    fixed = _fixed_zoom_window(dataset, gt)
    if fixed is not None:
        return fixed
    box_h, box_w = zoom_size if zoom_size is not None else _default_zoom_size(gt)
    return _select_zoom_window(gt, box_h, box_w)


def _make_external_zoom_figure(h: int, w: int, box_h: int, box_w: int):
    if w >= h:
        fig_w, fig_h = 14.0, 4.6
        fig = plt.figure(figsize=(fig_w, fig_h), dpi=200, facecolor="white")
        left, gap, right = 0.04, 0.02, 0.03
        ratio = (h / w) * (box_w / box_h)
        main_w = min(0.74, (1.0 - left - gap - right) / (1.0 + ratio))
        zoom_w = main_w * ratio
        main_h = main_w * (fig_w / fig_h) * (h / w)
        y = (1.0 - main_h) / 2.0
        ax_main = fig.add_axes([left, y, main_w, main_h])
        ax_zoom = fig.add_axes([left + main_w + gap, y, zoom_w, main_h])
        layout = "right_full_height"
    else:
        fig_w, fig_h = 7.0, 10.0
        fig = plt.figure(figsize=(fig_w, fig_h), dpi=200, facecolor="white")
        left, bottom, gap, top = 0.10, 0.06, 0.02, 0.04
        height_scale = (fig_w / fig_h) * ((h / w) + (box_h / box_w))
        main_w = min(0.80, (1.0 - bottom - gap - top) / height_scale)
        main_h = main_w * (fig_w / fig_h) * (h / w)
        zoom_h = main_w * (fig_w / fig_h) * (box_h / box_w)
        x = (1.0 - main_w) / 2.0
        ax_zoom = fig.add_axes([x, bottom, main_w, zoom_h])
        ax_main = fig.add_axes([x, bottom + zoom_h + gap, main_w, main_h])
        layout = "bottom_full_width"
    return fig, ax_main, ax_zoom, layout


def _draw_external_zoom(ax_main, ax_zoom, row: int, col: int, box_h: int, box_w: int, layout: str):
    rect = plt.Rectangle(
        (col, row),
        box_w,
        box_h,
        fill=False,
        edgecolor="red",
        linewidth=2.2,
    )
    ax_main.add_patch(rect)

    for spine in ax_zoom.spines.values():
        spine.set_edgecolor("red")
        spine.set_linewidth(2.2)

    if layout == "right_full_height":
        xyA1 = (col + box_w, row)
        xyA2 = (col + box_w, row + box_h)
        xyB1 = (0, 1)
        xyB2 = (0, 0)
    else:
        xyA1 = (col, row + box_h)
        xyA2 = (col + box_w, row + box_h)
        xyB1 = (0, 1)
        xyB2 = (1, 1)

    con1 = ConnectionPatch(
        xyA=xyA1,
        coordsA=ax_main.transData,
        xyB=xyB1,
        coordsB=ax_zoom.transAxes,
        color="red",
        linewidth=2.0,
    )
    con2 = ConnectionPatch(
        xyA=xyA2,
        coordsA=ax_main.transData,
        xyB=xyB2,
        coordsB=ax_zoom.transAxes,
        color="red",
        linewidth=2.0,
    )
    fig = ax_main.figure
    fig.add_artist(con1)
    fig.add_artist(con2)


def save_single_image(image: np.ndarray, save_path: str, cmap=None) -> None:
    h, w = image.shape[:2]
    fig, ax = plt.subplots(figsize=(w / 100, h / 100), dpi=100)
    if image.ndim == 2:
        ax.imshow(image, cmap=cmap)
    else:
        ax.imshow(image)
    ax.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def save_gt_with_zoom(gt: np.ndarray, dataset: str, save_path: str, zoom_size: Tuple[int, int] | None = None) -> None:
    gt = gt.astype(np.int64)
    h, w = gt.shape
    cmap = get_gt_cmap(dataset)
    vmax = int(np.max(gt))
    row, col, box_h, box_w = _resolve_zoom_window(gt, dataset, zoom_size)
    fig, ax, ax_zoom, layout = _make_external_zoom_figure(h, w, box_h, box_w)
    ax.set_facecolor("black")
    ax.imshow(gt, cmap=cmap, interpolation="nearest", vmin=0, vmax=vmax)
    ax.axis("off")

    ax_zoom.set_facecolor("black")
    ax_zoom.imshow(gt, cmap=cmap, interpolation="nearest", vmin=0, vmax=vmax)
    ax_zoom.set_xlim(col, col + box_w)
    ax_zoom.set_ylim(row + box_h, row)
    ax_zoom.set_xticks([])
    ax_zoom.set_yticks([])
    _draw_external_zoom(ax, ax_zoom, row, col, box_h, box_w, layout)

    plt.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)


def save_triptych(pseudo: np.ndarray, dsm: np.ndarray, gt_rgb: np.ndarray, save_path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(pseudo)
    axes[0].set_title("HSI Pseudocolor", fontsize=11)
    axes[1].imshow(dsm, cmap="gray")
    axes[1].set_title("LiDAR DSM", fontsize=11)
    axes[2].imshow(gt_rgb)
    axes[2].set_title("Ground Truth", fontsize=11)
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def save_quadtych(
    pseudo: np.ndarray,
    dsm: np.ndarray,
    sar_gray: np.ndarray,
    gt_rgb: np.ndarray,
    save_path: str,
) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(pseudo)
    axes[0].set_title("HSI Pseudocolor", fontsize=11)
    axes[1].imshow(dsm, cmap="gray")
    axes[1].set_title("LiDAR DSM", fontsize=11)
    axes[2].imshow(sar_gray, cmap="gray")
    axes[2].set_title("SAR", fontsize=11)
    axes[3].imshow(gt_rgb)
    axes[3].set_title("Ground Truth", fontsize=11)
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def load_augbsurg_data(data_path: str):
    base = os.path.join(data_path, "Augsburg")
    hsi = sio.loadmat(os.path.join(base, "HSI_data.mat"))["HSI_data"].astype(np.float32)
    lidar = sio.loadmat(os.path.join(base, "LiDAR_data.mat"))["LiDAR_data"].astype(np.float32)
    sar = sio.loadmat(os.path.join(base, "SAR_data.mat"))["SAR_data"].astype(np.float32)
    gt = sio.loadmat(os.path.join(base, "All_Label.mat"))["All_Label"].astype(np.int64)
    return hsi, lidar, sar, gt


def plot_dataset(dataset: str, data_path: str, save_dir: str) -> None:
    dataset_dir = os.path.join(save_dir, dataset)
    ensure_dir(dataset_dir)

    if dataset == "Augsburg":
        hsi, lidar, sar, gt = load_augbsurg_data(data_path)
    else:
        hsi, lidar, _, _, _, gt = load_data(dataset, data_path=data_path, seed=42)
        sar = None

    pseudo = build_pseudocolor(hsi, dataset)
    dsm = build_dsm(lidar)
    gt_rgb = build_gt_rgb(gt.astype(np.int64), dataset)

    save_single_image(pseudo, os.path.join(dataset_dir, f"{dataset.lower()}_hsi_pseudocolor.png"))
    save_single_image(dsm, os.path.join(dataset_dir, f"{dataset.lower()}_lidar_dsm.png"), cmap="gray")
    save_gt_with_zoom(gt.astype(np.int64), dataset, os.path.join(dataset_dir, f"{dataset.lower()}_gt.png"))

    if sar is not None:
        sar_gray = build_sar_gray(sar)
        save_single_image(sar_gray, os.path.join(dataset_dir, f"{dataset.lower()}_sar.png"), cmap="gray")
        save_quadtych(
            pseudo,
            dsm,
            sar_gray,
            gt_rgb,
            os.path.join(dataset_dir, f"{dataset.lower()}_overview.png"),
        )
    else:
        save_triptych(pseudo, dsm, gt_rgb, os.path.join(dataset_dir, f"{dataset.lower()}_overview.png"))

    print(f"[Saved] {dataset}: {dataset_dir}")
    print(f"  Pseudocolor bands (0-based): {PSEUDOCOLOR_BANDS[dataset]}")


def main():
    parser = argparse.ArgumentParser(description="Visualize HSI pseudocolor, LiDAR/DSM, SAR, and GT maps.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="all",
        choices=["Houston", "Trento", "MUUFL", "Augsburg", "all"],
        help="Dataset to visualize.",
    )
    parser.add_argument("--data_path", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--save_dir", type=str, default=DEFAULT_SAVE_DIR)
    args = parser.parse_args()

    ensure_dir(args.save_dir)
    datasets: Sequence[str]
    if args.dataset == "all":
        datasets = ["Houston", "Trento", "MUUFL", "Augsburg"]
    else:
        datasets = [args.dataset]

    for dataset in datasets:
        plot_dataset(dataset, args.data_path, args.save_dir)


if __name__ == "__main__":
    main()
