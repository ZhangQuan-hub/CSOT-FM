"""Generate standalone class legends for the four benchmark datasets.

The class order and RGB values match the ground-truth and classification
maps produced by ``visual.py``.

Examples
--------
python generate_dataset_legends.py --dataset all
python generate_dataset_legends.py --dataset Augsburg --output Augsburg_legend.png
python generate_dataset_legends.py --dataset Houston --dpi 600
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextPath

RGB = Tuple[int, int, int]
SCRIPT_DIR = Path(__file__).resolve().parent
MAX_ITEMS_PER_ROW = 6


# Label 0 is the unlabeled background. Labels 1..N follow the ground-truth
# label order used by dataset.py and visual.py.
DATASET_CLASS_NAMES: Dict[str, List[str]] = {
    "Houston": [
        "Healthy grass",
        "Stressed grass",
        "Synthetic grass",
        "Trees",
        "Soil",
        "Water",
        "Residential",
        "Commercial",
        "Road",
        "Highway",
        "Railway",
        "Parking lot 1",
        "Parking lot 2",
        "Tennis court",
        "Running track",
    ],
    "Trento": [
        "Apple trees",
        "Buildings",
        "Ground",
        "Woods",
        "Vineyard",
        "Roads",
    ],
    "MUUFL": [
        "Trees",
        "Mostly grass",
        "Mix Ground",
        "Sand",
        "Road",
        "Water",
        "Building shadow",
        "Buildings",
        "Sidewalk",
        "Curb",
        "Cloth panels",
    ],
    "Augsburg": [
        "Forest",
        "Residential area",
        "Industrial area",
        "Low plants",
        "Allotment",
        "Commercial area",
        "Water",
    ],
}


DATASET_COLORS: Dict[str, List[RGB]] = {
    "Houston": [
        (0, 0, 0),
        (58, 78, 168),
        (78, 112, 193),
        (69, 115, 206),
        (66, 152, 219),
        (84, 192, 229),
        (106, 196, 194),
        (131, 204, 133),
        (181, 222, 43),
        (247, 240, 0),
        (241, 193, 20),
        (245, 146, 28),
        (247, 78, 32),
        (252, 45, 28),
        (209, 34, 34),
        (128, 13, 13),
    ],
    "Trento": [
        (0, 0, 0),
        (72, 96, 181),
        (80, 191, 229),
        (154, 209, 108),
        (255, 204, 20),
        (255, 66, 43),
        (136, 24, 20),
    ],
    "MUUFL": [
        (0, 0, 0),
        (0, 132, 0),
        (24, 255, 0),
        (61, 234, 238),
        (255, 191, 0),
        (255, 12, 61),
        (20, 20, 210),
        (100, 20, 230),
        (248, 136, 170),
        (210, 118, 0),
        (251, 247, 23),
        (208, 30, 112),
    ],
    "Augsburg": [
        (0, 0, 0),
        (63, 92, 181),
        (74, 166, 210),
        (112, 196, 131),
        (214, 225, 74),
        (247, 191, 70),
        (240, 110, 72),
        (166, 58, 72),
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate class-color legends for benchmark datasets."
    )
    parser.add_argument(
        "--dataset",
        choices=[*DATASET_CLASS_NAMES, "all"],
        default="all",
        help="Dataset to draw (default: all).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SCRIPT_DIR / "class_legends",
        help="Directory used for default output names.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Custom output path; valid only when one dataset is selected.",
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--font-size", type=float, default=14)
    return parser.parse_args()


def _build_rows(num_items: int, dataset: str) -> List[range]:
    """Keep label order and place no more than six classes in each row."""
    # Augsburg is intentionally arranged as 5+2 for a more balanced legend.
    row_sizes = (5, 2) if dataset == "Augsburg" else None
    if row_sizes is not None:
        if sum(row_sizes) != num_items:
            raise RuntimeError(f"{dataset}: custom row layout does not match class count.")
        rows: List[range] = []
        start = 0
        for size in row_sizes:
            rows.append(range(start, start + size))
            start += size
        return rows

    return [
        range(start, min(start + MAX_ITEMS_PER_ROW, num_items))
        for start in range(0, num_items, MAX_ITEMS_PER_ROW)
    ]


def generate_dataset_legend(
    dataset: str,
    output_path: Path,
    dpi: int = 300,
    font_size: float = 14,
) -> None:
    """Save a compact legend with at most six classes in each row."""
    class_names = DATASET_CLASS_NAMES[dataset]
    colors = DATASET_COLORS[dataset]
    if len(colors) != len(class_names) + 1:
        raise RuntimeError(f"{dataset}: class names and colors are misaligned.")

    minimum_figure_width = 13.2
    horizontal_margin = 0.6
    vertical_margin = 0.22
    row_spacing = 0.28
    swatch_width = 0.24
    swatch_height = 0.20
    text_gap = 0.15
    item_gap = 0.38
    font = FontProperties(family="DejaVu Serif", size=font_size)

    def text_width_inch(text: str) -> float:
        return TextPath((0, 0), text, prop=font).get_extents().width / 72.0

    item_widths = [
        swatch_width + text_gap + text_width_inch(name) for name in class_names
    ]
    rows = _build_rows(len(class_names), dataset)
    row_widths = [
        sum(item_widths[index] for index in indices) + item_gap * (len(indices) - 1)
        for indices in rows
    ]
    figure_height = 2 * vertical_margin + row_spacing * (len(rows) - 1)
    # Allow the common canvas width to grow for wider rows.
    figure_width = max(minimum_figure_width, max(row_widths) + horizontal_margin)

    figure = plt.figure(
        figsize=(figure_width, figure_height), dpi=dpi, facecolor="white"
    )
    axis = figure.add_axes((0, 0, 1, 1))
    axis.set_xlim(0, figure_width)
    axis.set_ylim(0, figure_height)
    axis.axis("off")

    def draw_row(indices: range, y: float) -> None:
        total_width = (
            sum(item_widths[index] for index in indices)
            + item_gap * (len(indices) - 1)
        )
        x = (figure_width - total_width) / 2.0
        for index in indices:
            axis.add_patch(
                Rectangle(
                    (x, y - swatch_height / 2.0),
                    swatch_width,
                    swatch_height,
                    facecolor=tuple(channel / 255.0 for channel in colors[index + 1]),
                    edgecolor="none",
                )
            )
            axis.text(
                x + swatch_width + text_gap,
                y,
                class_names[index],
                va="center",
                ha="left",
                fontproperties=font,
                color="black",
            )
            x += item_widths[index] + item_gap

    for row_index, indices in enumerate(rows):
        y = vertical_margin + row_spacing * (len(rows) - row_index - 1)
        draw_row(indices, y=y)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, facecolor="white")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if args.dpi <= 0:
        raise ValueError("--dpi must be positive.")
    if args.font_size <= 0:
        raise ValueError("--font-size must be positive.")
    if args.dataset == "all" and args.output is not None:
        raise ValueError("--output can only be used with a single dataset.")

    datasets = DATASET_CLASS_NAMES if args.dataset == "all" else [args.dataset]
    for dataset in datasets:
        output_path = (
            args.output
            if args.output is not None
            else args.output_dir / f"{dataset}_class_legend.png"
        )
        generate_dataset_legend(dataset, output_path, args.dpi, args.font_size)
        print(f"Saved {dataset} class legend: {output_path.resolve()}")


if __name__ == "__main__":
    main()
