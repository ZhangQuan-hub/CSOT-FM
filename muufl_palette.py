"""Canonical MUUFL class names and colors used by the project visualizations."""

# Label 0 is the unlabeled background.  Labels 1--11 follow the order in the
# MUUFL ground-truth file and in ``dataset.py``.  The colors match the
# dataset-specific palette used by the zoomed classification maps.
MUUFL_COLORS = [
    (0, 0, 0),          # 0: background
    (0, 132, 0),        # 1: Trees
    (24, 255, 0),       # 2: Mostly grass
    (61, 234, 238),     # 3: Mix Ground
    (255, 191, 0),      # 4: Sand
    (255, 12, 61),      # 5: Road
    (20, 20, 210),      # 6: Water
    (100, 20, 230),     # 7: Building shadow
    (248, 136, 170),    # 8: Buildings
    (210, 118, 0),      # 9: Sidewalk
    (251, 247, 23),     # 10: Curb
    (208, 30, 112),     # 11: Cloth panels
]

MUUFL_CLASS_NAMES = [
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
]

if len(MUUFL_COLORS) != len(MUUFL_CLASS_NAMES) + 1:
    raise RuntimeError("MUUFL class names and colors must have a one-label offset.")
