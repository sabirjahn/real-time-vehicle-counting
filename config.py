"""Shared configuration for the traffic-counting app."""

import os

HERE = os.path.dirname(os.path.abspath(__file__))

DB_PATH = os.path.join(HERE, "traffic.db")
FRAME_PATH = os.path.join(HERE, "latest_frame.jpg")   # worker writes, app reads
STATUS_PATH = os.path.join(HERE, "worker_status.json")

# Prefer the model you trained; fall back to the base checkpoint.
TRAINED_WEIGHTS = os.path.join(HERE, "runs", "detect", "cars_yolo26n", "weights", "best.pt")
FALLBACK_WEIGHTS = os.path.join(HERE, "yolo26n.pt")
MODEL_PATH = TRAINED_WEIGHTS if os.path.exists(TRAINED_WEIGHTS) else FALLBACK_WEIGHTS

# Class names for the model trained with numeric labels in data.yaml.
CLASS_NAMES = {
    0: "bus",
    1: "car",
    2: "motorcycle",
    3: "shuttle",
}
CLASS_ID_LABELS = {str(k): v for k, v in CLASS_NAMES.items()}

# Classes we care about on the dashboard.
TARGET_CLASSES = list(CLASS_NAMES.values())


def display_class_name(class_name):
    """Return dashboard-friendly names for numeric labels saved by older runs."""
    name = str(class_name).lower()
    return CLASS_ID_LABELS.get(name, name)

CLASS_COLORS = {
    "bus": "#f59e0b",
    "car": "#3b82f6",
    "motorcycle": "#10b981",
    "shuttle": "#ef4444",
}

# Counting line as a fraction of frame height (0=top, 1=bottom). A vehicle is
# counted once when its centroid crosses this horizontal line.
LINE_POSITION = 0.5

CONF_THRESHOLD = 0.35
IMG_SIZE = 640
