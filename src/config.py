"""Canonical project paths, constants, and reproducibility utilities."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "Sarcasm_Headlines_Dataset_v2.json"
SPLITS_DIR = DATA_DIR / "splits"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"
DOCS_DIR = PROJECT_ROOT / "docs"
PRESENTATION_PATH = PROJECT_ROOT / "presentation" / "sunum.pptx"

SEED = 42
MAX_SEQ_LEN = 64
ROBERTA_MODEL_NAME = "roberta-base"
ROBERTA_BASE_CACHE_DIR = CHECKPOINTS_DIR / "roberta_base_cache"

DATASET_MIRRORS = [
    "https://raw.githubusercontent.com/divye-joshi/sarcasm-prediction-with-BERT/main/Sarcasm_Headlines_Dataset_v2.json",
    "https://raw.githubusercontent.com/divye-joshi/sarcasm-prediction-with-BERT/master/Sarcasm_Headlines_Dataset_v2.json",
    "https://raw.githubusercontent.com/MBSA-INFINITY/Sarcasm-Detection-LSTM-GloVe-CNN/main/Sarcasm_Headlines_Dataset_v2.json",
    "https://raw.githubusercontent.com/MBSA-INFINITY/Sarcasm-Detection-LSTM-GloVe-CNN/master/Sarcasm_Headlines_Dataset_v2.json",
    "https://raw.githubusercontent.com/rishabhmisra/News-Headlines-Dataset-For-Sarcasm-Detection/master/Sarcasm_Headlines_Dataset_v2.json",
]


def ensure_dirs() -> None:
    """Create standard output directories if they do not exist."""
    for directory in (
        RAW_DATA_PATH.parent,
        SPLITS_DIR,
        CHECKPOINTS_DIR,
        METRICS_DIR,
        FIGURES_DIR,
        DOCS_DIR,
        PRESENTATION_PATH.parent,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return CUDA device when available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
