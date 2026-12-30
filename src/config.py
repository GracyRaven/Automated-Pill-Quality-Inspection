"""
Shared configuration for the Pill Quality Control project.
Edit DATA_DIR to point at wherever you extracted the MVTec 'pill' dataset
(the folder that directly contains train/, test/, ground_truth/).
"""
"""
Shared configuration for the Pill Quality Control project.
"""

import os

# Root dataset directory
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pill_data")

# Dataset folders
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")

# Optional (keep only if you still use the masks)
GT_DIR = os.path.join(DATA_DIR, "ground_truth")

# Folder names (must match your dataset exactly)
CLASSES = [
    "good",
    "color",
    "combined",
    "contamination",
    "crack",
    "faulty_imprint",
    "pill_type",
    "scratch",
]

# Image settings
IMG_SIZE = 256
RANDOM_STATE = 42

# Project directories
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODELS_DIR = os.path.join(PROJECT_DIR, "models")
OUTPUTS_DIR = os.path.join(PROJECT_DIR, "outputs")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)