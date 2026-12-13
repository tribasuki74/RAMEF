"""Shared configuration for the Colab experiment package."""
from pathlib import Path

# Data contract. The empirical manifest marks every row `EMPIRICAL_OBSERVED`.
DATA_ORIGIN = "EMPIRICAL_OBSERVED"
SEEDS = [42, 123, 2024, 3407, 7777]
METHODS = ["Grad-CAM", "Grad-CAM++", "Integrated Gradients", "LayerCAM", "Score-CAM"]

# Detector + XAI hyperparameters (match the locked experiment protocol).
IMAGE_SIZE = 224
BATCH_SIZE = 32
MAX_EPOCHS = 50
EARLY_STOP_PATIENCE = 8
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# XAI
CAM_LAYER = "features[-1][-1]"       # ConvNeXt-Tiny final feature stage (7x7 at 224)
IG_STEPS = 50
IG_BASELINE = "zero_normalized"

# Perturbation
PERTURB_STEPS = 11                   # fractions 0.0 .. 1.0

# Runtime
NUM_WORKERS = 4                      # data loading workers; lower on a slow/CPU-only host
USE_AMP = True                       # mixed precision on CUDA

# FEP / RAME-F
FEF_THRESHOLD = 0.4
RAME_GRID = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
             0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

# Paths — override with --data / --out on the command line.
ROOT = Path(__file__).resolve().parents[2]           # repo root (RAMEF_Revision_Package)
DATA_DIR = ROOT / "08_data" / "empirical" / "raw_dataset"
OUT_DIR = ROOT / "02_raw_data"
