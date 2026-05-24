"""Configuration for Chinese lip-reading recognition system."""
import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"
LOG_DIR = BASE_DIR / "logs"

for d in [RAW_DIR, PROCESSED_DIR, MODELS_DIR, CHECKPOINTS_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Dataset
WORD_LIST = [
    "bin", "lay", "place", "set",
    "blue", "green", "red", "white",
    "again", "now", "please", "soon",
    "one", "two", "three", "four",
]
NUM_CLASSES = len(WORD_LIST)
WORD_TO_IDX = {w: i for i, w in enumerate(WORD_LIST)}

# Preprocessing
LIP_HEIGHT = 64
LIP_WIDTH = 128
MAX_FRAMES = 24
MIN_FRAMES = 5
TARGET_FPS = 25

# Model
HIDDEN_SIZE = 128
NUM_LSTM_LAYERS = 2
DROPOUT = 0.5
CNN_CHANNELS = [16, 32, 64, 96]

# Training
BATCH_SIZE = 32
EPOCHS = 200
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.1
RANDOM_SEED = 42
NUM_WORKERS = 2

# Augmentation (stronger for generalization)
AUGMENT_PROB = 0.6
BRIGHTNESS_RANGE = 0.2
CONTRAST_RANGE = 0.2
AUGMENT_EPOCHS = 10
TIME_MASK_PROB = 0.2
TIME_MASK_MAX = 4

# Inference
DEVICE = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES", "") or True else "cpu"
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# App
APP_TITLE = "英语唇语识别系统"
APP_DESCRIPTION = "上传视频或使用摄像头录制，通过唇部动作识别 spoken 单词"
MAX_UPLOAD_SIZE_MB = 50
