"""PyTorch Dataset for Chinese lip-reading."""
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
from pathlib import Path
import random
import cv2
import logging

from config import (
    WORD_LIST, WORD_TO_IDX, MAX_FRAMES, LIP_HEIGHT, LIP_WIDTH,
    RAW_DIR, PROCESSED_DIR, AUGMENT_PROB, BRIGHTNESS_RANGE, CONTRAST_RANGE,
    TIME_MASK_PROB, TIME_MASK_MAX,
    BATCH_SIZE, NUM_WORKERS, RANDOM_SEED, TRAIN_SPLIT, VAL_SPLIT
)

logger = logging.getLogger(__name__)


def normalize_lip(lip_seq):
    """Normalize lip sequence to [0, 1] float."""
    return lip_seq.astype(np.float32) / 255.0


def pad_lip_sequence(lip_seq, max_len=MAX_FRAMES):
    """Pad or truncate lip sequence to fixed length."""
    t, h, w = lip_seq.shape
    if t >= max_len:
        # Uniformly sample max_len frames
        indices = np.linspace(0, t - 1, max_len, dtype=int)
        return lip_seq[indices]
    else:
        # Pad with edge frames
        pad_len = max_len - t
        pad_frames = np.repeat(lip_seq[[-1]], pad_len, axis=0)
        return np.concatenate([lip_seq, pad_frames], axis=0)


def augment_lip(lip_seq, aug_strength=1.0):
    """Apply data augmentation to lip sequence.

    Args:
        lip_seq: (T, H, W) uint8 array
        aug_strength: multiplier for augmentation intensity (0.0-1.0)

    Returns:
        augmented (T, H, W) uint8 array
    """
    aug = lip_seq.copy()
    t = aug.shape[0]

    # Horizontal flip
    if random.random() < AUGMENT_PROB * aug_strength:
        aug = np.flip(aug, axis=2)

    # Brightness adjustment
    if random.random() < AUGMENT_PROB * aug_strength:
        delta = random.uniform(-BRIGHTNESS_RANGE, BRIGHTNESS_RANGE) * 255
        aug = np.clip(aug.astype(np.float32) + delta, 0, 255).astype(np.uint8)

    # Contrast adjustment
    if random.random() < AUGMENT_PROB * aug_strength:
        factor = 1 + random.uniform(-CONTRAST_RANGE, CONTRAST_RANGE)
        mean = aug.mean()
        aug = np.clip(mean + (aug.astype(np.float32) - mean) * factor, 0, 255).astype(np.uint8)

    # Gaussian noise
    if random.random() < 0.3 * aug_strength:
        noise = np.random.normal(0, 5, aug.shape).astype(np.float32)
        aug = np.clip(aug.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # Gamma correction (mild)
    if random.random() < 0.2 * aug_strength:
        gamma = random.uniform(0.7, 1.4)
        inv_gamma = 1.0 / gamma
        table = np.array([(i / 255.0) ** inv_gamma * 255 for i in range(256)]).astype(np.uint8)
        aug = table[aug.astype(np.uint8)]

    # Random gaussian blur on some frames
    if random.random() < 0.15 * aug_strength:
        try:
            ksize = random.choice([3, 5])
            for i in range(aug.shape[0]):
                if random.random() < 0.3:
                    aug[i] = cv2.GaussianBlur(aug[i], (ksize, ksize), 0)
        except Exception:
            pass

    # Time masking: randomly mask out contiguous frames
    if random.random() < TIME_MASK_PROB * aug_strength:
        mask_len = random.randint(1, min(TIME_MASK_MAX, t // 3))
        mask_start = random.randint(0, t - mask_len)
        try:
            aug[mask_start:mask_start + mask_len] = 0
        except Exception:
            pass

    # Random slight translation via padding
    if random.random() < 0.2 * aug_strength:
        try:
            h, w = aug.shape[1:]
            shift_x = random.randint(-4, 4)
            shift_y = random.randint(-2, 2)
            if shift_x != 0 or shift_y != 0:
                M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
                for i in range(aug.shape[0]):
                    aug[i] = cv2.warpAffine(aug[i], M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        except Exception:
            pass

    return aug


class LipReadingDataset(Dataset):
    """Dataset for word-level Chinese lip-reading.

    Expects processed data in PROCESSED_DIR with structure:
        processed/
            lips/     # numpy files of lip sequences
            labels.npy  # label indices
            word_list.txt  # word list
    """

    def __init__(self, processed_dir=None, augment=False, max_frames=MAX_FRAMES):
        self.processed_dir = Path(processed_dir or PROCESSED_DIR)
        self.augment = augment
        self.aug_strength = 1.0
        self.max_frames = max_frames
        self._load_data()

    def _load_data(self):
        self.lip_data = []
        self.labels = []
        self.video_ids = []

        lips_dir = self.processed_dir / "lips"
        label_file = self.processed_dir / "labels.npy"
        vid_file = self.processed_dir / "video_ids.npy"

        if not lips_dir.exists() or not label_file.exists():
            raise FileNotFoundError(
                f"Processed data not found in {self.processed_dir}. "
                "Run data preparation first."
            )

        # Load labels
        all_labels = np.load(label_file)
        all_vids = np.load(vid_file) if vid_file.exists() else np.arange(len(all_labels))

        # Load each lip sequence (lazy loading would be better for large datasets)
        npy_files = sorted(lips_dir.glob("*.npy"))
        if not npy_files:
            raise FileNotFoundError(f"No .npy files found in {lips_dir}")

        for i, npy_path in enumerate(npy_files):
            self.lip_data.append(str(npy_path))
            self.labels.append(all_labels[i] if i < len(all_labels) else 0)
            self.video_ids.append(str(all_vids[i]) if i < len(all_vids) else str(i))

        self.labels = np.array(self.labels)
        logger.info(f"Loaded {len(self)} samples, {len(np.unique(self.labels))} classes")

    def __len__(self):
        return len(self.lip_data)

    def __getitem__(self, idx):
        lip_seq = np.load(self.lip_data[idx])
        label = self.labels[idx]

        # Ensure correct shape (T, H, W)
        if lip_seq.ndim == 2:
            lip_seq = lip_seq[np.newaxis, ...]

        # Pad/truncate
        lip_seq = pad_lip_sequence(lip_seq, self.max_frames)
        h, w = lip_seq.shape[1:]

        # Augment
        if self.augment:
            lip_seq = augment_lip(lip_seq, self.aug_strength)

        # Normalize and add channel dim: (T, H, W) -> (C, T, H, W)
        lip_seq = normalize_lip(lip_seq)
        lip_tensor = torch.from_numpy(lip_seq).unsqueeze(0)  # (1, T, H, W)

        # Resize if needed
        if h != LIP_HEIGHT or w != LIP_WIDTH:
            lip_tensor = torch.nn.functional.interpolate(
                lip_tensor.unsqueeze(0), size=(LIP_HEIGHT, LIP_WIDTH),
                mode="bilinear", align_corners=False
            ).squeeze(0)

        label_tensor = torch.tensor(label, dtype=torch.long)
        return lip_tensor, label_tensor


class VideoFileDataset(Dataset):
    """Dataset that processes video files on-the-fly."""

    def __init__(self, video_dir, lip_extractor, max_frames=MAX_FRAMES):
        """
        Args:
            video_dir: directory with subdirectories per class
            lip_extractor: LipExtractor instance
        """
        self.video_dir = Path(video_dir)
        self.lip_extractor = lip_extractor
        self.max_frames = max_frames
        self.classes = sorted([d.name for d in self.video_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.samples = []

        for cls in self.classes:
            cls_dir = self.video_dir / cls
            for vid in sorted(cls_dir.glob("*.*")):
                if vid.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
                    self.samples.append((str(vid), self.class_to_idx[cls]))

        logger.info(f"Found {len(self.samples)} videos in {len(self.classes)} classes")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        vid_path, label = self.samples[idx]
        lip_seq, _ = self.lip_extractor.extract_from_video(vid_path, self.max_frames)

        if lip_seq is None or len(lip_seq) < 3:
            # Return a zero tensor if extraction fails
            lip_tensor = torch.zeros((1, self.max_frames, LIP_HEIGHT, LIP_WIDTH))
            return lip_tensor, torch.tensor(label, dtype=torch.long)

        lip_seq = pad_lip_sequence(lip_seq, self.max_frames)
        lip_seq = normalize_lip(lip_seq)
        lip_tensor = torch.from_numpy(lip_seq).unsqueeze(0)
        label_tensor = torch.tensor(label, dtype=torch.long)

        # Resize
        _, _, h, w = lip_tensor.shape
        if h != LIP_HEIGHT or w != LIP_WIDTH:
            lip_tensor = torch.nn.functional.interpolate(
                lip_tensor.unsqueeze(0), size=(LIP_HEIGHT, LIP_WIDTH),
                mode="bilinear", align_corners=False
            ).squeeze(0)

        return lip_tensor, label_tensor


def create_dataloaders(dataset, batch_size=BATCH_SIZE, val_split=VAL_SPLIT, test_split=0.1):
    """Split dataset into train/val/test and create DataLoaders."""
    total = len(dataset)
    val_count = int(total * val_split)
    test_count = int(total * test_split)
    train_count = total - val_count - test_count

    train_ds, val_ds, test_ds = random_split(
        dataset, [train_count, val_count, test_count],
        generator=torch.Generator().manual_seed(RANDOM_SEED)
    )

    # Enable augmentation for training
    if hasattr(dataset, 'augment'):
        train_ds.dataset.augment = True

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )

    return train_loader, val_loader, test_loader
