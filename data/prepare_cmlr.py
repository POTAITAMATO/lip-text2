"""Preparation script for CMLR (Chinese Mandarin Lip Reading) dataset.

Downloads a subset of the CMLR dataset and processes it for word-level
lip-reading recognition. Selects clips containing target words.

Usage:
    python data/prepare_cmlr.py [--download] [--words 今天 明天 ...]
"""
import argparse
import json
import logging
import shutil
import urllib.request
import zipfile
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import WORD_LIST, RAW_DIR, PROCESSED_DIR, MAX_FRAMES, WORD_TO_IDX
from src.preprocessing import LipExtractor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# CMLR dataset information
CMLR_URLS = {
    "metadata": "https://raw.githubusercontent.com/Fengdalu/CMLR/master/data/news_info.json",
    "part1": None,  # Baidu Netdisk links, manual download required
    "part2": None,
}

# Sample video generator (for testing without CMLR)
def create_sample_video(word, output_path, num_frames=30):
    """Create a simple synthetic video with a face-like oval for testing."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_path), fourcc, 25.0, (256, 256))

    for i in range(num_frames):
        frame = np.ones((256, 256, 3), dtype=np.uint8) * 200

        # Draw an oval "face"
        cx, cy = 128, 128
        axes = (60, 80)
        angle = np.sin(i * 0.1) * 5
        cv2.ellipse(frame, (cx, cy), axes, 0, 0, 360, (180, 150, 130), -1)

        # Draw "lips" (moving rectangle simulating speech)
        lip_h = 12 + int(8 * abs(np.sin(i * 0.3)))
        lip_y = cy + 20
        lip_x1, lip_x2 = cx - 20, cx + 20
        cv2.rectangle(frame, (lip_x1, lip_y), (lip_x2, lip_y + lip_h), (80, 60, 100), -1)
        cv2.rectangle(frame, (lip_x1, lip_y + lip_h + 2), (lip_x2, lip_y + lip_h * 2 + 2), (80, 60, 100), -1)

        # Add text
        cv2.putText(frame, word, (cx - 20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

        # Add some noise
        noise = np.random.randint(0, 10, frame.shape, dtype=np.uint8)
        frame = cv2.add(frame, noise)

        out.write(frame)
    out.release()


def generate_sample_data(num_samples_per_word=30):
    """Generate synthetic sample data for testing the pipeline.

    Creates videos with mouth movements and processes them through the
    lip extraction pipeline.
    """
    logger.info("Generating sample data...")
    extractor = LipExtractor()

    lip_data = []
    labels = []
    video_ids = []

    sample_idx = 0
    for word in WORD_LIST:
        logger.info(f"Generating samples for '{word}'...")
        for i in range(num_samples_per_word):
            vid_path = RAW_DIR / "sample" / word / f"{i:03d}.mp4"
            create_sample_video(word, vid_path)

            # Extract lip ROI
            lip_seq, _ = extractor.extract_from_video(vid_path, max_frames=MAX_FRAMES)
            if lip_seq is not None and len(lip_seq) >= 3:
                npy_path = PROCESSED_DIR / "lips" / f"{sample_idx:06d}.npy"
                npy_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(npy_path, lip_seq)
                lip_data.append(str(npy_path))
                labels.append(WORD_TO_IDX[word])
                video_ids.append(f"{word}_{i:03d}")

            sample_idx += 1

    extractor.release()

    # Save metadata
    np.save(PROCESSED_DIR / "labels.npy", np.array(labels))
    np.save(PROCESSED_DIR / "video_ids.npy", np.array(video_ids))

    with open(PROCESSED_DIR / "word_list.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(WORD_LIST))

    logger.info(f"Generated {len(labels)} samples for {len(WORD_LIST)} words")
    logger.info(f"Data saved to {PROCESSED_DIR}")


def prepare_cmlr_subset(cmlr_path, target_words=None, max_samples_per_word=50):
    """Prepare CMLR dataset subset for word-level recognition.

    Args:
        cmlr_path: path to CMLR dataset root
        target_words: list of target words (default: WORD_LIST)
        max_samples_per_word: max samples per word
    """
    cmlr_path = Path(cmlr_path)
    if not cmlr_path.exists():
        logger.error(f"CMLR dataset not found at {cmlr_path}")
        logger.info("Use --generate-sample to create test data instead")
        return

    target_words = target_words or WORD_LIST
    extractor = LipExtractor()

    # CMLR structure: cmlr_path/videos/{clip_id}.mp4
    #              and cmlr_path/alignment.txt with format: clip_id sentence
    video_dir = cmlr_path / "videos"
    align_file = cmlr_path / "alignment.txt"

    if not video_dir.exists():
        logger.error(f"Videos directory not found at {video_dir}")
        return

    # Load alignments
    word_to_videos = defaultdict(list)
    if align_file.exists():
        with open(align_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(maxsplit=1)
                if len(parts) == 2:
                    clip_id, sentence = parts
                    for word in target_words:
                        if word in sentence:
                            word_to_videos[word].append(clip_id)
    else:
        # Use all video files if no alignment
        for vid_path in sorted(video_dir.glob("*.mp4")):
            # Assign to first word as fallback
            word_to_videos[target_words[0]].append(vid_path.stem)

    # Process videos
    lip_data = []
    labels = []
    video_ids = []
    sample_idx = 0

    for word in target_words:
        clips = word_to_videos.get(word, [])[:max_samples_per_word]
        logger.info(f"Processing {len(clips)} clips for '{word}'")

        for clip_id in tqdm(clips, desc=f"Word: {word}"):
            vid_path = video_dir / f"{clip_id}.mp4"
            if not vid_path.exists():
                continue

            lip_seq, _ = extractor.extract_from_video(vid_path, max_frames=MAX_FRAMES)
            if lip_seq is not None and len(lip_seq) >= 3:
                npy_path = PROCESSED_DIR / "lips" / f"{sample_idx:06d}.npy"
                npy_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(npy_path, lip_seq)
                lip_data.append(str(npy_path))
                labels.append(WORD_TO_IDX[word])
                video_ids.append(clip_id)
                sample_idx += 1

    extractor.release()

    # Save metadata
    labels_arr = np.array(labels)
    vids_arr = np.array(video_ids)
    np.save(PROCESSED_DIR / "labels.npy", labels_arr)
    np.save(PROCESSED_DIR / "video_ids.npy", vids_arr)

    with open(PROCESSED_DIR / "word_list.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(target_words))

    # Print statistics
    for i, word in enumerate(target_words):
        count = np.sum(labels_arr == i)
        logger.info(f"  '{word}': {count} samples")

    logger.info(f"Total: {len(labels)} samples, {len(target_words)} classes")
    logger.info(f"Data saved to {PROCESSED_DIR}")


def main():
    parser = argparse.ArgumentParser(description="Prepare Chinese lip-reading dataset")
    parser.add_argument("--cmlr-path", help="Path to CMLR dataset")
    parser.add_argument("--generate-sample", action="store_true",
                        help="Generate sample data for testing")
    parser.add_argument("--samples-per-word", type=int, default=30,
                        help="Number of samples per word (default: 30)")

    args = parser.parse_args()

    if args.generate_sample:
        generate_sample_data(num_samples_per_word=args.samples_per_word)
    elif args.cmlr_path:
        prepare_cmlr_subset(args.cmlr_path, max_samples_per_word=args.samples_per_word)
    else:
        logger.info("No dataset specified. Use --generate-sample for test data")
        logger.info("or --cmlr-path for CMLR dataset.")
        logger.info("Example: python data/prepare_cmlr.py --generate-sample --samples-per-word 30")


if __name__ == "__main__":
    main()
