"""Prepare GRID English lip-reading dataset for word-level recognition.

Downloads and processes the GRID corpus (speaker 1) to extract word-level
lip ROI sequences. Saves preprocessed data for training.

Usage:
    python data/prepare_grid.py [--speaker 1] [--max-samples 100] [--samples-per-word 80]
"""
import argparse
import logging
import zipfile
import shutil
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import WORD_LIST, WORD_TO_IDX, PROCESSED_DIR, MAX_FRAMES
from src.preprocessing import LipExtractor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# GRID data paths
GRID_DIR = Path(__file__).parent / "grid"
# 25kHz sample rate used in GRID alignments
SAMPLE_RATE = 25000


def load_alignments(align_dir):
    """Load all alignment files and extract word-level info.

    Returns:
        dict: {utterance_id: [(start_sample, end_sample, word), ...]}
    """
    alignments = {}
    for align_file in sorted(Path(align_dir).glob("*.align")):
        utt_id = align_file.stem
        words = []
        with open(align_file, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 3:
                    start, end, word = int(parts[0]), int(parts[1]), parts[2].lower()
                    if word != "sil":
                        words.append((start, end, word))
        if words:
            alignments[utt_id] = words
    return alignments


def extract_video(archive_path, output_dir):
    """Extract video zip archive."""
    output_dir = Path(output_dir)
    with zipfile.ZipFile(archive_path, "r") as zf:
        zf.extractall(output_dir)
    # Move files from subdirectory if needed
    subdirs = [d for d in output_dir.iterdir() if d.is_dir()]
    for subdir in subdirs:
        for f in subdir.iterdir():
            f.rename(output_dir / f.name)
        subdir.rmdir()
    logger.info(f"Extracted videos to {output_dir}")
    return sorted(output_dir.glob("*.mpg"))


def prepare_grid_data(speaker="1", max_samples_per_word=80, force_reprocess=False):
    """Prepare GRID dataset for word-level lip reading.

    Steps:
    1. Find alignment and video files for the speaker
    2. For each utterance containing a target word, extract lip ROI
    3. Use alignment timestamps to segment lip sequence by word
    4. Save word-level lip ROIs as .npy files

    Args:
        speaker: speaker number (default: "1")
        max_samples_per_word: max samples to keep per word
        force_reprocess: re-extract even if lips already exist
    """
    # Determine speaker code (s1 = "bb", s2 = "bd", etc.)
    speaker_code = _get_speaker_code(speaker)

    lip_extractor = LipExtractor()

    # Paths
    align_dir = GRID_DIR / "extracted_align" / "align"
    video_dir = GRID_DIR / "s1_videos"
    lips_dir = PROCESSED_DIR / "lips"

    if force_reprocess and lips_dir.exists():
        shutil.rmtree(lips_dir)
    lips_dir.mkdir(parents=True, exist_ok=True)

    if not video_dir.exists():
        # Extract from zip
        zip_path = GRID_DIR / "s1.mpg_vcd.zip"
        if zip_path.exists():
            extract_video(zip_path, video_dir)
        else:
            logger.error(f"Video zip not found at {zip_path}")
            return

    if not align_dir.exists():
        logger.error(f"Alignments not found at {align_dir}")
        return

    # Load all alignments
    logger.info("Loading alignment files...")
    all_alignments = load_alignments(align_dir)
    logger.info(f"Loaded {len(all_alignments)} utterance alignments")

    # Find utterances containing target words
    word_utterances = defaultdict(list)  # word -> [(utt_id, start, end)]
    for utt_id, words in all_alignments.items():
        for start, end, word in words:
            word_lower = word.lower()
            if word_lower in WORD_TO_IDX:
                word_utterances[word_lower].append((utt_id, start, end))

    # Report available samples
    total_available = sum(len(v) for v in word_utterances.values())
    logger.info(f"Found {total_available} target word occurrences across {len(WORD_LIST)} words")
    for w in WORD_LIST:
        avail = len(word_utterances.get(w, []))
        take = min(avail, max_samples_per_word)
        logger.info(f"  '{w}': {avail} available, taking {take}")

    # Process each word occurrence
    video_cache = {}  # utt_id -> (video_path, fps)
    lip_data = []
    labels = []
    video_ids = []
    sample_idx = 0
    errors = 0

    for word in WORD_LIST:
        occurrences = word_utterances.get(word, [])[:max_samples_per_word]
        logger.info(f"Processing {len(occurrences)} samples for '{word}'...")

        for utt_id, word_start, word_end in tqdm(occurrences, desc=f"Word: {word}"):
            try:
                # Get video info
                vid_path = video_dir / f"{utt_id}.mpg"
                if not vid_path.exists():
                    # Try with speaker code prefix
                    vid_path = video_dir / f"{speaker_code}{utt_id}.mpg"
                    if not vid_path.exists():
                        # Try the original align name (might be different from video name)
                        # In the VCD zip, the filenames include the speaker prefix
                        # e.g., alignment file is "bbal8p.align", video is "bbal8p.mpg"
                        vid_path = video_dir / f"{utt_id}.mpg"
                        if not vid_path.exists():
                            errors += 1
                            continue

                # Get video fps
                cap = cv2.VideoCapture(str(vid_path))
                fps = cap.get(cv2.CAP_PROP_FPS)
                if fps <= 0:
                    fps = 25
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()

                # Convert sample timestamps to frame indices
                start_frame = int(word_start / SAMPLE_RATE * fps)
                end_frame = int(word_end / SAMPLE_RATE * fps)
                end_frame = min(end_frame, total_frames - 1)
                word_len_frames = end_frame - start_frame

                if word_len_frames < 3:
                    errors += 1
                    continue

                # Extract lip ROI from the word segment
                cap = cv2.VideoCapture(str(vid_path))
                lip_frames = []
                frame_idx = 0
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    if start_frame <= frame_idx <= end_frame:
                        lip, _ = lip_extractor.extract_from_frame(frame)
                        if lip is not None:
                            lip_frames.append(lip)
                    frame_idx += 1
                cap.release()

                if len(lip_frames) < 3:
                    # try fallback - extract from the whole video and then trim
                    cap = cv2.VideoCapture(str(vid_path))
                    all_lips = []
                    frame_idx = 0
                    while True:
                        ret, frame = cap.read()
                        if not ret:
                            break
                        if start_frame <= frame_idx <= end_frame:
                            lip, _ = lip_extractor.extract_from_frame(frame, fallback=True)
                            if lip is not None:
                                all_lips.append(lip)
                        frame_idx += 1
                    cap.release()
                    if len(all_lips) >= 3:
                        lip_frames = all_lips

                if len(lip_frames) < 3:
                    errors += 1
                    continue

                # Save lip sequence
                lip_seq = np.array(lip_frames, dtype=np.uint8)
                npy_path = lips_dir / f"{sample_idx:06d}.npy"
                np.save(npy_path, lip_seq)
                lip_data.append(str(npy_path))
                labels.append(WORD_TO_IDX[word])
                video_ids.append(f"{utt_id}_{word}")
                sample_idx += 1

            except Exception as e:
                errors += 1
                if errors <= 5:
                    logger.warning(f"Error processing {utt_id}/{word}: {e}")
                continue

    lip_extractor.release()

    # Save processed metadata
    labels_arr = np.array(labels)
    vids_arr = np.array(video_ids)
    np.save(PROCESSED_DIR / "labels.npy", labels_arr)
    np.save(PROCESSED_DIR / "video_ids.npy", vids_arr)
    with open(PROCESSED_DIR / "word_list.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(WORD_LIST))

    # Statistics
    logger.info(f"Processed {len(labels)} word samples ({errors} errors)")
    for i, w in enumerate(WORD_LIST):
        count = int(np.sum(labels_arr == i))
        logger.info(f"  '{w}': {count} samples")
    logger.info(f"Data saved to {PROCESSED_DIR}")
    return len(labels)


def _get_speaker_code(speaker_num):
    """Convert speaker number to GRID speaker code.

    GRID speaker naming: s1=bb, s2=bd, s3=bw, s4=by, ...
    """
    mapping = {
        "1": "bb", "2": "bd", "3": "bw", "4": "by",
        "5": "gf", "6": "gw", "7": "jb", "8": "je",
        "9": "jw", "10": "jf", "11": "km", "12": "kn",
        "13": "ks", "14": "lh", "15": "ll", "16": "ls",
        "17": "mg", "18": "ml", "19": "mm", "20": "mr",
        "21": "ms", "22": "mt", "23": "mw", "24": "na",
        "25": "nm", "26": "ra", "27": "rb", "28": "rf",
        "29": "rk", "30": "rl", "31": "rt", "32": "sb",
        "33": "ws", "34": "wa",
    }
    return mapping.get(speaker_num, "bb")


def main():
    parser = argparse.ArgumentParser(description="Prepare GRID lip-reading dataset")
    parser.add_argument("--speaker", default="1", help="Speaker number (1-34)")
    parser.add_argument("--samples-per-word", type=int, default=80,
                        help="Max samples per word (default: 80)")
    parser.add_argument("--force", action="store_true", help="Force reprocess")
    args = parser.parse_args()

    prepare_grid_data(
        speaker=args.speaker,
        max_samples_per_word=args.samples_per_word,
        force_reprocess=args.force,
    )


if __name__ == "__main__":
    main()
