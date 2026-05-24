"""Inference utilities for Chinese lip-reading."""
import torch
import numpy as np
import cv2
from pathlib import Path
import logging

from config import MODELS_DIR, DEVICE, WORD_LIST, LIP_HEIGHT, LIP_WIDTH, MAX_FRAMES
from src.model import LipReadingModel
from src.preprocessing import LipExtractor
from src.dataset import pad_lip_sequence, normalize_lip

logger = logging.getLogger(__name__)


class LipReader:
    """High-level lip-reading inference engine."""

    def __init__(self, model_path=None, device=None):
        self.device = device or torch.device(DEVICE)
        self.lip_extractor = LipExtractor(target_size=(LIP_WIDTH, LIP_HEIGHT))
        self.model = self._load_model(model_path)
        self.word_list = WORD_LIST

    def _load_model(self, model_path=None):
        """Load trained model from checkpoint."""
        if model_path is None:
            model_path = MODELS_DIR / "lip_reading_model.pth"
        model_path = Path(model_path)

        if not model_path.exists():
            logger.warning(f"Model not found at {model_path}, using untrained model")
            model = LipReadingModel()
            model.eval()
            return model.to(self.device)

        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        model = LipReadingModel(num_classes=len(checkpoint.get("word_list", WORD_LIST)))
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        self.word_list = checkpoint.get("word_list", WORD_LIST)

        logger.info(f"Model loaded from {model_path} (val_acc: {checkpoint.get('val_acc', 'N/A'):.1f}%)")
        return model.to(self.device)

    def predict_from_video(self, video_path):
        """Predict word from video file.

        Args:
            video_path: path to video file

        Returns:
            word: predicted Chinese word
            confidence: confidence score
            all_probs: dict of word->probability
        """
        lip_seq, frame_count = self.lip_extractor.extract_from_video(
            video_path, max_frames=MAX_FRAMES
        )

        if lip_seq is None or len(lip_seq) < 3:
            logger.warning(f"Could not extract lip region from {video_path}")
            return "检测失败", 0.0, {}

        return self._predict(lip_seq)

    def predict_from_frames(self, frames):
        """Predict word from list of BGR frames.

        Args:
            frames: list of BGR numpy arrays

        Returns:
            word, confidence, all_probs
        """
        lip_seq = self.lip_extractor.extract_from_frames(frames)
        if lip_seq is None:
            return "检测失败", 0.0, {}
        return self._predict(lip_seq)

    def predict_from_webcam(self):
        """Generator for real-time webcam prediction.

        Yields:
            (word, confidence, lip_crop)
        """
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            logger.error("Cannot open webcam")
            return

        frame_buffer = []
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                lip, _ = self.lip_extractor.extract_from_frame(frame)
                if lip is not None:
                    frame_buffer.append((frame, lip))

                if len(frame_buffer) >= MAX_FRAMES:
                    lips = [l for _, l in frame_buffer[-MAX_FRAMES:]]
                    lip_seq = np.array(lips)
                    word, conf, _ = self._predict(lip_seq)
                    yield word, conf, frame_buffer[-1][0], lip
                    frame_buffer = []
                else:
                    yield "采集中...", 0.0, frame, lip

        finally:
            cap.release()

    @torch.no_grad()
    def _predict(self, lip_seq):
        """Internal prediction from lip sequence.

        Args:
            lip_seq: (T, H, W) numpy array

        Returns:
            word, confidence, all_probs
        """
        # Preprocess
        lip_seq = pad_lip_sequence(lip_seq, MAX_FRAMES)
        lip_seq = normalize_lip(lip_seq)

        # Add batch and channel dims: (T, H, W) -> (1, 1, T, H, W)
        tensor = torch.from_numpy(lip_seq).unsqueeze(0).unsqueeze(0).to(self.device)

        # Resize if needed
        _, _, _, h, w = tensor.shape
        if h != LIP_HEIGHT or w != LIP_WIDTH:
            tensor = torch.nn.functional.interpolate(
                tensor, size=(LIP_HEIGHT, LIP_WIDTH),
                mode="bilinear", align_corners=False
            )

        # Predict
        outputs = self.model(tensor)
        probs = torch.softmax(outputs, dim=1).squeeze(0)

        top_prob, top_idx = probs.topk(3)
        top_prob = top_prob.cpu().numpy()
        top_idx = top_idx.cpu().numpy()

        all_probs = {self.word_list[i]: float(probs[i]) for i in range(len(self.word_list))}
        word = self.word_list[top_idx[0]]
        confidence = float(top_prob[0])

        return word, confidence, all_probs

    def release(self):
        self.lip_extractor.release()
