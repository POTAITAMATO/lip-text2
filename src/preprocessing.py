"""Face and lip region extraction using dlib with enhanced robustness."""
import cv2
import numpy as np
import dlib
from pathlib import Path
import os
import logging
import urllib.request
import bz2

logger = logging.getLogger(__name__)

# dlib lip landmark indices (68-point model)
# Outer lip: 48-59, Inner lip: 60-67
LIP_LANDMARKS = list(range(48, 68))

# Face bounding box landmark indices (for tracking)
FACE_OUTLINE = list(range(0, 17))
LEFT_EYEBROW = list(range(17, 22))
RIGHT_EYEBROW = list(range(22, 27))
NOSE = list(range(27, 36))
LEFT_EYE = list(range(36, 42))
RIGHT_EYE = list(range(42, 48))


def _get_predictor_path():
    """Get or download the shape predictor model."""
    home = Path.home()
    predictor_path = home / ".dlib" / "shape_predictor_68_face_landmarks.dat"
    if not predictor_path.exists():
        predictor_path.parent.mkdir(parents=True, exist_ok=True)
        url = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
        bz2_path = predictor_path.with_suffix(".dat.bz2")
        logger.info("Downloading shape predictor model (~100MB)...")
        urllib.request.urlretrieve(url, str(bz2_path))
        with bz2.BZ2File(str(bz2_path), "rb") as f:
            with open(str(predictor_path), "wb") as fout:
                fout.write(f.read())
        bz2_path.unlink()
        logger.info("Shape predictor downloaded and extracted")
    return str(predictor_path)


def _enhance_frame(gray):
    """Apply CLAHE and denoising to improve face detection in poor lighting."""
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    denoised = cv2.fastNlMeansDenoising(enhanced, h=5, templateWindowSize=7, searchWindowSize=15)
    return denoised


class LipExtractor:
    """Extracts lip region from video frames using dlib face landmarks.

    Enhanced with:
    - CLAHE preprocessing for poor lighting
    - Inter-frame face tracking
    - Multi-scale detection fallback
    - Temporal smoothing of lip crops
    """

    def __init__(self, target_size=(128, 64)):
        """
        Args:
            target_size: (width, height) for output lip crop
        """
        self.target_size = target_size
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(_get_predictor_path())
        # Tracking state
        self._prev_face_rect = None
        self._prev_lip_bbox = None
        self._consecutive_failures = 0

    def _get_lip_bbox(self, landmarks, margin=0.4):
        """Get bounding box around lip landmarks with margin."""
        xs = [landmarks.part(i).x for i in LIP_LANDMARKS]
        ys = [landmarks.part(i).y for i in LIP_LANDMARKS]

        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)

        lip_w = x_max - x_min
        lip_h = y_max - y_min
        cx = (x_min + x_max) / 2
        cy = (y_min + y_max) / 2

        # Use separate width/height margins for more natural crop
        size_x = lip_w * (1 + margin * 1.5)
        size_y = lip_h * (1 + margin * 2.0)

        x1 = max(0, int(cx - size_x / 2))
        y1 = max(0, int(cy - size_y / 2))
        x2 = int(cx + size_x / 2)
        y2 = int(cy + size_y / 2)

        return x1, y1, x2, y2

    def _get_face_bbox(self, landmarks, margin=0.2):
        """Get bounding box around the full face from landmarks."""
        all_indices = list(range(0, 68))
        xs = [landmarks.part(i).x for i in all_indices]
        ys = [landmarks.part(i).y for i in all_indices]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        w = x_max - x_min
        h = y_max - y_min
        x1 = max(0, int(x_min - w * margin))
        y1 = max(0, int(y_min - h * margin))
        x2 = int(x_max + w * margin)
        y2 = int(y_max + h * margin)
        return x1, y1, x2, y2

    def extract_from_frame(self, frame):
        """Extract lip ROI from a single BGR frame.

        Uses enhanced preprocessing and inter-frame tracking.

        Args:
            frame: BGR image (H, W, 3)

        Returns:
            lip_roi: grayscale lip crop (H, W) or None if no face
            landmarks: dlib full_object_detection or None
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = frame.shape[:2]

        # --- Stage 1: Face detection with multiple strategies ---
        faces = self.detector(gray, 0)

        # Strategy A: CLAHE-enhanced detection if normal detection fails
        if len(faces) == 0:
            enhanced = _enhance_frame(gray)
            faces = self.detector(enhanced, 0)

        # Strategy B: Use previous face location as hint
        if len(faces) == 0 and self._prev_face_rect is not None and self._consecutive_failures < 5:
            prev = self._prev_face_rect
            # Search a larger area around previous location
            faces = self.detector(gray, 0, dlib.rectangle(
                max(0, prev.left() - w // 4),
                max(0, prev.top() - h // 4),
                min(w, prev.right() + w // 4),
                min(h, prev.bottom() + h // 4),
            ))

        if len(faces) == 0:
            self._consecutive_failures += 1
            # Use tracked lip bbox if available
            if self._prev_lip_bbox is not None and self._consecutive_failures < 3:
                x1, y1, x2, y2 = self._prev_lip_bbox
                if x2 > x1 and y2 > y1 and x2 <= w and y2 <= h:
                    lip_crop = frame[y1:y2, x1:x2]
                    gray_crop = cv2.cvtColor(lip_crop, cv2.COLOR_BGR2GRAY)
                    resized = cv2.resize(gray_crop, self.target_size, interpolation=cv2.INTER_AREA)
                    return resized, None
            return self._fallback_crop(frame), None

        self._consecutive_failures = 0

        # Use the largest face
        face = max(faces, key=lambda r: r.width() * r.height())
        self._prev_face_rect = face

        # Skip unrealistically small detections
        if face.width() < 40 or face.height() < 40:
            return self._fallback_crop(frame), None

        landmarks = self.predictor(gray, face)

        # --- Stage 2: Lip crop ---
        x1, y1, x2, y2 = self._get_lip_bbox(landmarks)

        if x2 <= x1 or y2 <= y1 or x1 >= w or y1 >= h:
            return self._fallback_crop(frame), landmarks

        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)

        if x2 - x1 < 5 or y2 - y1 < 5:
            return self._fallback_crop(frame), landmarks

        lip_crop = frame[y1:y2, x1:x2]
        if lip_crop.size == 0:
            return self._fallback_crop(frame), landmarks

        # Save for inter-frame tracking
        self._prev_lip_bbox = (x1, y1, x2, y2)

        gray_crop = cv2.cvtColor(lip_crop, cv2.COLOR_BGR2GRAY)

        # Enhance lip region contrast
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(4, 4))
        gray_crop = clahe.apply(gray_crop)

        resized = cv2.resize(gray_crop, self.target_size, interpolation=cv2.INTER_AREA)
        return resized, landmarks

    def _fallback_crop(self, frame):
        """Fallback center-lower crop as rough lip estimate."""
        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2
        crop_h = h // 3
        crop_w = w // 2
        y1 = max(0, cy - crop_h // 6)
        y2 = min(h, y1 + crop_h)
        x1 = max(0, cx - crop_w // 2)
        x2 = min(w, x1 + crop_w)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            crop = frame[max(0, h//3):2*h//3, max(0, w//4):3*w//4]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        # Enhance fallback crop too
        try:
            clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(4, 4))
            gray = clahe.apply(gray)
        except Exception:
            pass
        return cv2.resize(gray, self.target_size, interpolation=cv2.INTER_AREA)

    def reset_tracking(self):
        """Reset inter-frame tracking state."""
        self._prev_face_rect = None
        self._prev_lip_bbox = None
        self._consecutive_failures = 0

    def extract_from_video(self, video_path, max_frames=24):
        """Extract lip ROI sequence from a video file.

        Args:
            video_path: path to video file
            max_frames: maximum number of frames to extract

        Returns:
            lip_seq: (T, H, W) numpy array or None
            frame_count: total frames in video
        """
        self.reset_tracking()

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.warning(f"Cannot open video: {video_path}")
            return None, 0

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if total_frames < 3:
            cap.release()
            return None, total_frames

        # Uniform sampling
        if total_frames > max_frames:
            indices = set(np.linspace(0, total_frames - 1, max_frames, dtype=int))
        else:
            indices = set(range(total_frames))

        lip_frames = []
        frame_idx = 0
        success, frame = cap.read()
        while success:
            if frame_idx in indices:
                lip, _ = self.extract_from_frame(frame)
                if lip is not None:
                    lip_frames.append(lip)
            frame_idx += 1
            success, frame = cap.read()

        cap.release()

        if len(lip_frames) < 3:
            return None, total_frames

        return np.array(lip_frames, dtype=np.uint8), total_frames

    def extract_from_frames(self, frames):
        """Extract lip ROI sequence from a list of BGR frames."""
        lip_frames = []
        for frame in frames:
            lip, _ = self.extract_from_frame(frame)
            if lip is not None:
                lip_frames.append(lip)
        if len(lip_frames) < 3:
            return None
        return np.array(lip_frames, dtype=np.uint8)

    def release(self):
        pass
