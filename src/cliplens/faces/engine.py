"""SCRFD face detection and ArcFace embeddings on ONNX Runtime."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from ..config import FaceOptions

INPUT_SIZE = 640
STRIDES = (8, 16, 32)
ANCHORS_PER_CELL = 2
NMS_IOU = 0.4

# Landmark positions ArcFace was trained on, for a 112x112 crop.
ALIGN_TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)


@dataclass
class FaceBox:
    bbox: np.ndarray  # x1, y1, x2, y2
    score: float
    landmarks: np.ndarray  # 5 x 2

    @property
    def area(self) -> float:
        return float(max(0, self.bbox[2] - self.bbox[0]) * max(0, self.bbox[3] - self.bbox[1]))


class FaceEngine:
    def __init__(self, options: FaceOptions):
        self._threshold = options.confidence_threshold
        self._detector = _session(options.weights_dir / options.detector_file)
        self._recognizer = _session(options.weights_dir / options.recognizer_file)
        self.embedding_size = int(self._recognizer.get_outputs()[0].shape[1])

    def detect(self, image: np.ndarray) -> list[FaceBox]:
        """Find faces in a BGR image, most confident first."""
        height, width = image.shape[:2]
        scale = min(INPUT_SIZE / height, INPUT_SIZE / width)
        new_h, new_w = max(1, int(height * scale)), max(1, int(width * scale))
        top, left = (INPUT_SIZE - new_h) // 2, (INPUT_SIZE - new_w) // 2
        canvas = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
        canvas[top : top + new_h, left : left + new_w] = cv2.resize(image, (new_w, new_h))
        outputs = self._detector.run(None, {self._detector.get_inputs()[0].name: _blob(canvas, 128.0)})

        offset = np.array([left, top], dtype=np.float32)
        boxes, scores, landmarks = [], [], []
        # Outputs are three score maps, then three box maps, then three landmark maps.
        for i, stride in enumerate(STRIDES):
            level_scores = outputs[i].reshape(-1)
            keep = level_scores >= self._threshold
            if not keep.any():
                continue
            anchors = _anchors(stride)[keep]
            distances = outputs[i + 3].reshape(-1, 4)[keep] * stride
            points = outputs[i + 6].reshape(-1, 5, 2)[keep] * stride + anchors[:, None]
            corners = np.hstack([anchors - distances[:, :2], anchors + distances[:, 2:]])
            boxes.append((corners - np.tile(offset, 2)) / scale)
            landmarks.append((points - offset) / scale)
            scores.append(level_scores[keep])
        if not boxes:
            return []
        all_boxes, all_scores = np.concatenate(boxes), np.concatenate(scores)
        all_landmarks = np.concatenate(landmarks)
        return [
            FaceBox(all_boxes[i], float(all_scores[i]), all_landmarks[i])
            for i in non_max_suppression(all_boxes, all_scores)
        ]

    def embed(self, image: np.ndarray, face: FaceBox) -> np.ndarray:
        """L2-normalized identity vector."""
        crop = align(image, face.landmarks)
        name = self._recognizer.get_inputs()[0].name
        vector = self._recognizer.run(None, {name: _blob(crop, 127.5)})[0][0]
        return vector / max(float(np.linalg.norm(vector)), 1e-10)


def align(image: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """Warp to 112x112 with the least-squares similarity transform (rotation, scale, shift)."""
    x, y = landmarks[:, 0], landmarks[:, 1]
    one, zero = np.ones(5), np.zeros(5)
    system = np.vstack([np.column_stack([x, -y, one, zero]), np.column_stack([y, x, zero, one])])
    target = np.concatenate([ALIGN_TEMPLATE[:, 0], ALIGN_TEMPLATE[:, 1]])
    a, b, tx, ty = np.linalg.lstsq(system, target, rcond=None)[0]
    return cv2.warpAffine(image, np.array([[a, -b, tx], [b, a, ty]]), (112, 112))


def non_max_suppression(boxes: np.ndarray, scores: np.ndarray) -> list[int]:
    areas = np.prod(np.maximum(0, boxes[:, 2:] - boxes[:, :2]), axis=1)
    order = np.argsort(-scores)
    keep = []
    while order.size:
        best, rest = order[0], order[1:]
        keep.append(int(best))
        overlap = np.minimum(boxes[best, 2:], boxes[rest, 2:]) - np.maximum(boxes[best, :2], boxes[rest, :2])
        intersection = np.prod(np.maximum(0, overlap), axis=1)
        iou = intersection / (areas[best] + areas[rest] - intersection + 1e-6)
        order = rest[iou <= NMS_IOU]
    return keep


def crop_face(image: np.ndarray, bbox: np.ndarray, padding: float = 0.15) -> np.ndarray:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox)
    pad = padding * max(x2 - x1, y2 - y1)
    left, top = max(0, int(x1 - pad)), max(0, int(y1 - pad))
    right, bottom = min(width, int(x2 + pad) + 1), min(height, int(y2 + pad) + 1)
    return image[top:bottom, left:right].copy()


def _anchors(stride: int) -> np.ndarray:
    cells = np.arange(INPUT_SIZE // stride, dtype=np.float32) * stride
    grid = np.stack(np.meshgrid(cells, cells), axis=-1).reshape(-1, 2)
    return np.repeat(grid, ANCHORS_PER_CELL, axis=0)


def _blob(image: np.ndarray, divisor: float) -> np.ndarray:
    rgb = image[:, :, ::-1].astype(np.float32)
    return ((rgb - 127.5) / divisor).transpose(2, 0, 1)[None]


def _session(path: Path) -> ort.InferenceSession:
    if not path.is_file():
        raise FileNotFoundError(
            f"Face model not found: {path}. Set CLIPLENS_WEIGHTS to the folder holding it."
        )
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
