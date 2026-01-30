"""YOLOv8-based PPE detection utilities.

The module is kept compact and defensive so it can run even when the YOLOv8
weight file is not available. In that case, it returns a small set of dummy
detections to let the rest of the pipeline exercise downstream logic.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

import cv2
import numpy as np

try:
    from ultralytics import YOLO  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    YOLO = None  # type: ignore

# Names that commonly appear in PPE-focused YOLOv8 weights
TARGET_LABELS = {"person", "helmet", "hardhat", "vest", "safety vest"}

COLOR_MAP = {
    "person": (0, 165, 255),  # orange-ish
    "helmet": (0, 255, 0),
    "hardhat": (0, 255, 0),
    "vest": (255, 215, 0),
    "safety vest": (255, 215, 0),
}


@dataclass
class Detection:
    label: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)


class PPEVision:
    """Wrapper around YOLOv8 to detect persons, helmets, and vests."""

    def __init__(self, model_path: Path | str | None = None, device: str | None = None, conf_threshold: float = 0.25) -> None:
        root = Path(__file__).resolve().parents[1]
        self.model_path = Path(model_path) if model_path else root / "models" / "yolov8_ppe.pt"
        self.device = device
        self.conf_threshold = conf_threshold
        self.model = self._load_model()

    def _load_model(self):  # type: ignore[override]
        if YOLO is None:
            print("[vision] ultralytics not installed; using dummy detections")
            return None
        if not self.model_path.exists():
            print(f"[vision] model not found at {self.model_path}; using dummy detections")
            return None
        try:
            return YOLO(str(self.model_path))
        except Exception as exc:  # pragma: no cover - depends on environment
            print(f"[vision] failed to load model ({exc}); using dummy detections")
            return None

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Run detection on a BGR frame. Returns only real model detections."""
        if self.model is None:
            print("[vision] WARNING: No model loaded - cannot perform detection")
            return []

        results = self.model(frame, verbose=False, device=self.device, conf=self.conf_threshold)
        detections: List[Detection] = []
        
        for result in results:
            names = result.names
            boxes = result.boxes
            if boxes is None:
                continue
            for cls_id, conf, xyxy in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist()):
                label = names.get(int(cls_id), f"class_{int(cls_id)}")
                # Only keep person detections since YOLOv8n doesn't have helmet/vest classes
                if label == "person":
                    x1, y1, x2, y2 = map(int, xyxy)
                    detections.append(Detection(label=label, confidence=float(conf), bbox=(x1, y1, x2, y2)))
        
        return detections

    def annotate(self, frame: np.ndarray, detections: Iterable[Detection]) -> np.ndarray:
        """Draw bounding boxes and labels on the frame."""
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = COLOR_MAP.get(det.label, (255, 255, 255))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"{det.label}:{det.confidence:.2f}"
            cv2.putText(frame, label, (x1, max(y1 - 8, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
        return frame
