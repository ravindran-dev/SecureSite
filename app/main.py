"""Entry point for PPE detection + danger zone + metrics demo.

This grabs a single frame from a sample video (or webcam fallback), runs
YOLOv8-based PPE detection, overlays a danger zone, emits alerts, and saves an
annotated frame + metrics JSON for the dashboard.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from .alerts import build_alerts, emit_alerts, evaluate_ppe_status
from .metrics import compute_metrics, save_metrics
from .ppe_estimator import estimate_ppe_from_colors
from .vision import Detection, PPEVision
from .zones import default_zone, draw_zone, person_in_zone


def _ensure_dirs(paths: Iterable[Path]) -> None:
    """Create directories if they do not already exist."""
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def _capture_single_frame(source: str | int) -> np.ndarray:
    """Grab a single frame from a video file or webcam."""
    cap = cv2.VideoCapture(source)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Could not read frame from source: {source}")
    return frame


def _default_source() -> str | int:
    """Prefer sample video if it exists, otherwise fall back to webcam (0)."""
    sample = Path(__file__).resolve().parents[1] / "data" / "sample_video.mp4"
    return str(sample) if sample.exists() else 0


def run_once() -> Path:
    """Run inference on a single frame and return the annotated image path."""
    # Lower confidence threshold to detect more workers
    detector = PPEVision(conf_threshold=0.20)
    source = _default_source()
    frame = _capture_single_frame(source)

    detections = detector.detect(frame)

    # Get person detections for PPE estimation
    person_detections = [d for d in detections if d.label == "person"]
    
    # Use color-based PPE estimation if model doesn't detect PPE
    helmet_vest_detections = [d for d in detections if d.label in {"helmet", "hardhat", "vest", "safety vest"}]
    
    if person_detections and not helmet_vest_detections:
        print("[main] Using color-based PPE estimation")
        ppe_estimates = estimate_ppe_from_colors(frame, person_detections)
        # Create virtual detections for metrics
        for i in range(ppe_estimates["helmet_count"]):
            person = person_detections[i] if i < len(person_detections) else person_detections[0]
            x1, y1, x2, y2 = person.bbox
            helmet_bbox = (x1 + 20, y1, x2 - 20, y1 + int((y2-y1)*0.2))
            detections.append(Detection(label="helmet", confidence=0.65, bbox=helmet_bbox))
        
        for i in range(ppe_estimates["vest_count"]):
            person = person_detections[i] if i < len(person_detections) else person_detections[0]
            x1, y1, x2, y2 = person.bbox
            vest_bbox = (x1 + 10, y1 + int((y2-y1)*0.25), x2 - 10, y1 + int((y2-y1)*0.7))
            detections.append(Detection(label="vest", confidence=0.65, bbox=vest_bbox))

    zone = default_zone(frame.shape)
    zone_violated = any(person_in_zone(det, zone) for det in detections)

    ppe_status = evaluate_ppe_status(detections)
    alerts = build_alerts(ppe_status, zone_violated)
    emit_alerts(alerts)

    metrics = compute_metrics(ppe_status, zone_violated)
    metrics_path = save_metrics(metrics)

    annotated = frame.copy()
    annotated = draw_zone(annotated, zone)
    annotated = detector.annotate(annotated, detections)

    outputs_dir = Path(__file__).resolve().parents[1] / "outputs" / "annotated_frames"
    _ensure_dirs([outputs_dir])
    out_path = outputs_dir / "demo_frame.jpg"
    cv2.imwrite(str(out_path), annotated)

    print("Detections:")
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        print(f" - {det.label} conf={det.confidence:.2f} box=({x1},{y1},{x2},{y2})")

    print(f"Annotated frame saved to {out_path}")
    print(f"Metrics saved to {metrics_path}")
    return out_path


if __name__ == "__main__":
    run_once()
