"""Danger zone definitions and point-in-polygon helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Tuple

import cv2
import numpy as np

from .vision import Detection


@dataclass
class Zone:
    name: str
    polygon: List[Tuple[int, int]]  # list of (x, y) vertices


def default_zone(frame_shape: Tuple[int, int, int] | Tuple[int, int]) -> Zone:
    """Create a simple trapezoid danger zone relative to the frame size."""
    h, w = frame_shape[:2]
    poly = [
        (int(w * 0.55), int(h * 0.25)),
        (int(w * 0.90), int(h * 0.25)),
        (int(w * 0.85), int(h * 0.85)),
        (int(w * 0.50), int(h * 0.85)),
    ]
    return Zone(name="danger_zone", polygon=poly)


def centroid_from_bbox(bbox: Tuple[int, int, int, int]) -> Tuple[int, int]:
    x1, y1, x2, y2 = bbox
    return int((x1 + x2) / 2), int((y1 + y2) / 2)


def person_in_zone(detection: Detection, zone: Zone) -> bool:
    """Check if a person's centroid lies inside the danger zone polygon."""
    if detection.label != "person":
        return False
    cx, cy = centroid_from_bbox(detection.bbox)
    poly = np.array(zone.polygon, dtype=np.int32)
    inside = cv2.pointPolygonTest(poly, (float(cx), float(cy)), False)
    return inside >= 0


def draw_zone(frame, zone: Zone, color=(0, 0, 255)):
    """Overlay the polygon on the frame."""
    pts = np.array(zone.polygon, dtype=np.int32)
    cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)
    cv2.putText(
        frame,
        zone.name,
        (zone.polygon[0][0], zone.polygon[0][1] - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2,
        cv2.LINE_AA,
    )
    return frame
