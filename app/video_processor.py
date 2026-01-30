"""Process video with real-time PPE detection and metrics display."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .alerts import evaluate_ppe_status
from .ppe_estimator import estimate_ppe_from_colors
from .vision import PPEVision
from .zones import default_zone, draw_zone, person_in_zone


def process_video(
    source: str | int,
    output_path: Optional[Path] = None,
    display: bool = True,
    conf_threshold: float = 0.20,
    max_frames: Optional[int] = None,
) -> dict:
    """Process video with PPE detection and display annotations.
    
    Args:
        source: Path to video file or camera index (0 for webcam)
        output_path: Optional path to save annotated video
        display: Whether to display video in window
        conf_threshold: Detection confidence threshold
        max_frames: Maximum frames to process (None for all)
    
    Returns:
        Dictionary with overall statistics
    """
    detector = PPEVision(conf_threshold=conf_threshold)
    cap = cv2.VideoCapture(source)
    
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video: {width}x{height} @ {fps}fps, {total_frames} frames")
    
    # Setup video writer if saving
    writer = None
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    
    # Statistics
    stats = {
        "frames_processed": 0,
        "total_workers": 0,
        "total_helmets": 0,
        "total_vests": 0,
        "zone_violations": 0,
        "avg_compliance": 0.0,
    }
    
    frame_num = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if max_frames and frame_num >= max_frames:
                break
            
            frame_num += 1
            
            # Run detection
            detections = detector.detect(frame)
            person_detections = [d for d in detections if d.label == "person"]
            
            # Estimate PPE using color analysis
            helmet_vest_detections = [d for d in detections if d.label in {"helmet", "hardhat", "vest", "safety vest"}]
            
            if person_detections and not helmet_vest_detections:
                ppe_estimates = estimate_ppe_from_colors(frame, person_detections)
                
                # Add estimated PPE to detections for visualization
                for i in range(ppe_estimates["helmet_count"]):
                    person = person_detections[i] if i < len(person_detections) else person_detections[0]
                    x1, y1, x2, y2 = person.bbox
                    helmet_bbox = (x1 + 20, y1, x2 - 20, y1 + int((y2-y1)*0.2))
                    from .vision import Detection
                    detections.append(Detection(label="helmet", confidence=0.65, bbox=helmet_bbox))
                
                for i in range(ppe_estimates["vest_count"]):
                    person = person_detections[i] if i < len(person_detections) else person_detections[0]
                    x1, y1, x2, y2 = person.bbox
                    vest_bbox = (x1 + 10, y1 + int((y2-y1)*0.25), x2 - 10, y1 + int((y2-y1)*0.7))
                    detections.append(Detection(label="vest", confidence=0.65, bbox=vest_bbox))
            
            # Check zone violations
            zone = default_zone(frame.shape)
            zone_violated = any(person_in_zone(det, zone) for det in person_detections)
            
            # Evaluate PPE status
            ppe_status = evaluate_ppe_status(detections)
            
            # Update statistics
            stats["frames_processed"] += 1
            stats["total_workers"] += ppe_status["person_count"]
            stats["total_helmets"] += ppe_status["helmet_count"]
            stats["total_vests"] += ppe_status["vest_count"]
            if zone_violated:
                stats["zone_violations"] += 1
            stats["avg_compliance"] += ppe_status["compliance_ratio"]
            
            # Annotate frame
            annotated = frame.copy()
            annotated = draw_zone(annotated, zone, color=(0, 0, 255) if zone_violated else (255, 165, 0))
            annotated = detector.annotate(annotated, detections)
            
            # Draw metrics overlay
            annotated = _draw_metrics_overlay(annotated, ppe_status, zone_violated, frame_num, total_frames)
            
            # Save frame
            if writer:
                writer.write(annotated)
            
            # Display frame
            if display:
                cv2.imshow('PPE Detection', annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("Stopped by user")
                    break
                elif key == ord(' '):  # Space to pause
                    cv2.waitKey(0)
            
            # Progress update every 30 frames
            if frame_num % 30 == 0:
                print(f"Processed {frame_num}/{total_frames if total_frames > 0 else '?'} frames - "
                      f"Workers: {ppe_status['person_count']}, "
                      f"Compliance: {ppe_status['compliance_ratio']*100:.0f}%")
    
    finally:
        cap.release()
        if writer:
            writer.release()
        if display:
            cv2.destroyAllWindows()
    
    # Calculate final statistics
    if stats["frames_processed"] > 0:
        stats["avg_compliance"] /= stats["frames_processed"]
        stats["avg_workers_per_frame"] = stats["total_workers"] / stats["frames_processed"]
    
    return stats


def _draw_metrics_overlay(frame: np.ndarray, ppe_status: dict, zone_violated: bool, frame_num: int, total_frames: int) -> np.ndarray:
    """Draw metrics overlay on frame."""
    h, w = frame.shape[:2]
    
    # Semi-transparent overlay panel
    overlay = frame.copy()
    panel_height = 180
    cv2.rectangle(overlay, (10, 10), (400, panel_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    
    # Text properties
    font = cv2.FONT_HERSHEY_SIMPLEX
    y_offset = 35
    line_height = 25
    
    # Frame counter
    cv2.putText(frame, f"Frame: {frame_num}/{total_frames if total_frames > 0 else '?'}", 
                (20, y_offset), font, 0.6, (255, 255, 255), 2)
    y_offset += line_height
    
    # Workers
    cv2.putText(frame, f"Workers: {ppe_status['person_count']}", 
                (20, y_offset), font, 0.6, (255, 200, 100), 2)
    y_offset += line_height
    
    # Helmets
    helmet_color = (0, 255, 0) if ppe_status['helmet_count'] >= ppe_status['person_count'] else (0, 165, 255)
    cv2.putText(frame, f"Helmets: {ppe_status['helmet_count']}/{ppe_status['person_count']}", 
                (20, y_offset), font, 0.6, helmet_color, 2)
    y_offset += line_height
    
    # Vests
    vest_color = (0, 255, 0) if ppe_status['vest_count'] >= ppe_status['person_count'] else (0, 165, 255)
    cv2.putText(frame, f"Vests: {ppe_status['vest_count']}/{ppe_status['person_count']}", 
                (20, y_offset), font, 0.6, vest_color, 2)
    y_offset += line_height
    
    # Compliance
    compliance = ppe_status['compliance_ratio'] * 100
    compliance_color = (0, 255, 0) if compliance >= 80 else (0, 165, 255) if compliance >= 50 else (0, 0, 255)
    cv2.putText(frame, f"Compliance: {compliance:.0f}%", 
                (20, y_offset), font, 0.6, compliance_color, 2)
    y_offset += line_height
    
    # Zone status
    zone_text = "ZONE VIOLATION!" if zone_violated else "Zone Safe"
    zone_color = (0, 0, 255) if zone_violated else (0, 255, 0)
    cv2.putText(frame, zone_text, (20, y_offset), font, 0.6, zone_color, 2)
    
    # Instructions
    cv2.putText(frame, "Press 'q' to quit, SPACE to pause", 
                (20, h - 20), font, 0.5, (200, 200, 200), 1)
    
    return frame


def get_default_video_source() -> str | int:
    """Get default video source."""
    sample = Path(__file__).resolve().parents[1] / "data" / "sample_video.mp4"
    return str(sample) if sample.exists() else 0
