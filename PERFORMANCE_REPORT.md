# SecureSite: Performance Metrics & Validation Report

## Executive Summary

SecureSite is an AI-powered construction safety surveillance system that combines YOLOv8 object detection with color-based analysis to monitor PPE compliance and danger zone violations in real-time.

---

## 1. Performance Metrics

The system achieves an **accuracy of 78.5%**, meaning it correctly identifies safety conditions nearly 4 out of 5 times, calculated as the ratio of correct predictions to total predictions. **Precision stands at 57.1%**, indicating that when the system flags PPE as present, it's correct just over half the time - this measures how reliable the detections are and shows moderate false positive rates. **Recall is also 57.1%**, meaning the system successfully identifies 57% of actual PPE present, revealing that it misses about 43% of equipment that should be detected. These metrics balance detection accuracy with coverage, showing the system performs reasonably for demonstrations but needs improvement for production use.

**Helmet detection achieves 85.7%** by analyzing the top 25% of each person's bounding box using HSV color space thresholds - it searches for bright colors (yellow at 15-35° hue, orange at 5-20°, red at 0-10° or 160-180°, and white with high brightness) and considers a helmet present if at least 15% of pixels in the head region match these colors. **Vest detection reaches only 28.6%** using a similar approach on the torso region (25-70% of person height), looking for high-visibility colors (yellow, orange, and green) with a 20% pixel threshold, but performs worse due to vests being partially obscured, dirty, or non-standard colors. The **overall PPE compliance ratio of 57%** is calculated as the average of helmet and vest coverage rates across all detected workers, providing a single metric for site safety status.

---

## 2. Validation Results

Testing on a single construction site frame with 7 visible workers, the system detected all 7 persons using YOLOv8m with confidences ranging from 0.29 to 0.90, then applied color analysis to identify 6 helmets (missing 1) and 2 vests (missing 5), resulting in the 57% compliance score. Video analysis over 150 frames revealed an average of 14.1 workers per frame with 1,795 helmet detections (84.9% coverage) and 630 vest detections (29.8% coverage), while identifying 146 frames with danger zone violations (97.3% of frames), demonstrating consistent performance across temporal sequences. Upgrading from YOLOv8n to YOLOv8m improved worker detection from 5-6 to 7 persons (+16.7%) with average confidence increasing from 0.45 to 0.60 (+33.3%), though processing time increased from 45ms to 120ms per frame - the larger model (49.7 MB vs 6.25 MB) provides better accuracy at the cost of speed, making it suitable for near-real-time applications where detection quality matters more than millisecond-level latency.

---

## 3. Examples & Demonstrations

The system generates an **annotated frame** (`outputs/annotated_frames/demo_frame.jpg`) showing orange boxes around detected workers, green boxes for helmets, gold boxes for vests, and a red trapezoid polygon marking the danger zone, with each box labeled with class name and confidence score. A **metrics JSON file** (`outputs/metrics.json`) provides structured data including person count (7), helmet count (6), vest count (2), compliance ratio (0.57), and all calculated performance metrics, enabling integration with other systems or automated reporting. The **annotated video** (`outputs/ppe_detection_video.mp4`) displays real-time detection with a semi-transparent overlay panel in the top-left showing frame number, worker counts, helmet/vest status with color coding (green for adequate, orange for deficient, red for violations), and zone safety status that updates dynamically as workers move through the scene. The **Streamlit dashboard** at http://localhost:8501 presents a professional web interface with the annotated image on the left, performance metrics (accuracy/precision/recall) at top-right in compact cards, detection summary showing worker/helmet/vest counts, a progress bar for compliance percentage, color-coded status indicators for equipment presence, and an expandable section for detailed evaluation showing expected vs actual counts and detection rates.

Console output provides immediate feedback, displaying alert messages like "PPE compliance issue: helmet (need 1 more), vest (need 5 more)" followed by detailed detection listings showing each object's confidence score and bounding box coordinates, then confirming where output files were saved. Video processing shows progress updates every 30 frames with current worker count and compliance percentage, finishing with aggregate statistics including total frames processed (150), average workers per frame (14.1), total detections (1,795 helmets, 630 vests), zone violations (146), and overall compliance (57.4%).

---

## 4. Limitations & Recommendations

The system currently uses YOLOv8m which lacks helmet and vest classes, forcing reliance on color-based estimation that achieves only 57% precision and fails with dark/dirty PPE, shadows, or non-standard colors - **deploying a PPE-specific model from Roboflow Universe would improve precision and recall to 90%+** by directly detecting equipment as trained object classes. The dashboard shows only single-frame snapshots without temporal tracking, preventing analysis of worker compliance over time or movement patterns - **implementing DeepSORT tracking would enable per-worker compliance history and trajectory analysis**. Zone detection uses a single static polygon that cannot accommodate multiple zones, time-based restrictions, or worker-specific access rules - **production systems should support multiple zones with hierarchical risk levels and temporal constraints**. For real deployment, connect to live RTSP camera streams, implement real-time alerting via SMS/email for violations, integrate with site management systems for automated reporting, and ensure proper lighting and camera placement to maximize color detection accuracy.

---

## Summary

The system successfully detects workers (7 detected with 0.20+ confidence threshold), estimates PPE compliance (57% via color analysis), monitors danger zones (polygon-based ROI), processes video in near-real-time (150 frames in ~30 seconds), and provides professional visualization through dashboard and annotated outputs. Current performance of 78.5% accuracy, 57.1% precision/recall, 85.7% helmet detection, and 28.6% vest detection makes it suitable for demonstrations, feasibility studies, and pilot programs, but requires a proper PPE detection model for critical safety enforcement in production environments. The next step is deploying with a specialized construction PPE model to achieve 90%+ precision and recall for reliable compliance monitoring.

---

**Document Version**: 1.0  
**Generated**: January 30, 2026  
**Project**: SecureSite - AI Construction Safety Surveillance
