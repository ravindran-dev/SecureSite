# SecureSite – PPE & Danger Zone Demo

Minimal prototype to showcase AI-based construction safety with PPE detection
(helmet, vest), danger-zone monitoring, console alerts, metrics, and a simple
Streamlit dashboard.

## Project Layout

```
app/                # Core logic
	main.py           # Entry point (single-frame demo)
	vision.py         # YOLOv8 wrapper + annotation
	zones.py          # Danger zone polygon utilities
	alerts.py         # Console alerts
	metrics.py        # Dummy metrics + JSON output
dashboard/app.py    # Streamlit dashboard
models/yolov8_ppe.pt# Pretrained YOLOv8 PPE weights (placeholder)
data/sample_video.mp4# Sample video (provide your own)
outputs/            # Annotated frames + metrics.json
```

## Quickstart

1) Install deps:
	 ```
	 python -m venv .venv && source .venv/bin/activate
	 pip install -r requirements.txt
	 ```
2) Add a sample video to `data/sample_video.mp4` (or use webcam fallback).
3) (Optional) Place YOLO weights at `models/yolov8_ppe.pt`; without it, dummy
	 detections are used.
4) Run the demo to produce outputs:
	 ```
	 python -m app.main
	 ```
	 Outputs:
	 - `outputs/annotated_frames/demo_frame.jpg`
	 - `outputs/metrics.json`
	 - Console alerts for PPE/zone violations
5) Launch dashboard:
	 ```
	 streamlit run dashboard/app.py
	 ```

## Metrics (dummy, single-frame)

- `accuracy`: $(TP + TN) / (TP + FP + TN + FN)$
- `precision`: $TP / (TP + FP)$
- `recall`: $TP / (TP + FN)$
- Binary attributes evaluated: `helmet_present`, `vest_present`, `zone_violation`
- Ground truth defaults: helmet/vest required, no zone violation expected.

## Sample Outputs

- Annotated frame with bounding boxes and danger zone overlay in
	`outputs/annotated_frames/demo_frame.jpg`.
- Console alerts like `PPE missing: helmet` or `Danger zone violation detected`.
- `outputs/metrics.json` containing precision/recall/accuracy for the demo frame.

## Notes

- Single-camera, single-frame flow keeps the prototype small; extend the loop in
	`app/main.py` for continuous monitoring.
- Uses defensive fallbacks when the YOLO model file or ultralytics package is
	missing, so the pipeline remains runnable for evaluation.