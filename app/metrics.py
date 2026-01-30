"""Lightweight metrics utilities with dummy ground truth."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict


def compute_metrics(ppe_status: dict, zone_violation: bool, ground_truth: Dict[str, any] | None = None) -> dict:
    """Compute accuracy/precision/recall based on PPE detection and worker count.

    Evaluates:
    - PPE compliance ratio (helmets + vests per worker)
    - Zone safety (no violations expected)
    - Overall safety score
    """
    person_count = ppe_status.get("person_count", 0)
    helmet_count = ppe_status.get("helmet_count", 0)
    vest_count = ppe_status.get("vest_count", 0)
    
    # Ground truth: assume all workers should have full PPE, no zone violations
    gt = ground_truth or {
        "expected_workers": person_count,  # Detected workers
        "expected_helmets_per_worker": 1,
        "expected_vests_per_worker": 1,
        "zone_violation": False,
    }
    
    expected_workers = gt["expected_workers"]
    expected_helmets = expected_workers * gt["expected_helmets_per_worker"]
    expected_vests = expected_workers * gt["expected_vests_per_worker"]
    
    # Calculate detection performance
    helmet_precision = min(1.0, helmet_count / expected_helmets) if expected_helmets > 0 else 1.0
    vest_precision = min(1.0, vest_count / expected_vests) if expected_vests > 0 else 1.0
    helmet_recall = min(1.0, helmet_count / expected_helmets) if expected_helmets > 0 else 0.0
    vest_recall = min(1.0, vest_count / expected_vests) if expected_vests > 0 else 0.0
    
    # Zone safety
    zone_correct = (zone_violation == gt["zone_violation"])
    
    # Overall metrics
    ppe_compliance = ppe_status.get("compliance_ratio", 0.0)
    overall_precision = (helmet_precision + vest_precision) / 2.0 if expected_workers > 0 else 1.0
    overall_recall = (helmet_recall + vest_recall) / 2.0 if expected_workers > 0 else 0.0
    overall_accuracy = (ppe_compliance + (1.0 if zone_correct else 0.0)) / 2.0
    
    return {
        "predictions": {
            "person_count": person_count,
            "helmet_count": helmet_count,
            "vest_count": vest_count,
            "helmet_present": helmet_count > 0,
            "vest_present": vest_count > 0,
            "zone_violation": zone_violation,
            "ppe_compliance_ratio": ppe_compliance,
        },
        "ground_truth": gt,
        "expected_helmets": expected_helmets,
        "expected_vests": expected_vests,
        "helmet_detection_rate": round(helmet_precision, 3),
        "vest_detection_rate": round(vest_precision, 3),
        "accuracy": round(overall_accuracy, 3),
        "precision": round(overall_precision, 3),
        "recall": round(overall_recall, 3),
        "ppe_compliant": ppe_status.get("ppe_ok", False),
        "zone_safe": not zone_violation,
    }


def save_metrics(metrics: dict, output_path: Path | str | None = None) -> Path:
    base = Path(__file__).resolve().parents[1] / "outputs"
    base.mkdir(parents=True, exist_ok=True)
    path = Path(output_path) if output_path else base / "metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return path
