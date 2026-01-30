#!/usr/bin/env python3
"""Download and setup a PPE detection model."""
import subprocess
import sys
from pathlib import Path

print("=" * 70)
print("PPE MODEL SETUP")
print("=" * 70)

print("\nThe current YOLOv8n model only detects 'person' class.")
print("For PPE detection (helmets, vests), you need a specialized model.\n")

print("OPTIONS:")
print("-" * 70)
print("1. Train your own model on PPE dataset")
print("2. Download from Roboflow Universe (requires API key)")
print("3. Use pre-trained model from public source")
print("4. Continue with person detection only (current setup)")
print("-" * 70)

print("\nRECOMMENDED: Visit https://universe.roboflow.com/")
print("Search: 'construction ppe' or 'hard hat detection'")
print("Export: YOLOv8 PyTorch format")
print("Place: models/yolov8_ppe.pt")

print("\nExample datasets:")
print("- Hard Hat Workers Dataset")
print("- Construction Safety Equipment Dataset")
print("- PPE Detection Dataset")

print("\n" + "=" * 70)
print("CURRENT STATUS: Person detection only (no helmet/vest detection)")
print("=" * 70)
