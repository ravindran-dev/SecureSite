"""Visual PPE compliance estimator using color detection."""
from __future__ import annotations

import cv2
import numpy as np
from typing import List, Tuple

from .vision import Detection


def estimate_ppe_from_colors(frame: np.ndarray, person_detections: List[Detection]) -> dict:
    """Estimate PPE presence using color detection in HSV space.
    
    - Helmets: bright colors (yellow, orange, white, red)
    - Vests: high-visibility yellow/orange/green
    """
    helmet_count = 0
    vest_count = 0
    
    # Convert to HSV for better color detection
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    for person in person_detections:
        x1, y1, x2, y2 = person.bbox
        person_height = y2 - y1
        person_width = x2 - x1
        
        # Check helmet area (top 25% of person)
        helmet_region_y1 = max(0, y1)
        helmet_region_y2 = min(frame.shape[0], y1 + int(person_height * 0.25))
        helmet_region_x1 = max(0, x1)
        helmet_region_x2 = min(frame.shape[1], x2)
        
        if helmet_region_y2 > helmet_region_y1 and helmet_region_x2 > helmet_region_x1:
            helmet_roi = hsv[helmet_region_y1:helmet_region_y2, helmet_region_x1:helmet_region_x2]
            if _has_bright_color(helmet_roi):
                helmet_count += 1
        
        # Check vest area (torso: 25-70% of person)
        vest_region_y1 = max(0, y1 + int(person_height * 0.25))
        vest_region_y2 = min(frame.shape[0], y1 + int(person_height * 0.70))
        vest_region_x1 = max(0, x1)
        vest_region_x2 = min(frame.shape[1], x2)
        
        if vest_region_y2 > vest_region_y1 and vest_region_x2 > vest_region_x1:
            vest_roi = hsv[vest_region_y1:vest_region_y2, vest_region_x1:vest_region_x2]
            if _has_high_vis_color(vest_roi):
                vest_count += 1
    
    return {
        "helmet_count": helmet_count,
        "vest_count": vest_count,
        "method": "color_estimation"
    }


def _has_bright_color(hsv_roi: np.ndarray) -> bool:
    """Check if region has bright helmet colors (yellow, orange, white, red)."""
    if hsv_roi.size == 0:
        return False
    
    # Yellow helmet: H=20-30, S>100, V>100
    yellow_mask = cv2.inRange(hsv_roi, (15, 80, 80), (35, 255, 255))
    
    # Orange helmet: H=5-15, S>100, V>100
    orange_mask = cv2.inRange(hsv_roi, (5, 100, 100), (20, 255, 255))
    
    # Red helmet: H=0-10 or 160-180, S>100, V>100
    red_mask1 = cv2.inRange(hsv_roi, (0, 100, 100), (10, 255, 255))
    red_mask2 = cv2.inRange(hsv_roi, (160, 100, 100), (180, 255, 255))
    
    # White/bright helmet: S<50, V>150
    white_mask = cv2.inRange(hsv_roi, (0, 0, 150), (180, 50, 255))
    
    combined = yellow_mask | orange_mask | red_mask1 | red_mask2 | white_mask
    bright_pixel_ratio = np.count_nonzero(combined) / combined.size
    
    return bright_pixel_ratio > 0.15  # At least 15% bright pixels


def _has_high_vis_color(hsv_roi: np.ndarray) -> bool:
    """Check if region has high-visibility vest colors (yellow, orange, green)."""
    if hsv_roi.size == 0:
        return False
    
    # Yellow vest: H=20-35, S>80, V>80
    yellow_mask = cv2.inRange(hsv_roi, (20, 80, 80), (35, 255, 255))
    
    # Orange vest: H=5-20, S>100, V>80
    orange_mask = cv2.inRange(hsv_roi, (5, 100, 80), (20, 255, 255))
    
    # Green vest: H=40-80, S>60, V>60
    green_mask = cv2.inRange(hsv_roi, (40, 60, 60), (80, 255, 255))
    
    combined = yellow_mask | orange_mask | green_mask
    high_vis_ratio = np.count_nonzero(combined) / combined.size
    
    return high_vis_ratio > 0.20  # At least 20% high-vis pixels
