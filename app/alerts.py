"""Console alert utilities for PPE and zone violations."""
from __future__ import annotations

from typing import Iterable, List

from .vision import Detection


def evaluate_ppe_status(detections: Iterable[Detection]) -> dict:
    """Evaluate PPE compliance for detected persons.
    
    Returns dict with person count, helmet/vest presence, and individual worker compliance.
    """
    persons = [d for d in detections if d.label == "person"]
    helmets = [d for d in detections if d.label in {"helmet", "hardhat"}]
    vests = [d for d in detections if d.label in {"vest", "safety vest"}]
    
    has_helmet = len(helmets) > 0
    has_vest = len(vests) > 0
    
    # Calculate compliance: if persons exist, check if PPE count matches
    if len(persons) == 0:
        ppe_ok = True  # No persons, so compliant by default
        compliance_ratio = 1.0
    else:
        # Check if we have at least one helmet and vest per person
        helmet_coverage = len(helmets) / len(persons)
        vest_coverage = len(vests) / len(persons)
        compliance_ratio = min(1.0, (helmet_coverage + vest_coverage) / 2.0)
        ppe_ok = helmet_coverage >= 1.0 and vest_coverage >= 1.0
    
    return {
        "person_count": len(persons),
        "helmet_count": len(helmets),
        "vest_count": len(vests),
        "helmet_present": has_helmet,
        "vest_present": has_vest,
        "ppe_ok": ppe_ok,
        "compliance_ratio": round(compliance_ratio, 2),
    }


def build_alerts(ppe_status: dict, zone_violation: bool) -> List[str]:
    alerts: List[str] = []
    person_count = ppe_status.get("person_count", 0)
    
    if person_count > 0:
        helmet_count = ppe_status.get("helmet_count", 0)
        vest_count = ppe_status.get("vest_count", 0)
        
        # Check PPE detection capability
        if helmet_count == 0 and vest_count == 0:
            alerts.append(f"⚠️ {person_count} worker(s) detected - PPE detection not available")
            alerts.append("Note: YOLOv8n cannot detect helmets/vests. Use PPE-specific model for accurate PPE detection.")
        elif not ppe_status.get("ppe_ok", False):
            missing = []
            if helmet_count < person_count:
                shortage = person_count - helmet_count
                missing.append(f"helmet (need {shortage} more)")
            if vest_count < person_count:
                shortage = person_count - vest_count
                missing.append(f"vest (need {shortage} more)")
            
            if missing:
                alerts.append(f"⚠️ PPE compliance issue: {', '.join(missing)}")
                alerts.append(f"Workers: {person_count}, Compliance: {ppe_status.get('compliance_ratio', 0)*100:.0f}%")
        else:
            alerts.append(f"✅ PPE compliant: {person_count} worker(s) properly equipped")
    
    if zone_violation:
        alerts.append("⚠️ Danger zone violation detected")
    
    if not alerts:
        alerts.append("✅ All clear - no workers detected")
    
    return alerts


def emit_alerts(alerts: Iterable[str]) -> None:
    for msg in alerts:
        print(f"[ALERT] {msg}")
