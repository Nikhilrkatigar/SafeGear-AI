"""
Violation Detection Module
Determines PPE compliance for each tracked worker
"""

import numpy as np
import time
import logging
from datetime import datetime
from config import *

logger = logging.getLogger(__name__)


def compute_iou(boxA, boxB):
    """Compute IOU between two boxes [x1,y1,x2,y2]."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / float(areaA + areaB - inter)


def bbox_overlap_x(boxA, boxB, threshold=0.3):
    """Check if two boxes overlap horizontally."""
    xA = max(boxA[0], boxB[0])
    xB = min(boxA[2], boxB[2])
    overlap = max(0, xB - xA)
    widthA = boxA[2] - boxA[0]
    widthB = boxB[2] - boxB[0]
    return overlap / min(widthA, widthB) > threshold if min(widthA, widthB) > 0 else False


def is_ppe_associated_with_worker(worker_bbox, ppe_bbox, ppe_class):
    """
    Determine if a PPE item belongs to a specific worker.
    Uses IOU and positional logic.
    """
    iou = compute_iou(worker_bbox, ppe_bbox)
    if iou > 0.1:
        return True

    # Check if PPE is within horizontal bounds of worker
    worker_center_x = (worker_bbox[0] + worker_bbox[2]) / 2
    ppe_center_x = (ppe_bbox[0] + ppe_bbox[2]) / 2
    worker_width = worker_bbox[2] - worker_bbox[0]

    if abs(worker_center_x - ppe_center_x) > worker_width * 0.8:
        return False

    # Vertical position check based on PPE type
    worker_top = worker_bbox[1]
    worker_bottom = worker_bbox[3]
    worker_height = worker_bottom - worker_top
    ppe_center_y = (ppe_bbox[1] + ppe_bbox[3]) / 2

    if ppe_class in ["helmet", "no_helmet"]:
        # Helmet should be in top 30% of person
        return ppe_center_y < worker_top + worker_height * 0.35

    elif ppe_class in ["safety_vest", "no_vest"]:
        # Vest in middle 50%
        return (worker_top + worker_height * 0.2 < ppe_center_y <
                worker_top + worker_height * 0.75)

    elif ppe_class in ["gloves", "no_gloves"]:
        # Gloves in lower half
        return ppe_center_y > worker_top + worker_height * 0.45

    elif ppe_class in ["safety_boots", "no_boots"]:
        # Boots in bottom 20%
        return ppe_center_y > worker_top + worker_height * 0.75

    return iou > 0.05


class ViolationDetector:
    """
    Associates PPE detections with tracked workers
    and determines compliance status.
    """

    def __init__(self):
        self.worker_history = {}  # track_id -> history
        self.violation_log = []
        self.alert_cooldown = {}

    def analyze(self, tracked_workers, all_detections, frame_id=None):
        """
        Analyze PPE compliance for each tracked worker.

        Args:
            tracked_workers: List of tracked worker dicts with track_id and bbox
            all_detections: All YOLO detections including PPE items
            frame_id: Optional frame identifier

        Returns:
            List of worker status dicts
        """
        ppe_detections = [d for d in all_detections if d["class_name"] != "person"]
        results = []

        for worker in tracked_workers:
            track_id = worker["track_id"]
            worker_bbox = worker["bbox"]

            # Find PPE items associated with this worker
            worker_ppe = {}
            for ppe_det in ppe_detections:
                ppe_class = ppe_det["class_name"]
                if is_ppe_associated_with_worker(worker_bbox, ppe_det["bbox"], ppe_class):
                    # Store with confidence
                    base_type = self._get_ppe_type(ppe_class)
                    if base_type:
                        if base_type not in worker_ppe or ppe_det["confidence"] > worker_ppe[base_type]["confidence"]:
                            worker_ppe[base_type] = {
                                "class": ppe_class,
                                "confidence": ppe_det["confidence"],
                                "bbox": ppe_det["bbox"]
                            }

            # Determine violations
            violations = []
            ppe_status = {}

            for ppe_type in ["helmet", "vest", "gloves"]:
                if ppe_type in worker_ppe:
                    detected_class = worker_ppe[ppe_type]["class"]
                    if detected_class in VIOLATION_CLASSES:
                        violations.append(VIOLATION_LABELS.get(detected_class, detected_class))
                        ppe_status[ppe_type] = "MISSING"
                    else:
                        ppe_status[ppe_type] = "OK"
                else:
                    # Not detected
                    if ASSUME_MISSING_IF_UNDETECTED:
                        # Treat missing detections as violations (strict mode)
                        missing_label = {
                            "helmet": "No Helmet",
                            "vest": "No Safety Vest",
                            "gloves": "No Gloves"
                        }.get(ppe_type, f"No {ppe_type}")
                        violations.append(missing_label)
                        ppe_status[ppe_type] = "MISSING"
                    else:
                        ppe_status[ppe_type] = "UNDETECTED"

            # Overall status
            is_violation = len(violations) > 0
            status = "VIOLATION" if is_violation else "SAFE"

            # Update history
            if track_id not in self.worker_history:
                self.worker_history[track_id] = {
                    "first_seen": datetime.now().isoformat(),
                    "total_frames": 0,
                    "violation_frames": 0,
                    "violations": set()
                }

            hist = self.worker_history[track_id]
            hist["total_frames"] += 1
            if is_violation:
                hist["violation_frames"] += 1
                for v in violations:
                    hist["violations"].add(v)

            compliance_rate = (
                (hist["total_frames"] - hist["violation_frames"]) / hist["total_frames"] * 100
                if hist["total_frames"] > 0 else 100
            )

            worker_result = {
                "track_id": track_id,
                "bbox": worker_bbox,
                "status": status,
                "violations": violations,
                "ppe_status": ppe_status,
                "compliance_rate": round(compliance_rate, 1),
                "associated_ppe": worker_ppe,
                "timestamp": datetime.now().isoformat()
            }

            results.append(worker_result)

            # Log violation if new alert needed
            if is_violation:
                self._maybe_log_violation(track_id, violations, frame_id)

        return results

    def _get_ppe_type(self, class_name):
        """Map class name to PPE type category."""
        mapping = {
            "helmet": "helmet", "no_helmet": "helmet",
            "safety_vest": "vest", "no_vest": "vest",
            "gloves": "gloves", "no_gloves": "gloves",
            "safety_boots": "boots", "no_boots": "boots"
        }
        return mapping.get(class_name)

    def _maybe_log_violation(self, track_id, violations, frame_id):
        """Log violation with cooldown to avoid spam."""
        now = time.time()
        last_alert = self.alert_cooldown.get(track_id, 0)

        if now - last_alert > VIOLATION_ALERT_COOLDOWN:
            self.alert_cooldown[track_id] = now
            entry = {
                "timestamp": datetime.now().isoformat(),
                "worker_id": track_id,
                "violations": violations,
                "frame_id": frame_id
            }
            self.violation_log.append(entry)

            # Keep log bounded
            if len(self.violation_log) > MAX_LOG_ENTRIES:
                self.violation_log = self.violation_log[-MAX_LOG_ENTRIES:]

            return entry
        return None

    def get_statistics(self):
        """Return current system statistics."""
        total_workers = len(self.worker_history)
        total_violations = sum(1 for h in self.worker_history.values()
                               if h["violation_frames"] > 0)
        recent_violations = [
            v for v in self.violation_log
            if (datetime.now() - datetime.fromisoformat(v["timestamp"])).seconds < STATS_WINDOW
        ]

        return {
            "total_workers_tracked": total_workers,
            "workers_with_violations": total_violations,
            "compliance_rate": (
                round((total_workers - total_violations) / total_workers * 100, 1)
                if total_workers > 0 else 100
            ),
            "recent_violations_count": len(recent_violations),
            "violation_log": self.violation_log[-50:]  # Last 50 entries
        }
