"""
Visualization Utilities
Draws bounding boxes, labels, status overlays on frames
"""

import cv2
import numpy as np
from config import COLORS


def draw_worker(frame, worker_result, risk_score=None, risk_label=None):
    """Draw worker bounding box with status label and AI risk indicator."""
    x1, y1, x2, y2 = worker_result["bbox"]
    status = worker_result["status"]
    track_id = worker_result["track_id"]
    violations = worker_result.get("violations", [])
    compliance = worker_result.get("compliance_rate", 100)

    # Box color
    color = COLORS.get(status, (200, 200, 200))

    # Draw bounding box (thick)
    thickness = 3 if status == "VIOLATION" else 2
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    # Status banner background (taller if showing risk)
    banner_h = 26 if risk_score is None else 50
    cv2.rectangle(frame, (x1, y1 - banner_h), (x2, y1), color, -1)

    # Worker ID + status text
    label = f"W#{track_id} | {status} | {compliance}%"
    cv2.putText(frame, label, (x1 + 4, y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    
    # Add AI risk score if available
    if risk_score is not None and risk_label is not None:
        risk_text = f"Risk: {risk_score:.0f}% {risk_label}"
        cv2.putText(frame, risk_text, (x1 + 4, y1 - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # Violations list below box
    if violations:
        for i, v in enumerate(violations):
            y_pos = y2 + 20 + i * 20
            cv2.putText(frame, f"⚠ {v}", (x1, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)

    # PPE status icons
    _draw_ppe_icons(frame, worker_result, x2, y1)


def _draw_ppe_icons(frame, worker_result, x2, y1):
    """Draw small PPE status icons to the right of worker box."""
    ppe_status = worker_result.get("ppe_status", {})
    icons = {
        "helmet": "H",
        "vest": "V",
        "gloves": "G"
    }
    for i, (ppe_type, symbol) in enumerate(icons.items()):
        status = ppe_status.get(ppe_type, "UNDETECTED")
        color = (0, 200, 0) if status == "OK" else (0, 0, 220) if status == "MISSING" else (150, 150, 150)
        ix, iy = x2 + 5, y1 + 5 + i * 25
        cv2.circle(frame, (ix + 10, iy + 10), 10, color, -1)
        cv2.putText(frame, symbol, (ix + 6, iy + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)


def draw_hud(frame, stats, fps, frame_num, mode="LIVE"):
    """Draw heads-up display overlay on frame."""
    # HUD is hidden per user request.
    return frame


def draw_alert_banner(frame, message):
    """Draw a flashing alert banner for violations."""
    # Alert banner is hidden per user request.
    return frame


def encode_frame_to_jpeg(frame, quality=85):
    """Encode frame to JPEG bytes for streaming."""
    _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buffer.tobytes()
