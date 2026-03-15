"""
Face-based employee matching (optional).
Uses face_recognition if available, otherwise disables itself.
"""

import os
import logging
from typing import Dict, List, Tuple

import cv2

from config import (
    FACE_MATCH_ENABLED,
    FACE_MATCH_THRESHOLD,
    FACE_MATCH_EVERY_N_FRAMES,
)

logger = logging.getLogger(__name__)


class FaceMatcher:
    def __init__(self, employee_store):
        self.employee_store = employee_store
        self.enabled = FACE_MATCH_ENABLED and self._has_face_recognition()
        self.known_encodings = []  # list of (employee_id, encoding)

        if self.enabled:
            self._load_employee_faces()
        else:
            logger.info("Face matching disabled (face_recognition not available).")

    def _has_face_recognition(self) -> bool:
        try:
            import face_recognition  # noqa: F401
            return True
        except Exception:
            return False

    def reload(self):
        if self.enabled:
            self._load_employee_faces()

    def _load_employee_faces(self):
        try:
            import face_recognition
        except Exception:
            self.enabled = False
            return

        self.known_encodings = []
        for emp in self.employee_store.list_employees():
            photo_path = emp.get("photo")
            if not photo_path:
                continue
            if not os.path.isabs(photo_path):
                photo_path = os.path.join(os.getcwd(), photo_path)
            if not os.path.exists(photo_path):
                continue
            try:
                img = face_recognition.load_image_file(photo_path)
                locs = face_recognition.face_locations(img)
                if not locs:
                    continue
                encs = face_recognition.face_encodings(img, locs)
                for enc in encs[:1]:
                    self.known_encodings.append((str(emp.get("id")), enc))
            except Exception as e:
                logger.warning(f"Face encoding failed for {photo_path}: {e}")

        logger.info(f"Loaded {len(self.known_encodings)} employee face encodings")

    def match(self, frame) -> List[Dict]:
        """
        Return list of matches:
        {employee_id, bbox, confidence}
        """
        if not self.enabled or not self.known_encodings:
            return []

        try:
            import face_recognition
        except Exception:
            return []

        # face_recognition expects RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb)
        if not face_locations:
            return []

        face_encodings = face_recognition.face_encodings(rgb, face_locations)
        matches = []
        for loc, enc in zip(face_locations, face_encodings):
            # Compute distance to all known faces
            dists = face_recognition.face_distance([e[1] for e in self.known_encodings], enc)
            if len(dists) == 0:
                continue
            best_idx = int(dists.argmin())
            best_dist = float(dists[best_idx])
            if best_dist <= FACE_MATCH_THRESHOLD:
                emp_id = self.known_encodings[best_idx][0]
                top, right, bottom, left = loc
                matches.append({
                    "employee_id": emp_id,
                    "bbox": [left, top, right, bottom],
                    "confidence": round(1.0 - best_dist, 3)
                })

        return matches


def associate_face_to_worker(face_bbox, worker_bbox) -> bool:
    """Simple containment check: face center inside worker box."""
    fx1, fy1, fx2, fy2 = face_bbox
    wx1, wy1, wx2, wy2 = worker_bbox
    cx = (fx1 + fx2) / 2
    cy = (fy1 + fy2) / 2
    return wx1 <= cx <= wx2 and wy1 <= cy <= wy2
