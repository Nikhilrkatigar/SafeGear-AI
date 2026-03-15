"""
Worker Tracking Module using DeepSORT
Tracks individual workers across video frames
"""

import numpy as np
import logging
import time
from config import MAX_AGE, N_INIT, MAX_IOU_DISTANCE

logger = logging.getLogger(__name__)


class WorkerTracker:
    """
    Worker tracker using DeepSORT for multi-object tracking.
    Falls back to a simple IOU tracker if DeepSORT unavailable.
    """

    def __init__(self):
        self.tracker = None
        self.use_deepsort = False
        self._init_tracker()

    def _init_tracker(self):
        """Initialize DeepSORT tracker."""
        try:
            from deep_sort_realtime.deepsort_tracker import DeepSort
            self.tracker = DeepSort(
                max_age=MAX_AGE,
                n_init=N_INIT,
                max_iou_distance=MAX_IOU_DISTANCE,
                embedder="mobilenet",
                half=True,
                bgr=True,
                embedder_gpu=False
            )
            self.use_deepsort = True
            logger.info("DeepSORT tracker initialized")
        except Exception as e:
            logger.warning(f"DeepSORT unavailable: {e}. Using simple IOU tracker.")
            self.tracker = SimpleIOUTracker()
            self.use_deepsort = False

    def update(self, detections, frame):
        """
        Update tracker with new detections.
        Returns list of tracked objects with IDs.
        """
        # Filter only person detections for tracking
        person_detections = [d for d in detections if d["class_name"] == "person"]

        if not person_detections:
            return []

        if self.use_deepsort:
            return self._update_deepsort(person_detections, frame)
        else:
            return self.tracker.update(person_detections)

    def _update_deepsort(self, person_detections, frame):
        """Update DeepSORT tracker."""
        try:
            raw = []
            for det in person_detections:
                x1, y1, x2, y2 = det["bbox"]
                conf = det["confidence"]
                # DeepSORT expects [left, top, width, height]
                raw.append(([x1, y1, x2 - x1, y2 - y1], conf, "person"))

            tracks = self.tracker.update_tracks(raw, frame=frame)

            tracked = []
            for track in tracks:
                if not track.is_confirmed():
                    continue
                track_id = track.track_id
                ltrb = track.to_ltrb()
                x1, y1, x2, y2 = map(int, ltrb)
                tracked.append({
                    "track_id": track_id,
                    "bbox": [x1, y1, x2, y2],
                    "class_name": "person"
                })

            return tracked

        except Exception as e:
            logger.error(f"DeepSORT update error: {e}")
            return self.tracker.update(person_detections) if hasattr(self.tracker, 'update') else []


class SimpleIOUTracker:
    """
    Lightweight IOU-based tracker as fallback.
    Assigns consistent IDs to workers using bounding box overlap.
    """

    def __init__(self):
        self.tracks = {}
        self.next_id = 1
        self.max_age = MAX_AGE
        self.iou_threshold = 0.3

    def update(self, person_detections):
        """Update tracks and return list with track IDs."""
        if not person_detections:
            # Age out tracks
            for tid in list(self.tracks.keys()):
                self.tracks[tid]["age"] += 1
                if self.tracks[tid]["age"] > self.max_age:
                    del self.tracks[tid]
            return []

        # Match new detections to existing tracks
        new_bboxes = [d["bbox"] for d in person_detections]
        matched = {}
        unmatched_tracks = set(self.tracks.keys())

        for i, bbox in enumerate(new_bboxes):
            best_iou = self.iou_threshold
            best_tid = None

            for tid in unmatched_tracks:
                iou = self._iou(bbox, self.tracks[tid]["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_tid = tid

            if best_tid is not None:
                matched[i] = best_tid
                unmatched_tracks.discard(best_tid)

        # Update matched tracks
        for i, bbox in enumerate(new_bboxes):
            if i in matched:
                tid = matched[i]
                self.tracks[tid]["bbox"] = bbox
                self.tracks[tid]["age"] = 0
            else:
                # New track
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {"bbox": bbox, "age": 0}

        # Age out unmatched
        for tid in list(unmatched_tracks):
            self.tracks[tid]["age"] += 1
            if self.tracks[tid]["age"] > self.max_age:
                del self.tracks[tid]

        # Build output
        result = []
        for i, bbox in enumerate(new_bboxes):
            tid = matched.get(i)
            if tid is None:
                # Find the newly created track
                for track_id, track in self.tracks.items():
                    if track["bbox"] == bbox and track["age"] == 0:
                        tid = track_id
                        break

            if tid:
                result.append({
                    "track_id": tid,
                    "bbox": bbox,
                    "class_name": "person"
                })

        return result

    def _iou(self, boxA, boxB):
        """Calculate Intersection over Union between two bounding boxes."""
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        interArea = max(0, xB - xA) * max(0, yB - yA)
        if interArea == 0:
            return 0.0

        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        unionArea = boxAArea + boxBArea - interArea

        return interArea / float(unionArea) if unionArea > 0 else 0.0
