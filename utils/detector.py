"""
PPE Detection Module
Uses YOLOv8/v11 for detecting persons and PPE items.
- If a custom PPE model is loaded, uses its classes directly
- If using base COCO model, applies CV heuristics for PPE detection
Supports GPU acceleration (CUDA).
"""

import cv2
import numpy as np
import time
import os
import logging
from datetime import datetime
from config import (
    CLASSES, PPE_CLASS_ALIASES, DETECTION_CONFIDENCE, PERSON_CONFIDENCE,
    IOU_THRESHOLD, MODEL_PATH, CUSTOM_MODEL_PATH, FORCE_CPU,
    CLASS_CONF_THRESHOLDS,
    BASE_PERSON_FALLBACK, BASE_PERSON_CONF,
    ENABLE_HEURISTIC_PPE, HEURISTIC_WITH_CUSTOM_MODEL,
    HELMET_HSV_RANGES, VEST_HSV_RANGES, GLOVES_HSV_RANGES,
    HELMET_MIN_COVERAGE, VEST_MIN_COVERAGE, GLOVES_MIN_COVERAGE
)

logger = logging.getLogger(__name__)


class PPEDetector:
    """
    Core PPE detection engine using YOLO.
    Supports custom PPE models and falls back to COCO person + heuristic PPE.
    Automatically uses GPU if available.
    """

    def __init__(self, model_path=None, confidence=DETECTION_CONFIDENCE):
        self.confidence = confidence
        self.model = None
        self.model_path = model_path or MODEL_PATH
        self.demo_mode = False
        self.using_custom_model = False
        self.classes = CLASSES
        self.device = "cpu"
        self.model_class_names = {}
        self.base_model = None
        self._load_model()

    def _load_model(self):
        """Load YOLO model with GPU support."""
        try:
            from ultralytics import YOLO

            # Select device FIRST
            self.device = self._select_device()
            logger.info(f"Selected inference device: {self.device}")

            # Try custom PPE model first
            if os.path.exists(CUSTOM_MODEL_PATH):
                logger.info(f"Loading custom PPE model: {CUSTOM_MODEL_PATH}")
                self.model = YOLO(CUSTOM_MODEL_PATH)
                self.using_custom_model = True
                self.demo_mode = False

            # Fall back to standard YOLOv8
            elif os.path.exists(self.model_path):
                logger.info(f"Loading base model: {self.model_path}")
                self.model = YOLO(self.model_path)
                self.using_custom_model = False
                self.demo_mode = False

            else:
                # Download YOLOv8n automatically
                logger.info("Downloading YOLOv8n model...")
                os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
                self.model = YOLO("yolov8n.pt")
                self.using_custom_model = False
                self.demo_mode = False
                import shutil
                if os.path.exists("yolov8n.pt") and self.model_path != "yolov8n.pt":
                    try:
                        shutil.move("yolov8n.pt", self.model_path)
                    except Exception:
                        pass

            # Move model to GPU
            if self.model and self.device != "cpu":
                try:
                    self.model.to(self.device)
                    logger.info(f"Model loaded on {self.device}")
                except Exception as e:
                    logger.warning(f"Could not move model to {self.device}: {e}")
                    self.device = "cpu"

            # Log model classes
            if self.model and hasattr(self.model, 'names'):
                self.model_class_names = self.model.names
                logger.info(f"Model classes: {self.model_class_names}")

                if not self.using_custom_model:
                    logger.info("Using base COCO model — person detection + heuristic PPE")
                else:
                    # Log the class mapping
                    mapped = {}
                    for cid, cname in self.model_class_names.items():
                        our_name = PPE_CLASS_ALIASES.get(cname, PPE_CLASS_ALIASES.get(cname.lower(), cname))
                        mapped[cid] = f"{cname} -> {our_name}"
                    logger.info(f"Class mapping: {mapped}")

            # Optional: load a base model for person fallback
            if self.using_custom_model and BASE_PERSON_FALLBACK:
                try:
                    base_path = self.model_path
                    if not os.path.exists(base_path):
                        logger.info("Downloading base model for person fallback...")
                        self.base_model = YOLO("yolov8n.pt")
                    else:
                        self.base_model = YOLO(base_path)
                    if self.device != "cpu":
                        self.base_model.to(self.device)
                    logger.info("Base person fallback model loaded")
                except Exception as e:
                    logger.warning(f"Base person fallback not available: {e}")
                    self.base_model = None

        except Exception as e:
            logger.warning(f"Could not load YOLO model: {e}. Running in DEMO mode.")
            self.demo_mode = True

    def _select_device(self):
        """Pick best available device for inference."""
        if FORCE_CPU:
            logger.info("Forced CPU mode (FORCE_CPU=True)")
            return "cpu"
        try:
            import torch
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                gpu_mem = torch.cuda.get_device_properties(0).total_mem / (1024**3)
                logger.info(f"GPU detected: {gpu_name} ({gpu_mem:.1f} GB)")
                return "cuda:0"
            else:
                logger.info("CUDA not available — using CPU")
        except ImportError:
            logger.info("PyTorch not found — using CPU")
        except Exception as e:
            logger.warning(f"GPU detection error: {e}")
        return "cpu"

    def detect(self, frame):
        """
        Run PPE detection on a frame.
        Returns list of detections: {bbox, confidence, class_id, class_name}
        """
        if self.demo_mode:
            return self._demo_detections(frame)

        try:
            results = self.model(
                frame,
                conf=self.confidence,
                iou=IOU_THRESHOLD,
                verbose=False,
                device=self.device
            )

            detections = []
            for result in results:
                boxes = result.boxes
                if boxes is None:
                    continue
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])

                    # Map to our class names
                    cls_name = self._get_class_name(cls_id, result.names)

                    # Skip unknown/irrelevant classes
                    if cls_name in ("unknown", "safety_cone", "machinery", "vehicle"):
                        continue

                    # Per-class confidence filtering
                    min_conf = CLASS_CONF_THRESHOLDS.get(cls_name, self.confidence)
                    if conf < min_conf:
                        continue

                    detections.append({
                        "bbox": [x1, y1, x2, y2],
                        "confidence": conf,
                        "class_id": cls_id,
                        "class_name": cls_name
                    })

            # If custom model misses people, use base model for person-only detection
            if self.using_custom_model and BASE_PERSON_FALLBACK and self.base_model:
                person_count = sum(1 for d in detections if d["class_name"] == "person")
                if person_count == 0:
                    try:
                        base_results = self.base_model(
                            frame,
                            conf=BASE_PERSON_CONF,
                            iou=IOU_THRESHOLD,
                            verbose=False,
                            device=self.device
                        )
                        for result in base_results:
                            boxes = result.boxes
                            if boxes is None:
                                continue
                            for box in boxes:
                                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                                conf = float(box.conf[0])
                                cls_id = int(box.cls[0])
                                name = result.names.get(cls_id, "")
                                if name != "person":
                                    continue
                                if conf < BASE_PERSON_CONF:
                                    continue
                                detections.append({
                                    "bbox": [x1, y1, x2, y2],
                                    "confidence": conf,
                                    "class_id": 0,
                                    "class_name": "person"
                                })
                    except Exception:
                        pass

            # Apply heuristic PPE detection (fallback)
            if ENABLE_HEURISTIC_PPE and (not self.using_custom_model or HEURISTIC_WITH_CUSTOM_MODEL):
                person_dets = [d for d in detections if d["class_name"] == "person"]
                ppe_dets = [d for d in detections if d["class_name"] != "person"]
                extra = self._heuristic_ppe_detection(frame, person_dets, ppe_dets)
                detections.extend(extra)

            return detections

        except Exception as e:
            logger.error(f"Detection error: {e}")
            return self._demo_detections(frame)

    def _get_class_name(self, cls_id, model_names):
        """
        Map YOLO class ID to our PPE class name.
        Uses flexible alias matching for any PPE model.
        """
        if model_names and cls_id in model_names:
            raw_name = model_names[cls_id]
            # Try exact match first
            if raw_name in PPE_CLASS_ALIASES:
                return PPE_CLASS_ALIASES[raw_name]
            # Try case-insensitive
            lower = raw_name.lower().strip()
            if lower in PPE_CLASS_ALIASES:
                return PPE_CLASS_ALIASES[lower]
            # Try partial match
            for alias_key, alias_val in PPE_CLASS_ALIASES.items():
                if alias_key.lower() in lower or lower in alias_key.lower():
                    return alias_val
            # COCO person class
            if raw_name == "person":
                return "person"
            logger.debug(f"Unmapped class: {cls_id}={raw_name}")
            return "unknown"

        # Fallback to our config classes
        if cls_id in self.classes:
            return self.classes[cls_id]

        return "unknown"

    def _iou(self, a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        inter_w = max(0, min(ax2, bx2) - max(ax1, bx1))
        inter_h = max(0, min(ay2, by2) - max(ay1, by1))
        inter = inter_w * inter_h
        if inter == 0:
            return 0.0
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        return inter / float(area_a + area_b - inter)

    def _ppe_present_for_person(self, person_bbox, ppe_dets, class_set):
        for d in ppe_dets:
            if d["class_name"] in class_set:
                if self._iou(person_bbox, d["bbox"]) > 0.1:
                    return True
        return False

    def _heuristic_ppe_detection(self, frame, person_detections, existing_ppe):
        """
        Use computer vision heuristics (color analysis) to detect PPE
        on detected persons. Works when using generic COCO model.

        Detects:
        - Helmets: bright/colored objects in head region (top 25%)
        - Safety Vests: fluorescent colors in torso region (25%-65%)
        """
        ppe_detections = []
        if not person_detections:
            return ppe_detections

        # Convert frame to HSV once
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h_frame, w_frame = frame.shape[:2]

        for person in person_detections:
            px1, py1, px2, py2 = person["bbox"]
            pw = px2 - px1
            ph = py2 - py1

            if pw < 20 or ph < 30:
                continue  # Too small

            helmet_present = self._ppe_present_for_person(
                person["bbox"], existing_ppe, {"helmet", "no_helmet"}
            )
            vest_present = self._ppe_present_for_person(
                person["bbox"], existing_ppe, {"safety_vest", "no_vest"}
            )
            gloves_present = self._ppe_present_for_person(
                person["bbox"], existing_ppe, {"gloves", "no_gloves"}
            )

            # ── Helmet Detection (top 25% of person) ──
            head_y1 = max(0, py1 - int(ph * 0.05))  # Slightly above person box
            head_y2 = min(h_frame, py1 + int(ph * 0.25))
            head_x1 = max(0, px1)
            head_x2 = min(w_frame, px2)

            if head_y2 > head_y1 and head_x2 > head_x1 and not helmet_present:
                head_roi = hsv[head_y1:head_y2, head_x1:head_x2]
                helmet_found, helmet_coverage = self._detect_colored_object(
                    head_roi, HELMET_HSV_RANGES, HELMET_MIN_COVERAGE
                )

                if helmet_found:
                    # Confidence based on coverage (more coverage = higher confidence)
                    confidence = min(0.90, 0.60 + helmet_coverage * 1.5)
                    ppe_detections.append({
                        "bbox": [head_x1, head_y1, head_x2, head_y2],
                        "confidence": confidence,
                        "class_id": 1,
                        "class_name": "helmet"
                    })
                else:
                    # No helmet color detected
                    ppe_detections.append({
                        "bbox": [head_x1, head_y1, head_x2, head_y2],
                        "confidence": 0.70,
                        "class_id": 2,
                        "class_name": "no_helmet"
                    })

            # ── Vest Detection (25%-65% of person = torso) ──
            vest_y1 = max(0, py1 + int(ph * 0.25))
            vest_y2 = min(h_frame, py1 + int(ph * 0.65))
            vest_x1 = max(0, px1 + int(pw * 0.1))
            vest_x2 = min(w_frame, px2 - int(pw * 0.1))

            if vest_y2 > vest_y1 and vest_x2 > vest_x1 and not vest_present:
                torso_roi = hsv[vest_y1:vest_y2, vest_x1:vest_x2]
                vest_found, vest_coverage = self._detect_colored_object(
                    torso_roi, VEST_HSV_RANGES, VEST_MIN_COVERAGE
                )

                if vest_found:
                    # Confidence based on coverage
                    confidence = min(0.90, 0.65 + vest_coverage * 1.2)
                    ppe_detections.append({
                        "bbox": [vest_x1, vest_y1, vest_x2, vest_y2],
                        "confidence": confidence,
                        "class_id": 3,
                        "class_name": "safety_vest"
                    })
                else:
                    ppe_detections.append({
                        "bbox": [vest_x1, vest_y1, vest_x2, vest_y2],
                        "confidence": 0.72,
                        "class_id": 4,
                        "class_name": "no_vest"
                    })

            # ── Gloves Detection (hand regions = lower sides of person) ──
            # Detect gloves on hands (typically lower portion and sides)
            hands_y1 = max(0, py1 + int(ph * 0.55))  # Below torso
            hands_y2 = min(h_frame, py1 + int(ph * 0.95))  # Above feet
            
            # Left hand (left third of person)
            left_x1 = max(0, px1)
            left_x2 = min(w_frame, px1 + int(pw * 0.35))
            
            # Right hand (right third of person)
            right_x1 = max(0, px2 - int(pw * 0.35))
            right_x2 = min(w_frame, px2)
            
            glove_found = False

            if gloves_present:
                continue
            
            # Check left hand
            if hands_y2 > hands_y1 and left_x2 > left_x1:
                left_hand_roi = hsv[hands_y1:hands_y2, left_x1:left_x2]
                left_glove_found, left_coverage = self._detect_colored_object(
                    left_hand_roi, GLOVES_HSV_RANGES, GLOVES_MIN_COVERAGE
                )
                if left_glove_found:
                    glove_found = True
            
            # Check right hand
            if not glove_found and hands_y2 > hands_y1 and right_x2 > right_x1:
                right_hand_roi = hsv[hands_y1:hands_y2, right_x1:right_x2]
                right_glove_found, right_coverage = self._detect_colored_object(
                    right_hand_roi, GLOVES_HSV_RANGES, GLOVES_MIN_COVERAGE
                )
                glove_found = right_glove_found
            
            if glove_found:
                # Create a bbox covering both hands
                glove_bbox = [left_x1, hands_y1, right_x2, hands_y2]
                # Higher confidence for detected gloves
                ppe_detections.append({
                    "bbox": glove_bbox,
                    "confidence": 0.78,
                    "class_id": 5,
                    "class_name": "gloves"
                })
            else:
                # No gloves detected in hand regions
                glove_bbox = [left_x1, hands_y1, right_x2, hands_y2]
                ppe_detections.append({
                    "bbox": glove_bbox,
                    "confidence": 0.68,
                    "class_id": 6,
                    "class_name": "no_gloves"
                })

        return ppe_detections

    def _detect_colored_object(self, hsv_roi, color_ranges, min_coverage):
        """
        Check if a region contains enough pixels of specified HSV colors.
        Uses morphological filtering to reduce noise.
        Returns (found: bool, coverage: float).
        """
        if hsv_roi.size == 0:
            return False, 0.0

        total_pixels = hsv_roi.shape[0] * hsv_roi.shape[1]
        if total_pixels == 0:
            return False, 0.0

        combined_mask = np.zeros(hsv_roi.shape[:2], dtype=np.uint8)

        for color_range in color_ranges:
            lower = np.array(color_range["lower"], dtype=np.uint8)
            upper = np.array(color_range["upper"], dtype=np.uint8)
            mask = cv2.inRange(hsv_roi, lower, upper)
            combined_mask = cv2.bitwise_or(combined_mask, mask)

        # Apply aggressive morphological operations to clean up noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel, iterations=2)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # Remove very small isolated regions (noise)
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            large_contours = [c for c in contours if cv2.contourArea(c) > max(1, total_pixels * 0.02)]
            if large_contours:
                combined_mask = np.zeros(hsv_roi.shape[:2], dtype=np.uint8)
                cv2.drawContours(combined_mask, large_contours, -1, 255, -1)

        coverage = np.count_nonzero(combined_mask) / total_pixels
        return coverage >= min_coverage, coverage

    def _demo_detections(self, frame):
        """
        Generate synthetic detections for demo/testing purposes.
        Simulates workers with varying PPE compliance.
        """
        h, w = frame.shape[:2]
        detections = []

        t = time.time()
        workers = [
            {"x": int(w * 0.2), "y": int(h * 0.15), "has_helmet": True, "has_vest": True, "has_gloves": False},
            {"x": int(w * 0.55), "y": int(h * 0.1), "has_helmet": False, "has_vest": True, "has_gloves": True},
            {"x": int(w * 0.78), "y": int(h * 0.2), "has_helmet": True, "has_vest": False, "has_gloves": False},
        ]

        for i, worker in enumerate(workers):
            jx = int(np.sin(t * 0.5 + i) * 15)
            jy = int(np.cos(t * 0.3 + i) * 8)
            x, y = worker["x"] + jx, worker["y"] + jy
            pw, ph = int(w * 0.12), int(h * 0.55)

            detections.append({
                "bbox": [x, y, x + pw, y + ph],
                "confidence": 0.92,
                "class_id": 0,
                "class_name": "person"
            })

            hx, hy = x + pw // 4, y
            hbox = [hx, hy, hx + pw // 2, hy + ph // 5]
            if worker["has_helmet"]:
                detections.append({"bbox": hbox, "confidence": 0.88, "class_id": 1, "class_name": "helmet"})
            else:
                detections.append({"bbox": hbox, "confidence": 0.85, "class_id": 2, "class_name": "no_helmet"})

            vx, vy = x + pw // 6, y + ph // 4
            vbox = [vx, vy, vx + int(pw * 0.7), vy + ph // 3]
            if worker["has_vest"]:
                detections.append({"bbox": vbox, "confidence": 0.82, "class_id": 3, "class_name": "safety_vest"})
            else:
                detections.append({"bbox": vbox, "confidence": 0.80, "class_id": 4, "class_name": "no_vest"})

            has_gloves_now = worker["has_gloves"] ^ (int(t / 8) % 2 == 1 and i == 0)
            gx, gy = x, y + int(ph * 0.5)
            gbox = [gx, gy, gx + pw // 3, gy + ph // 6]
            if has_gloves_now:
                detections.append({"bbox": gbox, "confidence": 0.79, "class_id": 5, "class_name": "gloves"})
            else:
                detections.append({"bbox": gbox, "confidence": 0.77, "class_id": 6, "class_name": "no_gloves"})

        return detections
