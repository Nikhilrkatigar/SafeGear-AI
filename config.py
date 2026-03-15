# PPE Detection System Configuration

# ─────────────────────────────────────────
# Detection Classes
# Flexible mapping — the detector auto-maps model class names to these
# ─────────────────────────────────────────
PPE_CLASS_ALIASES = {
    # Helmet / Hardhat
    "helmet": "helmet",
    "hardhat": "helmet",
    "hard-hat": "helmet",
    "hard hat": "helmet",
    "head": "helmet",
    "safety helmet": "helmet",
    "Hardhat": "helmet",

    # No Helmet
    "no_helmet": "no_helmet",
    "no-helmet": "no_helmet",
    "no helmet": "no_helmet",
    "no-hardhat": "no_helmet",
    "no hardhat": "no_helmet",
    "NO-Hardhat": "no_helmet",

    # Safety Vest
    "safety_vest": "safety_vest",
    "safety vest": "safety_vest",
    "vest": "safety_vest",
    "safety-vest": "safety_vest",
    "hi-vis": "safety_vest",
    "high-vis": "safety_vest",
    "Safety Vest": "safety_vest",

    # No Vest
    "no_vest": "no_vest",
    "no-vest": "no_vest",
    "no vest": "no_vest",
    "no-safety vest": "no_vest",
    "NO-Safety Vest": "no_vest",

    # Gloves
    "gloves": "gloves",
    "glove": "gloves",
    "Gloves": "gloves",

    # No Gloves
    "no_gloves": "no_gloves",
    "no-gloves": "no_gloves",
    "no gloves": "no_gloves",

    # Safety Boots
    "safety_boots": "safety_boots",
    "safety boots": "safety_boots",
    "boots": "safety_boots",

    # No Boots
    "no_boots": "no_boots",
    "no-boots": "no_boots",
    "no boots": "no_boots",

    # Person
    "person": "person",
    "Person": "person",
    "worker": "person",
    "man": "person",
    "woman": "person",

    # Goggles / Mask (bonus PPE)
    "goggles": "goggles",
    "mask": "mask",
    "Mask": "mask",
    "Safety Cone": "safety_cone",
    "machinery": "machinery",
    "vehicle": "vehicle",
}

# Canonical class list
CLASSES = {
    0: "person",
    1: "helmet",
    2: "no_helmet",
    3: "safety_vest",
    4: "no_vest",
    5: "gloves",
    6: "no_gloves",
    7: "safety_boots",
    8: "no_boots",
}

# PPE Classes that indicate SAFE
SAFE_CLASSES = ["helmet", "safety_vest", "gloves", "safety_boots"]

# PPE Classes that indicate VIOLATION
VIOLATION_CLASSES = ["no_helmet", "no_vest", "no_gloves", "no_boots"]

# Violation Labels (human readable)
VIOLATION_LABELS = {
    "no_helmet": "No Helmet",
    "no_vest": "No Safety Vest",
    "no_gloves": "No Gloves",
    "no_boots": "No Safety Boots",
}

# Colors for bounding boxes (BGR)
COLORS = {
    "person": (255, 165, 0),       # Orange
    "helmet": (0, 255, 0),         # Green
    "no_helmet": (0, 0, 255),      # Red
    "safety_vest": (0, 255, 0),    # Green
    "no_vest": (0, 0, 255),        # Red
    "gloves": (0, 255, 0),         # Green
    "no_gloves": (0, 0, 255),      # Red
    "safety_boots": (0, 255, 0),   # Green
    "no_boots": (0, 0, 255),       # Red
    "goggles": (0, 255, 0),
    "mask": (0, 255, 0),
    "SAFE": (0, 200, 0),
    "VIOLATION": (0, 0, 220),
}

# ─────────────────────────────────────────
# Detection Thresholds
# ─────────────────────────────────────────
DETECTION_CONFIDENCE = 0.30       # Lower for better PPE recall
IOU_THRESHOLD = 0.40
PERSON_CONFIDENCE = 0.40          # Higher threshold for person detection

# Per-class confidence thresholds (override DETECTION_CONFIDENCE)
CLASS_CONF_THRESHOLDS = {
    "person": PERSON_CONFIDENCE,
    "helmet": 0.25,
    "no_helmet": 0.25,
    "safety_vest": 0.12,
    "no_vest": 0.12,
    "gloves": 0.18,
    "no_gloves": 0.18,
}

# Fallback person detection (use base COCO model if custom model misses people)
BASE_PERSON_FALLBACK = True
BASE_PERSON_CONF = 0.25

# ─────────────────────────────────────────
# GPU / Device Config
# ─────────────────────────────────────────
FORCE_CPU = False                 # Set True to force CPU even if GPU available

# Face Matching (optional)

# Snapshot / Timeline
SNAPSHOT_ON_FACE_VIOLATION = True
SNAPSHOT_COOLDOWN_SEC = 20
FACE_MATCH_RECENT_FRAMES = 30
VIOLATION_TIMELINE_MINUTES = 15
VIOLATION_TIMELINE_BUCKET_SEC = 60
FACE_MATCH_ENABLED = True
FACE_MATCH_THRESHOLD = 0.45      # Lower = stricter matching
FACE_MATCH_EVERY_N_FRAMES = 10   # Reduce CPU by matching every N frames

# ─────────────────────────────────────────
# Camera / Video Config
# ─────────────────────────────────────────
DEFAULT_CAMERA_ID = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
FPS_TARGET = 25

# ─────────────────────────────────────────
# DeepSORT Config
# ─────────────────────────────────────────
MAX_AGE = 30
N_INIT = 3
MAX_IOU_DISTANCE = 0.7

# ─────────────────────────────────────────
# Alert Config
# ─────────────────────────────────────────
VIOLATION_ALERT_COOLDOWN = 10     # seconds between alerts for same worker

# ─────────────────────────────────────────
# Dashboard Config
# ─────────────────────────────────────────
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5000
FLASK_DEBUG = False

# ─────────────────────────────────────────
# Log Config
# ─────────────────────────────────────────
LOG_DIR = "logs"
SNAPSHOTS_DIR = "static/uploads"
MAX_LOG_ENTRIES = 1000

# Employee Database
DATA_DIR = "data"
EMPLOYEE_DB_PATH = f"{DATA_DIR}/employees.json"

# ─────────────────────────────────────────
# Model Config
# ─────────────────────────────────────────
MODEL_PATH = "models/yolov8n.pt"             # Default YOLO model (person detection)
CUSTOM_MODEL_PATH = "models/ppe_model.pt"    # Custom trained PPE model (if available)

# ─────────────────────────────────────────
# Heuristic PPE Detection (fallback when no custom model)
# ─────────────────────────────────────────
ENABLE_HEURISTIC_PPE = True       # Use color/shape heuristics for PPE
HEURISTIC_WITH_CUSTOM_MODEL = True  # Also apply heuristics if custom model misses PPE

# Helmet detection: look for bright/colored objects in head region
HELMET_HSV_RANGES = [
    # Yellow hard hats (more selective)
    {"lower": [20, 100, 130], "upper": [32, 255, 255]},
    # White hard hats (more selective)
    {"lower": [0, 0, 200], "upper": [180, 25, 255]},
    # Orange hard hats (more selective)
    {"lower": [10, 120, 140], "upper": [20, 255, 255]},
    # Red hard hats (more selective)
    {"lower": [0, 150, 120], "upper": [8, 255, 255]},
    # Blue hard hats (more selective)
    {"lower": [100, 100, 100], "upper": [130, 255, 255]},
]

# Vest detection: look for bright fluorescent colors in torso (more selective)
VEST_HSV_RANGES = [
    # Fluorescent yellow/green (more selective)
    {"lower": [25, 100, 160], "upper": [42, 255, 255]},
    # Fluorescent orange (more selective)
    {"lower": [8, 130, 160], "upper": [20, 255, 255]},
    # Red safety vest
    {"lower": [0, 150, 130], "upper": [10, 255, 255]},
]

# Gloves detection: look for light colors in hand regions (more selective)
GLOVES_HSV_RANGES = [
    # White/Light gray gloves
    {"lower": [0, 0, 200], "upper": [180, 20, 255]},
    # Yellow gloves
    {"lower": [20, 120, 140], "upper": [32, 255, 255]},
    # Light gray/pale colors
    {"lower": [0, 0, 180], "upper": [180, 15, 230]},
]

# Minimum pixel coverage to consider PPE detected (fraction of ROI) - INCREASED for stricter detection
HELMET_MIN_COVERAGE = 0.10
VEST_MIN_COVERAGE = 0.12
GLOVES_MIN_COVERAGE = 0.08

# ─────────────────────────────────────────
# Zone Config
# ─────────────────────────────────────────
ZONES = []  # Will be configured via dashboard

# Statistics
STATS_WINDOW = 60  # seconds for rolling statistics

# Compliance Logic
# If True, missing PPE detections are treated as violations.
# Useful when you want strict enforcement or are using a PPE-trained model.
ASSUME_MISSING_IF_UNDETECTED = True
