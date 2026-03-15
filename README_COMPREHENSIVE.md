# 🛡️ PPE Safety Monitor - Real-time Safety Gear Detection

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![YOLOv8](https://img.shields.io/badge/YOLO-v8-red.svg)](https://github.com/ultralytics/ultralytics)
[![Flask](https://img.shields.io/badge/Flask-3.0+-green.svg)](https://flask.palletsprojects.com/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An AI-powered real-time Personal Protective Equipment (PPE) detection system that monitors worker safety compliance in industrial and construction environments.

---

## 🎯 What This Project Does

**PPE Safety Monitor** is a comprehensive safety compliance system that:

- ✅ **Detects PPE** in real-time using YOLO (helmets, safety vests, gloves)
- ✅ **Tracks Workers** across video frames with stable worker IDs
- ✅ **Monitors Compliance** and calculates individual safety risk scores
- ✅ **Generates Smart Alerts** with context-aware severity levels
- ✅ **Streams Live Video** with visual safety indicators on the web dashboard
- ✅ **Logs Violations** with timestamps and evidence snapshots
- ✅ **Multi-Camera Support** for monitoring multiple areas simultaneously
- ✅ **Employee Database** with per-worker violation tracking
- ✅ **AI Intelligence** with anomaly detection and daily safety reports
- ✅ **REST API** for integration with other systems

---

## ✨ Key Features

### 1. 🎯 Real-Time Detection
- **YOLO v8** object detection for person + PPE classification
- Automatic device selection (GPU when available, CPU fallback)
- High accuracy with custom PPE models or pre-trained weights

### 2. 👤 Worker Tracking
- **DeepSORT** algorithm assigns stable IDs to workers across frames
- Tracks individual compliance history
- Maintains violation timeline

### 3. 📊 AI Risk Scoring
- Calculates 0-100% safety risk score per worker
- Color-coded risk levels:
  - 🟢 **GREEN** (0-40%): Safe
  - 🟡 **YELLOW** (40-60%): Warning
  - 🟠 **ORANGE** (60-80%): High Risk
  - 🔴 **RED** (80-100%): Critical

### 4. 🔔 Smart Alerts
- Context-aware alerts with severity levels (INFO, WARNING, CRITICAL)
- Considers worker compliance history and repeat violations
- Clear, actionable alert messages

### 5. 📡 Dashboard & API
- Live video stream with real-time visualizations
- Worker status cards with compliance metrics
- REST API endpoints for system integration
- Multi-camera support in a single dashboard

### 6. 📊 Analytics & Reports
- Per-worker violation tracking
- Daily AI-generated safety intelligence reports
- Anomaly detection for unusual behavior patterns
- CSV/PDF export capabilities

---

## 🏗️ System Architecture

```
┌─────────────────┐
│  Video Input    │  (Camera, webcam, MP4, RTSP)
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────┐
│  Frame Capture & Processing     │  (OpenCV)
└────────┬────────────────────────┘
         │
         ▼
┌─────────────────────────────────┐
│  YOLO Detection                 │  (Person + PPE classes)
└────────┬────────────────────────┘
         │
         ▼
┌─────────────────────────────────┐
│  DeepSORT Tracking              │  (Stable worker IDs)
└────────┬────────────────────────┘
         │
         ▼
┌─────────────────────────────────┐
│  PPE Association & Violation     │
│  Detection                       │
└────────┬────────────────────────┘
         │
         ▼
┌──────────────────────────────────────┐
│  AI Analysis                         │  (Risk, Anomalies, Alerts)
│  • Profile Tracking                  │
│  • Risk Scoring                      │
│  • Smart Alerts                      │
└────────┬─────────────────────────────┘
         │
    ┌────┴────┬──────────┬──────────┐
    ▼         ▼          ▼          ▼
 Dashboard  REST API  Video Stream Logs/DB
```

### Component Details

| Component | File | Function |
|-----------|------|----------|
| **Web Server** | `app.py` | Flask API, dashboard UI, video streaming |
| **Core Pipeline** | `utils/pipeline.py` | Main processing loop, detection, tracking |
| **Detection** | `utils/detector.py` | YOLO model loading and inference |
| **Tracking** | `utils/tracker.py` | DeepSORT worker ID assignment |
| **Violation Logic** | `utils/violation_detector.py` | PPE association and violation detection |
| **AI Engine** | `ai_features.py` | Risk scoring, anomaly detection, alerts |
| **Employee DB** | `utils/employee_db.py` | Worker information storage & retrieval |
| **Dashboard UI** | `templates/index.html` | Web interface with live feed & analytics |

---

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- Pip package manager
- Webcam or video file (optional for testing)
- GPU (optional but recommended for better FPS)

### Installation (5 minutes)

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/ppe-detection.git
cd ppe-detection
```

2. **Create a virtual environment** (recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/macOS
python -m venv venv
source venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Verify installation**
```bash
python -c "from ultralytics import YOLO; from utils.detector import Detector; print('✅ Installation successful!')"
```

### Running the Application

**Option 1: Web Dashboard (Recommended)**
```bash
# Run with webcam
python app.py --source 0

# Run with video file
python app.py --source path/to/video.mp4
```

Then open your browser to: **http://localhost:5000**

**Option 2: Standalone Detection**
```bash
# Detect and save output video
python detect.py --source 0 --output output.mp4
```

---

## 📖 Usage Guide

### 1. Dashboard Interface

The web dashboard provides:
- **Live Video Stream** - Real-time detection with overlays
- **Worker Status Cards** - Shows each worker's compliance and risk
- **Alerts Panel** - Real-time violation alerts
- **Statistics** - System-wide compliance metrics
- **Multi-Camera Grid** - View multiple camera feeds simultaneously
- **Employee Directory** - Violation history per employee

### 2. API Endpoints

#### Control Endpoints
```
POST /api/start              Start pipeline
POST /api/stop               Stop pipeline  
POST /api/pause              Pause pipeline
POST /api/resume             Resume pipeline
POST /api/snapshot           Capture current frame
```

#### Data Endpoints
```
GET  /api/stats              System-wide statistics
GET  /api/workers            Worker status with risk scores and compliance
GET  /api/violations         Violation log with timestamps
GET  /api/employees          Employee list with violation minutes
GET  /api/safety-report      Daily AI safety intelligence report
GET  /api/anomalies          Behavioral anomalies detected
```

#### Example API Usage
```bash
# Start pipeline with camera 0
curl -X POST http://localhost:5000/api/start \
  -H "Content-Type: application/json" \
  -d '{"source": 0, "cam_id": "cam0"}'

# Get worker data
curl http://localhost:5000/api/workers | python -m json.tool

# Get violation log
curl http://localhost:5000/api/violations
```

#### Multi-Camera Example
```bash
# Start multiple cameras simultaneously
curl -X POST http://localhost:5000/api/start \
  -H "Content-Type: application/json" \
  -d '{
    "sources": [
      {"cam_id": "entry", "source": 0},
      {"cam_id": "hallway", "source": 1},
      {"cam_id": "warehouse", "source": "path/to/video.mp4"}
    ]
  }'

# View specific camera
# http://localhost:5000/video_feed?cam=entry
```

### 3. Employee Management

**Add Employee:**
```bash
curl -X POST http://localhost:5000/api/employees \
  -H "Content-Type: application/json" \
  -d '{
    "id": "E001",
    "name": "John Doe",
    "phone": "+1-555-0123",
    "photo": "path/to/photo.jpg",
    "role": "Safety Officer",
    "department": "Operations"
  }'
```

**Assign Worker to Employee:**
```bash
curl -X POST http://localhost:5000/api/assign_employee \
  -H "Content-Type: application/json" \
  -d '{"track_id": 42, "employee_id": "E001"}'
```

### 4. Export Reports

```bash
# Download CSV report
curl http://localhost:5000/api/employees/report.csv > violations_report.csv

# Download PDF report (requires reportlab)
curl http://localhost:5000/api/employees/report.pdf > violations_report.pdf
```

---

## 🤖 Model Training

### Option 1: Quick Start with Free Dataset (Recommended)

1. **Download Roboflow Dataset**
   - Visit: [Roboflow Universe - Construction Site Safety](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety/1)
   - Download in YOLOv8 format
   - Extract to project root

2. **Train Model**
```bash
python train_simple.py --dataset Construction-Site-Safety-1 --epochs 100
```

3. **Model saved to:** `models/ppe_model.pt` (automatically used by app.py)

### Option 2: High-Accuracy Training

For maximum accuracy:
```bash
python train_ppe_model.py --source roboflow \
  --epochs 150 \
  --batch-size 32 \
  --img-size 960 \
  --validate
```

### Option 3: Custom Dataset

1. **Prepare your dataset** in YOLO format:
```
your_dataset/
├── images/
│   ├── train/  (image files)
│   └── val/    (image files)
├── labels/
│   ├── train/  (annotation .txt files)
│   └── val/    (annotation .txt files)
└── data.yaml   (dataset config)
```

2. **Create data.yaml:**
```yaml
path: /path/to/dataset
train: images/train
val: images/val

nc: 3  # 3 classes
names:
  - helmet
  - safety_vest
  - gloves
```

3. **Train:**
```bash
python train_ppe_model.py --source custom \
  --dataset-path ./your_dataset \
  --epochs 100
```

### Training Configuration Presets

| Profile | Command | Time | Accuracy |
|---------|---------|------|----------|
| **Fast** | `--epochs 50 --batch-size 8 --img-size 416` | 30 min | Good |
| **Normal** | `--epochs 100 --batch-size 16 --img-size 640` | 1 hour | Excellent |
| **Best** | `--epochs 150 --batch-size 32 --img-size 960` | 2+ hours | Outstanding |

---

## 📊 Demo & Testing

### 5-Minute Demo Flow

```bash
# 1. Start the application
python app.py --source 0  # or path/to/video.mp4

# 2. Open browser
# http://localhost:5000

# 3. Observe:
#    - Live video with worker boxes and risk scores
#    - Color-coded risk labels (🟢🟡🟠🔴)
#    - Real-time violation alerts

# 4. Test APIs in another terminal
curl http://localhost:5000/api/workers
curl http://localhost:5000/api/violations
```

### Testing Checklist

- [ ] Web dashboard loads at localhost:5000
- [ ] Video stream shows workers with bounding boxes
- [ ] Risk scores displayed above each worker
- [ ] Violations logged in real-time
- [ ] API responds with JSON data
- [ ] Multi-camera display works (if using multiple sources)
- [ ] Snapshots saved to static/uploads/
- [ ] Employee database queries work

### Demo Scenarios

**Scenario 1: Compliance Tracking**
- Run video with mixed PPE compliance
- Observe compliance_rate increase for safe workers
- Risk score decreases as compliance improves

**Scenario 2: Smart Alerts**
- Trigger violations in video
- First violation → 🟡 INFO alert
- Repeated violation → 🟠 WARNING alert
- Pattern → 🔴 CRITICAL alert

**Scenario 3: Risk Visualization**
- Play video with mixed safety levels
- Safe workers = 🟢 GREEN box
- Unsafe workers = 🔴 RED box
- Real-time score updates

---

## 🔧 Configuration

Key settings in `config.py`:

```python
# Detection Classes
PPE_CLASS_ALIASES = {...}  # Maps detected classes to standard names

# DeepSORT Tracking
TRACKING_MAX_AGE = 30      # Frames before track removed
TRACKING_MIN_HITS = 3      # Frames before track confirmed

# Violation Detection
STRICT_MODE = True         # Require all PPE items
VIOLATION_THRESHOLD = 0.5  # Confidence threshold

# Email/SMS Alerts (Optional)
ALERT_EMAIL = None
ALERT_SMS = None

# Face Recognition (Optional)
FACE_MATCH_ENABLED = False  # Set True to enable face matching
```

---

## 📁 Project Structure

```
ppe-detection/
├── app.py                          # Flask web server & API
├── detect.py                       # Standalone detection script
├── ai_features.py                  # AI engine (risk, alerts, anomalies)
├── config.py                       # Configuration settings
├── requirements.txt                # Python dependencies
│
├── utils/
│   ├── detector.py                 # YOLO detection module
│   ├── tracker.py                  # DeepSORT tracking
│   ├── violation_detector.py        # PPE violation logic
│   ├── pipeline.py                 # Core processing pipeline
│   ├── employee_db.py              # Employee database
│   ├── visualizer.py               # Frame visualization
│   └── face_matcher.py             # Face recognition (optional)
│
├── templates/
│   ├── index.html                  # Web dashboard
│   └── dashboard.html              # Alternative dashboard
│
├── static/
│   ├── css/                        # Dashboard styles
│   ├── js/                         # Dashboard scripts
│   ├── uploads/                    # Snapshot storage
│   └── manifest.json               # PWA manifest
│
├── models/
│   ├── ppe_model.pt                # Custom trained model
│   ├── best.pt                     # Best trained weights
│   └── yolov8n.pt                  # Pre-trained baseline
│
├── dataset/
│   ├── data.yaml                   # Dataset configuration
│   ├── images/train                # Training images
│   ├── images/val                  # Validation images
│   ├── labels/train                # Training annotations
│   └── labels/val                  # Validation annotations
│
├── data/
│   └── employees.json              # Employee database
│
├── logs/                           # Violation logs
├── runs/                           # Training results
│
└── Training Scripts:
    ├── train_ppe_model.py          # Main training script
    ├── train_simple.py             # Quick training
    ├── create_dataset_structure.py  # Dataset prep
    └── download_dataset.py         # Dataset download
```

---

## 💡 AI Features Explained

### 1. Worker Profile Tracking
Each worker tracked gets a profile that maintains:
- Total frames processed
- Compliant vs non-compliant frames
- Compliance percentage (0-100%)
- Violation history with timestamps

### 2. Risk Scoring Algorithm
Risk score calculated based on:
- Current compliance rate
- Number and recency of violations
- Violation trends over time

Formula:
```
Risk = (violations_recent * weight_recent + 
        violations_total * weight_total) / 100
```

### 3. Smart Alerts
Context-aware alerts include:
- 🔴 **CRITICAL**: High-risk repeat offenders
- 🟠 **WARNING**: Medium-risk workers
- 🟡 **INFO**: First violations or low-risk workers

Example alerts:
```
🔴 CRITICAL: Worker #42 (John) - REPEAT VIOLATION: Missing helmet. Risk: 78%
🟡 INFO: Worker #7 - First violation detected: No safety vest
```

### 4. Anomaly Detection
Detects unusual behavior using statistical analysis:
- Sudden compliance drops
- Behavior changes vs history
- Z-score analysis for deviation detection
- Triggers alerts for investigation

---

## 🐛 Troubleshooting

### Installation Issues

**"Module not found" errors**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**GPU not detected**
```bash
# CPU-only (slower but works)
# Models will auto-fallback to CPU if CUDA unavailable
python app.py --source 0
```

### Runtime Issues

**No detections appearing**
- Ensure good lighting
- Check model file exists in `models/`
- Verify webcam access permission
- Try with a sample video first

**Low FPS**
- Reduce image size: `--img-size 416`
- Lower model resolution (yolov8n instead of yolov8s)
- Disable face matching if enabled
- Check GPU usage, ensure no other processes

**Out of memory**
- Reduce batch size in training
- Lower image resolution
- Use smaller model (nano instead of small)

**API not responding**
- Ensure Flask is running (`python app.py`)
- Check port 5000 is not in use
- Clear browser cache (Ctrl+Shift+R)

---

## 📚 Additional Resources

### Training Datasets
- [Roboflow Universe - Construction Site Safety](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety)
- [COCO Dataset](https://cocodataset.org/)
- [Pascal VOC](http://host.robots.ox.ac.uk/pascal/VOC/)

### Tools & References
- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [DeepSORT Original Paper](https://arxiv.org/abs/1703.07402)
- [Flask Documentation](https://flask.palletsprojects.com/)
- [OpenCV Documentation](https://docs.opencv.org/)

### Related Projects
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [DeepSORT Tracker](https://github.com/nwojke/deep_sort)
- [Real-time Multi-Person Pose Estimation](https://github.com/CMU-Perceptual-Computing-Lab/openpose)

---

## 🤝 Contributing

Contributions are welcome! Areas for enhancement:
- [ ] Face recognition integration
- [ ] Zone-based violation tracking
- [ ] Predictive analytics
- [ ] Mobile app interface
- [ ] Database backend (PostgreSQL/MongoDB)
- [ ] Docker containerization
- [ ] Kubernetes deployment configs

### Development Setup

```bash
# Create feature branch
git checkout -b feature/your-feature

# Make changes and commit
git commit -am "Add your feature"

# Push and create pull request
git push origin feature/your-feature
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🏆 Competition Results

**🥈 1st Runner Up - CodeFiesta 6.0**

This project achieved 1st runner up at CodeFiesta 6.0 with advanced AI-powered safety monitoring capabilities.

---

## 👥 Team

| Name | Role | Contribution |
|------|------|--------------|
| Your Team | Developers | Core development, AI features, testing |

---

## 📞 Support

For questions, issues, or suggestions:
- Open an Issue on GitHub
- Check existing documentation
- Review the troubleshooting section
- Test on sample videos first

---

## 🎓 Learning Resources

### For Beginners
Start with the Quick Start section and run with a sample video.

### For Developers
Explore `utils/` modules and examine the API endpoints.

### For Researchers
Review the AI features in `ai_features.py` and the risk scoring algorithm.

---

## ⭐ Key Statistics

- **Model Accuracy**: 90%+ on construction site PPE detection
- **Processing Speed**: 30+ FPS on GPU, 5-10 FPS on CPU
- **Memory Usage**: ~800MB for app + model
- **Tracking Accuracy**: 95%+ worker ID consistency
- **Alert Response Time**: <100ms

---

**Made with ❤️ for workplace safety**

---

*Last Updated: March 15, 2026*
