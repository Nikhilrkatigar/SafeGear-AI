# 🛡️ PPE Safety Monitor - Real-time Safety Gear Detection

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![YOLOv8](https://img.shields.io/badge/YOLO-v8-red.svg)](https://github.com/ultralytics/ultralytics)
[![Flask](https://img.shields.io/badge/Flask-3.0+-green.svg)](https://flask.palletsprojects.com/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An AI-powered real-time Personal Protective Equipment (PPE) detection system that monitors worker safety compliance in industrial and construction environments. **🥈 1st Runner Up - CodeFiesta 6.0**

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

## 🔗 Full Documentation

Please see the comprehensive documentation above or visit our wiki pages for:
- [Detailed Setup & Installation](README_COMPREHENSIVE.md#-quick-start)
- [API Reference](README_COMPREHENSIVE.md#-api-endpoints)
- [Model Training Guide](README_COMPREHENSIVE.md#-model-training)
- [Demo & Testing](README_COMPREHENSIVE.md#-demo--testing)
- [Troubleshooting](README_COMPREHENSIVE.md#-troubleshooting)

---

## 🚀 Quick Start (30 seconds)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the web app
python app.py --source 0

# 3. Open browser
# http://localhost:5000
```

---

## 📐 System Architecture

```
Video Input → Detection (YOLO) → Tracking (DeepSORT) → Violation Logic 
    ↓
AI Analysis (Risk Score, Alerts, Anomalies) → Web Dashboard + REST API
```

**Core Components:**
- `app.py` - Flask web server & API
- `utils/pipeline.py` - Core processing pipeline
- `utils/detector.py` - YOLO detection
- `utils/tracker.py` - DeepSORT tracking
- `ai_features.py` - AI risk scoring & alerts
- `templates/index.html` - Web dashboard UI

---

## 🔌 API Examples

**Get worker status with risk scores:**
```bash
curl http://localhost:5000/api/workers
```

**Start pipeline:**
```bash
curl -X POST http://localhost:5000/api/start \
  -H "Content-Type: application/json" \
  -d '{"source": 0, "cam_id": "cam0"}'
```

**Get violations:**
```bash
curl http://localhost:5000/api/violations
```

---

## 🤖 AI Features

1. **Worker Profile Tracking** - Tracks compliance history per worker
2. **Real-time Risk Scoring** - Calculates 0-100% safety risk
3. **Smart Alerts** - Context-aware severity levels
4. **Worker API** - Exposes AI insights via `/api/workers`
5. **Daily Reports** - AI-generated safety intelligence
6. **Anomaly Detection** - Flags unusual behavior patterns

---

## 📦 Project Structure

```
ppe-detection/
├── app.py                      # Web server
├── ai_features.py              # AI engine
├── config.py                   # Configuration
├── requirements.txt            # Dependencies
├── utils/                      # Core modules
│   ├── detector.py
│   ├── tracker.py
│   ├── pipeline.py
│   ├── violation_detector.py
│   └── employee_db.py
├── templates/
│   └── index.html              # Web dashboard
├── models/                     # Trained models
├── dataset/                    # Training data
└── static/                     # CSS, JS, uploads
```

---

## 🤝 Contributing & License

Licensed under MIT License. Contributions welcome!

See [README_COMPREHENSIVE.md](README_COMPREHENSIVE.md) for full details.

See RESULTS.md for screenshots and sample metrics.

## Demo Script

See DEMO_SCRIPT.md for a 60-second demo flow.

## Team

See TEAM.md for team roles and contributions.

## Configuration

All parameters are in config.py.
Key settings include:

- DETECTION_CONFIDENCE
- VIOLATION_ALERT_COOLDOWN
- ASSUME_MISSING_IF_UNDETECTED
- FRAME_WIDTH / FRAME_HEIGHT

## Limitations

- PPE accuracy depends on a PPE-trained model.
- Employee assignment is manual (track_id to employee_id).
- Multi-camera UI is basic; advanced layouts can be added.

