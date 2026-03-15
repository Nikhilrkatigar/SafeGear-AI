"""
Flask Web Application
Real-time PPE Monitoring Dashboard with live video feed

Fixes:
- Does NOT auto-start camera/video on startup (unless --source is given)
- Lists available video files for user selection
- Shows video completion status
- GPU info in stats
"""

import os
import sys
import json
import io
import csv
import logging
import threading
import glob
from datetime import datetime
from flask import (Flask, render_template, Response,
                   jsonify, request, redirect, url_for,
                   make_response, send_from_directory)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = "ppe-hackathon-secret-2026"

# Import pipeline lazily (multi-camera)
from utils.employee_db import EmployeeStore

pipelines = {}
employee_store = EmployeeStore()


def get_pipeline(cam_id="cam0"):
    if cam_id not in pipelines:
        from utils.pipeline import VideoPipeline
        pipelines[cam_id] = VideoPipeline(employee_store=employee_store)
    return pipelines[cam_id]


def get_cam_id(data=None):
    data = data or {}
    return (
        data.get("cam_id")
        or data.get("camera_id")
        or request.args.get("cam")
        or request.args.get("camera_id")
        or "cam0"
    )


def build_employee_summary_all():
    """Aggregate employee summaries across all pipelines."""
    summary = {}
    for emp in employee_store.list_employees():
        emp_id = str(emp.get("id"))
        summary[emp_id] = {
            **emp,
            "track_ids": [],
            "violation_minutes": 0.0
        }

    for p in pipelines.values():
        for emp in p.get_employee_summary():
            emp_id = str(emp.get("id"))
            if emp_id not in summary:
                summary[emp_id] = {**emp, "track_ids": [], "violation_minutes": 0.0}
            summary[emp_id]["violation_minutes"] += float(emp.get("violation_minutes", 0))
            # merge track ids
            tids = emp.get("track_ids") or []
            existing = set(summary[emp_id].get("track_ids", []))
            summary[emp_id]["track_ids"] = list(existing.union(set(tids)))
            # merge timelines
            tl = emp.get("violation_timeline") or []
            if tl:
                cur = summary[emp_id].get("violation_timeline") or [0] * len(tl)
                if len(cur) != len(tl):
                    cur = [0] * len(tl)
                summary[emp_id]["violation_timeline"] = [cur[i] + tl[i] for i in range(len(tl))]


    return list(summary.values())


# ─────────────────────────────────────────
# Routes
# ─────────────────────────────────────────

@app.route("/")
@app.route("/index.html")
def index():
    return render_template("index.html")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.route("/video_feed")
def video_feed():
    """MJPEG stream endpoint."""
    cam_id = request.args.get("cam", "cam0")
    return Response(
        _generate_stream(cam_id),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


def _generate_stream(cam_id):
    """Generator for MJPEG video stream."""
    p = get_pipeline(cam_id)
    while True:
        frame = p.get_frame()
        if frame:
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" +
                   frame + b"\r\n")
        else:
            # Send a "waiting" frame if not ready
            import cv2
            import numpy as np
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            # Dark gradient background
            for y in range(480):
                val = int(20 + 15 * y / 480)
                blank[y, :] = [val, val + 2, val]
            cv2.putText(blank, "Ready - Select a video source", (100, 220),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2, cv2.LINE_AA)
            cv2.putText(blank, "Use the controls below to start", (120, 260),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1, cv2.LINE_AA)
            _, buf = cv2.imencode(".jpg", blank)
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" +
                   buf.tobytes() + b"\r\n")
        import time
        time.sleep(0.033)  # ~30fps cap


@app.route("/api/stats")
def api_stats():
    """Return live statistics as JSON."""
    if request.args.get("all") == "1":
        return jsonify({
            "cameras": {cid: p.get_stats() for cid, p in pipelines.items()}
        })
    cam_id = request.args.get("cam", "cam0")
    p = get_pipeline(cam_id)
    stats = p.get_stats()
    return jsonify(stats)


@app.route("/api/start", methods=["POST"])
def api_start():
    """Start the pipeline."""
    data = request.get_json(silent=True) or {}
    if "sources" in data and isinstance(data.get("sources"), list):
        results = []
        for i, item in enumerate(data["sources"]):
            cam_id = item.get("cam_id") or item.get("id") or f"cam{i}"
            source = item.get("source")
            if source is None or source == "":
                continue
            try:
                if str(source).isdigit():
                    source = int(source)
            except Exception:
                pass
            p = get_pipeline(cam_id)
            p.start(source=source)
            results.append({"cam_id": cam_id, "source": str(source)})
        if not results:
            return jsonify({"status": "error", "message": "No valid sources provided"}), 400
        return jsonify({"status": "started", "cameras": results})

    source = data.get("source", None)
    if source is None or source == "":
        return jsonify({"status": "error", "message": "No source specified"}), 400

    # Convert source appropriately
    try:
        if str(source).isdigit():
            source = int(source)
    except Exception:
        pass

    cam_id = get_cam_id(data)
    p = get_pipeline(cam_id)
    p.start(source=source)
    return jsonify({"status": "started", "cam_id": cam_id, "source": str(source)})


@app.route("/api/stop", methods=["POST"])
def api_stop():
    """Stop the pipeline."""
    data = request.get_json(silent=True) or {}
    cam_id = get_cam_id(data)
    if data.get("all") or cam_id == "all":
        for p in pipelines.values():
            p.stop()
        return jsonify({"status": "stopped", "cameras": list(pipelines.keys())})
    p = get_pipeline(cam_id)
    p.stop()
    return jsonify({"status": "stopped", "cam_id": cam_id})


@app.route("/api/pause", methods=["POST"])
def api_pause():
    data = request.get_json(silent=True) or {}
    cam_id = get_cam_id(data)
    if data.get("all") or cam_id == "all":
        for p in pipelines.values():
            p.pause()
        return jsonify({"status": "paused", "cameras": list(pipelines.keys())})
    p = get_pipeline(cam_id)
    p.pause()
    return jsonify({"status": "paused", "cam_id": cam_id})


@app.route("/api/resume", methods=["POST"])
def api_resume():
    data = request.get_json(silent=True) or {}
    cam_id = get_cam_id(data)
    if data.get("all") or cam_id == "all":
        for p in pipelines.values():
            p.resume()
        return jsonify({"status": "resumed", "cameras": list(pipelines.keys())})
    p = get_pipeline(cam_id)
    p.resume()
    return jsonify({"status": "resumed", "cam_id": cam_id})


@app.route('/manifest.json')
def manifest():
    return send_from_directory(app.static_folder, 'manifest.json')


@app.route('/sw.js')
def service_worker():
    response = make_response(send_from_directory(app.static_folder, 'sw.js'))
    response.headers['Content-Type'] = 'application/javascript'
    return response


@app.route("/api/snapshot", methods=["POST"])
def api_snapshot():
    data = request.get_json(silent=True) or {}
    cam_id = get_cam_id(data)
    p = get_pipeline(cam_id)
    path = p.capture_snapshot()
    if path:
        fname = os.path.basename(path)
        return jsonify({"status": "ok", "file": fname, "url": f"/static/uploads/{fname}"})
    return jsonify({"status": "error", "message": "No frame available"}), 400


@app.route("/api/violations")
def api_violations():
    """Return violation log."""
    cam_id = request.args.get("cam", "cam0")
    p = get_pipeline(cam_id)
    stats = p.get_stats()
    return jsonify({
        "violations": stats.get("alerts", []),
        "total": stats.get("recent_violations_count", 0)
    })


@app.route("/api/workers")
def api_workers():
    """Return current worker statuses with AI insights."""
    cam_id = request.args.get("cam", "cam0")
    p = get_pipeline(cam_id)
    with p._lock:
        workers = p.latest_worker_results
        profiles = p.get_worker_profiles()
    
    # Combine worker results with AI profiles
    enriched_workers = []
    for w in workers:
        worker_id = w["track_id"]
        profile_data = profiles.get(worker_id, {})
        enriched = {**w, **profile_data}
        enriched_workers.append(enriched)
    
    return jsonify({
        "workers": enriched_workers,
        "total_workers": len(enriched_workers),
        "high_risk_count": sum(1 for w in enriched_workers if w.get("risk_score", 0) > 60)
    })


@app.route("/api/videos")
def api_videos():
    """List available video files in the project directory."""
    video_extensions = [".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv", ".webm"]
    project_dir = os.path.dirname(os.path.abspath(__file__))
    videos = []
    for ext in video_extensions:
        for path in glob.glob(os.path.join(project_dir, f"*{ext}")):
            fname = os.path.basename(path)
            size_mb = os.path.getsize(path) / (1024 * 1024)
            videos.append({
                "name": fname,
                "path": path,
                "size_mb": round(size_mb, 1)
            })
    return jsonify({"videos": videos})


@app.route("/api/cameras")
def api_cameras():
    """List active camera IDs."""
    return jsonify({"cameras": list(pipelines.keys())})


@app.route("/api/employees", methods=["GET", "POST"])
def api_employees():
    """Employee directory and violation summary."""
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        try:
            emp = employee_store.upsert_employee(data)
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)}), 400
        return jsonify({"status": "ok", "employee": emp})

    if request.args.get("all") == "1":
        return jsonify({
            "employees": build_employee_summary_all(),
            "assignments": employee_store.get_assignments()
        })

    cam_id = request.args.get("cam", "cam0")
    p = get_pipeline(cam_id)
    return jsonify({
        "employees": p.get_employee_summary(),
        "assignments": employee_store.get_assignments()
    })


@app.route("/api/assign_employee", methods=["POST"])
def api_assign_employee():
    """Assign a tracked worker ID to an employee record."""
    data = request.get_json(silent=True) or {}
    track_id = data.get("track_id")
    employee_id = data.get("employee_id")
    if track_id is None or employee_id is None:
        return jsonify({"status": "error", "message": "track_id and employee_id required"}), 400
    employee_store.assign_track(track_id, employee_id)
    return jsonify({"status": "ok", "track_id": track_id, "employee_id": employee_id})


@app.route("/api/employees/report.csv")
def api_employee_report_csv():
    """Export employee violation report (CSV)."""
    rows = build_employee_summary_all()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["employee_id", "name", "phone", "department", "role", "violation_minutes", "track_ids"])
    for r in rows:
        writer.writerow([
            r.get("id"),
            r.get("name"),
            r.get("phone"),
            r.get("department"),
            r.get("role"),
            r.get("violation_minutes", 0),
            ",".join(str(t) for t in r.get("track_ids", []))
        ])
    resp = Response(output.getvalue(), mimetype="text/csv")
    resp.headers["Content-Disposition"] = "attachment; filename=employee_violations.csv"
    return resp


@app.route("/api/employees/report.pdf")
def api_employee_report_pdf():
    """Export employee violation report (PDF)."""
    rows = build_employee_summary_all()
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas
    except Exception:
        return jsonify({
            "status": "error",
            "message": "reportlab not installed. Install with: pip install reportlab"
        }), 501

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    width, height = letter
    y = height - 40

    c.setFont("Helvetica-Bold", 14)
    c.drawString(40, y, "Employee PPE Violation Report")
    y -= 30

    c.setFont("Helvetica", 10)
    c.drawString(40, y, "ID")
    c.drawString(90, y, "Name")
    c.drawString(250, y, "Phone")
    c.drawString(360, y, "Minutes")
    y -= 20

    for r in rows:
        if y < 60:
            c.showPage()
            y = height - 40
        c.drawString(40, y, str(r.get("id", "")))
        c.drawString(90, y, str(r.get("name", ""))[:22])
        c.drawString(250, y, str(r.get("phone", ""))[:16])
        c.drawString(360, y, str(r.get("violation_minutes", 0)))
        y -= 16

    c.save()
    buf.seek(0)
    return Response(buf.getvalue(), mimetype="application/pdf", headers={
        "Content-Disposition": "attachment; filename=employee_violations.pdf"
    })


@app.route("/api/status")
def api_status():
    """Return pipeline status."""
    if request.args.get("all") == "1":
        return jsonify({
            "cameras": {
                cid: {
                    "running": p.running,
                    "paused": p.paused,
                    "video_ended": p.video_ended,
                    "source": str(p.source) if p.source is not None else None,
                    "device": p.detector.device,
                    "using_gpu": p.detector.device != "cpu",
                    "using_custom_model": p.detector.using_custom_model,
                    "demo_mode": p.detector.demo_mode,
                }
                for cid, p in pipelines.items()
            }
        })
    cam_id = request.args.get("cam", "cam0")
    p = get_pipeline(cam_id)
    return jsonify({
        "cam_id": cam_id,
        "running": p.running,
        "paused": p.paused,
        "video_ended": p.video_ended,
        "source": str(p.source) if p.source is not None else None,
        "device": p.detector.device,
        "using_gpu": p.detector.device != "cpu",
        "using_custom_model": p.detector.using_custom_model,
        "demo_mode": p.detector.demo_mode,
    })


@app.route("/api/safety-report")
def api_safety_report():
    """Generate and return AI safety intelligence report."""
    cam_id = request.args.get("cam", "cam0")
    p = get_pipeline(cam_id)
    report_text = p.generate_safety_report()
    return jsonify({
        "status": "ok",
        "report": report_text,
        "timestamp": datetime.now().isoformat()
    })


@app.route("/api/anomalies")
def api_anomalies():
    """Return detected behavioral anomalies."""
    cam_id = request.args.get("cam", "cam0")
    p = get_pipeline(cam_id)
    with p._lock:
        alerts = list(p.violation_alerts)
    
    # Filter for anomaly alerts only
    anomaly_alerts = [a for a in alerts if a.get("anomaly_detected", False)]
    
    return jsonify({
        "total_anomalies": len(anomaly_alerts),
        "anomalies": anomaly_alerts,
        "timestamp": datetime.now().isoformat()
    })


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="PPE Detection Dashboard")
    parser.add_argument("--source", default=None,
                        help="Camera index or video file path (optional)")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()

    logger.info("Starting PPE Detection System...")

    # Only auto-start if source was explicitly provided
    if args.source is not None:
        p = get_pipeline("cam0")
        source = args.source
        try:
            source = int(source)
        except ValueError:
            pass
        p.start(source=source)
        logger.info(f"Auto-started with source: {args.source}")
    else:
        logger.info("No source specified — waiting for user to select from dashboard")

    logger.info(f"Dashboard at: http://localhost:{args.port}")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
