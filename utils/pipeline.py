"""
Video Pipeline
Orchestrates: Camera → Detection → Tracking → Violation Analysis → Output

Fixes:
- Video plays once and stops (no looping)
- Doesn't auto-start camera
- Proper GPU acceleration
- Video completion status
"""

import cv2
import numpy as np
import threading
import time
import os
import logging
from datetime import datetime
from collections import deque, defaultdict

from utils.detector import PPEDetector
from utils.tracker import WorkerTracker
from utils.violation_detector import ViolationDetector
from utils.visualizer import draw_worker, draw_hud, draw_alert_banner, encode_frame_to_jpeg
from utils.employee_db import EmployeeStore
from utils.face_matcher import FaceMatcher, associate_face_to_worker
from ai_features import WorkerProfile, RiskScorer, SmartAlert, AnomalyDetector, SafetyReport
from config import *


logger = logging.getLogger(__name__)

# Global worker profiles for AI tracking
worker_profiles = {}

# Safety report cache
latest_safety_report = None

# Anomaly detector for behavioral analysis
anomaly_detector = AnomalyDetector()


class VideoPipeline:
    """
    Complete video processing pipeline.
    Runs in a background thread; exposes latest processed frame and stats.
    """

    def __init__(self, source=None, employee_store=None):
        self.source = source
        self.detector = PPEDetector()
        self.tracker = WorkerTracker()
        self.violation_detector = ViolationDetector()
        self.employee_store = employee_store or EmployeeStore()
        self.face_matcher = FaceMatcher(self.employee_store)

        # State
        self.running = False
        self.paused = False
        self.video_ended = False
        self.is_video_file = False
        self._thread = None
        self._lock = threading.Lock()

        # Outputs
        self.latest_frame_bytes = None
        self.latest_stats = {}
        self.latest_worker_results = []
        self.violation_alerts = deque(maxlen=20)

        # Face match and snapshots
        self.last_face_match_frame = {}
        self.last_snapshot_time = {}

        # Video info
        self.total_frames = 0
        self.video_fps = 0

        # Performance
        self.fps = 0
        self.frame_count = 0
        self._fps_times = deque(maxlen=30)

        os.makedirs(SNAPSHOTS_DIR, exist_ok=True)
        os.makedirs(LOG_DIR, exist_ok=True)

    def start(self, source=None):
        """Start the video pipeline."""
        global worker_profiles
        
        if source is not None:
            self.source = source

        if self.source is None:
            logger.warning("No source specified. Pipeline not started.")
            return

        if self._thread and self._thread.is_alive():
            self.stop()

        # Reset AI profiles for new run
        worker_profiles = {}
        # Reload employee database for latest data
        self.employee_store.reload()
        self.face_matcher.reload()
        
        self.running = True
        self.video_ended = False
        self.frame_count = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        logger.info(f"Pipeline started: source={self.source}")

    def stop(self):
        """Stop the pipeline."""
        self.running = False
        if self._thread:
            self._thread.join(timeout=3)
        logger.info("Pipeline stopped")

    def pause(self):
        self.paused = True

    def resume(self):
        self.paused = False

    def _run(self):
        """Main processing loop."""
        cap = self._open_source()
        if cap is None:
            logger.error("Could not open video source. Switching to demo mode.")
            self._run_demo_mode()
            return

        try:
            # Get video info
            if self.is_video_file:
                self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                self.video_fps = cap.get(cv2.CAP_PROP_FPS)
                logger.info(f"Video: {self.total_frames} frames @ {self.video_fps:.1f} FPS")

            while self.running:
                if self.paused:
                    time.sleep(0.05)
                    continue

                ret, frame = cap.read()
                if not ret:
                    if self.is_video_file:
                        # Video ended — STOP, don't loop
                        logger.info(f"Video playback complete. ({self.frame_count} frames)")
                        with self._lock:
                            self.video_ended = True
                        # Generate a "video ended" frame
                        self._generate_ended_frame(cap)
                        break
                    else:
                        # Camera frame grab failed — retry
                        logger.warning("Frame capture failed. Retrying...")
                        time.sleep(0.1)
                        continue

                self._process_frame(frame)

        finally:
            cap.release()
            self.running = False

    def _generate_ended_frame(self, cap):
        """Generate a 'Video Complete' frame to show on dashboard."""
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or FRAME_WIDTH
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or FRAME_HEIGHT

        frame = np.zeros((h, w, 3), dtype=np.uint8)
        # Dark background with gradient
        for y in range(h):
            val = int(20 + 15 * y / h)
            frame[y, :] = [val, val + 2, val]

        # Playback complete overlay is hidden per request.
        # Keep using a blank frame to avoid display artifacts.
        pass

        frame_bytes = encode_frame_to_jpeg(frame)
        with self._lock:
            self.latest_frame_bytes = frame_bytes

    def _run_demo_mode(self):
        """Run with synthetic background when no camera/video is available."""
        logger.info("Running in DEMO mode (synthetic background)")
        while self.running:
            if self.paused:
                time.sleep(0.05)
                continue

            frame = self._create_demo_background()
            self._process_frame(frame)
            time.sleep(1.0 / FPS_TARGET)

    def _create_demo_background(self):
        """Create a synthetic factory floor background for demo."""
        frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)

        for y in range(FRAME_HEIGHT):
            val = int(40 + 30 * y / FRAME_HEIGHT)
            frame[y, :] = [val, val + 5, val + 2]

        cv2.line(frame, (0, int(FRAME_HEIGHT * 0.75)),
                 (FRAME_WIDTH, int(FRAME_HEIGHT * 0.75)), (80, 80, 80), 3)

        cv2.rectangle(frame, (50, int(FRAME_HEIGHT * 0.3)),
                      (FRAME_WIDTH - 50, int(FRAME_HEIGHT * 0.74)),
                      (0, 80, 0), 2)

        cv2.putText(frame, "DEMO MODE - NO LIVE CAMERA",
                    (FRAME_WIDTH // 2 - 200, FRAME_HEIGHT // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 60, 180), 2)

        return frame

    def _open_source(self):
        """Open video/camera source."""
        try:
            source = self.source

            # Determine if it's a video file or camera
            if isinstance(source, str):
                if source.isdigit():
                    source = int(source)
                    self.is_video_file = False
                elif os.path.isfile(source):
                    self.is_video_file = True
                else:
                    logger.error(f"Source file not found: {source}")
                    return None
            elif isinstance(source, int):
                self.is_video_file = False
            else:
                logger.error(f"Invalid source type: {type(source)}")
                return None

            self.source = source
            cap = cv2.VideoCapture(source)

            if not self.is_video_file:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if not cap.isOpened():
                return None
            return cap
        except Exception as e:
            logger.error(f"Source open error: {e}")
            return None

    def _process_frame(self, frame):
        """Run detection → tracking → violation analysis → render."""
        t_start = time.time()
        now = datetime.now()
        self.frame_count += 1

        # Resize if needed
        h, w = frame.shape[:2]
        if w != FRAME_WIDTH or h != FRAME_HEIGHT:
            frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

        # 1. Detect PPE
        detections = self.detector.detect(frame)

        # 2. Track workers
        tracked = self.tracker.update(detections, frame)

        # 3. Analyze violations
        worker_results = self.violation_detector.analyze(
            tracked, detections, self.frame_count
        )
        # 3.5 Face-based auto-matching (optional)
        if self.face_matcher.enabled and (self.frame_count % FACE_MATCH_EVERY_N_FRAMES == 0):
            matches = self.face_matcher.match(frame)
            for m in matches:
                for w in worker_results:
                    if associate_face_to_worker(m["bbox"], w["bbox"]):
                        self.employee_store.assign_track(w["track_id"], m["employee_id"])
                        self.last_face_match_frame[w["track_id"]] = self.frame_count

        # 4. Get system stats
        stats = self.violation_detector.get_statistics()

        # 5. Check for active violations
        active_violations = [w for w in worker_results if w["status"] == "VIOLATION"]
        mode = "VIOLATION" if active_violations else "SAFE"

        # 6. Render frame with AI risk indicators
        rendered = frame.copy()
        for wr in worker_results:
            # Get AI risk score for this worker
            worker_id = wr["track_id"]
            risk_score = None
            risk_label = None
            
            if worker_id in worker_profiles:
                profile = worker_profiles[worker_id]
                risk_score = RiskScorer.calculate_risk_score(profile)
                risk_label = RiskScorer.get_risk_label(risk_score)
            
            # Draw worker with risk info
            draw_worker(rendered, wr, risk_score=risk_score, risk_label=risk_label)

        draw_hud(rendered, stats, self.fps, self.frame_count, mode)

        # Progress bar for video files
        if self.is_video_file and self.total_frames > 0:
            progress = self.frame_count / self.total_frames
            bar_y = FRAME_HEIGHT - 5
            bar_w = int(FRAME_WIDTH * progress)
            cv2.rectangle(rendered, (0, bar_y - 4), (bar_w, bar_y), (0, 200, 255), -1)
            cv2.rectangle(rendered, (bar_w, bar_y - 4), (FRAME_WIDTH, bar_y), (50, 50, 50), -1)

        if active_violations:
            msgs = []
            for w in active_violations[:2]:
                msgs.append(f"W#{w['track_id']}: {', '.join(w['violations'][:2])}")
            draw_alert_banner(rendered, " | ".join(msgs))

        # 7. Update outputs (thread-safe)
        frame_bytes = encode_frame_to_jpeg(rendered)
        with self._lock:
            self.latest_frame_bytes = frame_bytes
            self.latest_stats = stats
            self.latest_worker_results = worker_results

        # 8. Update AI worker profiles (track compliance and violations)
        for wr in worker_results:
            worker_id = wr["track_id"]
            
            # Create profile if new worker
            if worker_id not in worker_profiles:
                worker_profiles[worker_id] = WorkerProfile(
                    worker_id=worker_id, 
                    name=f"Worker {worker_id}"
                )
            
            profile = worker_profiles[worker_id]
            # Attach employee metadata if assigned
            emp = self.employee_store.get_employee_for_track(worker_id)
            if emp:
                profile.set_employee(emp)

            # Update profile based on compliance status
            if wr["status"] == "VIOLATION":
                # Worker has violations this frame
                profile.add_non_compliant_frame()
                # Record violation (only once per violation set, not every frame)
                if profile.total_frames <= 1 or (
                    profile.last_violation_time and 
                    (datetime.now() - profile.last_violation_time).total_seconds() > 0.5
                ):
                    profile.add_violation()
            else:
                # Worker is compliant
                profile.add_compliant_frame()

            # Update total violation time
            profile.update_violation_duration(wr["status"] == "VIOLATION", now=now)

            # Check for behavioral anomalies
            is_anomaly, anomaly_reason = anomaly_detector.detect_anomaly(profile)
            if is_anomaly:
                logger.warning(f"🚨 ANOMALY DETECTED - Worker {worker_id}: {anomaly_reason}")

        # 10. Handle new violation alerts with AI context and anomaly detection
        for w in active_violations:
            worker_id = w["track_id"]

            # Auto-snapshot if face matched recently and violation occurred
            snapshot_url = None
            if SNAPSHOT_ON_FACE_VIOLATION:
                last_match = self.last_face_match_frame.get(worker_id)
                if last_match is not None and (self.frame_count - last_match) <= FACE_MATCH_RECENT_FRAMES:
                    last_snap = self.last_snapshot_time.get(worker_id)
                    if last_snap is None or (now - last_snap).total_seconds() >= SNAPSHOT_COOLDOWN_SEC:
                        emp_id = None
                        if worker_id in worker_profiles:
                            emp_id = worker_profiles[worker_id].employee_id
                        snap_path = self._save_snapshot_from_frame(rendered, worker_id=worker_id, employee_id=emp_id)
                        if snap_path:
                            self.last_snapshot_time[worker_id] = now
                            snapshot_url = "/static/uploads/" + os.path.basename(snap_path)

            # Get worker profile for context
            if worker_id in worker_profiles:
                profile = worker_profiles[worker_id]
                risk_score = RiskScorer.calculate_risk_score(profile)
                
                # Check if there's a behavioral anomaly
                is_anomaly, anomaly_reason = anomaly_detector.detect_anomaly(profile)
                
                # Generate smart, context-aware alert
                violations_list = w.get("violations", [])
                for viol in violations_list:
                    # Check if this is first violation for worker
                    is_first = len(profile.violations) <= 1
                    
                    # SmartAlert generates severity-aware message
                    smart_alert = SmartAlert.generate_alert(
                        worker_id=worker_id,
                        risk_score=risk_score,
                        anomaly=is_anomaly,
                        is_first_violation=is_first
                    )
                    
                    # Add to alerts queue with smart message
                    alert = {
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "worker_id": worker_id,
                        "violation": viol,
                        "message": smart_alert.get("message", f"Worker {worker_id}: {viol}"),
                        "severity": smart_alert.get("severity", "INFO"),
                        "compliance": w["compliance_rate"],
                        "employee_id": profile.employee_id,
                        "snapshot": snapshot_url,
                        "anomaly_detected": is_anomaly,
                        "anomaly_reason": anomaly_reason if is_anomaly else None
                    }
                    self.violation_alerts.appendleft(alert)
            else:
                # Fallback if profile not found
                for viol in w.get("violations", []):
                    alert = {
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "worker_id": worker_id,
                        "violation": viol,
                        "message": f"ALERT Worker {worker_id}: {viol}",
                        "severity": "WARNING",
                        "compliance": w["compliance_rate"],
                        "employee_id": None,
                        "snapshot": snapshot_url,
                        "anomaly_detected": False
                    }
                    self.violation_alerts.appendleft(alert)

        # FPS calculation
        elapsed = time.time() - t_start
        self._fps_times.append(elapsed)
        if self._fps_times:
            self.fps = 1.0 / (sum(self._fps_times) / len(self._fps_times))

    def get_worker_profiles(self):
        """Get comprehensive AI data for all workers."""
        profiles_data = {}
        for worker_id, profile in worker_profiles.items():
            risk_score = RiskScorer.calculate_risk_score(profile)
            profiles_data[worker_id] = {
                "worker_id": worker_id,
                "name": profile.name,
                "employee_id": profile.employee_id,
                "phone": profile.phone,
                "photo": profile.photo,
                "department": profile.department,
                "role": profile.role,
                "compliance_rate": round(profile.compliance_rate, 1),
                "total_violations": len(profile.violations),
                "violation_minutes": round(profile.violation_seconds / 60, 1),
                "risk_score": round(risk_score, 1),
                "risk_label": RiskScorer.get_risk_label(risk_score),
                "total_frames_tracked": profile.total_frames,
                "last_violation_time": profile.last_violation_time.isoformat() if profile.last_violation_time else None
            }
        return profiles_data

    def _build_violation_timeline(self, track_ids):
        window_sec = VIOLATION_TIMELINE_MINUTES * 60
        bucket = VIOLATION_TIMELINE_BUCKET_SEC
        buckets = max(1, int(window_sec / bucket))
        timeline = [0] * buckets
        start = datetime.now() - timedelta(seconds=window_sec)

        for tid in track_ids:
            profile = worker_profiles.get(tid)
            if not profile:
                continue
            for ts in profile.violations:
                if ts < start:
                    continue
                idx = int((ts - start).total_seconds() / bucket)
                if 0 <= idx < buckets:
                    timeline[idx] += 1
        return timeline

    def get_employee_summary(self):
        """Return employee list with violation minutes and active track IDs."""
        employees = self.employee_store.list_employees()
        assignments = self.employee_store.get_assignments()
        summary = []
        for emp in employees:
            emp_id = str(emp.get("id"))
            track_ids = [int(tid) for tid, eid in assignments.items() if str(eid) == emp_id]
            violation_seconds = 0.0
            for tid in track_ids:
                if tid in worker_profiles:
                    violation_seconds += worker_profiles[tid].violation_seconds
            summary.append({
                **emp,
                "track_ids": track_ids,
                "violation_minutes": round(violation_seconds / 60, 1),
                "violation_timeline": self._build_violation_timeline(track_ids)
            })
        return summary


    def generate_safety_report(self):
        """Generate AI safety intelligence report."""
        global latest_safety_report
        
        # Collect zone violation data
        violations_by_zone = defaultdict(int)
        for w in self.latest_worker_results:
            zone = w.get("zone", "General")
            if w["status"] == "VIOLATION":
                violations_by_zone[zone] += len(w.get("violations", []))
        
        # Generate report using SafetyReport class
        if worker_profiles:
            report_text = SafetyReport.generate_daily_report(worker_profiles, dict(violations_by_zone))
        else:
            report_text = "No workers tracked yet. System initializing..."
        
        latest_safety_report = report_text
        
        # Also save to file for archive
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        report_path = os.path.join(LOG_DIR, f"safety_report_{timestamp}.txt")
        try:
            with open(report_path, 'w') as f:
                f.write(report_text)
            logger.info(f"Safety report saved: {report_path}")
        except Exception as e:
            logger.error(f"Failed to save report: {e}")
        
        return report_text

    def get_frame(self):
        """Get latest processed frame as JPEG bytes."""
        with self._lock:
            return self.latest_frame_bytes

    def get_stats(self):
        """Get latest statistics with AI insights."""
        with self._lock:
            # Calculate AI-enhanced stats
            ai_worker_data = []
            for worker_id, profile in worker_profiles.items():
                risk_score = RiskScorer.calculate_risk_score(profile)
                risk_label = RiskScorer.get_risk_label(risk_score)
                ai_worker_data.append({
                    "worker_id": worker_id,
                    "name": profile.name,
                    "employee_id": profile.employee_id,
                    "phone": profile.phone,
                    "photo": profile.photo,
                    "department": profile.department,
                    "role": profile.role,
                    "compliance_rate": round(profile.compliance_rate, 1),
                    "total_violations": len(profile.violations),
                    "violation_minutes": round(profile.violation_seconds / 60, 1),
                    "risk_score": round(risk_score, 1),
                    "risk_label": risk_label,
                    "total_frames_tracked": profile.total_frames
                })
            
            return {
                **self.latest_stats,
                "fps": round(self.fps, 1),
                "frame_count": self.frame_count,
                "total_frames": self.total_frames,
                "demo_mode": self.detector.demo_mode,
                "video_ended": self.video_ended,
                "is_video_file": self.is_video_file,
                "using_gpu": self.detector.device != "cpu",
                "device": self.detector.device,
                "using_custom_model": self.detector.using_custom_model,
                "active_workers": len(self.latest_worker_results),
                "active_violations": sum(
                    1 for w in self.latest_worker_results
                    if w["status"] == "VIOLATION"
                ),
                "alerts": list(self.violation_alerts)[:15],
                "ai_worker_profiles": ai_worker_data  # NEW: AI insights per worker
            }

    def _save_snapshot_from_frame(self, frame, worker_id=None, employee_id=None):
        """Save a snapshot from a given frame."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        tag = f"w{worker_id}" if worker_id is not None else "frame"
        emp = f"_e{employee_id}" if employee_id else ""
        fname = f"snapshot_{ts}_{tag}{emp}.jpg"
        path = os.path.join(SNAPSHOTS_DIR, fname)
        try:
            _, buf = cv2.imencode(".jpg", frame)
            with open(path, "wb") as f:
                f.write(buf.tobytes())
            return path
        except Exception:
            return None

    def capture_snapshot(self):
        """Save current frame as a snapshot."""
        with self._lock:
            frame_bytes = self.latest_frame_bytes

        if frame_bytes:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(SNAPSHOTS_DIR, f"snapshot_{ts}.jpg")
            with open(path, "wb") as f:
                f.write(frame_bytes)
            return path
        return None
