"""
Standalone PPE Detection Script
Run directly with: python detect.py --source video.mp4
No Flask/web required — shows OpenCV window directly.

Fixes:
- Video plays once and stops (no infinite looping)
- Does NOT auto-start webcam
- Uses GPU if available
"""

import cv2
import argparse
import logging
import time
import sys
import os

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="PPE Detection - Standalone")
    parser.add_argument("--source", default=None,
                        help="Camera index (0,1,...) or video file path (REQUIRED)")
    parser.add_argument("--conf", type=float, default=0.30,
                        help="Detection confidence threshold")
    parser.add_argument("--save", action="store_true",
                        help="Save output video")
    parser.add_argument("--no-window", action="store_true",
                        help="Run headless (save only)")
    parser.add_argument("--loop", action="store_true",
                        help="Loop video file (disabled by default)")
    args = parser.parse_args()

    # Validate source
    if args.source is None:
        logger.error("No source specified! Use --source <video_file> or --source 0 for webcam.")
        logger.info("Examples:")
        logger.info("  python detect.py --source sample_ppe.mp4")
        logger.info("  python detect.py --source 2048246-hd_1920_1080_24fps.mp4")
        logger.info("  python detect.py --source 0  (webcam)")
        sys.exit(1)

    # Import detection modules
    sys.path.insert(0, os.path.dirname(__file__))
    from utils.detector import PPEDetector
    from utils.tracker import WorkerTracker
    from utils.violation_detector import ViolationDetector
    from utils.visualizer import draw_worker, draw_hud, draw_alert_banner

    detector = PPEDetector(confidence=args.conf)
    tracker = WorkerTracker()
    vd = ViolationDetector()

    # Open source
    source = args.source
    is_video_file = False
    try:
        source = int(source)
        logger.info(f"Using camera index: {source}")
    except ValueError:
        is_video_file = os.path.isfile(source)
        if is_video_file:
            logger.info(f"Using video file: {source}")
        else:
            logger.error(f"File not found: {source}")
            sys.exit(1)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        logger.error(f"Cannot open source: {source}")
        sys.exit(1)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if is_video_file else 0
    video_fps = cap.get(cv2.CAP_PROP_FPS) if is_video_file else 30

    logger.info(f"Resolution: {w}x{h}")
    if total_frames > 0:
        duration = total_frames / video_fps
        logger.info(f"Video: {total_frames} frames, {duration:.1f}s @ {video_fps:.1f} FPS")

    writer = None
    if args.save:
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_path = f"output_{ts}.mp4"
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'),
                                 video_fps if video_fps > 0 else 20, (w, h))
        logger.info(f"Saving to: {out_path}")

    fps_times = []
    frame_count = 0

    logger.info("Starting detection. Press Q to quit.")

    while True:
        t0 = time.time()
        ret, frame = cap.read()

        if not ret:
            if is_video_file:
                if args.loop:
                    logger.info("Video ended. Looping...")
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    logger.info(f"Video playback complete. ({frame_count} frames processed)")
                    # Playback complete overlay hidden as requested.
                    break
            else:
                # Camera frame grab failed
                logger.warning("Camera frame grab failed.")
                time.sleep(0.1)
                continue

        frame_count += 1
        detections = detector.detect(frame)
        tracked = tracker.update(detections, frame)
        results = vd.analyze(tracked, detections, frame_count)
        stats = vd.get_statistics()

        active_violations = [r for r in results if r["status"] == "VIOLATION"]
        mode = "VIOLATION" if active_violations else "SAFE"

        for r in results:
            draw_worker(frame, r)

        fps = 1.0 / max(sum(fps_times[-20:]) / max(len(fps_times[-20:]), 1), 1e-6)
        progress_str = ""
        if total_frames > 0:
            progress_str = f" [{frame_count}/{total_frames}]"
        draw_hud(frame, stats, fps, frame_count, mode)

        # Progress bar for video files
        if is_video_file and total_frames > 0:
            progress = frame_count / total_frames
            bar_y = h - 5
            bar_w = int(w * progress)
            cv2.rectangle(frame, (0, bar_y - 4), (bar_w, bar_y), (0, 200, 255), -1)
            cv2.rectangle(frame, (bar_w, bar_y - 4), (w, bar_y), (50, 50, 50), -1)

        if active_violations:
            msgs = [f"W#{w_r['track_id']}: {', '.join(w_r['violations'][:2])}"
                    for w_r in active_violations[:2]]
            draw_alert_banner(frame, " | ".join(msgs))

        if writer:
            writer.write(frame)

        if not args.no_window:
            try:
                cv2.imshow("PPE Safety Monitor", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), ord('Q'), 27):
                    logger.info("User pressed Q — stopping.")
                    break
            except cv2.error as e:
                logger.error(f"OpenCV GUI not available: {e}")
                args.no_window = True

        fps_times.append(time.time() - t0)
        if len(fps_times) % 30 == 0:
            avg_fps = 1.0 / (sum(fps_times[-30:]) / 30)
            logger.info(f"Frame {frame_count}{progress_str} | FPS: {avg_fps:.1f} | "
                        f"Detections: {len(detections)} | Workers: {len(tracked)}")

    cap.release()
    if writer:
        writer.release()
    if not args.no_window:
        cv2.destroyAllWindows()

    logger.info("Done.")
    final = vd.get_statistics()
    logger.info(f"Session stats: {final}")


if __name__ == "__main__":
    main()
