"""
main.py

Stage 1 pipeline: ugly, functional, all real engineering effort goes here.

Camera -> detect fish -> crop each detection -> classify species ->
draw box + label on frame -> log to CSV -> show in an OpenCV window.

Run modes (edit the CONFIG block below, or pass args -- see bottom of file):
    - "webcam" : use your laptop webcam right now, no setup needed. Good
                 for proving the pipeline runs before touching your phone.
    - "phone"  : stream from your Android phone via the IP Webcam app
    - "file"   : run on a downloaded/recorded video file

Press 'q' in the video window to quit.
"""

import argparse
import cv2

from capture.stream import VideoStream
from detection.detector import FishDetector
from classification.classifier import FishClassifier
from logging_.logger import FishLogger


def crop_frame(frame, bbox):
    x1, y1, x2, y2 = bbox
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


def draw_detection(frame, bbox, label, confidence):
    x1, y1, x2, y2 = bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    text = f"{label} {confidence:.2f}"
    cv2.putText(frame, text, (x1, max(y1 - 8, 0)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)


def run(source_type, source_path=None, phone_ip=None, phone_port=8080):
    stream = VideoStream(
        source_type=source_type,
        source_path=source_path,
        phone_ip=phone_ip,
        phone_port=phone_port,
    )
    detector = FishDetector(model_path="yolov8n.pt", confidence=0.25)
    with open("models/class_names.txt") as f:
        fish_species = f.read().splitlines()
    classifier = FishClassifier(model_path="models/fish_classifier.h5", class_names=fish_species)
    DETECTION_SCALE = 0.5
    DETECT_EVERY_N_FRAMES = 3    # YOLO also skips frames now, not just classification
    MAX_DETECTIONS_PER_FRAME = 3  # only classify the N most confident boxes, ignore the rest
    logger = FishLogger(log_path="data/fish_log.csv")

    frame_number = 0
    CLASSIFY_EVERY_N_FRAMES = 9  # multiple of DETECT_EVERY_N_FRAMES (3) so classify only happens on detect frames
    last_results = []  # cache of (bbox, label, confidence) from the last classify pass
    print("Pipeline running. Press 'q' in the video window to quit.")

    try:
        while True:
            success, frame = stream.get_frame()
            if not success:
                print("Stream ended or frame could not be read.")
                break

            frame_number += 1

            should_detect = (frame_number % DETECT_EVERY_N_FRAMES == 0)

            if should_detect:
                small_frame = cv2.resize(frame, None, fx=DETECTION_SCALE, fy=DETECTION_SCALE)
                detections = detector.detect(small_frame)
                for det in detections:
                    x1, y1, x2, y2 = det["bbox"]
                    det["bbox"] = (
                        int(x1 / DETECTION_SCALE), int(y1 / DETECTION_SCALE),
                        int(x2 / DETECTION_SCALE), int(y2 / DETECTION_SCALE),
                    )
                # keep only the most confident boxes, drop the rest -- fewer crops to classify
                detections.sort(key=lambda d: d["confidence"], reverse=True)
                detections = detections[:MAX_DETECTIONS_PER_FRAME]
            else:
                detections = []  # skip detection entirely this frame, reuse last_results for drawing

            should_classify = should_detect and (frame_number % CLASSIFY_EVERY_N_FRAMES == 0)

            if should_classify:
                last_results = []  # refresh the cache this frame
                for det in detections:
                    crop = crop_frame(frame, det["bbox"])
                    if crop is None:
                        continue

                    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    label, confidence = classifier.classify(crop_rgb)

                    last_results.append((det["bbox"], label, confidence))
                    logger.log(frame_number, label, confidence, det["bbox"])

            # draw every frame using whatever the most recent results are,
            # even on frames where we skipped re-classifying
            for bbox, label, confidence in last_results:
                draw_detection(frame, bbox, label, confidence)

            cv2.imshow("Fish ID System - Stage 1", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        stream.release()
        logger.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fish ID System - Stage 1 pipeline")
    parser.add_argument("--source", choices=["webcam", "phone", "file"], default="webcam")
    parser.add_argument("--file-path", default=None, help="path to video file, if --source=file")
    parser.add_argument("--phone-ip", default=None, help="phone IP address, if --source=phone")
    parser.add_argument("--phone-port", type=int, default=8080)
    args = parser.parse_args()

    run(
        source_type=args.source,
        source_path=args.file_path,
        phone_ip=args.phone_ip,
        phone_port=args.phone_port,
    )