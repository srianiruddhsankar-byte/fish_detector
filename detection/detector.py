"""
detection/detector.py

Wraps YOLOv8-nano. Job: given one video frame, return a list of bounding
boxes where objects (eventually: fish) were found.

Right now this uses the STOCK pretrained YOLOv8-nano weights, which were
trained on COCO (people, cars, animals, etc.) -- NOT fish specifically.
It will still draw boxes around fish-shaped blobs reasonably often because
"fish" isn't a COCO class but the model is decent at generic object-ness.

Once you have labeled fish images (Fish4Knowledge / QUT / your own tank
footage), you fine-tune this same architecture on that data and swap the
weights file. The rest of the pipeline doesn't change.
"""

from ultralytics import YOLO


class FishDetector:
    def __init__(self, model_path="yolov8n.pt", confidence=0.35):
        """
        model_path : path to YOLO weights.
                     "yolov8n.pt" auto-downloads stock pretrained weights
                     the first time you run this.
                     Later: point this at your fine-tuned fish weights,
                     e.g. "models/fish_yolov8n.pt"
        confidence : minimum confidence to keep a detection
        """
        self.model = YOLO(model_path)
        self.confidence = confidence

    def detect(self, frame):
        """
        Input: one frame (numpy array, as returned by VideoStream.get_frame)
        Output: list of detections, each a dict:
            {
                "bbox": (x1, y1, x2, y2),   # pixel coordinates
                "confidence": float,
                "class_name": str            # YOLO's own label, pre-fine-tuning
            }
        """
        results = self.model.predict(frame, conf=self.confidence, verbose=False)
        detections = []

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                class_name = self.model.names[cls_id]

                detections.append({
                    "bbox": (int(x1), int(y1), int(x2), int(y2)),
                    "confidence": conf,
                    "class_name": class_name,
                })

        return detections