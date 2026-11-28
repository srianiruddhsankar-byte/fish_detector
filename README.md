# Fish Detector: Real-Time Reef Fish Detection and Species Classification

A computer-vision pipeline that watches a live video feed, finds fish, identifies their species and logs every sighting.

```
camera → detect fish (YOLOv8) → crop each fish → classify species (CNN) → draw box + label → log to CSV
```

Built as a step toward low-cost underwater biodiversity monitoring: point a phone or webcam at a tank or reef video and get a running species count.

> **Status: work in progress.** Detection runs end to end, and species identification is reliable on one species so far. Improving accuracy on the other species is the next step.

## Features

- **Three input modes:** laptop webcam, an Android phone streaming through the IP Webcam app, or a recorded video file.
- **Detection** with YOLOv8n, tuned for speed (downscaled frames, detection every 3rd frame, top 3 boxes per frame).
- **Species classification** with a Keras CNN set up for 10 coral-reef species (reliable on one so far), including *Amphiprion clarkii* (Clark's anemonefish), *Dascyllus reticulatus* and *Chaetodon lunulatus*.
- **Explainability:** Grad-CAM heatmaps (`explainability/gradcam.py`) show which parts of the image the classifier relied on.
- **Logging:** every detection is written to `data/fish_log.csv` with species and confidence.
- **Tracking (in progress):** centroid tracking to give each fish a persistent ID and later estimate swimming speed.

## Project layout

| Folder | Job |
|---|---|
| `capture/` | Video stream from webcam, phone or file |
| `detection/` | YOLOv8 fish detector |
| `classification/` | Species classifier (`models/fish_classifier.h5`) |
| `explainability/` | Grad-CAM visualisation |
| `tracking/` | Centroid tracker (stage 2) |
| `logging_/` | CSV logger |
| `prepare_dataset.py`, `train_classifier.py` | One-time dataset prep and training |

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install ultralytics tensorflow opencv-python
python3 main.py            # webcam by default
```

Press **q** in the video window to quit. See the bottom of `main.py` for phone and file options.

## Tech

Python · YOLOv8 (Ultralytics) · TensorFlow/Keras · OpenCV · NumPy
