"""
logging_/logger.py

Writes one CSV row per detected+classified fish, per frame:
    timestamp, frame_number, species, confidence, x1, y1, x2, y2

This is deliberately dumb and simple (CSV, not a database) for Stage 1.
It's enough to compute speed/position stats later and enough to eyeball
in Excel/pandas. Swap to a real DB later if you need concurrent writers
or bigger scale -- the rest of the pipeline won't care, same as always.

Note: this folder is named "logging_" (with a trailing underscore),
NOT "logging". Python has a built-in "logging" module -- naming this
folder that would shadow it and cause confusing import bugs anywhere
else in the project that does `import logging`. Small gotcha, easy to
avoid up front.
"""

import csv
import os
from datetime import datetime


class FishLogger:
    def __init__(self, log_path="data/fish_log.csv"):
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)

        file_exists = os.path.isfile(log_path)
        self.file = open(log_path, mode="a", newline="")
        self.writer = csv.writer(self.file)

        if not file_exists:
            self.writer.writerow([
                "timestamp", "frame_number", "species",
                "confidence", "x1", "y1", "x2", "y2"
            ])
            self.file.flush()

    def log(self, frame_number, species, confidence, bbox):
        x1, y1, x2, y2 = bbox
        self.writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            frame_number,
            species,
            round(confidence, 4),
            x1, y1, x2, y2
        ])
        self.file.flush()  # flush every row -- Stage 1 favors durability over speed

    def close(self):
        self.file.close()