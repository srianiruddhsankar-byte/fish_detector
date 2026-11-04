"""
tracking/tracker.py  [STAGE 2 -- not wired into main.py yet]

Job (once built): give each detected fish a persistent ID across frames,
so "fish #3" in frame 100 is still "fish #3" in frame 101, instead of
detection/detector.py treating every frame as a fresh set of unrelated
boxes. That persistent ID is what lets you later compute swimming speed
(distance moved / time between frames for the same ID).

Simplest approach that's good enough for an MVP: centroid tracking.
    1. Compute the center point (centroid) of each new detection's bbox
    2. Match each new centroid to the closest centroid from the previous
       frame (within some max distance)
    3. If matched: same ID as before. If unmatched: assign a new ID.
    4. If a previous ID isn't matched for N frames in a row: consider it
       gone (fish swam out of frame).

A more robust option once this works is ByteTrack (handles occlusion --
e.g. one fish briefly swimming behind another -- much better). Swap it
in here later; main.py would only need a one-line change, same pattern
as everything else in this pipeline.

This file is currently a stub. Wire it in only after the Stage 1 core
loop (detect -> classify -> log) is reliable, per the build order.
"""

import math


class CentroidTracker:
    def __init__(self, max_distance=50, max_missed_frames=10):
        self.next_id = 0
        self.tracked = {}  # id -> {"centroid": (x, y), "missed": int}
        self.max_distance = max_distance
        self.max_missed_frames = max_missed_frames

    @staticmethod
    def _centroid(bbox):
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def update(self, detections):
        """
        Input: list of detection dicts (from FishDetector.detect), each
               with a "bbox" key.
        Output: same list, with a "track_id" key added to each detection.
        (Not implemented in detail yet -- stub for Stage 2.)
        """
        raise NotImplementedError(
            "Stage 2 feature -- build this after core detect/classify/log loop is solid."
        )