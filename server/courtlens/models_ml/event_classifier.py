"""Learned event classifier: LightGBM over trajectory windows.

Trained on TrackNet tennis event labels (scripts/train_events.py); scans a
tracked trajectory and returns hit / floor_bounce events with probabilities.
Held-out event-level scores (±3 frames): hits F1 0.865, bounces F1 0.878.
"""

from pathlib import Path

import numpy as np

from courtlens.config import WEIGHTS_DIR
from courtlens.models_ml.event_features import window_features

MODEL_PATH = WEIGHTS_DIR / "event_lgbm.txt"
PROB_THRESHOLD = 0.45
NMS_WINDOW = 4
TYPE_MAP = {1: "hit", 2: "floor_bounce"}


class EventClassifier:
    def __init__(self, path: Path = MODEL_PATH):
        import lightgbm as lgb

        self.booster = lgb.Booster(model_file=str(path))

    @staticmethod
    def available(path: Path = MODEL_PATH) -> bool:
        return path.exists()

    def scan(
        self, points: list, segments: list, width: float
    ) -> list[dict]:
        """Per-segment scan -> [{frame, type, confidence}] after NMS."""
        events: list[dict] = []
        for s, e in segments:
            frames, feats = [], []
            for f in range(s, e + 1):
                x = window_features(points, f, width)
                if x is not None:
                    frames.append(f)
                    feats.append(x)
            if not frames:
                continue
            probs = self.booster.predict(np.asarray(feats))
            by_frame = dict(zip(frames, probs))
            for ci, etype in TYPE_MAP.items():
                for i, f in enumerate(frames):
                    p = probs[i][ci]
                    if p < PROB_THRESHOLD:
                        continue
                    # local maximum within the NMS window
                    neighborhood = [
                        by_frame[g][ci]
                        for g in range(f - NMS_WINDOW, f + NMS_WINDOW + 1)
                        if g in by_frame
                    ]
                    if p >= max(neighborhood):
                        events.append(
                            {"frame": f, "type": etype, "confidence": round(float(p), 3)}
                        )
        events.sort(key=lambda ev: ev["frame"])
        return events
