"""Learned event classifier: LightGBM over trajectory windows.

Trained on TrackNet tennis event labels (scripts/train_events.py); scans a
tracked trajectory and returns hit / floor_bounce events with probabilities.
Held-out event-level scores (±3 frames): hits F1 0.865, bounces F1 0.878.

Padel clips get a padel-aware model (scripts/train_events_padel.py:
tennis rows + PT100 wrist-contact hits) — the tennis-only model missed
~43% of padel hits; cross-match recall 53/60% -> 89/82% at equal
precision. Tennis clips keep the proven tennis weights.
"""

from pathlib import Path

import numpy as np

from courtlens.config import WEIGHTS_DIR
from courtlens.models_ml.event_features import window_features

MODEL_PATH = WEIGHTS_DIR / "event_lgbm.txt"
MODEL_PATH_PADEL = WEIGHTS_DIR / "event_lgbm_padel.txt"
PROB_THRESHOLD = 0.45
NMS_WINDOW = 4
TYPE_MAP = {1: "hit", 2: "floor_bounce"}


def model_path_for(sport: str) -> Path:
    if sport == "padel" and MODEL_PATH_PADEL.exists():
        return MODEL_PATH_PADEL
    return MODEL_PATH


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
                    # local maximum within the NMS window; on probability
                    # plateaus only the first frame survives (strictly
                    # greater than every earlier neighbor, >= later ones)
                    before = [
                        by_frame[g][ci]
                        for g in range(f - NMS_WINDOW, f)
                        if g in by_frame
                    ]
                    after = [
                        by_frame[g][ci]
                        for g in range(f + 1, f + NMS_WINDOW + 1)
                        if g in by_frame
                    ]
                    if all(p > q for q in before) and all(p >= q for q in after):
                        events.append(
                            {"frame": f, "type": etype, "confidence": round(float(p), 3)}
                        )
        events.sort(key=lambda ev: ev["frame"])
        # cross-class NMS: one physical kink often fires both classes on
        # neighboring frames (a bounce->hit sequence needs >=10 frames at
        # rally speeds); keep the higher-confidence reading, hits on ties
        merged: list[dict] = []
        for ev in events:
            if merged and ev["frame"] - merged[-1]["frame"] < NMS_WINDOW:
                prev = merged[-1]
                if (ev["confidence"], ev["type"] == "hit") > (
                    prev["confidence"], prev["type"] == "hit"
                ):
                    merged[-1] = ev
            else:
                merged.append(ev)
        return merged
