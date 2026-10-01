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
from courtlens.models_ml.event_features import REF_FPS, WINDOW, window_features

MODEL_PATH = WEIGHTS_DIR / "event_lgbm.txt"
MODEL_PATH_PADEL = WEIGHTS_DIR / "event_lgbm_padel.txt"
PROB_THRESHOLD = 0.45
NMS_WINDOW = 4
# class column -> event type. The tennis model is 3-class (none/hit/
# bounce); the padel model adds a learned wall class (PT100-mined glass
# rebounds) — scan only reads columns the loaded model actually has.
TYPE_MAP = {1: "hit", 2: "floor_bounce", 3: "wall_bounce"}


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
        self, points: list, segments: list, width: float,
        fps: float = REF_FPS,
        suppressed_peaks: list | None = None,
        *, experimental_peak_boundary: bool = False,
    ) -> list[dict]:
        """Per-segment scan -> [{frame, type, confidence}] after NMS.

        fps scales the feature window to the clip: the model trained on
        ~30 fps trajectories, so higher-fps clips sample every
        k = round(fps/REF_FPS) frames (event_features REF_FPS note) and
        the NMS windows widen by k to keep their real-time span. Every
        frame is still scanned — only the feature window strides.
        """
        k = max(1, round(float(fps or REF_FPS) / REF_FPS))
        nms = NMS_WINDOW * k
        # Offline experiment: agree with the later merge's strict separation
        # boundary. The production suppression radius is unchanged by default.
        peak_radius = nms-1 if experimental_peak_boundary else nms
        events: list[dict] = []
        local_peaks = []
        for s, e in segments:
            # Feature windows may not read a different ball identity across
            # a segment boundary. Pad with missing observations at both ends.
            pad = WINDOW * k
            local = [None] * pad + points[s:e+1] + [None] * pad
            frames, feats = [], []
            for f in range(s, e + 1):
                x = window_features(local, f-s+pad, width, step=k)
                if x is not None:
                    frames.append(f)
                    feats.append(x)
            if not frames:
                continue
            probs = self.booster.predict(np.asarray(feats))
            by_frame = dict(zip(frames, probs))
            for ci, etype in TYPE_MAP.items():
                if ci >= probs.shape[1]:
                    continue  # 3-class (tennis) model: no wall column
                for i, f in enumerate(frames):
                    p = probs[i][ci]
                    if p < PROB_THRESHOLD:
                        continue
                    # Keep fine peaks available for downstream spatial context.
                    # They are hypotheses, not extra emitted events. Two real
                    # contacts can occur inside the broad suppression window.
                    if (suppressed_peaks is not None
                            and all(p > by_frame[g][ci] for g in range(f-k, f) if g in by_frame)
                            and all(p >= by_frame[g][ci] for g in range(f+1, f+k+1) if g in by_frame)):
                        local_peaks.append(dict(frame=f, type=etype, confidence=round(float(p), 3)))
                    # local maximum within the NMS window; on probability
                    # plateaus only the first frame survives (strictly
                    # greater than every earlier neighbor, >= later ones)
                    before = [
                        by_frame[g][ci]
                        for g in range(f - peak_radius, f)
                        if g in by_frame
                    ]
                    after = [
                        by_frame[g][ci]
                        for g in range(f + 1, f + peak_radius + 1)
                        if g in by_frame
                    ]
                    if all(p > q for q in before) and all(p >= q for q in after):
                        events.append(
                            {"frame": f, "type": etype, "confidence": round(float(p), 3)}
                        )
        events.sort(key=lambda ev: ev["frame"])
        # One physical kink often fires multiple classes on neighboring frames.
        # Keep the stronger reading here; optional fine peaks let downstream
        # context establish a distinct nearby contact rather than assuming a
        # minimum physical interval between all bounces and racket strikes.
        merged: list[dict] = []
        for ev in events:
            if merged and ev["frame"] - merged[-1]["frame"] < nms:
                prev = merged[-1]
                if (ev["confidence"], ev["type"] == "hit") > (
                    prev["confidence"], prev["type"] == "hit"
                ):
                    merged[-1] = ev
            else:
                merged.append(ev)
        if suppressed_peaks is not None:
            emitted = {(e['frame'], e['type']) for e in merged}
            suppressed_peaks.extend(e for e in local_peaks if (e['frame'], e['type']) not in emitted)
        return merged
