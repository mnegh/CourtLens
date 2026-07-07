"""Scoreboard burned into the render: sets / games / points per side."""

import cv2
import numpy as np

BG = (22, 28, 38)
FG = (235, 238, 245)
ACCENT = (90, 200, 255)


class ScoreboardDrawer:
    def __init__(self, rallies: list[dict], timeline: list[dict], width: int):
        """rallies: [{end_frame}] aligned with timeline entries (score AFTER
        each rally). The scoreboard shows the score as of the last finished
        rally at every frame."""
        self.marks = [
            (r["end_frame"], timeline[i])
            for i, r in enumerate(rallies)
            if i < len(timeline)
        ]
        self.scale = width / 1920.0

    def _score_at(self, idx: int) -> dict | None:
        cur = None
        for end_frame, snap in self.marks:
            if idx >= end_frame:
                cur = snap
            else:
                break
        return cur

    def __call__(self, frame: np.ndarray, idx: int) -> np.ndarray:
        snap = self._score_at(idx)
        if snap is None:
            return frame
        s = self.scale
        pad = int(10 * s)
        line_h = int(34 * s)
        w_box = int(300 * s)
        x0, y0 = pad, pad
        box = frame[y0 : y0 + 2 * line_h + pad, x0 : x0 + w_box]
        frame[y0 : y0 + 2 * line_h + pad, x0 : x0 + w_box] = cv2.addWeighted(
            box, 0.25, np.full_like(box, BG), 0.75, 0
        )
        for row, side in enumerate(("near", "far")):
            sets_str = " ".join(str(g) for g in snap["sets"][side]) or "-"
            games = snap["games"][side]
            pts = snap["points"][side]
            label = "NEAR" if side == "near" else "FAR "
            text = f"{label}  {sets_str} | {games} | {pts}"
            cv2.putText(
                frame, text,
                (x0 + pad, y0 + line_h * (row + 1) - int(8 * s)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75 * s,
                ACCENT if row == 0 else FG,
                max(1, int(2 * s)), cv2.LINE_AA,
            )
        return frame
