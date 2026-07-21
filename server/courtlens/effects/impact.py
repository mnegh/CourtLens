"""Hit impact effects: expanding ring + flash, and a speed label that
lingers near the contact point."""

import cv2
import numpy as np

RING_FRAMES = 14  # durations at 30 fps — scaled to the clip fps below
LABEL_FRAMES = 45
HIT_COLOR = (120, 200, 255)
BOUNCE_COLOR = (255, 200, 90)
LABEL_BG = (25, 32, 42)


class ImpactDrawer:
    def __init__(
        self, events: list[dict], shots: list[dict], width: int,
        fps: float = 30.0,
    ):
        """events: [{frame, type, x, y}] in video px; shots: [{hit_frame, speed_kmh}]."""
        self.events = events
        self.speed_by_frame = {
            s["hit_frame"]: s["speed_kmh"] for s in shots if s.get("speed_kmh")
        }
        self.scale = width / 1920.0
        # constant real-time flash/label durations across clip frame rates
        self.fscale = max(1, round(float(fps or 30.0) / 30.0))
        self.ring_frames = RING_FRAMES * self.fscale
        self.label_frames = LABEL_FRAMES * self.fscale

    def __call__(self, frame: np.ndarray, idx: int) -> np.ndarray:
        overlay = None
        for ev in self.events:
            age = idx - ev["frame"]
            if age < 0 or ev.get("x") is None:
                continue
            x, y = int(ev["x"]), int(ev["y"])
            color = HIT_COLOR if ev["type"] == "hit" else BOUNCE_COLOR

            if age < self.ring_frames:
                if overlay is None:
                    overlay = np.zeros_like(frame)
                t = age / self.ring_frames
                radius = int((10 + 70 * t) * self.scale)
                alpha = 1.0 - t
                cv2.circle(
                    overlay, (x, y), radius,
                    tuple(int(c * alpha) for c in color),
                    max(1, int(4 * (1 - t) * self.scale)), cv2.LINE_AA,
                )
                if age < 3 * self.fscale:  # contact flash
                    cv2.circle(
                        overlay, (x, y), int(16 * self.scale),
                        tuple(int(c * 0.9) for c in color), -1, cv2.LINE_AA,
                    )

            speed = self.speed_by_frame.get(ev["frame"])
            if speed and age < self.label_frames:
                self._label(frame, x, y, f"{speed:.0f} km/h", age)
            if ev.get("call") and age < self.label_frames:
                self._label(frame, x, y + int(34 * self.scale), ev["call"], age)

        if overlay is not None:
            frame = cv2.add(frame, overlay)
        return frame

    def _label(self, frame: np.ndarray, x: int, y: int, text: str, age: int) -> None:
        fs = 0.9 * self.scale
        th = max(1, int(2 * self.scale))
        (tw, txh), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        pad = int(8 * self.scale)
        lx = int(np.clip(x + 24 * self.scale, 0, frame.shape[1] - tw - 2 * pad))
        ly = int(np.clip(y - 40 * self.scale, txh + 2 * pad, frame.shape[0] - pad))
        fade = min(1.0, (self.label_frames - age) / (10.0 * self.fscale))
        box = frame[ly - txh - 2 * pad : ly, lx : lx + tw + 2 * pad]
        bg = np.full_like(box, LABEL_BG)
        frame[ly - txh - 2 * pad : ly, lx : lx + tw + 2 * pad] = cv2.addWeighted(
            box, 1 - 0.75 * fade, bg, 0.75 * fade, 0
        )
        cv2.putText(
            frame, text, (lx + pad, ly - pad), cv2.FONT_HERSHEY_SIMPLEX, fs,
            (255, 255, 255), th, cv2.LINE_AA,
        )
