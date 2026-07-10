"""Tennis court keypoint detector (TennisCourtDetector weights).

14 heatmap channels at 640x360 → named CourtSpec keypoints in source pixels.
The detector's "top of reference" may be either court end; downstream
calibration auto-mirrors near/far so orientation never matters here.
"""

from pathlib import Path

import cv2
import numpy as np
import torch

from courtlens.config import WEIGHTS_DIR
from courtlens.models_ml.court_heatmap_net import CourtHeatmapNet

WEIGHTS = WEIGHTS_DIR / "court_keypoints_tennis.pt"
INP_W, INP_H = 640, 360
CONF_THRESHOLD = 0.25  # keep marginal peaks; calibration outlier-drop decides

# Model channel index -> our tennis CourtSpec keypoint id
# (their reference: "top" = far here; calibrate() flips if needed)
KP_MAP = {
    0: "corner_fl", 1: "corner_fr", 2: "corner_nl", 3: "corner_nr",
    4: "singles_fl", 5: "singles_nl", 6: "singles_fr", 7: "singles_nr",
    8: "service_fl", 9: "service_fr", 10: "service_nl", 11: "service_nr",
    12: "t_far", 13: "t_near",
}


class CourtKeypointDetector:
    def __init__(self, weights: Path = WEIGHTS, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # 15 channels: 14 keypoints + a court-center heatmap (unused here)
        self.model = CourtHeatmapNet(out_channels=15)
        sd = torch.load(weights, map_location="cpu", weights_only=True)
        self.model.load_state_dict(sd)
        self.model.eval().to(self.device)

    @staticmethod
    def available(weights: Path = WEIGHTS) -> bool:
        return weights.exists()

    @torch.no_grad()
    def detect(
        self, frame_bgr: np.ndarray, conf_threshold: float = CONF_THRESHOLD
    ) -> dict[str, tuple[float, float]]:
        """Frame -> {keypoint_id: (u, v)} in source pixels (confident ones only)."""
        h, w = frame_bgr.shape[:2]
        inp = cv2.resize(frame_bgr, (INP_W, INP_H)).astype(np.float32) / 255.0
        t = torch.from_numpy(np.rollaxis(inp, 2, 0)).unsqueeze(0).to(self.device)
        heat = torch.sigmoid(self.model(t)[0]).cpu().numpy()

        points: dict[str, tuple[float, float]] = {}
        sx, sy = w / INP_W, h / INP_H
        for ch, kid in KP_MAP.items():
            hm = heat[ch]
            conf = float(hm.max())
            if conf < conf_threshold:
                continue
            y, x = np.unravel_index(int(hm.argmax()), hm.shape)
            # subpixel: intensity-weighted centroid of a 7x7 window around the
            # peak (argmax alone quantizes to 2px at 1280-wide sources)
            y0, y1 = max(y - 3, 0), min(y + 4, hm.shape[0])
            x0, x1 = max(x - 3, 0), min(x + 4, hm.shape[1])
            win = hm[y0:y1, x0:x1]
            ys, xs = np.mgrid[y0:y1, x0:x1]
            wsum = float(win.sum())
            if wsum > 1e-6:
                xf = float((xs * win).sum() / wsum)
                yf = float((ys * win).sum() / wsum)
            else:
                xf, yf = float(x), float(y)
            points[kid] = (xf * sx, yf * sy)
        return points

    def detect_multi(
        self, frames_bgr: list[np.ndarray], conf_threshold: float = CONF_THRESHOLD
    ) -> dict[str, tuple[float, float]]:
        """Median of per-frame detections — robust to a player standing on a
        line in any single frame. Keypoints detected in <half the frames are
        dropped. Retries at a lower threshold when few keypoints survive
        (dark courts push heatmap peaks down)."""
        per_kid: dict[str, list] = {}
        for f in frames_bgr:
            for kid, uv in self.detect(f, conf_threshold).items():
                per_kid.setdefault(kid, []).append(uv)
        out = {}
        need = max(1, len(frames_bgr) // 2)
        for kid, uvs in per_kid.items():
            if len(uvs) >= need:
                a = np.array(uvs)
                out[kid] = (float(np.median(a[:, 0])), float(np.median(a[:, 1])))
        if len(out) < 10 and conf_threshold > 0.12:
            lower = self.detect_multi(frames_bgr, conf_threshold=0.1)
            if len(lower) > len(out):
                return lower
        return out
