"""Multi-sport court keypoint model: WASB HRNet backbone (MIT), one output
heatmap channel per (sport, keypoint). Sport picks its channel subset at
inference; training supervises only the labeled sport's channels.
"""

from pathlib import Path

import cv2
import numpy as np
import torch

from courtlens.config import WEIGHTS_DIR
from courtlens.court.spec import get_spec
from courtlens.models_ml.hrnet import HRNet
from courtlens.models_ml.wasb import WASB_CFG

INP_W, INP_H = 640, 360
WEIGHTS = WEIGHTS_DIR / "court_hrnet.pt"

# Deterministic channel registry: padel then tennis, keypoint ids sorted.
CHANNELS: list[tuple[str, str]] = []
for _sport in ("padel", "tennis"):
    for _kid in sorted(get_spec(_sport).keypoints):
        CHANNELS.append((_sport, _kid))
CHANNEL_INDEX = {sk: i for i, sk in enumerate(CHANNELS)}


def sport_channels(sport: str) -> dict[str, int]:
    return {kid: i for (s, kid), i in CHANNEL_INDEX.items() if s == sport}


# Left/right mirror pairs per sport (for horizontal-flip augmentation):
# mirror x -> width - x and find the keypoint at the mirrored position.
def flip_map(sport: str) -> dict[str, str]:
    spec = get_spec(sport)
    by_xyz = {kp.xyz: kp.id for kp in spec.keypoints.values()}
    out = {}
    for kid, kp in spec.keypoints.items():
        x, y, z = kp.xyz
        out[kid] = by_xyz.get((round(spec.width - x, 6), y, z), kid)
    return out


def build_model() -> HRNet:
    cfg = {**WASB_CFG, "frames_in": 1, "frames_out": len(CHANNELS)}
    return HRNet(cfg)


class CourtHRNet:
    """Inference wrapper mirroring CourtKeypointDetector's interface."""

    def __init__(self, weights: Path = WEIGHTS, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_model()
        sd = torch.load(weights, map_location="cpu", weights_only=True)
        self.model.load_state_dict(sd)
        self.model.eval().to(self.device)

    @staticmethod
    def available(weights: Path = WEIGHTS) -> bool:
        return weights.exists()

    # Channels trained only on the small TrackNet-venue subset (net posts,
    # elevated glass points) are unreliable on unseen venues — exclude them
    # from auto-calibration proposals. Line intersections dominate anyway.
    UNRELIABLE = {"net_l", "net_r", "post_top_l", "post_top_r",
                  "glass_top_nl", "glass_top_nr", "glass_top_fl", "glass_top_fr"}

    @torch.no_grad()
    def detect(
        self, frame_bgr: np.ndarray, sport: str, conf_threshold: float = 0.25
    ) -> dict[str, tuple[float, float]]:
        h, w = frame_bgr.shape[:2]
        inp = cv2.resize(frame_bgr, (INP_W, INP_H)).astype(np.float32) / 255.0
        t = torch.from_numpy(np.rollaxis(inp, 2, 0)).unsqueeze(0).to(self.device)
        heat = torch.sigmoid(self.model(t)[0][0]).cpu().numpy()
        sx, sy = w / INP_W, h / INP_H
        points = {}
        for kid, ch in sport_channels(sport).items():
            if kid in self.UNRELIABLE:
                continue
            hm = heat[ch]
            if float(hm.max()) < conf_threshold:
                continue
            y, x = np.unravel_index(int(hm.argmax()), hm.shape)
            y0, y1 = max(y - 3, 0), min(y + 4, hm.shape[0])
            x0, x1 = max(x - 3, 0), min(x + 4, hm.shape[1])
            win = hm[y0:y1, x0:x1]
            ys, xs = np.mgrid[y0:y1, x0:x1]
            wsum = float(win.sum())
            xf = float((xs * win).sum() / wsum) if wsum > 1e-6 else float(x)
            yf = float((ys * win).sum() / wsum) if wsum > 1e-6 else float(y)
            points[kid] = (xf * sx, yf * sy)
        return points

    def detect_multi(
        self, frames_bgr: list[np.ndarray], sport: str,
        conf_threshold: float = 0.25,
    ) -> dict[str, tuple[float, float]]:
        per_kid: dict[str, list] = {}
        for f in frames_bgr:
            for kid, uv in self.detect(f, sport, conf_threshold).items():
                per_kid.setdefault(kid, []).append(uv)
        out = {}
        need = max(1, len(frames_bgr) // 2)
        for kid, uvs in per_kid.items():
            if len(uvs) >= need:
                a = np.array(uvs)
                out[kid] = (float(np.median(a[:, 0])), float(np.median(a[:, 1])))
        return out
