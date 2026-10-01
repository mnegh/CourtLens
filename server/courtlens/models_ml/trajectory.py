"""Experimental sequence-to-3D reconstruction in world-camera ray coordinates.

This is an original GRU prototype, not a reproduction/checkpoint of a paper.
The network predicts distance along each camera ray and soft contact classes.
It never assumes that a sequence starts/ends on the floor. Physical observation
masks remain separate from interpolated inputs. Deployment is comparison-only
until visual plausibility, stability and coverage meet the leisure-use gates.
"""
from dataclasses import dataclass
import hashlib
import io
from pathlib import Path

import cv2
import numpy as np

MODEL_VERSION = 1
RATE = 30.0
WINDOW_S = 2.4
N_STEPS = 73
FEATURES = 14
CONTACT_TYPES = ("none", "hit", "floor_bounce", "wall_bounce")


@dataclass
class RayWindow:
    times: np.ndarray
    rays: np.ndarray
    camera: np.ndarray
    features: np.ndarray
    observed: np.ndarray
    nearest_s: np.ndarray


def camera_rays(pixels, calibration):
    """World unit rays; stable even when the camera ray is near the horizon."""
    k = np.asarray(calibration["camera_matrix"], dtype=float)
    r, _ = cv2.Rodrigues(np.asarray(calibration["rvec"], dtype=float).reshape(3))
    c = -r.T @ np.asarray(calibration["tvec"], dtype=float).reshape(3)
    dist = np.asarray(calibration.get("dist_coeffs") or [0.] * 5, dtype=float)
    uv = cv2.undistortPoints(np.asarray(pixels, dtype=float).reshape(-1, 1, 2), k, dist).reshape(-1, 2)
    rays = np.column_stack((uv, np.ones(len(uv)))) @ r
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    return c, rays


def encode_window(times, pixels, observed, calibration, spec, events=(), start=None):
    """Resample genuine detections to a fixed time grid, retaining missingness.

    `events` contain t/type/confidence. They are auxiliary evidence, never
    mandatory trajectory breaks or geometric anchors.
    """
    times = np.asarray(times, dtype=float)
    pixels = np.asarray(pixels, dtype=float)
    observed = np.asarray(observed, dtype=bool)
    if len(times) != len(pixels) or len(times) != len(observed):
        raise ValueError("timestamps, pixels and observation mask must align")
    if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("timestamps must be finite and strictly increasing")
    valid = observed & np.isfinite(pixels).all(axis=1)
    if valid.sum() < 3:
        raise ValueError("at least three genuine observations required")
    t = times[valid]
    cam, rays = camera_rays(pixels[valid], calibration)
    grid = (times[0] if start is None else start) + np.arange(N_STEPS) / RATE
    interp = np.column_stack([np.interp(grid, t, rays[:, j]) for j in range(3)])
    interp /= np.linalg.norm(interp, axis=1, keepdims=True)
    nearest = np.min(np.abs(grid[:, None] - t[None, :]), axis=1)
    # Interpolated positions remain explicitly marked as missing. Tolerance
    # accounts for different acquisition rates without trusting a long gap.
    mask = (nearest <= 0.5 / RATE + 1e-8) & (grid >= t[0]) & (grid <= t[-1])
    features = np.zeros((N_STEPS, FEATURES), dtype=np.float32)
    features[:, :3] = interp
    features[:, 3:6] = cam / 20.
    features[:, 6:8] = [spec.width / 20., spec.length / 20.]
    features[:, 8] = 1. / RATE
    features[:, 9] = mask
    features[:, 13] = np.clip(nearest, 0, 1)
    for ev in events:
        if ev.get("type") not in CONTACT_TYPES[1:]:
            continue
        idx = int(round((ev["t"] - grid[0]) * RATE))
        if 0 <= idx < N_STEPS:
            col = 9 + CONTACT_TYPES.index(ev["type"])
            features[idx, col] = max(features[idx, col], np.clip(ev.get("confidence", .5), 0, 1))
    return RayWindow(grid, interp, cam, features, mask, nearest)


def make_network(hidden=64):
    # Torch is loaded only by training/the optional trajectory worker stage.
    import torch
    from torch import nn

    class TrajectoryNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Sequential(nn.Linear(FEATURES, hidden), nn.SiLU())
            self.sequence = nn.GRU(hidden, hidden, num_layers=2, batch_first=True,
                                   bidirectional=True)
            self.depth = nn.Linear(hidden * 2, 1)
            self.contacts = nn.Linear(hidden * 2, 4)

        def forward(self, features):
            seq, _ = self.sequence(self.embedding(features))
            log_depth = self.depth(seq).squeeze(-1)
            # Broad numerical bounds on distance, not a sport/speed clamp.
            distance = 10. * torch.exp(log_depth.clamp(-4., 3.))
            xyz = features[..., 3:6] * 20. + features[..., :3] * distance[..., None]
            return xyz, self.contacts(seq), log_depth

    return TrajectoryNet()


class TrajectoryModel:
    def __init__(self, path: Path):
        import torch
        payload = path.read_bytes()
        self.sha256 = hashlib.sha256(payload).hexdigest()
        checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
        if checkpoint.get("version") != MODEL_VERSION:
            raise ValueError("unsupported trajectory checkpoint version")
        if checkpoint.get("rate") != RATE:
            raise ValueError("trajectory checkpoint time grid does not match")
        self.metadata = checkpoint["metadata"]
        self.network = make_network(checkpoint["hidden"])
        self.network.load_state_dict(checkpoint["state_dict"])
        self.network.eval()

    def predict(self, windows: list[RayWindow]):
        import torch
        with torch.inference_mode():
            features = torch.from_numpy(np.stack([w.features for w in windows]))
            xyz, logits, _ = self.network(features)
            return xyz.numpy(), logits.softmax(-1).numpy()
