"""Live-play (rally in progress vs dead ball) probability from frozen image embeddings.

Frames are resized to 518x294 (whole frame, BGR->RGB, INTER_AREA), passed through
a frozen DINOv2-large backbone (Apache-2.0, HF facebook/dinov2-large) in fp16,
and summarised as [CLS, mean patch token]. Per sample, the classifier sees the
embedding plus its mean over +-1 s and +-3 s of samples, then an ensemble of
StandardScaler -> PCA -> logistic pipelines (exported to plain numpy arrays in
data/weights/live_play_padel.npz) averages p(live).

Trained on VLM pseudo-labels of unlabelled amateur padel footage; see
the unseen-venue benchmark notes (2026-11-28) and play_state_model.py.
Mirrors play_embed.py exactly (checked numerically).
"""
from pathlib import Path

import numpy as np

from courtlens.config import WEIGHTS_DIR

BACKBONE = "facebook/dinov2-large"
INP_W, INP_H = 518, 294
RATE_HZ = 7.5
SCALES_S = (1.0, 3.0)
WEIGHTS = WEIGHTS_DIR / "live_play_padel.npz"
# Two-state HMM smoothing of p(live): switch probability per sample (7.5 Hz).
# Chosen on the train venues (event F1 0.500 -> 0.514); 0 disables.
SWITCH = 0.01


class Embedder:
    def __init__(self, device="cuda"):
        import torch
        from transformers import AutoModel
        self.torch = torch
        self.device = device
        self.model = AutoModel.from_pretrained(BACKBONE).to(device).half().eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @staticmethod
    def prepare(img_bgr):
        import cv2
        img = cv2.resize(img_bgr, (INP_W, INP_H), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        return np.ascontiguousarray(img)

    def __call__(self, batch_rgb: list) -> np.ndarray:
        torch = self.torch
        with torch.no_grad():
            x = torch.from_numpy(np.stack(batch_rgb)).to(self.device).permute(0, 3, 1, 2).half() / 255.0
            x = (x - self.mean) / self.std
            h = self.model(pixel_values=x).last_hidden_state.float()
            return torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).cpu().numpy().astype(np.float16)

    def close(self):
        del self.model
        if self.device == "cuda":
            self.torch.cuda.empty_cache()


def temporal_features(emb: np.ndarray, rate_hz: float) -> np.ndarray:
    """[x, mean +-1 s, mean +-3 s] over one contiguous sample sequence."""
    x = emb.astype(np.float32)
    feats = [x]
    n = len(x)
    c = np.vstack([np.zeros((1, x.shape[1]), np.float32), np.cumsum(x, 0)])
    for s in SCALES_S:
        h = max(1, int(round(s * rate_hz)))
        lo = np.clip(np.arange(n) - h, 0, n)
        hi = np.clip(np.arange(n) + h + 1, 0, n)
        feats.append((c[hi] - c[lo]) / (hi - lo)[:, None])
    return np.hstack(feats)


def hmm_smooth(p: np.ndarray, switch: float = SWITCH) -> np.ndarray:
    """Forward-backward posterior of a symmetric 2-state chain whose emission
    likelihoods are (1 - p, p) (the classifier is class-balanced, prior 0.5)."""
    p = np.asarray(p, dtype=np.float64)
    if switch <= 0 or len(p) == 0:
        return p
    t = np.array([[1 - switch, switch], [switch, 1 - switch]])
    e = np.stack([1 - p, p], 1).clip(1e-6, 1)
    n = len(p)
    a = np.zeros((n, 2))
    b = np.ones((n, 2))
    a[0] = 0.5 * e[0]
    a[0] /= a[0].sum()
    for i in range(1, n):
        a[i] = (a[i - 1] @ t) * e[i]
        a[i] /= a[i].sum()
    for i in range(n - 2, -1, -1):
        b[i] = t @ (e[i + 1] * b[i + 1])
        b[i] /= b[i].sum()
    post = a * b
    return post[:, 1] / post.sum(1)


class Classifier:
    """Mean p(live) of exported scaler/PCA/logistic pipelines."""

    def __init__(self, path: Path = WEIGHTS):
        w = np.load(path)
        self.threshold = float(w["threshold"])
        self.parts = []
        for i in range(int(w["n_models"])):
            self.parts.append(tuple(w[f"m{i}_{k}"].astype(np.float64) for k in
                                    ("scale_mean", "scale_scale", "pca_mean", "pca_components", "coef", "intercept")))

    @staticmethod
    def available(path: Path = WEIGHTS) -> bool:
        return Path(path).exists()

    def predict(self, feats: np.ndarray) -> np.ndarray:
        X = feats.astype(np.float64)
        ps = []
        for sm, ss, pm, pc, coef, b in self.parts:
            z = ((X - sm) / ss - pm) @ pc.T
            ps.append(1.0 / (1.0 + np.exp(-(z @ coef.ravel() + b.ravel()[0]))))
        return np.mean(ps, 0)
