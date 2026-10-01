"""WASB-SBDT ball detector (BMVC 2023, MIT) — HRNet heatmap model wrapper.

Weights: data/weights/wasb_tennis.pth.tar (tennis pretrain; padel go/no-go in P2).
Input: sliding windows of 3 consecutive RGB frames, resized to 512x288 and
ImageNet-normalized, concatenated channel-wise (9ch). Output: one heatmap per
input frame; blob centroids (connected components, heatmap-weighted) become
per-frame (x, y, confidence) detections in original video pixels.
"""

from pathlib import Path

import cv2
import numpy as np
import torch

from courtlens.models_ml.hrnet import HRNet

INP_W, INP_H = 512, 288
FRAMES_IN = 3
SCORE_THRESHOLD = 0.5
# Candidate blobs down to this peak are kept for trajectory-gated recovery:
# the tracker's Kalman prediction decides whether a faint blob is the ball.
CANDIDATE_THRESHOLD = 0.2
MAX_CANDIDATES = 3
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Mirrors src/configs/model/wasb.yaml in the WASB-SBDT repo.
WASB_CFG = {
    "name": "hrnet",
    "frames_in": FRAMES_IN,
    "frames_out": FRAMES_IN,
    "inp_height": INP_H,
    "inp_width": INP_W,
    "out_height": INP_H,
    "out_width": INP_W,
    "rgb_diff": False,
    "out_scales": [0],
    "MODEL": {
        "EXTRA": {
            "FINAL_CONV_KERNEL": 1,
            "PRETRAINED_LAYERS": ["*"],
            "STEM": {"INPLANES": 64, "STRIDES": [1, 1]},
            "STAGE1": {"NUM_MODULES": 1, "NUM_BRANCHES": 1, "BLOCK": "BOTTLENECK",
                       "NUM_BLOCKS": [1], "NUM_CHANNELS": [32], "FUSE_METHOD": "SUM"},
            "STAGE2": {"NUM_MODULES": 1, "NUM_BRANCHES": 2, "BLOCK": "BASIC",
                       "NUM_BLOCKS": [2, 2], "NUM_CHANNELS": [16, 32], "FUSE_METHOD": "SUM"},
            "STAGE3": {"NUM_MODULES": 1, "NUM_BRANCHES": 3, "BLOCK": "BASIC",
                       "NUM_BLOCKS": [2, 2, 2], "NUM_CHANNELS": [16, 32, 64],
                       "FUSE_METHOD": "SUM"},
            "STAGE4": {"NUM_MODULES": 1, "NUM_BRANCHES": 4, "BLOCK": "BASIC",
                       "NUM_BLOCKS": [2, 2, 2, 2], "NUM_CHANNELS": [16, 32, 64, 128],
                       "FUSE_METHOD": "SUM"},
            "DECONV": {"NUM_DECONVS": 0, "KERNEL_SIZE": [], "NUM_BASIC_BLOCKS": 2},
        },
        "INIT_WEIGHTS": True,
    },
}


def _blobs(hm: np.ndarray, *, threshold: float = CANDIDATE_THRESHOLD,
           max_candidates: int = MAX_CANDIDATES) -> list[tuple[float, float, float]]:
    """Heatmap-weighted centroids of connected components above the candidate
    threshold, as (x, y, peak) sorted by peak desc. Optional threshold and
    candidate limit support offline availability probes; production defaults
    remain CANDIDATE_THRESHOLD and MAX_CANDIDATES.

    peak (the component's max heatmap value, in [0, 1]) is the confidence:
    >= SCORE_THRESHOLD is a standalone detection, below that the blob is only
    trusted when it matches the tracker's trajectory prediction."""
    if not 0 <= threshold <= 1 or max_candidates < 1:
        raise ValueError('invalid candidate threshold or limit')
    if hm.max() <= threshold:
        return []
    _, hm_th = cv2.threshold(hm, threshold, 1, cv2.THRESH_BINARY)
    n_labels, labels = cv2.connectedComponents(hm_th.astype(np.uint8))
    out = []
    for m in range(1, n_labels):
        ys, xs = np.where(labels == m)
        ws = hm[ys, xs]
        x = float((xs * ws).sum() / ws.sum())
        y = float((ys * ws).sum() / ws.sum())
        out.append((x, y, float(ws.max())))
    out.sort(key=lambda b: b[2], reverse=True)
    return out[:max_candidates]


def _best_blob(hm: np.ndarray) -> tuple[float, float, float] | None:
    """Top standalone detection (peak >= SCORE_THRESHOLD), or None."""
    blobs = _blobs(hm)
    if blobs and blobs[0][2] > SCORE_THRESHOLD:
        return blobs[0]
    return None


class BallDetector:
    def __init__(self, weights_path: Path, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = HRNet(WASB_CFG)
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval().to(self.device)

    def preprocess(self, frames_bgr: list[np.ndarray]) -> torch.Tensor:
        """3 consecutive BGR frames -> 1x9xHxW normalized tensor."""
        chans = []
        for f in frames_bgr:
            rgb = cv2.cvtColor(
                cv2.resize(f, (INP_W, INP_H), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGB,
            ).astype(np.float32) / 255.0
            rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
            chans.append(torch.from_numpy(rgb).permute(2, 0, 1))
        return torch.cat(chans, dim=0).unsqueeze(0)

    def _heatmaps(self, batch: torch.Tensor) -> np.ndarray:
        """B x 9 x H x W input batch -> B x 3 x H x W sigmoid heatmaps.

        The one backend-specific method: everything either side of it
        (preprocess, blob extraction, coordinate scaling) is shared with
        OrtBallDetector below."""
        with torch.no_grad():
            out = self.model(batch.to(self.device))[0]  # scale 0
            return torch.sigmoid(out).cpu().numpy()

    def detect_windows(
        self, windows: list[list[np.ndarray]], src_size: tuple[int, int]
    ) -> list[list[tuple[float, float, float]]]:
        """Batch of 3-frame windows -> flat per-frame candidate lists in source
        pixels, each [(x, y, peak), ...] sorted by peak desc (may be empty).

        src_size: (width, height) of the original frames.
        """
        batch = torch.cat([self.preprocess(w) for w in windows])
        hms = self._heatmaps(batch)
        sx, sy = src_size[0] / INP_W, src_size[1] / INP_H
        results: list[list[tuple[float, float, float]]] = []
        for b in range(hms.shape[0]):
            for c in range(hms.shape[1]):
                results.append(
                    [(x * sx, y * sy, s) for x, y, s in _blobs(hms[b, c])]
                )
        return results


class OrtBallDetector(BallDetector):
    """Same detector, ONNX Runtime backend (CPU execution provider).

    The edge deployment path (P6): the .onnx artifact from
    scripts/export_onnx.py carries the whole forward pass including
    sigmoid, so only _heatmaps changes. Detection parity vs the torch
    backend is graded by that script (120/120 identical on real frames,
    PROGRESS 2026-08-02). Preprocessing still routes through torch
    tensors for code-sharing; a torch-free edge build would rewrite
    preprocess() in numpy — the arithmetic is identical.
    """

    def __init__(self, onnx_path: Path):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        # all graph fusions on; single intra-op pool sized by ORT
        opts.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        self.sess = ort.InferenceSession(
            str(onnx_path), sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def _heatmaps(self, batch: torch.Tensor) -> np.ndarray:
        return self.sess.run(None, {"frames": batch.numpy()})[0]
