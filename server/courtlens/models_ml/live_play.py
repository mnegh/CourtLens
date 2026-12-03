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
import json

import numpy as np

from courtlens.config import WEIGHTS_DIR

BACKBONE = "facebook/dinov2-large"
INP_W, INP_H = 518, 294
RATE_HZ = 7.5
SCALES_S = (1.0, 3.0)
WEIGHTS = WEIGHTS_DIR / "live_play_padel.npz"
# Venue-invariant structured physical play-state classifier (ball + players +
# court speed + net crossings + swing density, no audio). Fused with DINOv2
# before HMM smoothing to prevent unseen-venue logit collapse (train LOVO
# frame AUC 0.864 -> 0.923, S2 F1 0.514 -> 0.569).
STRUCT_WEIGHTS = WEIGHTS_DIR / "live_play_struct_padel.json"
FUSE_DINO_WEIGHT = 0.45
FUSE_THRESHOLD = 0.45
STRUCT_SCALES_S = (1.0, 3.0)
_STRUCT_BASE_NAMES = (
    "frac_tr", "sp_med", "sp_p90", "cs_p90", "in_box", "far_pl", "cy_rng",
    "net_cross", "sw_max", "sw_n80", "p_spd_med", "p_spd_p90", "y_spr", "n_pl",
)
STRUCT_FEATURES = tuple(f"{name}_{int(s)}s" for s in STRUCT_SCALES_S for name in _STRUCT_BASE_NAMES)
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


def extract_struct_features(
    track: dict,
    pdata: dict,
    sample_frames: list[int],
    mapper,
    swing_booster=None,
    net_y: float = 10.0,
) -> np.ndarray:
    """Venue-invariant physical signals at each clip sample frame (no audio)."""
    from courtlens.pipeline import swing_hits as sw_mod

    pts = track.get("points_raw") or track["points"]
    acc = track.get("accepted") or [p is not None for p in pts]
    fps = float(track.get("fps") or 30.0)
    w = float(track.get("width") or 1920.0)
    n_pts = len(pts)
    stride = int(pdata.get("stride", 3))
    pfr = {int(k): v for k, v in pdata.get("frames", {}).items()}

    if swing_booster is None:
        swing_booster = sw_mod.load_booster()
    if swing_booster is not None:
        sw_frames, sw_p, _ = sw_mod.swing_series(track, pdata, swing_booster)
        sw_fr_arr = np.asarray(sw_frames, dtype=np.float64)
    else:
        sw_fr_arr = np.zeros(0, dtype=np.float64)
        sw_p = np.zeros(0, dtype=np.float64)

    in_box = np.zeros(n_pts, dtype=np.float32)
    dist_pl = np.full(n_pts, 5.0, dtype=np.float32)
    tracked = np.zeros(n_pts, dtype=np.float32)
    speed_px = np.zeros(n_pts, dtype=np.float32)
    court_xy = np.full((n_pts, 2), np.nan, dtype=np.float32)
    court_spd = np.zeros(n_pts, dtype=np.float32)
    net_cross = np.zeros(n_pts, dtype=np.float32)

    valid_idx = [i for i in range(n_pts) if pts[i] is not None and acc[i]]
    if valid_idx:
        arr = np.asarray([pts[i] for i in valid_idx], dtype=np.float64)
        c_arr = mapper.to_court(arr) if mapper is not None else np.zeros((len(valid_idx), 2))
        for k, i in enumerate(valid_idx):
            tracked[i] = 1.0
            court_xy[i] = c_arr[k]
            j = int(round(i / stride)) * stride
            ps = pfr.get(j, [])
            x, y = pts[i]
            if ps:
                hit = any(
                    b[0] - 0.1 * (b[2] - b[0]) <= x <= b[2] + 0.1 * (b[2] - b[0])
                    and b[1] - 0.1 * (b[3] - b[1]) <= y <= b[3]
                    for q in ps for b in [q["box"]]
                )
                in_box[i] = float(hit)
                dist_pl[i] = min(
                    float(np.hypot(x - (q["box"][0] + q["box"][2]) / 2,
                                   y - (q["box"][1] + q["box"][3]) / 2))
                    / max(1.0, q["box"][3] - q["box"][1])
                    for q in ps
                )
        max_dt = max(2, round(0.1 * fps))
        for k in range(1, len(valid_idx)):
            i0, i1 = valid_idx[k - 1], valid_idx[k]
            dt = i1 - i0
            if dt <= max_dt:
                sp = float(np.linalg.norm(arr[k] - arr[k - 1])) / dt * fps * 1920.0 / w
                speed_px[i1] = min(sp, 4000.0)
                if mapper is not None:
                    cs = float(np.linalg.norm(c_arr[k] - c_arr[k - 1])) / dt * fps
                    court_spd[i1] = min(cs, 50.0)
                    if (c_arr[k - 1, 1] - net_y) * (c_arr[k, 1] - net_y) < 0:
                        net_cross[i1] = 1.0

    rows = []
    for f in sample_frames:
        f = int(f)
        feats: list[float] = []
        for win_s in STRUCT_SCALES_S:
            h = max(2, int(round(win_s * fps)))
            lo, hi = max(0, f - h), min(n_pts - 1, f + h)
            sl = slice(lo, hi + 1)
            tr_w = tracked[sl]
            n_tr = float(tr_w.sum())
            frac_tr = n_tr / max(1, hi - lo + 1)
            if n_tr >= 3:
                m = tr_w > 0
                sp_med = float(np.median(speed_px[sl][m]))
                sp_p90 = float(np.percentile(speed_px[sl][m], 90))
                cs_p90 = float(np.percentile(court_spd[sl][m], 90))
                ib = float(in_box[sl][m].mean())
                far_pl = float((dist_pl[sl][m] > 1.0).mean())
                cy = court_xy[sl, 1][m]
                cy_rng = float(min(25.0, np.ptp(cy))) if mapper is not None else 0.0
                nc = float(net_cross[sl].sum())
            else:
                sp_med = sp_p90 = cs_p90 = ib = far_pl = cy_rng = nc = 0.0
            if len(sw_fr_arr):
                sw_m = (sw_fr_arr >= lo) & (sw_fr_arr <= hi)
                sw_max = float(sw_p[sw_m].max()) if sw_m.any() else 0.0
                sw_n80 = float((sw_p[sw_m] >= 0.80).sum()) / max(1.0, 2.0 * win_s) if sw_m.any() else 0.0
            else:
                sw_max = sw_n80 = 0.0
            p_spds: list[float] = []
            y_spreads: list[float] = []
            n_players: list[int] = []
            a0 = int((lo // stride) * stride)
            for fr in range(a0, hi + 1, stride):
                ps = pfr.get(fr, [])
                n_players.append(len(ps))
                if len(ps) >= 2:
                    ys = [q["feet_court"][1] for q in ps if q.get("feet_court")]
                    if len(ys) >= 2:
                        y_spreads.append(float(np.ptp(ys)))
                ps_next = pfr.get(fr + stride, [])
                if ps and ps_next:
                    nb = {q.get("pid"): q for q in ps_next if q.get("pid") and q.get("feet_court")}
                    for q in ps:
                        qn = nb.get(q.get("pid"))
                        if qn is not None and q.get("feet_court"):
                            d = float(np.hypot(qn["feet_court"][0] - q["feet_court"][0],
                                               qn["feet_court"][1] - q["feet_court"][1]))
                            p_spds.append(min(6.0, d * fps / stride))
            p_spd_med = float(np.median(p_spds)) if p_spds else 0.0
            p_spd_p90 = float(np.percentile(p_spds, 90)) if p_spds else 0.0
            y_spr = float(np.median(y_spreads)) if y_spreads else 0.0
            n_pl = float(np.mean(n_players)) if n_players else 0.0
            feats.extend([
                frac_tr, sp_med, sp_p90, cs_p90, ib, far_pl, cy_rng, nc,
                sw_max, sw_n80, p_spd_med, p_spd_p90, y_spr, n_pl,
            ])
        rows.append(feats)
    return np.asarray(rows, dtype=np.float32)


class StructClassifier:
    """Standardized logistic regression on venue-invariant physical play-state signals."""

    def __init__(self, path: Path = STRUCT_WEIGHTS):
        d = json.loads(Path(path).read_text())
        if tuple(d["features"]) != STRUCT_FEATURES:
            raise ValueError(f"{path}: feature mismatch")
        self.mean = np.asarray(d["mean"], dtype=np.float64)
        self.scale = np.asarray(d["scale"], dtype=np.float64)
        self.coef = np.asarray(d["coef"], dtype=np.float64)
        self.intercept = float(d["intercept"])
        self.threshold = float(d.get("threshold", FUSE_THRESHOLD))
        self.fuse_dino_weight = float(d.get("fuse_dino_weight", FUSE_DINO_WEIGHT))
        self.fuse_threshold = float(d.get("fuse_threshold", FUSE_THRESHOLD))

    @staticmethod
    def available(path: Path = STRUCT_WEIGHTS) -> bool:
        return Path(path).exists()

    def predict(self, feats: np.ndarray) -> np.ndarray:
        X = (np.asarray(feats, dtype=np.float64) - self.mean) / self.scale
        return 1.0 / (1.0 + np.exp(-(X @ self.coef + self.intercept)))


def fuse_probabilities(
    p_dino: np.ndarray, p_struct: np.ndarray, dino_weight: float = FUSE_DINO_WEIGHT
) -> np.ndarray:
    """Convex probability fusion of visual (DINOv2) and physical (structured) gates."""
    return dino_weight * np.asarray(p_dino, dtype=np.float64) + (1.0 - dino_weight) * np.asarray(p_struct, dtype=np.float64)
