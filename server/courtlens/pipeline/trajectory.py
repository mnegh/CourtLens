"""Comparison-only full-trajectory stage. Never overwrites published speeds."""
import json

import numpy as np
from sqlmodel import select

from courtlens.config import WEIGHTS_DIR, clip_dir
from courtlens.court.spec import get_spec
from courtlens.db import clip_events, session
from courtlens.db.models import Calibration, Shot
from courtlens.pipeline.track_clock import track_timestamps
from courtlens.models_ml.trajectory import (
    CONTACT_TYPES, N_STEPS, RATE, WINDOW_S, TrajectoryModel, encode_window,
)

MODEL_PATH = WEIGHTS_DIR / "trajectory_candidate.pt"


def track_observations(track):
    """Use explicit timestamps when supplied; CFR ingest uses frame/fps."""
    points = track.get("points_raw") or track["points"]
    times = track_timestamps(track, len(points))
    pixels = np.array([p if p is not None else [np.nan, np.nan] for p in points], dtype=float).reshape(-1, 2)
    if "accepted" not in track:
        raise ValueError("track lacks genuine-observation mask; rebuild tracking")
    observed = np.asarray(track["accepted"], dtype=bool)
    if len(times) != len(points) or len(observed) != len(points):
        raise ValueError("track timestamps/mask length mismatch")
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("track timestamps must increase strictly")
    return times, pixels, observed & np.isfinite(pixels).all(axis=1)


def launch_speed(times, xyz, hit_t, end_t=None):
    """One-sided local quadratic derivative AT contact, in km/h.

    Avoid differentiating across the hit or a subsequent predicted contact.
    No fixed number of source-video frames and no ground-plane projection.
    """
    times, xyz = np.asarray(times), np.asarray(xyz)
    end = min(hit_t + .20, end_t if end_t is not None else hit_t + .20)
    mask = (times >= hit_t - 1e-8) & (times < end - 1e-8) & np.isfinite(xyz).all(axis=1)
    if mask.sum() < 4 or np.ptp(times[mask]) < .09:
        return None
    t = times[mask] - hit_t
    coef, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(t)), t, t * t]), xyz[mask], rcond=None)
    return float(np.linalg.norm(coef[1]) * 3.6)


def observation_spans(track, n):
    """Inclusive tracker spans, split again at known camera cuts.

    Missing metadata supports older artifacts. An explicit empty list means no
    established identity, and must not silently turn into a whole-clip span.
    """
    spans = track.get("segments", [[0, n-1]])
    cuts = sorted({int(f) for f in track.get("break_frames", []) if 0 < f < n})
    result = []
    previous = -1
    for first, last in spans:
        if not (0 <= first <= last < n) or first <= previous:
            raise ValueError("invalid or overlapping track segments")
        bounds = [first] + [f for f in cuts if first < f <= last] + [last+1]
        result.extend((a, b-1) for a, b in zip(bounds, bounds[1:]))
        previous = last
    return result


def flight_speed(times, xyz, hit_t, end_t=None):
    """Validate a local free-flight fit; reject, never clamp or repair its speed.

    These deliberately broad engineering tolerances are NOT a confidence model.
    Contacts must end the fit before the acceleration check is meaningful.
    """
    end = min(hit_t+.20, end_t if end_t is not None else hit_t+.20)
    use = (times >= hit_t-1e-8) & (times < end-1e-8)
    t, p = times[use]-hit_t, xyz[use]
    if len(t) < 4 or np.ptp(t) < .09 or not np.isfinite(p).all():
        return None, "insufficient_trajectory_support", {}
    if (p[:, 2] < 0).any():
        return None, "below_floor", {}
    design = np.column_stack([np.ones(len(t)), t, t*t])
    coef, *_ = np.linalg.lstsq(design, p, rcond=None)
    residual = float(np.max(np.linalg.norm(p-design@coef, axis=1)))
    acceleration = float(np.linalg.norm(2*coef[2]))
    diagnostics = {"fit_max_residual_m": residual, "fit_acceleration_m_s2": acceleration}
    if residual > .20:
        return None, "unstable_trajectory", diagnostics
    if acceleration > 120:
        return None, "implausible_acceleration", diagnostics
    return float(np.linalg.norm(coef[1])*3.6), None, diagnostics


def reconstruct(track, calibration, spec, events, model, on_progress=lambda _: None):
    times, pixels, observed = track_observations(track)
    if not len(times):
        raise ValueError("empty track")
    spans = observation_spans(track, len(times))
    grid = times[0] + np.arange(int(np.floor((times[-1]-times[0])*RATE))+1)/RATE
    sums, weights = np.zeros((len(grid), 3)), np.zeros(len(grid))
    contacts = np.zeros((len(grid), 4))
    ordered_events = sorted(events, key=lambda ev: ev["t"])
    event_times = np.array([ev["t"] for ev in ordered_events])

    def predict(start, first, last):
        lo = max(first, np.searchsorted(times, start-1e-8))
        hi = min(last+1, np.searchsorted(times, start+WINDOW_S, side="right"))
        sl = slice(lo, hi)
        if observed[sl].sum() < 4 or np.ptp(times[sl][observed[sl]]) < .09:
            return None
        elo = np.searchsorted(event_times, start-.5/RATE)
        ehi = np.searchsorted(event_times, min(start+WINDOW_S+.5/RATE, times[last]), side="right")
        window = encode_window(times[sl], pixels[sl], observed[sl], calibration, spec,
                               ordered_events[elo:ehi], start)
        xyz, probs = model.predict([window])
        supported = ((window.nearest_s <= .12) & (window.times >= times[first]-1e-8)
                     & (window.times <= times[last]+1e-8))
        return window, xyz[0], probs[0], supported

    # Display paths may overlap within an identity, never across its boundary.
    jobs = []
    for first, last in spans:
        a, b = np.searchsorted(grid, [times[first]-1e-8, times[last]+1e-8])
        jobs.extend((idx, first, last) for idx in range(a, b, (N_STEPS-1)//2))
    hits = [ev for ev in ordered_events if ev["type"] == "hit"]
    total = max(1, len(jobs)+len(hits))
    raw_supported = below_floor = 0
    for count, (idx, first, last) in enumerate(jobs):
        prediction = predict(grid[idx], first, last)
        if prediction is not None:
            window, p, probs, supported = prediction
            n = min(N_STEPS, len(grid)-idx)
            finite = np.isfinite(p).all(axis=1)
            raw_supported += int((supported & finite).sum())
            below_floor += int((supported & finite & (p[:, 2] < 0)).sum())
            valid = supported & finite & (p[:, 2] >= 0)
            w = np.maximum(.1, np.sin(np.linspace(0, np.pi, N_STEPS)))[:n]*valid[:n]
            sums[idx:idx+n] += np.where(valid[:n, None], p[:n], 0)*w[:, None]
            contacts[idx:idx+n] += probs[:n]*w[:, None]
            weights[idx:idx+n] += w
        on_progress((count+1)/total)
    xyz = np.full_like(sums, np.nan)
    good = weights > 0
    xyz[good] = sums[good]/weights[good, None]
    contacts[good] /= weights[good, None]

    estimates = []
    cal_error = calibration.get("pose_reproj_error_px")
    span_ends = np.array([times[b] for a, b in spans])
    for count, ev in enumerate(hits):
        t = ev["t"]
        # A contact may be hidden immediately before the outgoing segment.
        # Never collect observations from two identities to pass the evidence gate.
        si = np.searchsorted(span_ends, t-1e-8)
        span = spans[si] if si < len(spans) else None
        speed, reason, diagnostics = None, None, {}
        real_count = 0
        if span is not None:
            a, b = span
            seen = times[a:b+1][observed[a:b+1]]
            post = seen[(seen >= t-1e-8) & (seen <= t+.2+1e-8)]
            real_count = len(post)
        if real_count < 4:
            reason = "insufficient_observed_points"
        elif post[0]-t > .08:
            reason = "contact_occluded"
        elif cal_error is not None and cal_error > 8:
            reason = "poor_calibration"
        else:
            prediction = predict(t, *span)
            if prediction is None:
                reason = "insufficient_trajectory_support"
            else:
                window, p, probs, supported = prediction
                # Model training starts at a hit. Use that same origin for every
                # contact instead of differentiating arbitrarily blended windows.
                future = np.where((window.times > t+.06) & (probs[:, 1:].max(axis=1) > .8)
                                  & supported)[0]
                end = window.times[future[0]] if len(future) else t+.20
                # Human/confirmed contacts also end flight. Weak automatic hints
                # remain soft features (a mislabeled bounce must not force depth).
                verified = [e["t"] for e in ordered_events if t+1e-8 < e["t"] < end
                            and e.get("source") in ("manual", "confirmed", "human")]
                end = min([end, *verified])
                p = p.copy()
                p[~supported] = np.nan
                speed, reason, diagnostics = flight_speed(window.times, p, t, end)
        estimates.append({"frame": ev.get("frame"), "t": t,
            "speed_kmh": speed if reason is None else None,
            "method": "trajectory_gru_contact_v2", "reference": "racket_contact",
            "observed_points": int(real_count), "reason": reason,
            "diagnostics": diagnostics,
            # Old uncertainty calibration does not cover the changed inference.
            "synthetic_error_band_kmh": None})
        on_progress((len(jobs)+count+1)/total)
    return {"mode": "comparison_only", "time_base": "seconds", "rate": RATE,
            "times_s": grid.tolist(),
            "points_3d": [p.tolist() if np.isfinite(p).all() else None for p in xyz],
            "contact_classes": CONTACT_TYPES, "contact_probabilities": contacts.tolist(),
            "shots": estimates, "model_metadata": model.metadata,
            "inference": {"version": 2, "speed_window_origin": "racket_contact",
                "max_fit_residual_m": .20, "max_fit_acceleration_m_s2": 120,
                "path_window_supported_samples": raw_supported,
                "path_window_below_floor_rejections": below_floor,
                "uncertainty_calibrated": False}}

def run(clip_id, on_progress):
    if not MODEL_PATH.exists():
        raise ValueError("train a trajectory candidate before requesting comparison")
    with session() as s:
        cal = s.exec(select(Calibration).where(Calibration.clip_id == clip_id)).first()
        evs = list(s.exec(clip_events(clip_id)))
        shots = list(s.exec(select(Shot).where(Shot.clip_id == clip_id)))
    if cal is None:
        raise ValueError("full camera calibration required")
    calibration = json.loads(cal.result_json)
    if not calibration.get("camera_matrix"):
        raise ValueError("full camera pose required")
    cdir = clip_dir(clip_id)
    track = json.loads((cdir / "track.json").read_text())
    times, _, _ = track_observations(track)
    events = [{"frame": e.frame, "t": float(times[e.frame]), "type": e.type,
               "confidence": e.confidence, "source": e.source} for e in evs if 0 <= e.frame < len(times)]
    model = TrajectoryModel(MODEL_PATH)
    result = reconstruct(track, calibration, get_spec(cal.sport), events, model, on_progress)
    old = {s.hit_frame: s.speed_kmh_3d if s.speed_kmh_3d is not None else s.speed_kmh for s in shots}
    for shot in result["shots"]:
        shot["baseline_kmh"] = old.get(shot["frame"])
    result["model_sha256"] = model.sha256
    result["calibration_id"] = cal.id
    temporary = cdir / "trajectory_comparison.partial.json"
    try:
        temporary.write_text(json.dumps(result, allow_nan=False))
        on_progress(1.)
        temporary.replace(cdir / "trajectory_comparison.json")
    finally:
        temporary.unlink(missing_ok=True)
    return {}
