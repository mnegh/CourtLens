"""Per-shot speed estimation.

For each hit event, project the ball positions for the frames just after
contact through the ground homography and robust-fit distance over time.
Shots are derived data: recomputed whenever events change (auto-detection or
manual edits). Without a calibration only px/s is reported.

Honest limits (surfaced via confidence + the UI): the homography assumes the
ball is on the ground plane; a ball 1-2 m high projects with parallax error,
so absolute speeds carry ±10-25% error. Relative comparisons are much safer.
"""

import json

import numpy as np
from sqlmodel import select

from courtlens.config import clip_dir
from courtlens.court.calibrate import CourtMapper
from courtlens.db import clip_events, session
from courtlens.db.models import Calibration, Shot

POST_HIT_SKIP = 1  # frames after contact to skip (racket blur / direction settle)
POST_HIT_WINDOW = 7  # frames used for the fit
MIN_FIT_FRAMES = 3  # minimum observations for the fit — a count, not a duration
# SKIP and WINDOW are durations tuned at ~30 fps (skip ~0.03 s of racket
# blur, fit over ~0.27 s of flight); scale both by round(fps/REF_FPS) so
# high-fps clips keep the same real-time arc instead of half of it.
REF_FPS = 30.0
# Ground-plane speeds beyond this are parallax artifacts (ball above camera
# height projects toward the horizon), not measurements. Padel smashes top
# out well under this.
MAX_PLAUSIBLE_KMH = 220.0
# Below this the track is not following a just-hit ball (stuck on a distractor
# or a stationary interpolation) — no shot leaves the racket this slow.
MIN_PLAUSIBLE_KMH = 5.0
# Shot columns written by LATER stages (infer_spin, classify_strokes,
# segment_rallies). compute_shots rebuilds its rows from the events, so it
# carries these across for hits that survive rather than resetting them.
CARRIED_FIELDS = (
    "speed_kmh_3d", "spin", "spin_confidence", "net_clearance_m",
    "is_serve", "serve_in_box", "stroke", "stroke_confidence",
)


# NOTE: the post-hit window deliberately ignores segment boundaries — racket
# contact usually occludes the ball for a frame or two, splitting the track
# exactly at the hit. The window is bounded by the NEXT EVENT instead.


def compute_shots(clip_id: str) -> int:
    """Recompute all Shot rows for a clip from its hit events. Returns count."""
    cdir = clip_dir(clip_id)
    track_file = cdir / "track.json"
    if not track_file.exists():
        return 0
    track = json.loads(track_file.read_text())
    # raw (gated + interpolated, unsmoothed) points: the smoother's warm-up
    # bias sits exactly at segment starts, which post-hit windows usually are;
    # the velocity fit averages the jitter out itself
    points = track.get("points_raw") or track["points"]
    segments, fps = track["segments"], track["fps"]

    mapper = None
    with session() as s:
        cal = s.exec(
            select(Calibration).where(Calibration.clip_id == clip_id)
        ).first()
        if cal:
            mapper = CourtMapper(json.loads(cal.result_json))
        all_events = list(
            s.exec(
                clip_events(clip_id)
            )
        )
    hits = [ev for ev in all_events if ev.type == "hit"]
    event_frames = sorted(ev.frame for ev in all_events)

    # post-hit window scaled to the clip's frame rate (see REF_FPS note)
    fscale = max(1, round(float(fps or REF_FPS) / REF_FPS))
    skip = POST_HIT_SKIP * fscale
    window = POST_HIT_WINDOW * fscale

    shots = []
    for hit in hits:
        f0 = hit.frame + skip
        f1 = hit.frame + skip + window
        next_ev = next((f for f in event_frames if f > hit.frame + 2), None)
        if next_ev is not None:
            f1 = min(f1, next_ev)
        frames = [f for f in range(f0, f1 + 1) if f < len(points) and points[f]]
        if len(frames) < MIN_FIT_FRAMES:
            continue
        px = np.array([points[f] for f in frames])
        ts = np.array(frames, dtype=np.float64) / fps

        def fit_speed(coords: np.ndarray) -> tuple[float, float]:
            """Linear velocity fit per axis -> (|velocity|, r2).

            Unlike a cumulative path-length fit — whose distance is monotone
            even for pure jitter, so its r2 is always high — jitter averages
            out here and a near-static track fits a zero-velocity line with
            r2 ~ 0 instead of reporting garbage at high confidence."""
            a = np.vstack([ts - ts[0], np.ones_like(ts)]).T
            sol, res, *_ = np.linalg.lstsq(a, coords, rcond=None)
            ss_res = float(res.sum()) if len(res) else 0.0
            ss_tot = float(((coords - coords.mean(axis=0)) ** 2).sum())
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
            return float(np.linalg.norm(sol[0])), max(0.0, min(1.0, r2))

        speed_px, r2_px = fit_speed(px)
        speed_kmh = None
        conf = r2_px * min(1.0, len(frames) / (window * 0.8))
        if mapper is not None:
            court = mapper.to_court(px)
            speed_ms, r2_c = fit_speed(court)
            speed_kmh = speed_ms * 3.6
            conf = r2_c * min(1.0, len(frames) / (window * 0.8))
            if not (MIN_PLAUSIBLE_KMH <= speed_kmh <= MAX_PLAUSIBLE_KMH):
                speed_kmh = None  # parallax artifact / stuck track
                conf = 0.0

        shots.append(
            Shot(
                clip_id=clip_id,
                hit_frame=hit.frame,
                frames_used=len(frames),
                speed_px_s=speed_px,
                speed_kmh=speed_kmh,
                player=hit.player,
                player_id=hit.player_id,
                confidence=round(conf, 3),
            )
        )

    with session() as s:
        # Fields later stages own, carried across the rebuild for hits that
        # survive it. compute_shots runs on every single event edit, so
        # without this one review click strips the clip of its stroke
        # labels, serve flags and 3D speeds — and the review queue's own
        # serve rules go quiet because is_serve is gone.
        keep = {
            old.hit_frame: {f: getattr(old, f) for f in CARRIED_FIELDS}
            for old in s.exec(select(Shot).where(Shot.clip_id == clip_id))
        }
        for old in s.exec(select(Shot).where(Shot.clip_id == clip_id)):
            s.delete(old)
        for shot in shots:
            for field, value in keep.get(shot.hit_frame, {}).items():
                setattr(shot, field, value)
            s.add(shot)
        s.commit()
    return len(shots)
