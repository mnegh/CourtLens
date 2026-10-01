"""Per-shot speed estimation.

For each hit event, project the ball positions for the frames just after
contact through the ground homography and robust-fit distance over time.
Shots are derived data: recomputed whenever events change (auto-detection or
manual edits). Without a calibration only px/s is reported.

Honest limits (surfaced via confidence + the UI): the homography assumes the
ball is on the ground plane; a ball 1-2 m high projects with parallax error,
so km/h values remain approximate; there is no measured absolute-error band.
"""

import json

import numpy as np
from sqlmodel import select

from courtlens.config import clip_dir
from courtlens.court.calibrate import CourtMapper
from courtlens.db import clip_events, session
from courtlens.db.models import Calibration, Shot
from courtlens.pipeline.track_clock import track_timestamps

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
# The post-hit window may start in the outgoing segment after an occluded
# contact, but never combines different segments or treats filled points as
# independent observations. The next event also bounds the flight.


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
    fps = track["fps"]
    times = track_timestamps(track, len(points))

    mapper = None
    calibration_result = None
    sport = None
    net_y = 10.0
    pdata_path = cdir / "players.json"
    pdata = json.loads(pdata_path.read_text()) if pdata_path.exists() else {}
    pframes = {int(k): v for k, v in pdata.get("frames", {}).items()}
    stride = pdata.get("stride", 3)
    with session() as s:
        cal = s.exec(
            select(Calibration).where(Calibration.clip_id == clip_id)
        ).first()
        if cal:
            from courtlens.court.spec import get_spec
            sport = cal.sport
            calibration_result = json.loads(cal.result_json)
            net_y = get_spec(sport).length / 2
            mapper = CourtMapper(calibration_result)
        all_events = list(
            s.exec(
                clip_events(clip_id)
            )
        )
        # Reviewed rows survive detection, but their geometry/attribution
        # must follow a new calibration, track, or manually moved frame.
        for ev in all_events:
            if ev.source == "auto":
                continue
            ev.court_x = ev.court_y = None
            ev.player = ev.player_id = None
            if mapper is not None and 0 <= ev.frame < len(points) and points[ev.frame] is not None:
                xy = mapper.to_court(np.array([points[ev.frame]]))[0]
                ev.court_x, ev.court_y = map(float, xy)
                if ev.type == "hit":
                    nearby = [p for f in range(ev.frame - 2 * stride, ev.frame + 2 * stride + 1)
                              for p in pframes.get(f, [])]
                    best = min(nearby, key=lambda p: float(np.linalg.norm(np.array(p["feet_court"]) - xy)), default=None)
                    if best is not None and np.linalg.norm(np.array(best["feet_court"]) - xy) < 6.0:
                        ev.player = "near" if best["feet_court"][1] < net_y else "far"
                        ev.player_id = best.get("pid")
            s.add(ev)
        s.commit()
        for ev in all_events:
            s.refresh(ev)
    hits = [ev for ev in all_events if ev.type == "hit"]
    event_frames = sorted(ev.frame for ev in all_events)

    # post-hit window scaled to the clip's frame rate (see REF_FPS note)
    fscale = max(1, round(float(fps or REF_FPS) / REF_FPS))
    skip = POST_HIT_SKIP * fscale
    window = POST_HIT_WINDOW * fscale

    shots = []
    for hit in hits:
        if not 0 <= hit.frame < len(times):
            continue
        # Preserve the tuned CFR durations, using elapsed time for explicit
        # clocks so a delayed frame cannot stretch the outgoing fit window.
        start = times[hit.frame]+skip/fps
        end = times[hit.frame]+(skip+window)/fps
        f0 = int(np.searchsorted(times, start-1e-8))
        f1 = int(np.searchsorted(times, end+1e-8, side='right'))-1
        next_ev = next((f for f in event_frames if f > hit.frame + 2), None)
        if next_ev is not None:
            f1 = min(f1, next_ev)
        next_cut = next((f for f in sorted(track.get("break_frames", [])) if f > hit.frame), None)
        if next_cut is not None:
            f1 = min(f1, next_cut-1)
        frames = [f for f in range(f0, f1 + 1) if 0 <= f < len(points) and points[f]]
        # Occlusion may end at a new outgoing segment. Once that flight
        # starts, never combine it with another ball identity in the fit.
        if frames and track.get("segments"):
            span = next(((s, e) for s, e in track["segments"] if s <= frames[0] <= e), None)
            frames = [f for f in frames if span and span[0] <= f <= span[1]]
        if track.get("accepted") is not None:
            frames = [f for f in frames if track["accepted"][f]]
        if len(frames) < MIN_FIT_FRAMES:
            continue
        px = np.array([points[f] for f in frames])
        ts = times[frames]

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

    from courtlens.pipeline.service_speed import update_service_speeds
    update_service_speeds(cdir, track, all_events, shots,
                         calibration_result, sport)
    with session() as s:
        for old in s.exec(select(Shot).where(Shot.clip_id == clip_id)):
            s.delete(old)
        for shot in shots:
            s.add(shot)
        s.commit()
    return len(shots)
