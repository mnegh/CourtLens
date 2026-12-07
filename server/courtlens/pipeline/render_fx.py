"""render_fx stage: pose + ball trail + event impacts + speed/call chips +
minimap + scoreboard -> render_fx.mp4."""

import json
from typing import Callable

import numpy as np
from sqlmodel import select

from courtlens.config import clip_dir
from courtlens.db import clip_events, session
from courtlens.db.models import Clip, Rally, Shot
from courtlens.court.spec import get_spec
from courtlens.effects.impact import ImpactDrawer
from courtlens.effects.minimap_pip import MinimapPip
from courtlens.effects.pose_overlay import PoseOverlay
from courtlens.effects.renderer import render_video
from courtlens.effects.scoreboard import ScoreboardDrawer
from courtlens.effects.trail import TrailDrawer
from courtlens.pipeline.scoring import score_timeline


def run(clip_id: str, on_progress: Callable[[float], None]) -> dict:
    cdir = clip_dir(clip_id)
    track = json.loads((cdir / "track.json").read_text())
    points = track["points"]

    with session() as s:
        clip = s.get(Clip, clip_id)
        if clip is None or clip.analytics_stale:
            raise ValueError("analysis must be rebuilt before rendering")
        events = list(s.exec(clip_events(clip_id)))
        shots = list(s.exec(select(Shot).where(Shot.clip_id == clip_id)))
        rallies = list(
            s.exec(
                select(Rally).where(Rally.clip_id == clip_id).order_by(Rally.index)
            )
        )
        from courtlens.db.models import Calibration

        cal = s.exec(
            select(Calibration).where(Calibration.clip_id == clip_id)
        ).first()
        sport = cal.sport if cal else "padel"

    spec_for_calls = get_spec(sport)
    ev_dicts = []
    for ev in events:
        # place the effect at the tracked ball position at the event frame
        pos = points[ev.frame] if ev.frame < len(points) and points[ev.frame] else None
        call = None
        if (
            sport == "tennis"
            and ev.type == "floor_bounce"
            and ev.court_x is not None
        ):
            eps = 0.05
            x, y = ev.court_x, ev.court_y
            if (x < -eps or x > spec_for_calls.width + eps
                    or y < -eps or y > spec_for_calls.length + eps):
                call = "OUT"
            elif x < 1.372 - eps or x > spec_for_calls.width - 1.372 + eps:
                call = "ALLEY"
        ev_dicts.append(
            {
                "frame": ev.frame,
                "type": ev.type,
                "x": pos[0] if pos else None,
                "y": pos[1] if pos else None,
                "call": call,
            }
        )
    # displayed speed: the 3D physics fit is free of ground-plane parallax,
    # so it wins over the homography estimate whenever it converged
    shot_dicts = [
        {"hit_frame": sh.hit_frame, "speed_kmh": sh.speed_kmh_3d or sh.speed_kmh}
        for sh in shots
    ]

    trail = TrailDrawer(points, track["segments"], track["width"], track["fps"])
    impact = ImpactDrawer(ev_dicts, shot_dicts, track["width"], track["fps"])
    pose = None
    players_file = cdir / "players.json"
    if players_file.exists():
        players = json.loads(players_file.read_text())
        if any(p.get("kps") for v in players["frames"].values() for p in v):
            pose = PoseOverlay(players, get_spec(sport).length / 2,
                               track["width"])
    timeline = score_timeline([r.winner for r in rallies],
                              golden_point=clip.golden_point, best_of=clip.best_of)
    scoreboard = ScoreboardDrawer(
        [{"end_frame": r.end_frame, "winner": r.winner} for r in rallies],
        timeline, track["width"], fps=track["fps"],
    )
    spec = get_spec(sport)
    minimap = MinimapPip(
        spec.lines, spec.width, spec.length,
        [
            {"frame": ev.frame, "court_x": ev.court_x, "court_y": ev.court_y}
            for ev in events
            if ev.type == "floor_bounce"
        ],
        track["width"], track["height"],
        sport=sport, fps=track["fps"],
    )

    def draw(frame: np.ndarray, idx: int) -> np.ndarray:
        if pose is not None:
            frame = pose(frame, idx)
        return scoreboard(minimap(impact(trail(frame, idx), idx), idx), idx)

    render_video(cdir / "video.mp4", cdir / "render_fx.mp4", draw, on_progress)
    print(f"[render_fx] {clip_id}: done ({len(ev_dicts)} events, {len(shot_dicts)} shots)")
    return {}
