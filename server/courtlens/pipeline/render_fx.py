"""render_fx stage: trail + hit impact rings + speed labels -> render_fx.mp4."""

import json
from typing import Callable

import numpy as np
from sqlmodel import select

from courtlens.config import clip_dir
from courtlens.db import session
from courtlens.db.models import Event, Shot
from courtlens.effects.impact import ImpactDrawer
from courtlens.effects.renderer import render_video
from courtlens.effects.trail import TrailDrawer


def run(clip_id: str, on_progress: Callable[[float], None]) -> dict:
    cdir = clip_dir(clip_id)
    track = json.loads((cdir / "track.json").read_text())
    points = track["points"]

    with session() as s:
        events = list(s.exec(select(Event).where(Event.clip_id == clip_id)))
        shots = list(s.exec(select(Shot).where(Shot.clip_id == clip_id)))

    ev_dicts = []
    for ev in events:
        # place the effect at the tracked ball position at the event frame
        pos = points[ev.frame] if ev.frame < len(points) and points[ev.frame] else None
        ev_dicts.append(
            {
                "frame": ev.frame,
                "type": ev.type,
                "x": pos[0] if pos else None,
                "y": pos[1] if pos else None,
            }
        )
    shot_dicts = [{"hit_frame": sh.hit_frame, "speed_kmh": sh.speed_kmh} for sh in shots]

    trail = TrailDrawer(points, track["segments"], track["width"])
    impact = ImpactDrawer(ev_dicts, shot_dicts, track["width"])

    def draw(frame: np.ndarray, idx: int) -> np.ndarray:
        return impact(trail(frame, idx), idx)

    render_video(cdir / "video.mp4", cdir / "render_fx.mp4", draw, on_progress)
    print(f"[render_fx] {clip_id}: done ({len(ev_dicts)} events, {len(shot_dicts)} shots)")
    return {}
