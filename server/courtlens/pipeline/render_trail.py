"""render_trail stage: composite the glow trail into render_trail.mp4."""

import json
from typing import Callable

from courtlens.config import clip_dir
from courtlens.effects.renderer import render_video
from courtlens.effects.trail import TrailDrawer


def run(clip_id: str, on_progress: Callable[[float], None]) -> dict:
    cdir = clip_dir(clip_id)
    track = json.loads((cdir / "track.json").read_text())
    draw = TrailDrawer(
        track["points"], track["segments"], track["width"], track["fps"]
    )
    render_video(cdir / "video.mp4", cdir / "render_trail.mp4", draw, on_progress)
    print(f"[render_trail] {clip_id}: done")
    return {}
