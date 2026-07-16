"""export_highlights stage: per-rally MP4 cuts + best-rallies montage.

User-triggered (not part of the auto chain). Cuts come from render_fx.mp4
when it exists — overlays make better highlights — else video.mp4. Each
rally is re-encoded (stream copy would snap to keyframes and clip the
first swing) with a small pre/post pad and, when a usable font exists, a
burned-in caption. The montage concatenates the top rallies by a
watchability score via the concat demuxer with stream copy — safe because
every cut was just encoded with identical parameters.

Artifacts: <clip_dir>/highlights/rally_<index>.mp4, montage.mp4, and
manifest.json describing them (the API serves the manifest verbatim).
"""

import json
import shutil
import subprocess
from pathlib import Path
from typing import Callable

from sqlmodel import select

from courtlens.config import clip_dir
from courtlens.db import session
from courtlens.db.models import Rally, Shot
from courtlens.pipeline.ingest import _tool

PAD_S = 0.75  # context before/after the rally's own bounds
MONTAGE_TOP_N = 5
MIN_MONTAGE_SHOTS = 2  # rallies below this are cut but not montage-worthy
FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
)


_DRAWTEXT: bool | None = None


def _font() -> str | None:
    """Caption font, or None when captions can't be burned (static ffmpeg
    builds ship without the drawtext filter — degrade to uncaptioned cuts)."""
    global _DRAWTEXT
    if _DRAWTEXT is None:
        out = subprocess.run(
            [_tool("ffmpeg"), "-hide_banner", "-filters"],
            capture_output=True, text=True,
        ).stdout
        _DRAWTEXT = " drawtext " in out
    if not _DRAWTEXT:
        return None
    return next((f for f in FONT_CANDIDATES if Path(f).exists()), None)


def _caption(index: int, n_shots: int, top_kmh: float | None) -> str:
    parts = [f"Rally {index + 1}", f"{n_shots} shots"]
    if top_kmh:
        parts.append(f"{top_kmh:.0f} km/h")
    return " · ".join(parts)


def _cut(src: Path, dst: Path, start_s: float, dur_s: float,
         caption: str | None, font: str | None) -> None:
    vf = []
    if caption and font:
        text = caption.replace("\\", "").replace("'", "").replace(":", "\\:")
        vf = ["-vf",
              f"drawtext=fontfile={font}:text='{text}':x=24:y=h-th-24:"
              f"fontsize=h/24:fontcolor=white:borderw=2:bordercolor=black"]
    subprocess.run(
        [_tool("ffmpeg"), "-y", "-hide_banner", "-loglevel", "error",
         "-ss", f"{start_s:.3f}", "-t", f"{dur_s:.3f}", "-i", str(src),
         *vf,
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart",
         "-c:a", "aac", "-b:a", "128k",
         str(dst)],
        capture_output=True, text=True, check=True,
    )


def run(clip_id: str, on_progress: Callable[[float], None]) -> dict:
    cdir = clip_dir(clip_id)
    src = cdir / "render_fx.mp4"
    if not src.exists():
        src = cdir / "video.mp4"
    track = json.loads((cdir / "track.json").read_text())
    fps = float(track["fps"])

    with session() as s:
        ralls = list(
            s.exec(
                select(Rally)
                .where(Rally.clip_id == clip_id)
                .order_by(Rally.index)
            )
        )
        shots = list(s.exec(select(Shot).where(Shot.clip_id == clip_id)))
    if not ralls:
        print(f"[export_highlights] {clip_id}: no rallies, skipping")
        on_progress(1.0)
        return {}

    out = cdir / "highlights"
    shutil.rmtree(out, ignore_errors=True)  # stale cuts from old segmentation
    out.mkdir()
    font = _font()

    entries = []
    total_s = sum(
        (r.end_frame - r.start_frame) / fps + 2 * PAD_S for r in ralls
    )
    done_s = 0.0
    for r in ralls:
        r_shots = [
            sh for sh in shots if r.start_frame <= sh.hit_frame <= r.end_frame
        ]
        speeds = [
            sh.speed_kmh_3d or sh.speed_kmh
            for sh in r_shots
            if sh.speed_kmh_3d or sh.speed_kmh
        ]
        top = max(speeds) if speeds else None
        start_s = max(r.start_frame / fps - PAD_S, 0.0)
        dur_s = (r.end_frame - r.start_frame) / fps + 2 * PAD_S
        name = f"rally_{r.index:02d}.mp4"
        _cut(src, out / name, start_s, dur_s,
             _caption(r.index, len(r_shots), top), font)
        entries.append({
            "index": r.index,
            "file": name,
            "start_frame": r.start_frame,
            "end_frame": r.end_frame,
            "duration_s": round(dur_s, 2),
            "shots": len(r_shots),
            "top_speed_kmh": round(top, 1) if top else None,
            "winner": r.winner,
        })
        done_s += dur_s
        on_progress(0.9 * done_s / max(total_s, 1e-6))

    # montage: top rallies by watchability, in chronological order
    def score(e: dict) -> float:
        return (e["shots"]
                + 0.2 * e["duration_s"]
                + 0.02 * (e["top_speed_kmh"] or 0.0))

    worthy = [e for e in entries if e["shots"] >= MIN_MONTAGE_SHOTS] or entries
    best = sorted(
        sorted(worthy, key=score, reverse=True)[:MONTAGE_TOP_N],
        key=lambda e: e["index"],
    )
    montage = None
    if len(best) >= 2:
        lst = out / "concat.txt"
        lst.write_text("".join(f"file '{e['file']}'\n" for e in best))
        subprocess.run(
            [_tool("ffmpeg"), "-y", "-hide_banner", "-loglevel", "error",
             "-f", "concat", "-safe", "0", "-i", str(lst),
             "-c", "copy", "-movflags", "+faststart",
             str(out / "montage.mp4")],
            capture_output=True, text=True, check=True,
        )
        lst.unlink()
        montage = {
            "file": "montage.mp4",
            "rallies": [e["index"] for e in best],
        }

    (out / "manifest.json").write_text(
        json.dumps({"source": src.name, "rallies": entries,
                    "montage": montage})
    )
    on_progress(1.0)
    print(
        f"[export_highlights] {clip_id}: {len(entries)} rally clips"
        + (f", montage of {len(best)}" if montage else "")
    )
    return {}
