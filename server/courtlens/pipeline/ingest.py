"""Ingest stage: probe the uploaded file, normalize to CFR H.264, extract audio.

Artifacts written to the clip dir:
  video.mp4  - constant-frame-rate H.264 + faststart (the file every later stage reads)
  audio.wav  - mono 16 kHz (only when the source has audio)
"""

import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Callable

from courtlens.config import clip_dir

MIN_RECOMMENDED_FPS = 30.0


def _tool(name: str) -> str:
    path = shutil.which(name) or str(Path.home() / ".local" / "bin" / name)
    if not Path(path).exists():
        raise RuntimeError(f"{name} not found on PATH or in ~/.local/bin")
    return path


def probe(path: Path) -> dict:
    out = subprocess.run(
        [_tool("ffprobe"), "-v", "error", "-print_format", "json",
         "-show_streams", "-show_format", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    info = json.loads(out)
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    audio = any(s["codec_type"] == "audio" for s in info["streams"])

    fps = float(Fraction(video.get("avg_frame_rate") or video["r_frame_rate"]))
    width, height = int(video["width"]), int(video["height"])
    # Phone videos are often stored rotated with a display matrix.
    rotation = 0
    for sd in video.get("side_data_list", []):
        if "rotation" in sd:
            rotation = int(sd["rotation"])
    if rotation % 180 != 0:
        width, height = height, width

    duration = float(info["format"].get("duration") or video.get("duration") or 0)
    return {
        "fps": fps,
        "width": width,
        "height": height,
        "duration_s": duration,
        "has_audio": audio,
    }


def _run_ffmpeg_with_progress(
    args: list[str], duration_s: float, on_progress: Callable[[float], None]
) -> None:
    proc = subprocess.Popen(
        [_tool("ffmpeg"), "-y", "-hide_banner", "-loglevel", "error",
         *args, "-progress", "pipe:1"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            if line.startswith("out_time_us=") and duration_s > 0:
                try:
                    done_s = int(line.split("=", 1)[1]) / 1e6
                except ValueError:
                    continue
                on_progress(min(done_s / duration_s, 1.0))
        proc.wait()
    except BaseException:
        # A cancelled stage must stop its encoder before releasing the clip.
        proc.kill()
        proc.wait()
        raise
    finally:
        proc.stdout.close()
    if proc.returncode != 0:
        stderr = proc.stderr.read() if proc.stderr else ""
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {stderr[-2000:]}")


def run(clip_id: str, on_progress: Callable[[float], None]) -> dict:
    """Returns metadata to store on the Clip row."""
    cdir = clip_dir(clip_id)
    raw = next(p for p in cdir.iterdir() if p.stem == "raw")
    meta = probe(raw)

    video_out = cdir / "video.mp4"
    _run_ffmpeg_with_progress(
        ["-i", str(raw),
         "-fps_mode", "cfr", "-r", f"{meta['fps']:.6f}",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart",
         *(["-c:a", "aac", "-b:a", "128k"] if meta["has_audio"] else ["-an"]),
         str(video_out)],
        meta["duration_s"],
        lambda p: on_progress(p * (0.9 if meta["has_audio"] else 1.0)),
    )

    if meta["has_audio"]:
        subprocess.run(
            [_tool("ffmpeg"), "-y", "-hide_banner", "-loglevel", "error",
             "-i", str(video_out), "-vn", "-ac", "1", "-ar", "16000",
             str(cdir / "audio.wav")],
            capture_output=True, text=True, check=True,
        )
    on_progress(1.0)

    normalized = probe(video_out)
    meta.update(normalized)
    meta["frame_count"] = round(normalized["fps"] * normalized["duration_s"])
    if meta["fps"] < MIN_RECOMMENDED_FPS:
        meta["warning"] = (
            f"Recorded at {meta['fps']:.0f} fps — speed and bounce accuracy degrade "
            f"below {MIN_RECOMMENDED_FPS:.0f} fps; 60 fps is recommended."
        )
    return meta
