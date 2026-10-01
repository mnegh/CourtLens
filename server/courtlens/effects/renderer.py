"""Frame-compositing renderer.

Decodes video.mp4 with OpenCV, applies a per-frame draw function, and pipes
raw frames into ffmpeg which encodes H.264 and muxes the original audio in a
single pass. Draw data comes from artifacts/DB, so re-rendering never re-runs
inference.
"""

import subprocess
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from courtlens.pipeline.ingest import _tool

DrawFn = Callable[[np.ndarray, int], np.ndarray]  # (frame_bgr, frame_idx) -> frame


def render_video(
    src: Path,
    dst: Path,
    draw: DrawFn,
    on_progress: Callable[[float], None],
) -> None:
    """Publish only a complete render; cancellation cannot expose a partial MP4."""
    temporary = dst.with_name(f"{dst.stem}.partial{dst.suffix}")
    try:
        _render_video(src, temporary, draw, on_progress)
        temporary.replace(dst)
    finally:
        temporary.unlink(missing_ok=True)


def _render_video(
    src: Path,
    dst: Path,
    draw: DrawFn,
    on_progress: Callable[[float], None],
) -> None:
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {src}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    # stderr to a file: an unread PIPE can fill and deadlock ffmpeg, and we
    # need the log even when the stdin pipe breaks mid-encode.
    err_path = dst.with_suffix(".ffmpeg.log")
    with open(err_path, "w") as err_file:
        proc = subprocess.Popen(
            [_tool("ffmpeg"), "-y", "-hide_banner", "-loglevel", "error",
             "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
             "-r", f"{fps:.6f}", "-i", "pipe:0",
             "-i", str(src),
             "-map", "0:v", "-map", "1:a?",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart",
             "-c:a", "copy", str(dst)],  # no -shortest: audio may be shorter than video
            stdin=subprocess.PIPE, stderr=err_file,
        )
        assert proc.stdin is not None
        idx = 0
        broken = False
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                try:
                    proc.stdin.write(draw(frame, idx).tobytes())
                except BrokenPipeError:
                    broken = True  # ffmpeg died; its log has the reason
                    break
                idx += 1
                if idx % 30 == 0:
                    on_progress(min(idx / total, 0.99))
        finally:
            cap.release()
            try:
                proc.stdin.close()
            except BrokenPipeError:
                broken = True
            proc.wait()
    if proc.returncode != 0 or broken:
        stderr = err_path.read_text()[-2000:]
        raise RuntimeError(
            f"ffmpeg encode failed at frame {idx} (rc={proc.returncode}): {stderr}"
        )
    err_path.unlink(missing_ok=True)
    on_progress(1.0)
