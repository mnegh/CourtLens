"""Player-movement heatmap: footwork density over a top-down court.

Input is the players.json artifact (feet_court per sampled frame). Density
is a 2D histogram of foot positions blurred with a ~0.6m gaussian, tone-
mapped with sqrt so rally hot-spots don't drown the rest, drawn over the
same court rendering conventions as the minimap (camera side y=0 at the
bottom, x mirrored to match the video's left/right).
"""

import cv2
import numpy as np

SURROUND_BG = (28, 46, 11)
COURT_BG = (45, 90, 45)
LINE = (240, 240, 240)
MARGIN_M = 4.0  # meters shown around the court (tennis returners stand deep)
PX_PER_M = 30
SIGMA_M = 0.6  # spatial smoothing of the footwork density
HEAT_OPACITY = 0.75


def render_heatmap(players: dict, spec_lines: list,
                   court_w: float, court_l: float) -> np.ndarray | None:
    """players.json dict -> BGR heatmap image, or None with no positions."""
    pts = np.array([
        p["feet_court"]
        for persons in players["frames"].values()
        for p in persons
    ], dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return None

    full_w, full_l = court_w + 2 * MARGIN_M, court_l + 2 * MARGIN_M
    w_px, h_px = int(full_w * PX_PER_M), int(full_l * PX_PER_M)

    def px(x, y):
        # same orientation as MinimapPip: y=0 (camera side) at the bottom
        return (int((x + MARGIN_M) * PX_PER_M),
                int((court_l - y + MARGIN_M) * PX_PER_M))

    base = np.full((h_px, w_px, 3), SURROUND_BG, np.uint8)
    cv2.rectangle(base, px(0, 0), px(court_w, court_l), COURT_BG, -1)

    # footwork density
    cols = ((pts[:, 0] + MARGIN_M) * PX_PER_M).astype(int)
    rows = ((court_l - pts[:, 1] + MARGIN_M) * PX_PER_M).astype(int)
    ok = (0 <= cols) & (cols < w_px) & (0 <= rows) & (rows < h_px)
    density = np.zeros((h_px, w_px), np.float32)
    np.add.at(density, (rows[ok], cols[ok]), 1.0)
    density = cv2.GaussianBlur(density, (0, 0), SIGMA_M * PX_PER_M)
    if density.max() > 0:
        density /= density.max()
    density = np.sqrt(density)  # compress peaks so mid-density stays visible

    heat = cv2.applyColorMap((density * 255).astype(np.uint8),
                             cv2.COLORMAP_TURBO)
    alpha = (density * HEAT_OPACITY)[..., None]
    out = (base * (1 - alpha) + heat * alpha).astype(np.uint8)

    for a, b in spec_lines:
        if a[2] == 0 and b[2] == 0:  # ground lines only
            cv2.line(out, px(a[0], a[1]), px(b[0], b[1]), LINE, 2,
                     cv2.LINE_AA)
    return out
