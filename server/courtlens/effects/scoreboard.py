"""Scoreboard burned into the render: a broadcast-style score bug.

    ▌NEAR   6  3 │ 2 │ 30 │
    ▌FAR    4  6 │ 1 │ 15 │

Side color stripe, completed sets (set winners bright, losers muted),
current games, and the point score in an accent cell. When a rally ends
the winning side's point cell pulses. A TIEBREAK / FINAL tab rides on top
when relevant. Each distinct score renders once into a cached sprite.
"""

from functools import lru_cache
import json

import cv2
import numpy as np

from courtlens.effects.style import (
    ACCENT, DIM, FAR, INK, NEAR, PANEL, PANEL_EDGE, TEXT, add_glow,
    blit, draw_text, panel_sprite, ui_scale,
)
from courtlens.pipeline.scoring import ScoreState

SIDES = ("near", "far")
LABELS = {"near": "NEAR", "far": "FAR"}
SIDE_COLORS = {"near": NEAR, "far": FAR}
PULSE_SEC = 0.9


@lru_cache(maxsize=128)
def _layout(n_sets: int, s: float) -> dict:
    u = lambda v: max(1, int(round(v * s)))
    L = {
        "stripe": u(6), "pad": u(14), "name": u(66), "set": u(30),
        "games": u(38), "pts": u(58), "row": u(42), "radius": u(8),
        "shadow": max(2, u(8)), "tab_h": u(24),
    }
    L["w"] = (L["stripe"] + L["pad"] + L["name"] + n_sets * L["set"]
              + L["games"] + L["pts"])
    L["h"] = 2 * L["row"]
    return L


@lru_cache(maxsize=256)
def _sprite(snap_key: str, s: float) -> tuple[np.ndarray, int, int]:
    """-> (sprite, x offset of the panel, y offset of the panel) in sprite px."""
    snap = json.loads(snap_key)
    sets = snap["sets"]
    n_sets = max(len(sets["near"]), len(sets["far"]))
    L = _layout(n_sets, s)
    tab = "TIEBREAK" if snap.get("tiebreak") else (
        "FINAL" if snap.get("winner") else None)
    tab_h = L["tab_h"] if tab else 0
    off = L["shadow"] * 2
    panel = panel_sprite(L["w"], L["h"], L["radius"], PANEL, 0.88, PANEL_EDGE,
                         L["shadow"])
    sp = np.zeros((panel.shape[0] + tab_h, panel.shape[1], 4), np.uint8)
    sp[tab_h:] = panel
    oy = off + tab_h
    px_name, px_num = int(25 * s), int(29 * s)

    if tab:
        # accent tab flush on the panel's top edge: a rounded rect whose
        # bottom corners are cut off by taking only its top tab_h rows
        tw = min(int(len(tab) * 11 * s) + int(20 * s), L["w"])
        t = panel_sprite(tw, tab_h + L["radius"], L["radius"], ACCENT, 1.0)
        sp[oy - tab_h : oy, off : off + tw] = t[:tab_h]
        draw_text(sp, tab, "cond_bold", int(17 * s), INK, off + tw // 2,
                  oy - tab_h // 2, "mm")

    # rows
    for r, side in enumerate(SIDES):
        y0 = oy + r * L["row"]
        cy = y0 + L["row"] // 2
        x = off
        # stripe (inset so it respects the rounded corners)
        inset = L["radius"] // 2
        ys = (y0 + (inset if r == 0 else 0),
              y0 + L["row"] - (inset if r == 1 else 0))
        sp[ys[0] : ys[1], x + 1 : x + 1 + L["stripe"], :3] = SIDE_COLORS[side]
        sp[ys[0] : ys[1], x + 1 : x + 1 + L["stripe"], 3] = 255
        x += L["stripe"] + L["pad"]
        draw_text(sp, LABELS[side], "cond", px_name, TEXT, x, cy, "lm")
        x += L["name"]
        other = "far" if side == "near" else "near"
        for i in range(n_sets):
            g = sets[side][i] if i < len(sets[side]) else ""
            og = sets[other][i] if i < len(sets[other]) else ""
            won = g != "" and og != "" and g > og
            draw_text(sp, str(g), "cond_bold" if won else "cond", px_num,
                      TEXT if won else DIM, x + L["set"] // 2, cy, "mm")
            x += L["set"]
        draw_text(sp, str(snap["games"][side]), "cond_bold", px_num, TEXT,
                  x + L["games"] // 2, cy, "mm")
        x += L["games"]
        # point cell
        cx0, cx1 = x + int(4 * s), off + L["w"] - int(5 * s)
        cy0, cy1 = y0 + int(5 * s), y0 + L["row"] - int(5 * s)
        cell = panel_sprite(cx1 - cx0, cy1 - cy0, int(5 * s), ACCENT, 1.0)
        a = cell[..., 3:4].astype(np.float32) / 255
        dst = sp[cy0:cy1, cx0:cx1]
        dst[..., :3] = (dst[..., :3] * (1 - a) + cell[..., :3] * a).astype(np.uint8)
        dst[..., 3] = np.maximum(dst[..., 3], cell[..., 3])
        draw_text(sp, str(snap["points"][side]), "cond_bold", px_num, INK,
                  (cx0 + cx1) // 2, (cy0 + cy1) // 2, "mm")

    # hairline between rows
    yh = oy + L["row"]
    sp[yh, off + L["stripe"] + 2 : off + L["w"] - 2, :3] = PANEL_EDGE
    sp[yh, off + L["stripe"] + 2 : off + L["w"] - 2, 3] = 255
    return sp, off, oy


class ScoreboardDrawer:
    def __init__(self, rallies: list[dict], timeline: list[dict], width: int,
                 fps: float = 30.0):
        """rallies: [{end_frame, winner?}] aligned with timeline entries
        (score AFTER each rally). The board shows the score as of the last
        finished rally, and 0-0 before the first one ends."""
        self.marks = [
            (r["end_frame"], timeline[i], r.get("winner"))
            for i, r in enumerate(rallies)
            if i < len(timeline)
        ]
        self.initial = ScoreState().display()
        self.scale = width / 1920.0
        self.pulse = PULSE_SEC * float(fps or 30.0)

    def _score_at(self, idx: int) -> tuple[dict | None, int | None, str | None]:
        cur, since, winner = (self.initial if self.marks else None), None, None
        for end_frame, snap, w in self.marks:
            if idx >= end_frame:
                cur, since, winner = snap, end_frame, w
            else:
                break
        return cur, since, winner

    def __call__(self, frame: np.ndarray, idx: int) -> np.ndarray:
        self.scale = ui_scale(frame.shape)
        snap, since, winner = self._score_at(idx)
        if snap is None:
            return frame
        s = self.scale
        key = json.dumps(snap, sort_keys=True)
        sp, ox, oy = _sprite(key, s)
        margin = int(28 * s)
        x, y = margin - ox, margin - oy  # panel top-left pinned at margin
        blit(frame, sp, x, y)

        if since is not None and winner in SIDES and idx - since < self.pulse:
            t = (idx - since) / self.pulse
            k = (1 - t) ** 2
            sets = snap["sets"]
            L = _layout(max(len(sets["near"]), len(sets["far"])), s)
            r = SIDES.index(winner)
            cx1 = x + ox + L["w"] - int(5 * s)
            cx0 = cx1 - L["pts"] + int(9 * s)
            cy0 = y + oy + r * L["row"] + int(5 * s)
            cy1 = cy0 + L["row"] - int(10 * s)
            g = int(10 * s) + 2
            glow = np.zeros((cy1 - cy0 + 2 * g, cx1 - cx0 + 2 * g, 3), np.uint8)
            cv2.rectangle(glow, (g, g), (g + cx1 - cx0, g + cy1 - cy0),
                          tuple(int(c * k) for c in ACCENT), -1)
            glow = cv2.GaussianBlur(glow, (0, 0), max(1.0, 5 * s))
            glow[g : g + cy1 - cy0, g : g + cx1 - cx0] = (
                glow[g : g + cy1 - cy0, g : g + cx1 - cx0] * 0.5).astype(np.uint8)
            add_glow(frame, glow, cx0 - g, cy0 - g)
        return frame
