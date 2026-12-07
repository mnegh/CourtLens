"""Event impact effects and the shot-speed / line-call chips.

hit          -> bright contact flash, two staggered shockwave rings and a
                burst of sparks (blue)
floor_bounce -> ripple flattened onto the ground plane plus a ball mark
                that lingers (yellow)
wall_bounce  -> flash and a single ring (orange)

Speed and line calls ride in rounded chips that ease in above the contact
point, tied back to it by a thin leader, and fade out. Chips that would
overlap are stacked. Timings are in seconds so every clip frame rate
animates at the same real-time pace.
"""

from bisect import bisect_left, bisect_right
from functools import lru_cache
import math

import cv2
import numpy as np

from courtlens.effects.style import (
    AMBER, ERROR, EVENT_COLORS, HIT, INK, MUTED, PANEL, PANEL_EDGE, TEXT,
    add_glow, blit, clamp01, draw_text, ease_out_back, ease_out_cubic,
    envelope, panel_sprite, scaled, text_size, ui_scale,
)

RING_SEC = 0.38
MARK_SEC = 1.1  # floor ball mark
FLASH_SEC = 0.12
LABEL_SEC = 1.6
LABEL_IN_SEC = 0.22
LABEL_OUT_SEC = 0.4
GROUND_ASPECT = 0.36  # ellipse squash for floor ripples
N_SPARKS = 7
SHIFT = 4
ONE = 1 << SHIFT

CALL_STYLE = {"OUT": (ERROR, TEXT), "ALLEY": (AMBER, INK)}


@lru_cache(maxsize=256)
def speed_chip(value: int, s: float, stripe: tuple) -> tuple[np.ndarray, int]:
    num, unit = str(value), "km/h"
    npx, upx = int(40 * s), int(19 * s)
    pad, gap, sw = int(14 * s), int(5 * s), max(2, int(5 * s))
    nw, nh, _ = text_size(num, "cond_bold", npx)
    uw, _, _ = text_size(unit, "cond", upx)
    h = int(54 * s)
    w = sw + pad + nw + gap + uw + pad
    shadow = max(2, int(6 * s))
    sp = panel_sprite(w, h, int(9 * s), PANEL, 0.86, PANEL_EDGE, shadow,
                      stripe, sw).copy()
    off = shadow * 2
    base = off + h // 2 + int(nh * 0.5)  # shared baseline, number centered
    draw_text(sp, num, "cond_bold", npx, TEXT, off + sw + pad, base, "ls")
    draw_text(sp, unit, "cond", upx, MUTED, off + sw + pad + nw + gap, base,
              "ls")
    return sp, off


@lru_cache(maxsize=32)
def call_chip(call: str, s: float) -> tuple[np.ndarray, int]:
    fill, fg = CALL_STYLE.get(call, (ERROR, TEXT))
    px = int(26 * s)
    pad = int(12 * s)
    tw, th, _ = text_size(call, "cond_bold", px)
    h = int(36 * s)
    w = tw + 2 * pad
    shadow = max(2, int(6 * s))  # same margin as speed_chip: they stack
    sp = panel_sprite(w, h, h // 2, fill, 0.95, None, shadow).copy()
    off = shadow * 2
    draw_text(sp, call, "cond_bold", px, fg, off + w // 2, off + h // 2, "mm")
    return sp, off


class ImpactDrawer:
    def __init__(
        self, events: list[dict], shots: list[dict], width: int,
        fps: float = 30.0,
    ):
        """events: [{frame, type, x, y, call?}] in video px;
        shots: [{hit_frame, speed_kmh}]."""
        self.events = sorted(
            (e for e in events if e.get("x") is not None),
            key=lambda e: e["frame"],
        )
        self.frames = [e["frame"] for e in self.events]
        self.speed_by_frame = {
            s["hit_frame"]: s["speed_kmh"] for s in shots if s.get("speed_kmh")
        }
        self.scale = width / 1920.0
        fps = float(fps or 30.0)
        self.fps = fps
        self.ring = RING_SEC * fps
        self.mark = MARK_SEC * fps
        self.flash = FLASH_SEC * fps
        self.label = LABEL_SEC * fps
        self.label_in = LABEL_IN_SEC * fps
        self.label_out = LABEL_OUT_SEC * fps
        self.span = int(math.ceil(max(self.ring, self.mark, self.label)))

    def __call__(self, frame: np.ndarray, idx: int) -> np.ndarray:
        self.scale = ui_scale(frame.shape)
        lo = bisect_left(self.frames, idx - self.span)
        hi = bisect_right(self.frames, idx)
        active = self.events[lo:hi]
        for ev in active:
            self._burst(frame, ev, idx - ev["frame"])
        placed: list[tuple[int, int, int, int]] = []
        for ev in active:  # chips after all bursts so they sit on top
            age = idx - ev["frame"]
            if age >= self.label:
                continue
            chips = []
            speed = self.speed_by_frame.get(ev["frame"])
            if speed:
                chips.append(speed_chip(int(round(speed)), self.scale,
                                        EVENT_COLORS.get(ev["type"], HIT)))
            if ev.get("call"):
                chips.append(call_chip(ev["call"], self.scale))
            if chips:
                self._chips(frame, ev, age, chips, placed)
        return frame

    # -- bursts ---------------------------------------------------------------

    def _burst(self, frame: np.ndarray, ev: dict, age: int) -> None:
        kind = ev["type"]
        color = EVENT_COLORS.get(kind, HIT)
        floor = kind == "floor_bounce"
        if age >= (self.mark if floor else self.ring):
            return
        # perspective cue: effects higher in frame (far court) draw smaller
        depth = float(np.clip(0.45 + 0.75 * ev["y"] / frame.shape[0], 0.55, 1.1))
        s = self.scale * depth
        R = int(80 * s) + 6
        size = 2 * R + 1
        glow = np.zeros((size, size, 3), np.uint8)
        crisp = np.zeros_like(glow)
        c = (R * ONE, R * ONE)
        ay = GROUND_ASPECT if floor else 1.0

        def ring(r: float, th: float, k: float, layer=crisp):
            if r <= 0 or k <= 0.01:
                return
            axes = (int(r * ONE), int(r * ay * ONE))
            cv2.ellipse(layer, c, axes, 0, 0, 360, scaled(color, k),
                        max(1, int(th)), cv2.LINE_AA, SHIFT)

        # contact flash: hot white center bleeding into the event color
        if age < self.flash:
            k = (1 - age / self.flash) ** 2
            axes = (int(20 * s * ONE), int(20 * s * ay * ONE))
            cv2.ellipse(glow, c, axes, 0, 0, 360, scaled(color, 1.0 * k), -1,
                        cv2.LINE_AA, SHIFT)
            cv2.ellipse(crisp, c, (axes[0] // 3, axes[1] // 3), 0, 0, 360,
                        scaled((255, 255, 255), 0.9 * k), -1, cv2.LINE_AA,
                        SHIFT)

        if age < self.ring:
            t = age / self.ring
            e = ease_out_cubic(t)
            fade = (1 - t) ** 1.4
            reach = {"floor_bounce": 60, "hit": 46}.get(kind, 38)
            r1 = (10 + reach * e) * s
            ring(r1, (1.5 + 3 * (1 - t)) * s, fade)
            ring(r1, (5 + 6 * (1 - t)) * s, 0.45 * fade, glow)
            t2 = clamp01((age - 0.15 * self.ring) / (0.85 * self.ring))
            if t2 > 0 and kind != "wall_bounce":
                r2 = (6 + 0.62 * reach * ease_out_cubic(t2)) * s
                ring(r2, max(1, 1.5 * s), 0.7 * (1 - t2) ** 1.4)

        if kind == "hit" and age < 0.75 * self.ring:
            t = age / (0.75 * self.ring)
            e = ease_out_cubic(t)
            k = (1 - t) ** 1.2
            seed = (ev["frame"] * 2654435761) & 0xFFFFFFFF
            for i in range(N_SPARKS):
                jitter = ((seed >> (i * 3)) & 7) / 7.0
                ang = 2 * math.pi * (i + 0.6 * jitter) / N_SPARKS
                reach = 0.75 + 0.5 * jitter
                r_out = (12 + 42 * e * reach) * s
                r_in = max(r_out - (4 + 14 * (1 - t)) * s, 8 * s)
                dx, dy = math.cos(ang), math.sin(ang)
                p0 = (int((R + dx * r_in) * ONE), int((R + dy * r_in) * ONE))
                p1 = (int((R + dx * r_out) * ONE), int((R + dy * r_out) * ONE))
                cv2.line(crisp, p0, p1, scaled((255, 255, 255), 0.7 * k),
                         max(1, int(1.5 * s)), cv2.LINE_AA, SHIFT)
                cv2.line(glow, p0, p1, scaled(color, 0.8 * k),
                         max(1, int(4 * s)), cv2.LINE_AA, SHIFT)

        if floor:  # ball mark: small ellipse that fades slowly
            k = 1 - ease_out_cubic(age / self.mark) * 0.999
            axes = (int(9 * s * ONE), int(9 * s * GROUND_ASPECT * ONE))
            cv2.ellipse(crisp, c, axes, 0, 0, 360, scaled(color, 0.85 * k),
                        -1, cv2.LINE_AA, SHIFT)
            cv2.ellipse(glow, c, (axes[0] * 2, axes[1] * 2), 0, 0, 360,
                        scaled(color, 0.35 * k), -1, cv2.LINE_AA, SHIFT)

        glow = cv2.GaussianBlur(glow, (0, 0), max(1.0, 4 * s))
        layer = cv2.add(glow, cv2.GaussianBlur(crisp, (0, 0), max(0.5, 0.7 * s)))
        add_glow(frame, layer, int(ev["x"]) - R, int(ev["y"]) - R)

    # -- chips ----------------------------------------------------------------

    def _chips(self, frame, ev, age, chips, placed) -> None:
        s = self.scale
        H, W = frame.shape[:2]
        env = envelope(age, self.label, self.label_in, self.label_out)
        if env <= 0:
            return
        rise = (1 - ease_out_back(age / self.label_in)) * 18 * s
        x, y = int(ev["x"]), int(ev["y"])
        gap = int(2 * s)
        # sprites carry a transparent shadow margin m on every side
        boxes = [sp.shape[:2] for sp, _ in chips]
        m = chips[0][1]
        total_h = sum(h for h, _ in boxes) + (gap - 2 * m) * (len(boxes) - 1)
        max_w = max(w for _, w in boxes)
        right = x + int(34 * s) + max_w <= W + m
        bx = x + int(34 * s) - m if right else x - int(34 * s) - max_w + m
        by = y - int(58 * s) - total_h + m
        bx = int(np.clip(bx, -m, max(0, W - max_w + m)))
        by = int(np.clip(by, -m, max(0, H - total_h + m)))
        gap_v = int(8 * s)
        for _ in range(6):  # stack above earlier chips instead of overlapping
            vis = (bx + m, by + m, bx + max_w - m, by + total_h - m)
            hit = next((r for r in placed if vis[0] < r[2] + gap_v
                        and vis[2] > r[0] - gap_v and vis[1] < r[3] + gap_v
                        and vis[3] > r[1] - gap_v), None)
            if hit is None:
                break
            by = hit[1] - gap_v - (total_h - m)
        placed.append((bx + m, by + m, bx + max_w - m, by + total_h - m))
        by += int(rise)

        # leader: contact point -> chip's lower inner corner, event color
        anchor_x = bx + m + int(10 * s) if right else bx + max_w - m - int(10 * s)
        anchor_y = by + total_h - m
        color = EVENT_COLORS.get(ev["type"], HIT)
        lx0, ly0 = min(x, anchor_x) - 8, min(y, anchor_y) - 8
        lw, lh = abs(x - anchor_x) + 17, abs(y - anchor_y) + 17
        ln = np.zeros((lh, lw, 3), np.uint8)
        k = 0.85 * env
        cv2.line(ln, (x - lx0, y - ly0), (anchor_x - lx0, anchor_y - ly0),
                 scaled(color, k), max(1, int(2 * s)), cv2.LINE_AA)
        cv2.circle(ln, (x - lx0, y - ly0), max(2, int(4 * s)),
                   scaled(color, k), -1, cv2.LINE_AA)
        add_glow(frame, ln, lx0, ly0)

        cy = by
        for (sp, _), (h, _) in zip(chips, boxes):
            blit(frame, sp, bx, cy, env)
            cy += h + gap - 2 * m
