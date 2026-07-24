"""detect_players stage: person detection -> court positions -> side stats.

Samples frames at a constant SAMPLE_HZ (10 Hz), detects persons, maps feet to court
coordinates, keeps those on/near the court (sport-aware margins + horizon
check), runs pose on each kept player crop, and aggregates per-side movement
stats. Artifact: <clip_dir>/players.json
  {"stride": N, "frames": {frame: [{feet_court: [x, y], box, conf,
                                    kps: [[u, v, score] x17]?}, ...]},
   "stats": {"near": {...}, "far": {...}}}

Side = court half by y (near < net_y). Distance covered uses greedy
frame-to-frame matching of detections within each side (handles up to two
players per side, i.e. padel doubles and tennis singles alike).

Each kept detection also carries a persistent player id ("pid": near_a,
near_b, far_a, far_b): filtered tracks are clustered into at most four
persons by appearance (torso/legs color histograms, appearance.py) plus
position/time continuity, so identities survive end changes and teammate
crossings. The pid prefix is the side the person FIRST appeared on, not
their current side. stats.players holds per-pid distance / average speed
and mean appearance, and a per-pid footwork heatmap is rendered next to
the combined one (heatmap_<pid>.png).
"""

import json
from typing import Callable

import cv2
import numpy as np
from sqlmodel import select

from courtlens.config import clip_dir
from courtlens.court.calibrate import CourtMapper
from courtlens.court.spec import get_spec
from courtlens.db import session
from courtlens.db.models import Calibration
from courtlens.pipeline import appearance

STRIDE = 3  # reference stride: every 3rd frame at 30 fps = 10 Hz sampling
# Sampling runs at a constant real-time rate, not a constant frame stride:
# every sample-count constant below (MAX_GAP_SAMPLES, SPLIT_WIN,
# SPLIT_PERSIST, min_samples) was tuned at 30 fps / stride 3 = 10 Hz, and
# a fixed stride at 50-60 fps would both compress their real-time meaning
# and cost 1.7-2x the GPU per video-second. run() uses
# stride = max(1, round(fps / SAMPLE_HZ)); the stride is stored in
# players.json and all downstream consumers read it from the artifact.
SAMPLE_HZ = 10.0
BATCH = 8
# meters beyond the lines still counted as a player position: (sides, ends).
# Padel back walls are solid glass (nobody stands behind them on the ground
# plane) but side door exits allow out-of-court play; tennis returners stand
# deep behind the baseline.
COURT_MARGINS = {"padel": (2.0, 0.5), "tennis": (3.0, 4.0)}
DEFAULT_MARGIN = (2.5, 2.5)
MAX_STEP_M = 2.5  # per-sample matching gate for distance accumulation
# phantom filter: spectators at the glass and detector flicker survive the
# geometric gates, but they don't behave like players over time — real
# players persist for many samples AND keep moving
MAX_GAP_SAMPLES = 15  # ~1.5 s at stride 3 / 30 fps before a track retires
MIN_TRACK_SECONDS = 1.5  # shorter tracks are flicker
MIN_TRACK_SPREAD_M = 0.30  # RMS wander; standing spectators sway less
MAX_SIDE_PLAYERS = 2  # padel doubles and tennis singles alike
POSE_CROP_MARGIN = 0.35  # fraction of box size added around the player crop
# a lunging player compresses to ~0.6-0.75 of standing height; seated or
# glass-occluded spectators measure ~0.45 (see PROGRESS 2026-07-11)
MIN_HEIGHT_RATIO = 0.55

_detector = None
_pose = None


def _get_detector():
    global _detector
    if _detector is None:
        from courtlens.models_ml.person_detect import PersonDetector

        _detector = PersonDetector()
    return _detector


def _get_pose():
    global _pose
    if _pose is None:
        from courtlens.models_ml.pose import PoseEstimator

        _pose = PoseEstimator()
    return _pose


def _pose_crop(frame: np.ndarray, box: list) -> tuple | None:
    x1, y1, x2, y2 = box
    mx = (x2 - x1) * POSE_CROP_MARGIN
    my = (y2 - y1) * POSE_CROP_MARGIN
    x1 = int(max(x1 - mx, 0))
    y1 = int(max(y1 - my, 0))
    x2 = int(min(x2 + mx, frame.shape[1]))
    y2 = int(min(y2 + my, frame.shape[0]))
    if x2 - x1 < 20 or y2 - y1 < 20:
        return None
    return frame[y1:y2, x1:x2], (x1, y1)


def _build_tracks(frames: dict, stride: int = STRIDE) -> list[dict]:
    """Greedy nearest-neighbour linking of detections across samples.

    Returns tracks as {"obs": [(frame, det_index, (x, y)), ...]}; every
    detection lands in exactly one track (unmatched ones start their own).
    """
    tracks: list[dict] = []  # obs + ("last": (frame, (x, y)))
    for f, persons in sorted(frames.items()):
        cands = []
        for ti, t in enumerate(tracks):
            lf, (lx, ly) = t["last"]
            gap = f - lf
            if gap > MAX_GAP_SAMPLES * stride:
                continue  # retired
            gate = min(MAX_STEP_M * max(1.0, gap / stride), 4.0)
            for pi, p in enumerate(persons):
                x, y = p["feet_court"]
                d = float(np.hypot(x - lx, y - ly))
                if d <= gate:
                    cands.append((d, ti, pi))
        cands.sort()
        used_t: set[int] = set()
        used_p: set[int] = set()
        for d, ti, pi in cands:
            if ti in used_t or pi in used_p:
                continue
            used_t.add(ti)
            used_p.add(pi)
            x, y = frames[f][pi]["feet_court"]
            tracks[ti]["obs"].append((f, pi, (x, y)))
            tracks[ti]["last"] = (f, (x, y))
        for pi, p in enumerate(persons):
            if pi not in used_p:
                x, y = p["feet_court"]
                tracks.append({"obs": [(f, pi, (x, y))], "last": (f, (x, y))})
    return tracks


# positional linking hands a track from player to player during a close
# encounter (seen on db913: one 724-obs track was the white-shirt player
# for 700 frames and the black-shirt player after). Tracks are split where
# the appearance mean of the SPLIT_WIN observations before a point differs
# from the mean after it by more than SPLIT_CUT AND the change PERSISTS
# SPLIT_PERSIST samples later — occlusion bursts (the crop swallowing the
# teammate for a dozen samples) spike just as hard but return to baseline,
# and were splitting half of FinalF's legitimate tracks before the
# persistence check existed.
SPLIT_CUT = 0.34
SPLIT_WIN = 10
SPLIT_PERSIST = 15


def _win_mean(descs: list, a: int, b: int) -> np.ndarray | None:
    win = [d for d in descs[max(a, 0):b] if d is not None]
    if len(win) < SPLIT_WIN // 2:
        return None
    return appearance.mean_desc(win)


def _split_on_appearance(obs: list, frames: dict) -> list[list]:
    """Recursively split a track's obs at persistent appearance changes."""
    descs = [frames[f][pi].get("_desc") for f, pi, _ in obs]
    cands = []
    for t in range(SPLIT_WIN, len(obs) - SPLIT_WIN):
        pre = _win_mean(descs, t - SPLIT_WIN, t)
        post = _win_mean(descs, t, t + SPLIT_WIN)
        if pre is None or post is None:
            continue
        d = appearance.distance(pre, post)
        if d > SPLIT_CUT:
            cands.append((d, t, pre))
    for _d, t, pre in sorted(cands, reverse=True):
        later = _win_mean(descs, t + SPLIT_PERSIST,
                          t + SPLIT_PERSIST + SPLIT_WIN)
        if later is None or appearance.distance(pre, later) <= SPLIT_CUT:
            continue  # transient (occlusion), or too close to the end
        return (_split_on_appearance(obs[:t], frames)
                + _split_on_appearance(obs[t:], frames))
    return [obs]


def _filter_phantoms(
    frames: dict, net_y: float, fps: float, stride: int
) -> dict:
    """Keep only detections belonging to player-like tracks.

    A track is player-like when it persists >= MIN_TRACK_SECONDS and wanders
    >= MIN_TRACK_SPREAD_M RMS from its mean. Frames are then capped at
    MAX_SIDE_PLAYERS per court half, preferring the longest tracks (real
    players fragment into long tracks; leaked spectators rarely outrank them).
    """
    tracks = _build_tracks(frames, stride)
    min_samples = max(3, int(MIN_TRACK_SECONDS * fps / stride))
    det_track: dict[tuple, dict] = {}  # (frame, det_index) -> track
    for t in tracks:
        pos = np.array([xy for _, _, xy in t["obs"]])
        t["n"] = len(pos)
        t["spread"] = float(
            np.sqrt(((pos - pos.mean(axis=0)) ** 2).sum(axis=1).mean())
        )
        t["ok"] = t["n"] >= min_samples and t["spread"] >= MIN_TRACK_SPREAD_M
        for f, pi, _xy in t["obs"]:
            det_track[(f, pi)] = t

    out: dict[int, list] = {}
    for f, persons in frames.items():
        kept = [
            (det_track[(f, pi)], p)
            for pi, p in enumerate(persons)
            if det_track[(f, pi)]["ok"]
        ]
        by_side: dict[str, list] = {"near": [], "far": []}
        for t, p in kept:
            side = "near" if p["feet_court"][1] < net_y else "far"
            by_side[side].append((t, p))
        result = []
        for side_dets in by_side.values():
            side_dets.sort(key=lambda tp: -tp[0]["n"])
            result.extend(p for _t, p in side_dets[:MAX_SIDE_PLAYERS])
        out[f] = result
    return out


# fragment merging thresholds (see _assign_identities; distances from
# pipeline/appearance.py). Same-person fragments measure ~0.04-0.08 on real
# footage, similar-kit opponents ~0.10-0.15, distinct kits 0.25+.
GAP_CUT = 0.22       # max appearance distance to link two fragments
GAP_MARGIN = 0.04    # appearance decisions must win by this margin
RIVAL_MIN_OBS = 20   # smaller clusters have too noisy a mean to testify
ATTACH_VETO = 0.30   # positional attach blocked above this distance
# orphan rescue: the single frame-disjoint core must be REACHABLE from
# its nearest observation — position only vetoes physically impossible
# continuations. A 30-second-old observation says nothing (a player
# crosses the whole court in ~5 s), which is exactly the end-change case:
# the disjoint core last saw this person a game ago on the other end.
RESCUE_MAX_POS_M = 2.0
RESCUE_SPEED_MS = 2.0  # conservative sustained court speed


def _assign_identities(frames: dict, net_y: float, stride: int = STRIDE) -> None:
    """Tag every kept detection with a persistent player id.

    Tracks (rebuilt on the filtered frames) fragment whenever a player is
    missed for MAX_GAP_SAMPLES, and are additionally split at sustained
    appearance changepoints (_split_on_appearance) — positional linking
    can hand a track between players mid-flight. _build_tracks already
    bridges every gap where position is still informative, so fragments
    are linked into persons by appearance, with a cannot-link on shared
    frames (concurrent
    detections are two people — per-frame pid uniqueness holds by
    construction). Two stages:

    1. Core formation: agglomerative merging, cheapest pair first, below
       GAP_CUT, with a competitor margin — joining a and b requires that no
       sizable cluster PROVABLY distinct from a (they overlap in time)
       explains b almost as well, and vice versa. Conservative on purpose:
       a wrong core merge poisons the cannot-link constraint and splinters
       everything it touches (seen on FinalF before the margin existed).
    2. Attach: the largest clusters per starting side become the players,
       and every leftover fragment attaches to a player. Appearance-
       confident attaches go first: the fragment's nearest core by
       appearance, provided it is frame-disjoint and leads the runner-up
       core by GAP_MARGIN — a concurrent same-kit teammate is a runner-up
       within the margin, which correctly defers the call. Everything
       else attaches by positional continuity (nearest person observation
       around the fragment's start, like the old per-side chaining) with
       appearance only as a veto (ATTACH_VETO). A wrong attach mislabels
       one fragment but cannot poison the cores — their descriptors stay
       frozen.

    Persons are named by the side they FIRST appear on, in order of first
    appearance (near_a, near_b, far_a, far_b) — pid prefixes mean starting
    side, and follow the person across an end change. Unattachable
    leftovers (filter-leaked spectators, descriptor-less slivers) get no
    pid. Identically-dressed teammates that cross during a simultaneous
    track break remain genuinely undecidable; appearance keeps them apart
    from everyone else but cannot order them.
    """
    segments = [
        seg
        for t in sorted(_build_tracks(frames, stride), key=lambda t: t["obs"][0][0])
        for seg in _split_on_appearance(t["obs"], frames)
    ]
    if not segments:
        return
    n = len(segments)
    obs = [list(seg) for seg in segments]
    fsets = [{f for f, _, _ in seg} for seg in segments]
    descs = []
    mean = np.full((n, 2 * appearance.BINS), np.nan)
    for i, seg in enumerate(segments):
        ds = [frames[f][pi].get("_desc") for f, pi, _ in seg]
        ds = [d for d in ds if d is not None]
        descs.append(ds)
        m = appearance.mean_desc(ds)
        if m is not None:
            mean[i] = m
    dist = appearance.distance_matrix(mean)
    np.fill_diagonal(dist, np.inf)
    overlap = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(i + 1, n):
            overlap[i, j] = overlap[j, i] = bool(fsets[i] & fsets[j])
    alive = np.ones(n, dtype=bool)
    sizes = np.array([len(o) for o in obs])

    def refresh_row(i):
        row = appearance.distance_matrix(np.vstack([mean, mean[i]]))[-1, :n]
        row[~alive] = np.inf
        dist[i, :] = row
        dist[:, i] = row
        dist[i, i] = np.inf

    while True:  # core formation
        cand = sorted(
            (dist[i, j], i, j)
            for i, j in zip(*np.where(~overlap & (dist <= GAP_CUT)))
            if i < j
        )
        merged = False
        for d, i, j in cand:
            blocked = False
            for one, other in ((i, j), (j, i)):
                rivals = (alive & (sizes >= RIVAL_MIN_OBS)
                          & overlap[one] & ~overlap[other])
                rivals[[i, j]] = False
                if rivals.any() and dist[rivals, other].min() < d + GAP_MARGIN:
                    blocked = True
                    break
            if blocked:
                continue
            obs[i] = sorted(obs[i] + obs[j])
            fsets[i] |= fsets[j]
            descs[i] += descs[j]
            sizes[i] += sizes[j]
            m = appearance.mean_desc(descs[i])
            mean[i] = m if m is not None else np.nan
            mean[j] = np.nan
            alive[j] = False
            overlap[i] |= overlap[j]
            overlap[:, i] |= overlap[:, j]
            overlap[i, i] = False
            dist[j, :] = np.inf
            dist[:, j] = np.inf
            refresh_row(i)
            merged = True
            break
        if not merged:
            break

    # cores: the largest clusters PER STARTING SIDE (top-4 overall could all
    # start on one side and leave the other unnamed), a/b ordered by first
    # appearance
    live = [int(i) for i in np.where(alive)[0]]
    by_side: dict[str, list[int]] = {"near": [], "far": []}
    for i in sorted(live, key=lambda i: -int(sizes[i])):
        early = [xy[1] for _, _, xy in obs[i][:5]]
        side = "near" if float(np.median(early)) < net_y else "far"
        if len(by_side[side]) < MAX_SIDE_PLAYERS:
            by_side[side].append(i)
    pid_of: dict[int, str] = {}
    for side, members in by_side.items():
        members.sort(key=lambda i: obs[i][0][0])
        for k, i in enumerate(members):
            pid_of[i] = f"{side}_{'ab'[k]}"

    named = list(pid_of)
    persons = {p: {"frames": set(fsets[p]), "obs": list(obs[p])}
               for p in named}

    def absorb(p, i):
        persons[p]["frames"] |= fsets[i]
        persons[p]["obs"] = sorted(persons[p]["obs"] + obs[i])
        pid_of[i] = pid_of[p]

    # appearance-confident attaches, cheapest first
    remaining = []
    for i in sorted((i for i in live if i not in pid_of),
                    key=lambda i: min((dist[i, p] for p in named),
                                      default=np.inf)):
        ranked = sorted((dist[i, p], p) for p in named)
        best_d, best_p = ranked[0] if ranked else (np.inf, None)
        lead = ranked[1][0] - best_d if len(ranked) > 1 else np.inf
        if best_d <= GAP_CUT and lead >= GAP_MARGIN \
                and not (persons[best_p]["frames"] & fsets[i]):
            absorb(best_p, i)
        else:
            remaining.append(i)

    # positional fallback, chronological, appearance as veto only
    orphans = []
    for i in sorted(remaining, key=lambda i: obs[i][0][0]):
        f0, _, xy0 = obs[i][0]
        best = None
        for p in named:
            if persons[p]["frames"] & fsets[i]:
                continue
            if np.isfinite(dist[i, p]) and dist[i, p] > ATTACH_VETO:
                continue  # provably someone else
            pobs = persons[p]["obs"]
            k = min(range(len(pobs)), key=lambda k: abs(pobs[k][0] - f0))
            _, _, xy = pobs[k]
            d_pos = float(np.hypot(xy[0] - xy0[0], xy[1] - xy0[1]))
            if best is None or d_pos < best[0]:
                best = (d_pos, p)
        if best is not None:
            absorb(best[1], i)
        else:
            orphans.append(i)

    # Orphan rescue (task #71). Far-half crops (~80 px tall) give
    # noise-level appearance descriptors, so a real player's fragment can
    # be vetoed against its OWN core while every other core shares frames
    # with it — orphaned even though its identity is forced by exclusion
    # (fdae886c: 99% of unattached samples were far-half, and montages
    # showed actual match players mid-rally). When exactly ONE core is
    # frame-disjoint, exclusion outvotes the noisy veto — the fragment
    # must start inside the reachability cone of that core's nearest
    # observation. Two disjoint cores stay ambiguous. Samples run at
    # SAMPLE_HZ real time, so frames-to-seconds uses stride * SAMPLE_HZ.
    for i in orphans:
        f0, _, xy0 = obs[i][0]
        cands = []
        for p in named:
            if persons[p]["frames"] & fsets[i]:
                continue
            pobs = persons[p]["obs"]
            k = min(range(len(pobs)), key=lambda k: abs(pobs[k][0] - f0))
            kf, _, xy = pobs[k]
            d_pos = float(np.hypot(xy[0] - xy0[0], xy[1] - xy0[1]))
            dt_s = abs(kf - f0) / (stride * SAMPLE_HZ)
            cands.append((d_pos, dt_s, p))
        if len(cands) == 1 and cands[0][0] <= (
            RESCUE_MAX_POS_M + RESCUE_SPEED_MS * cands[0][1]
        ):
            absorb(cands[0][2], i)

    for i, pid in pid_of.items():
        for f, pi, _xy in obs[i]:
            frames[f][pi]["pid"] = pid


def _player_stats(frames: dict, fps: float, stride: int) -> dict:
    """Per-identity distance covered, mean position and average speed."""
    by_pid: dict[str, list] = {}
    for f, persons in sorted(frames.items()):
        for p in persons:
            pid = p.get("pid")
            if pid:
                by_pid.setdefault(pid, []).append((f, p["feet_court"]))
    stats = {}
    for pid, seq in sorted(by_pid.items()):
        dist = 0.0
        for (f0, a), (f1, b) in zip(seq, seq[1:]):
            gap = (f1 - f0) / stride
            if gap > MAX_GAP_SAMPLES:
                continue  # identity re-attach after absence, not movement
            step = float(np.hypot(b[0] - a[0], b[1] - a[1]))
            if step <= MAX_STEP_M * max(1.0, gap):
                dist += step
        active_s = len(seq) * stride / fps
        pos = np.array([xy for _, xy in seq])
        stats[pid] = {
            "distance_m": round(dist, 1),
            "samples": len(seq),
            "avg_speed_kmh": round(dist / active_s * 3.6, 1) if active_s else 0.0,
            "mean_x": round(float(pos[:, 0].mean()), 2),
            "mean_y": round(float(pos[:, 1].mean()), 2),
        }
    return stats


def _side_stats(
    frames: dict, net_y: float, fps: float, stride: int
) -> dict:
    """Per-side distance covered + mean position via greedy matching."""
    sides = {"near": [], "far": []}  # list of (frame, [positions])
    for f, persons in sorted(frames.items()):
        by_side = {"near": [], "far": []}
        for p in persons:
            side = "near" if p["feet_court"][1] < net_y else "far"
            by_side[side].append(p["feet_court"])
        for side in sides:
            sides[side].append((f, by_side[side]))

    stats = {}
    for side, seq in sides.items():
        dist = 0.0
        positions = []
        prev: list = []
        for _f, cur in seq:
            positions.extend(cur)
            if prev and cur:
                used = set()
                for p in cur:
                    best, best_d = None, MAX_STEP_M
                    for j, q in enumerate(prev):
                        if j in used:
                            continue
                        d = float(np.hypot(p[0] - q[0], p[1] - q[1]))
                        if d < best_d:
                            best, best_d = j, d
                    if best is not None:
                        used.add(best)
                        dist += best_d
            prev = cur
        pos = np.array(positions) if positions else np.zeros((0, 2))
        stats[side] = {
            "distance_m": round(dist, 1),
            "samples": len(positions),
            "mean_x": round(float(pos[:, 0].mean()), 2) if len(pos) else None,
            "mean_y": round(float(pos[:, 1].mean()), 2) if len(pos) else None,
        }
    return stats


def run(clip_id: str, on_progress: Callable[[float], None]) -> dict:
    cdir = clip_dir(clip_id)
    with session() as s:
        cal = s.exec(
            select(Calibration).where(Calibration.clip_id == clip_id)
        ).first()
    if cal is None:
        print(f"[detect_players] {clip_id}: no calibration, skipping")
        on_progress(1.0)
        return {}
    mapper = CourtMapper(json.loads(cal.result_json))
    spec = get_spec(cal.sport)

    cap = cv2.VideoCapture(str(cdir / "video.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    # constant 10 Hz sampling regardless of clip fps (see SAMPLE_HZ note).
    # Half-up rounding, not round() (banker's): 25 fps must keep the tuned
    # stride 3 (8.3 Hz, the closer rate) rather than flip to 2 (12.5 Hz).
    stride = max(1, int(float(fps or 30.0) / SAMPLE_HZ + 0.5))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    detector = _get_detector()
    pose = _get_pose()
    mx, my = COURT_MARGINS.get(cal.sport, DEFAULT_MARGIN)

    frames: dict[int, list] = {}
    batch_frames, batch_ids = [], []

    def flush():
        nonlocal batch_frames, batch_ids
        if not batch_frames:
            return
        batch_kept = []  # (frame image, kept persons) per batch frame
        for img, fid, persons in zip(
            batch_frames, batch_ids, detector.detect(batch_frames)
        ):
            kept = []
            for p in persons:
                feet = np.array([p["feet"]])
                if not bool(mapper.on_ground(feet)[0]):
                    continue  # beyond-horizon mirage (stands, spectators)
                c = mapper.to_court(feet)
                x, y = float(c[0, 0]), float(c[0, 1])
                if not (-mx <= x <= spec.width + mx
                        and -my <= y <= spec.length + my):
                    continue
                # apparent height must roughly match the claimed position:
                # seated/occluded spectators (feet hidden by glass frames or
                # benches) have box bottoms that project on-court but boxes
                # far too short for a standing player there
                eh = mapper.expected_pixel_height((x, y))
                if eh and (p["box"][3] - p["box"][1]) < MIN_HEIGHT_RATIO * eh:
                    continue
                kept.append({"feet_court": [round(x, 2), round(y, 2)],
                             "box": p["box"],
                             "conf": p["conf"]})
            frames[fid] = kept
            batch_kept.append((img, kept))
        # pose for every kept player, one batched call across the flush
        crops, refs = [], []  # refs: (person dict, crop offset)
        for img, kept in batch_kept:
            for p in kept:
                c = _pose_crop(img, p["box"])
                if c is not None:
                    crops.append(c[0])
                    refs.append((p, c[1]))
        if crops:
            for kps, (p, (ox, oy)) in zip(pose.estimate(crops), refs):
                if kps is not None:
                    kps = kps.copy()
                    kps[:, 0] += ox
                    kps[:, 1] += oy
                    p["kps"] = [[round(float(u), 1), round(float(v), 1),
                                 round(float(s), 2)] for u, v, s in kps]
        # appearance descriptor per kept detection (identity clustering);
        # stripped from the artifact before serialization
        for img, kept in batch_kept:
            for p in kept:
                k = (np.array(p["kps"], dtype=np.float64)
                     if p.get("kps") else None)
                d = appearance.describe(img, p["box"], k)
                if d is not None:
                    p["_desc"] = d
        batch_frames, batch_ids = [], []

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            batch_frames.append(frame)
            batch_ids.append(idx)
            if len(batch_frames) >= BATCH:
                flush()
                on_progress(min(idx / total, 0.95))
        idx += 1
    flush()
    cap.release()

    raw_dets = sum(len(v) for v in frames.values())
    frames = _filter_phantoms(frames, spec.length / 2, fps, stride)
    kept_dets = sum(len(v) for v in frames.values())
    if raw_dets:
        print(
            f"[detect_players] {clip_id}: phantom filter kept "
            f"{kept_dets}/{raw_dets} detections"
        )

    _assign_identities(frames, spec.length / 2, stride)
    stats = _side_stats(frames, spec.length / 2, fps, stride)
    stats["players"] = _player_stats(frames, fps, stride)
    # per-pid mean appearance kept in the artifact (enables carrying names
    # across clips of one session later); raw per-detection descriptors are
    # in-memory only
    by_pid_desc: dict[str, list] = {}
    for v in frames.values():
        for p in v:
            d = p.pop("_desc", None)
            if d is not None and p.get("pid"):
                by_pid_desc.setdefault(p["pid"], []).append(d)
    for pid, ds in by_pid_desc.items():
        if pid in stats["players"]:
            stats["players"][pid]["appearance"] = [
                round(float(x), 4) for x in appearance.mean_desc(ds)
            ]
    artifact = {"stride": stride, "fps": fps,
                "frames": {str(k): v for k, v in frames.items()},
                "stats": stats}
    (cdir / "players.json").write_text(json.dumps(artifact))

    from courtlens.effects.heatmap import render_heatmap

    all_pts = [p["feet_court"] for v in frames.values() for p in v]
    heat = render_heatmap(all_pts, spec.lines, spec.width, spec.length)
    if heat is not None:
        cv2.imwrite(str(cdir / "heatmap.png"), heat)
    for pid in stats["players"]:
        pts = [p["feet_court"] for v in frames.values() for p in v
               if p.get("pid") == pid]
        heat = render_heatmap(pts, spec.lines, spec.width, spec.length)
        if heat is not None:
            cv2.imwrite(str(cdir / f"heatmap_{pid}.png"), heat)
    on_progress(1.0)
    print(f"[detect_players] {clip_id}: {sum(len(v) for v in frames.values())} "
          f"detections, near {stats['near']['distance_m']}m / "
          f"far {stats['far']['distance_m']}m")
    return {}
