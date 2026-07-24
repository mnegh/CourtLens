"""Identity clustering: crossings, end changes, and the no-appearance
fallback. Frames dicts are built synthetically with injected descriptors
("_desc"), which is exactly how run() feeds _assign_identities."""

import numpy as np

from courtlens.pipeline.appearance import (
    BINS,
    HS,
    S_BINS,
    describe,
    distance,
    mean_desc,
)
from courtlens.pipeline.players import STRIDE, _assign_identities

NET_Y = 10.0  # padel: 20 m court


def _desc(hue_bin: int) -> np.ndarray:
    """Descriptor concentrated in one hue bin (distinct outfits)."""
    d = np.zeros(2 * BINS)
    for base in (0, BINS):  # torso + legs regions
        d[base + hue_bin * S_BINS] = 1.0
        d[base + HS + 1] = 1.0  # mid-brightness V bin
    return d


def _frames(tracks: list[tuple[list, np.ndarray | None]]) -> dict:
    """tracks: [(obs, desc)] with obs = [(frame, x, y)] -> frames dict."""
    frames: dict[int, list] = {}
    for obs, desc in tracks:
        for f, x, y in obs:
            p = {"feet_court": [x, y], "box": [0, 0, 10, 10], "conf": 0.9}
            if desc is not None:
                p["_desc"] = desc
            frames.setdefault(f, []).append(p)
    return {f: v for f, v in sorted(frames.items())}


def _pids(frames: dict) -> dict:
    """pid -> set of (frame, x, y) observations."""
    out: dict[str, set] = {}
    for f, persons in frames.items():
        for p in persons:
            pid = p.get("pid")
            if pid:
                out.setdefault(pid, set()).add(
                    (f, p["feet_court"][0], p["feet_court"][1])
                )
    return out


def _walk(f0, f1, x0, y0, x1=None, y1=None):
    """Observations every STRIDE frames from (x0,y0) to (x1,y1)."""
    x1 = x0 if x1 is None else x1
    y1 = y0 if y1 is None else y1
    fs = list(range(f0, f1 + 1, STRIDE))
    return [
        (f, x0 + (x1 - x0) * i / max(len(fs) - 1, 1),
         y0 + (y1 - y0) * i / max(len(fs) - 1, 1))
        for i, f in enumerate(fs)
    ]


def test_crossing_break_resolved_by_appearance():
    """Two teammates swap positions during a simultaneous track break; the
    old nearest-position chaining swaps their pids, appearance must not."""
    red, blue = _desc(0), _desc(6)
    frames = _frames([
        (_walk(0, 60, 2.0, 3.0), red),    # near player A left
        (_walk(0, 60, 8.0, 3.0), blue),   # near player B right
        # both vanish for > MAX_GAP_SAMPLES*STRIDE (45 frames), reappear
        # on swapped sides of the court half
        (_walk(120, 180, 8.0, 3.0), red),
        (_walk(120, 180, 2.0, 3.0), blue),
    ])
    _assign_identities(frames, NET_Y)
    pids = _pids(frames)
    assert len(pids) == 2
    # each pid's observations must be all-red or all-blue: the early-left
    # person ends up on the right with the SAME pid
    for pid, obs in pids.items():
        xs_early = {x for f, x, y in obs if f <= 60}
        xs_late = {x for f, x, y in obs if f >= 120}
        assert len(xs_early) == 1 and len(xs_late) == 1
        assert xs_early != xs_late  # they really did swap positions


def test_end_change_keeps_pid():
    """Players leave, sides swap (end change), pids follow the persons and
    keep their original side prefix."""
    red, blue = _desc(0), _desc(6)
    frames = _frames([
        (_walk(0, 90, 5.0, 3.0), red),     # starts near
        (_walk(0, 90, 5.0, 17.0), blue),   # starts far
        (_walk(300, 390, 5.0, 17.0), red),   # now far
        (_walk(300, 390, 5.0, 3.0), blue),   # now near
    ])
    _assign_identities(frames, NET_Y)
    pids = _pids(frames)
    assert set(pids) == {"near_a", "far_a"}
    near_ys = sorted(y for _, _, y in pids["near_a"])
    # near_a (red) spans both halves now
    assert near_ys[0] < NET_Y < near_ys[-1]
    # and every red observation is near_a: count matches both stints
    assert len(pids["near_a"]) == len(_walk(0, 90, 0, 0)) * 2


def test_no_descriptor_falls_back_to_continuity():
    """Without appearance, short-gap fragments still chain positionally."""
    frames = _frames([
        (_walk(0, 30, 3.0, 4.0), None),
        # small gap (2 samples), same spot -> same person
        (_walk(45, 75, 3.2, 4.1), None),
        (_walk(0, 75, 8.0, 16.0), None),  # far player, continuous
    ])
    _assign_identities(frames, NET_Y)
    pids = _pids(frames)
    assert set(pids) == {"near_a", "far_a"}
    assert len(pids["near_a"]) == len(_walk(0, 30, 0, 0)) + len(
        _walk(45, 75, 0, 0)
    )


def test_no_descriptor_long_gap_does_not_chain():
    """Without appearance, a long absence is no longer bridged by stale
    last-position matching: the fragments stay separate identities."""
    frames = _frames([
        (_walk(0, 60, 3.0, 4.0), None),
        (_walk(300, 360, 3.0, 4.0), None),  # same spot, 240 frames later
    ])
    _assign_identities(frames, NET_Y)
    pids = _pids(frames)
    assert len(pids) == 2  # near_a + near_b, honest uncertainty


def test_concurrent_tracks_never_merge():
    """Same outfit, overlapping frames -> two people (cannot-link)."""
    red = _desc(0)
    frames = _frames([
        (_walk(0, 90, 2.0, 3.0), red),
        (_walk(0, 90, 8.0, 5.0), red),  # identical kit, same frames
    ])
    _assign_identities(frames, NET_Y)
    pids = _pids(frames)
    assert len(pids) == 2


def test_spectator_cluster_gets_no_pid():
    """A fifth, distinct-looking entity is left unlabeled."""
    descs = [_desc(i) for i in (0, 2, 4, 6, 9)]
    tracks = [
        (_walk(0, 300, 2.0, 3.0), descs[0]),
        (_walk(0, 300, 8.0, 3.0), descs[1]),
        (_walk(0, 300, 2.0, 17.0), descs[2]),
        (_walk(0, 300, 8.0, 17.0), descs[3]),
        (_walk(0, 60, 5.0, 5.0), descs[4]),  # brief interloper
    ]
    frames = _frames(tracks)
    _assign_identities(frames, NET_Y)
    pids = _pids(frames)
    assert set(pids) == {"near_a", "near_b", "far_a", "far_b"}
    total = sum(len(v) for v in pids.values())
    assert total == 4 * len(_walk(0, 300, 0, 0))  # interloper unlabeled


def test_orphan_rescued_by_exclusion():
    """A fragment with a noise-corrupted descriptor (vetoed against every
    core) still attaches when exactly one core is frame-disjoint and
    positionally continuous — identity forced by exclusion (task #71:
    ~80 px far-half crops give noise-level descriptors)."""
    descs = [_desc(i) for i in (0, 2, 4, 6)]
    frag_obs = _walk(210, 300, 8.2, 16.2)
    frames = _frames([
        (_walk(0, 300, 2.0, 3.0), descs[0]),
        (_walk(0, 300, 8.0, 3.0), descs[1]),
        (_walk(0, 300, 2.0, 16.0), descs[2]),
        (_walk(0, 150, 8.0, 16.0), descs[3]),  # far right player, lost
        # ...reappears past MAX_GAP with a garbage descriptor: appearance
        # alone would veto the attach to every core
        (frag_obs, _desc(9)),
    ])
    _assign_identities(frames, NET_Y)
    pids = _pids(frames)
    frag = {(f, round(x, 4), round(y, 4)) for f, x, y in frag_obs}
    owner = {(f, round(x, 4), round(y, 4))
             for f, x, y in pids["far_b"]}
    assert frag <= owner


def test_orphan_rescued_across_end_change():
    """After an end change, a player's far-side fragments are months of
    court away from their core's last observation — a stale position must
    not veto the exclusion attach (task #71, fdae886c end-change games)."""
    descs = [_desc(i) for i in (0, 2, 4, 6)]
    frag_obs = _walk(2202, 2400, 5.0, 16.5)
    frames = _frames([
        (_walk(0, 2400, 2.0, 3.0), descs[0]),     # near_a, whole clip
        (_walk(0, 150, 8.0, 3.0), descs[1]),      # near_b, then ends change
        (_walk(0, 2400, 2.0, 16.0), descs[2]),
        (_walk(0, 2400, 8.0, 16.0), descs[3]),
        # near_b now plays the far side; tiny crops -> garbage descriptor,
        # and the core's nearest obs is ~70 s old on the other end
        (frag_obs, _desc(9)),
    ])
    _assign_identities(frames, NET_Y)
    pids = _pids(frames)
    frag = {(f, round(x, 4), round(y, 4)) for f, x, y in frag_obs}
    owner = {(f, round(x, 4), round(y, 4)) for f, x, y in pids["near_b"]}
    assert frag <= owner


def test_describe_and_distance_on_real_pixels():
    """Descriptor separates differently-dressed crops, matches same-dressed
    ones under a brightness change (H-S only)."""
    rng = np.random.default_rng(0)

    def person(color, bright=1.0):
        img = np.full((120, 60, 3), 200, np.uint8)  # court-ish background
        img[20:70, 15:45] = np.clip(np.array(color) * bright, 0, 255)
        img[70:110, 20:40] = np.clip(np.array([30, 30, 30]) * bright, 0, 255)
        noise = rng.integers(-10, 10, img.shape)
        return np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)

    red_a = describe(person((40, 40, 200)), [5, 10, 55, 115])
    red_b = describe(person((40, 40, 200), bright=0.75), [5, 10, 55, 115])
    green = describe(person((40, 200, 40)), [5, 10, 55, 115])
    white = describe(person((230, 230, 230)), [5, 10, 55, 115])
    black = describe(person((25, 25, 25)), [5, 10, 55, 115])
    assert distance(red_a, red_b) < 0.22  # same kit, darker end of court
    assert distance(red_a, green) > 0.45  # different kit
    # black vs white differ only in V — the H-S blocks can't see it
    assert distance(white, black) > 0.45
    m = mean_desc([red_a, red_b])
    assert np.isclose(m[:HS].sum(), 1.0)
