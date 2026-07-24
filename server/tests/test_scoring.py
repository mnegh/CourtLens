from courtlens.pipeline.rallies import segment
from courtlens.pipeline.scoring import ScoreState, apply_rally, score_timeline


def wins(seq: str) -> list[str]:
    return ["near" if c == "n" else "far" for c in seq]


def test_simple_game():
    tl = score_timeline(wins("nnnn"))
    assert tl[-1]["games"] == {"near": 1, "far": 0}
    assert tl[-1]["points"] == {"near": "0", "far": "0"}
    assert tl[2]["points"] == {"near": "40", "far": "0"}


def test_golden_point():
    # 3-3 then near wins the golden point -> game
    tl = score_timeline(wins("nnffnfn"), golden_point=True)
    assert tl[5]["points"] == {"near": "40", "far": "40"}
    assert tl[-1]["games"] == {"near": 1, "far": 0}


def test_advantage_scoring():
    # deuce -> far ad -> back to deuce -> near ad -> near game
    tl = score_timeline(wins("nnnfff" + "f" + "n" + "n" + "n"), golden_point=False)
    assert tl[5]["points"] == {"near": "40", "far": "40"}
    assert tl[6]["points"] == {"near": "40", "far": "Ad"}
    assert tl[7]["points"] == {"near": "40", "far": "40"}
    assert tl[8]["points"] == {"near": "Ad", "far": "40"}
    assert tl[9]["games"] == {"near": 1, "far": 0}


def test_set_and_match():
    st = ScoreState()
    # near wins 6 straight games (4 points each) = set 6-0, twice = match
    for _ in range(2):
        for _ in range(6):
            for _ in range(4):
                apply_rally(st, "near")
    d = st.display()
    assert d["sets"]["near"] == [6, 6]
    assert d["sets"]["far"] == [0, 0]
    assert d["winner"] == "near"
    # further rallies are no-ops after match end
    apply_rally(st, "far")
    assert st.display()["winner"] == "near"


def test_tiebreak():
    st = ScoreState()
    # reach 6-6
    for _ in range(6):
        for _ in range(4):
            apply_rally(st, "near")
        for _ in range(4):
            apply_rally(st, "far")
    assert st.display()["tiebreak"] is True
    # near takes the tie-break 7-0 -> set 7-6
    for _ in range(7):
        apply_rally(st, "near")
    d = st.display()
    assert d["sets"]["near"] == [7]
    assert d["sets"]["far"] == [6]
    assert d["tiebreak"] is False


def test_rally_segmentation():
    fps = 60.0
    points = [[100.0, 100.0]] * 1000
    events = [
        {"frame": 100, "type": "hit", "court_y": None},
        {"frame": 130, "type": "floor_bounce", "court_y": 15.0},
        {"frame": 160, "type": "hit", "court_y": None},
        {"frame": 190, "type": "floor_bounce", "court_y": 4.0},  # died near side
        # quiet gap > 2s (120 frames)
        {"frame": 400, "type": "hit", "court_y": None},
        {"frame": 440, "type": "floor_bounce", "court_y": 16.0},  # died far side
    ]
    rallies = segment(points, events, fps)
    assert len(rallies) == 2
    r1, r2 = rallies
    assert r1["start_frame"] <= 100 and r1["end_frame"] >= 190
    # last floor bounce near side (y=4) -> near lost -> far suggested
    assert r1["suggested_winner"] == "far"
    assert r2["suggested_winner"] == "near"


def test_double_bounce_overrides_last_bounce():
    fps = 60.0
    points = [[100.0, 100.0]] * 1000
    events = [
        {"frame": 100, "type": "hit", "court_y": None},
        {"frame": 130, "type": "floor_bounce", "court_y": 15.0},
        {"frame": 150, "type": "wall_bounce", "court_y": 18.0},
        # second far-side floor bounce, no hit between: far double-bounced
        {"frame": 170, "type": "floor_bounce", "court_y": 16.0},
        # later near-side bounce: different side, not a double — the
        # last-bounce rule alone would have said far, the double says near
        {"frame": 200, "type": "floor_bounce", "court_y": 4.0},
        {"frame": 230, "type": "hit", "court_y": None},
    ]
    rallies = segment(points, events, fps)
    assert len(rallies) == 1
    assert rallies[0]["suggested_winner"] == "near"


def test_serve_hits_gated_on_depth():
    from courtlens.pipeline.rallies import serve_hits

    rallies = [
        {"start_frame": 0, "end_frame": 200},
        {"start_frame": 400, "end_frame": 600},
        {"start_frame": 800, "end_frame": 900},
    ]
    hits = [
        {"frame": 50, "court_y": 1.5},    # behind near service line -> serve
        {"frame": 450, "court_y": 8.0},   # mid-court: rally opened mid-play
        {"frame": 850, "court_y": None},  # uncalibrated -> old first-hit rule
    ]
    # padel: serve line 6.95 m from the net (net_y=10)
    assert serve_hits(rallies, hits, 10.0, 6.95) == {50, 850}
    # no calibration at all -> every rally-opening hit counts
    assert serve_hits(rallies, hits, 10.0, None) == {50, 450, 850}


def test_serve_depth_prefers_hitter_feet():
    """Airborne-ball parallax projects a serve contact toward the net; the
    hitter's feet (ground plane) decide when available."""
    from courtlens.pipeline.rallies import serve_hits

    rallies = [
        {"start_frame": 0, "end_frame": 200},
        {"start_frame": 400, "end_frame": 600},
    ]
    hits = [
        # ball parallaxed to mid-court, but server's feet behind the line
        {"frame": 50, "court_y": 4.4, "feet_y": 2.2},
        # ball reads deep (far-side parallax) but hitter stands mid-court
        {"frame": 450, "court_y": 17.5, "feet_y": 12.5},
    ]
    assert serve_hits(rallies, hits, 10.0, 6.95) == {50}


def test_hitter_feet_lookup():
    from courtlens.pipeline.rallies import hitter_feet

    pframes = {
        9: [
            {"box": [100, 100, 160, 260], "feet_court": [3.0, 2.5], "pid": "near_a"},
            {"box": [700, 90, 760, 250], "feet_court": [7.0, 8.9], "pid": "near_b"},
        ],
    }
    points = [None] * 10 + [[130.0, 180.0], None]
    # pid match wins regardless of ball proximity
    assert hitter_feet(10, "near_b", "near", pframes, 3, points, 10.0) == [7.0, 8.9]
    # no pid: nearest-to-ball detection on the attributed side
    assert hitter_feet(10, None, "near", pframes, 3, points, 10.0) == [3.0, 2.5]
    # far side has no detections with far feet -> falls through to nearest
    assert hitter_feet(10, None, "far", pframes, 3, points, 10.0) == [3.0, 2.5]
    # no players data at all
    assert hitter_feet(10, "near_a", "near", {}, 3, points, 10.0) is None


def test_serve_box_call():
    """Padel geometry: net at y=10, box depth 6.95, full 10 m width."""
    from courtlens.pipeline.rallies import serve_box_call

    NET, DEPTH, BOX_X = 10.0, 6.95, (0.0, 10.0)
    server = [2.5, 2.0]  # near-left box, behind the service line

    def call(events):
        return serve_box_call(100, server, events, NET, DEPTH, BOX_X)

    bounce = {"frame": 120, "type": "floor_bounce"}
    ret = {"frame": 150, "type": "hit"}
    # diagonal, past the net, inside the line -> in
    assert call([{**bounce, "court_x": 7.5, "court_y": 14.0}, ret]) is True
    # long: past the far service line -> fault
    assert call([{**bounce, "court_x": 7.5, "court_y": 17.5}, ret]) is False
    # server's own side (net fault) -> fault
    assert call([{**bounce, "court_x": 7.5, "court_y": 8.0}, ret]) is False
    # wrong half (not diagonal) -> fault
    assert call([{**bounce, "court_x": 2.0, "court_y": 14.0}, ret]) is False
    # down the middle: center-line grace -> in
    assert call([{**bounce, "court_x": 5.2, "court_y": 14.0}, ret]) is True
    # bounce only AFTER the return was struck -> no call
    assert call([ret, {"frame": 160, "type": "floor_bounce",
                       "court_x": 7.5, "court_y": 14.0}]) is None
    # bounce far too late to be the serve's own (missed hits between) -> no call
    assert call([{"frame": 180, "type": "floor_bounce",
                  "court_x": 7.5, "court_y": 14.0},
                 {"frame": 200, "type": "hit"}]) is None
    # no bounce at all / unknown server position -> no call
    assert call([ret]) is None
    assert serve_box_call(100, None, [{**bounce, "court_x": 7.5,
                                       "court_y": 14.0}], NET, DEPTH, BOX_X) is None
    # the serve's own feed bounce (at the server, right after the early-
    # detected hit frame) is skipped; the real landing decides
    feed = {"frame": 108, "type": "floor_bounce", "court_x": 2.8, "court_y": 2.4}
    assert call([feed, {**bounce, "court_x": 7.5, "court_y": 14.0}, ret]) is True
    # feed bounce with no real landing after it -> no call, not a fault
    assert call([feed, ret]) is None
    # a "bounce" with parallax-garbage coords is not a floor contact
    assert call([{**bounce, "court_x": 9.3, "court_y": 24.5}, ret]) is None
    # an echo "hit" right after the serve cannot be the return (the ball
    # has not even bounced): the real landing past it still decides
    echo = {"frame": 105, "type": "hit"}
    assert call([echo, {**bounce, "court_x": 7.5, "court_y": 14.0}, ret]) is True
    # laterally impossible bounce (meters outside the walls) -> no call
    assert call([{**bounce, "court_x": 16.4, "court_y": 14.0}, ret]) is None
