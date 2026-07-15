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
