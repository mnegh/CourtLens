"""Review queue: which events a human should look at, and the guarantee
that a reviewed moment survives re-analysis."""

from courtlens.court.spec import get_spec
from courtlens.pipeline.events import suppress_reviewed
from courtlens.pipeline.review import flag_events

FPS = 30.0
SPEC = get_spec("padel")  # 10 x 20 m, net at y = 10


def ev(frame, type_, x=None, y=None, eid=None):
    return {"id": eid or f"e{frame}", "frame": frame, "type": type_,
            "court_x": x, "court_y": y}


def reasons(flags):
    return {(f["frame"], f["reason"]) for f in flags}


def test_impossible_return_flagged():
    """Two hits 5 frames apart: the ball cannot reach an opponent and come
    back in 167 ms — one of them is the echo of the other (task #70)."""
    evs = [ev(100, "hit"), ev(105, "hit"), ev(160, "hit")]
    flags = flag_events(evs, FPS, SPEC)
    assert reasons(flags) == {(105, "impossible_return")}


def test_serve_without_a_bounce_flagged():
    """A padel serve must bounce before the return; a serve window with no
    floor bounce means the landing was missed or mistyped."""
    served = [ev(100, "hit"), ev(150, "hit")]
    assert reasons(flag_events(served, FPS, SPEC, serve_frames=[100])) == {
        (100, "serve_no_bounce")
    }
    # ... and is silent once the landing is there
    landed = [ev(100, "hit"), ev(120, "floor_bounce", 7.0, 14.0), ev(150, "hit")]
    assert flag_events(landed, FPS, SPEC, serve_frames=[100]) == []


def test_double_bounce_flagged_only_when_play_continues():
    """Two same-side bounces with no hit between ends the point — unless
    play carries on, in which case one of them is mistyped (task #69)."""
    dead = [ev(100, "floor_bounce", 5.0, 15.0),
            ev(130, "floor_bounce", 6.0, 16.0)]
    assert flag_events(dead, FPS, SPEC) == []
    alive = dead + [ev(150, "hit")]
    assert reasons(flag_events(alive, FPS, SPEC)) == {(130, "double_bounce")}
    # a hit between them makes the pair legal
    legal = [dead[0], ev(115, "hit"), dead[1], ev(150, "hit")]
    assert flag_events(legal, FPS, SPEC) == []


def test_wall_touch_does_not_reset_the_bounce_pair():
    """A glass rebound is not a hit: floor -> wall -> floor on one side is
    still a double bounce (mirrors rallies._close)."""
    evs = [ev(100, "floor_bounce", 5.0, 15.0),
           ev(115, "wall_bounce", 5.0, 19.0),
           ev(130, "floor_bounce", 6.0, 16.0),
           ev(150, "hit")]
    assert reasons(flag_events(evs, FPS, SPEC)) == {(130, "double_bounce")}


def test_off_court_bounce_flagged():
    """A "floor" bounce metres outside the wall is an airborne ball's
    apparent ground position, not a floor contact (task #70)."""
    evs = [ev(100, "floor_bounce", 16.4, 13.0), ev(200, "floor_bounce", 9.8, 19.5)]
    assert reasons(flag_events(evs, FPS, SPEC)) == {(100, "bounce_off_court")}


def test_clean_rally_is_not_flagged():
    evs = [
        ev(100, "hit"), ev(125, "floor_bounce", 5.0, 14.0), ev(150, "hit"),
        ev(180, "floor_bounce", 4.0, 5.0), ev(205, "hit"),
    ]
    assert flag_events(evs, FPS, SPEC, serve_frames=[100]) == []


def test_reviewed_frames_survive_reanalysis():
    """Re-detection must not re-create a rejected event nor duplicate a
    confirmed one; the tolerance covers refine_kink_frame nudging."""
    fresh = [{"frame": 100, "type": "hit"}, {"frame": 103, "type": "hit"},
             {"frame": 200, "type": "floor_bounce"}]
    kept = suppress_reviewed(fresh, [101])
    assert [e["frame"] for e in kept] == [200]  # both within +-4 of 101
    assert suppress_reviewed(fresh, []) == fresh
    assert len(suppress_reviewed(fresh, [500])) == 3
