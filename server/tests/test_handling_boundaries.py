import pytest

from courtlens.pipeline.events import drop_handling_touches


def case():
    points = [[300+(f%3), 400] for f in range(200)]
    events = [dict(frame=f, type='hit', player_id='near_a') for f in [20,40,60]]
    return points, events


@pytest.mark.parametrize('boundary', ['identity', 'cut', 'outside_identity'])
def test_same_player_hits_cannot_form_handling_chain_across_boundaries(boundary):
    points, events = case()
    events = events[1:]
    assert drop_handling_touches(events, points, 1920, 25, [True]*200)[1] == 2
    kwargs = {'track_spans': [[0,49],[50,199]]} if boundary == 'identity' else (
        {'break_frames': [50]} if boundary == 'cut' else {'track_spans': [[50,199]]})
    assert drop_handling_touches(events, points, 1920, 25, [True]*200, **kwargs) == (events,0)


@pytest.mark.parametrize('kwargs', [{'track_spans': [[0,69],[70,199]]}, {'break_frames':[70]}])
def test_unknown_outgoing_flight_across_boundary_preserves_last_touch(kwargs):
    points, events = case()
    kept, count = drop_handling_touches(events, points, 1920, 25, [True]*200, **kwargs)
    assert count == 2 and kept == [events[-1]]


def test_same_span_local_handling_is_still_removed():
    points, events = case()
    assert drop_handling_touches(events, points, 1920, 25, [True]*200,
                                 track_spans=[[0,199]], break_frames=[10])[1] == 3
