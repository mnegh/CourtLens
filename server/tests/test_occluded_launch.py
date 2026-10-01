"""An uncertain racket-area blob must not become an observed flight point."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from courtlens.pipeline.tracking import _join_occluded_launches, build_track


CASE = json.loads((Path(__file__).parent/'fixtures/amateur_occluded_launch.json').read_text())


def context():
    case = deepcopy(CASE)
    track = case['track']
    points = [np.asarray(p) if a else None
              for p,a in zip(track['points_raw'], track['accepted'])]
    return case, track, points


def reconnect(case, track, points):
    audit = []
    segments = _join_occluded_launches(points, track['segments'], case['candidates'],
                                      track['width'], 1, track['break_frames'], audit)
    return segments, audit


def test_reviewed_serve_connects_without_promoting_the_occluded_frame():
    case = deepcopy(CASE)
    audit = []
    points, segments, accepted, raw = build_track(case['candidates'], 1920, 25,
                                                 association_audit=audit)
    start = case['source_start_frame']
    assert [r['frame']+start for r in audit
            if r['reason']=='observed_launch_across_weak_occlusion'] == [2196]
    assert not accepted[2195-start]
    assert all(accepted[f-start] for f in [2192,2193,2194,2196,2197,2198])
    assert any(a <= 2194-start < 2196-start <= b for a,b in segments)
    assert case == CASE


@pytest.mark.parametrize('change', ['strong_blob','weak_anchor','weak_future',
    'missing_future','cut','disconnected','competitor','extra_gap','falling'])
def test_reconnection_abstains_without_independent_continuity(change):
    case, track, points = context()
    anchor = 2194-case['source_start_frame']; outgoing = anchor+2
    if change=='strong_blob': case['candidates'][anchor+1][0][2]=.95
    elif change=='weak_anchor': case['candidates'][anchor][0][2]=.5
    elif change=='weak_future': case['candidates'][outgoing+3][0][2]=.6
    elif change=='missing_future': points[outgoing+3]=None
    elif change=='cut': track['break_frames']=[outgoing]
    elif change=='disconnected':
        for g in range(outgoing,outgoing+7):
            points[g][1] -= 100
            case['candidates'][g][0][1] -= 100
    elif change=='competitor':
        case['candidates'][outgoing+4].append([*points[anchor],.95])
    elif change=='extra_gap': track['segments'][1][0]+=1
    elif change=='falling':
        points[anchor-2][1]-=30
        case['candidates'][anchor-2][0][1]-=30
    before = [None if p is None else p.copy() for p in points]
    segments, audit = reconnect(case, track, points)
    assert not audit
    assert segments == track['segments']
    for a,b in zip(before, points):
        if a is None: assert b is None
        else: np.testing.assert_array_equal(a,b)


def test_camera_cut_blocks_reconnection_in_full_tracking():
    case = deepcopy(CASE)
    outgoing = 2196-case['source_start_frame']; audit = []
    _, segments, _, _ = build_track(case['candidates'],1920,25,
                                    [outgoing],audit)
    assert not any(r['reason']=='observed_launch_across_weak_occlusion' for r in audit)
    assert not any(a < outgoing <= b for a,b in segments)


@pytest.mark.parametrize('scale,fscale', [(1,1),(.5,1),(1,2),(.5,2)])
def test_reconnection_scales_and_preserves_all_observed_support(scale,fscale):
    anchor = 6*fscale; start = anchor+2; end = start+7*fscale-1
    origin = np.array([1400.,800.])*scale
    incoming = np.array([-5.,-10.])*scale
    outgoing = np.array([-100.,-40.])*scale
    curve = np.array([4.,2.])*scale
    impact = .5/fscale
    intercept = origin+incoming*impact-outgoing*impact-curve*impact**2
    points = [origin+incoming*(f-anchor)/fscale for f in range(start)]
    points.extend(intercept+outgoing*((f-anchor)/fscale)
                  +curve*((f-anchor)/fscale)**2 for f in range(start,end+1))
    candidates = [[[float(p[0]),float(p[1]),.95]] for p in points]
    candidates[start-1][0][2] = .6
    before = deepcopy(points); audit = []
    segments = _join_occluded_launches(points, [[0,start-1],[start,end]],
        candidates, 1920*scale, fscale, [], audit)
    assert segments == [[0,end]]
    assert len(audit)==1 and points[start-1] is None
    assert abs(audit[0]['contact_frame_estimate']-(anchor+.5)) < .05
    for g in audit[0]['observed_support_frames']:
        np.testing.assert_array_equal(points[g],before[g])
