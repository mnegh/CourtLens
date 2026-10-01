"""Source repairs, unchanged controls and conflicting observation evidence."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from courtlens.pipeline.approach_observations import approach_windows, recover_approaches


def cases():
    return json.loads((Path(__file__).parent/'fixtures/amateur_approach_observations.json').read_text())['cases']


def recover(c, protected=()):
    return recover_approaches(c['events'], c['track'], c['candidates'], c['case'], protected)


@pytest.mark.parametrize('index', [0, 1, 2])
def test_source_windows_and_controls(index):
    c = cases()[index]; before = copy.deepcopy(c)
    assert len(approach_windows(c['events'], c['track'], c['candidates'])) == 1
    result = recover(c)
    assert [r['frame'] for r in result] == c['expected_frames']
    for r in result:
        view = next(v for row in c['case']['predictions'] if row['frame']==r['frame']
                    for v in row['views'] if v['position']==1)
        assert [*r['xy'], r['confidence']] in view['crop']
        assert np.linalg.norm(np.array(r['xy'])-r['previous_xy']) > 20
    assert c == before


@pytest.mark.parametrize('fault', [
    'manual_target', 'manual_anchor', 'protected_target', 'protected_anchor',
    'intervening_event', 'cut', 'identity_cut', 'missing_anchor', 'missing_target',
    'nonfinite_anchor', 'bad_anchor', 'clock', 'raw_missing', 'raw_weak', 'raw_duplicate',
    'crop_mismatch', 'duplicate_prediction', 'bad_view_clock', 'missing_view',
    'low_view_score', 'nonfinite_view', 'old_point_corroborated', 'anchor_not_corroborated',
])
def test_conflicting_evidence_prevents_recovery(fault):
    c = cases()[2]; t, e, case = c['track'], c['events'], c['case']; f = case['event_frame']
    target = next(x for x in e if x['frame']==f); protected = ()
    row = next(r for r in case['predictions'] if r['frame']==f)
    if fault == 'manual_target': target['source'] = 'manual'
    elif fault == 'manual_anchor': e.append(dict(frame=f-5, type='hit', source='manual'))
    elif fault == 'protected_target': protected = (f,)
    elif fault == 'protected_anchor': protected = (f-5,)
    elif fault == 'intervening_event': e.append(dict(frame=f-2, type='wall_bounce', source='auto'))
    elif fault == 'cut': t['break_frames'] = [f]
    elif fault == 'identity_cut': t['identity_break_frames'] = [f]
    elif fault == 'missing_anchor': t['accepted'][f-3] = False
    elif fault == 'missing_target': t['accepted'][f] = False
    elif fault == 'nonfinite_anchor': t['points_raw'][f-3] = [np.nan, 2]
    elif fault == 'bad_anchor': t['points_raw'][f-3][1] += 15
    elif fault == 'clock':
        t['timestamps_s'] = (np.arange(len(t['points']))/t['fps']).tolist()
        t['timestamps_s'][f-3] += .01
    elif fault == 'raw_missing': c['candidates'][f] = []
    elif fault == 'raw_weak':
        for v in c['candidates'][f]: v[2] = .1
    elif fault == 'raw_duplicate':
        good = next(v for v in c['candidates'][f] if v[1] < 440)
        c['candidates'][f].append(list(good))
    elif fault == 'crop_mismatch': case['crop'][0] += 1
    elif fault == 'duplicate_prediction': case['predictions'].append(copy.deepcopy(row))
    elif fault == 'bad_view_clock': row['views'][0]['window_start'] += 1
    elif fault == 'missing_view': row['views'].pop()
    elif fault == 'low_view_score':
        for v in row['views'][0]['crop']: v[2] = .1
    elif fault == 'nonfinite_view': row['views'][0]['crop'][0][0] = np.nan
    elif fault == 'old_point_corroborated':
        for v in row['views']:
            v['crop'] = [p for p in v['crop'] if np.linalg.norm(np.array(p[:2])-t['points_raw'][f]) > 6]
            v['crop'].append([*t['points_raw'][f], .9])
    elif fault == 'anchor_not_corroborated':
        anchor = next(r for r in case['predictions'] if r['frame']==f-3)
        anchor['views'][0]['crop'] = []
    assert recover(c, protected) == []


def test_partial_detector_support_does_not_force_second_repair():
    c = cases()[2]; f = c['case']['event_frame']
    next(r for r in c['case']['predictions'] if r['frame']==f+1)['views'] = []
    assert [r['frame'] for r in recover(c)] == [f]


def test_resolution_scaling_and_absolute_clock_preserve_repairs():
    c = cases()[2]; expected = recover(c)
    t = c['track']; t['width'] /= 2; t['height'] /= 2
    t['timestamps_s'] = (1234+np.arange(len(t['points']))/t['fps']).tolist()
    for key in ('points', 'points_raw'):
        t[key] = [None if p is None else [v/2 for v in p] for p in t[key]]
    for row in c['candidates']:
        for p in row: p[:2] = [v/2 for v in p[:2]]
    c['case']['crop'] = [v/2 for v in c['case']['crop']]
    for row in c['case']['predictions']:
        for v in row['views']:
            for mode in ('crop', 'full'):
                for p in v[mode]: p[:2] = [x/2 for x in p[:2]]
    actual = recover(c)
    assert [r['frame'] for r in actual] == [r['frame'] for r in expected]
    np.testing.assert_allclose([r['xy'] for r in actual], np.array([r['xy'] for r in expected])/2)


def test_repaired_measurements_do_not_become_new_extrapolation_anchors():
    c = cases()[2]
    for row in recover(c):
        c['track']['points_raw'][row['frame']] = row['xy']
    assert not approach_windows(c['events'], c['track'], c['candidates'])
    assert not recover(c)
