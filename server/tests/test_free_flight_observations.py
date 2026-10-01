"""Source-reviewed repairs, abstentions and observation-provenance safeguards."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from courtlens.pipeline.free_flight_observations import (
    propose_flight_observations, recover_flight_observations)
from courtlens.pipeline.launch_crop_recovery import launch_crop


DATA = Path(__file__).parent/'fixtures/amateur_free_flight_recovery.json'
RECOVERED = {32925: [32929], 3212: [3221], 18002: [18007], 20898: [20903],
             31503: [31509, 31511, 31512], 40201: [40205]}


def case(hit=31503):
    return next(r for r in json.loads(DATA.read_text())['cases'] if r['source_hit_frame'] == hit)


def recover(row):
    return recover_flight_observations(row['track'], row['selection'], row['case'])


@pytest.mark.parametrize('index', range(25))
def test_real_scan_and_previous_controls_retain_only_actual_detector_centroids(index):
    row = json.loads(DATA.read_text())['cases'][index]
    before = deepcopy(row)
    audit = recover(row)
    repaired = audit['recovered'] if audit else []
    assert [r['frame']+row['source_start_frame'] for r in repaired] == RECOVERED.get(row['source_hit_frame'], [])
    for r in repaired:
        pred = next(p for p in row['case']['predictions'] if p['frame'] == r['frame'])
        middle = next(v for v in pred['views'] if v['position'] == 1)
        assert r['xy'] == middle['crop'][0][:2]
        assert r['candidate_error_px'] <= 3
        assert r['candidate_error_px'] <= .5*r['original_error_px']
    assert row == before


@pytest.mark.parametrize('failure', [
    'missing_raw', 'missing_segments', 'empty_segments', 'unobserved_contact',
    'unobserved_support', 'nonfinite_support', 'identity_cut', 'camera_cut',
    'wrong_time', 'wrong_hit', 'unordered_frames', 'skipped_frame', 'short_window',
    'wrong_crop', 'wrong_case_hit', 'duplicate_prediction', 'missing_view',
    'duplicate_position', 'wrong_alignment', 'weak_view', 'nonfinite_candidate',
    'invalid_confidence', 'wrong_candidate', 'competing_view'])
def test_missing_or_conflicting_evidence_prevents_recovery(failure):
    row = case(); t, s, c = row['track'], row['selection'], row['case']
    if failure == 'missing_raw':
        t.pop('points_raw')
    elif failure == 'missing_segments':
        t.pop('segments')
    elif failure == 'empty_segments':
        t['segments'] = []
    elif failure == 'unobserved_contact':
        t['accepted'][s['hit_frame']] = False
    elif failure == 'unobserved_support':
        t['accepted'][s['frames'][-1]] = False
    elif failure == 'nonfinite_support':
        t['points_raw'][s['frames'][-1]][0] = float('nan')
    elif failure in ('identity_cut', 'camera_cut'):
        t['identity_break_frames' if failure == 'identity_cut' else 'break_frames'] = [10]
    elif failure == 'wrong_time':
        s['contact_time_s'] += .04
    elif failure == 'wrong_hit':
        s['hit_frame'] = -1
    elif failure == 'unordered_frames':
        s['frames'].reverse()
    elif failure == 'skipped_frame':
        s['frames'].pop(7)
    elif failure == 'short_window':
        s['frames'] = s['frames'][:9]
    elif failure == 'wrong_crop':
        c['crop'][0] += 1
    elif failure == 'wrong_case_hit':
        c['gap_frame'] += 1
    elif failure == 'duplicate_prediction':
        c['predictions'].append(deepcopy(c['predictions'][0]))
    else:
        for p in c['predictions']:
            views = p['views']
            if failure == 'missing_view':
                views.pop()
            elif failure == 'duplicate_position':
                views[0]['position'] = views[1]['position']
            elif failure == 'wrong_alignment':
                views[0]['window_start'] += 1
            elif failure == 'weak_view':
                views[0]['crop'][0][2] = .49
            elif failure == 'nonfinite_candidate':
                views[0]['crop'][0][0] = float('nan')
            elif failure == 'invalid_confidence':
                views[0]['crop'][0][2] = 1.01
            elif failure == 'competing_view':
                views[0]['crop'][0][0] += 20
            elif failure == 'wrong_candidate':
                for v in views:
                    v['crop'][0][0] += 20
    audit = recover(row)
    assert audit is None or not audit['recovered']


def test_cleaned_source_arc_needs_no_further_recovery():
    row = case()
    for r in recover(row)['recovered']:
        row['track']['points_raw'][r['frame']] = r['xy']
    assert propose_flight_observations(row['track'], row['selection']) is None


def test_explicit_timestamps_override_nominal_fps():
    row = case(); expected = recover(row)
    row['track']['fps'] = 120
    assert recover(row) == expected


def test_time_origin_and_resolution_do_not_change_selected_frames():
    row = case(); expected = recover(row)
    row['track']['timestamps_s'] = [t+123 for t in row['track']['timestamps_s']]
    row['selection']['contact_time_s'] += 123
    t = row['track']; t['width'] *= 2; t['height'] *= 2
    for key in ['points_raw', 'points']:
        t[key] = [None if p is None else [2*x for x in p] for p in t[key]]
    # Integer crop rounding is performed at the new source resolution.
    row['case']['crop'] = launch_crop(t, row['selection']['hit_frame'])
    for p in row['case']['predictions']:
        for v in p['views']:
            for mode in ['crop', 'full']:
                v[mode] = [[2*x, 2*y, score] for x, y, score in v[mode]]
    actual = recover(row)
    assert [r['frame'] for r in actual['recovered']] == [r['frame'] for r in expected['recovered']]
    for a, e in zip(actual['recovered'], expected['recovered'], strict=True):
        assert a['xy'] == pytest.approx(np.asarray(e['xy'])*2)


def test_raw_points_and_masks_are_required_even_with_a_perfect_display_curve():
    row = case(); expected = recover(row)
    row['track']['points'] = [[0., 0.] for _ in row['track']['points']]
    assert recover(row) == expected
