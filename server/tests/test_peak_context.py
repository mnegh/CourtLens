"""Close-contact hypotheses need spatial evidence before entering the timeline."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from courtlens.models_ml.event_classifier import EventClassifier
from courtlens.pipeline.contact_context import recover_suppressed_floors
from test_floor_context import context


@pytest.mark.parametrize('fps', [25, 30, 50, 60])
def test_suppressed_fine_peak_is_available_without_changing_normal_scan(fps):
    k = max(1, round(fps/30))
    n = 3*fps
    first, second = fps, fps+3*k
    probs = np.tile([.95, .025, .025], (n, 1))
    probs[first] = [.39, .6, .01]
    probs[second] = [.09, .9, .01]

    class Booster:
        def predict(self, features):
            assert len(features) == n
            return probs

    classifier = EventClassifier.__new__(EventClassifier)
    classifier.booster = Booster()
    points = [[100+f, 400] for f in range(n)]
    plain = classifier.scan(points, [[0, n-1]], 1920, fps)
    suppressed = []
    with_context = classifier.scan(points, [[0, n-1]], 1920, fps, suppressed)
    assert with_context == plain == [dict(frame=second, type='hit', confidence=.9)]
    assert suppressed == [dict(frame=first, type='hit', confidence=.6)]


def test_peak_plateau_has_one_hypothesis_and_cross_class_peak_is_retained():
    probs = np.tile([1., 0., 0.], (30, 1))
    probs[9:12] = [.39, .6, .01]
    probs[12] = [.1, .1, .8]
    probs[13] = [.09, .9, .01]
    classifier = EventClassifier.__new__(EventClassifier)
    classifier.booster = type('Booster', (), {'predict': lambda self, features: probs})()
    suppressed = []
    classifier.scan([[100+f, 400] for f in range(30)], [[0, 29]], 1920, 30, suppressed)
    assert suppressed == [dict(frame=9, type='hit', confidence=.6),
                          dict(frame=12, type='floor_bounce', confidence=.8)]


def test_floor_recovery_preserves_nearby_hit_and_inputs():
    f, t, p, m, s = context()
    events = [dict(frame=f+3, type='hit', confidence=.99)]
    candidates = [dict(frame=f, type='hit', confidence=.6)]
    original = deepcopy((events, candidates, t, p))
    added, audit = recover_suppressed_floors(events, candidates, t, p, 3, m, s)
    assert len(added) == len(audit) == 1
    assert added[0]['frame'] == f and added[0]['type'] == 'floor_bounce'
    assert audit[0]['classifier_type'] == 'hit'
    assert (events, candidates, t, p) == original


@pytest.mark.parametrize('change', ['missing_ball', 'missing_players', 'near_wrist',
    'uncalibrated', 'cut', 'manual_neighbour', 'duplicate_peak', 'manual_peak'])
def test_floor_recovery_abstains_without_distinct_observed_floor_evidence(change):
    f, t, p, m, s = context()
    events = []
    candidates = [dict(frame=f, type='hit', confidence=.6)]
    if change == 'missing_ball': t['accepted'][f] = False
    if change == 'missing_players': p = {}
    if change == 'near_wrist': p[f][0]['kps'][9] = [900, 500, 1]
    if change == 'uncalibrated': m = None
    if change == 'cut': t['break_frames'] = [f]
    if change == 'manual_neighbour': events = [dict(frame=f+1, type='hit', source='manual')]
    if change == 'duplicate_peak': events = [dict(frame=f, type='floor_bounce')]
    if change == 'manual_peak': candidates[0]['source'] = 'manual'
    assert recover_suppressed_floors(events, candidates, t, p, 3, m, s) == ([], [])


@pytest.mark.parametrize('change', ['ankle', 'small_excursion', 'step_switch', 'filled_support'])
def test_recovery_rejects_shoes_jitter_and_discontinuous_associations(change):
    f, t, p, m, s = context()
    candidate = dict(frame=f, type='floor_bounce', confidence=.8)
    if change == 'ankle':
        p[f][0]['kps'] += [[0, 0, 0]]*4+[[900, 500, .9], [905, 500, .9]]
    if change == 'small_excursion':
        for point in t['points_raw']: point[1] = 500+(point[1]-500)*.45
    if change == 'step_switch':
        for g, y in zip(range(f-3, f+4), [450, 452, 496, 500, 496, 452, 450]):
            t['points_raw'][g][1] = y
    if change == 'filled_support': t['accepted'][f+3] = False
    assert recover_suppressed_floors([], [candidate], t, p, 3, m, s) == ([], [])


def test_real_floor_recovery_rejects_reviewed_shoe_and_net_candidates():
    from courtlens.court.calibrate import CourtMapper
    cases = json.loads((Path(__file__).parent/'fixtures/amateur_peak_context.json').read_text())
    for case in cases:
        original = deepcopy(case)
        added, audit = recover_suppressed_floors(case['events'], case['candidates'], case['track'],
            {int(k): v for k, v in case['players'].items()}, case['stride'],
            CourtMapper(case['calibration']), SimpleNamespace(width=10, length=20))
        assert bool(added) == case['recover'], (case['clip_id'], case['source_start_frame'])
        assert len(added) == len(audit)
        assert case == original
