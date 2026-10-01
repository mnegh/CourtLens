"""Explicit experiment at the classifier's inconsistent suppression boundary."""
import json
from pathlib import Path

import numpy as np
import pytest

from courtlens.models_ml.event_classifier import EventClassifier


def scan(probs, fps=25, experimental=False):
    model = EventClassifier.__new__(EventClassifier)
    model.booster = type('Booster', (), {'predict': lambda self, features: probs})()
    return model.scan([[100+i, 400] for i in range(len(probs))],
        [[0, len(probs)-1]], 1920, fps, experimental_peak_boundary=experimental)


@pytest.mark.parametrize('fps', [25, 30, 50, 60])
def test_exact_separation_is_experimental_and_scales_with_fps(fps):
    separation = 4*max(1, round(fps/30))
    probs = np.tile([1., 0., 0.], (3*fps, 1))
    probs[fps] = [.02, .975, .005]
    probs[fps+separation] = [.04, .953, .007]
    assert [e['frame'] for e in scan(probs, fps)] == [fps]
    assert [e['frame'] for e in scan(probs, fps, True)] == [fps, fps+separation]


@pytest.mark.parametrize('class_index', [1, 2])
def test_closer_events_still_merge_across_same_or_different_classes(class_index):
    probs = np.tile([1., 0., 0.], (50, 1))
    probs[20] = [.025, .975, 0.]
    probs[23] = [0., 0., 0.]
    probs[23, class_index] = .95
    assert [e['frame'] for e in scan(probs, experimental=True)] == [20]


def test_flat_probability_plateau_emits_one_event():
    probs = np.tile([1., 0., 0.], (50, 1))
    probs[20:30] = [.05, .95, 0.]
    assert [e['frame'] for e in scan(probs, experimental=True)] == [20]


def test_real_crop_probabilities_retain_the_source_confirmed_contact():
    row = json.loads((Path(__file__).parent/'fixtures/amateur_crop_peak_boundary.json').read_text())
    probabilities = row['probabilities']
    origin = probabilities[0]['frame']
    probs = np.asarray([[p[k] for k in ('none', 'hit', 'floor')] for p in probabilities])
    start, end = row['accepted_interval']
    assert not any(start <= origin+e['frame'] <= end for e in scan(probs))
    assert any(start <= origin+e['frame'] <= end for e in scan(probs, experimental=True))
