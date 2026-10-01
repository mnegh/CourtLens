"""Keep native ViTPose heatmap peaks distinct from detector probabilities."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from courtlens.court.spec import get_spec
from courtlens.pipeline.calibration_player_recovery import recover_calibration_players
from courtlens.pipeline.receiver_return_contacts import _person, refine_receiver_returns


FIXTURES = Path(__file__).parent/'fixtures'


def return_case():
    cases = json.loads((FIXTURES/'amateur_receiver_return_contacts.json').read_text())['cases']
    return next(c for c in cases if c['expected_hit'] is not None)


def apply_return(c):
    return refine_receiver_returns(c['events'], c['track'], c['raw_candidates'],
        {int(f): ps for f, ps in c['players'].items()}, c['stride'], get_spec('padel'), c['proposals'])


def test_installed_vitpose_decoder_preserves_heatmap_peaks_above_one():
    from transformers.models.vitpose.image_processing_vitpose import get_keypoint_predictions
    heatmaps = np.zeros((1, 17, 4, 4), dtype=np.float32)
    heatmaps[:, :, 1, 2] = 1.17
    xy, peaks = get_keypoint_predictions(heatmaps)
    np.testing.assert_allclose(peaks, 1.17)
    np.testing.assert_allclose(xy, np.tile([2, 1], (1, 17, 1)))


@pytest.mark.parametrize('joint', [0, 9, 10, 15, 16])
def test_a_stronger_pose_peak_does_not_remove_the_source_receiver_contact(joint):
    c = return_case(); expected = apply_return(c)
    for f, persons in c['players'].items():
        if int(f) < c['expected_hit']-5:
            continue
        for person in persons:
            if person.get('pid') == 'far_b':
                person['kps'][joint][2] = 1.17
    saved = deepcopy(c)
    actual = apply_return(c)
    assert actual == expected
    assert actual[1][0]['frame'] == c['expected_hit']
    assert c == saved  # No clipping or score normalization.


@pytest.mark.parametrize('score', [-.1, float('nan'), float('inf')])
def test_invalid_joint_scores_still_reject_a_pose(score):
    c = return_case()
    person = next(p for ps in c['players'].values() for p in ps if p.get('pid') == 'far_b')
    person['kps'][9][2] = score
    assert not _person(person, get_spec('padel'))


def test_person_detector_probability_still_has_an_upper_bound():
    c = return_case()
    person = next(p for ps in c['players'].values() for p in ps if p.get('pid') == 'far_b')
    person['conf'] = 1.17
    assert not _person(person, get_spec('padel'))


def test_native_receiver_poses_do_not_break_an_otherwise_supported_recovery():
    c = json.loads((FIXTURES/'calibration_receiver_pose_peaks.json').read_text())
    detections = {int(f): ps for f, ps in c['detections'].items()}
    saved = deepcopy(detections)
    args = (c['calibration'], get_spec('padel'), c['image_size'])
    rows = recover_calibration_players(c['artifact'], detections, *args)
    assert [r['frame'] for r in rows] == c['expected_frames'] == c['expected_frames_with_native_poses']
    assert len(rows) == 44
    for row in rows:
        assert any(p.get('kps') == row['player']['kps'] and p['box'] == row['player']['box']
                   for p in detections[row['frame']])
    assert detections == saved
    old_range_screen = {f: [p for p in ps if not p.get('kps') or max(k[2] for k in p['kps']) <= 1]
                        for f, ps in detections.items()}
    assert sum(len(detections[f])-len(old_range_screen[f]) for f in detections) == 1
    assert recover_calibration_players(c['artifact'], old_range_screen, *args) == []
