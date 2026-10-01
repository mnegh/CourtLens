"""Observed receiver recovery must not turn camera changes into invented people."""
import copy
import json
from pathlib import Path

import pytest

from courtlens.court.spec import get_spec
from courtlens.pipeline.calibration_player_recovery import recover_calibration_players


@pytest.fixture
def case():
    value = json.loads((Path(__file__).parent/'fixtures/calibration_receiver_recovery.json').read_text())
    value['detections'] = {int(f): ps for f, ps in value['detections'].items()}
    return value


def recover(case, **kwargs):
    return recover_calibration_players(case['artifact'], case['detections'],
        case['calibration'], get_spec('padel'), case['image_size'], **kwargs)


def receiver(person):
    b = person['box']
    return b[0] > 990 and b[2] < 1110 and 410 < b[1] < 460 and 470 < b[3] < 500


def test_real_receiver_recovered_from_observations_and_saved_identity(case):
    before = copy.deepcopy(case)
    rows = recover(case)
    assert [r['frame'] for r in rows] == case['expected_frames']
    assert {r['player']['pid'] for r in rows} == {'far_b'}
    for row in rows:
        assert any(p['box'] == row['player']['box'] for p in case['detections'][row['frame']])
        assert row['old_camera_feet_court'][1] > 20.5
        assert row['player']['feet_court'][1] < 20
        assert len(row['anchor_frames']) == 7
        assert 'kps' not in row['player']  # a box never invents a pose
    assert case == before


def test_no_old_camera_no_recovery(case):
    case['artifact'].pop('calibration_reprojection')
    assert recover(case) == []


def test_unchanged_camera_does_not_claim_a_camera_recovery(case):
    case['artifact']['calibration_reprojection']['source_calibration'] = case['calibration']
    assert recover(case) == []


def test_no_saved_identity_anchors_no_recovery(case):
    for ps in case['artifact']['frames'].values():
        for p in ps:
            p.pop('pid', None)
    assert recover(case) == []


def test_two_anchor_samples_are_insufficient(case):
    frames = case['artifact']['frames']
    for f in sorted(frames, key=int)[:-2]:
        for p in frames[f]:
            if p.get('pid') == 'far_b':
                p.pop('pid')
    assert recover(case) == []


def test_conflicting_anchor_identities_block_recovery(case):
    for p in case['artifact']['frames']['23910']:
        if p.get('pid') == 'far_b':
            p['pid'] = 'different_player'
    assert recover(case) == []


def test_existing_identity_elsewhere_is_not_duplicated(case):
    case['artifact']['frames']['23844'][0]['pid'] = 'far_b'
    assert recover(case) == []


def test_camera_cut_blocks_identity_extension(case):
    assert recover(case, break_frames=[23844]) == []


def test_missing_detection_does_not_bridge_a_track(case):
    case['detections'][23844] = [p for p in case['detections'][23844] if not receiver(p)]
    assert recover(case) == []


def test_duplicate_nearby_detection_makes_association_ambiguous(case):
    ps = case['detections'][23844]
    ps.append(copy.deepcopy(next(p for p in ps if receiver(p))))
    assert recover(case) == []


@pytest.mark.parametrize('score', [0.1, float('nan'), float('inf'), 1.1, None])
def test_unreliable_detection_breaks_support(case, score):
    next(p for p in case['detections'][23844] if receiver(p))['conf'] = score
    assert recover(case) == []


@pytest.mark.parametrize('pose', [[[0, 0, .9]], [[0, 0, float('nan')]]*17,
                                  [[0, 0, -.1]]*17])
def test_invalid_pose_is_not_installed(case, pose):
    next(p for p in case['detections'][23844] if receiver(p))['kps'] = pose
    assert recover(case) == []


def test_observed_pose_is_preserved(case):
    pose = [[1060., 450., .8]]*17
    next(p for p in case['detections'][23844] if receiver(p))['kps'] = pose
    row = next(r for r in recover(case) if r['frame'] == 23844)
    assert row['player']['kps'] == pose
    row['player']['kps'][0][0] = 0
    assert pose[0][0] == 1060


@pytest.mark.parametrize('stride', [0, -3, True, 2.5])
def test_invalid_sampling_is_rejected(case, stride):
    case['artifact']['stride'] = stride
    assert recover(case) == []


def test_off_grid_detection_is_rejected(case):
    case['detections'][23843] = case['detections'].pop(23844)
    assert recover(case) == []


def test_full_saved_court_is_not_overfilled(case):
    case['artifact']['frames']['23844'].append(dict(
        box=[1100, 430, 1125, 490], feet_court=[9.5, 17.], conf=.9, pid='new_player'))
    rows = recover(case)
    assert len(rows) == 43
    assert all(r['frame'] != 23844 for r in rows)


def test_short_fragment_is_not_a_player(case):
    case['detections'] = {f: ps for f, ps in case['detections'].items() if f >= 23883}
    assert recover(case) == []


def test_other_sport_abstains(case):
    assert recover_calibration_players(case['artifact'], case['detections'],
        case['calibration'], get_spec('tennis'), case['image_size']) == []
