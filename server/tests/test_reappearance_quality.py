import copy
import json
from pathlib import Path
import numpy as np
import pytest

from courtlens.pipeline.reappearance_quality import mask_disputed_reappearances, recover_disputed_reappearances

CASES = json.loads((Path(__file__).parent/'fixtures/amateur_reappearance_quality.json').read_text())


def run(c):
    points = [np.asarray(p) if ok else None
              for p, ok in zip(c['track']['points_raw'], c['track']['accepted'])]
    players = {int(k):v for k,v in c['players'].items()}
    audit = mask_disputed_reappearances(points, c['track'], c['case'], players, c['stride'])
    return audit, points, players


def test_source_shoulder_overlap_is_masked_without_replacing_it():
    c = copy.deepcopy(CASES[0]); before = copy.deepcopy(c)
    rows, points, players = run(c); f = 9843-c['source_start_frame']
    assert [r['frame'] for r in rows] == [f]
    assert points[f] is None
    for j, (p, ok) in enumerate(zip(c['track']['points_raw'], c['track']['accepted'])):
        if j == f: continue
        assert (points[j] is not None) == ok
        if ok: np.testing.assert_array_equal(points[j], p)
    assert c == before
    assert mask_disputed_reappearances(points, c['track'], c['case'], players, c['stride']) == []


@pytest.mark.parametrize('case', CASES[1:])
def test_non_shoulder_source_controls_are_unchanged(case):
    assert run(copy.deepcopy(case))[0] == []


@pytest.mark.parametrize('guard', ['missing_view', 'weak_crop', 'crop_disagrees', 'no_dispute',
    'full_support', 'no_pose', 'weak_shoulder', 'other_body_part', 'no_gap', 'long_gap',
    'cut', 'identity', 'no_identity'])
def test_mask_requires_joint_uncertainty_evidence(guard):
    c=copy.deepcopy(CASES[0]); t=c['track']; f=9843-c['source_start_frame']
    row=next(p for p in c['case']['predictions'] if p['frame']==f)
    if guard=='missing_view': row['views'].pop()
    if guard=='weak_crop': row['views'][0]['crop'][0][2]=.49
    if guard=='crop_disagrees': row['views'][0]['crop'][0][0]+=10
    if guard=='no_dispute':
        for v in row['views']: v['crop'][0][:2]=t['points_raw'][f][:]
    if guard=='full_support':
        for v in row['views']: v['full'].append(t['points_raw'][f]+[.4])
    if guard=='no_pose': c['players']={}
    if guard in ('weak_shoulder','other_body_part'):
        for players in c['players'].values():
            for p in players:
                for j in (5,6):
                    if guard=='weak_shoulder': p['kps'][j][2]=.2
                    else: p['kps'][j][1]+=100
    if guard=='no_gap': t['accepted'][f-1]=True
    if guard=='long_gap':
        for j in range(max(0,f-10),f): t['accepted'][j]=False
    if guard=='cut': t['break_frames']=[f]
    if guard=='identity': t['identity_break_frames']=[f]
    if guard=='no_identity': t['segments']=[]
    assert run(c)[0]==[]


def test_outgoing_flight_supports_actual_crop_center_at_visible_shoulder_edge():
    c=copy.deepcopy(CASES[0]);rows,points,players=run(c);f=9843-c['source_start_frame']
    recover_disputed_reappearances(points,c['track'],rows,players,c['stride'])
    assert rows[0]['action']=='recovered'
    assert np.linalg.norm(points[f]-[1284,532])<5
    np.testing.assert_array_equal(points[f],rows[0]['competing_crop_point'])
    assert rows[0]['crop_prediction_error_px']<4
    assert rows[0]['old_prediction_error_px']>8


@pytest.mark.parametrize('guard',['missing_outgoing','outgoing_outlier','wrong_crop',
    'cut_outgoing','identity_outgoing','no_departure'])
def test_unsubstantiated_crop_center_stays_masked(guard):
    c=copy.deepcopy(CASES[0]);rows,points,players=run(c);f=9843-c['source_start_frame']
    if guard=='missing_outgoing': points[f+3]=None
    if guard=='outgoing_outlier': points[f+2]+=np.array([20.,20.])
    if guard=='wrong_crop': rows[0]['competing_crop_point'][0]+=20
    if guard=='cut_outgoing': c['track']['break_frames']=[f+3]
    if guard=='identity_outgoing': c['track']['identity_break_frames']=[f+3]
    if guard=='no_departure': players={}
    recover_disputed_reappearances(points,c['track'],rows,players,c['stride'])
    assert rows[0]['action']=='masked' and points[f] is None
