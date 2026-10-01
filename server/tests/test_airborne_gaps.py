import copy
import json
from pathlib import Path
import numpy as np
import pytest
from courtlens.pipeline.airborne_gaps import recover_airborne_gaps

CASE = json.loads((Path(__file__).parent/'fixtures/amateur_airborne_gap.json').read_text())
CONTROLS = json.loads((Path(__file__).parent/'fixtures/amateur_foot_paths.json').read_text())


def run(case):
    points=[None if p is None else np.asarray(p,float) for p in case['points']]
    audit=recover_airborne_gaps(points,case['segments'],case['candidates'],
        {int(k):v for k,v in case['players'].items()},case['width'],case['fps'],case['stride'])
    return points,audit


def test_source_dropout_masks_shoe_and_recovers_lower_ranked_ball():
    points,audit=run(CASE)
    assert len(audit)==1
    row=audit[0];lo=CASE['source_start_frame']
    assert row['start_frame']+lo==34230 and row['end_frame']+lo==34241
    assert [f+lo for f in row['observed_frames']]==[34237,34239,34240,34241]
    assert all(points[f-lo] is None for f in range(34230,34237))
    # Source review places the ball below this backward-jumping raw candidate.
    assert points[34238-lo] is None
    for f in row['observed_frames']:
        assert any(np.array_equal(points[f],c[:2]) for c in CASE['candidates'][f])
    for f,p in enumerate(CASE['points']):
        if f not in row['selected']:
            assert points[f] is None if p is None else np.array_equal(points[f],p)


@pytest.mark.parametrize('guard',['cut','weak_anchor','missing_pose','weak_ankles',
                                  'no_return','ambiguous_return','no_rejoin'])
def test_incomplete_evidence_does_not_modify_track(guard):
    case=copy.deepcopy(CASE);lo=case['source_start_frame']
    if guard=='cut':case['segments']=[[0,34229-lo],[34230-lo,len(case['points'])-1]]
    if guard=='weak_anchor':
        for c in case['candidates'][34226-lo]:c[2]=.1
    if guard=='missing_pose':case['players']={}
    if guard=='weak_ankles':
        for players in case['players'].values():
            for p in players:
                for ankle in p['kps'][15:17]:ankle[2]=.1
    if guard=='no_return':
        for f in range(34237-lo,34242-lo):case['candidates'][f]=[]
    if guard=='ambiguous_return':
        cs=case['candidates'][34237-lo];ball=copy.deepcopy(cs[1]);ball[0]+=9;cs.append(ball)
    if guard=='no_rejoin':case['points'][34241-lo]=None
    points,audit=run(case)
    assert audit==[]
    for f,p in enumerate(case['points']):
        assert points[f] is None if p is None else np.array_equal(points[f],p)


@pytest.mark.parametrize('case',[c for c in CONTROLS if not c['expected']],
                         ids=lambda c:str(c['source_start_frame']))
def test_source_low_ball_controls_unchanged(case):
    points,audit=run(case)
    assert audit==[]
    for f,p in enumerate(case['points']):
        assert points[f] is None if p is None else np.array_equal(points[f],p)
