"""Existing serves may survive handling without restoring the handling chain."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from courtlens.pipeline.service_departures import restore_service_departures


CASES = json.loads((Path(__file__).parent/'fixtures/amateur_service_departures.json').read_text())


def evaluate(c):
    return restore_service_departures(c['before'],c['after'],c['track'],
        {int(f):ps for f,ps in c['players'].items()},c['stride'],10,3)


@pytest.mark.parametrize('index',range(9))
def test_actual_service_sequences_and_reviewed_controls(index):
    c=deepcopy(CASES[index]);original=deepcopy(c);after,audit=evaluate(c)
    expected=[c['source_frame']-c['source_start']] if c['expected_restored'] else []
    assert [r['frame'] for r in audit]==expected
    assert c==original
    additions=[e for e in after if e not in c['after']]
    assert additions==[next(e for e in c['before'] if e['frame']==f) for f in expected]
    assert all(e in after for e in c['after'])
    assert [e for e in after if e['type']!='hit']==[e for e in c['after'] if e['type']!='hit']


@pytest.mark.parametrize('fault',['no_raw','no_mask','no_segments','no_players',
    'no_release','no_rebound','no_departure','cut_at_contact','identity_cut',
    'cut_after_contact','irregular_clock','manual','duplicate','missing_candidate',
    'already_kept','neighbor_contact','missing_wrists','low_pose_confidence'])
def test_missing_or_competing_evidence_cannot_restore_a_serve(fault):
    c=deepcopy(CASES[0]);t=c['track'];h=c['source_frame']-c['source_start']
    hit=next(e for e in c['before'] if e['frame']==h)
    if fault=='no_raw':t.pop('points_raw')
    if fault=='no_mask':t.pop('accepted')
    if fault=='no_segments':t['segments']=[]
    if fault=='no_players':c['players']={}
    if fault=='no_release':t['accepted'][h-30:h-10]=[False]*20
    if fault=='no_rebound':t['accepted'][h-10:h]=[False]*10
    if fault=='no_departure':t['accepted'][h+1:h+20]=[False]*19
    if fault=='cut_at_contact':t['break_frames']=[h]
    if fault=='identity_cut':t['identity_break_frames']=[h-2]
    if fault=='cut_after_contact':t['identity_break_frames']=[h+7]
    if fault=='irregular_clock':t['timestamps_s']=[v*1.2 for v in t['timestamps_s']]
    if fault=='manual':hit['source']='manual'
    if fault=='duplicate':c['before'].append(dict(hit))
    if fault=='missing_candidate':c['before'].remove(hit)
    if fault=='already_kept':c['after'].append(dict(hit))
    if fault=='neighbor_contact':c['after'].append(dict(frame=h+2,type='floor_bounce'))
    for ps in c['players'].values():
        for p in ps:
            if fault=='missing_wrists':p['kps']=[]
            if fault=='low_pose_confidence':p['conf']=.1
    after,audit=evaluate(c)
    assert audit==[]
    assert sorted(after,key=lambda e:e['frame'])==sorted(c['after'],key=lambda e:e['frame'])


def test_display_points_do_not_supply_service_evidence():
    c=deepcopy(CASES[0]);before=evaluate(c)
    c['track']['points']=[[0.,0.]]*len(c['track']['points'])
    assert evaluate(c)==before


def test_resolution_and_clock_origin_preserve_recovered_event():
    c=deepcopy(CASES[0]);t=c['track'];t['width']/=2;t['height']/=2
    t['points_raw']=[[v/2 for v in p] if p else None for p in t['points_raw']]
    t['timestamps_s']=[v+500 for v in t['timestamps_s']]
    for ps in c['players'].values():
        for p in ps:
            p['box']=[v/2 for v in p['box']]
            for k in p.get('kps',[]):k[:2]=[v/2 for v in k[:2]]
    assert [r['frame'] for r in evaluate(c)[1]]==[c['source_frame']-c['source_start']]
