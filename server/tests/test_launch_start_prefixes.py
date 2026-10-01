import copy
import json
from pathlib import Path

import pytest

from courtlens.court.spec import get_spec
from courtlens.pipeline.launch_start_observations import recover_launch_start_prefixes


def source(index=1):
    c = json.loads((Path(__file__).parent/'fixtures/amateur_launch_prefixes.json').read_text())['cases'][index]
    c['pframes'] = {int(k): v for k, v in c['pframes'].items()}
    return c


def run(c):
    return recover_launch_start_prefixes(c['track'], c['candidates'], c['events'],
        c['pframes'], c['stride'], get_spec('padel'), c['case'])


@pytest.mark.parametrize('index', [1, 2])
def test_source_missing_prefix_uses_actual_centroid_and_preserves_identity(index):
    c = source(index); saved = copy.deepcopy(c)
    rows = run(c)
    assert len(rows) == 1
    row = rows[0]; f = c['start_frame']-1
    assert row['frame'] == f
    middle = next(v for q in c['case']['predictions'] if q['frame'] == f
                  for v in q['views'] if v['position'] == 1)
    assert row['xy'] in [v[:2] for v in middle['crop']]
    assert row['event_type'] is None and row['metric_speed_kmh'] is None
    assert c == saved


def test_source_unresolved_contact_remains_unobserved():
    assert run(source(0)) == []


@pytest.mark.parametrize('fault', ['missing_view', 'disagreement', 'duplicate',
    'low_confidence', 'anchor_missing', 'anchor_wrong_ball', 'already_observed',
    'malformed_accepted', 'manual', 'identity_cut', 'wrong_crop', 'wrong_start'])
def test_unsupported_prefix_is_not_recovered(fault):
    c = source(); f = c['start_frame']-1
    row = next(r for r in c['case']['predictions'] if r['frame'] == f)
    if fault == 'missing_view': row['views'].pop()
    elif fault == 'disagreement':
        for candidate in row['views'][0]['crop']: candidate[0] += 50
    elif fault == 'duplicate': c['case']['predictions'].append(copy.deepcopy(row))
    elif fault == 'low_confidence':
        for v in row['views']:
            for candidate in v['crop']: candidate[2] = .49
    elif fault in ['anchor_missing', 'anchor_wrong_ball']:
        anchor = next(r for r in c['case']['predictions'] if r['frame'] == c['start_frame']+4)
        for v in anchor['views']:
            if fault == 'anchor_missing': v['crop'] = []
            else:
                for candidate in v['crop']: candidate[0] += 50
    elif fault == 'already_observed':
        c['track']['accepted'][f] = True
        c['track']['points_raw'][f] = [949., 445.]
    elif fault == 'malformed_accepted':
        c['track']['accepted'][f] = True
        c['track']['points_raw'][f] = None
    elif fault == 'manual': c['events'].append(dict(frame=f, source='manual', type='hit'))
    elif fault == 'identity_cut': c['track']['identity_break_frames'] = [f]
    elif fault == 'wrong_crop': c['case']['crop'][0] += 1
    elif fault == 'wrong_start': c['case']['start_frame'] -= 1
    assert run(c) == []
