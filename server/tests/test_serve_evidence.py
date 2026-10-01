"""Source-backed serve abstention and evidence-loss regressions."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from courtlens.pipeline.serve_evidence import supported_serves


FIXTURES = Path(__file__).parent / 'fixtures'
CASES = json.loads((FIXTURES/'amateur_serve_support.json').read_text())['cases']


def evaluate(case, source='auto', confirmed=False):
    frame = case['source_frame']-case['source_start_frame']
    return supported_serves({frame}, [dict(frame=frame,source=source)],
        case['track'], {int(g):ps for g,ps in case['players'].items()},
        case['stride'], [frame] if confirmed else [])


@pytest.mark.parametrize('case', CASES, ids=lambda c: f"{c['clip_id']}-{c['source_frame']}")
def test_reviewed_dead_ball_controls_and_genuine_serves(case):
    original = deepcopy(case)
    kept, audit = evaluate(case)
    frame = case['source_frame']-case['source_start_frame']
    assert kept == ({frame} if case['expected_serve'] else set())
    assert audit[0]['action'] == ('retained' if case['expected_serve'] else 'withheld')
    assert case == original


@pytest.mark.parametrize('missing', ['contact','mask','pose','wrists','departure','identity','cut','span'])
def test_genuine_serve_abstains_when_support_is_lost(missing):
    case = deepcopy(next(c for c in CASES if c['source_frame']==14854))
    frame = case['source_frame']-case['source_start_frame']
    if missing == 'contact': case['track']['accepted'][frame] = False
    elif missing == 'mask': del case['track']['accepted']
    elif missing == 'pose': case['players'] = {}
    elif missing == 'wrists':
        for ps in case['players'].values():
            for p in ps: p['kps'] = []
    elif missing == 'departure':
        for g in range(frame+1,len(case['track']['accepted'])): case['track']['accepted'][g] = False
    elif missing == 'identity':
        for g,ps in case['players'].items():
            if int(g)>frame+case['stride']:
                for p in ps: p['pid'] = 'different'
    elif missing == 'cut': case['track']['break_frames'] = [frame+1]
    elif missing == 'span': case['track']['segments'] = []
    assert evaluate(case)[0] == set()


def test_manual_event_retains_existing_serve_classification():
    case = next(c for c in CASES if c['source_frame']==33973)
    assert not evaluate(case)[0]
    kept, audit = evaluate(case, source='manual')
    assert kept
    assert audit[0]['reason'] == 'manual_event_preserved'


def test_confirmed_sequence_is_not_subject_to_fallback_abstention():
    # Full service evidence may bracket a partially occluded launch. The fallback
    # check must not undo the more specific sequence decision.
    cases = json.loads((FIXTURES/'amateur_service_apex.json').read_text())['cases']
    case = next(c for c in cases if c['source_frame']==40832)
    assert evaluate(case, confirmed=True)[1][0]['reason'] == 'confirmed_service_sequence'


def test_static_target_after_tracking_gap_is_withheld():
    case = next(c for c in CASES if c['source_frame']==23762)
    kept, audit = evaluate(case)
    assert not kept
    assert audit[0]['reason'] == 'static_target_after_gap'


def test_no_candidates_creates_no_serve():
    case = next(c for c in CASES if c['expected_serve'])
    assert supported_serves(set(), [], case['track'], {}, case['stride']) == (set(), [])


def test_departure_pose_tolerance_still_requires_identity_and_visible_wrists():
    case = deepcopy(next(c for c in CASES if c['source_frame']==18232))
    frame = case['source_frame']-case['source_start_frame']
    assert evaluate(case)[0] == {frame}
    for g,ps in case['players'].items():
        if int(g) > frame+case['stride']:
            for p in ps:
                if p.get('pid')=='far_a': p['kps'] = []
    assert not evaluate(case)[0]
