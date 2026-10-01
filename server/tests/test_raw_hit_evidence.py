"""Raw detector corroboration must not turn gaps into invented ball evidence."""
import copy
import json
from pathlib import Path

import pytest

from courtlens.pipeline.contact_context import filter_hit_evidence


def case():
    fixture = json.loads((Path(__file__).parent/'fixtures/amateur_hand_release_arc.json').read_text())
    return fixture['track'], fixture['candidates'], dict(frame=fixture['event_frame'], type='hit')


def test_source_reviewed_hand_release_rejected_without_mutating_track():
    track, raw, event = case()
    frozen = copy.deepcopy((track, raw))
    assert filter_hit_evidence([event], track)[0] == [event]
    kept, audit = filter_hit_evidence([event], track, candidates=raw)
    assert kept == []
    assert audit[0]['raw_corroboration']['frame'] == 6
    assert audit[0]['smooth_fit_rms_px'] == pytest.approx(1.3677379231)
    assert (track, raw) == frozen


def test_late_corroboration_preserves_neighboring_rally_events():
    fixture = json.loads((Path(__file__).parent/'fixtures/amateur_raw_hit_neighbors.json').read_text())
    kept, audit = filter_hit_evidence(fixture['events'], fixture['track'],
        candidates=fixture['candidates'], corroboration_only=True)
    start = fixture['source_start_frame']
    assert [e for e in fixture['events'] if e not in kept] == [
        dict(frame=31593-start, type='hit', source='auto')]
    assert any(e['frame'] == 31613-start and e['type'] == 'hit' for e in kept)
    assert any(e['frame'] == 31604-start and e['type'] == 'floor_bounce' for e in kept)
    assert len(audit) == 1 and audit[0]['action'] == 'suppressed'


@pytest.mark.parametrize('guard', ['weak', 'missing', 'ambiguous', 'distant', 'nonfinite',
                                  'second_gap', 'contact_gap', 'cut', 'identity',
                                  'neighbor_contact', 'impulse', 'protected', 'manual'])
def test_raw_corroboration_abstains_when_evidence_is_inadequate(guard):
    track, raw, event = case()
    events = [event]
    protected = ()
    if guard == 'weak': raw[6][0][2] = .79
    if guard == 'missing': raw[6] = []
    if guard == 'ambiguous': raw[6].append(list(raw[6][0]))
    if guard == 'distant': raw[6][0][0] += 20
    if guard == 'nonfinite': raw[6][0][0] = float('nan')
    if guard == 'second_gap': track['accepted'][7] = False
    if guard == 'contact_gap': track['accepted'][9] = False
    if guard == 'cut': track['break_frames'] = [8]
    if guard == 'identity': track['segments'] = [[0,6],[7,19]]
    if guard == 'neighbor_contact': events.insert(0, dict(frame=6, type='floor_bounce'))
    if guard == 'impulse':
        for f in range(10,13): track['points_raw'][f][0] += 10*(f-9)
    if guard == 'protected': protected = {9}
    if guard == 'manual': event['source'] = 'manual'
    assert event in filter_hit_evidence(events, track, protected, candidates=raw)[0]
