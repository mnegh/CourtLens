"""Apply supported floor timestamps after event classification has finished."""
import numpy as np


def apply_late_floor_timing(events, proposals, points, mapper=None):
    """Move only the original surviving floor object; never add or retype events.

    Proposals hold in-memory references to the original classifier events.
    Removed, replaced or retyped events cannot be resurrected by a timestamp.
    Preserve event order and keep a two-frame exclusion around other contacts,
    matching the earlier duplicate-contact rule.
    """
    audit = []
    for proposal in proposals:
        event = proposal['event']
        index = next((i for i, e in enumerate(events) if e is event), None)
        if (index is None or event['type'] != 'floor_bounce'
                or event.get('source', 'auto') != 'auto'
                or event.get('confidence', 0) < .9
                or event['frame'] != proposal['previous_frame']):
            continue
        target = proposal['frame']
        if any(e is not event and abs(e['frame']-target) <= 2 for e in events):
            continue
        before = events[index-1]['frame'] if index else -1
        after = events[index+1]['frame'] if index+1 < len(events) else len(points)
        if not before < target < after or points[target] is None:
            continue
        event['frame'] = target
        event.pop('court_x', None); event.pop('court_y', None)
        if mapper is not None:
            x, y = mapper.to_court(np.asarray([points[target]]))[0]
            event['court_x'], event['court_y'] = float(x), float(y)
        audit.append({k:v for k,v in proposal.items() if k != 'event'})
    events.sort(key=lambda e:e['frame'])
    return audit
