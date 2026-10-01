"""Offline contact-type examples and image/pose features from reviewed intervals.

No play-state label is a negative racket-contact label: handling can include real
racket touches. No event prediction, world speed or calibration enters features.
"""
import numpy as np
from courtlens.models_ml.play_state import PlayStateFeatures
from courtlens.models_ml.event_features import WINDOW, feature_names, window_features


def contact_examples(references):
    """Deduplicate binary interval evidence and exclude contradictory overlap.

    Sample frames describe the interval's context, not exact contact timestamps.
    Rejected floor/wall hypotheses do not imply a racket hit. Uncertain and
    unreviewed intervals provide no supervised target.
    """
    grouped = {}
    for ref in references:
        positive = ref['kind'] == 'hit' and ref['status'] == 'accepted'
        negative = ((ref['kind'] == 'hit' and ref['status'] == 'rejected') or
                    (ref['kind'] != 'hit' and ref['status'] == 'accepted'))
        if not (positive or negative):
            continue
        key = (ref['clip_id'], ref['start_frame'], ref['end_frame'], int(positive))
        grouped.setdefault(key, []).append(ref)
    records = [dict(clip_id=cid, start_frame=first, end_frame=last, label=label,
                    references=refs) for (cid, first, last, label), refs in sorted(grouped.items())]
    kept, conflicts = [], []
    for row in records:
        contradictory = [other for other in records if other['clip_id'] == row['clip_id']
                         and other['label'] != row['label']
                         and max(row['start_frame'], other['start_frame']) <=
                             min(row['end_frame'], other['end_frame'])]
        if contradictory:
            conflicts.append(row)
        else:
            kept.append(row)
    # Overlapping same-label reviews share total weight, without widening their
    # timing annotations or claiming they are independent observations.
    for cid in sorted({r['clip_id'] for r in kept}):
        for label in (0, 1):
            end = -1; group = None
            for row in sorted((r for r in kept if r['clip_id'] == cid and r['label'] == label),
                              key=lambda r: (r['start_frame'], r['end_frame'])):
                if row['start_frame'] > end:
                    group = f"{cid}:{label}:{row['start_frame']}"
                end = max(end, row['end_frame'])
                row['group'] = group
                row['sample_frames'] = sorted({row['start_frame'], row['end_frame'],
                    (row['start_frame']+row['end_frame'])//2})
    return kept, conflicts


class ContactEvidenceFeatures(PlayStateFeatures):
    def __init__(self, track, players):
        bounded = {**track, 'break_frames': sorted(set(track.get('break_frames', []) +
                                                     track.get('identity_break_frames', [])))}
        super().__init__(bounded, players, [])

    def rejection_supported(self, frame):
        """A low score cannot reject a hidden contact or bridge ball identities."""
        radius = max(3, round(.12*self.fps))
        first, last = frame-radius, frame+radius
        if first < 0 or last >= len(self.xy) or self.identities[frame] < 0:
            return False
        return bool(np.all(self.observed[first:last+1]) and
                    np.all(self.identities[first:last+1] == self.identities[frame]))

    def features(self, frame):
        output = {}
        for name, offset, radius in [('local', 0., .2), ('before', -.3, .2),
                                     ('after', .3, .2)]:
            first = max(c for c in self.cuts if c <= frame)
            last = min(c for c in self.cuts if c > frame)-1
            center = min(last, max(first, frame+round(offset*self.fps)))
            values = super().window(center, radius)
            output.update({f'{name}__{k}': v for k,v in values.items()
                           if k != 'context_seconds' and not k.endswith('_per_s')})
        step = max(1, round(self.fps/30.))
        identity = self.identities[frame]
        frames = range(frame-WINDOW*step, frame+WINDOW*step+1)
        points = [self.xy[f].tolist() if 0 <= f < len(self.xy) and self.observed[f]
                  and identity >= 0 and self.identities[f] == identity else None for f in frames]
        values = window_features(points, WINDOW*step, self.width, step=step)
        if values is None:
            values = np.full(len(feature_names()), np.nan)
        output.update(zip(feature_names(), map(float, values)))
        return output
