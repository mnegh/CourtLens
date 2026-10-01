"""Offline temporal context layered over the frozen single-window features."""
from courtlens.models_ml.play_state import PlayStateFeatures


class TemporalPlayStateFeatures(PlayStateFeatures):
    def window(self, frame, radius_s=1.5):
        features = super().window(frame, radius_s)
        first = max(c for c in self.cuts if c <= frame)
        last = min(c for c in self.cuts if c > frame)-1
        windows = {}
        for name, offset in [('short', 0), ('before', -.75), ('after', .75)]:
            center = min(last, max(first, frame+round(offset*self.fps)))
            windows[name] = super().window(center, .35)
            features.update({f'{name}__{key}': value for key, value in windows[name].items()
                             if key != 'context_seconds'})
        # Missing evidence remains missing through subtraction. No filled
        # value or predicted play-state label becomes temporal evidence.
        for key in windows['short']:
            if key != 'context_seconds':
                features[f'change__{key}'] = windows['after'][key]-windows['before'][key]
        return features
