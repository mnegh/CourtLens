"""Experimental fusion of source-pixel candidates from a local detector pass."""
import math


def replace_crop_candidates(original, cropped, bounds, *, margin_fraction=.05):
    """Use crop observations in its interior and full-frame ones elsewhere.

    Crop candidates must already be mapped to source pixels. Keep a border
    from the full image because clipping an object removes detector context.
    No fit positions, score boosts or global top-k truncation are introduced.
    """
    x, y, width, height = bounds
    if (not all(math.isfinite(v) for v in bounds) or width <= 0 or height <= 0
            or not 0 <= margin_fraction < .5):
        raise ValueError('invalid crop bounds or margin')
    mx, my = width*margin_fraction, height*margin_fraction
    def inside(point):
        return x+mx <= point[0] < x+width-mx and y+my <= point[1] < y+height-my
    result = [list(c) for c in original if not inside(c)]
    result.extend(list(c) for c in cropped if inside(c))
    return sorted(result, key=lambda c: c[2], reverse=True)


def augment_crop_candidates(original, cropped, bounds, *, agreement_px=5., margin_fraction=.05):
    """Keep full-frame observations and add genuinely new interior crop blobs.

    Nearby crop duplicates corroborate the existing measured centroid without
    moving it or boosting its score. Distinct alternatives survive for temporal
    association; confidence scores from different scales are not independent
    probabilities and are never added together.
    """
    if not math.isfinite(agreement_px) or agreement_px < 0:
        raise ValueError('invalid candidate agreement radius')
    interior = replace_crop_candidates([], cropped, bounds, margin_fraction=margin_fraction)
    result = [list(c) for c in original]
    for candidate in interior:
        if not any(math.dist(candidate[:2], other[:2]) <= agreement_px for other in result):
            result.append(candidate)
    return sorted(result, key=lambda c: c[2], reverse=True)


def merge_crop_candidates(original, cropped, bounds, *, agreement_px=5., margin_fraction=.05,
                          strong_support_only=False):
    """Keep the stronger actual measurement for spatially agreeing candidates.

    Unlike replacement, a crop miss cannot delete an original observation.
    Unlike augmentation, a weak original cannot hide stronger crop evidence.
    Scores are used only to choose a measured candidate, never combined or
    transferred to another centroid. Cross-scale scores are not calibrated
    probabilities; this is an offline association experiment. With
    ``strong_support_only``, preserve the original unless a crop crosses the
    existing 0.8 strong-observation threshold and the original does not.
    """
    if not math.isfinite(agreement_px) or agreement_px < 0:
        raise ValueError('invalid candidate agreement radius')
    interior = replace_crop_candidates([], cropped, bounds, margin_fraction=margin_fraction)
    result = [list(c) for c in original]
    for candidate in interior:
        nearby = [(math.dist(candidate[:2], other[:2]), i)
                  for i, other in enumerate(result)
                  if math.dist(candidate[:2], other[:2]) <= agreement_px]
        if not nearby:
            result.append(candidate)
        else:
            _, index = min(nearby)
            replace = (candidate[2] >= .8 > result[index][2] if strong_support_only
                       else candidate[2] > result[index][2])
            if replace:
                result[index] = candidate
    return sorted(result, key=lambda c: c[2], reverse=True)
