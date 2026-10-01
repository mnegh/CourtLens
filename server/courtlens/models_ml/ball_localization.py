"""Offline image descriptors for the quality of an observed ball location.

Nearby ball presence does not establish that the supplied point is on it.
These descriptors expose component displacement and size to a classifier;
they never move a point, manufacture an observation, or decide match ownership.
"""
import cv2
import numpy as np


def ball_localization(image, xy):
    """Measure nearby colored/bright components in a 65px canonical patch.

    Distances are pixels at a 1920-wide reference scale. Missing components
    have NaN descriptors and a zero presence flag. Off-image pixels are excluded.
    No threshold here constitutes an automatic ball rejection rule.
    """
    image = np.asarray(image)
    point = np.asarray(xy, dtype=float)
    if (image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8
            or min(image.shape[:2]) < 2):
        raise ValueError('expected a nonempty uint8 BGR image')
    height, width = image.shape[:2]
    if (point.shape != (2,) or not np.all(np.isfinite(point))
            or not 0 <= point[0] <= width-1 or not 0 <= point[1] <= height-1):
        raise ValueError('center must be a finite visible image coordinate')
    axis = np.arange(-32, 33, dtype=np.float32)
    dx, dy = np.meshgrid(axis, axis)
    mx = (point[0] + dx * width / 1920.).astype(np.float32)
    my = (point[1] + dy * width / 1920.).astype(np.float32)
    valid = (mx >= 0) & (mx <= width-1) & (my >= 0) & (my <= height-1)
    patch = cv2.remap(image, mx, my, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    yellow = ((hsv[:, :, 0] >= 20) & (hsv[:, :, 0] <= 55)
              & (hsv[:, :, 1] >= 70) & (hsv[:, :, 2] >= 80))
    pale = (hsv[:, :, 1] <= 100) & (hsv[:, :, 2] >= 180)
    radius = np.hypot(dx, dy)
    names = ('nearest_distance', 'centroid_distance', 'area', 'width',
             'height', 'elongation', 'fill', 'patch_edge', 'center_inside',
             'rms_distance')
    features = {}
    for name, color in [('yellow', yellow), ('pale', pale)]:
        mask = color & valid
        count, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        prefix = f'local_{name}_'
        features[prefix+'present'] = float(count > 1)
        for key in names:
            features[prefix+key] = np.nan
        if count > 1:
            # Select by closest actual pixel, then centroid distance and label
            # for deterministic ties. No reference annotation enters selection.
            distances = {i: float(np.min(radius[labels == i])) for i in range(1, count)}
            chosen = min(distances, key=lambda i: (distances[i],
                         np.linalg.norm(centers[i]-[32, 32]), i))
            ys, xs = np.nonzero(labels == chosen)
            covariance = np.cov(np.array([xs, ys]), bias=True) if len(xs) > 1 else np.zeros((2, 2))
            eig = np.linalg.eigvalsh(covariance)
            w, h, area = stats[chosen, 2:5]
            values = (distances[chosen], np.linalg.norm(centers[chosen]-[32, 32]),
                      area, w, h, np.sqrt((eig[1]+1)/(eig[0]+1)), area/(w*h),
                      np.any((xs == 0) | (xs == 64) | (ys == 0) | (ys == 64)),
                      labels[32, 32] == chosen,
                      np.sqrt(np.mean((xs-32.)**2+(ys-32.)**2)))
            features.update({prefix+k: float(v) for k, v in zip(names, values)})
        for r in (4, 8):
            core = (radius <= r) & valid
            ring = (radius > r) & (radius <= 2*r) & valid
            features[prefix+f'core_ring_r{r}'] = (
                float(np.mean(mask[core])-np.mean(mask[ring]))
                if np.any(core) and np.any(ring) else np.nan)
    return features
