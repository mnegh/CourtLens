"""Source-pixel descriptors for offline ball/distractor experiments.

Coordinates must be observed image locations, never fitted trajectory points.
Features describe appearance only; they cannot establish play state or speed.
No classifier from this experiment is connected to runtime tracking.
"""
import cv2
import numpy as np


def ball_appearance(image, xy):
    """Describe a BGR image around one location at a 1920-wide reference scale.

    Invalid/out-of-image centers fail explicitly. At image edges, statistics
    use only visible pixels and report coverage; zero padding is not evidence.
    The same fixed physical image fractions are sampled at every resolution.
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
    scale = width/1920.
    mx = (point[0]+scale*dx).astype(np.float32)
    my = (point[1]+scale*dy).astype(np.float32)
    valid = (mx >= 0) & (mx <= width-1) & (my >= 0) & (my <= height-1)
    patch = cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    yellow = ((hsv[:, :, 0] >= 20) & (hsv[:, :, 0] <= 55)
              & (hsv[:, :, 1] >= 70) & (hsv[:, :, 2] >= 80) & valid)
    radius = np.hypot(dx, dy)
    features = {}
    for r in (2, 4, 8, 16, 32):
        disk = radius <= r
        selected = disk & valid
        pixels = patch[selected]/255.
        features[f'coverage_r{r}'] = float(np.mean(valid[disk]))
        for channel, name in enumerate(('blue', 'green', 'red')):
            features[f'{name}_mean_r{r}'] = float(np.mean(pixels[:, channel]))
            features[f'{name}_std_r{r}'] = float(np.std(pixels[:, channel]))
        features[f'yellow_fraction_r{r}'] = float(np.mean(yellow[selected]))
        features[f'saturation_mean_r{r}'] = float(np.mean(hsv[:, :, 1][selected])/255.)
        features[f'value_mean_r{r}'] = float(np.mean(hsv[:, :, 2][selected])/255.)
    # A nearby colored component's size/shape can distinguish a racket face
    # from a small ball. Motion blur, occlusion and yellow equipment remain
    # ambiguous; these are model inputs, never a hard rejection rule.
    count, labels, stats, centers = cv2.connectedComponentsWithStats(yellow.astype(np.uint8))
    ids = np.unique(labels[(radius <= 3) & valid])
    ids = [int(i) for i in ids if i != 0]
    if ids:
        chosen = min(ids, key=lambda i: np.linalg.norm(centers[i]-[32, 32]))
        ys, xs = np.nonzero(labels == chosen)
        covariance = np.cov(np.array([xs, ys]), bias=True) if len(xs) > 1 else np.zeros((2, 2))
        eigenvalues = np.linalg.eigvalsh(covariance)
        features['yellow_component_area'] = float(stats[chosen, cv2.CC_STAT_AREA])
        features['yellow_component_elongation'] = float(np.sqrt((eigenvalues[1]+1)/(eigenvalues[0]+1)))
        features['yellow_component_fill'] = float(len(xs)/(stats[chosen, cv2.CC_STAT_WIDTH]*stats[chosen, cv2.CC_STAT_HEIGHT]))
        features['yellow_component_patch_edge'] = float(np.any((xs == 0) | (xs == 64) | (ys == 0) | (ys == 64)))
    else:
        for name in ('area', 'elongation', 'fill', 'patch_edge'):
            features[f'yellow_component_{name}'] = np.nan
    return features
