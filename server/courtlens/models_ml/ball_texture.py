"""Offline source-pixel texture descriptors at an observed image location.

Color alone cannot distinguish a yellow racket face from a ball. These inputs
describe intensity variation and local edge structure, without asserting a
class, changing the supplied coordinate, or determining rally ownership.
"""
import cv2
import numpy as np


def ball_texture(image, xy):
    """Return multiscale gradients and rotation-invariant local-pattern bins.

    The patch is sampled at a 1920-wide canonical scale. Extra context supports
    filters around the measured disks; a pixel is used only when its full 5x5
    neighborhood is visible. Missing neighborhoods remain unknown, not padded
    texture. Local binary patterns compare each pixel to eight neighbors and
    group patterns by transition count and number of brighter neighbors.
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
    axis = np.arange(-36, 37, dtype=np.float32)
    dx, dy = np.meshgrid(axis, axis)
    mx = (point[0]+dx*width/1920.).astype(np.float32)
    my = (point[1]+dy*width/1920.).astype(np.float32)
    valid = (mx >= 0) & (mx <= width-1) & (my >= 0) & (my <= height-1)
    patch = cv2.remap(image, mx, my, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float64)/255.
    supported = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8),
                          borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)/8.
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)/8.
    gradient = np.hypot(gx, gy)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F, ksize=1)
    residual = gray-cv2.GaussianBlur(gray, (5, 5), 1.)
    directions = ((-1, -1), (-1, 0), (-1, 1), (0, 1),
                  (1, 1), (1, 0), (1, -1), (0, -1))
    bits = np.stack([np.roll(np.roll(gray, oy, axis=0), ox, axis=1) >= gray
                     for oy, ox in directions])
    transitions = np.sum(bits != np.roll(bits, 1, axis=0), axis=0)
    bins = np.where(transitions <= 2, np.sum(bits, axis=0), 9)
    radius = np.hypot(dx, dy)
    features = {}
    names = ('gradient_mean', 'gradient_p90', 'laplacian_abs_mean',
             'highpass_rms', 'edge_fraction', 'anisotropy')
    for r in (4, 8, 16, 32):
        disk = radius <= r
        selected = disk & supported
        prefix = f'texture_r{r}_'
        features[prefix+'coverage'] = float(np.mean(supported[disk]))
        values = [np.nan]*len(names)
        if np.any(selected):
            sx, sy = gx[selected], gy[selected]
            xx, yy, cross = np.mean(sx*sx), np.mean(sy*sy), np.mean(sx*sy)
            anisotropy = np.hypot(xx-yy, 2*cross)/(xx+yy+1e-12)
            values = (np.mean(gradient[selected]), np.quantile(gradient[selected], .9),
                      np.mean(np.abs(laplacian[selected])),
                      np.sqrt(np.mean(residual[selected]**2)),
                      np.mean(gradient[selected] >= .05), anisotropy)
        features.update({prefix+n: float(v) for n, v in zip(names, values)})
        if r in (16, 32):
            hist = np.bincount(bins[selected], minlength=10).astype(float)
            hist = hist/hist.sum() if hist.sum() else np.full(10, np.nan)
            features.update({prefix+f'pattern_{i}': float(v) for i, v in enumerate(hist)})
    return features
