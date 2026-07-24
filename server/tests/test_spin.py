"""Spin fit round-trip: simulate spun 3D trajectories with the same physics
model, project through the synthetic camera, and check fit_shot + classify
recover the spin class and a parallax-free speed."""

import numpy as np
import pytest

from courtlens.pipeline.spin import (
    _simulate,
    classify,
    fit_shot,
    lifter_applies,
)
from test_events import camera, project

FPS = 60.0


def make_shot(k_m: float, v0=(1.0, 12.0, 3.0), p0=(4.0, 4.0, 1.2), n=30, noise=0.0, seed=0):
    pts3 = _simulate(np.array(p0), np.array(v0), k_m, n, 1.0 / FPS)
    img = project(pts3)
    if noise:
        rng = np.random.default_rng(seed)
        img = img + rng.normal(0, noise, img.shape)
    return img, np.linalg.norm(v0)


def run_fit(img):
    k, rvec, tvec = camera()
    # deliberately rough guesses (what the stage derives from the homography)
    return fit_shot(
        img, FPS, k, None, rvec, tvec,
        p0_guess=np.array([4.5, 5.0, 1.0]),
        v0_guess=np.array([0.5, 10.0, 1.0]),
    )


@pytest.mark.parametrize(
    "k_m,expected",
    [(-0.012, "topspin"), (0.012, "backspin"), (0.0, "flat")],
)
def test_spin_classes_recovered(k_m, expected):
    img, true_speed = make_shot(k_m)
    fit = run_fit(img)
    assert fit is not None
    spin, conf = classify(fit["k_m"], fit["residual_px"])
    assert spin == expected, f"k_m fitted {fit['k_m']:.4f}"
    assert conf > 0.3
    # parallax-free speed within 5% on noise-free input
    assert abs(fit["speed_ms"] - true_speed) / true_speed < 0.05


def test_spin_with_pixel_noise():
    img, true_speed = make_shot(-0.012, noise=1.5)
    fit = run_fit(img)
    assert fit is not None
    spin, _ = classify(fit["k_m"], fit["residual_px"])
    assert spin == "topspin"
    assert abs(fit["speed_ms"] - true_speed) / true_speed < 0.15


def test_lifter_covers_rejected_anchored_fits():
    """The anchored fit wins when it converges, but a rejected one must
    not leave the shot with no 3D speed at all (task #72): a mistyped
    event gives a parallax-displaced anchor and a truncated flight, and
    the residual gate is where those shots died silently."""
    anchor = {"kind": "floor", "xy": (5.0, 15.0), "t": 0.4}
    assert lifter_applies(anchor, False) is True     # rejected -> rescue
    assert lifter_applies(anchor, True) is False     # good anchor wins
    assert lifter_applies(None, True) is True        # unanchored: lifter
    assert lifter_applies(None, False) is True


def test_garbage_input_rejected():
    rng = np.random.default_rng(2)
    img = rng.uniform(0, 1000, (30, 2))
    fit = run_fit(img)
    if fit is not None:
        spin, conf = classify(fit["k_m"], fit["residual_px"])
        assert spin == "unknown" or conf < 0.3
