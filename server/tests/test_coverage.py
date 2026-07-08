"""visible_court_polygon: the synthetic camera (behind the near glass) sees
the far court but not the strip under/behind itself."""

import numpy as np
import pytest

from courtlens.court.calibrate import calibrate, visible_court_polygon
from courtlens.court.spec import get_spec
from test_calibrate import H, W, make_points


@pytest.fixture
def spec():
    return get_spec("padel")


def polygon_area(poly: list) -> float:
    pts = np.array(poly)
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(np.roll(x, 1), y))


def test_visible_polygon_reasonable(spec):
    keys = [
        "corner_nl", "corner_nr", "corner_fl", "corner_fr",
        "service_fl", "service_fr", "t_far", "net_l", "net_r",
        "post_top_l", "glass_top_fl", "glass_top_fr",
    ]
    from dataclasses import asdict

    res = calibrate(spec, make_points(spec, keys), (W, H))
    poly = visible_court_polygon(asdict(res), (W, H), spec)
    assert poly is not None and len(poly) >= 4
    area = polygon_area(poly)
    court_area = spec.width * spec.length
    # camera sees most of the court but not everything (near corners off-frame)
    assert 0.4 * court_area < area < 0.98 * court_area, area
    pts = np.array(poly)
    assert pts[:, 0].min() >= -0.5 and pts[:, 0].max() <= spec.width + 0.5
    assert pts[:, 1].min() >= -0.5 and pts[:, 1].max() <= spec.length + 0.5
    # the far end must be visible, the very-near strip must not be fully
    ys = pts[:, 1]
    assert ys.max() > spec.length * 0.9


def test_no_pose_returns_none(spec):
    poly = visible_court_polygon({"h_court_from_image": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}, (W, H), spec)
    assert poly is None
