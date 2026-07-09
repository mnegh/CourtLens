"""Analytics units: net sag profile, clearance from a fitted flight, zones."""

import numpy as np

from courtlens.api.stats import _zone
from courtlens.court.spec import get_spec
from courtlens.pipeline.spin import net_clearance


def test_net_sag_profile():
    tennis = get_spec("tennis")
    assert abs(tennis.net_height_at(tennis.width / 2) - 0.914) < 1e-9
    assert abs(tennis.net_height_at(0.0) - 1.07) < 1e-9
    assert abs(tennis.net_height_at(tennis.width) - 1.07) < 1e-9
    # monotonic from center to post
    q = tennis.net_height_at(tennis.width * 0.75)
    assert 0.914 < q < 1.07
    padel = get_spec("padel")
    assert abs(padel.net_height_at(padel.width / 2) - 0.88) < 1e-9
    assert abs(padel.net_height_at(0.0) - 0.92) < 1e-9


def test_net_clearance_from_fit():
    spec = get_spec("tennis")
    # lifted drive from the near baseline: crosses ~1.7 m up at the net
    fit = {
        "p0": [5.0, 2.0, 1.0],
        "v0": [0.0, 20.0, 4.0],
        "k_m": 0.0,
        "n": 40,
        "dt": 1 / 60,
    }
    c = net_clearance(fit, spec)
    assert c is not None
    assert 0.4 < c < 1.2, c
    # a flat shot that dips into the tape -> negative clearance (net contact)
    netted = dict(fit, v0=[0.0, 20.0, 2.0])
    cn = net_clearance(netted, spec)
    assert cn is not None and cn < 0
    # a shot that never reaches the net -> None
    fit_short = dict(fit, v0=[0.0, 2.0, 1.0], n=10)
    assert net_clearance(fit_short, spec) is None


def test_bounce_zones():
    spec = get_spec("tennis")
    z = _zone(spec, 5.5, 1.0)  # near half, deep (far from net), center lane
    assert z == {"half": "near", "depth": "deep", "lane": "center"}
    z = _zone(spec, 1.0, 11.0)  # near half, short (close to net), left lane
    assert z == {"half": "near", "depth": "short", "lane": "left"}
    z = _zone(spec, 10.0, 22.0)  # far half, deep, right lane
    assert z == {"half": "far", "depth": "deep", "lane": "right"}
