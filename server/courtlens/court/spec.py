"""Sport-agnostic court geometry.

Coordinate system (meters): x across the court width, y along its length,
z up. Origin at the near-left ground corner; the net runs at y = length/2.

A CourtSpec carries everything the pipeline needs:
- keypoints: named 3D reference points a user (or model) can localize in the
  image. Ground points (z=0) feed the homography; any mix feeds full-pose PnP.
- lines: 3D segments to reproject onto video for calibration validation and
  to draw the minimap.
- wall_planes: for padel — derived from court dimensions once camera pose is
  known, used later for wall-bounce reasoning.
"""

from dataclasses import dataclass, field

Point3 = tuple[float, float, float]


@dataclass(frozen=True)
class Keypoint:
    id: str
    label: str  # shown to the user during guided clicking
    xyz: Point3
    priority: int  # 1 = ask first (corners), higher = optional extras


@dataclass(frozen=True)
class WallPlane:
    id: str
    # Plane through `origin` with inward-facing `normal`; finite extent
    # described by the axis it spans and its height.
    origin: Point3
    normal: Point3
    height: float


@dataclass(frozen=True)
class CourtSpec:
    sport: str
    width: float
    length: float
    keypoints: dict[str, Keypoint]
    lines: list[tuple[Point3, Point3]]
    wall_planes: list[WallPlane] = field(default_factory=list)

    def ground_keys(self) -> list[str]:
        return [k for k, kp in self.keypoints.items() if kp.xyz[2] == 0.0]


def _padel() -> CourtSpec:
    W, L = 10.0, 20.0
    NET_Y = L / 2
    SL = 6.95  # service line distance from the net
    SY_NEAR, SY_FAR = NET_Y - SL, NET_Y + SL
    GLASS_H = 3.0
    NET_POST_H = 0.92

    kps = [
        # Ground corners (the minimum viable set)
        Keypoint("corner_nl", "Near-left court corner (floor, at the glass)", (0, 0, 0), 1),
        Keypoint("corner_nr", "Near-right court corner (floor, at the glass)", (W, 0, 0), 1),
        Keypoint("corner_fl", "Far-left court corner (floor, at the glass)", (0, L, 0), 1),
        Keypoint("corner_fr", "Far-right court corner (floor, at the glass)", (W, L, 0), 1),
        # Service lines — strong mid-court constraints
        Keypoint("service_nl", "Near service line, left end", (0, SY_NEAR, 0), 2),
        Keypoint("service_nr", "Near service line, right end", (W, SY_NEAR, 0), 2),
        Keypoint("service_fl", "Far service line, left end", (0, SY_FAR, 0), 2),
        Keypoint("service_fr", "Far service line, right end", (W, SY_FAR, 0), 2),
        Keypoint("t_near", "Near T (center line meets service line)", (W / 2, SY_NEAR, 0), 2),
        Keypoint("t_far", "Far T (center line meets service line)", (W / 2, SY_FAR, 0), 2),
        # Net line on the ground
        Keypoint("net_l", "Net line, left end (floor under net)", (0, NET_Y, 0), 3),
        Keypoint("net_r", "Net line, right end (floor under net)", (W, NET_Y, 0), 3),
        # Elevated points — non-coplanar, sharpen the PnP pose a lot
        Keypoint("post_top_l", "Top of left net post", (0, NET_Y, NET_POST_H), 3),
        Keypoint("post_top_r", "Top of right net post", (W, NET_Y, NET_POST_H), 3),
        Keypoint("glass_top_nl", "Top of back glass, near-left corner", (0, 0, GLASS_H), 4),
        Keypoint("glass_top_nr", "Top of back glass, near-right corner", (W, 0, GLASS_H), 4),
        Keypoint("glass_top_fl", "Top of back glass, far-left corner", (0, L, GLASS_H), 4),
        Keypoint("glass_top_fr", "Top of back glass, far-right corner", (W, L, GLASS_H), 4),
    ]

    lines: list[tuple[Point3, Point3]] = [
        # Court outline (floor)
        ((0, 0, 0), (W, 0, 0)),
        ((0, L, 0), (W, L, 0)),
        ((0, 0, 0), (0, L, 0)),
        ((W, 0, 0), (W, L, 0)),
        # Service lines
        ((0, SY_NEAR, 0), (W, SY_NEAR, 0)),
        ((0, SY_FAR, 0), (W, SY_FAR, 0)),
        # Center service line (between the two service lines, through the net)
        ((W / 2, SY_NEAR, 0), (W / 2, SY_FAR, 0)),
        # Net line + posts
        ((0, NET_Y, 0), (W, NET_Y, 0)),
        ((0, NET_Y, 0), (0, NET_Y, NET_POST_H)),
        ((W, NET_Y, 0), (W, NET_Y, NET_POST_H)),
        ((0, NET_Y, NET_POST_H), (W, NET_Y, NET_POST_H)),
        # Glass top edges (back walls + side walls at glass height)
        ((0, 0, GLASS_H), (W, 0, GLASS_H)),
        ((0, L, GLASS_H), (W, L, GLASS_H)),
        # Vertical corner edges
        ((0, 0, 0), (0, 0, GLASS_H)),
        ((W, 0, 0), (W, 0, GLASS_H)),
        ((0, L, 0), (0, L, GLASS_H)),
        ((W, L, 0), (W, L, GLASS_H)),
    ]

    walls = [
        WallPlane("back_near", (0, 0, 0), (0, 1, 0), GLASS_H),
        WallPlane("back_far", (0, L, 0), (0, -1, 0), GLASS_H),
        WallPlane("side_left", (0, 0, 0), (1, 0, 0), GLASS_H),
        WallPlane("side_right", (W, 0, 0), (-1, 0, 0), GLASS_H),
    ]

    return CourtSpec(
        sport="padel",
        width=W,
        length=L,
        keypoints={k.id: k for k in kps},
        lines=lines,
        wall_planes=walls,
    )


_SPECS = {"padel": _padel()}


def get_spec(sport: str) -> CourtSpec:
    try:
        return _SPECS[sport]
    except KeyError:
        raise ValueError(f"unknown sport: {sport!r} (have: {list(_SPECS)})")
