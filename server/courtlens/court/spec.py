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
    height: float  # total playable height (glass + mesh) — contact bound
    glass_height: float = 0.0  # solid-glass portion; above it is mesh
    # (real side walls also step 3m->2m glass near the corners; the flat
    # glass_height here is the mid-wall value — enough for classification,
    # revisit if rebound physics ever needs the stepped profile)


@dataclass(frozen=True)
class CourtSpec:
    sport: str
    width: float
    length: float
    keypoints: dict[str, Keypoint]
    lines: list[tuple[Point3, Point3]]
    wall_planes: list[WallPlane] = field(default_factory=list)
    net_height_post: float = 0.92
    net_height_center: float = 0.88
    # Minimum distance from the net (m) at which a serve is struck: the
    # service line in padel (underhand serve from the service box), the
    # baseline in tennis. Used to gate is_serve on the hit position.
    serve_min_from_net: float = 0.0
    # Receiving service box: a legal serve's first bounce lands between the
    # net and this line, within service_box_x across the width, diagonally
    # opposite the server. 0 / None = no box call for this sport.
    service_box_from_net: float = 0.0
    service_box_x: tuple[float, float] | None = None

    def ground_keys(self) -> list[str]:
        return [k for k, kp in self.keypoints.items() if kp.xyz[2] == 0.0]

    def net_height_at(self, x: float) -> float:
        """Sagged tape height at court-width position x (parabolic profile:
        post height at the sidelines, center height mid-court)."""
        t = 2.0 * x / self.width - 1.0  # -1 at left line, 0 center, +1 right
        t = max(-1.0, min(1.0, t))
        return self.net_height_center + (
            self.net_height_post - self.net_height_center
        ) * t * t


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

    # Playable wall extent: back = 3m glass + 1m mesh (4m total); sides =
    # stepped glass near the corners + mesh along the middle, playable to 4m.
    TOTAL_H = 4.0
    walls = [
        WallPlane("back_near", (0, 0, 0), (0, 1, 0), TOTAL_H, glass_height=GLASS_H),
        WallPlane("back_far", (0, L, 0), (0, -1, 0), TOTAL_H, glass_height=GLASS_H),
        WallPlane("side_left", (0, 0, 0), (1, 0, 0), TOTAL_H, glass_height=2.0),
        WallPlane("side_right", (W, 0, 0), (-1, 0, 0), TOTAL_H, glass_height=2.0),
    ]

    return CourtSpec(
        sport="padel",
        width=W,
        length=L,
        keypoints={k.id: k for k in kps},
        lines=lines,
        wall_planes=walls,
        net_height_post=0.92,
        net_height_center=0.88,
        serve_min_from_net=SL,
        service_box_from_net=SL,
        service_box_x=(0.0, W),
    )


def _tennis() -> CourtSpec:
    """Doubles court. x across width (0..10.97), y along length (0..23.77),
    net at y = 11.885. No walls — the ball is out past the lines."""
    W, L = 10.97, 23.77
    NET_Y = L / 2
    ALLEY = 1.372  # doubles alley width; singles sidelines sit inside
    SX_L, SX_R = ALLEY, W - ALLEY
    SL = 6.40  # service line distance from the net
    SY_NEAR, SY_FAR = NET_Y - SL, NET_Y + SL
    NET_POST_H = 1.07  # net height at the posts (0.914 at center)
    POST_X = 0.914  # posts stand 0.914 m OUTSIDE the doubles sidelines
    CX = W / 2

    kps = [
        # Doubles corners (baseline x doubles sideline)
        Keypoint("corner_nl", "Near-left doubles corner (baseline meets doubles sideline)", (0, 0, 0), 1),
        Keypoint("corner_nr", "Near-right doubles corner", (W, 0, 0), 1),
        Keypoint("corner_fl", "Far-left doubles corner", (0, L, 0), 1),
        Keypoint("corner_fr", "Far-right doubles corner", (W, L, 0), 1),
        # Singles sideline x baseline
        Keypoint("singles_nl", "Near baseline meets left singles sideline", (SX_L, 0, 0), 2),
        Keypoint("singles_nr", "Near baseline meets right singles sideline", (SX_R, 0, 0), 2),
        Keypoint("singles_fl", "Far baseline meets left singles sideline", (SX_L, L, 0), 2),
        Keypoint("singles_fr", "Far baseline meets right singles sideline", (SX_R, L, 0), 2),
        # Service line x singles sideline
        Keypoint("service_nl", "Near service line, left end (at singles sideline)", (SX_L, SY_NEAR, 0), 2),
        Keypoint("service_nr", "Near service line, right end", (SX_R, SY_NEAR, 0), 2),
        Keypoint("service_fl", "Far service line, left end", (SX_L, SY_FAR, 0), 2),
        Keypoint("service_fr", "Far service line, right end", (SX_R, SY_FAR, 0), 2),
        # Center service Ts
        Keypoint("t_near", "Near T (center service line meets service line)", (CX, SY_NEAR, 0), 2),
        Keypoint("t_far", "Far T (center service line meets service line)", (CX, SY_FAR, 0), 2),
        # Net posts (0.914 m outside the doubles lines; elevated tops sharpen pose)
        Keypoint("net_l", "Base of left net post (ground)", (-POST_X, NET_Y, 0), 3),
        Keypoint("net_r", "Base of right net post (ground)", (W + POST_X, NET_Y, 0), 3),
        Keypoint("post_top_l", "Top of left net post", (-POST_X, NET_Y, NET_POST_H), 3),
        Keypoint("post_top_r", "Top of right net post", (W + POST_X, NET_Y, NET_POST_H), 3),
    ]

    lines: list[tuple[Point3, Point3]] = [
        # Doubles outline
        ((0, 0, 0), (W, 0, 0)),
        ((0, L, 0), (W, L, 0)),
        ((0, 0, 0), (0, L, 0)),
        ((W, 0, 0), (W, L, 0)),
        # Singles sidelines
        ((SX_L, 0, 0), (SX_L, L, 0)),
        ((SX_R, 0, 0), (SX_R, L, 0)),
        # Service lines
        ((SX_L, SY_NEAR, 0), (SX_R, SY_NEAR, 0)),
        ((SX_L, SY_FAR, 0), (SX_R, SY_FAR, 0)),
        # Center service line
        ((CX, SY_NEAR, 0), (CX, SY_FAR, 0)),
        # Net line + posts + tape (posts outside the doubles lines)
        ((-POST_X, NET_Y, 0), (W + POST_X, NET_Y, 0)),
        ((-POST_X, NET_Y, 0), (-POST_X, NET_Y, NET_POST_H)),
        ((W + POST_X, NET_Y, 0), (W + POST_X, NET_Y, NET_POST_H)),
        ((-POST_X, NET_Y, NET_POST_H), (W + POST_X, NET_Y, NET_POST_H)),
    ]

    return CourtSpec(
        sport="tennis",
        width=W,
        length=L,
        keypoints={k.id: k for k in kps},
        lines=lines,
        wall_planes=[],  # no walls: past the lines is out
        net_height_post=NET_POST_H,
        net_height_center=0.914,
        serve_min_from_net=NET_Y,  # tennis serves are struck at the baseline
        service_box_from_net=SL,
        service_box_x=(SX_L, SX_R),  # singles sidelines bound the boxes
    )


_SPECS = {"padel": _padel(), "tennis": _tennis()}


def get_spec(sport: str) -> CourtSpec:
    try:
        return _SPECS[sport]
    except KeyError:
        raise ValueError(f"unknown sport: {sport!r} (have: {list(_SPECS)})")
