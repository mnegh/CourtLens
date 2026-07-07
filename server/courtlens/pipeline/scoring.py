"""Padel scoring state machine (pure logic, no I/O).

Event-sourced: the input is an ordered list of rally winners ("near"/"far",
None = unscored practice rally). The full score timeline is derived, so
editing any rally winner recomputes everything downstream for free.

Rules: games 0/15/30/40 with either advantage (deuce) or golden point;
tie-break at 6-6 (first to 7, 2 clear); sets best-of-3 by default.
"""

from dataclasses import dataclass, field

POINT_NAMES = {0: "0", 1: "15", 2: "30", 3: "40"}
SIDES = ("near", "far")


@dataclass
class ScoreState:
    points: dict = field(default_factory=lambda: {"near": 0, "far": 0})
    games: dict = field(default_factory=lambda: {"near": 0, "far": 0})
    sets: dict = field(default_factory=lambda: {"near": [], "far": []})  # per-set game counts
    in_tiebreak: bool = False
    winner: str | None = None  # match winner once decided

    def display(self) -> dict:
        """Human-readable snapshot (what the scoreboard shows)."""
        if self.in_tiebreak:
            pts = {s: str(self.points[s]) for s in SIDES}
        else:
            pts = {}
            for s in SIDES:
                o = "far" if s == "near" else "near"
                if self.points[s] >= 3 and self.points[o] >= 3:
                    if self.points[s] == self.points[o]:
                        pts[s] = "40"
                    elif self.points[s] > self.points[o]:
                        pts[s] = "Ad"
                    else:
                        pts[s] = "40"
                else:
                    pts[s] = POINT_NAMES.get(min(self.points[s], 3), "40")
        return {
            "points": pts,
            "games": dict(self.games),
            "sets": {s: list(self.sets[s]) for s in SIDES},
            "tiebreak": self.in_tiebreak,
            "winner": self.winner,
        }


def _win_game(st: ScoreState, side: str, best_of: int) -> None:
    other = "far" if side == "near" else "near"
    st.games[side] += 1
    st.points = {"near": 0, "far": 0}
    st.in_tiebreak = False
    g, og = st.games[side], st.games[other]
    set_won = (g >= 6 and g - og >= 2) or g == 7  # 7 covers tie-break sets
    if set_won:
        st.sets[side].append(g)
        st.sets[other].append(og)
        st.games = {"near": 0, "far": 0}
        sets_needed = best_of // 2 + 1
        if len([1 for i, _ in enumerate(st.sets[side])
                if st.sets[side][i] > st.sets[other][i]]) >= sets_needed:
            st.winner = side
    elif st.games["near"] == 6 and st.games["far"] == 6:
        st.in_tiebreak = True


def apply_rally(
    st: ScoreState, side: str, golden_point: bool = True, best_of: int = 3
) -> ScoreState:
    """Apply one rally win. Mutates and returns st."""
    if st.winner:
        return st
    other = "far" if side == "near" else "near"
    st.points[side] += 1
    p, po = st.points[side], st.points[other]

    if st.in_tiebreak:
        if p >= 7 and p - po >= 2:
            _win_game(st, side, best_of)
        return st

    if golden_point:
        if p >= 4:
            _win_game(st, side, best_of)
    else:
        if p >= 4 and p - po >= 2:
            _win_game(st, side, best_of)
    return st


def score_timeline(
    winners: list, golden_point: bool = True, best_of: int = 3
) -> list[dict]:
    """Score snapshot AFTER each rally (None winners repeat the previous state)."""
    st = ScoreState()
    out = []
    for w in winners:
        if w in SIDES:
            apply_rally(st, w, golden_point, best_of)
        out.append(st.display())
    return out
