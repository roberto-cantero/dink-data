"""Hand-written players.parquet rows for tests. No real footage."""

from dinkdata.contracts.players import KEYPOINTS, PlayerRow


def row(t: float, player: str | None, box: tuple[float, float, float, float], track: int = 1,
        conf: float = 0.9) -> PlayerRow:  # fmt: skip
    """A row whose keypoints are all missing, so the foot point is the box's bottom centre."""
    return PlayerRow(
        frame=round(t * 10),
        t=t,
        player_id=player,  # type: ignore[arg-type]
        track_id=track,
        team=None if player is None else ("A" if player in ("p1", "p2") else "B"),
        box=box,
        keypoints=[(0.0, 0.0, 0.0)] * KEYPOINTS,
        foot_court=(1.0, 1.0),
        estimated_foot=False,
        conf=conf,
        foot_conf=0.9,
    )
