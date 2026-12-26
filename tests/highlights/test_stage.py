"""The highlights stage of `dink run` (DESIGN 5, stage 12)."""

from dinkdata.contracts.common import dump
from dinkdata.highlights.stage import run_highlights
from dinkdata.players.stage import EVENTS_FILE
from tests.stats.logs import bounce, game_log, hit, rally


def test_dink_run_leaves_winners_and_aces_off(tmp_path):
    """They stay off until #270, even when the game log holds a winner and an ace."""
    ace = rally(hit("p1", 1), bounce(5, 8), end="double_bounce")
    winner = rally(
        hit("p1", 1),
        bounce(5, 8),
        hit("p3", 2),
        bounce(10, 40),
        hit("p2", 3),
        bounce(4, 6),
        end="double_bounce",
    )
    dump(game_log([ace, winner]), tmp_path / EVENTS_FILE)

    highlights = run_highlights(tmp_path, bucket_prefix="runs/r/v", video=None, card_date=None)

    reasons = {reason for r in highlights.reels for c in r.clips for reason in c.reasons}
    assert reasons == {"long_rally", "serve_won", "final_rally"}
