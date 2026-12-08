"""Gold games whose full-event labels aren't finished (docs/EVAL.md, "Unfinished gold").

The studio can save event gold before every rally is labelled. A rally nobody has labelled looks
like a rally with no events, so scoring against it gives wrong numbers.
"""

from dinkdata.contracts.events import Hit
from dinkdata.contracts.game_log import EventLog, Rally


def unfinished_games(gold: EventLog) -> list[str]:
    """The ids of the games in `gold` whose event gold is unfinished, in file order.

    This only reports them, and each scorer decides what to do. The event, attribution, bounce,
    stat and coverage rows and the baseline leave these games out. The rally rows use the game's
    rally gold instead.
    """
    return [g.id for g in gold.games if not g.rallies or not all(map(_finished, g.rallies))]


def _finished(rally: Rally) -> bool:
    """Reviewed, with an end reason and at least one hit. The studio's review doesn't require a
    hit, but every rally starts with a serve."""
    has_hit = any(isinstance(e, Hit) for e in rally.events)
    return rally.reviewed and rally.end_reason is not None and has_hit
