"""One A/B team choice per recording (docs/EVAL.md, "Team names").

p1 is the recording's first server, so a run that misses that serve can call gold's team A its
team B for the whole recording. Players find themselves by photo, so no output depends on which
team is called A. Each recording therefore takes one naming of the run's teams, as named or with
A and B swapped, and every row that compares p1 to p4 or a team directly reads the run through
it. The partner-identity and marker rows pair people per game instead and don't use it.

The choice reads the rallies matched by serve time within 3 s (`RallyGame.serve_pairs`). It sees
only which team serves, never who wins a rally, because the rally-winner gate reads rows that use
it.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from dinkdata.contracts.common import PlayerId, Team, team_of
from dinkdata.stats.compute import other_team

_OTHER_PLAYER: dict[PlayerId, PlayerId] = {"p1": "p3", "p2": "p4", "p3": "p1", "p4": "p2"}
"""A swap moves whole teams. It never swaps partners, so a run that also has the partners of a
swapped team the other way round still gets them wrong."""


@dataclass(frozen=True)
class TeamChoice:
    """A recording's team naming, from the serving teams of its matched rallies."""

    matched_rallies: int = 0
    agree_as_named: int = 0
    """The matched rallies where the run's serving team, as named, is gold's."""

    @property
    def agree_swapped(self) -> int:
        """The matched rallies where it is gold's once A and B are swapped: all the others."""
        return self.matched_rallies - self.agree_as_named

    @property
    def swapped(self) -> bool:
        """Whether swapping A and B agrees with gold on more serves. A tie stays as named."""
        return self.agree_swapped > self.agree_as_named

    def player(self, run: PlayerId) -> PlayerId:
        """The run's player under this choice."""
        return _OTHER_PLAYER[run] if self.swapped else run

    def team(self, run: Team) -> Team:
        """The run's team under this choice."""
        return other_team(run) if self.swapped else run


AS_NAMED = TeamChoice()
"""The run's own names: a recording with no matched rally, and labeller agreement."""


def choose_teams(servers: Iterable[tuple[PlayerId, PlayerId]]) -> TeamChoice:
    """The choice for one recording, from the (gold, run) server of every matched rally."""
    same = [team_of(gold) == team_of(run) for gold, run in servers]
    return TeamChoice(matched_rallies=len(same), agree_as_named=sum(same))
