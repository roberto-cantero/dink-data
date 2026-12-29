"""The report stage of `dink run`: events.json and stats.json in, one report.html out.

The page is written as well-formed XML, so the tests read it as a tree.
"""

import base64
import re
from datetime import date
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from dinkdata.contracts.common import Team, dump
from dinkdata.contracts.game_log import EventLog
from dinkdata.contracts.stats import DEPTH_STATS, RATIO_STATS, Depth, LandingMap, Stats
from dinkdata.report import build
from dinkdata.report.stage import run_report
from dinkdata.stats.compute import compute_stats
from tests.stats.logs import bounce, game_log, hit, rally, unseen_bounce

ROOT = Path(__file__).parents[2]
HELD_BACK = build.NOT_ACCURATE_YET


@pytest.fixture(autouse=True)
def nothing_held_back(monkeypatch):
    """The page as it will be once every stat is accurate enough to show. Most tests check that."""
    monkeypatch.setattr(build, "NOT_ACCURATE_YET", frozenset())


@pytest.fixture
def held_back(monkeypatch, nothing_held_back):
    """The page as players get it now."""
    monkeypatch.setattr(build, "NOT_ACCURATE_YET", HELD_BACK)


def quiet(_: str) -> None:
    pass


def html_of(
    folder: Path, log: EventLog, stats: Stats | None = None, recorded_on: date | None = None
) -> str:
    """The page the stage writes for a game log and its stats."""
    dump(log, folder / "events.json")
    dump(stats or compute_stats(log, "r1"), folder / "stats.json")
    page = folder / "report.html"
    run_report(
        folder / "events.json", folder / "stats.json", page, recorded_on=recorded_on, log=quiet
    )
    return page.read_text(encoding="utf-8")


def tree(html: str) -> ET.Element:
    return ET.fromstring(html.removeprefix("<!DOCTYPE html>"))


def text(element: ET.Element) -> str:
    return " ".join("".join(element.itertext()).split())


def games(page: ET.Element) -> list[ET.Element]:
    return page.findall(".//section[@class='game']")


def card(page: ET.Element, player: int, game: int = 1) -> ET.Element:
    """A player's card in a game."""
    return games(page)[game - 1].findall(".//article")[player - 1]


def table(card: ET.Element) -> dict[str, str]:
    """A card's stats, as the text a player reads next to each name."""
    return {text(tr.findall("th")[0]): text(tr.findall("td")[0]) for tr in card.findall(".//tr")}


def test_shipped_stats_show_their_values(tmp_path):
    """p1 serves 3 times: deep in, medium in and out wide."""
    log = game_log(
        [
            rally(hit("p1", 1), bounce(5, 3), hit("p3", 2), bounce(5, 41), hit("p1", 3),
                  bounce(22, 8), end="out", winner="B"),
            rally(hit("p1", 1), bounce(5, 8), end="double_bounce"),
            rally(hit("p1", 1), bounce(-2, 8), end="out", winner="B"),
        ]
    )  # fmt: skip
    page = tree(html_of(tmp_path, log))
    p1 = table(card(page, 1))
    assert p1["Serves in"] == "70%"
    assert p1["Serve depth"] == "50% deep, 50% medium, 0% short"
    assert (p1["Out errors"], p1["Net errors"]) == ("1", "0")


NOT_ACCURATE = "Not measured We can't measure this accurately enough yet."


def returns_and_an_out_error() -> EventLog:
    """p3 returns one deep. p1 serves it and hits the third shot out."""
    return game_log(
        [rally(hit("p1", 1), bounce(5, 3), hit("p3", 2), bounce(15, 41), hit("p1", 3),
               bounce(22, 8), end="out", winner="B")]
    )  # fmt: skip


def every_stat() -> EventLog:
    """Every stat ships in game 1, and none does in game 2, which has no events. In game 1, p1
    serves 3 in, hits one shot out and one winner. p3 returns one in and nets one."""
    serve = (hit("p1", 1), bounce(5, 3))
    return game_log(
        [
            rally(*serve, hit("p3", 2), bounce(15, 41), hit("p1", 3), bounce(22, 8), end="out",
                  winner="B"),
            rally(*serve, hit("p3", 2), end="net"),
            rally(*serve, end="double_bounce"),
        ],
        [rally()],
    )  # fmt: skip


def held_back_with(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    monkeypatch.setattr(build, "NOT_ACCURATE_YET", frozenset(names))


@pytest.mark.usefixtures("held_back")
def test_every_stat_is_held_back_for_all_4_players(tmp_path):
    """No stat has met the shipping rules on test yet (#316, #319)."""
    log = every_stat()
    stats = compute_stats(log, "r1")
    assert {s.stat for s in stats.stats if s.shipped} >= set(build.LABELS)
    page = tree(html_of(tmp_path, log, stats))
    for game in (1, 2):
        for player in (1, 2, 3, 4):
            mine = card(page, player, game)
            assert table(mine) == dict.fromkeys(build.LABELS.values(), NOT_ACCURATE)
            assert courts(mine) == {}
    assert SCORE_WORDS.search(text(page)) is None


def test_every_stat_shows_again_once_none_is_held_back(tmp_path):
    page = tree(html_of(tmp_path, every_stat()))
    p1, p3 = card(page, 1), card(page, 3)
    assert table(p1) == {
        "Serves in": "100%",
        "Serve depth": "100% deep, 0% medium, 0% short",
        "Returns in": "Not measured We saw no return we could judge.",
        "Return depth": "Not measured We saw no return we could judge.",
        "Winners": "1",
        "Net errors": "0",
        "Out errors": "1",
    }
    assert list(courts(p1)) == ["Serves", "Out errors"]
    # The return into the net counts as not in.
    assert (table(p3)["Returns in"], table(p3)["Net errors"]) == ("50%", "1")
    assert table(p3)["Return depth"] == "100% deep, 0% medium, 0% short"
    assert shading(courts(p3)["Returns"]) == {(10, 39, 10, 5): "share4"}


@pytest.mark.parametrize("name", sorted(HELD_BACK))
def test_a_stat_is_held_back_or_shown_on_its_own(tmp_path, monkeypatch, name):
    held_back_with(monkeypatch, name)
    page = tree(html_of(tmp_path, every_stat()))
    for player in (1, 2, 3, 4):
        shown = table(card(page, player))
        assert [label for label, cell in shown.items() if cell == NOT_ACCURATE and
                label != "Landing map"] == [build.LABELS[name]]  # fmt: skip


@pytest.mark.parametrize(
    ("name", "p1_courts", "p3_courts"),
    [
        ("serve_in_pct", ["Out errors"], ["Returns"]),
        ("serve_depth", ["Out errors"], ["Returns"]),
        ("return_in_pct", ["Serves", "Out errors"], []),
        ("return_depth", ["Serves", "Out errors"], []),
        ("out_errors", ["Serves"], ["Returns"]),
        ("net_errors", ["Serves", "Out errors"], ["Returns"]),
        ("winners", ["Serves", "Out errors"], ["Returns"]),
    ],
)
def test_a_court_waits_for_every_stat_of_its_shots(
    tmp_path, monkeypatch, name, p1_courts, p3_courts
):
    """The serve and return courts shade the shots that landed in and the ones that landed out."""
    held_back_with(monkeypatch, name)
    page = tree(html_of(tmp_path, every_stat()))
    assert list(courts(card(page, 1))) == p1_courts
    assert list(courts(card(page, 3))) == p3_courts
    if not p3_courts:
        assert table(card(page, 3))["Landing map"] == NOT_ACCURATE


def test_the_rounding_note_shows_only_with_a_percentage(tmp_path, monkeypatch):
    note = "Percentages are rounded to the nearest 10%."
    assert note in text(tree(html_of(tmp_path, every_stat())))
    held_back_with(monkeypatch, *(HELD_BACK - {"net_errors"}))  # a count, with no percentage
    assert note not in text(tree(html_of(tmp_path, every_stat())))


SCORE_WORDS = re.compile(
    r"\b(scores?|scored|scoring|points?|won|wins?|lost|beat|rall(y|ies) won|side.?outs?|"
    r"deviations?|server [12]|target|team [ab])\b|\b\d+\s*[-–:]\s*\d+\b",
    re.IGNORECASE,
)


def test_the_score_words_catch_a_score():
    for leak in ("Final score 11", "11-7", "Games won 2", "9 points", "4-3-2", "Rallies won"):
        assert SCORE_WORDS.search(leak), leak
    assert not SCORE_WORDS.search("Winners 3")


def stats_reasons() -> set[str]:
    """Every reason in the table in docs/STATS.md."""
    doc = (ROOT / "docs" / "STATS.md").read_text(encoding="utf-8")
    rows = doc.split("| Reason | Meaning |")[1].split("\n\n")[0]
    cells = [line.split("|")[1] for line in rows.splitlines() if line.startswith("| `")]
    return {name for cell in cells for name in re.findall(r"`(\w+)`", cell)}


def test_every_reason_in_the_stats_doc_has_its_own_plain_words(tmp_path):
    log = game_log([rally(winner=None)])  # no rally for the guard to hide a count for
    stats = compute_stats(log, "r1")
    reasons = stats_reasons()
    assert {"no_rallies", "no_returns_in", "low_conf"} <= reasons
    reasons.add("near_court_not_visible")  # named in the doc's rules, not in its table
    shown = {}
    for reason in [*reasons, "a_new_reason"]:
        changed = stats.model_copy(
            update={"stats": [s.model_copy(update={"shipped": False, "reason": reason,
                                                   "value": None}) for s in stats.stats]}
        )  # fmt: skip
        cell = table(card(tree(html_of(tmp_path, log, changed)), 1))["Winners"]
        assert cell.startswith("Not measured ") and "_" not in cell
        assert SCORE_WORDS.search(cell) is None
        shown[reason] = cell
    assert len(set(shown.values())) == len(reasons) + 1


def test_a_stat_that_didnt_ship_shows_its_reason_and_never_its_value(tmp_path):
    """An unknown hitter's winners leave p1 with a count of 1 that doesn't ship."""
    winner = rally(hit("p1", 1), bounce(5, 8), end="double_bounce")
    unknown = rally(hit("p3", 1), bounce(15, 40), hit(None, 2), end="double_bounce", server="p3",
                    receiver="p1")  # fmt: skip
    log = game_log([winner, unknown, unknown])
    stats = compute_stats(log, "r1")
    (held,) = [s for s in stats.stats if s.subject == "p1" and s.stat == "winners"]
    assert (held.shipped, held.value) == (False, 1)
    shown = table(card(tree(html_of(tmp_path, log, stats)), 1))["Winners"]
    assert shown == "Not measured We couldn't tell which player hit the ball."


def courts(card: ET.Element) -> dict[str, ET.Element]:
    """The map's courts by the name under each."""
    return {text(f.findall("figcaption")[0]): f.findall("svg")[0] for f in card.iter("figure")}


def shading(court: ET.Element) -> dict[tuple[float, ...], str]:
    """Each shaded zone's x, y, width and height in court feet, and how strong its colour is."""
    return {
        tuple(float(r.attrib[k]) for k in ("x", "y", "width", "height")): r.attrib["class"]
        for r in court.findall("rect")
        if r.attrib["class"].startswith("share")
    }


def test_the_landing_map_shades_zones_by_their_share_of_serves(tmp_path):
    """Of p1's 8 serves 5 land deep left, 2 medium left and 1 wide."""
    deep = rally(hit("p1", 1), bounce(5, 3))
    log = game_log(
        [rally(hit("p1", 1), bounce(5, 3), hit("p3", 2), bounce(15, 41)), *[deep] * 4,
         *[rally(hit("p1", 1), bounce(4, 8))] * 2,
         rally(hit("p1", 1), bounce(-9, 8), end="out", winner="B")]
    )  # fmt: skip
    page = tree(html_of(tmp_path, log))
    mine = courts(card(page, 1))
    assert list(mine) == ["Serves"]
    assert shading(mine["Serves"]) == {
        (0, 0, 10, 5): "share4",
        (0, 5, 10, 5): "share2",
        (-3, 5, 3, 5): "share2",
    }


@pytest.mark.parametrize(
    ("spot", "zone"),
    [
        ((0, 0), (0, 0, 10, 5)),  # the lines are in
        ((20, 44), (10, 39, 10, 5)),
        ((5, 5), (0, 0, 10, 5)),  # 5 ft from the baseline is deep
        ((5, 39), (0, 39, 10, 5)),
        ((5, 10), (0, 5, 10, 5)),
        ((5, 14.9), (0, 10, 10, 5)),
        ((5, 15), (0, 15, 10, 7)),  # the kitchen line is kitchen
        ((15, 29), (10, 22, 10, 7)),
        ((15, 29.1), (10, 29, 10, 5)),
        ((25, 50), (20, 44, 3, 3)),  # out past the corner
        ((5, -8), (0, -3, 10, 3)),
    ],
)
def test_a_bounce_shades_the_zone_it_landed_in(tmp_path, spot, zone):
    page = tree(html_of(tmp_path, game_log([rally(hit("p1", 1), bounce(*spot))])))
    assert list(shading(courts(card(page, 1))["Serves"])) == [zone]


def test_the_landing_map_marks_each_out_error_in_court_feet(tmp_path):
    """The page already counts out errors, so these can be marks. p1's third shot goes out at
    (31.5, 8), far past the sideline."""
    log = game_log(
        [rally(hit("p1", 1), bounce(5, 3), hit("p3", 2), bounce(5, 41), hit("p1", 3),
               bounce(31.5, 8), end="out", winner="B")]
    )  # fmt: skip
    court = courts(card(tree(html_of(tmp_path, log)), 1))["Out errors"]
    assert [(float(u.attrib["x"]), float(u.attrib["y"])) for u in court.findall("use")] == [
        (31.5, 8)
    ]
    assert shading(court) == {}
    left, top, width, height = map(float, court.attrib["viewBox"].split())
    assert left < 0 and top < 0 and top + height > 44
    assert left + width > 31.5
    floor = court.find("rect[@class='floor']")
    assert floor is not None and (floor.attrib["width"], floor.attrib["height"]) == ("20.0", "44.0")


def without_out_errors(stats: Stats, player: str) -> Stats:
    """`player`'s out errors didn't ship, because nobody knows who hit some balls out."""
    changed = stats.model_copy(deep=True)
    for s in changed.stats:
        if s.stat == "out_errors" and s.subject == player:
            s.shipped, s.reason = False, "low_attribution_conf"
    return changed


@pytest.mark.parametrize("unknown", ["p1", "p3"])  # p1's own count, or held back because of p3's
def test_out_errors_arent_marked_when_their_count_isnt_shown(tmp_path, unknown):
    log = game_log(
        [rally(hit("p1", 1), bounce(5, 3), hit("p3", 2), bounce(5, 41), hit("p1", 3),
               bounce(22, 8), end="out", winner="B")]
    )  # fmt: skip
    stats = compute_stats(log, "r1")
    assert list(courts(card(tree(html_of(tmp_path, log, stats)), 1))) == ["Serves", "Out errors"]
    p1 = card(tree(html_of(tmp_path, log, without_out_errors(stats, unknown))), 1)
    assert table(p1)["Out errors"].startswith("Not measured")
    assert list(courts(p1)) == ["Serves"]


def test_a_map_of_only_hidden_out_errors_gives_their_reason(tmp_path):
    """The camera saw p1's bounce, so "no bounces" would be wrong."""
    log = game_log([rally(hit("p2", 1), bounce(5, 3), hit("p3", 2), bounce(5, 41), hit("p1", 3),
                          bounce(22, 8), end="out", winner="B", server="p2")])  # fmt: skip
    stats = without_out_errors(compute_stats(log, "r1"), "p1")
    p1 = card(tree(html_of(tmp_path, log, stats)), 1)
    assert courts(p1) == {}
    assert table(p1)["Landing map"] == "Not measured We couldn't tell which player hit the ball."


def test_a_player_with_no_bounces_has_no_map_and_a_reason(tmp_path):
    log = game_log([rally(hit("p1", 1), unseen_bounce(), end="double_bounce")])
    page = tree(html_of(tmp_path, log))
    for player, reason in ((1, "The camera couldn't see where the ball bounced."),
                           (2, "We saw no bounces to put on the map.")):  # fmt: skip
        assert courts(card(page, player)) == {}
        assert table(card(page, player))["Landing map"] == f"Not measured {reason}"


def test_a_shipped_map_with_no_points_reads_as_not_measured(tmp_path):
    """The contract allows one, though `compute_stats` never makes it."""
    log = game_log([rally()])
    stats = compute_stats(log, "r1")
    nothing = LandingMap.model_validate({"serve": [], "return": [], "out_error": []})
    for s in stats.stats:
        if s.stat == "landing_map":
            s.value, s.shipped, s.reason = nothing, True, None
    shown = table(card(tree(html_of(tmp_path, log, stats)), 1))["Landing map"]
    assert shown == "Not measured We saw no bounces to put on the map."


def test_a_map_that_didnt_ship_isnt_drawn(tmp_path):
    """One serve was seen and two weren't, so the map has a point and too little confidence."""
    unseen = rally(hit("p1", 1), unseen_bounce())
    log = game_log([rally(hit("p1", 1), bounce(5, 8)), unseen, unseen])
    page = tree(html_of(tmp_path, log))
    assert courts(card(page, 1)) == {}
    assert table(card(page, 1))["Landing map"].startswith("Not measured")


def rich_games(winner: Team) -> list[list[dict]]:
    """Two games. `winner` takes every rally that ended unreturned, which no stat reads."""
    served = rally(hit("p1", 1), bounce(5, 3), hit("p3", 2), bounce(5, 41), hit("p1", 3),
                   bounce(5, 8), end="unreturned", winner=winner)  # fmt: skip
    wide = rally(hit("p1", 1), bounce(5, 3), hit("p3", 2), bounce(-2, 41), end="out", winner="A")
    return [[served] * 5 + [wide], [wide, served]]


def test_the_page_has_no_score_or_anything_derived_from_it(tmp_path):
    """The words aren't there, and changing who won rallies changes nothing on the page."""
    ours = html_of(tmp_path, game_log(*rich_games("A")))
    theirs = html_of(tmp_path, game_log(*rich_games("B")))
    assert ours == theirs
    empty = html_of(tmp_path, game_log([rally(), rally()], []))
    for html in (ours, empty):
        assert SCORE_WORDS.search(text(tree(html))) is None
        labels = [v for e in tree(html).iter() for k, v in e.attrib.items()
                  if k in ("alt", "aria-label", "title")]  # fmt: skip
        assert SCORE_WORDS.search(" ".join(labels)) is None


def no_hits(winner: Team) -> dict:
    return rally(winner=winner)


def nobody_known(winner: Team) -> dict:
    """The last shot beat the other team, and the camera couldn't tell who hit it."""
    return rally(hit("p1", 1), bounce(5, 3), hit(None, 2), end="double_bounce", winner=winner)


def net_by_nobody_known(winner: Team) -> dict:
    return rally(hit("p1", 1), bounce(5, 3), hit(None, 2), end="net", winner=winner)


@pytest.mark.parametrize("point", [no_hits, nobody_known, net_by_nobody_known])
def test_a_game_one_team_won_outright_doesnt_show_which_team(tmp_path, point):
    """The stats leave these rallies out for one team only (K10), and the page must not."""
    ours = html_of(tmp_path, game_log([point("A")] * 5))
    assert ours == html_of(tmp_path, game_log([point("B")] * 5))
    cards = [table(card(tree(ours), n)) for n in (1, 2, 3, 4)]
    for name in ("Winners", "Net errors", "Out errors"):
        assert len({c[name] for c in cards}) == 1, name


@pytest.mark.parametrize("winner", ["A", "B"])
@pytest.mark.parametrize("reason", ["end_unknown", "close_call_review"])
def test_an_outnumbered_unknown_hitter_doesnt_show_who_won(tmp_path, reason, winner):
    """Few enough rallies are left out to ship counts, but the game's confidence is low. One
    unknown hitter stops one team's errors shipping, and another reason is more common."""
    if reason == "end_unknown":
        other = rally(hit("p1", 1), bounce(5, 3), winner=None)
        unknown = net_by_nobody_known(winner)
        count, label = "net_errors", "Net errors"
    else:
        loser = "p3" if winner == "A" else "p1"
        wide = bounce(20.05, 40, close_call=True)
        other = rally(hit("p2", 1), hit(loser, 2), wide, end="out", winner=winner)
        unknown = rally(hit("p1", 1), hit(None, 2), end="out", winner=winner)
        count, label = "out_errors", "Out errors"
    known = rally(hit("p1", 1), bounce(5, 3), hit("p3", 2), end="unreturned")
    log = game_log([r | {"conf": 0.58} for r in [*[other] * 2, unknown, *[known] * 17]])
    stats = compute_stats(log, "r1")
    counts = [s for s in stats.stats if s.stat == count]
    assert {s.reason for s in counts} == {None, reason}
    page = tree(html_of(tmp_path, log, stats))
    cells = {table(card(page, n))[label] for n in (1, 2, 3, 4)}
    assert len(cells) == 1 and cells.pop().startswith("Not measured")


def outnumbered_by_close_calls(winner: Team) -> list[dict]:
    """Each player hits 3 clear out errors and winners, then 2 close ones nobody has checked. One
    more rally of each kind goes to `winner` on a shot nobody can name, so the other team's out
    errors and `winner`'s winners have one more item left out, and `close_call_review` is still
    the most common reason."""
    partners = {"p1": ("p1", "p3"), "p2": ("p2", "p3"), "p3": ("p3", "p1"), "p4": ("p4", "p1")}
    rallies = []
    for player, (server, receiver) in partners.items():
        own: Team = "A" if player in ("p1", "p2") else "B"
        other: Team = "B" if own == "A" else "A"
        serve_y, return_y = (3, 41) if own == "A" else (41, 3)
        start = (hit(server, 1), bounce(5, serve_y), hit(receiver, 2), bounce(5, return_y))
        shot = hit(player, 3)
        for close in (False, False, False, True, True):
            out = bounce(-0.1, return_y, close_call=close)
            inside = bounce(5, return_y, close_call=close)
            rallies.append(
                rally(*start, shot, out, end="out", winner=other, server=server, receiver=receiver)
            )
            rallies.append(
                rally(
                    *start,
                    shot,
                    inside,
                    end="double_bounce",
                    winner=own,
                    server=server,
                    receiver=receiver,
                )  # fmt: skip
            )
    unknown = (hit("p1", 1), bounce(5, 3), hit(None, 2))
    rallies.append(rally(*unknown, bounce(-2, 41), end="out", winner=winner))
    rallies.append(rally(*unknown, end="double_bounce", winner=winner))
    return rallies


def test_an_unknown_hitter_hides_a_count_even_when_another_reason_is_more_common(tmp_path):
    """A stat names only its most common reason, so the page can't go by it (K11)."""
    ours = tree(html_of(tmp_path, game_log(outnumbered_by_close_calls("A"))))
    theirs = tree(html_of(tmp_path, game_log(outnumbered_by_close_calls("B"))))
    for name in ("Winners", "Net errors", "Out errors"):
        shown = [table(card(page, n))[name] for page in (ours, theirs) for n in (1, 2, 3, 4)]
        assert len(set(shown)) == 1, (name, shown)


def with_more_shots(stats: Stats, players: tuple[str, str]) -> Stats:
    """Every serve and return by `players` happens 4 times, so their shares stay the same."""
    more = stats.model_copy(deep=True)
    for s in more.stats:
        if s.subject not in players:
            continue
        if s.num is not None and s.den is not None:
            s.num, s.den = s.num * 4, s.den * 4
        if isinstance(s.value, Depth):
            s.value = Depth(
                deep=s.value.deep * 4, medium=s.value.medium * 4, short=s.value.short * 4
            )
        if isinstance(s.value, LandingMap):
            s.value.serve *= 4
            s.value.return_ *= 4
        if s.stat == "serve_faults":
            assert isinstance(s.value, int) and s.value > 0
            s.value *= 4
    return more


def test_the_page_doesnt_show_how_many_serves_and_returns_a_player_hit(tmp_path):
    """Partners' serve counts add up to about the rallies their team served. Only the serving
    team scores, so a low total can show which team lost."""
    ours = rally(hit("p1", 1), bounce(5, 3), hit("p3", 2), bounce(5, 41))
    theirs = rally(hit("p3", 1), bounce(15, 41), hit("p1", 2), bounce(5, 3),
                   server="p3", receiver="p1")  # fmt: skip
    faults = [rally(hit(p, 1), bounce(-2, 8), end="out", server=p, receiver=r, winner=None)
              for p, r in (("p1", "p3"), ("p2", "p4"), ("p3", "p1"), ("p4", "p2"))]  # fmt: skip
    log = game_log([ours, theirs, *faults])
    stats = compute_stats(log, "r1")
    page = html_of(tmp_path, log, with_more_shots(stats, ("p1", "p2")))
    assert page == html_of(tmp_path, log, with_more_shots(stats, ("p3", "p4")))
    for player in (1, 3):
        shown = table(card(tree(page), player))
        assert (shown["Serves in"], shown["Returns in"]) == ("50%", "100%")
        assert shown["Serve depth"] == "100% deep, 0% medium, 0% short"


def test_different_totals_with_about_the_same_shares_look_the_same(tmp_path):
    """Whole percentages would show 87% with 54%, 31% and 15%, which only 13 of 15 gives for up to
    20 serves. Rounded to the nearest 10%, it looks the same as 6 of 7 (K12)."""
    log = game_log([rally(hit("p1", 1), bounce(5, 3), hit("p3", 2), bounce(5, 41))])
    stats = compute_stats(log, "r1")

    def page(num: int, den: int, depth: Depth) -> str:
        changed = stats.model_copy(deep=True)
        for s in changed.stats:
            if s.shipped and s.stat in RATIO_STATS:
                s.num, s.den, s.value = num, den, num / den
            if s.shipped and s.stat in DEPTH_STATS:
                s.value = depth
        return html_of(tmp_path, log, changed)

    many = page(13, 15, Depth(deep=7, medium=4, short=2))
    assert many == page(6, 7, Depth(deep=3, medium=2, short=1))
    p1, p3 = (table(card(tree(many), n)) for n in (1, 3))
    assert p1["Serves in"] == p3["Returns in"] == "90%"
    assert p1["Serve depth"] == p3["Return depth"] == "50% deep, 30% medium, 20% short"
    assert "Percentages are rounded to the nearest 10%." in text(tree(many))


def test_a_shipped_depth_with_no_shots_reads_as_not_measured(tmp_path):
    """The contract allows one, though `compute_stats` never makes it."""
    log = game_log([rally()])
    stats = compute_stats(log, "r1")
    for s in stats.stats:
        if s.stat in DEPTH_STATS:
            s.value, s.shipped, s.reason = Depth(deep=0, medium=0, short=0), True, None
    shown = table(card(tree(html_of(tmp_path, log, stats)), 1))
    assert shown["Serve depth"] == "Not measured None of the serves we saw landed in."
    assert shown["Return depth"] == "Not measured None of the returns we saw landed in."


def test_a_count_held_back_in_one_game_still_shows_in_another(tmp_path):
    won = rally(hit("p1", 1), bounce(5, 8), end="double_bounce")
    page = tree(html_of(tmp_path, game_log([no_hits("A")], [won])))
    assert table(card(page, 3, game=1))["Winners"].startswith("Not measured")
    assert table(card(page, 1, game=2))["Winners"] == "1"


def test_a_game_with_no_events_doesnt_show_who_won(tmp_path):
    """Every run is like this until the events stage exists (K10)."""
    ours = html_of(tmp_path, game_log([rally(winner="A")] * 3))
    theirs = html_of(tmp_path, game_log([rally(winner="B")] * 3))
    assert ours == theirs
    for player in (1, 2, 3, 4):
        shown = table(card(tree(ours), player))
        assert all(cell.startswith("Not measured") for cell in shown.values()), shown


def test_each_game_has_its_number_length_and_four_players(tmp_path):
    """Game 1 is 13 rallies of 10 seconds, and game 2 is one."""
    page = tree(
        html_of(tmp_path, game_log([rally()] * 13, [rally()]), recorded_on=date(2026, 5, 4))
    )
    assert [text(g.findall("h2")[0]) for g in games(page)] == ["Game 1", "Game 2"]
    assert [text(g.findall("p")[0]) for g in games(page)] == ["2 min", "1 min"]
    for game in games(page):
        names = [text(h) for h in game.findall(".//h3")]
        assert names == ["Player 1", "Player 2", "Player 3", "Player 4"]
    assert "4 May 2026" in text(page)


def test_an_unknown_date_is_left_off(tmp_path):
    body = tree(html_of(tmp_path, game_log([rally()]))).find("body/main")
    assert body is not None and [text(p) for p in body.findall("p")] == []


def test_a_recording_with_no_games_says_so(tmp_path):
    assert "We found no games in this recording." in text(tree(html_of(tmp_path, game_log())))


def test_the_page_holds_the_photos_itself(tmp_path):
    """The page opens from a message or a download, so it can't link to files beside it."""
    log = game_log([rally()])
    log.players[1].crop = "crops/p2.jpg"
    (tmp_path / "crops").mkdir()
    (tmp_path / "crops" / "p2.jpg").write_bytes(b"a photo")
    page = tree(html_of(tmp_path, log))
    (photo,) = page.findall(".//img")
    assert photo is card(page, 2).find(".//img")
    kind, data = photo.attrib["src"].split(",")
    assert kind == "data:image/jpeg;base64" and base64.b64decode(data) == b"a photo"


def test_the_page_loads_nothing_from_elsewhere(tmp_path):
    page = tree(html_of(tmp_path, game_log(*rich_games("A"))))
    links = [v for e in page.iter() for k, v in e.attrib.items() if k in ("src", "href")]
    assert links and all(link.startswith("#") for link in links)
    assert page.findall(".//script") == [] and page.findall(".//link") == []


def test_a_label_with_markup_is_shown_as_text(tmp_path):
    log = game_log([rally()])
    log.players[0].label = "<b>P1</b> & co"
    assert text(card(tree(html_of(tmp_path, log)), 1).findall(".//h3")[0]) == "<b>P1</b> & co"


def test_stats_that_dont_match_the_game_log_fail_the_stage(tmp_path):
    """After the events stage finds a second game, an old stats.json has no stats for it."""
    old = compute_stats(game_log([rally()]), "r1")
    with pytest.raises(ValueError, match="g2.*Run stats again"):
        html_of(tmp_path, game_log([rally()], [rally()]), old)
    with pytest.raises(ValueError, match="no such game"):
        html_of(tmp_path, game_log(), old)
    assert not (tmp_path / "report.html").exists()


def test_the_stats_file_is_validated(tmp_path):
    log = game_log([rally()])
    html_of(tmp_path, log)
    (tmp_path / "stats.json").write_text("{}")
    with pytest.raises(ValueError, match="stats"):
        run_report(tmp_path / "events.json", tmp_path / "stats.json", tmp_path / "report.html",
                   recorded_on=None, log=quiet)  # fmt: skip
