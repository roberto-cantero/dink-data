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
from dinkdata.contracts.stats import LandingMap, Stats
from dinkdata.report.stage import run_report
from dinkdata.stats.compute import compute_stats
from tests.stats.logs import bounce, game_log, hit, rally, unseen_bounce

ROOT = Path(__file__).parents[2]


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
    """p1 serves 3 times: deep in, medium in and out wide. p3 returns one deep and wins one."""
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
    assert p1["Serves in"] == "67% 2 of 3"
    assert p1["Serve depth"] == "1 deep, 1 medium, 0 short"
    assert (p1["Out errors"], p1["Net errors"], p1["Serve faults"]) == ("1", "0", "1")
    assert p1["Winners"] == "1"
    p3 = table(card(page, 3))
    assert p3["Returns in"] == "100% 1 of 1"
    assert p3["Return depth"] == "1 deep, 0 medium, 0 short"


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
    log = game_log([rally()])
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


def marks(court: ET.Element) -> dict[str, list[tuple[float, float]]]:
    """The map's marks by kind, at the position the SVG draws them."""
    out: dict[str, list[tuple[float, float]]] = {}
    for use in court.findall("use"):
        out.setdefault(use.attrib["class"], []).append(
            (float(use.attrib["x"]), float(use.attrib["y"]))
        )
    return out


def test_the_landing_map_draws_the_players_bounces_in_court_feet(tmp_path):
    """p1 serves in at (5, 3), and hits a third shot out at (31.5, 8), far past the sideline."""
    log = game_log(
        [rally(hit("p1", 1), bounce(5, 3), hit("p3", 2), bounce(5, 41), hit("p1", 3),
               bounce(31.5, 8), end="out", winner="B")]
    )  # fmt: skip
    page = tree(html_of(tmp_path, log))
    court = card(page, 1).find("svg[@class='court']")
    assert court is not None
    assert marks(court) == {"serve": [(5, 3)], "out_error": [(31.5, 8)]}
    left, top, width, height = map(float, court.attrib["viewBox"].split())
    assert left < 0 and top < 0 and top + height > 44
    assert left + width > 31.5
    floor = court.find("rect[@class='floor']")
    assert floor is not None and (floor.attrib["width"], floor.attrib["height"]) == ("20.0", "44.0")
    returner = card(page, 3).find("svg[@class='court']")
    assert returner is not None and marks(returner) == {"return": [(5, 41)]}


def test_a_player_with_no_bounces_has_no_map_and_a_reason(tmp_path):
    log = game_log([rally(hit("p1", 1), unseen_bounce(), end="double_bounce")])
    page = tree(html_of(tmp_path, log))
    for player, reason in ((1, "The camera couldn't see where the ball bounced."),
                           (2, "We saw no bounces to put on the map.")):  # fmt: skip
        assert card(page, player).find("svg[@class='court']") is None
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
    assert card(page, 1).find("svg[@class='court']") is None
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
