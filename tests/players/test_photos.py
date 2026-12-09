"""The title card's photo: each player's clearest sighting (DESIGN 3.3, 6.6 step 5)."""

import pytest

from dinkdata.contracts.players import players_table
from dinkdata.players.photos import best_photos
from tests.highlights.test_markers import row


def test_the_best_sighting_is_the_most_confident_tallest_box_away_from_the_frame_edges():
    table = players_table(
        [
            row(0.1, "p1", (10, 10, 30, 50), conf=0.9),
            row(0.2, "p1", (10, 10, 30, 90), conf=0.9),
            row(0.3, "p1", (0, 10, 30, 190), conf=0.99),
            row(0.4, "p3", (50, 10, 70, 40), track=3),
            row(0.4, None, (80, 10, 99, 100), track=4),
        ]
    )
    best = best_photos(table, frame_size=(200, 200))
    assert set(best) == {"p1", "p3"}
    assert best["p1"].frame == 2
    assert best["p1"].box == pytest.approx((10, 10, 30, 90))
