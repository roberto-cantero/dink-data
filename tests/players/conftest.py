import pytest


@pytest.fixture
def bucket(tmp_path):
    """A made-up bucket with two silver games, each from its own camera."""
    from tests.events.silver import SilverBucket, four_player_game, video_id

    made = SilverBucket(tmp_path)
    for n in range(2):
        played = four_player_game(n)
        made.game(video_id(n), played, camera_id=f"c_{n:016x}")
        made.silver(played.silver_for(video_id(n)))
    return made
