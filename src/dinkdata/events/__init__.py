"""Event spotter and rally grammar decoder."""

DEFAULT_SPOTTER = "v1"
"""The trained version `dink run` uses unless `--spotter` names another."""

DEFAULT_DECODER = "viterbi"
"""The rally decoder `dink run` uses unless `--decoder` names the other, `greedy`. It won on dev by
the rule of #321 (#325)."""
