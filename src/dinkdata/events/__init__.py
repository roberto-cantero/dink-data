"""Event spotter and rally grammar decoder."""

DEFAULT_SPOTTER = "v1"
"""The trained version `dink run` uses unless `--spotter` names another."""

DECODER = "viterbi"
"""The rally decoder's name in a run's `rally_decoder.txt`. A run with another name there makes its
events again."""
