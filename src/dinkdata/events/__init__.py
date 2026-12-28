"""Event spotter and rally grammar decoder."""

RULES = "rules"
"""The name `--spotter` gives the rule spotter, `dinkdata.events.spot`."""
DEFAULT_SPOTTER = "v1"
"""The spotter `dink run` uses unless `--spotter` names another. This trained version found more
hits and bounces than the rules on the dev games (#283)."""
