"""Background images and the ball tracker."""

DEFAULT_TRACKER = "v7"
"""The version of the ball tracker `dink run` uses unless `--ball-tracker` names another."""

REAL_DETECTION_CONF = 0.5
"""A ball.parquet row is a real detection when it is `visible`, not `interpolated` and its `conf`
is at least this.

0.5 is a starting value from the rule-based tracker that the trained one replaced (#155). It isn't
set for the trained tracker yet, whose `conf` means something else. #222 will set it to the lowest
`conf` from which at least 95% of such rows are right on dev.
"""
