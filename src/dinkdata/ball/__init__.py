"""Background images and the ball tracker."""

DEFAULT_TRACKER = "v7"
"""The version of the ball tracker `dink run` uses unless `--ball-tracker` names another."""

REAL_DETECTION_CONF = 0.47
"""A ball.parquet row is a real detection when it is `visible`, not `interpolated` and its `conf`
is at least this.

It is the lowest `conf`, to two places, from which at least 95% of such rows are within 10 px of the
ball on the 38 dev clips (#222). For v7 that is 1,548 of 1,628 rows, with a 95% interval from 91% to
98% over the videos. Each camera setup alone isn't at 95%: high cameras have 97%, low ones 92% and
diagonal ones 91%. v9 gives 0.48 and v3 0.71, so a new version needs a new value.
"""
