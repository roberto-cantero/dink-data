"""Background images and the ball tracker."""

REAL_DETECTION_CONF = 0.5
"""A ball.parquet row is a real detection when it is `visible`, not `interpolated` and its `conf`
is at least this. Below it, many rows are a head, an arm or a paddle.

PROVISIONAL: not tuned yet, because no train ball labels exist (#155). Claude looked at random
detections from 3 train videos, one per camera setup. The ball was at about 115 of 120 at or
above 0.5, and most of the rest were heads. From 0.3 to 0.5 people were common. Tune it
on train ball labels, at the precision where people and paddles stop passing.
"""
