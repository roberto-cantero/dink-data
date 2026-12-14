"""Background images and the ball tracker."""

REAL_DETECTION_CONF = 0.6
"""A ball.parquet row is a real detection when it is `visible`, not `interpolated` and its `conf`
is at least this. Below it, more of the rows are a head, an arm or a paddle.

Tuned on 36 train clips of 60 frames from 30 cameras (#155). Claude drafted those labels and no
owner has reviewed them yet. 90% of the rows at or above 0.6 are within 10 px of the ball, and
they find it on 35% of the frames where it can be seen, which include balls held and rolled
between rallies. At 0.5 the precision is 88% for 36%, and at 0.7 it is 90% for 30%.
"""
