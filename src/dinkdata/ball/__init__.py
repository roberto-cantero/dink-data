"""Background images and the ball tracker."""

REAL_DETECTION_CONF = 0.6
"""A ball.parquet row is a real detection when it is `visible`, not `interpolated` and its `conf`
is at least this. Below it, more of the rows are a head, an arm or a paddle.

Tuned on 12 train clips of 60 frames from 6 cameras (#155). Claude drafted those labels and no
owner has reviewed them yet. 96% of the rows at or above 0.6 are within 10 px of the ball, and
they find it on 58% of the frames where it can be seen. At 0.5 the precision is 94% for the
same share, and at 0.7 it is 97% for 52%.
"""
