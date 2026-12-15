"""Background images and the ball tracker."""

REAL_DETECTION_CONF = 0.5
"""A ball.parquet row is a real detection when it is `visible`, not `interpolated` and its `conf`
is at least this.

0.5 is the untuned starting value. It stays because its version won (#155): two fixed versions,
untuned and tuned on train, were scored once on 19 dev clips of 60 frames, one clip from each
calibrated dev camera, and the better one was kept. Claude drafted those labels and no owner has
reviewed them yet. On those clips, with the code of 210e23e, 90% of the rows at or above 0.5 are
within 10 px of the ball, and they find it on 53% of the frames where it can be seen, which
include balls held and rolled between rallies. Dev chose this version, so these numbers may read
a little high.
"""
