"""The `serve.conf` of a serve whose server is unknown (DESIGN 6.6 step 6). Owner: Marti.

A serve whose server the pipeline can't name keeps the team's best guess in `server` and gets a
`serve.conf` below 0.5. Stats leave it out, and the eval counts it as unknown, not as a wrong
name. `dinkdata.players.server_names` decides which serves those are, from the colours of a whole
game, and a serve that only the ball shows never names its server (`ball_serves`). Without a video
there are no colours. A server is then unknown when they have no id, or when the formation names
them in under half of its frames (`rallies.serve_calls`).

Spec decision 4 on #187 also made a server unknown when their box touches the frame edge or
their foot comes from the hips. On dev those two rules marked about 60% of near serves unknown,
with or without all four corners in frame, because a near server stands behind the baseline,
and the serves they marked were named right at 169 of 171. So they were dropped (#189).
"""

from dinkdata.contracts.games import KNOWN_SERVER_CONF

KNOWN_CONF = KNOWN_SERVER_CONF
"""A `serve.conf` below this means the server is unknown (`Serve.conf`)."""
UNKNOWN_CONF = 0.25
"""The `serve.conf` cap of a serve whose server is unknown, below `KNOWN_CONF`."""
