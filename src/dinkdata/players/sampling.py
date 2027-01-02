"""How often the players stage looks at the video. Owner: Marti.

It has its own file because `extract`, which samples the frames, imports `naming`, and naming
needs the step too."""

STEP_S = 0.1
"""Seconds of frame time between sampled frames, as in the spike."""
