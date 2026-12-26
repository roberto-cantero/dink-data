# The gold set measures and never trains

Gold labels are only for measuring accuracy. Training uses silver labels, which a person checked and which start as model output or as a draft by Claude (ADR 0022). Whole facilities are held out for testing. Rally winners, serve states, game boundaries and reel clip edges are measured on about 50 rally-level games. Each stat must hit its target and beat a median-count baseline, and coverage is reported overall and per camera setup. The baseline's median comes from the dev gold player-games, because training games have no gold events and players don't carry over between recordings (#53).

## Claude drafts count as silver once a person checks them (26 December 2026)

Silver labels were first defined as model output corrected by a person. For the event spotter's first training labels, Claude drafts from the video instead and Robby reviews every rally. The rule-based spotter's output is a poor starting point: in the run `dev-v7-222` its game log holds 27% of the gold hits on dev, so a person would mark most of a rally by hand. The checked ball clicks on train games started as Claude drafts too, so they are silver under the wider meaning.

The rule itself doesn't change. Gold measures and never trains. Silver trains, and may help pick a model's settings by leaving out one training camera at a time, but no gate is measured on it. The spotter's silver labels have their own folders, which eval never reads. Ball clicks of both kinds share `labels/ball/`, where a game's split keeps them apart.
