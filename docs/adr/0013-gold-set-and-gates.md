# The gold set measures and never trains

Gold labels are only for measuring accuracy. Training uses silver labels, which are model output corrected by a person. Whole facilities are held out for testing. Rally winners, serve states, game boundaries and reel clip edges are measured on about 50 rally-level games. Each stat must hit its target and beat a median-count baseline, and coverage is reported overall and per camera setup. The baseline's median comes from the dev gold player-games, because training games have no gold events and players don't carry over between recordings (#53).
