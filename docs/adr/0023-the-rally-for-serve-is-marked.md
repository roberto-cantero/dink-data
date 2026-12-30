# The rally for serve is a game's first rally, and gold marks it

Some groups play one rally before a game to decide which team serves first. Gold labels treated it two ways: of the 28 dev games we tune on, 8 left it out and 8 counted it as a normal rally. On 30 December 2026 both owners agreed on #298 that it counts as the game's first rally everywhere, test labels included. It is real play, and we found no clear way to tell it from a normal first rally.

Counting it as a normal rally broke the score check. Nobody keeps score in the rally for serve, but the check started at `0-0-2` with it, so it asked for rule deviations the players never made. The 8 games that left it out would get 11, and 3 of their files don't save without them. A rule deviation has to mean that the players broke a rule.

So `rallies.json` v3 adds `rally_for_serve` to each rally (#345). Only a game's first rally can have it. That rally keeps its server, side, times and winner, and counts as a real rally in the eval and in every stat. The score starts at `0-0-2` with the rally after it, whoever serves that one. The rally for serve scores no point and has no rule deviations. A v2 file still loads, as a v3 file with no rally marked, so only the files with a rally for serve need a new version.

Runs don't mark it. A run finds it like any other rally, and no stat or reel depends on knowing which one it is.

Player names follow the same rule. p1 is the player who hits first in the recording's first rally, so p1 hits first in the rally for serve and p3 receives it. An older file that gets the rally added renames its players where that no longer holds, in every label file of the recording. Keeping the old names would leave some files with partners the other way round, and the eval never swaps partners, so it would score a correct run as wrong there.

The first hit of a rally for serve may not be a proper serve, so one player's serve stats in that game can be slightly off.
