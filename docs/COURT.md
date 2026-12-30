# Court geometry and calibration

How the pipeline describes the court, maps video onto it, and what that mapping can be
trusted for. Code in `src/dinkdata/court/` follows this file. `docs/DESIGN.md` section 6.3 has
the reasoning, and ADR 0004 records the decision.

## Court dimensions

USA Pickleball rules, in feet.

| Item | Value |
|---|---|
| Court width | 20 ft |
| Court length | 44 ft |
| Net to kitchen line | 7 ft on each side |
| Net height | 36 in at the sidelines, 34 in at the centre |
| Line width | 2 in |

A ball touching a line is in, except a serve touching the kitchen line, which is a fault.

## Coordinates

![Court coordinates](diagrams/court.svg)

- The origin is the far-left baseline corner as seen from the camera. For a diagonal
  camera, "far" means the baseline farther from the camera.
- x runs from 0 to 20 across the court. y runs from 0 to 44 toward the camera.
- The net is at y = 22. The kitchen lines are at y = 15 and y = 29.
- Positions are stored in feet. A position the camera can't see is `null`.

## Keypoints

Calibration matches clicked image points to these named points. Code names them and never
numbers them.

| Name | x | y |
|---|---|---|
| far_left_corner | 0 | 0 |
| far_right_corner | 20 | 0 |
| near_right_corner | 20 | 44 |
| near_left_corner | 0 | 44 |
| far_kitchen_left | 0 | 15 |
| far_kitchen_right | 20 | 15 |
| near_kitchen_right | 20 | 29 |
| near_kitchen_left | 0 | 29 |
| far_kitchen_centre | 10 | 15 |
| near_kitchen_centre | 10 | 29 |
| far_baseline_centre | 10 | 0 |
| near_baseline_centre | 10 | 44 |
| net_top_left | 0 | 22, height 3 ft |
| net_top_centre | 10 | 22, height 2.83 ft |
| net_top_right | 20 | 22, height 3 ft |

The net tops are where the top of the net crosses above each sideline and the centre line.

Calibration also uses these named court lines. Code names them and never numbers them.

| Name | From | To |
|---|---|---|
| far_baseline | (0, 0) | (20, 0) |
| near_baseline | (0, 44) | (20, 44) |
| left_sideline | (0, 0) | (0, 44) |
| right_sideline | (20, 0) | (20, 44) |
| far_kitchen_line | (0, 15) | (20, 15) |
| near_kitchen_line | (0, 29) | (20, 29) |
| far_centre_line | (10, 0) | (10, 15) |
| near_centre_line | (10, 29) | (10, 44) |

The net's own floor line at y = 22 is left out, because the net hides it.

The coordinates above are the court's boundaries. Painted lines are 2 in wide and lie inside
the area they bound: the sidelines and baselines inside the 20 by 44 ft court, and each
kitchen line inside its kitchen, so its centre is 6 ft 11 in from the net. A person clicks a
line's centre, so the solver places the baselines, sidelines and kitchen lines, and the
keypoints on them, at the line's centre, 1 in in from these coordinates. Near a low camera 1 in
is about 3 px. The centre line divides the two service courts, so its centre stays at x = 10.
Only its ends move, with the baseline and the kitchen line, so the `*_centre` keypoints move
along y and never along x.

## Calibration

1. A person runs `dink calibrate <camera_id>` and clicks the visible keypoints, 3 to 5
   points along each visible court line, and the net tops (`docs/LABELLING.md`). In M1,
   Claude drafts these clicks for every camera and Robby reviews each one (ADR 0022). The tool
   needs at least 4 named floor keypoints, no 3 of them on one court line.
2. The solver fits a pinhole camera with one focal length, the principal point at the image
   centre and radial distortion (k1, k2), using `scipy.optimize.least_squares` with a robust
   loss. Net heights are soft constraints, because rec nets can sag. Its constants scale
   with the image size, so no pixel threshold is hardcoded.
3. Each camera is fitted alone first, with weak priors on the lens. A joint fit can share
   the lens across a lens group, with a small correction per camera. #50 decides the groups
   (ADR 0020). `court.joint.solve_joint` takes the group's clicks and returns one
   `camera.json` per camera, each with its own held-back error and lens correction. A tight
   prior holds each correction near zero. When one camera's lens differs, some correction in
   the group grows past one sigma, and `JointFit.consistent` is false. The largest correction
   doesn't reliably name that camera: the odd lens can pull the shared lens until a matching
   camera shows as large a correction, with a held-back error no worse than alone. #50 finds
   the odd camera by refitting the group without each camera in turn.
4. The held-back error is the mean leave-one-out error over the named floor keypoints.
   `camera.json` v1 stores it in `reprojection_error_px`. It keeps the line points, so a
   corner placed where two snapped lines cross is predicted again by those lines (#165).
   The review error decides whether a person looks at a calibration again. Each floor keypoint
   is refit without itself and without every line point within 3 ft of it on the floor, and
   the review error is the mean of those errors. `dinkdata.court.review` computes it from
   `clicks.json`, so `camera.json` v1 is unchanged. A calibration whose review error is over
   6.0 px is flagged for review, never rejected, and `dink eval` names it in its notes.
   The threshold is the 95th percentile of the review errors of the calibrations Robby
   approved, rounded to the nearest 0.5 px. It comes from train and dev cameras only, because
   nothing is tuned on test data. On #50's 105 approved train and dev calibrations that
   percentile is 5.92 px, so the threshold is 6.0 px, and 5 of the 105 are over it. Recompute
   it the same way when more approved train and dev calibrations change that percentile.
   The mean hides one bad keypoint among a dozen good ones. So a calibration is also flagged
   when one keypoint's held-back error, refit without that keypoint alone, is over 12.0 px.
   That threshold is the 95th percentile of the worst keypoint of each of the same 105
   calibrations, 12.10 px, rounded to the nearest 0.5 px. It uses the held-back error, not
   the review error, because the refit extrapolates near the camera once a keypoint's nearby
   points are dropped. On 4 of the 105 the review error of a near-baseline keypoint is 24 to
   63 px. 6 of the 105 have a keypoint over 12.0 px, 5 of them under the review threshold, so
   10 of the 105 are flagged in all. Neither threshold used the 26 approved test
   calibrations, and 1 of them is flagged.
   The rounding changed after we saw the result. The rule first rounded up, which gave 12.5
   px and missed a draft keypoint 13.7 px from Robby's hand click on a dev camera, with a
   held-back error of 12.33 px. Robby chose 12.0 px, and both thresholds now round to the
   nearest 0.5 px. Both are in pixels at full 1080p resolution, the only size PickleCam
   records today, and scale with the image height for another size.
5. The solver refuses a fit that puts the camera below the floor or on the far side of the
   net, which usually means swapped names, a lens whose undistortion folds inside the
   farthest click from the image centre, or a fit that didn't converge. The clicks don't fix
   the lens beyond the farthest one, so a fold between it and the image corner is allowed.
   The floor functions give NaN past the fold, and the visibility mask stops short of it.
6. The visibility mask is the image border projected onto the floor, clipped at the horizon
   and at 10 ft beyond the lines on every side.
7. The tool suggests the camera setup from the fit. A camera turned more than 20° off the
   centre line is diagonal, however high it is. Otherwise one more than 2 m (6.56 ft) above the
   floor is down-the-line high, and any other is down-the-line low. Both numbers are
   provisional constants in `dinkdata.court.setups`. The yaw is the angle on the floor between
   the optical axis and the centre line. The person confirms the suggestion or picks another
   setup, and saving sets the chosen setup on every catalog row of the camera, with the
   conditional write that ingest uses.
8. The result is saved as `cameras/{camera_id}/v{n}/camera.json`, with the raw clicks in
   `clicks.json` beside it. A new calibration is a new version, and old versions are never
   overwritten.
9. `dink run` first checks that the calibration fits the video, and reports a camera that
   seems to have moved. See "The camera-moved check" below.

`image_to_court` takes raw video pixels, with the lens distortion still in them, and gives
NaN for a pixel at or above the horizon. `court_to_image` takes floor points, or points with a
height such as the net tops. Both need only numpy.

## The camera-moved check

A calibration is wrong for a video when the camera was knocked since, or when the game is
listed under another camera (#166). `dinkdata.court.moved` compares the projected lines with
the paint in the video's median picture, at points every 10 px along the lines. Pixel numbers
here are at 1080p, and the code scales them with the image height.

1. It uses only the lines on the camera's side of the net. The far lines are seen through the
   net, and the white net tape passes for a line. It skips points near a logo or another line.
2. At each point it looks up to 24 px either side for a stripe as wide as a 2 in line is there.
   The stripe can be any colour that differs from the floor on both sides in the same way.
3. It fits the one shift and roll of the picture that best explains the offsets.

| Result | When |
|---|---|
| Moved | The shift is over 4.5 px, or under 60% of the paint found is within 4.5 px of the lines, or paint is found at under 20% of the points |
| Can't tell | The picture shows under 20 points, or paint is found at under 20 of them, or at under 50% with nothing else wrong |
| OK | Anything else |

"Moved" and "can't tell" are both printed before the first stage and again at the end of the
run, and the run goes on. The check is skipped when no stage has to run. A person then
looks at the picture. Either another camera filmed the game (`docs/DATA.md`), or this camera
needs a new calibration. The shift is a real distance only for a small move. With a wrong
camera it only says that the lines don't fit.

The limits come from the 110 games on the 105 approved train and dev cameras, where the largest
shift is 3.8 px, the smallest share on the lines is 67% and paint is found at 52% of the points
or more. Part of that 3.8 px is the calibration's own error. Shifting those 110 pictures in 8
directions gives the share flagged:

| Shift at 1080p | 3 px | 4 px | 5 px | 6 px | 7 px | 8 px |
|---|---|---|---|---|---|---|
| Flagged | 7% | 32% | 75% | 96% | 99.8% | 100% |

So 7 px is the smallest shift caught reliably. A roll of 0.75° is flagged 98% of the time.

A move past the 24 px search leaves little paint near the lines, so the check measures no shift
and flags the missing paint instead. Every shift of 8 to 30 px in that test is flagged, and
about 99% of those of 40 to 120 px. The rest come out as "can't tell" about 1% of the time and
as OK 0.1% of the time, when other lines land on the projected ones. Lines that are hidden or
badly worn are flagged too.

The check doesn't see a move much smaller than 7 px, and it can miss a wrong camera whose lines
happen to land near the paint.

## What the mapping can be trusted for

| Use | Allowed | Reason |
|---|---|---|
| Player foot position | Yes | The foot is on the floor |
| Ball bounce position | Yes | The ball touches the floor |
| Ball in flight | No | The ball is above the floor, so the projection lands in the wrong place. The trained event spotter may read where the ball would be if it were on the floor, as a hint and never as its place. No stat, landing map or saved position may use that point (DESIGN 6.7) |
| Ball height or speed | No | Needs a 3D estimate, which v1 doesn't have |
| Which side of the net a ball hit a wall on | Not with the floor mapping | An option of the rally decoder fits a flight in 3D to the lines from the camera through the ball. It gives an end reason and never a position (DESIGN 6.8) |

## Zones

| Zone | Rule |
|---|---|
| In court | 0 ≤ x ≤ 20 and 0 ≤ y ≤ 44 |
| Far kitchen | 15 ≤ y ≤ 22 |
| Near kitchen | 22 ≤ y ≤ 29 |
| Service court | The box diagonal from the server, between the kitchen line and the baseline, split at x = 10 |
| Close call | A bounce within the line width plus the calibration error of a line. Flagged for review |
