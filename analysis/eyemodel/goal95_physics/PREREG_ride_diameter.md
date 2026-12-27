# Lid / lash shadow and pupil DIAMETER: more people. Rules fixed before any score (2026-12-27)
Known already (not preregistered, seen first): BN_070622 L, low minus open lid, intensity minus gradient diameter +8.4 px raw, +0.3 px corrected; BN_071622 L +0.76 -> 0.00. This file covers the NEW people only.
- **Recordings:** the main LEFT recording (with stimulus blocks) of CL, DB, KC, LU, ML, NS (same camera as BN), all parts that have a calibration pass. WT left out: limbus found in 5-11 % of frames (rule of 2026-12-25).
- **Unchanged from the replication run:** px_ride2 front end, height map from BN_070622, grid, masks, gap >= 15 px, stretch rules, rank 3, smoothness 0.3, folds, detectors. Nothing tuned per person. Every correction is held out (field fitted on other stretches).
- **Score:** px_ride_diam.py, robust outline fit. e = intensity minus raw gradient diameter. D = mean e at low lid (gap < 60 px x limbus radius / BN limbus radius) minus mean e at open lid (> 80 px, scaled the same way). Raw, corrected, two shams (lid of another moment, upside down). Interval: bootstrap over 5-minute blocks.
- **A person counts** if there are >= 10 low and >= 10 open samples in the scored stretches and >= 3 stretches; otherwise "no data", reported.
- **Success for a person:** |D corrected| < |D raw| and < both shams. **Overall:** sign count over the people that count, and the mean |D|. One look.
- **Look before scoring:** the contact sheet of each person (lid line, outline). A front end that visibly fails is reported as "front end failed"; it is not repaired with the score in view.
- **Limits:** gradient outline is the reference (planted shift by the shadow < 0.1 px, one eye); pictures are averages of up to 13 still frames.
- **Added before any picture or score:** CL (limbus in 3 % of frames) and ML (6 %) fail the same rule as WT and are left out. New people: DB, KC, LU, NS.
