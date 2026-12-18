# SMI Pupillometry — tool inventory for the integrated analysis system

Audit (2026-12-18) of every branch/tool in this repo, to fold the useful parts into the
`integrated-analysis` system (`analysis/iris_inspect_qt.py`). Not everything worked; some tools had real
promise but were left unfinished. Status key:
- ✅ **in system** — already present in the integrated system (or trivially so)
- 🔁 **superseded** — a newer implementation in the integrated system replaces it (keep as reference)
- ⚠️ **promising, needs completion** — worth finishing and integrating
- 💀 **dead** — only in old history / abandoned

## Branch relationships
- `master` (2023) is the mainline. `FlashlightDataForBarry`, `Pupil_Tracker_SA_VS`, `Zhaofeng-He-Method`
  are **0 commits ahead of master** → already merged in; nothing unique on them.
- `labchart_video_splice` ⊂ `SVC_Analysis` ⊂ `fix_radial_plot_autoscale` (each a superset of the previous).
  `fix_radial_plot_autoscale` (2026-12-16) is the latest mainline and the base of `integrated-analysis`,
  so SVC_Analysis + labchart splice + radial autoscale are all **already in our base**.
- `Aneesha` ⊂ `bugFix_polyfit_10152020` (2020) is the only genuinely separate, unmerged line of work.

## Tools

| Tool | Where | State | Action |
|---|---|---|---|
| Pupil detection `find_pupil.py` (rank_p lash filter, `pupil_contour`, `pupillometry`) | master | 🔁 | Superseded by Detector2D + `batch_all.contour`. rank_p idea ported as lash suppression (lid+lash). Keep as reference. |
| `SMI_Pupilometry_GUI.py` (19-line launcher) + `split.py` | base | 🔁 | Superseded by `iris_inspect_qt.py`. |
| Radial data display | FlashlightDataForBarry→master | 🔁 | Superseded by the non-circularity / radius(angle) readout. |
| **LabChart↔video SYNC splice** `labchart_video_splice.m` | base | ✅ MATLAB, works | **Port to Python.** Reads the video's AUDIO track, downsamples to the LabChart rate, aligns to the SYNC channel — exactly our sync step (BN +522s). HIGH value; integrate as the sync stage. |
| Zhaofeng-He eyelid shape model `eyelid_detection_test.py` (D1/D2/D3 histogram match to expected lid parabola) | master | ✅ **completed 2026-12-18** in `iris_inspect_qt.lid_fit` (`lid` / `lid+lash` modes) | He et al. 2009 TPAMI Sec. 2.3 implemented in full: rank-7/p=2 lash filter, He edge polarity (lid skin bright above iris/pupil), one point per column, histogram filter vs M1–M3 (read off Fig. 9a; the paper's learned models are unpublished), parabola. Pupil boundary blanked first (He localizes the pupil before the lids). BN 200–400: 5.3 px from the manual lid vs 0/33 frames found by the old RANSAC fit. |
| `rankp_test.py` rank-p lash filter | master | ✅ | Ported as the true He rank filter (L=7, p=2) in `_lash_suppress` (was a horizontal-close stand-in until 2026-12-18). |
| Eyes-mostly-closed bugfix (SVC) | base | ✅ | In base branch. |
| Radial plot autoscale (2026) | base | ✅ | In base branch. |
| Polynomial-regression pupil fit | Aneesha/bugFix | ⚠️ **buggy** ("still has bugs, but fixed a couple") | Alternative boundary fit; likely superseded by the gradient/sub-pixel edge boundary. Review, probably drop. |
| **`how_blurry` blur/focus detection** | Aneesha/bugFix | ⚠️ experimental/incomplete | **Complete and integrate.** Quantify per-frame blur/defocus → flag out-of-focus frames; ties to the focus + compression confound and the confidence layer. |
| `vertical_edge_detection_test.py` | old history only (removed from all tips) | 💀 | Vertical-edge detection; superseded by the gradient boundary. Resurrect only if needed. |

## Integration priorities for `integrated-analysis`
1. **Sync stage (HIGH):** port `labchart_video_splice.m` audio-alignment into Python — the LabChart↔video
   time-sync is a required pipeline stage and already solved here. [[sync-mechanism-and-alignment]]
2. **Blur/focus flag (MED):** finish `how_blurry` → per-frame focus metric feeding the confidence layer.
3. **Shape-model eyelid (LOW-MED):** optionally complete the Zhaofeng-He D1/D2/D3 lid rejection as another
   eyelid mode (we already have slit/lid/lid+lash/contact).
4. Everything else is superseded by `iris_inspect_qt.py`; keep the legacy files as reference, don't extend.
