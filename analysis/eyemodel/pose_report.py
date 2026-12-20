"""Pose tracking summary (Plan 2): per subject, eye rotation (gaze) and goggle/head slip around stimulus onset for
L Scratch vs R Nipple, and the onset-minus-rest change. Writes PLAN2/pose/pose_onset_summary.png and .csv.
Rest = stim_on-15 .. stim_on-1 s; onset = stim_on .. stim_on+3 s (the onset-pull window)."""
from __future__ import annotations

import csv
import glob
import json
from pathlib import Path

import numpy as np

from . import pose as PO


def stats(z):
    x = z["x"]; on = float(z["stim_on"]); ok = np.isfinite(z["gaze_h"])
    rest = ok & (x >= on - 15) & (x < on - 1); ons = ok & (x >= on) & (x < on + 3)
    out = {}
    for k in ("gaze_h", "gaze_v", "slip_x", "slip_y"):
        a = z[k]
        out[k + "_rest_sd"] = float(np.nanstd(a[rest])) if rest.sum() > 3 else np.nan
        out[k + "_onset_shift"] = float(np.nanmedian(a[ons]) - np.nanmedian(a[rest])) if ons.sum() > 3 and rest.sum() > 3 else np.nan
        out[k + "_onset_sd_ratio"] = float(np.nanstd(a[ons]) / max(np.nanstd(a[rest]), 1e-6)) if ons.sum() > 3 and rest.sum() > 3 else np.nan
    m = json.loads(str(z["meta"]))
    out.update(valid=int(ok.sum()), frames=len(x), pose_rms_px=m.get("pose_median_rms_px"), rig_median_px=m.get("rig_fit_median_px"),
               both_glints_pct=float(100 * np.mean(z["n_glints"][ok] == 2)) if ok.any() else np.nan,
               pupil_src_pct=float(100 * np.mean(z["src_pupil"][ok])) if ok.any() else np.nan)
    return out


def main(out_dir=PO.OUT):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = sorted(glob.glob(str(out_dir / "*_L_Scratch.npz")) + glob.glob(str(out_dir / "*_R_Nipple.npz")))
    subs = sorted({Path(f).name.rsplit("_", 2)[0] for f in files})
    rows = []
    fig, ax = plt.subplots(len(subs), 4, figsize=(18, 2.4 * max(len(subs), 1)), squeeze=False)
    for i, s in enumerate(subs):
        for cond, col in (("L_Scratch", "#c0392b"), ("R_Nipple", "#2471a3")):
            f = out_dir / f"{s}_{cond}.npz"
            if not f.exists():
                continue
            z = np.load(f); t = z["x"] - float(z["stim_on"])
            st = stats(z); st.update(subject=s, condition=cond); rows.append(st)
            for j, k in enumerate(("gaze_h", "gaze_v", "slip_x", "slip_y")):
                ax[i, j].plot(t, z[k], color=col, lw=0.6, label=cond)
                ax[i, j].axvline(0, color="k", lw=0.5)
                ax[i, j].set_title(f"{s} {k} ({'deg' if 'gaze' in k else 'px'})", fontsize=8)
        ax[i, 0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(out_dir / "pose_onset_summary.png", dpi=90)
    with open(out_dir / "pose_onset_summary.csv", "w", newline="") as fh:
        if rows:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    return rows


if __name__ == "__main__":
    for r in main():
        print("%-12s %-9s valid %4d rms %.2f | gaze_h shift %+.2f deg (sd x%.1f) | gaze_v %+.2f (x%.1f) | slip_x %+.1f px (x%.1f) | slip_y %+.1f (x%.1f)"
              % (r["subject"], r["condition"], r["valid"], r["pose_rms_px"] or np.nan, r["gaze_h_onset_shift"], r["gaze_h_onset_sd_ratio"],
                 r["gaze_v_onset_shift"], r["gaze_v_onset_sd_ratio"], r["slip_x_onset_shift"], r["slip_x_onset_sd_ratio"],
                 r["slip_y_onset_shift"], r["slip_y_onset_sd_ratio"]))
