"""Assemble RIG_REFIT tables (_tables.md) and PROPOSED_RIG_ALL.json from parts/*.json (repo .venv)."""
import json, os, numpy as np
from sessions import OUT, REC
P = lambda n: json.load(open(OUT + "parts/%s.json" % n)) if os.path.exists(OUT + "parts/%s.json" % n) else None
f = lambda v: "-" if v is None else ("%.2f" % v if isinstance(v, float) else str(v))
lines = []; prop = dict(status="PROPOSED - not adopted. geom_bn.py, lash_multiframe_geom.json, Unity, UNITY_VIEW2 and GUI_RECORDS are unchanged.",
                       frame="LEFT: goggle frame = BN_070622 LEFT eye frame at the L Scratch reference (raw 48685, gaze 0): globe centre origin, +y up, -z to the camera, nasal -x, mm. "
                             "RIGHT: the same convention MIRRORED (anatomical: nasal -x); physical right-unit x = -x. Right gauge: population mean gaze pinned to the left fit's.",
                       camera="geom_bn current aim (margin_fix/raster/frames.json) for both units (right mirrored); per-session magnification m scales px about the principal point",
                       cornea="sphere r 7.89 mm, centre 5.96 mm in front of the globe centre; glint on the corneal cap, else on the sclera sphere r 12 (union); exact specular point",
                       fitted_by="SMI_Pupillometry analysis/eyemodel/rig_refit/fit.py", units={})
for side in "LR":
    S = P(side + "_shared")
    if S is None: continue
    rids = S["rids"]; F = P(side + "_free") or {}; LZ = P(side + "_loso") or {}; LN = P(side + "_lens")
    lines.append("\n### %s unit\n" % ("LEFT" if side == "L" else "RIGHT (mirrored frame)"))
    G = S["geometry"]
    lines.append("Shared LEDs: temporal az/el/r %s, nasal %s; inter-LED angle %.1f deg; angle from the camera direction T %.1f / N %.1f deg; off the camera axis T %.1f / N %.1f mm.\n" % (
        np.round(G["temporal"]["az_el_r"], 1).tolist(), np.round(G["nasal"]["az_el_r"], 1).tolist(), G["inter_led_deg"], G["temporal"]["deg_from_camera_direction"], G["nasal"]["deg_from_camera_direction"],
        G["temporal"]["mm_off_camera_axis"], G["nasal"]["mm_off_camera_axis"]))
    lines.append("| recording | n train/held | m / image roll | dz per train block (mm) | gaze p5-p95 x / y (deg) | old rig | BN-only LEDs | **shared** | shared, m = 1 | per-rec free LEDs | LOSO (pose from train) | LOSO (limbus only) | lens-side LEDs |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rids:
        h = S["heldout"][r]; po = S["poses"][r]; nf = S["n_frames"][r]; s = REC[r][1]
        lz = LZ.get(s, {}).get("rec", {}).get(r, {})
        lines.append("| %s | %d/%d | %.3f | %s | %s / %s | %s | %s | **%s** | %s | %s | %s | %s | %s |" % (
            r, nf["train"], nf["held"], po["m"], " ".join("%.1f" % v for v in po["dz"].values()), h["gaze_p5_p95_x"], h["gaze_p5_p95_y"],
            f(S.get("heldout_old_rig", {}).get(r, {}).get("both_median")), f(S.get("heldout_bn_only", {}).get(r, {}).get("both_median")), f(h["both_median"]),
            f(S.get("m_fixed_1", {}).get("heldout", {}).get(r, {}).get("both_median")), f(F.get(r, {}).get("heldout", {}).get("both_median")),
            f(lz.get("heldout_pose_from_train", {}).get("both_median")), f(lz.get("heldout_limbus_only", {}).get("both_median")), f(LN["heldout"][r]["both_median"] if LN else None)))
        if po.get("roll") is not None: lines[-1] = lines[-1].replace("| %.3f |" % po["m"], "| %.3f / %+.2f deg |" % (po["m"], po.get("roll", 0.0)), 1)
    if F:
        lines.append("\nPer-recording free LEDs (gauge: that recording's shared-fit mean gaze):\n\n| recording | temporal az/el/r | nasal az/el/r | inter-LED deg | held-out free / shared |\n|---|---|---|---|---|")
        for r, v in F.items():
            g = v["geometry"]; lines.append("| %s | %s | %s | %.1f | %s / %s |" % (r, np.round(g["temporal"]["az_el_r"], 1).tolist(), np.round(g["nasal"]["az_el_r"], 1).tolist(), g["inter_led_deg"], f(v["heldout"]["both_median"]), f(v["shared_heldout"])))
    if LZ:
        lines.append("\nLeave-one-subject-out rigs:\n\n| left out | temporal az/el/r | nasal az/el/r |\n|---|---|---|")
        for s, v in LZ.items(): lines.append("| %s | %s | %s |" % (s, np.round(v["geometry"]["temporal"]["az_el_r"], 1).tolist(), np.round(v["geometry"]["nasal"]["az_el_r"], 1).tolist()))
    import glob
    for w in "tn":
        pts = []
        for fn in glob.glob(OUT + "parts/%s_profile_%s_*.json" % (side, w)): pts += json.load(open(fn))["profile"]
        if pts:
            pts = sorted(pts, key=lambda p: p["r_mm"]); c0 = min(p["cost"] for p in pts)
            lines.append("\nDistance profile, %s LED distance fixed (all recordings, 25 train frames per block, 2 rounds per point; cost = soft-L1 train cost):\n\n| r mm | 2 x (cost - best) | held-out median per recording | %s LED az/el/r |\n|---|---|---|---|" % (
                "temporal" if w == "t" else "nasal", "nasal" if w == "t" else "temporal"))
            for p in pts:
                o = p["geometry"]["nasal" if w == "t" else "temporal"]["az_el_r"]
                lines.append("| %d | %.0f | %s | %s |" % (p["r_mm"], 2 * (p["cost"] - c0), " ".join("%s %.1f" % (k.split("_")[0], v) for k, v in p["heldout"].items()), np.round(o, 1).tolist()))
    if LN:
        g = LN["geometry"]; lines.append("\nLens-side hypothesis (LEDs within %.0f mm of the camera axis): cost %.1f vs shared %.1f; LEDs T %s N %s, %.1f / %.1f deg from the camera direction.\n" % (
            LN["LENS_R_mm"], LN["cost"], S["info"]["cost"], np.round(g["temporal"]["az_el_r"], 1).tolist(), np.round(g["nasal"]["az_el_r"], 1).tolist(), g["temporal"]["deg_from_camera_direction"], g["nasal"]["deg_from_camera_direction"]))
    prop["units"]["LEFT" if side == "L" else "RIGHT"] = dict(LED_temporal=dict(pos_mm=S["LED_temporal"], az_el_r=G["temporal"]["az_el_r"]), LED_nasal=dict(pos_mm=S["LED_nasal"], az_el_r=G["nasal"]["az_el_r"]),
        geometry=G, gauge=S["gauge"], recordings=rids, per_recording_pose={r: dict(m=S["poses"][r]["m"], image_roll_deg=S["poses"][r].get("roll", 0.0), dz_by_train_block_mm=S["poses"][r]["dz"], block_s=S["blocks"][r]["block_s"]) for r in rids},
        heldout_median_px={r: S["heldout"][r]["both_median"] for r in rids}, old_rig_heldout_median_px={r: S.get("heldout_old_rig", {}).get(r, {}).get("both_median") for r in rids})
open(OUT + "_tables.md", "w", encoding="utf-8").write("\n".join(lines)); json.dump(prop, open(OUT + "PROPOSED_RIG_ALL.json", "w"), indent=1); print("\n".join(lines))
