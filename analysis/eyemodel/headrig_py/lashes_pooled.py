"""Measured lashes pooled from neighbouring frames (2026-12-22, coordinator (b)): for each target frame the measured lashes of the
other measured frames with a strip (c_strip frames.json: 200 305 313 531 1096) are added, moved RIGIDLY with the lid by the
translation of the lash line (median over the strip columns of A_target - A_source, rig mm; the depth agent showed late-opening
lid motion is a translation). A moved lash whose root lands within 0.4 mm of a root already present is the same physical lash and is
skipped. Widths x 2.45 (linear-light opaque-equivalent at camera gamma 0.45). No synthetic lashes.
usage: lashes_pooled.py measured_job.json strip_frames.json targets(comma) out.json"""
import sys, json, numpy as np
mj, sf, tg, outp = sys.argv[1], sys.argv[2], [int(v) for v in sys.argv[3].split(",")], sys.argv[4]
L = json.load(open(mj))["lashes"]; ST = {f["frame"]: np.array(f["stripRig"]) for f in json.load(open(sf))}
out = []; rep = {}
for t in tg:
    roots = []; n_own = n_add = n_dup = 0
    for l in L:
        if l["frame"] == t: roots.append(np.array([l["x"][0], l["y"][0], l["z"][0]])); out.append(dict(l, width=l["width"] * 2.45, widthTip=l["widthTip"] * 2.45)); n_own += 1
    for s in sorted(ST):
        if s == t: continue
        At, As = ST[t][:, 4:7], ST[s][:, 4:7]; d = np.median(At - As, axis=0)
        for l in L:
            if l["frame"] != s: continue
            r = np.array([l["x"][0], l["y"][0], l["z"][0]]) + d
            if roots and min(np.linalg.norm(r - q) for q in roots) < 0.4: n_dup += 1; continue
            roots.append(r); n_add += 1
            out.append(dict(frame=t, id=f"{l['id']}_to{t}", x=(np.array(l["x"]) + d[0]).tolist(), y=(np.array(l["y"]) + d[1]).tolist(), z=(np.array(l["z"]) + d[2]).tolist(),
                            width=l["width"] * 2.45, widthTip=l["widthTip"] * 2.45, transmit=l.get("transmit", 0.0)))
    rep[t] = dict(own=n_own, added=n_add, duplicates_skipped=n_dup); print(f"f{t}: own {n_own}, added from neighbours {n_add}, same-lash duplicates skipped {n_dup}")
json.dump(dict(space="rig", source="lashes_pooled.py (measured only, neighbours moved with the lash line, widths x 2.45)", lashes=out, report=rep), open(outp, "w"))
