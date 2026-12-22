"""2D lash-shape PRIOR from the detected real BN lashes (LASH_MATCH/depth/_stageA.json: per reference frame, picture-px
polylines with a root flag) until the depth agent's 3D per-segment statistics exist (2026-12-22).
Per lash (rooted only; root = the end nearer the lash line = larger picture y): projected length (mm at 66.8 px/mm, a LOWER
bound of the 3D length), direction at the root and at the tip (deg from straight UP in the picture, + = toward image right),
total signed turning root->tip (deg; + = the lash turns toward UP/back over its length = 'curls up' when the root heads
sideways/forward; computed as |root angle| - |tip angle| measured from vertical), tip below root (hanging) flag. Grouped into
the job's 5 segments (temporal -> nasal = image left -> right for the LEFT eye) by root x relative to the lid contour span
(pupil cx +- 1.45 R, R 391 px, as lash_job_input.py). Writes the medians as job fields (length, takeoff, curl, yaw,
hangFrac) + the raw table. usage: lash_shape_prior.py out.json"""
import sys, json, numpy as np
A = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/_stageA.json")); PXMM = 66.8; R = 391.0
rows = []
for fr, d in A.items():
    cx = d["pupil"][0] if isinstance(d["pupil"], list) else d["pupil"]["cx"]
    for l in d["lashes"]:
        if not l.get("rooted", True): continue
        q = np.array([p["q"] for p in l["points"]], float)
        if len(q) < 4: continue
        if q[0, 1] < q[-1, 1]: q = q[::-1]                       # root first (lower in the picture)
        seg = np.diff(q, axis=0); L = np.linalg.norm(seg, axis=1).sum() / PXMM
        ang = np.degrees(np.arctan2(seg[:, 0], -seg[:, 1]))      # 0 = up, +90 = image right, +-180 = down
        n = max(2, len(ang) // 4); a0, a1 = np.median(ang[:n]), np.median(ang[-n:])
        turn = np.degrees(np.unwrap(np.radians(ang)))[-1] - np.degrees(np.unwrap(np.radians(ang)))[0]
        s = int(np.clip((q[0, 0] - (cx - 1.45 * R)) / (2.9 * R) * 5, 0, 4))
        rows.append(dict(frame=int(fr), seg=s, len_mm=float(L), root_deg=float(a0), tip_deg=float(a1), turn_deg=float(turn), curl_up_deg=float(abs(a0) - abs(a1)), hang=bool(q[-1, 1] > q[0, 1] + 5)))
out = {"n": len(rows), "per_segment": []}
for s in range(5):
    r = [x for x in rows if x["seg"] == s]
    if not r: out["per_segment"].append(dict(seg=s, n=0)); continue
    g = lambda k: float(np.median([x[k] for x in r]))
    out["per_segment"].append(dict(seg=s, n=len(r), len_mm_median=g("len_mm"), len_mm_p90=float(np.percentile([x["len_mm"] for x in r], 90)), root_deg=g("root_deg"), tip_deg=g("tip_deg"),
                                   curl_up_deg=g("curl_up_deg"), abs_turn_deg=float(np.median([abs(x["turn_deg"]) for x in r])), hang_frac=float(np.mean([x["hang"] for x in r]))))
out["rows"] = rows
json.dump(out, open(sys.argv[1], "w"), indent=1)
for p in out["per_segment"]: print(p)
