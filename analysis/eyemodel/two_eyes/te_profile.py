"""TWO_EYES: nasal-LED distance profile per goggle unit, warm-started from RIG_REFIT's shared fit and with ITS gauge (left = BN
anchor, right = the left fit's population mean gaze), so every profile point lives in the same frame as parts/<side>_shared.json.
At each r_n the nasal LED's distance is fixed (direction free), the temporal LED is free, every recording's pose (m, roll,
dz per train block) is refit. Writes TWO_EYES/parts/<side>_nprofile.json (appends points). CPU only, one process.
Usage: python te_profile.py <L|R> r1,r2,..."""
import os, sys, json, numpy as np
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/rig_refit")
import fit as F, rrmodel as M
OUT = "D:/Komisaruk_Lab/Iris Study/TWO_EYES/parts/"
def main(side, grid):
    S, L, P = F.full_state(side); rids = S["rids"]; g = F.gauge_full(side, rids); F.ROUNDS = 3
    fn = OUT + "%s_nprofile.json" % side; out = json.load(open(fn)) if os.path.exists(fn) else []
    for rr in grid:
        Lt, Ln, poses, info = F.fit_rig(side, rids, L, {r: dict(P[r]) for r in rids}, g, kind=("r", None, rr), tag="%s n r=%g" % (side, rr))
        o = dict(r_mm=rr, cost=info["cost"], LED_temporal=Lt, LED_nasal=Ln, geometry=F.geom(Lt, Ln), poses=poses,
                 heldout={r: F.score(r, poses[r], Lt, Ln)["both_median"] for r in rids}, info=info)
        out = [p for p in out if p["r_mm"] != rr] + [F.js(o)]; out.sort(key=lambda p: p["r_mm"])
        json.dump(out, open(fn, "w"), indent=1); print("PROFILE", side, rr, "cost %.1f" % info["cost"], o["heldout"], flush=True)
if __name__ == "__main__":
    main(sys.argv[1], [float(v) for v in sys.argv[2].split(",")])
