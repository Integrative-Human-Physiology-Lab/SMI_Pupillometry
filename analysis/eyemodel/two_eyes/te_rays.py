"""TWO_EYES: per-frame poses + N2 observations + inverse rays for every recording, with a chosen rig.
tag "shared": RIG_REFIT parts/<side>_shared.json.  tag "nL<r>_nR<r>": TWO_EYES nasal-distance profile points (te_profile.py).
Writes TWO_EYES/parts/rays_<tag>.pkl. Usage: python te_rays.py <tag> [rid ...]"""
import sys, json, pickle, re, numpy as np
import te_core as C
ALL = [r for r in C.F.REC if r not in C.F.EXCLUDE]
def rigstate(tag, rid):
    if tag == "shared": return None
    side = C.F.REC[rid][0]; rr = float(re.search(r"n%s([\d.]+)" % side, tag).group(1))
    pts = json.load(open(C.OUT + "parts/%s_nprofile.json" % side)); p = [q for q in pts if abs(q["r_mm"] - rr) < 1e-6][0]
    return np.array(p["LED_temporal"]), np.array(p["LED_nasal"]), p["poses"][rid]
if __name__ == "__main__":
    tag = sys.argv[1]; rids = sys.argv[2:] or ALL; out = {}
    for rid in rids:
        try: fr = C.frames(rid, rigstate(tag, rid))
        except (KeyError, AssertionError) as e: print(rid, "skipped", e); continue
        Rr = C.inverse_rays(fr); n = int(Rr["ok"].sum())
        out[rid] = dict(S=Rr["S"], r=Rr["r"], ok=Rr["ok"], n2=fr["N2"], P=fr["P"], dz=fr["dz"], res=fr["res"], t=fr["A"]["t"], g=fr["A"]["g"], GN=fr["A"]["GN"], GT=fr["A"]["GT"],
                        LIM=fr["A"]["LIM"], LR=fr["A"]["LR"], pose=fr["pose"], Lt=fr["Lt"], Ln=fr["Ln"])
        if n: az, el = C.azel_from(Rr["r"]); print(rid, "N2 %d / %d" % (n, len(fr["P"])), "az %.2f el %.2f" % (np.median(az), np.median(el)), "main-glint res med", np.round(np.median(fr["res"], 0), 2), flush=True)
        else: print(rid, "no N2 (> 220) in", len(fr["P"]), "frames", flush=True)
    pickle.dump(out, open(C.OUT + "parts/rays_%s.pkl" % tag, "wb"))
