"""TWO_EYES final geometry: symmetric hardware (R_rel from the LED fits), r_nL = r_nR = r, unit separation SEP pinned by the
population IOD prior (IOD = SEP + T_L,x + T_R,x; adult IOD 63 +- 3.5 mm; the N2 parallax alone runs SEP to its bound because the
per-wearing depth dz trades off against the magnification m, RIG_REFIT 1). For SEP in a range: best r and held-out N2 error.
Writes parts/geometry.json (SEP_PICK) and parts/final.json."""
import sys, json, numpy as np
from scipy.optimize import least_squares
sys.argv = [sys.argv[0], "shared", "none"]
exec(open(__file__.replace("te_final.py", "te_fit.py")).read().split("res = dict(tag=TAG")[0])
SEPS = (56.0, 60.0, 64.0, 68.0, 72.0); SEP_PICK = 64.0; out = dict(R_rel=RREL_INFO, rows=[])
seatx = {rid: float(np.median(d["P"][:, 2])) for rid, d in R.items()}
pairs_both = [p for p in C.PAIRS.values() if p and p[0] in R and p[1] in R]
dT = float(np.mean([seatx[a] + seatx[b] for a, b in pairs_both]))
for sep in SEPS:
    o = least_squares(lambda x: vec([x[0], sep], "rotLED"), [35.0], bounds=([12], [300]), diff_step=1e-3, max_nfev=80); r = float(o.x[0])
    sc = score([r, sep], "rotLED"); row = dict(SEP=sep, r_n=r, cost=float(o.cost), mean_IOD=sep + dT, held={k: v.get("held", v.get("train"))["median_px"] for k, v in sc.items()}, scores=sc)
    out["rows"].append(row); print("SEP %.0f r %.1f cost %.2f IOD %.1f" % (sep, r, o.cost, sep + dT), row["held"], flush=True)
pick = [w for w in out["rows"] if w["SEP"] == SEP_PICK][0]; r = pick["r_n"]; src = sources([r, SEP_PICK], "rotLED")
SL = json.load(open(C.RR + "parts/L_shared.json")); SRj = json.load(open(C.RR + "parts/R_shared.json"))
LnL = on_line(rigLn("L"), r); LnR = on_line(rigLn("R"), r)
rights = [k for k in R if k.endswith("_R")]
G = dict(note="TWO_EYES geometry (symmetric hardware; right frame = R_rel x mirrored left; SEP from the IOD prior). Frames: each unit's RIG_REFIT frame (nasal -x).",
         S_mm=SEP_PICK, r_nasal_L=r, r_nasal_R=r, R_rel=RREL.tolist(), R_rel_info=RREL_INFO, sources={k: v.tolist() for k, v in src.items()},
         LED_nasal_L=LnL.tolist(), LED_nasal_R=LnR.tolist(), LED_temporal_L=SL["LED_temporal"], LED_temporal_R=SRj["LED_temporal"],
         LED_temporal_R_in_L=R2L(np.array(SRj["LED_temporal"]), SEP_PICK, RREL).tolist(), LED_nasal_R_in_L=R2L(LnR, SEP_PICK, RREL).tolist(),
         LED_temporal_L_in_R=L2R(np.array(SL["LED_temporal"]), SEP_PICK, RREL).tolist(),
         seat_R_T=[float(np.mean([np.median(R[k]["P"][:, 2]) for k in rights])), float(np.mean([np.median(R[k]["P"][:, 3]) for k in rights])), float(np.mean([np.median(R[k]["dz"]) for k in rights]))],
         mean_TL_plus_TR_x=dT, IOD_BN_assumed=63.0, held_px=pick["held"])
json.dump(G, open(C.OUT + "parts/geometry.json", "w"), indent=1); json.dump(out, open(C.OUT + "parts/final.json", "w"), indent=1, default=float)
print(json.dumps({k: G[k] for k in ("S_mm", "r_nasal_L", "sources", "LED_nasal_L", "LED_nasal_R_in_L", "mean_TL_plus_TR_x")}, default=float))
