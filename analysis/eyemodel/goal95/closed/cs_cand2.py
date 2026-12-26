"""Control: lash 8 forced onto one high-lid line (env CANDK = index in lines, CAND=1). usage: cs_cand2.py"""
from cs_joint import *
o = []
for t in ("lashes", "all"): F_ = [fit(0, 3., hs=h, LINE=TOG[t][0], SKIN=TOG[t][1]) for h in (1.5, 4.)]; r = min(F_, key=lambda r: r["tot"]); k = [k for k, x in enumerate(OBS) if x[0] == "L12" and x[1] == 42966][0]; o.append((t, round(r["tot"], 1), "lash 8 at high %.1f px" % float(r["d"][k].median()), "tip A %.1f tip 8 %.1f" % (r["h"][LI_["A"], 3], r["h"][LI_["L12"], 3])))
print("CONTROL line", os.environ["CANDK"], J["lines"][int(os.environ["CANDK"])].get("name"), o, flush=True)
