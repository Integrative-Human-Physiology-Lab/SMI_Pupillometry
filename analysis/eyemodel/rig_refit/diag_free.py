"""Diagnostic (v2 model): per recording, (a) BN-only LEDs with the recording's own m + dz(t); (b) the recording's own free LED pair
(+ m + dz(t)), gauge = its mean gaze under (a). Usage: python diag_free.py <side>; writes parts/<side>_diag.json"""
import sys, numpy as np, fit as F, rrmodel as M
side = sys.argv[1]; out = {}; F.ROUNDS = 3
for r in F.recs(side):
    L = F.bn_leds(); c = {}; pa = F.fit_pose(r, *L, F.pose0(r), c); sa = F.score(r, pa, *L); g = F.res_rec(r, pa, *L, None)[1]
    gauge = ("anchor",) if r == F.REF_RID else ("mean", g)
    Lt, Ln, ps, info = F.fit_rig(side, [r], L, {r: pa}, gauge, tag="free " + r); sb = F.score(r, ps[r], Lt, Ln)
    out[r] = dict(bn_leds=dict(pose=pa, heldout=sa, train=F.score(r, pa, *L, "train")), free=dict(LED_temporal=Lt, LED_nasal=Ln, geometry=F.geom(Lt, Ln), pose=ps[r], heldout=sb, train=F.score(r, ps[r], Lt, Ln, "train")))
    print("DIAG", r, "BN-LEDs held-out %.2f (train %.2f) m %.3f | free held-out %.2f (train %.2f) T %s N %s" % (sa["both_median"], out[r]["bn_leds"]["train"]["both_median"], pa["m"], sb["both_median"], out[r]["free"]["train"]["both_median"],
          np.round(M.rig.azel(Lt), 1), np.round(M.rig.azel(Ln), 1)), flush=True)
    F.save(side + "_diag", out)
