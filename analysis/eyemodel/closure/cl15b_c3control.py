"""Step 4e: background-only control for the C3 repeatability test (cl15): the same C3 frames, the same C3 background (85th pct of
its own sharp closed frames), no lashes, the same test-time fit. usage: cl15b_c3control.py VOL"""
import sys, os, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cl15_c3eval as C
from cl_tomo import *
def main():
    C.E.gpu_lock.acquire("closure (LASH_MATCH/closure agent) cl15b C3 control")
    J = json.load(open(OUT + f"tomo/eval_C3_{C.E.VN}.json")); empty = Volume([3.0], ybox=(0, 640))
    with torch.no_grad(): empty.theta.fill_(-30.0)
    empty.theta.requires_grad_(False); BC3 = T32(C.B3); idx = {int(g): i for i, g in enumerate(C.f3)}; out = []
    for row in J["frames"]:
        g = row["frame"]; i = idx[g]; im = C.fr3(g); m = C.mask3(im); obs = im[C.Y3:]; box = (0, WP, C.Y3, HP); R0, t0 = C.pose3(i)
        f = lambda dp, b: render(empty, *C.E.apply(R0, t0, dp), box, BC3, b)[0]
        r, _ = C.E.fit_and_score("bg_only", f, obs, m); out.append(dict(frame=g, bg_only=r["hp_r"], V=row["V"]["hp_r"], rigid=row["rigid"]["hp_r"])); print(out[-1], flush=True)
    summ = dict(n=len(out), bg_only_median=float(np.median([o["bg_only"] for o in out])), V_median=float(np.median([o["V"] for o in out])), rigid_median=float(np.median([o["rigid"] for o in out])),
                V_minus_bg_median=float(np.median([o["V"] - o["bg_only"] for o in out])), V_beats_bg=int(sum(o["V"] > o["bg_only"] for o in out)))
    json.dump(dict(note=__doc__, frames=out, summary=summ), open(OUT + f"tomo/eval_C3_controls_{C.E.VN}.json", "w"), indent=1); print(summ)
if __name__ == "__main__":
    main()
