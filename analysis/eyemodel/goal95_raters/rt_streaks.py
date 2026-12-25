"""Streak round s1 (PREREG section 9 l): real streaks named by the project, hidden among planted lines of the same width and depth. Motion sheet.
usage: rt_streaks.py check | build            input: goal95/physics/streak_items_for_raters.json (read-only)
 items: id "<streak>_<frame>", frame (global decoded), polyline_raw (raw full-frame px). Only these three fields are used.
check prints which streaks meet the limits. build writes D:/rs1/ and the key. No physics verdict is read."""
import sys, os, pickle, numpy as np
from rt_common import *
import rt_items as I, rt_kit as K, rt_frames as FR, rt_plant_data as PD, rt_plant_motion as PM, rt_motion as MO, rt_motion_data as MD, rt_round1 as R1, rt_round0c as C0
SRC = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/physics/streak_items_for_raters.json"; NAME, KIT = "streaks1", "D:/rs1/"
QUOTA = {("lash", "over_eye_m"): 24, ("shadow", "eye_m"): 10, ("surface", "eye_m"): 6, ("nothing", "over_eye_m"): 4}
def lid_line(g, F):
    """the physics lid line of the nearest tracked frame inside the clip, carried to g by the lid's own image motion"""
    for d in sorted(range(-FR.HALF, FR.HALF + 1), key=abs):
        y = PD.margins([g + d]).get(g + d)
        if y is None: continue
        if abs(d) <= 1: return y
        m = MO.lid_motion(F, FR.HALF + d, y, 1000, 1)
        if FR.HALF in m: return np.interp(np.arange(W) - m[FR.HALF][0], np.arange(W), y) + m[FR.HALF][1]
    return None
def real(src=SRC):
    """-> eligible items (one per streak: the frame with the most lid motion) and the fate of every line offered"""
    J = json.load(open(src)); assert J["coordinates"].startswith("raw full-frame px"); dx = 235; J = dict(streaks=[dict(name=i["id"].split("_")[0], frame=i["frame"], polyline=i["polyline_raw"]) for i in J["items"]]); V = FR.clips(sorted({s["frame"] for s in J["streaks"]})); op = np.load(FR.FULL + "frames.npz")["openness"]; best, log = {}, []
    san = [np.array(v, float) for f in json.load(open(R1.SAN, encoding="utf-8-sig"))["features"] for k, v in f.items() if k.startswith("polyline")]
    for s in J["streaks"]:
        g = int(s["frame"]); P = resample(np.array(s["polyline"], float) - (dx, 0), 1.0); L = length(P); n = min(len(P), 110); P = P[(len(P) - n) // 2:][:n]; o = dict(name=s["name"], frame=g, length=round(L)); log.append(o); bad = []
        if L < 38: o["refused"] = ["shorter than 38 px"]; continue
        P = smooth(P); F = [V[g + d] for d in range(-FR.HALF, FR.HALF + 1)]; a = FR.HALF; im = F[a]; y = lid_line(g, F)
        if not I.inside(P): bad.append("at the picture edge")
        if R1.glare(im, P): bad.append("on a highlight")
        if near_share(P, san, 12, 60) > .12: bad.append("is a sanity feature")
        if banned(g): bad.append("in a banned frame range")
        if op[g] < .3: bad.append("lid (nearly) closed")
        if y is None: o["refused"] = bad + ["no lid line in the clip"]; continue
        if np.median(P[:, 1] - y[P[:, 0].astype(int)]) < 5: bad.append("not on the eye")
        sg = PD.fit(im, P, 14., 34)[1]; off = max(9, 2.4 * sg); o["cn"] = round(float(PM.cn(im, P, off, np.random.default_rng(1))), 2)
        if o["cn"] < PM.CN: bad.append("contrast / noise below 2")
        lid, eye = MO.lid_motion(F, a, y, P[:, 0].mean(), 1), MO.eye_motion(F, a, y, 1); k = set(lid) & set(eye); i0 = i1 = a
        while i0 - 1 in k: i0 -= 1
        while i1 + 1 in k: i1 += 1
        R = range(i0, i1 + 1); o["frames"] = len(R); o["lid_vs_eye"] = round(MO.rng2([lid[i] - eye[i] for i in R]), 1)
        if len(R) < 13: bad.append("fewer than 13 tracked frames")
        if o["lid_vs_eye"] < MD.MINMOVE: bad.append("lid moves less than 30 px against the eye")
        o["refused"] = bad
        if not bad and o["lid_vs_eye"] > best.get(s["name"], (0,))[0]:
            best[s["name"]] = (o["lid_vs_eye"], dict(F={i: F[i] for i in R}, a=a, tr={a: P}, ids=MO.moments({i: lid[i] for i in R}, eye, a), lid={i: lid[i] for i in R}, eye={i: eye[i] for i in R}, cls="real", meta=dict(clip=f"r{g}", frame=g, known=False, gated=False, kind=s["name"], source="real streak", region=R1.region(P), state="open" if op[g] >= .8 else "partly lowered", contrast=round(line_contrast(im, P, off), 1), sigma=round(float(sg), 2), **{q: o[q] for q in ("cn", "frames", "lid_vs_eye")})))
    return [b[1] for b in best.values()], log
if __name__ == "__main__":
    it, log = real(sys.argv[2] if len(sys.argv) > 2 and sys.argv[1] == "check" else SRC)
    for o in log: print(o)
    print("testable:", [i["meta"]["kind"] for i in it])
    if sys.argv[1] == "build":
        if not it: raise SystemExit("no streak meets the limits: nothing built")
        c = ROOT + "_work/items_s1.pkl"; items, left, ex, l2 = pickle.load(open(c, "rb"))
        if sum(left.values()) or sum(l2.values()): raise SystemExit("planted set incomplete")
        for i in items + ex: i.pop("bin", None)
        items = items + it; E, n = {}, {}
        for u, i in enumerate(items): i["uid"], i["form"] = f"u{u:03d}", 0
        for i in ex: n[i["cls"]] = n.get(i["cls"], 0) + 1; E[f"{i['cls']}_{n[i['cls']]}"] = i
        K.build(NAME, items, 1, 10, 5, E, 20261228, dict(note=__doc__, offered=log, source_sha256=K.sha(SRC)), kit=KIT, text=C0.TEXT, head=C0.HEAD, draw=lambda fp, x, col, m: MO.sheet(fp, x, col, m)); print("KIT DONE")
