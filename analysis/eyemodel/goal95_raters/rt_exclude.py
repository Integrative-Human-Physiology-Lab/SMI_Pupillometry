"""Frames already used or seen by model jobs -> exclusions; redraws only the drawn test frames that fall inside (PREREG section 9, 2026-12-25 f).
Rule: the ORIGINAL seeded permutation of each stratum is replayed; frames still allowed stay; the gaps are filled by the next allowed frames
of that same permutation, under the same spread and spacing rules. Prints counts only, never frame numbers. usage: rt_exclude.py [--write]"""
import sys, os, json, glob, datetime, numpy as np
import rt_frames as FR
from rt_common import *
G95 = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/"; PAD = 60 + FR.HALF         # the whole clip stays > 60 frames away
MC2 = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/montecarlo_v2/frames/bgstack_frames.json"
def flat(o): return [o] if isinstance(o, int) else [g for v in (o.values() if isinstance(o, dict) else o if isinstance(o, list) else []) for g in flat(v) if g > 500]
def ranges():
    R = []; c = json.load(open(G95 + "centreline/FRAMES_USED.json"))
    for k in ("odd_block_frames_FITTED", "odd_block_frames_LOOKED_AT_not_fitted"): R += [(min(int(i), a), max(int(i), b), "centreline " + ("fitted" if "FIT" in k and "not" not in k else "viewed")) for i, (a, b) in c[k]["stacks"].items()]
    R += [(48640, 48760, "centreline exempt clip"), (48181, 48213, "centreline exempt clip"), (49480, 49520, "centreline exempt clip")]
    for k, v in json.load(open(G95 + "closed/FRAMES_USED.json")).items():
        if isinstance(v, list): R += [(g, g, "closed " + k) for g in v]
    R += [(g, g, "mc2 motion background") for g in flat(json.load(open(MC2)))]
    R += [(a, b, "banned") for a, b in BANNED]
    p = G95 + "physics/FRAMES_DECLARED.json"; have = os.path.exists(p)          # a sample = mean of the steady frames within +-6
    if have:
        d = json.load(open(p)); so = d["odd_block_frames_scored_only"]; P = [(g, "physics scored, variants compared: " + k) for k in ("light_solve", "patch") for g in so[k]]
        P += [(g, "physics tuned by eye") for g in d["EXCEPTIONS_odd_block_frames_used_for_tuning_by_eye"]["lid_tracker_cues"] + [16980, 67608, 33511]] + [(g, "physics viewed") for g in (16548, 33852, 67884)]
        Z = np.load(G95 + "physics/data/lidtrack.npz"); m = np.load(G95 + "physics/data/hour_meta.npz")["g"]; ok = np.where(np.isfinite(Z["pose"][:, 0]))[0]; ok = ok[np.argsort(Z["pose"][ok, 0])]
        P += [(int(m[i]), "physics viewed (lid sheet, px_lidtrack.sheet's own pick)") for i in ok[np.linspace(0, len(ok) - 1, 24).astype(int)]]; R += [(g - 6, g + 6, w) for g, w in P]
    return R, have
def base(op):
    g = np.arange(len(op)); return g, np.isin(g // 9000, [1, 3, 5, 7]) & ~((g > 48095) & (g < 50060)) & ~((g > 62560) & (g < 63640)) & (g > FR.N0 * (g > FR.N0 - 40) + 40) & (g < len(op) - 40)
def redraw(ok, ex, st, old, rng, n=16, gap=45):
    out = []; info = {}
    for s in (2, 1, 0):
        perm = [int(g) for g in rng.permutation(np.where(ok & (st == s))[0])]; was = [f["frame"] for f in old if f["state"] == FR.STATES[s]]; k = [g for g in was if not ex[g]]; mn = {}
        for g in k: mn[g // 1800] = mn.get(g // 1800, 0) + 1
        others = [g for g, _ in out] + [f["frame"] for f in old if f["state"] != FR.STATES[s] and not ex[f["frame"]]]
        for cap in (4, 6, 99):
            for g in perm:
                if len(k) < n and not ex[g] and mn.get(g // 1800, 0) < cap and all(abs(g - h) >= gap for h in others + k): k.append(g); mn[g // 1800] = mn.get(g // 1800, 0) + 1
        out += [(g, FR.STATES[s]) for g in k]; c = [g for g in perm if not ex[g]]; sep = []; [sep.append(g) for g in sorted(c) if not sep or g - sep[-1] >= gap]
        info[FR.STATES[s]] = dict(drawn_before=len(was), fell_out=sum(ex[g] for g in was).item(), drawn_now=len(k), candidates_before=len(perm), candidates_left=len(c), separate_clips_left=len(sep), minutes_left=len({g // 1800 for g in c}))
    return sorted(out), info
def main(write):
    R, have = ranges(); op, st = FR.states(); g, b = base(op); ex = np.zeros(len(op), bool)
    for a, z, _ in R: ex[max(0, a - PAD):z + PAD + 1] = True
    print("excluded share of the usable odd-block frames: %.1f %%; physics declaration present: %s" % (100 * (ex & b).sum() / b.sum(), have)); rep = {}
    for r in (1, 2, 3):
        p = KEYDIR + f"frames_round{r}.json"; J = json.load(open(p)); F, info = redraw(b & (g // 1800 % 3 == r - 1), ex, st, J["frames"], np.random.default_rng(9000 + r)); rep[r] = info
        for s in FR.STATES: print("round", r, s, info[s])
        assert not any(ex[a] for a, _ in F) and all(abs(a - c) >= 45 for i, (a, _) in enumerate(F) for c, _ in F[:i])
        if write:
            v = len(glob.glob(KEYDIR + f"superseded/frames_round{r}_v*.json")) + 1; os.makedirs(KEYDIR + "superseded", exist_ok=True); os.replace(p, KEYDIR + f"superseded/frames_round{r}_v{v}.json")
            json.dump(dict(round=r, version=v + 1, date=str(datetime.date.today()), physics_declared=have, note=J["note"], frames=[dict(frame=int(a), state=c) for a, c in F]), open(p, "w"), indent=1)
    if write: json.dump(dict(date=str(datetime.date.today()), pad=PAD, physics_declared=have, ranges=R, counts=rep), open(KEYDIR + "exclusions.json", "w"), indent=1)
if __name__ == "__main__":
    if "--write" in __import__("sys").argv: raise SystemExit("lists are frozen since amendment i (rounds 1 and 3 merged)")
    main("--write" in sys.argv)
