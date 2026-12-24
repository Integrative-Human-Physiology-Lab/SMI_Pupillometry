"""BLINKS pass 5: contact sheets to check by eye (q8 cache frames = the pixels the detector saw; red tick = detected upper-lid
row per strip, green = open-lid border, blue = where the lids meet; text = openness mm and flags).
  sheets/random_<k>.png      random events, stratified by kind (seed 7)
  sheets/borderline_<k>.png  smallest partials, pupil nearly covered (the full/partial boundary), closed time near 1 s (long), lid_with_gaze,
                             constriction and no_eye episodes, s90border disagreements
  sheets/old_errors.png      the frames the old blinks.json got wrong (BN 41003 light, 13165 dark) + random old 'long' events
usage: python b5_sheets.py"""
import os, sys, json, glob, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b2_signals as B2
B = "D:/Komisaruk_Lab/Iris Study/BLINKS"; OUT = B + "/out"; SIG = B + "/signals"; SH = B + "/sheets"; os.makedirs(SH, exist_ok=True)
_cache = {}


def rec(key):
    if key not in _cache:
        m, Q, t = B2.load(key); s = np.load(SIG + "/" + key + ".npz", allow_pickle=True); z = np.load(OUT + "/" + key + ".npz")
        _cache.clear(); _cache[key] = (m, Q, t, s, z)
    return _cache[key]


def tile(key, g, label=""):
    m, Q, t, s, z = rec(key); g = int(np.clip(g, 0, len(t) - 1)); c = cv2.cvtColor(np.asarray(Q[g]), cv2.COLOR_GRAY2BGR)
    for k, o in enumerate(s["strip_offsets"]):
        x = int(s["xc"][g] + o)
        cv2.line(c, (x - 3, int(s["y_open"][k])), (x + 3, int(s["y_open"][k])), (0, 200, 0), 1)
        cv2.line(c, (x - 3, int(s["y_meet"][g, k])), (x + 3, int(s["y_meet"][g, k])), (255, 80, 0), 1)
        cv2.line(c, (x - 3, int(s["y_u"][g, k])), (x + 3, int(s["y_u"][g, k])), (0, 0, 255), 1)
    v = z["openness_mm"][g]; fl = int(z["flags"][g])
    txt = "%d %s %s" % (g, "%.1fmm" % v if np.isfinite(v) else "NaN", "".join(c_ for b, c_ in ((1, "D"), (2, "N"), (4, "B"), (8, "C")) if fl & b))
    cv2.putText(c, txt, (2, 10), 0, 0.33, (0, 255, 255), 1); cv2.putText(c, label, (2, 131), 0, 0.33, (0, 255, 255), 1)
    return c


def row(key, frames, head):
    T = [tile(key, g) for g in frames]
    h = np.zeros((135, 260, 3), np.uint8)
    for i, line in enumerate(head.split("|")): cv2.putText(h, line.strip(), (3, 14 + 15 * i), 0, 0.38, (255, 255, 255), 1)
    return np.hstack([h] + T)


def event_frames(e, nt=8):
    a, b = e["start_f"], e["end_f"]
    if e["kind"] == "long" or b - a > 40:      # onset, 3 inside, offset
        return [a - 2, a, a + 2, (a + b) // 2, b - 2, b, b + 2, b + 6][:nt]
    return list(np.unique(np.linspace(a - 2, b + 2, nt).round().astype(int)))[:nt] + [b + 2] * max(0, nt - len(np.unique(np.linspace(a - 2, b + 2, nt).round())))


def ehead(key, e):
    return "%s | %s %s d=%.2f min %.1fmm | dur %.0fms closed %.2fs | vC %.0f vO %.0f mm/s | pupil vis %.2f%s" % (
        key[:22], e["kind"], "(gaze)" if e["lid_with_gaze"] else "", e["depth"], e["min_mm"], 1000 * e["dur_s"], e["closed_s"],
        e["peak_close_mm_s"], e["peak_open_mm_s"], e["pupil_vis"] if e["pupil_vis"] == e["pupil_vis"] else -1, "")


def save(rows, name, per=10):
    W = max(r.shape[1] for r in rows); rows = [np.hstack([r, np.zeros((r.shape[0], W - r.shape[1], 3), np.uint8)]) for r in rows]
    for i in range(0, len(rows), per):
        cv2.imwrite("%s/%s_%d.png" % (SH, name, i // per + 1), np.vstack(rows[i:i + per]))


def main():
    R = {json.load(open(f))["key"]: json.load(open(f)) for f in sorted(glob.glob(OUT + "/*.json"))}
    rng = np.random.default_rng(7); allev = [(k, e) for k, r in R.items() for e in r["events"]]
    pick = []
    for kind, nk in (("full", 12), ("partial", 12), ("long", 6)):
        L = [x for x in allev if x[1]["kind"] == kind and not x[1]["lid_with_gaze"]]
        pick += [L[i] for i in rng.choice(len(L), min(nk, len(L)), replace=False)] if L else []
    pick.sort(key=lambda x: x[0]); save([row(k, event_frames(e), ehead(k, e)) for k, e in pick], "random")
    # borderline
    bl = []
    P = sorted([x for x in allev if x[1]["kind"] == "partial" and not x[1]["lid_with_gaze"]], key=lambda x: x[1]["depth"])[:6]
    bl += [("smallest partial", x) for x in P]
    F = [x for x in allev if x[1]["kind"] == "partial" and x[1]["pupil_vis"] == x[1]["pupil_vis"] and 0 < x[1]["pupil_vis"] <= 0.15]
    bl += [("pupil nearly covered (partial)", F[i]) for i in rng.choice(len(F), min(6, len(F)), replace=False)] if F else []
    Lg = [x for x in allev if 0.7 <= x[1]["closed_s"] <= 1.4]
    bl += [("closed near 1 s", Lg[i]) for i in rng.choice(len(Lg), min(5, len(Lg)), replace=False)] if Lg else []
    G = [x for x in allev if x[1]["lid_with_gaze"]]
    bl += [("lid with gaze", G[i]) for i in rng.choice(len(G), min(5, len(G)), replace=False)] if G else []
    rows = [row(k, event_frames(e), why + " | " + ehead(k, e)) for why, (k, e) in sorted(bl, key=lambda x: x[1][0])]
    for kind in ("constriction", "no_eye"):
        L = [(k, e) for k, r in R.items() for e in r[kind]]
        for i in (rng.choice(len(L), min(5, len(L)), replace=False) if L else []):
            k, e = L[i]; a, b = e["start_f"], e["end_f"]
            fr = [a - 30, a - 5, a, a + (b - a) // 4, (a + b) // 2, b - (b - a) // 4, b, b + 10]
            rows.append(row(k, fr, "%s | %s | %.1f-%.1f s%s" % (kind, k[:22], e["start_s"], e["end_s"], " | min ratio %.2f" % e["min_ratio"] if "min_ratio" in e else "")))
    save(rows, "borderline")
    # old detector errors (BN LEFT)
    k = [x for x in R if x.startswith("BN_070622_LEFT")]
    if k:
        k = k[0]; old = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec/blinks.json"))["events"]
        rows = [row(k, [40980, 41003, 41202, 41402, 41602, 41817, 41900, 42000], "old: light constriction | = long blink | now: flags C, no event"),
                row(k, [13020, 13034, 13048, 13150, 13165, 13280, 13511, 13642], "old: dark / goggle off | = long blink | now: D / N, no event"),
                row(k, [49380 + f for f in (13227, 13300, 13450, 13659, 13868, 14000, 14070, 14092)], "the 28-s closure | part-1 7:21-7:49 | now: one long event")]
        OL = [o for o in old if (o["steady"] or o["reopen_end"]) - o["start"] > 30]
        for i in rng.choice(len(OL), min(9, len(OL)), replace=False):
            o = OL[i]; a, b = o["start"], (o["steady"] or o["reopen_end"])
            rows.append(row(k, list(np.linspace(a, b, 8).round().astype(int)), "old 'long' %s %d-%d | %.1f s, depth %.2f | (frames: now)" % (o["kind"], a, b, (b - a) / 30, o["depth"])))
        save(rows, "old_errors", per=12)
    print("sheets written to", SH)


if __name__ == "__main__":
    main()
