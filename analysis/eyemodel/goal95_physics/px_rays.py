"""Which streaks have NO traced lash on their shadow ray? For each streak point and light, the caster lies on the ray P -> L; seen by the camera this is a line in the
picture. A traced strand (centreline v2, 91) is a candidate caster if it crosses these lines for >= 60 % of the streak's points at distances s that vary smoothly
(rms < 0.7 mm about a line) and, with its own depth free, 0.3-12 mm. Same count for 300 displaced streaks (chance level)."""
from px_casters import *
J0 = json.load(open(OUT + "streaks_f531.json")); d = np.load(DA.LM + "goal95/centreline/casters_nasal_20261225_v2.npz", allow_pickle=True); Q = d["px_f531"]; O = d["observed"]; cf = d["confidence"]; AN = {a["strand"]: a["answer"] for a in json.load(open(DA.LM + "goal95/centreline/phone_review/answers_joined.json")) if a["strand"] is not None}; sg = np.linspace(.3, 12, 60); LS_ = {n: S[n] for n in ("LED_N_near", "LED_N_far", "T_mirror", "other_unit_N", "other_unit_T")}; DIR = unit(np.array([-.36, 1.])); NRM = np.array([DIR[1], -DIR[0]])
SEG = [(Q[j][:-1][O[j][:-1] & O[j][1:]], Q[j][1:][O[j][:-1] & O[j][1:]]) for j in range(len(Q))]
def cand(p, L):
    P = eye_hit(rays(p[:, 0], p[:, 1]), P531)[0]; X = P[:, None] + sg[None, :, None] * unit(L - P)[:, None]; q = proj(X); a, b = q[:, :-1], q[:, 1:]; out = []
    for j, (c, e) in enumerate(SEG):
        if len(c) == 0: continue
        r = (b - a)[:, :, None]; s = (e - c)[None, None]; w = c[None, None] - a[:, :, None]; den = r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]; den = np.where(np.abs(den) < 1e-9, np.nan, den); t = (w[..., 0] * s[..., 1] - w[..., 1] * s[..., 0]) / den; u = (w[..., 0] * r[..., 1] - w[..., 1] * r[..., 0]) / den; hit = (t >= 0) & (t < 1) & (u >= 0) & (u <= 1); h = hit.any((1, 2))
        if h.mean() < .6: continue
        i, k, _ = np.where(hit); _, f = np.unique(i, return_index=True); y = sg[k[f]]; x = i[f]; e_ = y - np.polyval(np.polyfit(x, y, 1), x); 
        if e_.std() < .7: out.append((j, round(float(y.mean()), 1), round(float(h.mean()), 2)))
    return out
rg = np.random.default_rng(3); RES = {}; print("strand (mean distance mm from eye, share of the streak covered, confidence, Valentin's label)")
for n, v in J0["streaks"].items():
    p = np.array(v["points"])[::2] - [235, 0]; RES[n] = {}
    for l, L in LS_.items(): c = cand(p, L); nu = [len(cand(p + rg.choice([-1, 1]) * rg.uniform(8, 40) * NRM + rg.uniform(-15, 15) * DIR, L)) for _ in range(60)]; RES[n][l] = dict(candidates=[dict(strand=int(j), dist_mm=s, cover=h, conf=int(cf[j]), label=AN.get(j)) for j, s, h in c], chance_mean=float(np.mean(nu)), chance_none=float(np.mean(np.array(nu) == 0))); print(n, "%-13s" % l, [(j, s, h, int(cf[j]), AN.get(j, "-")) for j, s, h in c], "| displaced: mean %.1f, none in %.0f%%" % (np.mean(nu), 100 * np.mean(np.array(nu) == 0)), flush=True)
json.dump(RES, open(OUT + "streak_ray_candidates.json", "w"), indent=1)
