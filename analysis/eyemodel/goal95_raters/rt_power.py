"""How many raters and items? Monte Carlo of the primary test (two-way bootstrap, margin 0.10, one-sided 5 %). No model answers and no
study data are used. A form = one rater's set: 14 model-lash, 8 model-shadow, 8 no-lash ridge items (the three claim classes).
Rater = consensus truth seen through item clarity + own bias + 3 % lapses. usage: rt_power.py  -> power.json"""
import sys, json, numpy as np
from concurrent.futures import ProcessPoolExecutor
import rt_stats as S
NPER = (14, 8, 8); MARGIN = .10
def sim(args):
    forms, per, clar, kind, err, n, seed = args; rng = np.random.default_rng(seed); ok = []; D = []; A = []
    for _ in range(n):
        cls = np.tile(np.repeat([0, 1, 2], NPER), forms); I = len(cls); fr_of = np.repeat(np.arange(forms), sum(NPER)); clu = rng.integers(0, 18, I) + 18 * fr_of
        ce = rng.normal(0, .5, clu.max() + 1)[clu]; t = np.where(cls == 0, rng.random(I) < .8, rng.random(I) < .15).astype(int)      # consensus truth
        a = np.abs(rng.normal(clar, 1.0, I)) + ce; R = forms * per; f = np.repeat(np.arange(forms), per); b = rng.normal(0, .5, R)
        p = 1 / (1 + np.exp(-((2 * t - 1) * a)[None] - b[:, None])); p = .97 * p + .015; Y = (rng.random((R, I)) < p).astype(float); Y[f[:, None] != fr_of[None]] = np.nan; Y[rng.random((R, I)) < .06] = np.nan
        # the model's call IS its class (lash = 1, else 0); re-draw truth so that the model is wrong at the wanted rate
        call = (cls == 0).astype(int)
        if kind == "rater":   q = 1 / (1 + np.exp(-(a))); wrong = rng.random(I) > q          # the model errs like one more rater
        else:                 wrong = rng.random(I) < err                                   # errors unrelated to difficulty
        t = np.where(wrong, 1 - call, call); p = 1 / (1 + np.exp(-((2 * t - 1) * a)[None] - b[:, None])); p = .97 * p + .015
        Yn = (rng.random((R, I)) < p).astype(float); Y = np.where(np.isfinite(Y), Yn, np.nan)
        d = S.boot_delta(Y, call, cls, f, clu, 400, int(rng.integers(1 << 30))); ok.append(np.nanquantile(d, .05) > -MARGIN); D.append(S.delta(Y, call, cls)[0]); A.append(S.alpha_nominal(Y))
    return dict(forms=forms, raters=forms * per, clarity=clar, model=kind, err=err, passes=float(np.mean(ok)), delta=float(np.mean(D)), sd=float(np.std(D)), alpha=float(np.mean(A)))
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400; J = []
    for forms, per in ((3, 5), (4, 5), (4, 6), (5, 5), (6, 5)):
        for clar in (1.6, 2.6):
            for kind, err in (("rater", 0), ("indep", .05), ("indep", .10), ("indep", .15), ("indep", .20), ("indep", .25), ("indep", .30)): J.append((forms, per, clar, kind, err, n, len(J)))
    with ProcessPoolExecutor(2) as ex: out = list(ex.map(sim, J))
    json.dump(dict(note=__doc__, margin=MARGIN, n_sim=n, rows=out), open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/raters/power.json", "w"), indent=1)
    for o in out: print("forms %(forms)d raters %(raters)2d clarity %(clarity).1f alpha %(alpha).2f %(model)-6s err %(err).2f  delta %(delta)+.3f sd %(sd).3f  pass %(passes).2f" % o)
