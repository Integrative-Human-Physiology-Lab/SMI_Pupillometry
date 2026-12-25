"""Analysis fixed in PREREG.md. usage: rt_analyse.py <round name> [--answers DIR] [--early]
Reads rater_kit/rater_XX/answers.csv and the key; refuses to run before every rater is complete (one look only). Writes <round>/RESULTS.json."""
import os, sys, csv, json, glob, numpy as np
from rt_common import *
import warnings; import rt_stats as S
warnings.filterwarnings('ignore', 'Mean of empty|All-NaN|invalid value')
ID = ["lash", "shadow", "surface", "nothing", "cannot_tell"]; TRUE = ["lash", "shadow", "surface", "nothing", "near"]
def load(name, adir=None, early=False):
    K = json.load(open(f"{KEYDIR}{name}/key.json")); raters = sorted({v["rater"] for v in K["views"]}); uids = sorted(K["items"]); ix = {u: i for i, u in enumerate(uids)}; A = np.full((len(raters), len(uids), 2), -1); F = np.full(A.shape, "", object); bad = {}
    C = np.full(A.shape, np.nan)
    for r, rid in enumerate(raters):
        p = f"{adir or K.get('kit') or ROOT + name + '/rater_kit'}/{rid}/answers.csv"; q = {x["item"].strip(): x for x in csv.DictReader(open(p, encoding="utf-8-sig"))}; V = [v for v in K["views"] if v["rater"] == rid]; n = 0
        for v in V:
            x = q.get(v["item"], {}); a = (x.get("identity") or "").strip().lower()
            if a not in ID: n += 1; continue
            A[r, ix[v["uid"]], v["repeat"]] = ID.index(a); F[r, ix[v["uid"]], v["repeat"]] = (x.get("follows") or "").strip().lower(); c = (x.get("confidence") or "").strip(); C[r, ix[v["uid"]], v["repeat"]] = float(c) if c in "123" and c else np.nan
        if n: bad[rid] = f"{n} of {len(V)} answers missing or unreadable"
    if bad and not early: raise SystemExit(f"not complete, no look taken: {bad}")
    return K, raters, uids, A, F, C, bad
def boot_mean(X, forms, clu, B=4000, seed=3):
    rng = np.random.default_rng(seed); Wr, Wi = S.weights(rng, B, forms, clu); V = np.isfinite(X); num = np.einsum("br,ri,bi->b", Wr, np.where(V, X, 0), Wi); return num / np.maximum(np.einsum("br,ri,bi->b", Wr, V.astype(float), Wi), 1e-9)
def known(cls, meta, A, F, forms, clu):
    seen = A[:, :, 0] >= 0; out = {}; conf = {}
    for t in TRUE:
        k = np.array([m["known"] and m.get("gated", True) and c.replace("known_", "") == t for c, m in zip(cls, meta)])        # computer-made items ONLY: never a model call
        if not k.any(): continue
        a = A[:, k, 0]; X = np.where(a >= 0, a == TRUE.index(t), np.nan) if t != "near" else np.where(a >= 0, (a == 3) | (F[:, k, 0] == "no"), np.nan); ct = np.array([m["contrast"] for m, q in zip(meta, k) if q])
        f = lambda s: dict(n_items=int(s.sum()), accuracy=round(float(np.nanmean(X[:, s])), 3), lower95=round(float(np.quantile(boot_mean(X[:, s], forms, clu[k][s]), .05)), 3), majority_accuracy=round(float(np.mean(np.nanmean(X[:, s], 0) > .5)), 3)) if s.any() else None
        o = f(np.ones(k.sum(), bool)); o["usable"] = bool(o["accuracy"] >= .75 and o["lower95"] >= .60)
        if t not in ("nothing", "near"):
            o["contrast<5"], o["contrast>=5"] = f(ct < 5), f(ct >= 5); h = o["contrast>=5"]; o["usable_if_contrast>=5"] = bool(h and h["accuracy"] >= .75 and h["lower95"] >= .60)
        out[t] = o; conf[t] = {i: int((a == j).sum()) for j, i in enumerate(ID)}
    return out, conf
def main(name, adir=None, early=False):
    K, raters, uids, A, F, C, bad = load(name, adir, early); It = [K["items"][u] for u in uids]; cls = np.array([i["cls"] for i in It]); clu = np.array([i["clip"] for i in It]); con = np.array([i["contrast"] for i in It]); forms = np.array([next(v["form"] for v in K["views"] if v["rater"] == r) for r in raters])
    R = dict(round=name, raters=f"{len(raters)} independent AI raters", incomplete=bad, excluded=[], INTERIM=bool(early and bad)); a0 = A[:, :, 0]
    kn = np.array([i["known"] for i in It]); r0 = kn.all(); acc = np.array([1 if r0 else np.mean([a0[r, i] == TRUE.index(cls[i][6:]) for i in np.where(kn & (a0[r] >= 0))[0]]) for r in range(len(raters))])
    keep = acc * 8 >= 5 - 1e-6; R["excluded"] = [r for r, k in zip(raters, keep) if not k]
    R["known_truth"], R["confusion"] = known(cls, It, A, F, forms, clu); KT = R["known_truth"]; p0 = ROOT + "round0b/RESULTS.json"
    if not r0 and os.path.exists(p0): KT = json.load(open(p0))["known_truth"]; R["usable_types_from"] = "round 0b (planted into real frames)"
    p1 = ROOT + "round0c/RESULTS.json"                                              # amendment j: the motion sheet counts only if shadow, lash AND nothing pass with it
    if not r0 and os.path.exists(p1) and all(json.load(open(p1))["gate"].get(t) for t in ("lash", "nothing", "shadow")): KT = json.load(open(p1))["known_truth"]; R["usable_types_from"] = "round 0c (motion sheet)"
    ug = np.array([not i.get("gated", True) for i in It])
    if ug.any(): R["descriptive_not_gated"] = {f"{c} / {i}": {q: int((a0[:, (cls == c) & ug & (np.array([m.get("kind") for m in It]) == i)] == j).sum()) for j, q in enumerate(ID)} for c, i in sorted({(c, m["kind"]) for c, m, z in zip(cls, It, ug) if z})}
    mo = {}                                                                      # motion answers (round 0c on), descriptive
    for rid in raters:
        q = {x["item"].strip(): x for x in csv.DictReader(open(f"{adir or K.get('kit') or ROOT + name + '/rater_kit'}/{rid}/answers.csv", encoding="utf-8-sig"))}
        for v in K["views"]:
            if v["rater"] == rid and not v["repeat"] and q.get(v["item"], {}).get("motion"): i = K["items"][v["uid"]]; d = mo.setdefault(f"{i['cls']} / {i.get('kind')}", {}); m = q[v["item"]]["motion"].strip().lower(); d[m] = d.get(m, 0) + 1
    if mo: R["motion_answers"] = mo
    g = {k: v.get("usable") or v.get("usable_if_contrast>=5") for k, v in KT.items()}
    rp = A[:, :, 1] >= 0; R["repeats_same_answer"] = round(float((A[:, :, 0] == A[:, :, 1])[rp].mean()), 3); R["accuracy_per_rater"] = {r: round(float(np.nanmean([a0[i, j] == TRUE.index(cls[j].replace("known_", "")) if cls[j].replace("known_", "") != "near" else (a0[i, j] == 3 or F[i, j, 0] == "no") for j in np.where(kn & (a0[i] >= 0))[0]])), 3) for i, r in enumerate(raters)}
    if r0:
        R["alpha_identity"] = round(float(S.alpha_nominal(np.where(a0 >= 0, a0, np.nan))), 3); R["gate"] = {k: bool(v) for k, v in g.items()}
    elif keep.sum() < 3: R["VERDICT"] = "the raters cannot judge the model (fewer than 3 pass the known items)"
    else:
        def model_test(keep, ct_as=None):
            a, f = a0[keep], F[keep][:, :, 0]; L = np.where(a < 0, np.nan, ((a == 0) & np.isin(f, ["yes", "roughly"])).astype(float)); T = np.where(a < 0, np.nan, np.where(L == 1, 0, np.where(a == 1, 1, 2))); L[a == 4] = np.nan if ct_as is None else ct_as; T[a == 4] = np.nan if ct_as is None else 2
            use = np.isin(cls, ["lash", "miss"] + (["shadow"] if g.get("shadow") else []))
            for t in ("lash", "shadow"):
                if g.get(t) and not KT[t]["usable"]: use &= ~((cls == t) & (con < 5))
            m2 = (cls == "lash").astype(float); m3 = np.array([dict(lash=0, shadow=1).get(c, 2) for c in cls], float); ff = forms[keep]; o = {}
            for nm, Y, m in (("P1_lash_or_not", L, m2), ("P2_three_way", T, m3)):
                Y, m, cc, cl = Y[:, use], m[use], cls[use], clu[use]; d, am, ap = S.delta(Y, m, cc); b = S.boot_delta(Y, m, cc, ff, cl); al = S.alpha_nominal(Y); lo = float(np.nanquantile(b, .05))
                o[nm] = dict(n_items=int(use.sum()), alpha=round(float(al), 3), agreement_with_model=round(am, 3), agreement_between_raters=round(ap, 3), delta=round(d, 3), lower95=round(lo, 3), upper90=round(float(np.nanquantile(b, .90)), 3), lower98_3=round(float(np.nanquantile(b, .05 / 3)), 3), passed=bool(lo > -.10), judgeable=bool(al >= .40), by_class={c: [round(x, 3) for x in S.delta(Y[:, cc == c], m[cc == c], cc[cc == c])] for c in np.unique(cc)})
            d0, b = S.boot_rate_diff(L, cls == "lash", cls == "decoy", ff, clu); o["decoy_gate"] = dict(lash_answers_on_model_lashes=round(float(np.nanmean(L[:, cls == "lash"])), 3), on_decoys=round(float(np.nanmean(L[:, cls == "decoy"])), 3), difference=round(d0, 3), lower95=round(float(np.nanquantile(b, .05)), 3), passed=bool(np.nanquantile(b, .05) > .20)); return o, L
        o, L = model_test(keep); R["main"] = o; R["sensitivity_cannot_tell_as_no"] = model_test(keep, 0.)[0]; R["sensitivity_everybody"] = model_test(np.ones(len(raters), bool))[0] if not keep.all() else "nobody excluded"
        s = np.nanmean(L, 0); real = ~kn; M1 = cls == "lash"; maj = s > .5; R["against_majority"] = dict(sensitivity=round(float(M1[real & maj].mean()), 3), specificity=round(float((~M1)[real & ~maj].mean()), 3))
        R["lash_answers_by"] = {k: {v: {c: [round(float(np.nanmean(s[(cls == c) & (np.array([i.get(k) for i in It]) == v)])), 2), int(((cls == c) & (np.array([i.get(k) for i in It]) == v)).sum())] for c in ("lash", "shadow", "undetermined", "miss", "decoy") if ((cls == c) & (np.array([i.get(k) for i in It]) == v)).any()} for v in sorted({str(i.get(k)) for i in It if i.get(k)})} for k in ("region", "state")}
        def weighted(c):
            q = {}; [q.setdefault(i["stratum"], (i["stratum_size"], []))[1].append(x) for i, x in zip(It, s) if i["cls"] == c and np.isfinite(x)]; w = sum(n for n, _ in q.values()); return round(sum(n * np.mean(x) for n, x in q.values()) / w, 3) if w else None
        rd = np.array(list(K["ridge_counts"].values())); R["weighted_to_all_calls"] = {c: weighted(c) for c in ("lash", "shadow", "undetermined", "miss")}; R["ridge_lines"] = dict(all=int(rd[:, 0].sum()), without_model_curve=int(rd[:, 1].sum())); R["frames_without_answers"] = K["frames_without_answers"]
        P = o["P1_lash_or_not"]; ok = g.get("lash") and g.get("nothing") and P["judgeable"] and P["passed"] and o["decoy_gate"]["passed"]; R["judged"] = "lash calls, no-lash calls" + (", shadow calls" if g.get("shadow") else "; NOT the shadow calls (raters fail on known shadows)"); R["VERDICT"] = "independent AI raters agree with the model" if ok else "the raters cannot judge the model" if not (g.get("lash") and g.get("nothing") and P["judgeable"]) else "failed" if P["upper90"] < -.10 else "not shown"
    out = adir if adir and "_work/sim" in adir else ROOT + name; os.makedirs(out, exist_ok=True); json.dump(R, open(out + "/RESULTS.json", "w"), indent=1, default=str); return R
if __name__ == "__main__":
    a = sys.argv; print(json.dumps(main(a[1], a[a.index("--answers") + 1] if "--answers" in a else None, "--early" in a), indent=1, default=str))
