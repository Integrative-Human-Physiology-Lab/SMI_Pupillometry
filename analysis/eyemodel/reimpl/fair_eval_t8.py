"""COPY of LASH_MATCH/fullrec/code/fair_eval.py (the un-selected held-out test), unchanged except: (1) extra lights from the T8
re-implementations (karaoglu_result.json) are added to LIGHTS; (2) outputs go to BENCHMARK/T8_reimpl/karaoglu/ (nothing is
written into fullrec). Run with the repo .venv from this folder. Original docstring:
The un-selected held-out test (repo .venv): EVERY held-out shadow track that the light can produce from the reopening's own lash
tracks (caster + depth chosen by the steady anchor, <= 15 px) is scored, and ALL predictors are scored on exactly those point-frames:
own (light + own lash tracks), globe-fixed, lid-rigid. No lash model selects the points. Several lights. Writes fair_eval.json."""
import sys; sys.path.insert(0, 'D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec/code')
import json, numpy as np, fr_model as FM, motion as MO, geom_bn as G
OUTD = 'D:/Komisaruk_Lab/Iris Study/BENCHMARK/T8_reimpl/karaoglu'
OFF = 235; acc = set(json.load(open(FM.D + "/borders_checked.json"))["accepted"]); HO = []
for i in FM.REO:
    if i in acc and FM.REO[i]["split"] == "heldout":
        r = FM.Reo(i)
        if r.s.shape[1]: HO.append(r)
R = json.load(open(FM.D + "/model_result.json")); rr = 150.0
LIGHTS = {"train fit (fr_model, current)": np.array(R["light"]["xyz_goggle"]), "lash3d train fit (-8.4, +14.3)": rr * FM.sdir(-8.4, 14.3), "L Scratch fit (-1.0, +8.5)": rr * FM.sdir(-1.0, 8.5)}
KR = json.load(open(OUTD + "/karaoglu_result.json"))
for k, v in KR.items():
    if isinstance(v, dict) and "L_goggle_mm" in v and k.startswith("train"): LIGHTS["Karaoglu " + k.split(" | ")[1]] = np.array(v["L_goggle_mm"])
out = {}; KEY = {}
for name, L in LIGHTS.items():
    KEY[name] = {}
    E = {k: [] for k in ("own", "globe", "lid")}; mov = []; nsh = 0; nanc = 0; perr = {}
    for Rr in HO:
        Rr.set(); P = np.stack([Rr.shadow_of(Rr.caster3d(Rr.lam0 + o), L) for o in FM.DLAM[::2]]); s0 = Rr.s[Rr.il]; Pg, _ = G.globe_hit(s0[:, 0] - OFF, s0[:, 1]); er = {k: [] for k in E}
        for j in range(Rr.s.shape[1]):
            m = Rr.sval[:, j].copy(); m[Rr.il] = False
            if not m.any(): continue
            nsh += 1; dd = np.linalg.norm(P[:, Rr.il] - s0[j], axis=-1); dd = np.where(np.isfinite(dd) & Rr.cand[j][None], dd, np.inf); oi, kk = np.unravel_index(np.argmin(dd), dd.shape)
            if dd[oi, kk] > 15: continue
            nanc += 1; po = P[oi, :, kk] + (s0[j] - P[oi, Rr.il, kk]); mv = float(np.max(np.linalg.norm(Rr.s[m, j] - s0[j], axis=1)))
            for t in np.where(m)[0]:
                if not np.all(np.isfinite(po[t])): continue
                o = Rr.s[t, j]; pl = G.proj(Rr.lidpose(Pg[[j]], t, s0[[j], 0]))[0][0] + [OFF, 0]; pg = G.proj(MO._gpose(Pg[[j]], Rr.gpose[t], np.zeros(1, bool), np.zeros(3)))[0][0] + [OFF, 0]
                for k, v in (("own", po[t]), ("lid", pl), ("globe", pg)): er[k].append(float(np.linalg.norm(v - o)))
                KEY[name][(Rr.id, j, int(t))] = (er["own"][-1], er["globe"][-1], er["lid"][-1], mv)
                mov.append(mv)
        for k in E: E[k] += er[k]
        if er["own"]: perr[Rr.id] = {k: round(float(np.median(v)), 1) for k, v in er.items()} | dict(n=len(er["own"]))
    mov = np.array(mov); res = dict(shadow_tracks=nsh, anchored=nanc, point_frames=len(E["own"]))
    for k, v in E.items():
        v = np.array(v); res[k] = dict(median=float(np.median(v)), p75=float(np.percentile(v, 75)), p90=float(np.percentile(v, 90)), moving15_median=float(np.median(v[mov >= 15])))
    res["per_reopening"] = perr; out[name] = res
    print(name, {k: (res[k]["median"] if isinstance(res[k], dict) and "median" in res[k] else res[k]) for k in ("shadow_tracks", "anchored", "point_frames", "own", "globe", "lid")}, flush=True)
common = set.intersection(*[set(v) for v in KEY.values()]); inter = dict(n=len(common))
for name in LIGHTS: inter[name] = float(np.median([KEY[name][k][0] for k in common]))
first = list(LIGHTS)[0]; inter["globe"] = float(np.median([KEY[first][k][1] for k in common])); inter["lid"] = float(np.median([KEY[first][k][2] for k in common]))
inter["p90"] = {name: float(np.percentile([KEY[name][k][0] for k in common], 90)) for name in LIGHTS} | dict(globe=float(np.percentile([KEY[first][k][1] for k in common], 90)), lid=float(np.percentile([KEY[first][k][2] for k in common], 90)))
mv = [k for k in common if KEY[first][k][3] >= 15]; inter["moving15"] = dict(n=len(mv), **{name: float(np.median([KEY[name][k][0] for k in mv])) for name in LIGHTS}, globe=float(np.median([KEY[first][k][1] for k in mv])), lid=float(np.median([KEY[first][k][2] for k in mv])))
out["common_to_all_lights"] = inter
import pickle; pickle.dump(dict(keys=sorted(common), errors={name: {k: KEY[name][k] for k in common} for name in LIGHTS}), open(OUTD + "/fair_pointset_t8.pkl", "wb")); print("COMMON:", json.dumps(inter), flush=True)
json.dump(out, open(OUTD + "/fair_eval_t8.json", "w"), indent=1)
