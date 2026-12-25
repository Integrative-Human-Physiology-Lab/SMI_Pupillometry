"""Scores of px_dir tables. power: synthetic truths on three backgrounds (no real score is printed). real: ONE look, rules in goal95/physics/PREREG_light_direction.md."""
import warnings; warnings.filterwarnings("ignore")
import sys; ARG = sys.argv[1]; sys.argv = ["x"]; from px_dir import *
def tstat(A_, B_, yy, names):
    T = np.array([score(A_[v], B_[v], yy)[0] for v in range(len(names))]); sh = [i for i, n in enumerate(names) if n.startswith("lash")]; ts = [i for i, n in enumerate(names) if n.startswith("time")]; return T, (1 + (T[sh] >= T[0]).sum()) / (1 + len(sh)), (1 + (T[ts] >= T[0]).sum()) / (1 + len(ts)), T[-1]
def azel(n, c0): v = unit(LGF[n] - c0); return np.degrees(np.arctan2(-v[0], -v[2])), np.degrees(np.arcsin(v[1]))
if ARG == "power":
    HO.frame0(); c0, ang = dirs(); SFX = os.environ.get("SFX", ""); z = np.load(DAT + f"dir_tables_power{SFX}.npz"); A_, B_, YY, names, Y = z["A"], z["B"], z["YY"], list(z["names"]), list(z["Y"]); TRU = truths(); LN = list(LGF); nh = len(HG); tot = YY.sum(0); LV = (0., .1, .15, .25, .35, .5, .7); rows = []
    for bi, bg in enumerate(("negated", "updown", "quiet")):
        for ti, t in enumerate(TRU):
            j = 3 + ti; k = np.sqrt(tot[bi, bi] / tot[j, j])
            for s in LV:
                if s == 0 and ti: continue
                a = A_[..., bi] + s * k * A_[..., j]; yy = YY[:, bi, bi] + 2 * s * k * YY[:, bi, j] + (s * k) ** 2 * YY[:, j, j]; T, p, pt, mi = tstat(a, B_, yy, names); jb = score(a[0], B_[0], yy)[1]; n = LN[jb // nh]; e1, e2 = azel(n, c0), ang(t["L"]); hh = [float(hmap(u, HG[jb % nh])[0] - np.clip(hmap(u, t["h"]) + (.8 if SFX else .4) * np.sqrt(2 / 12) * np.cos((u * 13) @ t["w"].T + t["ph"]).sum(1), .2, 10)[0]) for u in (unit(shell(im2("b", 50009, l)[-1:], 3., TG["b"]) - TG["b"]) for l in ("K1", "K2", "K3", "N4"))]
                rows.append(dict(bg=bg, t=ti, s=s, T=T[0], p=p, pt=pt, mir=bool(T[0] > mi), err=angd(n, t["L"], c0), daz=e1[0] - e2[0], delv=e1[1] - e2[1], light=n, h=float(np.median(np.abs(hh)))))
    json.dump(rows, open(OUT + f"dir_power{SFX}.json", "w")); print("PASS = held-out skill > 0, above 95 % of 40 lash shuffles, above all 8 time shifts and above the mirrored lights")
    for bg in ("negated", "updown", "quiet"):
        r0 = [r for r in rows if r["bg"] == bg and r["s"] == 0][0]; print(bg, "| nothing planted: skill %.4f p %.2f time %.2f chosen %s" % (r0["T"], r0["p"], r0["pt"], r0["light"]))
        for s in LV[1:]:
            q = [r for r in rows if r["bg"] == bg and r["s"] == s]; ok = [r["T"] > 0 and r["p"] <= .05 and r["pt"] <= .112 and r["mir"] for r in q]; print("   s %.2f PASS %3.0f%%  light error deg median %.0f, 80 %% %.0f; among passes %s | signed az %.0f el %.0f | height error mm %.2f" % (s, 100 * np.mean(ok), np.median([r["err"] for r in q]), np.percentile([r["err"] for r in q], 80), "%.0f" % np.median([r["err"] for r, o in zip(q, ok) if o]) if any(ok) else "-", np.median([r["daz"] for r in q]), np.median([r["delv"] for r in q]), np.median([r["h"] for r in q])))
if ARG == "real":
    assert os.path.exists(OUT + "PREREG_light_direction.md") and not os.path.exists(OUT + "dir_real.json"), "one look only"
    HO.frame0(); c0, ang = dirs(); z = np.load(DAT + "dir_tables_real.npz"); a, B_, names = z["A"][..., 0], z["B"], list(z["names"]); yy = z["YY"][:, 0, 0]; T, p, pt, mi = tstat(a, B_, yy, names); sk, jb, jf, gf = score(a[0], B_[0], yy); LN = list(LGF); nh = len(HG); res = dict(skill=T[0], p_lash_shuffle=p, p_time_shift=pt, skill_mirrored=mi, skill_shuffles=T[1:1 + NSH].tolist(), skill_time=T[1 + NSH:-1].tolist(), chosen=LN[jb // nh], chosen_per_fold=[LN[j // nh] for j in jf], skill_per_fold=gf.tolist())
    res["PASS"] = bool(T[0] > 0 and p <= .05 and pt <= .112 and T[0] > mi); s = np.where(a[0].sum(1) > 0, a[0].sum(1) ** 2 / B_[0].sum(1), 0) / yy.sum(); res["best_fit_share_per_light"] = {n: float(s[i * nh:(i + 1) * nh].max()) for i, n in enumerate(LN)}; rg = np.random.default_rng(0); bt = []
    for _ in range(500): f = rg.integers(0, a.shape[2], a.shape[2]); u, v = a[0][:, f].sum(1), B_[0][:, f].sum(1); bt.append(LN[int(np.where(u > 0, u * u / np.maximum(v, 1e-6), 0).argmax()) // nh])
    import collections; res["bootstrap_lights"] = collections.Counter(bt).most_common(8); json.dump(res, open(OUT + "dir_real.json", "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k not in ("best_fit_share_per_light",)}, indent=0)); print(sorted(((round(v, 4), k) for k, v in res["best_fit_share_per_light"].items()), reverse=True)[:12]); print({k: round(res["best_fit_share_per_light"][k], 4) for k in PHY})
