"""v4 step 3: intersect the per-epoch source votes (v4_epochs.py) in the goggle frame. Per epoch and focus: D = streak - control
coverage over source positions (az, el, r about the globe centre), normalised by its own maximum, negatives -> 0.
AND = min over epochs (a source every epoch supports), SUM = mean. Peaks; bootstrap over lashes within each epoch on a local grid
around the AND peak; two-source test: best pair (s1, s2) maximising min_e max(Dn_e(s1), Dn_e(s2)) among the top-300 SUM sources.
usage: v4_combine.py [workers=4]"""
import sys, os, json, numpy as np, cv2
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geom_bn as G, v4_epochs as E
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = E.OUT; AZ, EL, RS = E.AZ, E.EL, E.RS

def load(f):
    M = {}; scan = {F0: E.get_scan(F0) for F0 in E.EPOCHS}
    for F0 in E.EPOCHS:
        p = f"{OUT}/vote_f{F0}_focus{int(f)}.npz"
        if os.path.exists(p): z = np.load(p, allow_pickle=False); M[F0] = dict(D=z["S"] - z["C"], Pl=z["Pl"], lid=z["lid"])
    return M, scan

def norm(D): return np.clip(D / max(D.max(), 1e-6), 0, None)

def angles(P):
    P = np.asarray(P, float); r = np.linalg.norm(P); a = np.degrees(np.arctan2(-P[0], -P[2])); e = np.degrees(np.arcsin(P[1] / r)); return float(a), float(e), float(r)

def boot_one(args):
    f, seed, ctr = args; rng = np.random.default_rng(seed); M, scan = load(f); la = np.arange(ctr[0] - 12, ctr[0] + 12.1, 3.0); le = np.arange(ctr[1] - 12, ctr[1] + 12.1, 3.0); Dn = []
    for F0, d in M.items():
        gm = np.clip(np.load(f"{OUT}/median_f{F0}.npy"), 0, 255).astype(np.uint8); m, ctrl, b = E.streak_sets(F0, scan[F0], gm); sco = E.Scorer(m, ctrl)
        ids = np.unique(d["lid"]); pick = rng.choice(ids, len(ids), replace=True); Pb = np.vstack([d["Pl"][d["lid"] == k] for k in pick])
        D = np.zeros((len(la), len(le), len(RS)))
        for i, a in enumerate(la):
            for j, e in enumerate(le):
                for k, r_ in enumerate(RS): s, c = sco(Pb, r_ * E.sdir(a, e)); D[i, j, k] = s - c
        Dn.append(D / max(d["D"].max(), 1e-6))
    A = np.min(np.clip(Dn, 0, None), 0); i, j, k = np.unravel_index(np.argmax(A), A.shape); return (float(la[i]), float(le[j]), float(RS[k]), float(A[i, j, k]))

def main(nw):
    res = {}; refs = {}
    for nm, Lp in G.LEDS.items(): refs[nm] = angles(Lp)
    refs["camera"] = angles(G.C)
    gl = json.load(open("D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN/led_solve/glint_led.json")); refs["medium_glint_LED"] = angles(np.array(gl["camside"]["led_mm"]) + 3.0 * G.Fw)
    for f in (70.0, 71.0):
        M, scan = load(f); Dn = {F0: norm(d["D"]) for F0, d in M.items()}; St = np.array(list(Dn.values())); AND = St.min(0); SUM = St.mean(0)
        i, j, k = np.unravel_index(np.argmax(AND), AND.shape); pk = (float(AZ[i]), float(EL[j]), float(RS[k]))
        A2 = AND.copy(); aa, ee = np.meshgrid(AZ, EL, indexing="ij"); A2[(np.abs(aa - AZ[i]) < 15) & (np.abs(ee - EL[j]) < 15)] = 0; i2, j2, k2 = np.unravel_index(np.argmax(A2), A2.shape)
        per_epoch = {str(F0): dict(at_and_peak=float(Dn[F0][i, j, k]), own_peak=[float(AZ[a]), float(EL[b_]), float(RS[c])]) for F0 in Dn for a, b_, c in [np.unravel_index(np.argmax(Dn[F0]), Dn[F0].shape)]}
        # two sources
        flat = SUM.ravel(); top = np.argsort(flat)[::-1][:300]; V = St.reshape(len(St), -1)[:, top]; best2 = (-1, None)
        for u in range(len(top)):
            sc = np.minimum.reduce(np.maximum(V[:, u:u + 1], V[:, u:]), axis=0) if False else np.min(np.maximum(V[:, [u]], V[:, u:]), 0); v = int(np.argmax(sc))
            if sc[v] > best2[0]: best2 = (float(sc[v]), (top[u], top[u + v]))
        idx = [np.unravel_index(t, AND.shape) for t in best2[1]]; pair = [(float(AZ[a]), float(EL[b_]), float(RS[c])) for a, b_, c in idx]
        with Pool(nw) as pool: boots = np.array(pool.map(boot_one, [(f, s, pk) for s in range(24)]))
        res[str(f)] = dict(epochs=list(Dn.keys()), and_peak=pk, and_peak_value=float(AND[i, j, k]), and_second=(float(AZ[i2]), float(EL[j2]), float(RS[k2])), and_second_value=float(A2[i2, j2, k2]),
                          sum_peak=[float(v) for v in (AZ[np.unravel_index(np.argmax(SUM), SUM.shape)[0]], EL[np.unravel_index(np.argmax(SUM), SUM.shape)[1]], RS[np.unravel_index(np.argmax(SUM), SUM.shape)[2]])],
                          per_epoch=per_epoch, two_source_best=dict(sources=pair, min_over_epochs=best2[0]),
                          bootstrap=dict(n=len(boots), mean=boots[:, :3].mean(0).tolist(), sd=boots[:, :3].std(0).tolist(), values=boots.tolist()),
                          maps=dict(AND=AND.round(3).tolist(), SUM=SUM.round(3).tolist()))
        print("focus", f, "AND peak", pk, "value %.2f" % AND[i, j, k], "2nd", res[str(f)]["and_second"], "%.2f" % A2[i2, j2, k2], "| boot sd az/el/r", boots[:, :3].std(0).round(1), "| two-source", pair, "%.2f" % best2[0], "| per epoch at peak", {k_: round(v["at_and_peak"], 2) for k_, v in per_epoch.items()}, flush=True)
    res["references_az_el_r"] = refs; res["grid"] = dict(az=AZ.tolist(), el=EL.tolist(), r=RS.tolist())
    json.dump(res, open(f"{OUT}/intersection.json", "w")); fig_(res)

def fig_(res):
    refs = res["references_az_el_r"]; fig, axs = plt.subplots(2, 3, figsize=(18, 10)); cols = plt.cm.tab10.colors
    for row, f in enumerate(("70.0", "71.0")):
        R = res[f]; pk = R["and_peak"]; k = list(RS).index(pk[2]); M, _ = load(float(f))
        ax = axs[row, 0]
        for c, (F0, d) in enumerate(M.items()):
            Dn = norm(d["D"])[:, :, k]; ax.contour(AZ, EL, Dn.T, levels=[0.5], colors=[cols[c]], linewidths=1.5); ax.plot([], [], color=cols[c], label=f"f{F0} (border@pupil {json.load(open(f'{OUT}/epoch_f{F0}.json'))['border_at_pupil']:.0f} px)")
        ax.set_title(f"focus {f[:2]}: each epoch's ridge (50 % of its max) at r = {pk[2]:.0f} mm", fontsize=9); ax.legend(fontsize=7)
        for c, (nm, key) in enumerate((("AND = min over epochs", "AND"), ("SUM = mean over epochs", "SUM"))):
            ax2 = axs[row, 1 + c]; A = np.array(R["maps"][key]); A2 = A.max(2) if True else A[:, :, k]; im = ax2.imshow(A2.T, origin="lower", extent=[AZ[0] - 1.5, AZ[-1] + 1.5, EL[0] - 1.5, EL[-1] + 1.5], cmap="magma", aspect="auto"); fig.colorbar(im, ax=ax2, shrink=0.8)
            ax2.set_title(f"focus {f[:2]}: {nm} (max over r)" + (f"\npeak az {pk[0]:+.0f} el {pk[1]:+.0f} r {pk[2]:.0f} mm, value {R['and_peak_value']:.2f}; boot sd az {R['bootstrap']['sd'][0]:.1f} el {R['bootstrap']['sd'][1]:.1f} r {R['bootstrap']['sd'][2]:.0f}" if key == "AND" else ""), fontsize=8)
            if key == "AND":
                bv = np.array(R["bootstrap"]["values"]); ax2.plot(bv[:, 0], bv[:, 1], "c.", ms=4); ax2.plot(pk[0], pk[1], "c+", ms=14, mew=2)
                for s_ in R["two_source_best"]["sources"]: ax2.plot(s_[0], s_[1], "gx", ms=10, mew=2)
        for ax_ in axs[row]:
            for nm, (a, e, r_) in refs.items():
                if -90 <= a <= 90: ax_.plot(a, e, "w^" if "nasal" in nm else ("wv" if "temporal" in nm else ("ws" if nm == "camera" else "wD")), ms=7, mec="k"); ax_.annotate(nm.replace("LED_", "rig LED "), (a, e), fontsize=6, color="k" if ax_ is axs[row, 0] else "w", xytext=(3, 3), textcoords="offset points")
            ax_.set_xlabel("source azimuth about the globe centre (deg, + nasal)"); ax_.set_ylabel("elevation (deg, + up)"); ax_.set_xlim(AZ[0], AZ[-1]); ax_.set_ylim(EL[0], EL[-1])
    fig.suptitle("Light-source intersection in the goggle frame: lid-borne streak epochs; green x = best TWO-source pair; cyan dots = bootstrap over lashes", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{OUT}/BN_v4_source_intersection.png", dpi=100)

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
