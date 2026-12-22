"""v5 step 3-4: intersect the per-epoch source votes of v5_epochs.py (all clips) in the goggle frame, as v4_combine.py
(normalised maps, AND = min, SUM = mean, two-source test, bootstrap over lashes), plus the ridge of every epoch and the
pairwise ridge crossing angles; and the per-clip SUGGESTED PAIRS for the GUI (full-frame px, the clip's own frame numbers):
lash points whose shadow, cast from the AND-peak source (focus 70; focus-71 pairs under "pairs_focus71"), lands within 3 px of
that epoch's lid-borne streak mask; at most 4 pairs per lash. usage: v5_combine.py epochs.json [workers=4]"""
import sys, os, json, numpy as np, cv2
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geom_bn as G, v4_epochs as E4, v5_epochs as E5, coords as K
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = E4.OUT; AZ, EL, RS = E4.AZ, E4.EL, E4.RS
def norm(D): return np.clip(D / max(D.max(), 1e-6), 0, None)
def load(items, f):
    M = {}
    for clip, F0 in items:
        k = E5.key(clip, F0); p = f"{OUT}/{k}_vote_focus{int(f)}.npz"
        if os.path.exists(p): z = np.load(p, allow_pickle=False); M[(clip, F0)] = dict(D=z["S"] - z["C"], Pl=z["Pl"], lid=z["lid"], qs=z["qs"], ep=json.load(open(f"{OUT}/{k}_epoch.json")))
    return M
def ridge(Dn):
    S2 = Dn.max(2); rows = []
    for i, a in enumerate(AZ):
        j = np.argmax(S2[i])
        if S2[i, j] > 0.5: rows.append((a, EL[j], S2[i, j]))
    if len(rows) < 3: return None
    R = np.array(rows); c = np.polyfit(R[:, 0], R[:, 1], 1, w=R[:, 2]); return dict(slope=float(c[0]), el0=float(c[1]), az_span=[float(R[:, 0].min()), float(R[:, 0].max())], rms=float(np.sqrt(np.mean((R[:, 1] - np.polyval(c, R[:, 0])) ** 2))))
def boot_one(args):
    items, f, seed, ctr = args; rng = np.random.default_rng(seed); M = load(items, f); la = np.arange(ctr[0] - 12, ctr[0] + 12.1, 3.0); le = np.arange(ctr[1] - 12, ctr[1] + 12.1, 3.0); Dn = []
    for (clip, F0), d in M.items():
        k = E5.key(clip, F0); G.DEFAULT_GAZE = tuple(d["ep"]["gaze_deg"]); Tv = np.array(d["ep"]["eye_translation_mm"]); G.set_eye_translation(Tv); sco = E4.Scorer(np.load(f"{OUT}/{k}_mask.npy"), np.load(f"{OUT}/{k}_ctrl.npy"))
        ids = np.unique(d["lid"]); pick = rng.choice(ids, len(ids), replace=True); Pb = np.vstack([d["Pl"][d["lid"] == q] for q in pick]); D = np.zeros((len(la), len(le), len(RS)))
        for i, a in enumerate(la):
            for j, e in enumerate(le):
                for kk, r_ in enumerate(RS): s, c = sco(Pb, r_ * E4.sdir(a, e) - Tv); D[i, j, kk] = s - c
        Dn.append(D / max(d["D"].max(), 1e-6))
    A = np.min(np.clip(Dn, 0, None), 0); i, j, kk = np.unravel_index(np.argmax(A), A.shape); return (float(la[i]), float(le[j]), float(RS[kk]), float(A[i, j, kk]))
def suggested(M, src_by_focus):
    per_clip = {}
    for (clip, F0), d in M[70.0].items():
        k = E5.key(clip, F0); G.DEFAULT_GAZE = tuple(d["ep"]["gaze_deg"]); Tv = np.array(d["ep"]["eye_translation_mm"]); G.set_eye_translation(Tv); mask = np.load(f"{OUT}/{k}_mask.npy"); Dt = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
        off = K.picture_offset(f"{E5.CLIPDIR}/{clip}.mp4"); entry = per_clip.setdefault(clip, dict(pairs={}, pairs_focus71={}))
        for f, field in ((70.0, "pairs"), (71.0, "pairs_focus71")):
            if (clip, F0) not in M[f]: continue
            dd = M[f][(clip, F0)]; L = np.array(src_by_focus[f][2]) * E4.sdir(*src_by_focus[f][:2]) - Tv; Q = E4.cast_pt(dd["Pl"], L); per = {}
            for q, Qq, li in zip(dd["qs"], Q, dd["lid"]):
                if not np.all(np.isfinite(Qq)): continue
                s, _ = G.proj(Qq); si = np.round(s).astype(int)
                if 0 <= si[0] < 1451 and 0 <= si[1] < 1080 and Dt[si[1], si[0]] <= 3: per.setdefault(int(li), []).append([float(q[0]), float(q[1]), float(s[0]), float(s[1])])
            prs = [p for v in per.values() for p in v[::max(len(v) // 4, 1)][:4]]
            if prs: entry[field][str(F0)] = K.pic_to_full(prs, off)
    for clip, e in per_clip.items():
        off = K.picture_offset(f"{E5.CLIPDIR}/{clip}.mp4")
        json.dump(dict(clip=clip, video=f"{E5.CLIPDIR}/{clip}.mp4", coords="full_frame_px", picture_offset_xy=list(off), frames="the clip's own frame numbers (sequential read from 0)",
                       source_focus70_az_el_r=src_by_focus[70.0], source_focus71_az_el_r=src_by_focus[71.0],
                       note="SUGGESTED (not clicked) lash->shadow pairs [lx, ly, sx, sy]: lash points whose shadow cast from the multi-epoch AND-peak source lands within 3 px of the epoch's lid-borne streak mask; at most 4 per lash; for Valentin to accept/reject in the GUI",
                       pairs=e["pairs"], pairs_focus71=e["pairs_focus71"]), open(f"{OUT}/suggested_pairs_{clip}.json", "w"), indent=1)
        print("suggested pairs", clip[38:], {f: len(v) for f, v in e["pairs"].items()})
def main(items, nw):
    res = {}; M = {}; srcs = {}
    for f in (70.0, 71.0):
        M[f] = load(items, f); keys = list(M[f]); Dn = {k_: norm(M[f][k_]["D"]) for k_ in keys}; St = np.array([Dn[k_] for k_ in keys]); AND = St.min(0); SUM = St.mean(0)
        i, j, kk = np.unravel_index(np.argmax(AND), AND.shape); pk = (float(AZ[i]), float(EL[j]), float(RS[kk])); srcs[f] = pk
        rid = {f"{c[38:]}:{F0}": ridge(Dn[(c, F0)]) for c, F0 in keys}
        sl = [v["slope"] for v in rid.values() if v]; cross = float(np.degrees(np.ptp(np.arctan(sl)))) if sl else None
        flat = SUM.ravel(); top = np.argsort(flat)[::-1][:300]; V = St.reshape(len(St), -1)[:, top]; best2 = (-1, None)
        for u in range(len(top)):
            sc = np.min(np.maximum(V[:, [u]], V[:, u:]), 0); v = int(np.argmax(sc))
            if sc[v] > best2[0]: best2 = (float(sc[v]), (top[u], top[u + v]))
        pair = [(float(AZ[a]), float(EL[b_]), float(RS[c])) for a, b_, c in [np.unravel_index(t, AND.shape) for t in best2[1]]]
        with Pool(nw) as pool: boots = np.array(pool.map(boot_one, [(items, f, s, pk) for s in range(20)]))
        res[str(f)] = dict(epochs=[f"{c}:{F0}" for c, F0 in keys], and_peak=pk, and_value=float(AND[i, j, kk]), per_epoch_at_peak={f"{c[38:]}:{F0}": float(Dn[(c, F0)][i, j, kk]) for c, F0 in keys},
                          ridges=rid, max_ridge_angle_difference_deg=cross, two_source=dict(sources=pair, min_over_epochs=best2[0]),
                          bootstrap=dict(mean=boots[:, :3].mean(0).tolist(), sd=boots[:, :3].std(0).tolist(), values=boots.tolist()), maps=dict(AND=AND.round(3).tolist(), SUM=SUM.round(3).tolist()))
        print("focus", f, "AND peak", pk, "%.2f" % AND[i, j, kk], "boot sd", boots[:, :3].std(0).round(1), "two-source", pair, "%.2f" % best2[0], "ridge angle spread %.1f deg" % (cross or -1), flush=True)
        for nm, v in rid.items(): print("   ridge", nm, v)
    refs = {nm: [float(v) for v in (np.degrees(np.arctan2(-L[0], -L[2])), np.degrees(np.arcsin(L[1] / np.linalg.norm(L))), np.linalg.norm(L))] for nm, L in G.LEDS.items()}
    refs["camera"] = [float(np.degrees(np.arctan2(-G.C[0], -G.C[2]))), float(np.degrees(np.arcsin(G.C[1] / np.linalg.norm(G.C)))), float(np.linalg.norm(G.C))]
    res["references_az_el_r"] = refs; res["grid"] = dict(az=AZ.tolist(), el=EL.tolist(), r=RS.tolist()); json.dump(res, open(f"{OUT}/v5_intersection.json", "w"))
    suggested(M, srcs); fig(res, M)
def fig(res, M):
    refs = res["references_az_el_r"]; fig_, axs = plt.subplots(2, 2, figsize=(15, 10)); cols = plt.cm.tab20.colors
    for row, f in enumerate((70.0, 71.0)):
        R = res[str(f)]; pk = R["and_peak"]; ax = axs[row, 0]
        for c, ((clip, F0), d) in enumerate(M[f].items()):
            Dn = norm(d["D"]).max(2); ax.contour(AZ, EL, Dn.T, levels=[0.6], colors=[cols[c % 20]], linewidths=1.3); g = d["ep"]["gaze_deg"]
            ax.plot([], [], color=cols[c % 20], label=f"{clip[41:]} f{F0} gaze ({g[0]:+.1f},{g[1]:+.1f}) border {d['ep']['border_at_pupil']:.0f}")
        ax.legend(fontsize=5.5, loc="lower left", ncol=2); ax.set_title(f"focus {f:.0f}: every epoch's ridge (60 % of its own max, max over r)", fontsize=9)
        ax2 = axs[row, 1]; A = np.array(R["maps"]["AND"]).max(2); im = ax2.imshow(A.T, origin="lower", extent=[AZ[0] - 1.5, AZ[-1] + 1.5, EL[0] - 1.5, EL[-1] + 1.5], cmap="magma", aspect="auto"); fig_.colorbar(im, ax=ax2, shrink=0.8)
        bv = np.array(R["bootstrap"]["values"]); ax2.plot(bv[:, 0], bv[:, 1], "c.", ms=4); ax2.plot(pk[0], pk[1], "c+", ms=14, mew=2)
        for s_ in R["two_source"]["sources"]: ax2.plot(s_[0], s_[1], "gx", ms=10, mew=2)
        ax2.set_title(f"focus {f:.0f}: AND over {len(M[f])} epochs; peak az {pk[0]:+.0f} el {pk[1]:+.0f} r {pk[2]:.0f} (value {R['and_value']:.2f}); boot sd {R['bootstrap']['sd'][0]:.1f}/{R['bootstrap']['sd'][1]:.1f} deg; ridge-angle spread {R['max_ridge_angle_difference_deg']:.0f} deg", fontsize=8)
        for a_ in (ax, ax2):
            for nm, (a, e, r_) in refs.items():
                if -90 <= a <= 90: a_.plot(a, e, "^" if "nasal" in nm else ("v" if "temporal" in nm else "s"), color="w" if a_ is ax2 else "k", ms=7); a_.annotate(nm, (a, e), fontsize=6, color="w" if a_ is ax2 else "k", xytext=(3, 3), textcoords="offset points")
            a_.set_xlim(AZ[0], AZ[-1]); a_.set_ylim(EL[0], EL[-1]); a_.set_xlabel("source azimuth about the globe centre (deg, + nasal)"); a_.set_ylabel("elevation (deg, + up)")
    fig_.suptitle("v5: light-source ridges across BN_070622 LEFT clips/epochs in the goggle frame (green x: best two-source pair; cyan: bootstrap)", fontsize=10)
    fig_.tight_layout(); fig_.savefig(f"{OUT}/BN_v5_source_intersection.png", dpi=100)
if __name__ == "__main__":
    main([tuple(x) for x in json.load(open(sys.argv[1]))], int(sys.argv[2]) if len(sys.argv) > 2 else 4)
