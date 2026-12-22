"""ABC round summary: accepted fraction (best 25 %) -> posterior median / range per parameter vs prior; per-statistic-group
distance contributions for the best draw (which observables drive the misfit). usage: lash_abc_summary.py abc_dir"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); import lash_stats as LS
D = sys.argv[1]; R = json.load(open(f"{D}/abc.json")); real = json.load(open(f"{D}/real_stats.json"))
R = sorted(R, key=lambda r: r["dist"]); acc = R[:max(3, len(R) // 4)]
PRI = dict(dens=(0.5, 1.6), lenS=(0.7, 1.3), takeoff=(-20, 25), curl=(-20, 30), yawS=(0.3, 1.8), hangS=(0, 2.5), band=(0.3, 2.0), jit=(3, 15))
out = [f"# ABC round: {len(R)} draws, accepted {len(acc)} (distance {acc[0]['dist']:.2f} .. {acc[-1]['dist']:.2f}; all draws {R[0]['dist']:.2f} .. {R[-1]['dist']:.2f})", "",
       "| parameter | prior | accepted median | accepted range | narrowed? |", "|---|---|---|---|---|"]
for k, (lo, hi) in PRI.items():
    v = np.array([a["theta"][k] for a in acc]); w = (v.max() - v.min()) / (hi - lo)
    out.append(f"| {k} | {lo} .. {hi} | {np.median(v):.2f} | {v.min():.2f} .. {v.max():.2f} | {'yes' if w < 0.5 else 'no'} ({100 * w:.0f} % of prior) |")
FD = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN/frames"; best = acc[0]["k"]; groups = dict(lash_cov=5, lash_ori=6, lash_height=5, shadow_hf=5, shadow_dark=5)
RV = np.array([LS.vec(real[f]) for f in real]); sd = np.maximum(np.nanstd(RV, 0), np.r_[[0.02] * 5, [0.03] * 6, [0.02] * 5, [0.005] * 5, [0.02] * 5])
contrib = {g: [] for g in groups}
for f in real:
    z = np.load(f"{FD}/f{int(f):05d}.npz", allow_pickle=False); _, _, dm = LS._prep_real(z)
    for sd_dir in sorted(os.listdir(f"{D}/draw{best:03d}")):
        if not sd_dir.startswith("seed"): continue
        m = LS.model_stats(f"{D}/draw{best:03d}/{sd_dir}", int(f), z["lid"], z["pupil_carried"], 391.0, 66.8, dm); d = ((LS.vec(m) - LS.vec(real[f])) / sd) ** 2; i = 0
        for g, n in groups.items(): contrib[g].append(np.nanmean(d[i:i + n])); i += n
out += ["", f"best draw {best}: mean standardised squared error per statistic group: " + ", ".join(f"{g} {np.mean(v):.1f}" for g, v in contrib.items())]
open(f"{D}/summary.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))
