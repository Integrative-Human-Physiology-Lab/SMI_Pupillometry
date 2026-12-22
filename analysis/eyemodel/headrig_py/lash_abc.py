"""First ABC (rejection) round for BN's upper-lash population: Latin-hypercube draws of the 8 LASH parameters (only these
are free; eye pose, lids, LEDs, eye, DOF are fixed measured inputs), each rendered by the Unity job lash_multiframe on the
high-confidence frames x several seeds, summary statistics (lash_stats.py) compared with the real frames; distance =
mean over frames and seeds of the standardised squared differences per statistic (scale = the real across-frame SD,
floored). Accept the best 25 %% -> posterior ranges. usage: lash_abc.py n_draws seeds out_dir"""
import sys, os, json, time, numpy as np
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry"); sys.path.insert(0, os.path.dirname(__file__))
from analysis.eyemodel import server_client as sc
import lash_stats as LS
N = int(sys.argv[1]); SEEDS = [int(v) for v in sys.argv[2].split(",")]; OUT = sys.argv[3]; os.makedirs(OUT, exist_ok=True)
FD = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN/frames"; FR = [200, 305, 311, 313, 400, 440, 480, 774]; FOCUS = float(os.environ.get("LASH_FOCUS", "69"))
base = json.load(open("D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN/test_input.json")); base["frames"] = [f for f in base["frames"] if f["frame"] in FR]
PX = base["pxPerMm"]; LIMB = 391.0
PRI = dict(dens=(0.5, 1.6), lenS=(0.7, 1.3), takeoff=(-20, 25), curl=(-20, 30), yawS=(0.3, 1.8), hangS=(0, 2.5), band=(0.3, 2.0), jit=(3, 15))
B = dict(density=[5, 6, 6.5, 6, 5], length=[7, 8.5, 9, 8.5, 7], takeoff=[10] * 5, curl=[35, 35, 35, 30, 20], yaw=[-25, -10, 0, 10, 25], hang=[0.05, 0, 0, 0.1, 0.15])
def params(t):
    return dict(density=[v * t["dens"] for v in B["density"]], length=[v * t["lenS"] for v in B["length"]], takeoff=[v + t["takeoff"] for v in B["takeoff"]],
                curl=[v + t["curl"] for v in B["curl"]], yaw=[v * t["yawS"] for v in B["yaw"]], hangFrac=[min(1, v * t["hangS"]) for v in B["hang"]],
                bandDepthMm=t["band"], angleJitterDeg=t["jit"])
# real statistics (once)
meta = {}; real = {}
for f in FR:
    z = np.load(f"{FD}/f{f:05d}.npz", allow_pickle=False); lid = z["lid"]; pc = z["pupil_carried"]; meta[f] = (lid, pc)
    real[f] = LS.real_stats(f"{FD}/f{f:05d}.npz", lid, pc, LIMB, PX)
RV = np.array([LS.vec(real[f]) for f in FR]); sd = np.maximum(np.nanstd(RV, 0), np.r_[[0.02] * 5, [0.03] * 6, [0.02] * 5, [0.005] * 5, [0.02] * 5])
json.dump({str(f): real[f] for f in FR}, open(f"{OUT}/real_stats.json", "w"))
# lid pose per frame fitted ONCE (squint grid + weight; independent of the lash parameters) and then fixed for every draw
pj = dict(base); pj["seeds"] = [0]; pj["outDir"] = f"{OUT}/pose"; pj["focusMm"] = FOCUS; sc.submit("lash_multiframe", pj, timeout_s=3000)
P = {j["frame"]: j for j in json.load(open(f"{OUT}/pose/frames.json"))}
for f in base["frames"]: f["squint"] = float(P[f["frame"]]["squint"]); f["weight"] = float(P[f["frame"]]["lidWeight"])
json.dump(P, open(f"{OUT}/pose_fit.json", "w"), indent=1)
rng = np.random.default_rng(7); keys = list(PRI); lhs = (np.argsort(rng.random((N, len(keys))), 0) + rng.random((N, len(keys)))) / N
res = []
for k in range(N):
    t = {kk: PRI[kk][0] + lhs[k, j] * (PRI[kk][1] - PRI[kk][0]) for j, kk in enumerate(keys)}
    job = dict(base); job.update(params(t)); job["seeds"] = SEEDS; job["focusMm"] = FOCUS; job["outDir"] = f"{OUT}/draw{k:03d}"
    t0 = time.time()
    try: sc.submit("lash_multiframe", job, timeout_s=3000)
    except Exception as e: print("FAIL", k, e, flush=True); continue
    D = []
    for sd_ in SEEDS:
        for f in FR:
            lid, pc = meta[f]; z = np.load(f"{FD}/f{f:05d}.npz", allow_pickle=False); _, _, dm = LS._prep_real(z)
            m = LS.model_stats(f"{OUT}/draw{k:03d}/seed{sd_:02d}", f, lid, pc, LIMB, PX, dm); d = (LS.vec(m) - LS.vec(real[f])) / sd
            D.append(np.nanmean(d ** 2))
    res.append(dict(k=k, theta=t, dist=float(np.mean(D)), secs=round(time.time() - t0)))
    json.dump(res, open(f"{OUT}/abc.json", "w"), indent=1); print(f"draw {k}: dist {np.mean(D):.3f} ({time.time() - t0:.0f} s) {t}", flush=True)
