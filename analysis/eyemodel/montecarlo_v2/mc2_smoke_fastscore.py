"""SMOKE TEST of every FastScorer decision path used by mc2_fit3 / fit4 (LESSONS L27: smoke-test every decision path before any run > 30 min).
Synthetic images (no study data). Two views: a closed-like crop (rows 705-1080: NOT a multiple of 16, ends at the image bottom) and the
tall f531 static view. Strands placed at the BOTTOM edge, the RIGHT edge, fully OUTSIDE the view, and mid-view. Paths: set_state, gain
(birth) + commit, removal_gain for every strand, death commit + re-sync, crop_loss (refinement) with backward, rect_of / in_band.
Exit code 0 and 'SMOKE OK' = all paths ran; any exception = fail. Runs in < 1 min on the GPU (registry job)."""
import os, sys, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc2_gpu; mc2_gpu.acquire("smoke test fastscore")
import numpy as np, torch
import mc2_fastscore as MF, mc2_scene as SC
t0 = time.time(); cam = SC.Scene().cam; dev = "cuda"
F = float(cam.F); C = torch.tensor(cam.pos, dtype=torch.float32, device=dev); fw = torch.tensor(cam.fwd, dtype=torch.float32, device=dev)
up = torch.tensor(cam.up, dtype=torch.float32, device=dev); up = up - (up @ fw) * fw; up = up / up.norm(); rt = torch.cross(up, fw, dim=0)
def strand(px0, px1, z=72.0, K=21):
    """a straight 3D strand whose projection runs from picture px0 to px1 at camera depth z"""
    pts = []
    for t in np.linspace(0, 1, K):
        x, y = (1 - t) * np.array(px0) + t * np.array(px1); sx, sy = 1451 - 1 - x, 1080 - y
        d = fw + ((sx - 1451 / 2) / F) * rt + ((sy - 1080 / 2) / F) * up; pts.append(C + z * d / (d @ fw))
    return torch.stack(pts)
def views():
    rng = np.random.default_rng(0); out = []
    h, w, y0 = 375, 1451, 705
    d = MF.view_dict(cam, 0, y0, w, h, rng.uniform(0.2, 0.4, (h, w)), rng.uniform(60, 120, (h, w)), np.ones((h, w)), None, "closed-like edge view")
    out.append(("closed-like (705-1080)", MF.FastScorer.from_dict(d), (705, 1080)))
    B = rng.uniform(0.2, 0.4, (575, 1451)).astype(np.float32); O = rng.uniform(60, 120, (575, 1451)).astype(np.float32); M = np.ones((575, 1451), np.float32)
    out.append(("f531 tall", MF.FastScorer.from_static(MF.os.path.join("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/montecarlo_v2/views", "f531_tall_static.npz"), B, O, M), (0, 575)))
    return out
fails = []
for name, FS, (ya, yb) in views():
    S = {"bottom edge": strand((600, yb - 12), (640, yb - 1)), "right edge": strand((1438, ya + 100), (1450, ya + 160)),
         "outside": strand((700, max(0, ya - 300)), (720, max(0, ya - 250))), "mid": strand((700, (ya + yb) // 2 - 40), (730, (ya + yb) // 2 + 40))}
    P = torch.stack(list(S.values())); wv = torch.full(P.shape[:2], 0.09, device=dev); rho = torch.full((len(P),), 0.4, device=dev)
    try:
        ll = FS.set_state(P, wv, rho); print(f"[{name}] set_state ll {ll:.1f}; in_band", [FS.in_band(P[i:i + 1]) for i in range(len(P))], "view h x w", FS.v.h, FS.v.w)
        for nm, Pn in (("birth bottom edge", strand((900, yb - 10), (930, yb - 1))), ("birth outside", strand((100, max(0, ya - 200)), (110, max(0, ya - 150)))),
                       ("birth right edge", strand((1440, ya + 50), (1450, ya + 90)))):
            g = FS.gain(Pn[None], wv[:1], rho[:1]); print(f"  {nm}: gain {g:.2f}")
            if FS.R._pending is not None: FS.commit(); print("   committed")
        n = FS.R.state["lashes"]["P"].shape[0]
        for i in range(n - 1, -1, -1):
            g = FS.removal_gain(i); print(f"  removal_gain({i}) {g:.2f}")
        g = FS.removal_gain(0)
        if FS.R._pending is not None: FS.commit(); print("  death of strand 0 committed; n now", FS.R.state["lashes"]["P"].shape[0])
        FS.set_B(torch.rand(600, 1460, device=dev) * 0.2 + 0.2); FS.set_state(P, wv, rho); print("  set_B (oversized) + re-sync ok")
        for nm, Pq in S.items():
            rc = FS.rect_of(Pq[None])
            if rc is None or not FS.in_band(Pq[None]): print(f"  crop_loss {nm}: skipped (rect {rc})"); continue
            Pg = Pq[None].clone().requires_grad_(True); L = FS.crop_loss(Pg, wv[:1], rho[:1], rc); L.backward(); print(f"  crop_loss {nm}: {float(L):.1f}, grad ok {bool(torch.isfinite(Pg.grad).all())}")
    except Exception as e:
        import traceback; traceback.print_exc(); fails.append((name, repr(e)))
print(f"{'SMOKE OK' if not fails else 'SMOKE FAILED ' + str(fails)} in {time.time() - t0:.1f} s")
sys.exit(0 if not fails else 1)
