"""CLOSED-LID shadow prediction (Valentin / coordinator 2026-12-25), NO fitting: shadows that the closed model's strands (goal95/closed, frozen
snapshots) would cast onto the skin / lower lashes behind them, per light, against that model's RESIDUAL and against the IMAGE outside the
casters. Held-out closed frames only.
  casters   strands darker than the background, peak contrast >= 0.12; opacity min(0.62, 1 - e^-a) (biology: 33-45 % transmitted)
  receiver  the surface behind each strand: gap g(s) from 0.1 mm at the root to g at the tip ('hang') or constant g ('float'), g 0.5-6 mm
            (their depth is weak: g is searched); surface normal = lid-shell normal, tilt capped at 55 deg (the shell ends inside the crop)
  softness  LED radius 0.75 mm penumbra + camera 1.3 px + skin scatter 0 / 6 px
  score     corr of the predicted -log T with the target darkness, both high-passed (sigma 16 px), pixels under any caster excluded
Every light gets the SAME search (g x profile x scatter); NULL lights = 40 random directions >= 20 deg from every real one; NULL lashes =
fringe shifted along x / each lash shuffled, same search."""
from px_closed_geom import *
import px_shadow as PS, json, cv2
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/physics/"; T_ = CC.T32
LIGHTS = dict(T=[23.335, -2.377, -23.398], Nnear=[-23.566, 0.622, -27.048], Nfar=[-63.91, 1.69, -63.15], T_mirror=[-40.29, -2.38, -87.03], otherN=[-40.63, 0.62, -26.81], otherT=[-88.38, -2.48, -24.12])
def hp(a, m, s): f = lambda v: cv2.GaussianBlur(v.astype(np.float32), (0, 0), s); w = m.astype(np.float32); a = np.where(m, a, 0); return np.where(m, f1(a, w) - f(a) / np.maximum(f(w), 1e-3), 0)
def f1(a, w, s=0.7): f = lambda v: cv2.GaussianBlur(v.astype(np.float32), (0, 0), s); return f(a) / np.maximum(f(w), 1e-3)
def strands(F):
    P = []
    for nm in ("up", "lo"):
        s = F[nm]; w = s["sw"]; c = 1 - torch.exp(-s["a"] * w / torch.sqrt(w ** 2 + 1.6)); P.append(dict(q=s["q"], X=s["X"], z=s["z"], w=w, rho=(1 - torch.exp(-s["a"])).clamp(max=0.62), dark=(s["r"].mean(1) < 0.02) & (c.amax(1) > 0.12), con=c))
    return {k: torch.cat([p[k] for p in P]) for k in P[0]}
def cast(S, L, g, prof, scat, grid, idx):
    """-> transmission on grid, shadow polylines (N, K, 2), ok"""
    X = S["X"][idx]; n = X / X.norm(dim=-1, keepdim=True); v = CC.C0 - X; v = v / v.norm(dim=-1, keepdim=True); c = (n * v).sum(-1, keepdim=True); tn = n - c * v; tn = tn / tn.norm(dim=-1, keepdim=True).clamp(min=1e-6); th = torch.acos(c.clamp(-1, 1)).clamp(max=np.radians(55)); n = torch.cos(th) * v + torch.sin(th) * tn
    d = X - T_(L); lp = d.norm(dim=-1); d = d / lp[..., None]; cs = -(d * n).sum(-1); gg = (0.1 + (g - 0.1) * torch.linspace(0, 1, X.shape[1])) if prof == "hang" else torch.full((X.shape[1],), float(g)); t = gg / cs.clamp(min=0.12); Y = X + t[..., None] * d; u, w_, z = CC.proj(Y); q = torch.stack([u, w_], -1); ok = cs > 0.12
    sig = torch.sqrt((0.375 * t / lp * CC.FPX / z) ** 2 + 1.3 ** 2 + scat ** 2); return PS.curve_T(q, ok, 1.25 * S["w"][idx] * (1 + t / lp), sig, S["rho"][idx], grid), q, ok
def data(M, g, box, st=2):
    x0, x1, y0, y1 = box; X, Y = torch.meshgrid(torch.arange(x0, x1, float(st)), torch.arange(y0, y1, float(st)), indexing="xy"); grid = torch.stack([X.ravel(), Y.ravel()], 1); sl = np.s_[y0 - CC.Y0:y1 - CC.Y0:st, x0:x1:st]
    O = cv2.GaussianBlur(CC.IA[CC.ix[g]], (0, 0), 0.8)[sl]; P = cv2.GaussianBlur(M.pred[str(g)], (0, 0), 0.8)[sl]; m = CC.MA[CC.ix[g]][sl]; F = M.frame(g); S = strands(F); L = lambda a: np.log(np.clip(a - 14, 2, None)) / 0.45
    cov = 1 - PS.curve_T(S["q"], torch.ones(S["q"].shape[:2], dtype=bool), S["w"] * 1.25, torch.full_like(S["w"], 1.3), S["con"].clamp(max=.95), grid).numpy().reshape(X.shape); return dict(grid=grid, shp=X.shape, m=m, res=-(L(O) - L(P)), img=-L(O), S=S, cov=cov, F=F, box=box)
GS, PR, SC_ = (0.5, 1, 1.5, 2, 3, 4, 6), ("hang", "float"), (0.0, 6.0)
def corr(a, b, m): a, b = a[m], b[m]; a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))
def search(D, L, mod=None):
    best = {}
    for pr in PR:
        for g in GS:
            for sc in SC_:
                r = {"res": [], "img": []}; cf = []
                for d in D:
                    S = d["S"] if mod is None else mod(d["S"]); idx = torch.nonzero(d["S"]["dark"])[:, 0]; T = cast(S, L, g, pr, sc, d["grid"], idx)[0].numpy().reshape(d["shp"]); A = -np.log(np.clip(T, .02, 1)); 
                    for k in r:
                        m = d["m"] & (d["cov"] < (0.05 if k == "img" else 2)); h = hp(A, m, 8); t = d["h_" + k]; r[k].append(corr(h, t, m)); 
                        if k == "res": cf.append((h[m] * t[m]).sum() / max((h[m] ** 2).sum(), 1e-9))
                for k in r:
                    v = float(np.mean(r[k]))
                    if k not in best or v > best[k][0]: best[k] = (round(v, 3), g, pr, sc, round(float(np.mean(cf)), 3))
    return best
def main(tag, box):
    M = Model(tag); fr = M.HE[::max(1, len(M.HE) // 4)][:4]; D = [data(M, g, box) for g in fr]
    for d in D: d["h_res"] = hp(d["res"], d["m"], 8); mi = d["m"] & (d["cov"] < 0.05); d["h_img"] = hp(d["img"], mi, 8)
    print(tag, "frames", fr, "casters", [int(d["S"]["dark"].sum()) for d in D], "free pixels %.2f" % np.mean([(d["m"] & (d["cov"] < .05)).mean() for d in D]), "residual rms (log) %.3f image rms outside casters %.3f" % (np.std(D[0]["h_res"][D[0]["m"]]), np.std(D[0]["h_img"][D[0]["m"] & (D[0]["cov"] < .05)])), flush=True)
    R = {k: search(D, v) for k, v in LIGHTS.items()}; [print("  light", k, v, flush=True) for k, v in R.items()]
    rng = np.random.default_rng(0); U = {k: np.array(v) / np.linalg.norm(v) for k, v in LIGHTS.items()}; N = []
    while len(N) < 40:
        a, e = rng.uniform(-75, 75), rng.uniform(-60, 60); u = np.array([-np.sin(np.radians(a)) * np.cos(np.radians(e)), np.sin(np.radians(e)), -np.cos(np.radians(a)) * np.cos(np.radians(e))])
        if all(np.degrees(np.arccos(np.clip(u @ w, -1, 1))) > 20 for w in U.values()): b = search(D, (u * 36).tolist()); N.append((a, e, b["res"][0], b["img"][0]))
    N = np.array(N); X = {}
    for dx in (-60, -40, -25, 25, 40, 60): mm = dx / 60.0; X[f"shift {dx} px"] = search(D, LIGHTS["Nnear"], lambda S, mm=mm: dict(S, X=S["X"] - CC.RT * mm))
    for s in range(6): tr = torch.as_tensor(rng.uniform(.4, 1.5, 400) * rng.choice([-1, 1], 400), dtype=torch.float32); X[f"shuffle {s}"] = search(D, LIGHTS["Nnear"], lambda S, tr=tr: dict(S, X=S["X"] - CC.RT * tr[:len(S["X"]), None, None]))
    out = dict(tag=tag, box=box, frames=fr, lights=R, null_lights=N.round(3).tolist(), null_lashes=X); json.dump(out, open(OUT + f"closed_shadow_{tag}.json", "w"), indent=1)
    for j, k in ((2, "res"), (3, "img")): print("  ", k, "null lights p50 / p95 / max", np.percentile(N[:, j], [50, 95, 100]).round(3), "| null lashes (Nnear)", sorted(v[k][0] for v in X.values()), "| real lights' rank among nulls", {q: int((N[:, j] >= R[q][k][0]).sum()) for q in R}, flush=True)
    i = N[:, 3].argmax(); print("   best null light for the image: az %.0f el %.0f r %.3f" % tuple(N[i, [0, 1, 3]]))
if __name__ == "__main__": main("crop_s2", (1200, 1440, 785, 1035)) if sys.argv[1:] != ["f"] else main("f_s", (640, 1200, 780, 1060))
