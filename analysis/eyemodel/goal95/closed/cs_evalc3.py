"""Cross-closure test: a C1-fitted model (strands / no-lash / template) on C3's 16 frames (cl15 protocol: C3 margin pose + standard 6-dof + 3x3 gain fit).
Latents: the C1 mean (no C3 information). usage: cs_evalc3.py TAG  (strands) | cs_evalc3.py tmpl:TAG K"""
import sys, os; A = sys.argv[1]; sys.argv = sys.argv[:1] + [A.split(":")[-1]] + sys.argv[2:3]
from cs_strands import *
from cs_eval import load_model
z3 = np.load(OUT95 + "frames_C3.npz"); te = z3["test"]
def fit(fn, k):
    dp = torch.zeros(6, device=dev, requires_grad=True); b = torch.zeros(3, 3, device=dev, requires_grad=True); op = torch.optim.Adam([dp, b], lr=0.02); o, m = T32(z3["I"][k]), T32(z3["M"][k])
    for _ in range(150):
        op.zero_grad(); p = fn(dp, b); l = (charb(p - o) * m).sum() / m.sum() + 0.1 * (dp[:3] ** 2).sum() + (dp[3:] ** 2).sum(); l.backward(); op.step()
    with torch.no_grad(): p = fn(dp, b).cpu().numpy()
    return dict(frame=int(z3["g"][k]), hp_r=hp_corr(p, z3["I"][k], z3["M"][k]), rmse=float(np.sqrt(((p - z3["I"][k])[z3["M"][k]] ** 2).mean()))), p
def pose(k, dp): Rd = Rt(dp); return Rd @ T32(z3["R"][k]), Rd @ T32(z3["t"][k]) + dp[3:6]
out = {}
if A.startswith("tmpl:"):
    import cs_template as T; z = np.load(OUT95 + f"tmpl_{A[5:]}.npz"); [setattr(T, k, T32(z[k])) for k in ("U", "B", "PU", "PB")]; FU, FB = T.fields(); zz = T32(z["z"].mean(0))
    out["template"] = summ([fit(lambda dp, b: T.model(*pose(k, dp), zz, b, FU, FB), k)[0] for k in te])
else:
    M = load_model(A); F = M.fields(); zz = M.z.detach().mean(0); up, lo = M.up, M.lo; keep = {}
    for nm, u, l in (("strands", up, lo), ("upper", up, None), ("lower", None, lo), ("same_bg_no_lash", None, None)):
        M.up, M.lo = u, l; R = []
        for k in te: r, p = fit(lambda dp, b: M.render(*pose(k, dp), zz, b, F), k); R.append(r); keep[f"{nm}_{r['frame']}"] = p if nm == "strands" else np.zeros(1)
        out[nm] = summ(R)
        print(nm, out[nm], flush=True)
    np.savez_compressed(OUT95 + f"c3_{A}_pred.npz", **keep)
print(json.dumps(out)); json.dump(out, open(OUT95 + f"c3_{A.replace(':', '_')}.json", "w"), indent=1)
