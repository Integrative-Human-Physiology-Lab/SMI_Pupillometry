"""GATE: how much lid turn fixes the clump's COMMON height to 1 mm? Linearised error propagation with the real clump geometry (cs_clump4's exported shape), all poses free. Unknown: 2 height numbers per lash,
6 pose numbers per view, optional stiff clump turn (3 numbers per view, about the clump's root centre). Data: across-line position of 11 lashes per view with a per-lash error (shift + tilt, sd e px, both in the reference
and in every view) + 0.5 px point noise. Skin edge / roots known to m px per view (inf = not used). Priors: pose sd 12 deg / 1 mm, lash-to-lash height sd 2 mm; COMMON height prior sd 100 mm (none). usage: cs_gate_common.py"""
from cs_clump4 import *; torch.set_default_dtype(torch.float64)
h0 = np.load(O + "clump3d_idlock.npz")["h"]; C0d = C0.double(); RY = RAYS2.double(); MXd = MX.double(); Sd = S_.double(); GOOD = [2, 3, 5, 6, 9, 10]
def lf(h): h = h.reshape(-1); b = (RY * C0d).sum(-1); return C0d + RY * (-b - torch.sqrt(torch.clamp(b * b - (C0d * C0d).sum() + (13.36 + h) ** 2, min=1e-3)))[:, None]
def rot(p): p = p * D2R; o = torch.zeros((), dtype=p.dtype); i = o + 1; cx, sx, cy, sy, cz, sz = torch.cos(p[0]), torch.sin(p[0]), torch.cos(p[1]), torch.sin(p[1]), torch.cos(p[2]), torch.sin(p[2]); f = lambda *a: torch.stack(a).reshape(3, 3); return f(cz, -sz, o, sz, cz, o, o, o, i) @ f(cy, o, sy, o, i, o, -sy, o, cy) @ f(i, o, o, o, cx, -sx, o, sx, cx)
def pj(X): u, v, _ = proj(X); return torch.stack([u, v], 1)
A0 = T32(np.linalg.lstsq(np.c_[S_[0].numpy(), S_[0].numpy() ** 2], np.ones(NP), rcond=None)[0]) * 0
def gate(turns, common, e=1., m=3., stiff=False, idx=GOOD, tz=True):
    h = T32(h0).double(); h = h - h[:, -1].mean() * Sd + common * Sd; h = h.clamp(min=.05); nv = len(turns); X0 = lf(h); rc = X0.reshape(NM, NP, 3)[idx, 0].mean(0).detach()
    def f(q):
        c = q[:2 * NM].reshape(NM, 2); hh = h + c[:, :1] * Sd + c[:, 1:] * Sd ** 2; X = lf(hh); out = []
        for k, t in enumerate(turns):
            p = q[2 * NM + 9 * k:2 * NM + 9 * k + 9]; Xk = (X - rc) @ rot(p[6:9]).T + rc; R = rot(p[:3] + torch.tensor([t, 0., 0.])); P = pj(Xk @ R.T + p[3:6]).reshape(NM, NP, 2); out.append(P); mm = pj(MXd @ R.T + p[3:6]); out.append(mm)
        return out
    q0 = torch.zeros(2 * NM + 9 * nv); base = [o.detach() for o in f(q0)]; J = torch.autograd.functional.jacobian(lambda q: torch.cat([o.reshape(-1) for o in f(q)]), q0).numpy(); I = np.zeros((len(q0),) * 2); k0 = 0
    rows = {}
    for k in range(nv):
        P = base[2 * k].numpy(); n = NM * NP * 2; Jk = J[k0:k0 + n].reshape(NM, NP, 2, -1); k0 += n; Mm = base[2 * k + 1].numpy(); nm_ = len(Mm) * 2; Jm = J[k0:k0 + nm_].reshape(len(Mm), 2, -1); k0 += nm_; rows[k] = (P, Jk)
        if np.isfinite(m): I += Jm[:, 1].T @ Jm[:, 1] / m ** 2 / len(Mm) * 3      # ~3 independent readings along the edge
    s = np.linspace(-1, 1, NP); cov_ref = e ** 2 * (np.ones((NP, NP)) + np.outer(s, s))
    for i in idx:      # the reference error of a lash is common to all views
        Js = []; 
        for k in range(nv): P, Jk = rows[k]; t = np.gradient(P[i], axis=0); nrm = np.stack([-t[:, 1], t[:, 0]], 1) / np.linalg.norm(t, axis=1)[:, None]; Js.append((Jk[i] * nrm[:, :, None]).sum(1))
        Jc = np.concatenate(Js); S = np.kron(np.ones((nv, nv)), cov_ref) + np.kron(np.eye(nv), cov_ref) + .25 * np.eye(nv * NP); I += Jc.T @ np.linalg.solve(S, Jc)
    for k in range(nv): b = 2 * NM + 9 * k; I[range(b, b + 3), range(b, b + 3)] += 1 / 144.; I[range(b + 3, b + 6), range(b + 3, b + 6)] += 1.; I[range(b + 6, b + 9), range(b + 6, b + 9)] += 1 / (2. ** 2 if stiff else 1e-4 ** 2)
    a = np.array([[1., 1.]]); D_h = np.zeros((NM, len(q0))); D_h[np.arange(NM), 2 * np.arange(NM)] = 1; D_h[np.arange(NM), 2 * np.arange(NM) + 1] = 1; cen_ = D_h[idx].mean(0); I += np.outer(cen_, cen_) / 100. ** 2; B = np.zeros((NM, len(q0))); B[np.arange(NM), 2 * np.arange(NM) + 1] = 1; I += B.T @ B / 3. ** 2; Q = D_h - cen_; I += Q.T @ Q / 2. ** 2; Cv = np.linalg.inv(I); return float(np.sqrt(cen_ @ Cv @ cen_)), float(np.sqrt(np.mean([(D_h[i] - cen_) @ Cv @ (D_h[i] - cen_) for i in idx])))
if __name__ == "__main__":
    out = []
    for lab, kw in (("roots 3 px", dict(m=3.)), ("roots 12 px", dict(m=12.)), ("no roots", dict(m=np.inf)), ("roots 3 px, clump may turn 2 deg", dict(m=3., stiff=True)), ("roots 12 px, clump may turn 2 deg", dict(m=12., stiff=True)), ("roots 3 px, line error 0.5 px", dict(m=3., e=.5)), ("roots 3 px, line error 2 px", dict(m=3., e=2.))):
        for common in (2.5, 5.):
            r = {t: gate([t * .5, t], common, **kw) for t in (2, 5, 10, 15, 20, 30)}; out.append(dict(case=lab, common=common, sd_common={k: round(v[0], 2) for k, v in r.items()}, sd_rel={k: round(v[1], 2) for k, v in r.items()})); print(json.dumps(out[-1]), flush=True)
    json.dump(out, open(O + "gate_common.json", "w"), indent=1)
