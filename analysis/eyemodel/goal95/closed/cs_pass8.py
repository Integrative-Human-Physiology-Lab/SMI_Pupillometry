"""Arc A and lash 8 in the passage 56291-56296. Identities: lash 8 = track 66 (passes 0.6 px / 1.8 px from the two points of Valentin, by eye); arc A = tracks 77 + 83 (my reading: shape and place of the arc A
marks at 42960-42966). (1) relative height from this passage alone, bootstrap; (2) WHOLE PASSAGE HELD OUT: shapes fitted on the clips (cs_lash8id.py, with CAND=1 / without CAND=0 the high-lid identity) are frozen, the lid pose
of each frame comes from arc A only, lash 8 is predicted. usage: cs_pass8.py boot|held"""
from cs_passage import *; import cs_passage as c
MODE_ = ARG[1]; n = "56291"; d = pickle.load(open(CEN + f"follow_{n}.pkl", "rb")); m = d["main"]; fr = m["frames"]; ref = fr.index(d["ref"]); KEEP = [i for i in range(len(d["P"])) if (m["survive"][i] and len(d["P"][i]) >= 25) or i in (66, 77, 83)]
Q = T32(np.array([[rsm(np.asarray(m["T"][f][0][i]) + [865, 60], NQ) for f in fr] for i in KEEP])); W = torch.tensor(m["ok"][KEEP]).float(); j8, j1, j2 = (KEEP.index(i) for i in (66, 77, 83)); c.CEN0 = Q[:, ref].reshape(-1, 2).mean(0); PTS = {56292: (1491 - 235, 516.), 56295: (1511 - 235, 476.)}
if MODE_ == "boot":
    rg = np.random.default_rng(3); R = []; HP = lambda h: torch.einsum("nc,lc->ln", BZ, h)
    for k in range(20):
        for idn in (0, 1):
            if idn == 0: nz = T32(rg.normal(0, .6, (len(Q), len(fr), 1, 2))) + torch.linspace(-1, 1, NQ)[None, None, :, None] * T32(rg.normal(0, .5, (len(Q), len(fr), 1, 2))); keep = rg.random(len(Q)) < .7; keep[[j8, j1, j2]] = True; hs, slip = float(rg.uniform(1, 6)), float(rg.choice([.5, 2.]))
            q = (Q + nz * (k > 0))[keep].clone(); w = W[keep].clone(); idx = np.flatnonzero(keep).tolist(); a, b1, b2 = (idx.index(x) for x in (j8, j1, j2))
            if idn:   # the two points as identity: the curve is moved onto them (across the line) and gets 5 x weight
                for f, p in PTS.items(): t = fr.index(f); e = q[a, t] - T32(p); q[a, t] = q[a, t] - e[e.norm(dim=1).argmin()]; w[a, t] = 5
            r = fit("3d", q, w, ref, hs, slip); H = HP(r["h"]); A = torch.cat([H[b1], H[b2]]); xy = torch.einsum("nc,lcd->lnd", BZ, r["uv"]); PA = torch.cat([xy[b1], xy[b2]]); near = (PA[:, None] - xy[a][None]).norm(dim=-1).min(0); i8 = int(near[0].argmin()); hA, h8 = float(A[near[1][i8]]), float(H[a, i8])
            R.append(dict(idn=idn, start=hs, slip=slip, A=A.numpy(), L8=H[a].numpy(), d_near=hA - h8, d_mean=float(A.mean() - H[a].mean()), px=float(r["d"].median()), gap=float(near[0].min()), rx=float(r["ps"][0, 0] - r["ps"][-1, 0])))
        print(k, [(x["idn"], round(x["d_near"], 1), round(x["d_mean"], 1), round(float(x["A"].mean()), 1), round(float(x["L8"].mean()), 1), "turn %.1f" % x["rx"], "px %.2f" % x["px"]) for x in R[-2:]], flush=True)
    qf = lambda v: "%.1f (%.1f to %.1f)" % tuple(np.percentile(v, [50, 5, 95])); out = {}
    for idn in (0, 1): z = [x for x in R if x["idn"] == idn]; out[["without points", "with Valentin's points"][idn]] = {"A - lash 8 where closest": qf([x["d_near"] for x in z]), "A - lash 8 mean": qf([x["d_mean"] for x in z]), "A mean": qf([x["A"].mean() for x in z]), "8 mean": qf([x["L8"].mean() for x in z]), "share A higher": float(np.mean([x["d_mean"] > 0 for x in z]))}
    print(json.dumps(out, indent=1)); json.dump(out, open(O + "pass8_boot.json", "w"), indent=1); pickle.dump(R, open(O + "pass8_boot.pkl", "wb"))
if MODE_ == "held":
    os.environ["CAND"] = "0"; sv = sys.argv; sys.argv = ["x", "none"]; import cs_joint as J_; sys.argv = sv; LS = J_.LS; iA, i8 = LS.index("A"), LS.index("L12"); print("lashes", LS)
    QA = torch.cat([Q[j1].flip(1) if False else Q[j1], Q[j2]], 1); Q8 = Q[j8]; out = {}
    def hgt(X): return X.norm(dim=-1) - 13.36
    def seth(X, h): return X / X.norm(dim=-1, keepdim=True) * (13.36 + h)[..., None]
    def seen_from(X, ph):  # same picture in the reference view, other height: move along the camera ray of the 42957 view
        u, v, _ = proj(X); r = ray(u, v); b = (r * C0).sum(-1); return C0 + r * (-b - torch.sqrt(torch.clamp(b * b - (C0 * C0).sum() + (13.36 + ph) ** 2, min=1e-3)))[:, None]
    def P_(X, ps): Y = torch.einsum("ni,fji->fnj", X, RmB(ps)) + ps[:, None, 3:6]; u, v, _ = proj(Y.reshape(-1, 3)); return torch.stack([u, v], 1).reshape(len(ps), -1, 2)
    def run(XA, X8):
        best = None
        for off in (0., 4., -4.):
            ps = torch.zeros(len(fr), 6); y = QA.mean(1); y0 = P_(XA, torch.zeros(1, 6))[0].mean(0); ps[:, 0] = -(y[:, 1] - y0[1]) / 11.5 + off; ps[:, 3] = (y[:, 0] - y0[0]) / 48; ps.requires_grad_(True); op = torch.optim.Adam([ps], lr=.05); sd = T32([20, 12, 12, 1, 1, 1])
            for i in range(700): op.zero_grad(); r = 40 * max(0, 1 - i / 400) ** 2 + 4; dd = dist(P_(XA, ps), QA); l = (dd ** 2 / (1 + dd ** 2 / r ** 2)).mean() + 2e-2 * ((ps / sd) ** 2).sum(1).mean(); l.backward(); op.step()
            if best is None or float(l) < best[0]: best = (float(l), ps.detach(), dd.detach())
        d8 = dist(P_(X8, best[1]), Q8); return float(best[2].median()), [round(float(x), 1) for x in d8.median(1)[0]]
    for cd in (ARG[2].split(',') if len(ARG) > 2 else ('0', '1')):
        R = pickle.load(open(O + f"lash8id_cand{cd}.pkl", "rb"))[:13]; T = {}
        for r in R:
            X = T32(r["X"]); XA, X8 = X[iA], X[i8]; hA, h8 = hgt(XA), hgt(X8); g = float(hA.mean() - h8.mean())
            for k, x8 in {"3D as fitted": X8, "lash 8 as high as arc A": seen_from(X8, h8 + g), "difference reversed": seen_from(X8, h8 + 2 * g), "both on the skin": None}.items():
                a, e = run(XA, x8) if x8 is not None else run(seen_from(XA, hA * 0 + .1), seen_from(X8, h8 * 0 + .1)); T.setdefault(k, []).append((np.median(e), a, *e))
        out[f"identity at high lid {{'0': 'not used', '1': 'used'}.get(cd, cd)}"] = {k: dict(lash8_px=round(float(np.median([v[0] for v in V])), 1), p5_95=np.percentile([v[0] for v in V], [5, 95]).round(1).tolist(), arcA_px=round(float(np.median([v[1] for v in V])), 1), per_frame=np.median([v[2:] for v in V], 0).round(1).tolist()) for k, V in T.items()}; print(cd, json.dumps(out[f"identity at high lid {{'0': 'not used', '1': 'used'}.get(cd, cd)}"], indent=1), flush=True)
    # flat: pictures of arc A and lash 8 in one clip frame, affine fitted on arc A only
    json.dump(out, open(O + f"pass8_held{ARG[2] if len(ARG) > 2 else str()}.json", "w"), indent=1)
