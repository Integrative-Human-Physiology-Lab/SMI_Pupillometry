"""SHADOW channel of the Monte Carlo (Valentin: "reconstruct based on the shadows"): where can lash shadows appear, and how strong?
Repo .venv; geometry in torch (CPU or GPU).

Sources (goggle-fixed; in the eye frame they move by -eyeT like the camera):
  LED_T   temporal rim LED, RIG_REFIT/PROPOSED_RIG_ALL.json LEFT (33 mm from the globe centre, az -44.9, el -4.1)
  LED_N   nasal rim LED (90 mm, az +45.3, el +1.1)
  LED_TM  the temporal LED's image in the hot mirror (HOT_MIRROR: the 'medium glint' at f531 picture (678, 534)): its direction is the
          specular direction of that glint on the cornea; its distance is NOT pinned by the data (lens-to-plate 20-40 mm) and is taken
          as 60 mm from the glint point (assumption; the shadow position depends mainly on the direction)
  source size 1.0 mm (LED die; penumbra sigma = size/2.355 x caster-receiver / source-caster distance), beam falloff cos^m of the angle
  from the LED axis (axis aimed at the globe centre, m = 3, i.e. a ~45 deg half-power cone: a generic rim LED, assumption).
Receivers: the visible SCLERA (sphere r 12, outside the limbus; the cornea is used only as an occluder of the cast ray). Shadows on the
  iris are seen through the refracting cornea and are excluded, as in fullrec.
A shadow point X counts only where it is VISIBLE: X is the first globe / skin hit of the camera ray through its pixel, and, for globe
  receivers, the pixel lies BELOW the projected lid margin of that view (exposed eye), and outside the lash pixels (any lash's
  projection dilated 6 half px). Contrast = the source's share of the irradiance at X (cos incidence / d^2 x beam), x the hair opacity.
usage: mc_shadow.py feasibility GROUP"""
import sys, os, json, math, numpy as np, torch, cv2
import mc_geom as MG, mc_render as MR, mc_views as MV
G = MG.G; dev = MG.dev
SRC_SIZE, BEAM_M, TM_DIST = 1.0, 3.0, 60.0

def sources():
    R = json.load(open("D:/Komisaruk_Lab/Iris Study/RIG_REFIT/PROPOSED_RIG_ALL.json"))["units"]["LEFT"]
    S = {"LED_T": np.array(R["LED_temporal"]["pos_mm"], float), "LED_N": np.array(R["LED_nasal"]["pos_mm"], float)}
    # mirror image: specular direction of the medium glint at f531 picture (678, 534)
    G.set_eye_translation(MG.REF_T); d = G.ray(678.0, 534.0); C = G.C; cc = np.array([0, 0, G.COR_Z])
    oc = C - cc; b = d @ oc; t = -b - math.sqrt(max(b * b - (oc @ oc - G.COR_R ** 2), 0)); X = C + d * t; n = (X - cc) / np.linalg.norm(X - cc)
    r = d - 2 * (d @ n) * n; S["LED_TM"] = X + r * TM_DIST
    return S

def sphere_first(O, D, c, R):
    """first hit t of rays O + t D (unit D) with sphere (c, R); inf if none"""
    oc = O - c; b = (D * oc).sum(-1); cc = (oc * oc).sum(-1) - R * R; disc = b * b - cc
    t = -b - torch.sqrt(disc.clamp(min=0)); return torch.where((disc > 0) & (t > 1e-3), t, torch.full_like(t, float("inf")))

def cast(P, Sx, globe_c_cor):
    """shadow of points P (..., 3) from source Sx (3) onto sclera U cornea: X (..., 3), t (dist beyond P), receiver normal"""
    D = P - Sx; D = D / D.norm(dim=-1, keepdim=True)
    ts = sphere_first(P, D, torch.zeros(3, device=P.device), 12.0); tc = sphere_first(P, D, globe_c_cor, G.COR_R)
    t = torch.minimum(ts, tc); X = P + D * t[..., None]; n = torch.where((tc < ts)[..., None], X - globe_c_cor, X); n = n / n.norm(dim=-1, keepdim=True)
    return X, t, n

def feasibility(group):
    A = MG.anchors(); RL = MG.RootLine(A); S = sources(); rng = np.random.default_rng(0)
    import mc_rjmcmc as RJ
    names = [n for n in MV.list_views(group)]; V = [MV.load_view(n) for n in names]
    St = RJ.State.__new__(RJ.State); St.RL = RL; St.rng = rng; RJ.HI = np.array([RL.length + 0.5, 0.8, 12.0, 60.0, 40.0, 50.0, 0.18, 1.0, 40.0, 0.85, 90.0, 6.0, 1.5]); St.lo, St.hi = RJ.LO, RJ.HI
    St.lam = RJ.M_DENS.copy(); St.mu = {k: (np.array(v[0], float) if np.ndim(v[0]) else np.full(3, v[0])) if k in ("L", "th", "psi") else v[0] for k, v in RJ.HYP.items()}
    n = 1500; M = np.array([St.sample_marks(rng.uniform(0, RL.length), t=0) for _ in range(n)])
    Mt = torch.as_tensor(M, dtype=torch.float32); P, wv = MG.lash_curves(RL, Mt)                   # (n, K, 3) lid frame (CPU)
    out = {}; hit_any = np.zeros(n, bool); hit_src = {k: np.zeros(n, bool) for k in S}; per_third = {}
    sheet = []
    for v in V:
        VS = MR.ViewSet([dict(v)]); VS._cpu = None
        rig = torch.as_tensor(np.r_[np.asarray(v["rig"], float), np.zeros(6 - len(v["rig"]))], dtype=torch.float32)
        # lid-moved 3D points at mid exposure (rigid + profile), in the eye frame
        P1 = MG.rot_z(MG.rot_y(MG.rot_x(P, rig[0]), rig[4]), rig[5]) + rig[1:4]
        q, _, _ = VS.transform(P); q = q[:, 0, 0].numpy()                                            # (n, K, 2) half px of the lashes
        col = q[..., 0] * 2 + 0.5 + MG.OFF; u = (col - float(v["cx"])) / 400.0; pr = np.asarray(v["prof"], float)[len(v["prof"]) // 2]
        P2 = MG.rot_x(P1, torch.as_tensor(pr[0] + pr[1] * u + pr[2] * u * u, dtype=torch.float32))
        eyeT = np.asarray(v["eyeT"], float); C = torch.as_tensor(G.C_REF - eyeT, dtype=torch.float32); cor_c = torch.tensor([0.0, 0.0, G.COR_Z])
        # lid margin of this view (root line moved): exposed-eye test per column
        sv = torch.linspace(0, RL.length, 400); R0 = RL.torch_xyz(sv)[0][:, None]; qm, _, _ = VS.transform(R0); qm = qm[:, 0, 0, 0].numpy()
        o = np.argsort(qm[:, 0]); mx, my = qm[o, 0], qm[o, 1]
        lashpix = np.zeros((MR.H2, MR.W2), np.uint8)
        for pp in q: cv2.polylines(lashpix, [np.round(pp).astype(np.int32)], False, 1, 2)
        lashpix = cv2.dilate(lashpix, np.ones((13, 13), np.uint8)) > 0
        vis_any = np.zeros(n, bool); can = np.zeros((MR.H2, MR.W2), np.float32)
        for k, Sx0 in S.items():
            Sx = torch.as_tensor(Sx0 - eyeT, dtype=torch.float32)
            X, t, nr = cast(P2, Sx, cor_c); ok = torch.isfinite(t)
            # contrast: this source's irradiance share (cos incidence / d^2 x beam cos^m), vs all sources
            def irr(Sy):
                Sy = torch.as_tensor(Sy - eyeT, dtype=torch.float32); L = Sy - X; d2 = (L * L).sum(-1); Lu = L / d2.sqrt()[..., None]
                ax = -Sy / Sy.norm(); cb = (-(Lu * ax).sum(-1)).clamp(min=0) ** BEAM_M; return ((Lu * nr).sum(-1).clamp(min=0) * cb / d2)
            share = irr(Sx0) / (sum(irr(Sy) for Sy in S.values()) + 1e-12)
            # visible from the camera: the camera ray to X hits the globe first at X
            Dc = X - C; dist = Dc.norm(dim=-1); Dc = Dc / dist[..., None]
            tg = torch.minimum(sphere_first(C.expand_as(X), Dc, torch.zeros(3), 12.0), sphere_first(C.expand_as(X), Dc, cor_c, G.COR_R))
            on_sclera = (X.norm(dim=-1) - 12.0).abs() < 0.05; outside_limbus = (X[..., 2] > -(12.0 ** 2 - 5.6 ** 2) ** 0.5)      # sclera only, outside the limbus (r 5.6 mm)
            vis = ok & ((tg - dist).abs() < 0.05) & on_sclera & outside_limbus   # receivers: the visible SCLERA only (shadows on the iris are seen through the refracting cornea: excluded)
            v_ = X - C; z = (v_ * VS.Fw.cpu()).sum(-1); sx = MG.WPIC / 2 + MG.F_PX * (v_ * VS.Rt.cpu()).sum(-1) / z; sy = MG.HPIC / 2 + MG.F_PX * (v_ * VS.Up.cpu()).sum(-1) / z
            px = ((MG.WPIC - 1 - sx - 0.5) / 2).numpy(); py = ((MG.HPIC - sy - 0.5) / 2).numpy()
            inside = (px >= 0) & (px < MR.W2) & (py >= 0) & (py < MR.H2)
            ymarg = np.interp(px, mx, my, left=np.inf, right=np.inf); below = py > ymarg + 3
            xi = np.clip(px.round().astype(int), 0, MR.W2 - 1); yi = np.clip(py.round().astype(int), 0, MR.H2 - 1)
            free = ~lashpix[yi, xi]
            good = vis.numpy() & inside & below & free & (share.numpy() * 0.8 >= 0.10)
            lash_ok = good.sum(1) >= 4; vis_any |= lash_ok; hit_src[k] |= lash_ok
            np.add.at(can, (yi[good], xi[good]), 1.0)
        th = RL.third_of(M[:, 0]); hit_any |= vis_any
        out[v["name"]] = dict(frac_lashes=float(vis_any.mean()), per_third=[float(vis_any[th == j].mean()) for j in range(3)], kind=v["kind"])
        if v["name"] in ("f531", "C1_g63426", "C1_g63434", "C1_g62610", "C1_g63000", "R16_t08", "R30_t06", "C2_g31121", "R17_t08"):
            im = cv2.cvtColor(np.clip(v["obs"], 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR); hm = cv2.GaussianBlur(can, (0, 0), 2); hm = hm / (hm.max() + 1e-9)
            im[..., 2] = np.clip(im[..., 2] + 200 * hm, 0, 255); cv2.putText(im, f"{v['name']}: {100 * vis_any.mean():.0f}% of prior lashes cast a visible shadow", (5, 20), 0, 0.55, (0, 255, 255), 2)
            sheet.append(cv2.resize(im, (484, 360)))
        print(v["name"], out[v["name"]], flush=True)
    th = RL.third_of(M[:, 0])
    summ = dict(group=group, n_prior_lashes=n, frac_any_view=float(hit_any.mean()), per_third_any_view=[float(hit_any[th == j].mean()) for j in range(3)],
                per_source={k: float(v.mean()) for k, v in hit_src.items()}, views=out, sources={k: v.tolist() for k, v in S.items()},
                assumptions=dict(src_size_mm=SRC_SIZE, beam_cos_power=BEAM_M, mirror_image_distance_mm=TM_DIST, min_vertices=4, min_contrast=0.10, rho=0.8))
    json.dump(summ, open(MG.OUT + f"shadow_feasibility_{group}.json", "w"), indent=1)
    while len(sheet) % 3: sheet.append(np.zeros_like(sheet[0]))
    cv2.imwrite(MG.OUT + f"SHADOW_WHERE_{group}.png", np.vstack([np.hstack(sheet[k:k + 3]) for k in range(0, len(sheet), 3)]))
    print("SUMMARY", json.dumps({k: summ[k] for k in ("frac_any_view", "per_third_any_view", "per_source")}))

if __name__ == "__main__":
    if sys.argv[1] == "feasibility": feasibility(sys.argv[2])
