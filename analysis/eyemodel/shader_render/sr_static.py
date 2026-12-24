"""shader_render/sr_static.py -- build a StaticView (sr_lash) for one view on the CPU (no GPU needed): the lash-independent part.

  G-buffer      numpy z-buffer rasteriser of the Unity export meshes (mc2_scene: head proxy, lid-margin strip, sclera), with the iris
                and pupil replaced by the ANALYTIC refracted iris (camera ray refracted at the BN anterior conic, n 1.3375 reduced eye,
                onto the iris plane 3.6 mm behind the apex; pupil radius true): fixes the x1.1 the rasterised iris lacks (mc2 check).
  receivers     per diffuse LED: the shadow-path origin (the surface point; for the iris the CORNEAL ENTRY point of the refracted
                light path, fixed-point solve as UNITY_PORTS/04) and the LED irradiance weight cd cos^n(beam) max(0, n.l) / r^2.
  glints        optional (model background): per glint source (T, N face, M = T's hot-mirror image) the analytic P1 radiance with the
                camera PSF (sr_glint_emulate calibration) and the corneal reflection point as the bite origin.
  background    'data': linear light of a given lash-free grey image (e.g. v1's f531 background, upsampled); 'model': Lambert LED
                shading x per-role albedo fitted to a target frame + glints.
Usage: build_f531(...) -> dict for sr_lash.StaticView; or run as a script to write SHADER_RENDER/views/f531_<bg>.npz."""
import os, sys, json, numpy as np
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eyeoptics as EO
SC = EO.SC
OUT = "D:/Komisaruk_Lab/Iris Study/SHADER_RENDER/"
N_EYE = 1.3375; IRIS_DEPTH = 3.6; NEXP = np.log(0.5) / np.log(np.cos(np.radians(25.0)))

def raster(cam, meshes, x0, y0, w, h):
    """z-buffer of the meshes (list of (V, N, T, role_id)) over the crop: role (h, w) (-1 none), position, normal (h, w, 3), depth"""
    zb = np.full(h * w, np.inf); rid = np.full(h * w, -1); pos = np.zeros((h * w, 3)); nrm = np.zeros((h * w, 3))
    for V, Nv, T, role in meshes:
        q, z = cam.proj(V); qx, qy = q[:, 0], q[:, 1]
        A, B, C = T[:, 0], T[:, 1], T[:, 2]
        ok = (z[A] > 1) & (z[B] > 1) & (z[C] > 1)
        bx0 = np.floor(np.minimum(np.minimum(qx[A], qx[B]), qx[C])).astype(int); bx1 = np.ceil(np.maximum(np.maximum(qx[A], qx[B]), qx[C])).astype(int)
        by0 = np.floor(np.minimum(np.minimum(qy[A], qy[B]), qy[C])).astype(int); by1 = np.ceil(np.maximum(np.maximum(qy[A], qy[B]), qy[C])).astype(int)
        bx0 = np.maximum(bx0, x0); by0 = np.maximum(by0, y0); bx1 = np.minimum(bx1, x0 + w - 1); by1 = np.minimum(by1, y0 + h - 1)
        ok &= (bx1 >= bx0) & (by1 >= by0)
        idx = np.nonzero(ok)[0]
        for ch in np.array_split(idx, max(1, len(idx) // 20000)):
            nx = bx1[ch] - bx0[ch] + 1; ny = by1[ch] - by0[ch] + 1; n = nx * ny
            if n.sum() == 0: continue
            tri = np.repeat(ch, n); off = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n); nxr = np.repeat(nx, n)
            px = np.repeat(bx0[ch], n) + off % nxr; py = np.repeat(by0[ch], n) + off // nxr
            a, b, c = A[tri], B[tri], C[tri]
            ax, ay, bxv, byv, cx, cy = qx[a], qy[a], qx[b], qy[b], qx[c], qy[c]
            den = (byv - cy) * (ax - cx) + (cx - bxv) * (ay - cy); den = np.where(np.abs(den) < 1e-12, 1e-12, den)
            l1 = ((byv - cy) * (px - cx) + (cx - bxv) * (py - cy)) / den; l2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / den; l3 = 1 - l1 - l2
            ins = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
            if not ins.any(): continue
            tri, px, py, l1, l2, l3, a, b, c = tri[ins], px[ins], py[ins], l1[ins], l2[ins], l3[ins], a[ins], b[ins], c[ins]
            iz = l1 / z[a] + l2 / z[b] + l3 / z[c]; zz = 1 / iz                                   # perspective-correct depth
            p1, p2, p3 = l1 / z[a] * zz, l2 / z[b] * zz, l3 / z[c] * zz
            pix = (py - y0) * w + (px - x0)
            order = np.lexsort((zz, pix)); pix, zz = pix[order], zz[order]; first = np.r_[True, pix[1:] != pix[:-1]]
            sel = order[first]; pix = pix[first]; zz = zz[first]
            better = zz < zb[pix]; sel, pix, zz = sel[better], pix[better], zz[better]
            zb[pix] = zz; rid[pix] = role
            pos[pix] = p1[sel, None] * V[a[sel]] + p2[sel, None] * V[b[sel]] + p3[sel, None] * V[c[sel]]
            nn = p1[sel, None] * Nv[a[sel]] + p2[sel, None] * Nv[b[sel]] + p3[sel, None] * Nv[c[sel]]; nrm[pix] = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
    return rid.reshape(h, w), pos.reshape(h, w, 3), nrm.reshape(h, w, 3), zb.reshape(h, w)

def refracted_iris(eye, cam, x0, y0, w, h):
    """camera rays of the crop refracted at the anterior conic (n 1.3375) onto the iris plane: iris point, inside ray, 'pupil' flag"""
    o, d, X, Y = EO.cam_rays(cam, np.arange(x0, x0 + w, dtype=float), np.arange(y0, y0 + h, dtype=float))
    t, P, n = eye.isect(0, o, d); d1 = EO.unit(EO.Eye.refract(d, n, 1 / N_EYE))
    c = eye.A + IRIS_DEPTH * eye.a; s = ((c - P) @ eye.a) / np.where(np.abs(d1 @ eye.a) > 1e-9, d1 @ eye.a, np.nan)
    Xi = P + s[:, None] * d1; rho = np.linalg.norm((Xi - c) - ((Xi - c) @ eye.a)[:, None] * eye.a, axis=1)
    hit = np.isfinite(t) & np.isfinite(s) & (s > 0) & (rho < 5.9)
    return hit.reshape(h, w), (rho < eye.rp).reshape(h, w), Xi.reshape(h, w, 3), t.reshape(h, w)

def corneal_entry(eye, X, Lpos, iters=5):
    """corneal entry points E (n, 3) of the refracted light paths from LED Lpos to iris points X (n, 3); valid flag"""
    w = EO.unit(Lpos - X); u = w.copy(); E = X.copy(); ok = np.ones(len(X), bool)
    for _ in range(iters):
        t, P, nO = eye.isect(0, X, u)                    # exit through the anterior conic from inside
        ok &= np.isfinite(t); E = np.where(ok[:, None], P, E)
        wo = EO.Eye.refract(u, -nO, N_EYE); bad = ~np.all(np.isfinite(wo), 1); ok &= ~bad
        wo = np.where(bad[:, None], u, wo); u = EO.unit(u + (w - wo) / N_EYE)
    lim = np.linalg.norm((E - eye.A) - ((E - eye.A) @ eye.a)[:, None] * eye.a, axis=1) < 6.0
    return E, ok & lim

def led_weight(L, X, nrm):
    d = L["pos"] - X; r2 = (d * d).sum(-1); l = d / np.sqrt(r2)[:, None]; ct = np.clip(-(l @ EO.unit(L["axis"])), 0, 1)
    return L["cd"] * ct ** NEXP * np.clip((nrm * l).sum(-1), 0, None) / r2

def build(scene=None, x0=0, y0=30, w=1451, h=352, bg_lin=None, obs=None, mask=None, model_bg=False, glints=False, target=None, name="f531"):
    sc = scene or SC.Scene(); cam = sc.cam; eye, _, _ = EO.bn_eye(sc)
    roles = ["head", "margin", "sclera"]; meshes = []
    for i, r in enumerate(roles):
        V, Nn, T, _ = sc.merged([r]); meshes.append((V, Nn, T, i))
    rid, pos, nrm, zb = raster(cam, meshes, x0, y0, w, h)
    hit, pupil, Xi, tc = refracted_iris(eye, cam, x0, y0, w, h)
    # the iris (through the cornea) wins where the cornea is the first surface (cornea depth < the opaque meshes' depth)
    oc = np.broadcast_to(cam.pos, (h, w, 3)); dcam = np.where(rid >= 0, np.linalg.norm(pos - oc, axis=-1), np.inf)
    use_iris = hit & (tc < dcam)
    role = np.where(use_iris, np.where(pupil, 4, 3), rid)                     # 0 head 1 margin 2 sclera 3 iris 4 pupil
    nrm_i = np.broadcast_to(-eye.a, (h, w, 3))
    leds = [L for L in sc.leds() if L["kind"] == "led"]
    Ch = len(leds); orig = np.zeros((Ch, h, w, 4), np.float32); E = np.zeros((Ch, h, w), np.float32); lite = []
    surf = (role >= 0) & (role <= 2); iris = role == 3
    for c, L in enumerate(leds):
        O = np.where(surf[..., None], pos, 0.0); val = surf.copy()
        if iris.any():
            Ei, ok = corneal_entry(eye, Xi[iris], L["pos"]); tmp = O[iris]; tmp[ok] = Ei[ok]; O[iris] = tmp; vv = val[iris]; vv[:] = ok; val[iris] = vv
        orig[c, ..., :3] = O; orig[c, ..., 3] = val
        Ewt = np.zeros((h, w)); Ewt[surf] = led_weight(L, pos[surf], nrm[surf])
        if iris.any(): Ewt[iris] = led_weight(L, Xi[iris], nrm_i[iris]) * 0.96          # (1 - R) at the cornea
        E[c] = Ewt * orig[c, ..., 3]; lite.append([*L["pos"], L["radius"]])
    # receiver blur: camera PSF + defocus of the median receiver depth
    zr = np.where(role >= 0, ((np.where(use_iris[..., None], Xi, pos) - cam.pos) @ cam.fwd), np.nan); zmed = float(np.nanmedian(zr))
    sd = 3.2 * cam.F * abs(zmed - 73.0) / (zmed * 73.0) / 4.0; sig_rcv = float(np.hypot(1.1, sd))
    d = dict(x0=x0, y0=y0, w=w, h=h, Cd=Ch, sig_rcv=sig_rcv, cam_pos=cam.pos, cam_fwd=cam.fwd, cam_up=cam.up, cam_F=cam.F, name=name,
             orig=orig, lite=np.array(lite, np.float32), E=E, role=role,
             zocc=np.where(np.isfinite(zb), zb, 1e9).astype(np.float32))      # camera depth of the opaque meshes (head, margin, sclera): lash z-buffer
    if model_bg:
        # Lambert LED shading (no lashes) x a per-role albedo fitted to the target grey frame (lash-free pixels: below the lashes too)
        shade = E.sum(0) / np.pi
        B = np.zeros((h, w)); alb = {}
        tl = None if target is None else np.clip((target.astype(float) - 14) / 241, 1e-4, 1) ** (1 / 0.45)
        for r in range(5):
            m = (role == r) & (shade > 0)
            if not m.any(): continue
            a = float(np.median(tl[m] / shade[m])) if tl is not None else 0.4; alb[r] = a; B[m] = a * shade[m]
        d["albedo"] = json.dumps(alb)
        d["B"] = B.astype(np.float32)
    else: d["B"] = np.asarray(bg_lin, np.float32)
    if glints:
        gl = glint_layers(sc, eye, cam, x0, y0, w, h); d["G"] = gl["G"]
        d["orig"] = np.concatenate([d["orig"], gl["orig_g"]], 0); d["lite"] = np.concatenate([d["lite"], gl["lite_g"]], 0)
    if obs is not None: d["obs"] = np.asarray(obs, np.float32)
    d["mask"] = np.ones((h, w), np.float32) if mask is None else np.asarray(mask, np.float32)
    return d

def glint_layers(sc, eye, cam, x0, y0, w, h):
    """per glint source: analytic P1 radiance with the PSF gather (UNITY_PORTS/01 calibration) and the bite origin (the corneal
    reflection point of the central ray); appended as extra channels after the diffuse LEDs"""
    import sr_glint_emulate as GE
    srcs = [("T", GE.FT, 1.5), ("N", GE.FN, 2.8), ("M", GE.FM, 1.5)]
    xs = np.arange(x0, x0 + w, dtype=float); ys = np.arange(y0, y0 + h, dtype=float)
    o, dd, _, _ = EO.cam_rays(cam, xs, ys); t, P0, n0 = eye.isect(0, o, dd); ok = np.isfinite(t)
    G, O, lite = [], [], []
    for nm, F, rad in srcs:
        def one(o_, d_):
            tt, Pc, nc = eye.isect(0, o_, d_); R1 = GE.schlick(EO.fresnel0(1, EO.N_COR), -(d_ * nc).sum(-1)); r1 = EO.Eye.reflect(d_, nc)
            return np.nan_to_num(np.where(np.isfinite(tt), R1 * F["L"] * GE.hit_ellipse(Pc, r1, F), 0))
        acc = np.zeros(h * w); sw = 0
        for j in range(-2, 3):
            for i in range(-2, 3):
                wt = np.exp(-0.5 * (i * i + j * j)); oo, d2, _, _ = EO.cam_rays(cam, xs + i * 1.28, ys + j * 1.92); acc += wt * one(oo, d2); sw += wt
        g = (acc / sw).reshape(h, w); G.append(g)
        Om = np.zeros((h, w, 4), np.float32); Om[..., :3] = np.where(ok[:, None], P0, 0).reshape(h, w, 3); Om[..., 3] = (g > 1e-3) & ok.reshape(h, w); O.append(Om)
        lite.append([*F["c"], rad])
    return dict(G=np.array(G, np.float32), orig_g=np.array(O, np.float32), lite_g=np.array(lite, np.float32))
