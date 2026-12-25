"""Synthetic CLOSED-LID scenes with known labels for px_lines: still lower skin (multi-scale texture, pores, sparkle, creases / vessels), a
dense hanging upper fringe (rigid with the REAL C1 lid poses, + 0.5 px wobble the model does not know), still lower lashes, the shadows of all of
them from the temporal and the near nasal LED, lash transmission 0.33-0.45, light shares nasal / temporal / field drawn per scene, camera blur
1.1 px + defocus, tone curve, sensor noise 3 grey, then real x264 at the video's bit rate. -> scene dict with frames and labelled lines."""
import subprocess, tempfile
from px_lines import *
import px_shadow as PS, torch
torch.set_num_threads(2); torch.set_grad_enabled(False); TT = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)
PO = np.load(DA.LM + "closure/pose/C1_closedM.npz")
def Rm(p):
    x, z = np.radians(p[0]), np.radians(p[1]); return np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
def lgauss(rng, sh, s): a = cv2.GaussianBlur(rng.standard_normal(sh).astype(np.float32), (0, 0), s); return a / a.std()
def scene(seed, box=(620, 740, 330, 230), nf=60, step=4, still_only=False, density=5.0, amp=1.0):
    rng = np.random.default_rng(seed); x0, y0, w, h = box; X, Y = np.meshgrid(np.arange(x0, x0 + w), np.arange(y0, y0 + h)); grid = TT(np.stack([X.ravel(), Y.ravel()], 1)); s0 = rng.integers(20, len(PO["frames"]) - nf * step - 5); poses = PO["pose"][s0:s0 + nf * step:step] * amp
    # still skin (picture coordinates: the lower lid does not move): log reflectance + creases
    tex = 0.05 * lgauss(rng, (h, w), 1.4) + 0.06 * lgauss(rng, (h, w), 4) + 0.1 * lgauss(rng, (h, w), 25); lines = []
    margin = np.stack([np.arange(x0 - 60, x0 + w + 60, 4.0), y0 + 25 + 0.04 * (np.arange(x0 - 60, x0 + w + 60, 4.0) - x0)], 1); ym = lambda x: np.interp(x, margin[:, 0], margin[:, 1]); K = 15; s = S01(K)
    curve = lambda a, ang, L, bend: np.stack([a[0] + np.cumsum(np.r_[0, np.cos(ang + bend * s[1:]) * L / (K - 1)]), a[1] + np.cumsum(np.r_[0, np.sin(ang + bend * s[1:]) * L / (K - 1)])], 1)
    for _ in range(9): q = curve((rng.uniform(x0, x0 + w), rng.uniform(y0 + 45, y0 + h - 60)), rng.uniform(0.2, 2.9), rng.uniform(50, 130), rng.uniform(-.8, .8)); lines.append(dict(kind="surface", q=q, wd=rng.uniform(1.2, 2.6), c=rng.uniform(.08, .3)))
    st = np.ones(w * h, np.float32)
    for l in lines: st *= PS.curve_T(TT(l["q"][None]), torch.ones(1, K, dtype=bool), torch.full((1, K), l["wd"]), torch.full((1, K), 1.2), torch.full((1, K), l["c"]), grid).numpy()
    refl = np.exp(tex - 0.5 * tex.var()) * st.reshape(h, w); sp = np.zeros((h, w), np.float32); n = rng.integers(25, 60); sp[rng.integers(0, h, n), rng.integers(0, w, n)] = rng.uniform(.5, 4, n); sp = cv2.GaussianBlur(sp, (0, 0), 1.3) * 2
    # lashes: q reference px, 3D points at the reference
    ls = []
    nu, nl = int(rng.poisson(density * w / 60)), int(rng.poisson(density * 0.5 * w / 60))
    for k in range(nu + nl):
        up = k < nu; a = rng.uniform(x0 - 30, x0 + w + 30); lean = (a - x0 - w / 2) / w * 0.5; q = curve((a, ym(a) + (0 if up else rng.uniform(18, 30))), np.pi / 2 - lean + rng.normal(0, .3), rng.uniform(80, 210) * (1 if up else .8), rng.normal(0, .45)); hh = rng.uniform(.6, 5.5) if up else rng.uniform(.4, 3); ls.append(dict(kind="lash_up" if up else "lash_lo", q=q, h=hh, X=shell(q, RS + .05 + hh * s ** rng.uniform(.8, 1.4)), rho=rng.uniform(.55, .67), wmm=rng.uniform(.06, .1)))
    wN, wT = rng.uniform(.3, .6), rng.uniform(.15, .4); LI = dict(N=(LED["Nnear"], wN), T=(LED["T"], wT)); im = []; taper = 1 - .65 * s
    for f, p in enumerate(poses):
        R, t = Rm(p), np.array([p[2], p[3], 0.0]); Xs = np.stack([l["X"] @ R.T + t if l["kind"] == "lash_up" else l["X"] for l in ls]); zz = (Xs - CAM.pos) @ CAM.fwd; half = np.array([l["wmm"] for l in ls])[:, None] * taper[None] / 2; rho = TT(np.array([l["rho"] for l in ls])[:, None] * np.ones(K)); light = np.full(w * h, 1 - wN - wT, np.float32); shp = {}
        for k, (L, wt) in LI.items():
            Y3 = onto_shell(L, Xs); q = proj(Y3); lp = np.linalg.norm(Xs - L, axis=-1); gap = np.linalg.norm(Y3 - Xs, axis=-1); n_ = unit(Y3); ok = np.isfinite(q).all(-1) & ((n_ * unit(L - Y3)).sum(-1) > .1) & ((n_ * unit(CAM.pos - Y3)).sum(-1) > .15); sc = CAM.F / 70.0; sg = np.sqrt((0.375 * np.nan_to_num(gap) / lp * sc) ** 2 + 1.2 ** 2)
            light += wt * PS.curve_T(TT(np.nan_to_num(q)), torch.as_tensor(ok), TT(half * (1 + np.nan_to_num(gap) / lp) * sc), TT(sg), rho, grid).numpy(); shp[k] = (q, ok, wt)
        q = proj(Xs) + (cv2.GaussianBlur(rng.standard_normal((len(ls), 2)), (0, 0), .5) * .5)[:, None]; sg = np.sqrt(.5 ** 2 * (CAM.F * np.abs(zz - 81.7) / (zz * 81.7) / 4) ** 2 + 1.1 ** 2); Tl = PS.curve_T(TT(q), torch.ones(q.shape[:2], dtype=bool), TT(half * CAM.F / zz), TT(sg), rho, grid).numpy().reshape(h, w)
        L_ = (.045 * refl * light.reshape(h, w) + sp * .06) * Tl + .0006 * (1 - Tl); g = 14 + 241 * np.clip(L_, 0, 1) ** .45 + rng.normal(0, 3, (h, w)); im.append(np.clip(g, 0, 255).astype(np.uint8))
    sh0 = {}                                                  # the shadows' reference lines: lid at the reference pose (identity), as every line's q
    for k, (L, wt) in LI.items(): Xs = np.stack([l["X"] for l in ls]); Y3 = onto_shell(L, Xs); q = proj(Y3); n_ = unit(Y3); sh0[k] = (q, np.isfinite(q).all(-1) & ((n_ * unit(L - Y3)).sum(-1) > .1) & ((n_ * unit(CAM.pos - Y3)).sum(-1) > .15), wt)
    d = tempfile.mkdtemp(dir=OUT + "data"); w2, h2 = w // 2 * 2, h // 2 * 2; rate = int(10e6 * w2 * h2 / (1920 * 1080)); ff = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w2}x{h2}", "-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-b:v", str(rate), d + "/s.mp4"], input=np.stack(im)[:, :h2, :w2].tobytes()); raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", d + "/s.mp4", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    dec = np.frombuffer(raw, np.uint8).reshape(-1, h2, w2).astype(np.float32); os.remove(d + "/s.mp4"); os.rmdir(d); out = [dict(kind=l["kind"], q=l["q"]) for l in ls] + [dict(kind="surface", q=l["q"]) for l in lines]
    for k, (q, ok, wt) in sh0.items():
        for j, l in enumerate(ls):
            if ok[j].mean() > .7: out.append(dict(kind="shadow_up" if l["kind"] == "lash_up" else "shadow_lo", q=q[j][ok[j]], light=k, caster=j))
    return dict(im=dec, poses=poses[:len(dec)], lines=out, margin=margin, x0=x0, y0=y0, w=w2, h=h2, share=(wN, wT), sway=float(np.ptp(np.percentile(poses[:, 0], [5, 95]))))
if __name__ == "__main__":
    import time; t = time.time(); S = scene(1); print("%.0fs" % (time.time() - t), S["im"].shape, "sway %.1f deg" % S["sway"]); from collections import Counter; print(Counter(l["kind"] for l in S["lines"])); a = [cv2.resize(cv2.cvtColor(u8(S["im"][i] * 1.4), cv2.COLOR_GRAY2BGR), None, fx=2.5, fy=2.5, interpolation=cv2.INTER_NEAREST) for i in (0, 60)]; o = a[0].copy(); C = dict(lash_up=(0, 0, 255), lash_lo=(0, 160, 255), surface=(0, 255, 0), shadow_up=(255, 128, 0), shadow_lo=(255, 0, 255)); [line(o, l["q"][:, 0], l["q"][:, 1], S["x0"], S["y0"], 2.5, C[l["kind"]]) for l in S["lines"]]; cv2.imwrite(REV + "5a_synth_scene.png", hst([text(a[0], "synthetic frame 0"), text(a[1], "frame 60"), text(o, "red lash up, orange lash low, green surface, blue / magenta shadows")]))
