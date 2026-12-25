"""Fast proposal scoring for montecarlo_v2 births (coordinator 2026-12-24: score with sr_lash's crop-local incremental path, keep the
nvdiffrast renderer for the final check).

  FS = FastScorer(B_lin, obs, mask, y_off)          # canvases (picture px rows y_off.., full width); B linear, obs grey, mask 0/1
  FS.set_state(P, wv, rho)                           # current lash set (P (N, K, 3) rig mm, wv (N, K) FULL width mm, rho (N))
  g = FS.gain(P, wv, rho)                            # birth of these strands: Huber-loss decrease (sigma 4) = sr_lash propose(None, .)
  FS.commit()                                        # accept the last gain() call
  loss = FS.crop_loss(P, wv, rho, rect)              # DIFFERENTIABLE (torch) re-implementation of sr_kernels.cu cov2d / raster2d on a
                                                     # rectangle, over the committed state's transmission there (for local refinement)
Image model = sr_lash (SHADER_RENDER RESULTS 2: erf box coverage of tapered capsule segments, thin-lens defocus + PSF + pixel footprint,
per-lash max over segments, lashes compose by transmission products, lid / skin / globe z-buffer occlusion). Agrees with the
nvdiffrast tube renderer at opacity correlation 0.96-0.98 (sr_compare_v2). Optics set to the MEASURED 81.7 mm / 0.5 mm / PSF 1.06."""
import os, sys, math, numpy as np, torch, torch.utils.checkpoint
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shader_render"))
import sr_lash as SL
VIEW = "D:/Komisaruk_Lab/Iris Study/SHADER_RENDER/views/f531_data.npz"
FOCUS, APER, SIG0, SIG_N = 81.7, 0.5, 1.06, 4.0

def _lash_max_cov(seg2, p, zo):
    """max over one lash's segments of sr_kernels.cu cov2d at pixels p (Q, 2), occluder depth zo (Q)"""
    a, b = seg2[:, 0:2], seg2[:, 2:4]; e = b - a; L2 = (e * e).sum(-1).clamp(min=1e-12)
    hh = (((p[None] - a[:, None]) * e[:, None]).sum(-1) / L2[:, None]).clamp(0, 1)
    dv = p[None] - a[:, None] - hh[..., None] * e[:, None]; dd = torch.sqrt((dv * dv).sum(-1) + 1e-12)
    zi = seg2[:, 8:9] + hh * (seg2[:, 9:10] - seg2[:, 8:9]); vis = (zi <= zo[None]).float()
    ww = 0.5 * (seg2[:, 4:5] + hh * (seg2[:, 5:6] - seg2[:, 4:5])); sg = seg2[:, 6:7] + hh * (seg2[:, 7:8] - seg2[:, 6:7])
    sg = torch.sqrt(sg * sg + 1.0 / 12.0) * math.sqrt(2.0)
    return (0.5 * (torch.erf((ww - dd) / sg) + torch.erf((ww + dd) / sg)) * vis).amax(0)

def view_dict(cam, x0, y0, w, h, B_lin, obs, mask, zocc=None, name="view"):
    """a camera-only sr_lash StaticView dict for any crop / pose (no LED shadow channels: one dummy channel, never used);
    zocc None = no occluders (the closure convention for the closed frames)"""
    return dict(x0=int(x0), y0=int(y0), w=int(w), h=int(h), Cd=1, sig_rcv=1.1, cam_pos=np.asarray(cam.pos, float), cam_fwd=np.asarray(cam.fwd, float),
                cam_up=np.asarray(cam.up, float), cam_F=float(cam.F), name=name, orig=np.zeros((1, h, w, 4), np.float32), lite=np.zeros((1, 4), np.float32),
                B=np.asarray(B_lin, np.float32), obs=np.asarray(obs, np.float32), mask=np.asarray(mask, np.float32),
                zocc=None if zocc is None else np.asarray(zocc, np.float32))

class FastScorer:
    @staticmethod
    def tile_align(d):
        """trim the view to whole 16 px tiles: sr_lash's propose() rectangle is tile-aligned and forced to >= 16 px, so near the bottom /
        right edge of a non-multiple-of-16 view it runs past the view and the slices mismatch (fit4 crash 2026-12-24 21:58, 7 vs 16 rows)"""
        h16, w16 = (int(d["h"]) // 16) * 16, (int(d["w"]) // 16) * 16
        if (h16, w16) == (int(d["h"]), int(d["w"])): return d
        d = dict(d)
        for k in ("B", "obs", "mask", "zocc", "role"):
            if d.get(k) is not None: d[k] = np.asarray(d[k])[:h16, :w16]
        for k in ("orig", "E", "G"):
            if d.get(k) is not None: d[k] = np.asarray(d[k])[:, :h16, :w16]
        d["h"], d["w"] = h16, w16; return d
    @classmethod
    def from_dict(cls, d, l_lash_grey=8.0):
        s = cls.__new__(cls); d = cls.tile_align(d); s.mask_lost = 0.0; s.v = SL.StaticView(d, "cuda"); s._init_r(l_lash_grey); return s
    @classmethod
    def from_static(cls, path, B_lin, obs, mask, l_lash_grey=8.0):
        """a prebuilt sr_static view (e.g. the tall f531 view, rows 0-575, with the Unity occluder z-buffer); B / obs / mask replaced"""
        z = np.load(path, allow_pickle=False); d = {k: z[k] for k in z.files}
        for k in ("x0", "y0", "w", "h", "Cd"): d[k] = int(d[k])
        d["sig_rcv"] = float(d["sig_rcv"]); d["cam_F"] = float(d["cam_F"]); d["name"] = str(d.get("name", ""))
        d["B"] = np.asarray(B_lin, np.float32); d["obs"] = np.asarray(obs, np.float32); d["mask"] = np.asarray(mask, np.float32)
        for k in ("E", "G", "role", "albedo"): d.pop(k, None)
        d["orig"] = d["orig"][:1]; d["lite"] = d["lite"][:1]; d["Cd"] = 1            # camera only: one dummy channel
        return cls.from_dict(d, l_lash_grey)
    def set_B(s, B_lin):
        B_ = torch.as_tensor(np.asarray(B_lin, np.float32) if not torch.is_tensor(B_lin) else B_lin, dtype=torch.float32, device=s.dev)
        s.v.B = B_[:s.v.h, :s.v.w].contiguous()
    def _init_r(s, l_lash_grey):
        s.R = SL.LashRenderer(s.v, focus=FOCUS, aper=APER, sig0=SIG0, l_lash_grey=l_lash_grey, shadows=False, glint_bites=False, sigma_n=SIG_N, occlusion=True)
        s.dev = s.v.dev
    def __init__(s, B_lin, obs, mask, y_off=0, view_path=VIEW, l_lash_grey=8.0):
        z = np.load(view_path, allow_pickle=False); d = {k: z[k] for k in z.files}
        for k in ("x0", "y0", "w", "h", "Cd"): d[k] = int(d[k])
        d["sig_rcv"] = float(d["sig_rcv"]); d["cam_F"] = float(d["cam_F"]); d["name"] = "mc2_fastscore"
        y0, h, x0, w = d["y0"], d["h"], d["x0"], d["w"]; r0, r1 = y0 - y_off, y0 - y_off + h
        assert r0 >= 0 and r1 <= B_lin.shape[0] and x0 == 0 and w == B_lin.shape[1], (r0, r1, B_lin.shape)
        d["B"] = np.asarray(B_lin[r0:r1], np.float32); d["obs"] = np.asarray(obs[r0:r1], np.float32); d["mask"] = np.asarray(mask[r0:r1], np.float32)
        s.mask_lost = float(np.asarray(mask).sum() - d["mask"].sum())                       # mask pixels outside the sr band crop
        s.v = SL.StaticView(d, "cuda")
        s._init_r(l_lash_grey)
    def set_state(s, P, wv, rho):
        if P.shape[0] == 0:                                                                 # sr_lash needs >= 1 lash: one of darkness 0
            P = torch.zeros(1, 21, 3, device=s.dev); P[..., 2] = 50.0; P[..., 0] = torch.linspace(0, 1, 21, device=s.dev); wv = torch.full((1, 21), 0.09, device=s.dev); rho = torch.zeros(1, device=s.dev)
        return s.R.set_state(dict(P=P.detach().float().contiguous(), wv=wv.detach().float().contiguous(), rho=rho.detach().float().contiguous()))
    def in_band(s, P):
        """True if any part of the strands projects inside the sr band crop (else sr_lash's rectangle is empty)"""
        q, _ = s.v.cam.proj(P.detach()); q = q.reshape(-1, 2); v = s.v
        return bool(((q[:, 0] >= v.x0) & (q[:, 0] < v.x0 + v.w) & (q[:, 1] >= v.y0) & (q[:, 1] < v.y0 + v.h)).any())
    def gain(s, P, wv, rho):
        if not s.in_band(P): s.R._pending = None; return 0.0          # nothing of it inside the scored band: no data, gain 0
        try: return s.R.propose(None, dict(P=P.detach().float().contiguous(), wv=wv.detach().float().contiguous(), rho=rho.detach().float().contiguous()))
        except RuntimeError: s.R._pending = None; return 0.0            # rectangle at / beyond the view edge (sr_lash slice mismatch)
    def commit(s): s.R.accept()
    def removal_gain(s, i):
        """loss decrease if strand i of the current state is REMOVED (keep value = -this); call commit() to apply. A strand with nothing
        inside this view has no data here: 0 (sr_lash's rectangle would be empty: fit4 crash 2026-12-24 22:4x)"""
        if not s.in_band(s.R.state["lashes"]["P"][i:i + 1]): s.R._pending = None; return 0.0
        try: return s.R.propose(i, None)
        except RuntimeError: s.R._pending = None; return 0.0
    def rect_of(s, P, pad=30):
        q, _ = s.v.cam.proj(P.detach()); q = q.reshape(-1, 2).cpu().numpy(); v = s.v
        x0 = int(max(v.x0, np.floor(q[:, 0].min()) - pad)); x1 = int(min(v.x0 + v.w, np.ceil(q[:, 0].max()) + pad))
        y0 = int(max(v.y0, np.floor(q[:, 1].min()) - pad)); y1 = int(min(v.y0 + v.h, np.ceil(q[:, 1].max()) + pad))
        return None if (x1 - x0 < 8 or y1 - y0 < 8) else (x0, y0, x1 - x0, y1 - y0)
    def crop_T(s, P, wv, rho, rect):
        """torch version of raster2d on rect: T_new (h, w) of the given strands (differentiable w.r.t. P, wv, rho). Per lash under
        gradient checkpointing (memory N x pixels, not N x segments x pixels x intermediates: a 20-strand clump OOMed at 2 GB)"""
        seg2, _, segl, rho_ = s.R.segments(P, wv, rho); x0, y0, w, h = rect; v = s.v
        ys, xs = torch.meshgrid(torch.arange(y0, y0 + h, device=s.dev, dtype=torch.float32), torch.arange(x0, x0 + w, device=s.dev, dtype=torch.float32), indexing="ij")
        p = torch.stack([xs.reshape(-1), ys.reshape(-1)], -1)                                  # (Q, 2)
        zo = v.zocc[y0 - v.y0:y0 - v.y0 + h, x0 - v.x0:x0 - v.x0 + w].reshape(-1)
        N = P.shape[0]; K1 = seg2.shape[0] // N; S = torch.zeros(h * w, device=s.dev)
        for l in range(N):
            g = seg2[l * K1:(l + 1) * K1]
            m = torch.utils.checkpoint.checkpoint(_lash_max_cov, g, p, zo, use_reentrant=False) if torch.is_grad_enabled() and g.requires_grad else _lash_max_cov(g, p, zo)
            S = S + torch.log1p(-(rho_[l] * m).clamp(max=0.999))
        return torch.exp(S).reshape(h, w)
    def crop_loss(s, P, wv, rho, rect, corr=None):
        """corr (h, w): optional multiplicative LOCAL background correction (the background is a nuisance: re-adapted per proposal)"""
        x0, y0, w, h = rect; v = s.v; sl = (slice(y0 - v.y0, y0 - v.y0 + h), slice(x0 - v.x0, x0 - v.x0 + w))
        T = torch.exp(s.R.state["S_cam"][sl])
        if P is not None: T = T * s.crop_T(P, wv, rho, rect)
        B = v.B[sl] if corr is None else v.B[sl] * corr
        pred = SL.enc(B * T + s.R.l_lash * (1 - T)); r = (pred - v.obs[sl]) / SIG_N
        return ((torch.sqrt(1 + r * r) - 1) * v.mask[sl]).sum()

KNOT_BG = 20.0
class LocalBG(torch.nn.Module):
    """multiplicative correction exp(bicubic(g)) of the background on a crop, knots 20 px + second-difference penalty: the SAME
    resolution limit as mc2_background (it cannot draw a lash, it can absorb a region's mean darkening)"""
    def __init__(s, h, w, dev):
        super().__init__(); s.h, s.w = h, w; s.g = torch.nn.Parameter(torch.zeros(int(h / KNOT_BG) + 4, int(w / KNOT_BG) + 4, device=dev))
    def forward(s):
        f = torch.nn.functional.interpolate(s.g[None, None], size=(int((s.g.shape[0] - 1) * KNOT_BG), int((s.g.shape[1] - 1) * KNOT_BG)), mode="bicubic", align_corners=True)
        o = int(1.5 * KNOT_BG); return torch.exp(f[0, 0, o:o + s.h, o:o + s.w])
    def penalty(s):
        g = s.g; return ((g[:, 2:] - 2 * g[:, 1:-1] + g[:, :-2]) ** 2).sum() + ((g[2:] - 2 * g[1:-1] + g[:-2]) ** 2).sum()
