"""shader_render/sr_lash.py -- FAST lash forward renderer for the Monte Carlo (CUDA kernels in sr_kernels.cu, driven from torch).

    view = StaticView.load(path)            # or StaticView.build(...): everything that does not depend on the lashes, once per view
    R = LashRenderer(view)
    img = R.render(lashes)                   # camera grey (h, w) of the lash band at FULL camera resolution
    ll = R.loglik(lashes)                    # robust log-likelihood vs view.obs (GPU reduction)
    R.set_state(lashes); d = R.propose(i, lash_i_new); R.accept()     # single-lash fast path (local maps only)

Image formation (linear light L, camera grey = 14 + 241 L^0.45):
    L = (B * Sh + sum_g G_g T_g) * T_cam + l_lash (1 - T_cam)
  T_cam   camera-ray transmission: prod over lashes (1 - rho_l max_{segments of l} cov), cov = analytic coverage of the tapered
          segment's box profile (width w(t) F / z) convolved with a Gaussian of sigma^2 = sigma_defocus(z)^2 + PSF^2 + n^T Sigma_motion n
          + 1/12 (the pixel footprint): 1/2 [erf((w/2 + d)/(sqrt2 s)) + erf((w/2 - d)/(sqrt2 s))], d = distance to the segment (capsule).
          The lid-frame polylines are those of v1 (mc_geom), so the appearance parameters (w 0.09 mm, rho 0.4, hair grey 8) carry over.
  Sh      LED shadow ratio at the visible surface: sum_LED E_LED T_LED / sum_LED E_LED, T_LED = prod over lashes (1 - rho covLED),
          covLED = exact fraction of the LED disc (radius r_LED) seen from the receiver point that the lash tube covers (a locally
          straight angular band); for iris receivers the origin is the CORNEAL ENTRY point of the refracted light path (fixed point,
          the same solve as UNITY_PORTS/04), so shadows on the iris are cast through the refracting cornea. Blurred by the receiver's
          camera PSF (+ defocus).
  G_g T_g glints (analytic corneal mirror of the LED faces, UNITY_PORTS/01 calibration), each bitten by the lashes on its LED path
          (origin = the corneal reflection point, light = the LED or its hot-mirror image).
  B       the lash-free background: the view's DATA background (as v1/v2) or the analytic model background.
Motion blur: per-vertex Gaussian covariance of the sub-step positions over the exposure (analytic, one evaluation per segment).
Acceleration: 16 x 16 tiles, ordered per-tile segment lists (camera) and per-(LED, tile) lists from a receiver-sphere / shadow-capsule
test (3D). Dispatches are ~ms (TDR-safe)."""
import os, math, json, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
BLACK, SPAN, GAM = 14.0, 241.0, 0.45
FOCUS, APER, SIG0 = 73.0, 3.2, 1.1
CAP2D, CAP3D = 768, 768
_ext = None

def ext():
    """compile (once; cached in TORCH_EXTENSIONS_DIR) and load the CUDA kernels"""
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        src = open(os.path.join(HERE, "sr_kernels.cu"), encoding="utf-8").read()
        decl = ("std::vector<torch::Tensor> bin2d(torch::Tensor seg, int x0, int y0, int w, int h, int cap);\n"
                "torch::Tensor raster2d(torch::Tensor seg, torch::Tensor segl, torch::Tensor rho, torch::Tensor cnt, torch::Tensor lst, int cap, int x0, int y0, int w, int h, torch::Tensor zocc, int zx, int zy);\n"
                "std::vector<torch::Tensor> bin3d(torch::Tensor seg, torch::Tensor tsph, torch::Tensor lite, int cap);\n"
                "torch::Tensor raster3d(torch::Tensor seg, torch::Tensor segl, torch::Tensor rho, torch::Tensor orig, torch::Tensor lite, torch::Tensor cnt, torch::Tensor lst, int cap);\n")
        _ext = load_inline("sr_lash_kernels_v2", cpp_sources=decl, cuda_sources=src, functions=["bin2d", "raster2d", "bin3d", "raster3d"],
                           extra_cuda_cflags=["-O3", "--use_fast_math", "-allow-unsupported-compiler"], verbose=False)
    return _ext

def enc(L): return BLACK + SPAN * torch.clamp(L, 1e-6, None) ** GAM
def dec(g): return torch.clamp((torch.as_tensor(g, dtype=torch.float32) - BLACK) / SPAN, 1e-4, None) ** (1.0 / GAM)

def gauss_blur(img, sig):
    if sig <= 0.05: return img
    r = max(1, int(math.ceil(3 * sig))); x = torch.arange(-r, r + 1, device=img.device, dtype=img.dtype); k = torch.exp(-0.5 * (x / sig) ** 2); k = k / k.sum()
    im = img[None, None]; im = torch.nn.functional.conv2d(torch.nn.functional.pad(im, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    im = torch.nn.functional.conv2d(torch.nn.functional.pad(im, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1)); return im[0, 0]

class Cam:
    """mc2_scene camera convention: picture px x right, y down; x_pic = W - 1 - sx, y_pic = H - sy"""
    W, H = 1451, 1080
    def __init__(s, pos, fwd, up, F, dev):
        T = lambda a: torch.as_tensor(np.asarray(a, np.float64), dtype=torch.float32, device=dev)
        fwd = np.asarray(fwd, float); fwd = fwd / np.linalg.norm(fwd); up = np.asarray(up, float); up = up - (up @ fwd) * fwd; up /= np.linalg.norm(up)
        s.C, s.fw, s.up, s.rt, s.F = T(pos), T(fwd), T(up), T(np.cross(up, fwd)), float(F)
    def proj(s, P):
        v = P - s.C; z = (v * s.fw).sum(-1); sx = s.W / 2 + s.F * (v * s.rt).sum(-1) / z; sy = s.H / 2 + s.F * (v * s.up).sum(-1) / z
        return torch.stack([s.W - 1 - sx, s.H - sy], -1), z

class StaticView:
    """everything per view that the lashes do not change (tensors on dev). Fields:
       x0, y0, w, h (band crop, picture px), cam (pos, fwd, up, F), B (h, w) linear background, obs (h, w) grey or None, mask (h, w),
       orig (Ch, h, w, 4) shadow / glint path origins + valid, lite (Ch, 4) light position + radius, E (Cd, h, w) diffuse weights of the
       first Cd channels, G (Ch - Cd, h, w) glint radiance of the others, sig_rcv (scalar px) receiver blur, tsph (Ch, T, 4)"""
    KEYS = ("B", "obs", "mask", "orig", "lite", "E", "G", "zocc")
    def __init__(s, d, dev="cuda"):
        s.dev = torch.device(dev); s.meta = {k: d[k] for k in ("x0", "y0", "w", "h", "Cd", "sig_rcv", "cam_pos", "cam_fwd", "cam_up", "cam_F", "name") if k in d}
        s.x0, s.y0, s.w, s.h, s.Cd = (int(d[k]) for k in ("x0", "y0", "w", "h", "Cd")); s.sig_rcv = float(d["sig_rcv"])
        for k in s.KEYS: setattr(s, k, None if d.get(k) is None else torch.as_tensor(np.asarray(d[k]), dtype=torch.float32, device=s.dev))
        s.cam = Cam(d["cam_pos"], d["cam_fwd"], d["cam_up"], d["cam_F"], s.dev)
        if s.zocc is None: s.zocc = torch.full((s.h, s.w), 1e9, device=s.dev)     # no occluders
        s.zocc = torch.where(torch.isfinite(s.zocc), s.zocc, torch.full_like(s.zocc, 1e9)).contiguous()
        s.ntx, s.nty = (s.w + 15) // 16, (s.h + 15) // 16
        s.tsph = s._tile_spheres()
    def _tile_spheres(s):
        Ch = s.orig.shape[0]; ph, pw = s.nty * 16 - s.h, s.ntx * 16 - s.w
        O = torch.nn.functional.pad(s.orig.permute(0, 3, 1, 2), (0, pw, 0, ph)).permute(0, 2, 3, 1)               # (Ch, H16, W16, 4)
        O = O.reshape(Ch, s.nty, 16, s.ntx, 16, 4).permute(0, 1, 3, 2, 4, 5).reshape(Ch, s.nty * s.ntx, 256, 4)
        v = O[..., 3] > 0.5; n = v.sum(-1).clamp(min=1); C = (O[..., :3] * v[..., None]).sum(2) / n[..., None]
        R = torch.where(v, (O[..., :3] - C[:, :, None]).norm(dim=-1), torch.zeros_like(v, dtype=torch.float32)).amax(-1)
        return torch.cat([C, torch.where(v.any(-1), R, torch.full_like(R, -1.0))[..., None]], -1).contiguous()
    def save(s, path):
        out = {k: (getattr(s, k).cpu().numpy() if getattr(s, k) is not None else None) for k in s.KEYS}; out = {k: v for k, v in out.items() if v is not None}
        np.savez_compressed(path, **out, **{k: np.asarray(v) for k, v in s.meta.items()})
    @staticmethod
    def load(path, dev="cuda"):
        z = np.load(path, allow_pickle=False); d = {k: z[k] for k in z.files}
        for k in ("x0", "y0", "w", "h", "Cd"): d[k] = int(d[k])
        d["sig_rcv"] = float(d["sig_rcv"]); d["cam_F"] = float(d["cam_F"]); d["name"] = str(d.get("name", ""))
        return StaticView(d, dev)

class LashRenderer:
    def __init__(s, view, focus=FOCUS, aper=APER, sig0=SIG0, l_lash_grey=8.0, shadows=True, glint_bites=True, sigma_n=3.0, ll_scale=1.0, occlusion=True):
        s.occlusion = occlusion; s.v = view; s.focus, s.aper, s.sig0 = focus, aper, sig0; s.l_lash = float(dec(l_lash_grey)); s.shadows, s.glint_bites = shadows, glint_bites
        s.sigma_n, s.ll_scale = sigma_n, ll_scale; s.E = ext(); s.state = None
    # ------------------------------------------------------------------------------------ geometry -> segment arrays
    def segments(s, P, wv, rho, Psub=None, sw=None):
        """P (N, K, 3) mean centre lines (rig frame, posed for this view), wv (N, K) full diameter mm, rho (N);
        optional Psub (S, N, K, 3) sub-step positions over the exposure with weights sw (S) -> motion covariance.
        Returns seg2d (M, 8), seg3d (M, 8), segl (M) int32 (lash-major), rho"""
        cam = s.v.cam; N, K, _ = P.shape
        q, z = cam.proj(P); F = cam.F
        wpx = wv * F / z; sd = s.aper * F * (z - s.focus).abs() / (z * s.focus) / 4.0; sig2 = sd ** 2 + s.sig0 ** 2
        a, b = q[:, :-1], q[:, 1:]; e = b - a; nrm = torch.stack([-e[..., 1], e[..., 0]], -1); nrm = nrm / nrm.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        if Psub is not None:
            qs, _ = cam.proj(Psub); swt = torch.as_tensor(sw, dtype=torch.float32, device=P.device).view(-1, 1, 1, 1); swt = swt / swt.sum()
            mu = (qs * swt).sum(0); dq = qs - mu; Sig = (swt[..., None] * dq[..., :, None] * dq[..., None, :]).sum(0)     # (N, K, 2, 2)
            q = mu; a, b = q[:, :-1], q[:, 1:]
            def nSn(S_, n_): return (n_[..., :, None] * S_ * n_[..., None, :]).sum((-1, -2))
            sa2 = sig2[:, :-1] + nSn(Sig[:, :-1], nrm); sb2 = sig2[:, 1:] + nSn(Sig[:, 1:], nrm)
        else: sa2, sb2 = sig2[:, :-1], sig2[:, 1:]
        seg2 = torch.cat([a, b, wpx[:, :-1, None], wpx[:, 1:, None], sa2.sqrt()[..., None], sb2.sqrt()[..., None], z[:, :-1, None], z[:, 1:, None]], -1).reshape(-1, 10).contiguous()
        seg3 = torch.cat([P[:, :-1], P[:, 1:], 0.5 * wv[:, :-1, None], 0.5 * wv[:, 1:, None]], -1).reshape(-1, 8).contiguous()
        segl = torch.arange(N, device=P.device, dtype=torch.int32)[:, None].expand(N, K - 1).reshape(-1).contiguous()
        return seg2, seg3, segl, rho.float().contiguous()
    def _nozocc(s):
        if not hasattr(s, "_zinf"): s._zinf = torch.full_like(s.v.zocc, 1e9)
        return s._zinf
    # ------------------------------------------------------------------------------------ maps
    def maps(s, seg2, seg3, segl, rho, x0=None, y0=None, w=None, h=None):
        """(segments as returned by segments())"""
        """log-transmission maps: S_cam (h, w) and S_ch (Ch, h, w) on the band (or a tile-aligned sub-rectangle)"""
        v = s.v; x0 = v.x0 if x0 is None else x0; y0 = v.y0 if y0 is None else y0; w = v.w if w is None else w; h = v.h if h is None else h
        zo = v.zocc if s.occlusion else s._nozocc()
        cnt, lst = s.E.bin2d(seg2, x0, y0, w, h, CAP2D); S_cam = s.E.raster2d(seg2, segl, rho, cnt, lst, CAP2D, x0, y0, w, h, zo, x0 - v.x0, y0 - v.y0)
        if not (s.shadows or s.glint_bites): return S_cam, None
        ox, oy = (x0 - v.x0) // 16, (y0 - v.y0) // 16; ntx, nty = (w + 15) // 16, (h + 15) // 16
        orig = v.orig[:, y0 - v.y0:y0 - v.y0 + h, x0 - v.x0:x0 - v.x0 + w].contiguous()
        if (w, h) == (v.w, v.h): tsph = v.tsph
        else:
            idx = ((oy + torch.arange(nty, device=v.dev))[:, None] * v.ntx + ox + torch.arange(ntx, device=v.dev)[None]).reshape(-1)
            tsph = v.tsph[:, idx].contiguous()
        c3, l3 = s.E.bin3d(seg3, tsph, v.lite, CAP3D); S_ch = s.E.raster3d(seg3, segl, rho, orig, v.lite, c3, l3, CAP3D)
        if not s.shadows: S_ch[:v.Cd] = 0
        if not s.glint_bites: S_ch[v.Cd:] = 0
        return S_cam, S_ch
    def compose(s, S_cam, S_ch, sl=None):
        v = s.v; sl = sl or (slice(None), slice(None)); B = v.B[sl]; Tc = torch.exp(S_cam)
        if S_ch is None or v.E is None: base = B
        else:
            Ed = v.E[(slice(None),) + sl]; num = (Ed * torch.exp(S_ch[:v.Cd])).sum(0); den = Ed.sum(0)
            Sh = torch.where(den > 0, num / den.clamp(min=1e-20), torch.ones_like(den))
            base = B * Sh
            if v.G is not None and S_ch.shape[0] > v.Cd: base = base + (v.G[(slice(None),) + sl] * torch.exp(S_ch[v.Cd:])).sum(0)
        return base * Tc + s.l_lash * (1 - Tc)
    def blur_sh(s, S_ch):
        """the receiver's own blur applied to the shadow transmission (camera PSF + receiver defocus); glint channels untouched"""
        if S_ch is None: return None
        T = torch.exp(S_ch[:s.v.Cd]); Tb = torch.stack([gauss_blur(T[c], s.v.sig_rcv) for c in range(T.shape[0])])
        return torch.cat([torch.log(Tb.clamp(min=1e-6)), S_ch[s.v.Cd:]], 0)
    # ------------------------------------------------------------------------------------ public
    def render_linear(s, lashes):
        g = s.segments(**lashes); S_cam, S_ch = s.maps(*g); return s.compose(S_cam, s.blur_sh(S_ch)), S_cam, S_ch
    def render(s, lashes):
        return enc(s.render_linear(lashes)[0])
    def pix_ll(s, pred_grey, obs, mask):
        r = (pred_grey - obs) / s.sigma_n; return -(torch.sqrt(1 + r * r) - 1) * mask
    def loglik(s, lashes):
        g = s.render(lashes); return float(s.pix_ll(g, s.v.obs, s.v.mask).sum() * s.ll_scale)
    # ------------------------------------------------------------------------------------ single-lash fast path
    def set_state(s, lashes):
        """full maps for the current lash set; per-lash proposals then update local rectangles only"""
        g = s.segments(**lashes); S_cam, S_ch = s.maps(*g)
        s.state = dict(lashes={k: (v.clone() if torch.is_tensor(v) else v) for k, v in lashes.items()}, S_cam=S_cam, S_ch=S_ch)
        s.state["ll"] = float(s.pix_ll(enc(s.compose(S_cam, s.blur_sh(S_ch))), s.v.obs, s.v.mask).sum() * s.ll_scale)
        return s.state["ll"]
    def _one(s, lash):
        return s.segments(**lash)
    def _rect(s, segs, extra=0):
        """tile-aligned band rectangle covering the camera footprint of the given 2D segments AND the tiles whose shadow capsules
        they enter (3D binning restricted to these segments)"""
        v = s.v; bb = []                                       # all bounds gathered on the GPU, one host sync at the end
        for seg2, seg3, segl, rho in segs:
            r = 0.5 * seg2[:, 4:6].amax(1) + 3.2 * seg2[:, 6:8].amax(1) + 2
            bb.append(torch.stack([(torch.minimum(seg2[:, 0], seg2[:, 2]) - r).min(), (torch.minimum(seg2[:, 1], seg2[:, 3]) - r).min(),
                                   (torch.maximum(seg2[:, 0], seg2[:, 2]) + r).max(), (torch.maximum(seg2[:, 1], seg2[:, 3]) + r).max()]))
            if s.shadows or s.glint_bites:
                c3, _ = s.E.bin3d(seg3, v.tsph, v.lite, 1); hit = (c3.view(v.lite.shape[0], -1) > 0).any(0)
                ti = torch.arange(hit.shape[0], device=hit.device); tx, ty = (ti % v.ntx).float(), (ti // v.ntx).float(); big = torch.tensor(1e9, device=hit.device)
                bb.append(torch.stack([v.x0 + 16 * torch.where(hit, tx, big).min(), v.y0 + 16 * torch.where(hit, ty, big).min(),
                                       v.x0 + 16 * (torch.where(hit, tx, -big).max() + 1), v.y0 + 16 * (torch.where(hit, ty, -big).max() + 1)]))
        B = torch.stack(bb).cpu().numpy(); B = B[np.all(np.abs(B) < 1e8, 1)]
        xs = [B[:, 0].min(), B[:, 2].max()]; ys = [B[:, 1].min(), B[:, 3].max()]
        x0 = max(v.x0, v.x0 + 16 * int((min(xs) - extra - v.x0) // 16)); y0 = max(v.y0, v.y0 + 16 * int((min(ys) - extra - v.y0) // 16))
        x1 = min(v.x0 + v.w, v.x0 + 16 * int(math.ceil((max(xs) + extra - v.x0) / 16))); y1 = min(v.y0 + v.h, v.y0 + 16 * int(math.ceil((max(ys) + extra - v.y0) / 16)))
        return x0, y0, max(16, x1 - x0), max(16, y1 - y0)
    def propose(s, i, new_lash):
        """log-likelihood change if lash i (index into the current set) is replaced by new_lash (dict P (1, K, 3), wv (1, K), rho (1),
        optional Psub / sw); new_lash None = death, i None = birth. Returns delta; call accept() to commit."""
        st = s.state; L = st["lashes"]; segs = []
        old = None if i is None else dict(P=L["P"][i:i + 1], wv=L["wv"][i:i + 1], rho=L["rho"][i:i + 1],
                                          **({"Psub": L["Psub"][:, i:i + 1], "sw": L["sw"]} if L.get("Psub") is not None else {}))
        go = None if old is None else s._one(old); gn = None if new_lash is None else s._one(new_lash)
        segs = [g for g in (go, gn) if g is not None]
        x0, y0, w, h = s._rect(segs, extra=3 * s.v.sig_rcv + 2)
        sl = (slice(y0 - s.v.y0, y0 - s.v.y0 + h), slice(x0 - s.v.x0, x0 - s.v.x0 + w))
        dS_cam = torch.zeros(h, w, device=s.v.dev); dS_ch = None if st["S_ch"] is None else torch.zeros(st["S_ch"].shape[0], h, w, device=s.v.dev)
        for sign, g in ((-1.0, go), (1.0, gn)):
            if g is None: continue
            a, b = s.maps(*g, x0=x0, y0=y0, w=w, h=h); dS_cam += sign * a
            if b is not None: dS_ch += sign * b
        Sc0 = st["S_cam"][sl]; Sh0 = None if st["S_ch"] is None else st["S_ch"][(slice(None),) + sl]
        # shadow blur needs a margin: the rectangle already includes 3 sigma_rcv + 2 px beyond every change
        def ll_of(Sc, Sh):
            if Sh is not None:
                T = torch.exp(Sh[:s.v.Cd]); Tb = torch.stack([gauss_blur(T[c], s.v.sig_rcv) for c in range(T.shape[0])]); Sh = torch.cat([torch.log(Tb.clamp(min=1e-6)), Sh[s.v.Cd:]], 0)
            return s.pix_ll(enc(s.compose(Sc, Sh, sl)), s.v.obs[sl], s.v.mask[sl]).sum()
        d = float((ll_of(Sc0 + dS_cam, None if Sh0 is None else Sh0 + dS_ch) - ll_of(Sc0, Sh0)) * s.ll_scale)
        s._pending = (i, new_lash, sl, dS_cam, dS_ch, d); return d
    def accept(s):
        i, new, sl, dSc, dSh, d = s._pending; st = s.state
        st["S_cam"][sl] += dSc
        if dSh is not None: st["S_ch"][(slice(None),) + sl] += dSh
        L = st["lashes"]; keys = ["P", "wv", "rho"] + (["Psub"] if L.get("Psub") is not None else [])
        for k in keys:
            ax = 1 if k == "Psub" else 0; cur = L[k]
            if i is None: L[k] = torch.cat([cur, new[k]], ax)
            elif new is None: L[k] = torch.cat([cur.narrow(ax, 0, i), cur.narrow(ax, i + 1, cur.shape[ax] - i - 1)], ax)
            else:
                if ax == 0: cur[i:i + 1] = new[k]
                else: cur[:, i:i + 1] = new[k]
        st["ll"] += d; s._pending = None
