"""Geometry for the Monte Carlo lash reconstruction (BN_070622 LEFT). Repo .venv, PyTorch.

Coordinates: the eye frame of geom_bn (globe centre at the origin, +y up, -z toward the camera, nasal = -x), with the camera of
L Scratch clip f531 (raw 48686; eye translation ref_eyeT of fullrec's lash bundle).  Every lash lives in the f531 LID FRAME: its 3D
curve is where it sits when the lid has the f531 pose; a view moves it with that view's lid pose (fullrec convention: rotation about
the globe's horizontal axis with an angle profile a + b u + c u^2 along the lid, plus a sagittal slide).

A lash (9 marks, all physical; a SMOOTH PLANAR curve with linearly varying curvature: no kinks; Valentin 2026-12-23):
  s      root arc position along the ROOT LINE (mm from its temporal end)
  dr     root offset along the outward normal (mm; the 2-3 lash rows sit across the margin: 'defocus depth')
  L      length (mm)
  th     take-off (deg): initial direction in the sagittal plane, 0 = straight out along the radial normal, + = up (toward the brow
         when open)
  k0, k1 curl (deg / mm) at the base and at the tip: the curvature varies linearly along the arc, kappa(l) = k0 + (k1 - k0) l / L,
         + = curls UP; the direction angle is phi(l) = th + k0 l + (k1 - k0) l^2 / (2 L) (a clothoid segment)
  psi    yaw (deg): rotation of the lash plane about the local up axis (+ = toward the temporal end): the curve lies in the plane
         spanned by n' = cos psi n + sin psi t_temporal and u
  w      root width (mm; tapers linearly to 0.35 w at the tip)
  rho    darkness = opacity of the hair core (0..1)
The ROOT LINE is a smooth 3D curve fitted to the roots of the detector v6.1 lashes (bundle depths, fullrec motionlash_model.npz),
which reproject onto f531 to 0.01 px."""
import os
os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")       # device check via NVML: no CUDA context before the GPU lock
import sys, json, math, numpy as np, torch, torch.nn.functional as Fn
for k in ("TEMP", "TMP", "TORCH_HOME", "HF_HOME"): os.environ.setdefault(k, "D:/Komisaruk_Lab/Iris Study/TOOLS/_cache/")
LM = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/"; FR = LM + "fullrec/"; OUT = LM + "montecarlo/"
sys.path.insert(0, LM + "depth/code")
import geom_bn as G
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OFF, WPIC, HPIC = 235, 1451, 1080
# physical values from D:/Komisaruk_Lab/Iris Study/SHARED_PARAMS.json (2026-12-24, DIAMONDS.md); pinned variants = the numbers used so far
import sys as _sys, importlib.util as _iu   # SHARED_PARAMS.json via shared_params.py, loaded by PATH (no sys.path change, nothing shadowed)
SP = _sys.modules.get("shared_params") or _iu.module_from_spec(_iu.spec_from_file_location("shared_params", "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/shared_params.py"))
if "shared_params" not in _sys.modules: SP.__spec__.loader.exec_module(SP); _sys.modules["shared_params"] = SP
F_PX = float(G.F)
FOCUS = SP.value("camera.focus_mm", variant="legacy_70")            # 70.0 starting value (blur_model / light_model calibration); SAMPLED in mc_rjmcmc
APER = SP.value("camera.aperture_mm", variant="legacy_4486")        # 4.486 starting value; SAMPLED
SIG0 = SP.value("camera.psf_sigma_px")                               # 1.1 fixed camera PSF (GLINT_SHAPE: glint edge spread 1.0-1.2 px, depth-independent)
BLACK = SP.value("camera.tone_black_grey", variant="blur_14"); SPAN = SP.value("camera.tone_span_grey")
GAM = SP.value("camera.gamma", variant="blur_045")                  # tone curve grey = 14 + 241 Y^0.45
NSEG = 20                                                            # polyline segments per lash
MARKS = ["s", "dr", "L", "th", "k0", "psi", "w", "rho", "k1", "fk", "ka", "type", "dv"]   # k0 / k1: curvature at the base / tip (deg / mm);
# fk, ka: kink position (fraction of L) and kink angle (deg), active only for type 1 (kinked); type: 0 regular, 1 kinked, 2 straight,
# 3 S-curve, 4 misdirected, 5 short / broken, 6 twin (mc_rjmcmc: the shape-type mixture prior); dv: root offset ACROSS the margin face
# (along the local up vector, mm): the root's second coordinate on the margin (Kerbiriou's v), so a lash can leave the margin where its
# visible strand starts instead of hooking back to the lash line
REF_RAW = 48686
_ml = np.load(FR + "motionlash_model.npz")
REF_T = _ml["ref_eyeT"].astype(np.float64)
CX531_FULL = 816.0                                                   # f531 pupil column (full px), used for thirds and the lid angle profile
try:
    CX531_FULL = float(np.load(FR + "frames.npz")["pupil_full"][REF_RAW][0])
except Exception: pass
T64 = lambda a: torch.as_tensor(np.asarray(a, np.float64), dtype=torch.float32, device=dev)

def enc(Y): return BLACK + SPAN * torch.clamp(Y, 1e-6, None) ** GAM
def dec(g): return np.clip((np.asarray(g, np.float32) - BLACK) / SPAN, 1e-4, None) ** (1.0 / GAM)

# ------------------------------------------------------------------------------------------------- anchors and the root line
def anchors():
    """detector v6.1 lashes (curated edits excluded: detector_cls == 'lash', curated False) with their bundle 3D points (root -> tip)"""
    d = json.load(open(LM + "detector/BN_f531_lashes.json")); ok = {l["id"]: l for l in d["lashes"] if l["detector_cls"] == "lash" and not l["curated"]}
    Q, sid = _ml["detector_Q"], _ml["detector_sid"]; out = {}
    for s in dict.fromkeys(sid):
        if s in ok: out[s] = dict(P=Q[sid == s].astype(np.float64), px=np.array(ok[s]["points_picture_px"], float), rooted=bool(ok[s].get("rooted", True)),
                                  width_px=float(ok[s]["width_med_px"]), dark=float(ok[s]["darkness_med_grey"]))
    return out

class RootLine:
    """the ROOT LINE = fullrec's f531 lash line (the checked f531 border on the globe + 1.36 mm along the normal: 'roots at the skin'),
    smoothed as y(x), z(x) cubic in eye-frame x (mm); arc-length table from the frame's temporal edge to the line's nasal end"""
    def __init__(s, A=None):
        G.set_eye_translation(REF_T)
        b531 = np.load(FR + "f531_border.npy").astype(float); X = np.arange(WPIC, dtype=float); Pb, nb = G.globe_hit(X, b531); LL = Pb + G.THICK * nb
        ok = np.all(np.isfinite(LL), 1); s.LL, s.LLcol = LL[ok], X[ok] + OFF; x = s.LL[:, 0]; Vx = np.vander(x, 4)
        s.cy = np.linalg.lstsq(Vx, s.LL[:, 1], rcond=None)[0]; s.cz = np.linalg.lstsq(Vx, s.LL[:, 2], rcond=None)[0]
        s.resid = np.hypot(s.LL[:, 1] - Vx @ s.cy, s.LL[:, 2] - Vx @ s.cz)
        px = G.proj(s._xyz(x))[0][:, 0]; s.tempo_sign = 1.0 if px[np.argmax(x)] < px[np.argmin(x)] else -1.0
        s.xa, s.xb = (x.max(), x.min()) if s.tempo_sign > 0 else (x.min(), x.max())         # temporal end (frame edge) -> nasal end
        s.tab_x = np.linspace(s.xa, s.xb, 2001); P = s._xyz(s.tab_x)
        s.tab_s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; s.length = float(s.tab_s[-1])
        col = G.proj(P)[0][:, 0] + OFF; th = np.where(col < CX531_FULL - 250, 0, np.where(col > CX531_FULL + 250, 2, 1))
        s.third_bounds = [0.0] + [float(s.tab_s[np.where(th == k)[0]].min()) for k in (1, 2)] + [s.length]
        s.third_len = [float(np.ptp(s.tab_s[th == k])) for k in range(3)]
        s.t_s, s.t_x = T64(s.tab_s), T64(s.tab_x); s.cyt, s.czt = T64(s.cy), T64(s.cz)
    def _xyz(s, x):
        x = np.asarray(x, float); return np.stack([x, np.polyval(s.cy, x), np.polyval(s.cz, x)], -1)
    def s_of_x(s, x): return np.interp(x, s.tab_x if s.tab_x[1] > s.tab_x[0] else s.tab_x[::-1], s.tab_s if s.tab_x[1] > s.tab_x[0] else s.tab_s[::-1])
    def third_of(s, sv):
        sv = np.asarray(sv, float); return np.where(sv < s.third_bounds[1], 0, np.where(sv < s.third_bounds[2], 1, 2))   # 0 temporal, 1 central, 2 nasal
    def torch_xyz(s, sv):
        """sv (...) arc mm -> root point (..., 3), unit tangent (toward nasal), outward normal, up vector"""
        if not hasattr(s, "_dv"): s._dv = {}
        d = sv.device.type
        if d not in s._dv: s._dv[d] = tuple(torch.as_tensor(np.asarray(a, np.float64), dtype=torch.float32, device=sv.device) for a in (s.tab_s, s.tab_x, s.cy, s.cz))
        t_s, t_x, cyt, czt = s._dv[d]
        i = torch.searchsorted(t_s, sv.clamp(0, s.length).contiguous()).clamp(1, len(s.tab_s) - 1)
        s0, s1 = t_s[i - 1], t_s[i]; w = ((sv - s0) / (s1 - s0 + 1e-9)).clamp(0, 1); x = t_x[i - 1] * (1 - w) + t_x[i] * w
        def pv(c, x): return ((c[0] * x + c[1]) * x + c[2]) * x + c[3]
        def dpv(c, x): return (3 * c[0] * x + 2 * c[1]) * x + c[2]
        P = torch.stack([x, pv(cyt, x), pv(czt, x)], -1)
        sg = 1.0 if s.tab_x[-1] > s.tab_x[0] else -1.0
        t = torch.stack([torch.ones_like(x) * sg, dpv(cyt, x) * sg, dpv(czt, x) * sg], -1); t = t / t.norm(dim=-1, keepdim=True)
        n = P / P.norm(dim=-1, keepdim=True); n = n - (n * t).sum(-1, keepdim=True) * t; n = n / n.norm(dim=-1, keepdim=True)
        u = torch.cross(t, n, dim=-1); u = torch.where((u[..., 1:2] < 0), -u, u)
        return P, t, n, u

def lash_curves(RL, M):
    """M (N, 9) marks -> smooth planar polyline (N, NSEG+1, 3) in the f531 lid frame, and per-vertex width (N, NSEG+1) mm"""
    s, dr, L, th, k0, psi, w = (M[:, i] for i in range(7)); k1 = M[:, 8]
    P0, t, n, u = RL.torch_xyz(s); P0 = P0 + dr[:, None] * n
    if M.shape[1] >= 13: P0 = P0 + M[:, 12:13] * u
    tt = t * (-RL.tempo_sign)                                                                      # unit tangent toward the temporal end
    ps = torch.deg2rad(psi)[:, None]; n2 = torch.cos(ps) * n + torch.sin(ps) * tt; n2 = n2 / n2.norm(dim=-1, keepdim=True)
    u2 = u - (u * n2).sum(-1, keepdim=True) * n2; u2 = u2 / u2.norm(dim=-1, keepdim=True)
    f = torch.linspace(0, 1, NSEG + 1, device=M.device)[None]; fm = (f[:, 1:] + f[:, :-1]) / 2; lm = fm * L[:, None]
    phi_deg = th[:, None] + k0[:, None] * lm + (k1 - k0)[:, None] * lm * fm / 2
    if M.shape[1] >= 12:                                                                           # one curvature break for kinked lashes
        kink = (M[:, 11:12].round() == 1).float() * M[:, 10:11]; phi_deg = phi_deg + kink * (fm > M[:, 9:10]).float()
    phi = torch.deg2rad(phi_deg)                                                                   # direction angle at segment mids
    v = torch.cos(phi)[..., None] * n2[:, None] + torch.sin(phi)[..., None] * u2[:, None]; ds = (L / NSEG)[:, None, None]
    P = torch.cat([P0[:, None], P0[:, None] + torch.cumsum(v * ds, 1)], 1)
    wv = w[:, None] * (1 - 0.65 * f)
    return P, wv

def curve_at(RL, M, q):
    """positions at fractional arc positions q (N, Q) in [0, 1] of each lash (dense polyline, linear interpolation)"""
    P, _ = lash_curves(RL, M); n = P.shape[1] - 1; x = (q.clamp(0, 1) * n); i = x.floor().long().clamp(0, n - 1); w = (x - i)[..., None]
    return torch.gather(P, 1, i[..., None].expand(-1, -1, 3)) * (1 - w) + torch.gather(P, 1, (i + 1)[..., None].expand(-1, -1, 3)) * w

def fit_anchor_marks(RL, A, iters=1500, cam=None):
    """ROBUST fit of the smooth lash model to each anchor (detector strand): image reprojection with a Cauchy loss (scale 3 px; the
    detector's zig-zags and hooked ends at crossings are down-weighted instead of followed) + a weak 3D tether (sd 1.5 mm, the bundle
    depths are +-1-2 mm); the strand covers the fraction [f0, 1] of the lash (its root is hidden at the skin); multi-start grid.
    w and rho are set later (refinement on the image)."""
    ids = list(A); N = len(ids); Qn = 16
    s0 = RL.s_of_x(np.array([A[i]["P"][0, 0] for i in ids]))
    T = torch.zeros(N, Qn, 3, device=dev)
    for j, i in enumerate(ids):
        P = A[i]["P"]; c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; q = np.linspace(0, c[-1], Qn)
        T[j] = T64(np.stack([np.interp(q, c, P[:, k]) for k in range(3)], -1))
    cam = cam or Cam(REF_T); Tpx = cam.proj(T)[0]
    def cauchy(r2): return torch.log1p(r2)
    def loss_of(Mg, f0, j=None):
        q = f0[:, None] + (1 - f0[:, None]) * torch.linspace(0, 1, Qn, device=dev)[None]; P = curve_at(RL, Mg, q)
        tp = Tpx if j is None else Tpx[j][None]; t3 = T if j is None else T[j][None]
        return (cauchy((((cam.proj(P)[0] - tp) / 3.0) ** 2).sum(-1)).mean(-1) + (((P - t3) / 1.5) ** 2).sum(-1).mean(-1) * 0.2)
    g = np.array(np.meshgrid(np.arange(-80, 41, 10), [0.0, 4.0, 10.0], [4.0, 6.0, 8.0, 10.0], np.arange(-30, 31, 15), [0.0, 0.2, 0.4], [-1.0, 0.0, 1.0], indexing="ij")).reshape(6, -1).T
    Gt = T64(g); raw = torch.zeros(N, 11, device=dev)
    with torch.no_grad():
        for j in range(N):
            Mg = torch.zeros(len(g), 13, device=dev); Mg[:, 0] = float(s0[j]); Mg[:, 3] = Gt[:, 0]; Mg[:, 4] = Gt[:, 1]; Mg[:, 8] = Gt[:, 1]; Mg[:, 2] = Gt[:, 2]; Mg[:, 5] = Gt[:, 3]; Mg[:, 6] = 0.1; Mg[:, 12] = Gt[:, 5]
            l = loss_of(Mg, Gt[:, 4], j) + (Gt[:, 4] / 0.3) ** 2 * 0.3; k = int(torch.argmin(l))
            raw[j, :9] = Mg[k, :9]; raw[j, 10] = Mg[k, 12]; raw[j, 2] = float(np.log(np.expm1(float(Gt[k, 2]) - 0.3))); raw[j, 9] = float(np.log((float(Gt[k, 4]) + 0.02) / (0.98 - float(Gt[k, 4]))))
    raw.requires_grad_(True); opt = torch.optim.Adam([raw], lr=0.03)
    def marks(raw):
        M = torch.cat([raw[:, :9], torch.full((N, 1), 0.5, device=dev), torch.zeros(N, 2, device=dev), raw[:, 10:11]], 1).clone()
        M[:, 2] = Fn.softplus(raw[:, 2]) + 0.3; M[:, 6] = 0.1; M[:, 7] = 0.8; return M
    for it in range(iters):
        opt.zero_grad(); M = marks(raw); f0 = torch.sigmoid(raw[:, 9])
        # smoothness / plausibility: root offset sd 0.5 mm; curl prior: |k| < 25 deg/mm softly, k0 ~ k1 (sd 10)
        # the visible strand should start near the root (f0 small: sd 0.3); dv prior sd 0.6 mm; curl prior: curls UP (k >= -1, soft)
        loss = (loss_of(M, f0).mean() + ((M[:, 1] / 0.5) ** 2).mean() * 0.1 + (((M[:, 4] - M[:, 8]) / 10.0) ** 2).mean() * 0.1 + ((f0 / 0.3) ** 2).mean() * 0.3
                + ((M[:, 12] / 0.6) ** 2).mean() * 0.1 + (Fn.relu(-1 - M[:, 4]) ** 2 + Fn.relu(-1 - M[:, 8]) ** 2).mean())
        loss.backward(); opt.step()
    with torch.no_grad():
        M = marks(raw); f0 = torch.sigmoid(raw[:, 9]); q = f0[:, None] + (1 - f0[:, None]) * torch.linspace(0, 1, Qn, device=dev)[None]; P = curve_at(RL, M, q)
        err = (P - T).norm(dim=-1).cpu().numpy(); epx = (cam.proj(P)[0] - Tpx).norm(dim=-1).cpu().numpy()
    return ids, M, err, epx, f0.cpu().numpy()

def anchor_polylines(A, ids=None, K=NSEG + 1, width_mm=0.10, rho=0.85):
    """the detector strands themselves (bundle 3D points, root -> tip) resampled to K points by arc length: (N, K, 3), widths, rho"""
    ids = list(A) if ids is None else ids; out = np.zeros((len(ids), K, 3))
    for j, i in enumerate(ids):
        P = A[i]["P"]; c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; q = np.linspace(0, c[-1], K)
        out[j] = np.stack([np.interp(q, c, P[:, k]) for k in range(3)], -1)
    return T64(out), torch.full((len(ids), K), width_mm, device=dev), torch.full((len(ids),), rho, device=dev), ids

# --------------------------------------------------------------------------------------------------------------- camera
class Cam:
    def __init__(s, eyeT):
        C = G.C_REF - np.asarray(eyeT, float); s.C = T64(C); s.Fw, s.Up, s.Rt = T64(G.Fw), T64(G.Up), T64(G.Rt)
    def proj(s, P):
        v = P - s.C; z = (v * s.Fw).sum(-1); sx = WPIC / 2 + F_PX * (v * s.Rt).sum(-1) / z; sy = HPIC / 2 + F_PX * (v * s.Up).sum(-1) / z
        return torch.stack([WPIC - 1 - sx, HPIC - sy], -1), z

def rot_x(P, deg):
    a = torch.deg2rad(deg); y, z = P[..., 1], P[..., 2]; u, v = -z, y
    u2, v2 = u * torch.cos(a) - v * torch.sin(a), u * torch.sin(a) + v * torch.cos(a)
    return torch.stack([P[..., 0].expand_as(v2), v2, -u2], -1)

def rot_y(P, deg):
    """yaw about the vertical axis through the globe centre"""
    a = torch.deg2rad(torch.as_tensor(deg, dtype=P.dtype, device=P.device)); x, z = P[..., 0], P[..., 2]
    return torch.stack([x * torch.cos(a) + z * torch.sin(a), P[..., 1].expand_as(x), -x * torch.sin(a) + z * torch.cos(a)], -1)
def rot_z(P, deg):
    """roll about the camera-facing (z) axis through the globe centre"""
    a = torch.deg2rad(torch.as_tensor(deg, dtype=P.dtype, device=P.device)); x, y = P[..., 0], P[..., 1]
    return torch.stack([x * torch.cos(a) - y * torch.sin(a), x * torch.sin(a) + y * torch.cos(a), P[..., 2].expand_as(x)], -1)

def defocus_sigma(z):
    """thin-lens blur-circle diameter / 4, video px; FOCUS and APER are module globals (uncertain: sampled by mc_rjmcmc)"""
    return APER * F_PX * (z - FOCUS).abs() / (z * FOCUS) / 4.0

if __name__ == "__main__":
    A = anchors(); RL = RootLine(A)
    print("anchors", len(A), "root-line length %.1f mm, thirds T/C/N %s mm, cubic resid median %.3f mm, tempo_sign %+.0f" % (RL.length, np.round(RL.third_len, 2), np.median(RL.resid), RL.tempo_sign))
    ids, M, err, epx, f0 = fit_anchor_marks(RL, A)
    m = M.cpu().numpy(); print("anchor fit: 3D error median %.3f mm p90 %.3f; IMAGE error median %.2f px p90 %.2f, per-lash max p90 %.1f px; visible-start fraction f0 median %.2f" % (np.median(err), np.percentile(err, 90), np.median(epx), np.percentile(epx, 90), np.percentile(epx.max(1), 90), np.median(f0)))
    for j, nm in enumerate(MARKS): print("  %-4s p10/50/90 %s" % (nm, np.round(np.percentile(m[:, j], [10, 50, 90]), 2)))
    cam = Cam(REF_T); col = cam.proj(lash_curves(RL, M)[0][:, 0])[0][:, 0].cpu().numpy() + OFF
    th = np.where(col < CX531_FULL - 250, 0, np.where(col > CX531_FULL + 250, 2, 1)); print("anchors per third (T, C, N) by root column:", [int((th == k).sum()) for k in range(3)])
    W = {i: (A[i]["width_px"], A[i]["dark"]) for i in ids}
    np.savez(OUT + "anchor_marks.npz", ids=np.array(ids), marks=m, err=err, err_px=epx, f0=f0, third=th, width_px=np.array([W[i][0] for i in ids]), dark=np.array([W[i][1] for i in ids]))
