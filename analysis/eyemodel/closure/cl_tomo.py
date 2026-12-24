"""Whole-fringe 3D lash tomography in the LID FRAME (closure C1, BN_070622 LEFT). Repo .venv, PyTorch, GPU.

Lid frame = the lid at the OPEN reference view O (frame 63520, cl8), eye frame of geom_bn (globe centre origin, mm).
Volume: lash OPACITY on K concentric shells about the globe centre, r_k = 13.36 + d_k mm (13.36 = lid-skin sphere; d_k 0..9 mm
in 0.5 mm steps), each shell sampled on the grid of O picture px (the point of shell k seen through O pixel (u, v), near side):
a true 3D frustum-voxel grid (u, v, d). One lash radiance l (linear light), so the composite does not depend on depth ORDER:
  L(q) = l + (B(q) - l) * prod_k (1 - a_k(q)).
Frame t sees the lid through its pose X_t = R_t X + t_t (rigid, about the globe centre). For a target pixel q the camera ray is
taken into the lid frame and intersected with every shell (exact, closed form; near intersection, front side for O), the point
projected into O gives (u, v) -> a_k(q) = alpha_k(u, v) (bilinear). Each layer is blurred by its thin-lens defocus in THAT frame
(blur-circle c = D f |z - s| / (z s), sigma = c / 4; s 70 mm, D 4.486 mm: blur_model / light_model calibration), then
composited over the frame's background B; per-frame smooth gain (3 x 3 log field, Koehler gamma_m); camera blur sigma0 1.7 px;
tone curve grey = 14 + 241 Y^0.45 (blur_model). Sharp frames only: no exposure integration (streaks < 3 px).
Backgrounds: OPEN frames - a coarse (8 px nodes) camera-fixed field (cannot draw lashes); CLOSED frames - the lower lid and
lower lashes behind the hanging fringe: a full-resolution camera-fixed field initialised by the 85th percentile over the
closed training frames (moving upper lashes drop out, static lower lashes stay), with an L2 prior on its change; f531 - its own
coarse field fitted at test time.
Support: opacity only between the O lid border - 300 px and + 25 px (lashes are rooted at the margin).
Priors: L1 sparsity on alpha, lateral anisotropic TV per shell, depth TV between shells."""
import os, sys
if os.environ.get("CL_CPU") == "1": os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # CPU workers: -1 hides the GPU on Windows ("" does not)
import math, json, numpy as np, torch, torch.nn.functional as Fn, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from cl_common import *
sys.path.insert(0, LM + "depth/code"); import geom_bn as G
if os.environ.get("CL_CPU") == "1": dev = torch.device("cpu")      # CL_CPU=1: CPU only (checks / pictures), never a CUDA context
else:
    import gpu_lock; gpu_lock.acquire("closure (LASH_MATCH/closure agent) " + os.path.basename(sys.argv[0]) + " " + " ".join(sys.argv[1:]))
    dev = torch.device("cuda")                                     # the CUDA context is created only AFTER the lock (rule 2)
import sys as _sys, importlib.util as _iu   # SHARED_PARAMS.json via shared_params.py, loaded by PATH (no sys.path change, nothing shadowed)
SP = _sys.modules.get("shared_params") or _iu.module_from_spec(_iu.spec_from_file_location("shared_params", "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/shared_params.py"))
if "shared_params" not in _sys.modules: SP.__spec__.loader.exec_module(SP); _sys.modules["shared_params"] = SP   # SHARED_PARAMS.json (2026-12-24)
WP, HP = 1451, 1080
FOCUS, APER, SIG0 = SP.value("camera.focus_mm", variant="legacy_70"), SP.value("camera.aperture_mm", variant="legacy_4486"), SP.value("camera.psf_sigma_px", variant="legacy_1p7")
BLACK, SPAN, GAM = SP.value("camera.tone_black_grey", variant="blur_14"), SP.value("camera.tone_span_grey"), SP.value("camera.gamma", variant="blur_045")   # 70, 4.486, 1.7; 14, 241, 0.45
T32 = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=dev)
C0, FW, UP, RT, FPX = T32(G.C_REF), T32(G.Fw), T32(G.Up), T32(G.Rt), float(G.F)
def enc(Y): return BLACK + SPAN * torch.clamp(Y, 1e-6, None) ** GAM
def dec(g): return np.clip((np.asarray(g, np.float32) - BLACK) / SPAN, 1e-4, None) ** (1.0 / GAM)
def ray(px, py):
    sx, sy = WP - 1 - px, HP - py; d = FW + RT * ((sx - WP / 2) / FPX)[..., None] + UP * ((sy - HP / 2) / FPX)[..., None]
    return d / d.norm(dim=-1, keepdim=True)
def proj(P):
    v = P - C0; z = (v * FW).sum(-1); sx = WP / 2 + FPX * (v * RT).sum(-1) / z; sy = HP / 2 + FPX * (v * UP).sum(-1) / z
    return WP - 1 - sx, HP - sy, z
def Rx(a):
    c, s = torch.cos(a), torch.sin(a); o, z = torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([torch.stack([o, z, z]), torch.stack([z, c, -s]), torch.stack([z, s, c])])
def Ry(a):
    c, s = torch.cos(a), torch.sin(a); o, z = torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([torch.stack([c, z, s]), torch.stack([z, o, z]), torch.stack([-s, z, c])])
def Rz(a):
    c, s = torch.cos(a), torch.sin(a); o, z = torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([torch.stack([c, -s, z]), torch.stack([s, c, z]), torch.stack([z, z, o])])
D2R = math.pi / 180
def gauss1d(sig, maxr=30):
    r = int(min(maxr, max(1, math.ceil(3 * sig)))); x = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / max(sig, 1e-3)) ** 2); return k / k.sum()
def gblur(img, sig):
    if sig < 0.3: return img
    k = gauss1d(sig); r = (len(k) - 1) // 2; C = img.shape[1]
    x = Fn.conv2d(Fn.pad(img, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(C, 1, 1, 1), groups=C)
    return Fn.conv2d(Fn.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).repeat(C, 1, 1, 1), groups=C)
def fft_blur(a, sig, pad=32):
    """per-channel Gaussian blur (a: (K, H, W), sig: (K,)) by FFT with a 32-px replicate pad (cuFFT; one call for all shells)"""
    K, H, W = a.shape; x = Fn.pad(a[None], (pad, pad, pad, pad), mode="replicate")[0]; Hp, Wp = x.shape[-2:]
    fy = torch.fft.fftfreq(Hp, device=dev)[:, None]; fx = torch.fft.rfftfreq(Wp, device=dev)[None]
    Hk = torch.exp(-2 * (math.pi ** 2) * (sig[:, None, None] ** 2) * (fy ** 2 + fx ** 2)[None])
    y = torch.fft.irfft2(torch.fft.rfft2(x) * Hk, s=(Hp, Wp)); return y[:, pad:pad + H, pad:pad + W]
def coc_sigma(z): return float(APER * FPX * abs(z - FOCUS) / (z * FOCUS) / 4.0)

# ------------------------------------------------------------------------------------------------------------- frames
_cal = {}
def fpn(part):
    if part not in _cal:
        nm = ["calib_LEFT_BN_070622V0215_20780207_165810_mp4_49380.npz", "calib_LEFT_BN_070622_V0215_20780207_165810_1_mp4_24119.npz"][part]
        cal = np.load("C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/_cache/" + nm)
        m = cal["pix_mean_dev"].astype(np.float32)[:, PIC_X0:PIC_X0 + WP]; bad = np.zeros((HP, WP), np.uint8)
        for y, x in np.r_[cal["hot"], cal["dead"]]:
            if PIC_X0 <= x < PIC_X0 + WP: bad[y, x - PIC_X0] = 1
        _cal[part] = (m, cv2.dilate(bad, np.ones((3, 3), np.uint8)) > 0)
    return _cal[part]
def clean(im, part=1):
    m, bad = fpn(part); g = im.astype(np.float32) - m; med = cv2.medianBlur(np.clip(g, 0, 255).astype(np.uint8), 5).astype(np.float32); g[bad] = med[bad]
    return np.clip(g, 0, 255)
def glint_mask(g):
    g8 = np.clip(g, 0, 255).astype(np.uint8); th = cv2.morphologyEx(g8, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    return cv2.dilate(((th > 18) | (g8 > 230)).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0

# -------------------------------------------------------------------------------------------------------------- model
class Volume(torch.nn.Module):
    def __init__(s, depths, ybox=(0, 640), stride=1):
        super().__init__()
        s.d = list(depths); s.K = len(s.d); s.y0, s.y1 = ybox; s.st = stride
        s.H, s.W = (s.y1 - s.y0) // stride, WP // stride
        s.theta = torch.nn.Parameter(torch.full((1, s.K, s.H, s.W), -5.0, device=dev))
        s.r = T32([13.36 + d for d in s.d])
        s.l_lash = torch.nn.Parameter(torch.tensor(float(np.log(dec(28.0))), device=dev))
        s.support = None
    def set_support(s, border_O, up=300, down=25):
        """physical support: lashes are rooted at the margin and leave it outward, so in the lid frame (O view) opacity lives only
        between the O lid border - up px and + down px (all shells). Without it the voxels over the open eye, which the open view
        never constrains, absorbed the closed view's lower-lid content (first V19, 2026-12-23)."""
        yy = (torch.arange(s.H, device=dev, dtype=torch.float32) * s.st + s.y0)[:, None]; b = T32(border_O[::s.st][:s.W])[None]
        s.support = ((yy > b - up) & (yy < b + down)).float()[None, None]
    def alpha(s): return torch.sigmoid(s.theta) if s.support is None else torch.sigmoid(s.theta) * s.support
    def sample(s, Rm, tv, qx, qy):
        """target pixels (qx, qy) of a frame whose pose is X_t = Rm X + tv -> per-shell opacity (K, H, W) and camera depth per shell"""
        d = ray(qx, qy); o = Rm.T @ (C0 - tv); dl = d @ Rm                          # lid-frame ray: origin o, direction R^T d
        b = (dl * o).sum(-1); cc = (o * o).sum() - s.r ** 2                           # (H, W), (K,)
        disc = b[None] ** 2 - cc[:, None, None]; sq = torch.sqrt(torch.clamp(disc, min=1e-6))
        sk = -b[None] - sq                                                            # near intersection along the target ray
        X = o + dl[None] * sk[..., None]                                              # (K, H, W, 3) lid frame
        u, v, _ = proj(X); front = ((X - C0) * X).sum(-1) < 0
        gx = (u / s.st) / (s.W - 1) * 2 - 1; gy = ((v - s.y0) / s.st) / (s.H - 1) * 2 - 1
        A = s.alpha()[0]                                                              # (K, Hv, Wv)
        a = Fn.grid_sample(A[:, None], torch.stack([gx, gy], -1), mode="bilinear", padding_mode="zeros", align_corners=True)[:, 0]
        a = a * ((disc > 0) & front).float()
        zc = sk                                                                        # distance along the unit ray ~ axial depth (near axis)
        return a, zc
    def priors(s, lam_s, lam_tv, lam_dz):
        A = s.alpha(); r = lam_s * A.mean() + lam_tv * ((A[..., 1:, :] - A[..., :-1, :]).abs().mean() + (A[..., :, 1:] - A[..., :, :-1]).abs().mean())
        if s.K > 1: r = r + lam_dz * (A[:, 1:] - A[:, :-1]).abs().mean()
        return r

def render(vol, Rm, tv, box, B, bias, defocus=True):
    """grey prediction over box (x0, x1, y0, y1) picture px. B: background (linear) over the box (H, W) tensor."""
    x0, x1, y0, y1 = box
    qy, qx = torch.meshgrid(torch.arange(y0, y1, device=dev, dtype=torch.float32), torch.arange(x0, x1, device=dev, dtype=torch.float32), indexing="ij")
    a, zc = vol.sample(Rm, tv, qx, qy)
    if defocus:                                                   # all shells in ONE grouped separable conv (per-shell kernels)
        with torch.no_grad():
            zm = zc[:, ::8, ::8].reshape(vol.K, -1).median(1).values.cpu().numpy()
        sig = T32([max(coc_sigma(float(z)), 0.3) for z in zm]); a = fft_blur(a, sig)
    Tr = torch.prod(1 - a, 0)
    l = torch.exp(vol.l_lash); L = l + (B - l) * Tr
    L = L * torch.exp(Fn.interpolate(bias[None, None], size=L.shape, mode="bilinear", align_corners=True)[0, 0])
    L = gblur(L[None, None], SIG0)[0, 0]
    return enc(L), Tr

class CoarseBG(torch.nn.Module):
    def __init__(s, init_lin, node=8):
        super().__init__(); H, W = init_lin.shape; s.H, s.W = H, W
        g = cv2.resize(np.log(np.maximum(init_lin, 1e-4)), (W // node + 1, H // node + 1), interpolation=cv2.INTER_AREA)
        s.p = torch.nn.Parameter(T32(g)[None, None])
    def forward(s): return torch.exp(Fn.interpolate(s.p, size=(s.H, s.W), mode="bicubic", align_corners=True)[0, 0])
    def prior(s): b = s.p; return (((b[..., 1:, :] - b[..., :-1, :]) ** 2).mean() + ((b[..., :, 1:] - b[..., :, :-1]) ** 2).mean())
class FullBG(torch.nn.Module):
    def __init__(s, init_lin):
        super().__init__(); s.base = T32(np.log(np.maximum(init_lin, 1e-4))); s.delta = torch.nn.Parameter(torch.zeros_like(s.base))
    def forward(s): return torch.exp(s.base + s.delta)
    def prior(s): return (s.delta ** 2).mean()

def lashfree(g):
    """lash-removed open background init (blur_model): grey dilation then median, blurred, linear light"""
    g8 = np.clip(g, 0, 255).astype(np.uint8); b = cv2.GaussianBlur(cv2.medianBlur(cv2.dilate(g8, np.ones((9, 9), np.uint8)), 21).astype(np.float32), (0, 0), 6)
    return dec(b)

def hp_corr(pred, obs, mask, sig=6.0):
    """fine-structure correlation (blur_model): images minus a mask-normalised Gaussian (sigma 6 px), Pearson r over the mask"""
    def hp(x):
        m = mask.astype(np.float32); a = cv2.GaussianBlur(x * m, (0, 0), sig); w = cv2.GaussianBlur(m, (0, 0), sig); return x - a / np.maximum(w, 1e-3)
    a, b = hp(pred.astype(np.float32))[mask], hp(obs.astype(np.float32))[mask]
    return float(np.corrcoef(a, b)[0, 1]) if mask.sum() > 100 else np.nan
