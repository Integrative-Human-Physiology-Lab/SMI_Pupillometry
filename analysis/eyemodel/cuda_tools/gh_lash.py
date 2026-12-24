"""Gaussian Haircut (Zakharov et al., arXiv 2409.14778; eth-ait/GaussianHaircut) adapted to the BN_070622 LEFT lashes of closure C1.

What is taken from Gaussian Haircut (TOOLS/GaussianHaircut/src, commit c18714d):
  - its CUDA rasteriser `diff_gaussian_rasterization_hair` (built here, CUDA 12.4 / MSVC 14.44), called with PRECOMPUTED 2D means
    (NDC) and conics, exactly as GH's render_hair() does;
  - its strand parametrisation (scene/gaussian_model_strands.py initialize_gaussians_hair): strand points = root + cumsum(segment
    vectors); every segment is one Gaussian at the segment midpoint, x-axis along the segment with scale |segment| / 2, the two
    other scales = the strand thickness;
  - its rendered 2D-direction channel and its orientation loss (utils/loss_utils.py or_loss) against Gabor orientation maps
    (preprocessing/calc_orientation_maps.py calc_orients, default settings).
What is NOT used, because it does not exist for an eyelid: COLMAP cameras, FLAME head / scalp, the latent strand prior and the
diffusion (SDS) prior, Matte-Anything masks, OpenPose / PIXIE.
What replaces them (ours, all READ from the closure agent, not refitted here beyond its own per-frame refinement):
  - cameras: the fixed goggle camera (geom_bn pinhole, mirrored picture px); in the LID frame (open reference O = frame 63520)
    the camera orbits the lashes: closed frames pose = cl7 (pose/C1_closedM.npz) o T_CO (pose/C1_TCO.json, learnable as in cl10),
    open frames pose = cl6 (pose/C1_open.npz); per-frame refinement (dphi, dy) with the cl10 prior (sd 0.5 deg / 0.2 mm);
  - frames, masks, backgrounds, tone curve, defocus constants, frame sets: identical to closure cl10 (cl_tomo / cl_margin);
  - image model: L = l + (B - l) * T, T = 1 - (GH-rendered coverage); per-Gaussian thin-lens defocus added to the 2D covariance
    (sigma = c / 4 at the Gaussian's own depth, peak opacity scaled to keep its integral), camera blur sigma0 1.7 px; per-frame
    3 x 3 gain field; Charbonnier on grey, as cl10;
  - strand init: the detector v6.1 f531 lashes (lash + defocused classes), registered f531 -> O (cl8 affine), each point lifted
    onto its O camera ray at shell depth d = 0 (root, lid-skin shell r 13.36 mm) .. 3 mm (tip), resampled to NSEG segments;
    plus NEXTRA free strands with random roots along the O lash line (to test whether the multi-view data reveal undetected
    lashes), initialised short and faint;
  - priors in place of GH's SDS / scalp terms: segment-length and bending smoothness, roots on the skin shell (sd 0.2 mm), no
    strand point inside the skin shell, L1 on extra-strand opacity.
usage: gh_lash.py NAME [iters=1500] [nextra=60] [lambda_orient=0.05]
writes D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/gh/<NAME>.npz (+ log)"""
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__))); import gpu_lock   # lock BEFORE any CUDA import
if __name__ == "__main__": gpu_lock.acquire(_o.path.basename(_s.argv[0]) + " " + " ".join(_s.argv[1:3])); gpu_lock.cap()
import sys, os, json, time, math, numpy as np, torch, cv2, torch.nn.functional as Fn
CL = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/closure"; sys.path.insert(0, CL)
from cl_tomo import *                                    # geometry (C0, FW, UP, RT, FPX, proj, ray), frames, clean, masks, BGs, enc/dec, coc
from cl_margin import margin
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gpu_lock
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
GHSRC = "D:/Komisaruk_Lab/Iris Study/TOOLS/GaussianHaircut/src/src"
OUTD = "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/gh/"; os.makedirs(OUTD, exist_ok=True)
R_SKIN = 13.36; NSEG = 16
# ------------------------------------------------------------------------------------------- GH or_loss (utils/loss_utils.py, verbatim)
def or_loss(network_output, gt, confs=None, weight=None, mask=None):
    weight = torch.ones_like(gt[:1]) if weight is None else weight
    loss = torch.minimum((network_output - gt).abs(), torch.minimum((network_output - gt - 1).abs(), (network_output - gt + 1).abs()))
    loss = loss * math.pi
    if confs is not None: loss = loss * confs - (confs + 1e-7).log()
    if mask is not None: loss = loss * mask
    return (loss * weight).sum() / weight.sum()
# ------------------------------------------------------------------------------------------- camera for the GH rasteriser
def cam_mats(box):
    """view = rows (RT, UP, FW) about C0; clip chosen so that ndc2Pix(ndc) = picture px - box origin (geom_bn mirrored pinhole)"""
    x0, x1, y0, y1 = box; Wb, Hb = x1 - x0, y1 - y0
    Wv = torch.eye(4, device=dev); Rv = torch.stack([RT, UP, FW]); Wv[:3, :3] = Rv; Wv[:3, 3] = -Rv @ C0
    P = torch.zeros(4, 4, device=dev)
    P[0, 0] = -2 * FPX / Wb; P[0, 2] = (WP - 1 - 2 * x0 - Wb) / Wb
    P[1, 1] = -2 * FPX / Hb; P[1, 2] = (HP - 2 * y0 + 1 - Hb) / Hb
    P[2, 2] = 1.0; P[3, 2] = 1.0
    return Wv, P
def project(Xe, Wv, P):
    """eye-frame points -> NDC (x, y, z) through the same matrices the CUDA code uses, + view coords"""
    Xh = torch.cat([Xe, torch.ones_like(Xe[:, :1])], 1); v = Xh @ Wv.T; c = v @ P.T
    return c[:, :3] / (c[:, 3:4] + 1e-7), v[:, :3]
def cov2d_px(v, Sig_e):
    """pixel-space 2D covariance of eye-frame covariance Sig_e at view coords v (pinhole, picture px)"""
    xv, yv, zv = v[:, 0], v[:, 1], v[:, 2]; z = torch.zeros_like(zv)
    J = torch.stack([torch.stack([-FPX / zv, z, FPX * xv / zv ** 2], -1), torch.stack([z, -FPX / zv, FPX * yv / zv ** 2], -1)], 1)   # (N,2,3)
    Rv = torch.stack([RT, UP, FW]); T = J @ Rv[None]
    return T @ Sig_e @ T.transpose(1, 2)
# ------------------------------------------------------------------------------------------- strands
class Lashes(torch.nn.Module):
    def __init__(s, roots, dirs, thick_mm, opac, extra_mask):
        super().__init__()
        s.root = torch.nn.Parameter(T32(roots)); s.dirs = torch.nn.Parameter(T32(dirs))
        s.lthick = torch.nn.Parameter(T32(np.log(thick_mm))); s.lopac = torch.nn.Parameter(T32(np.log(opac / (1 - opac))))
        s.extra = torch.as_tensor(extra_mask, device=dev); s.l_lash = torch.nn.Parameter(torch.tensor(float(np.log(dec(28.0))), device=dev))
    def pts(s): return torch.cat([s.root[:, None], s.root[:, None] + torch.cumsum(s.dirs, 1)], 1)      # (S, NSEG+1, 3) lid frame
    def gaussians(s):
        p = s.pts(); mid = 0.5 * (p[:, 1:] + p[:, :-1]); d = s.dirs; L = d.norm(dim=-1).clamp(min=1e-4); e1 = d / L[..., None]
        a = torch.where(e1[..., 1:2].abs() < 0.9, torch.tensor([0.0, 1.0, 0.0], device=dev).expand_as(e1), torch.tensor([1.0, 0.0, 0.0], device=dev).expand_as(e1))
        e2 = torch.linalg.cross(e1, a); e2 = e2 / e2.norm(dim=-1, keepdim=True); e3 = torch.linalg.cross(e1, e2)
        th = torch.exp(s.lthick)[:, None].expand_as(L)
        Rm = torch.stack([e1, e2, e3], -1); Sd = torch.stack([L / 2, th, th], -1)
        Sig = Rm @ torch.diag_embed(Sd ** 2) @ Rm.transpose(-1, -2)
        op = torch.sigmoid(s.lopac)[:, None].expand_as(L)
        return mid.reshape(-1, 3), Sig.reshape(-1, 3, 3), op.reshape(-1), e1.reshape(-1, 3)
    def priors(s):
        d = s.dirs; L = d.norm(dim=-1); p = s.pts()
        bend = ((d[:, 1:] - d[:, :-1]) ** 2).sum(-1).mean() / 0.05 ** 2
        seg = ((L - L.mean(1, keepdim=True)) ** 2).mean() / 0.05 ** 2                       # equal segments along a strand
        rootshell = ((s.root.norm(dim=-1) - R_SKIN) ** 2).mean() / 0.2 ** 2
        inside = torch.relu(R_SKIN - 0.05 - p[:, 1:].norm(dim=-1)).pow(2).mean() / 0.1 ** 2
        sparse = (torch.sigmoid(s.lopac) * s.extra.float()).mean()
        return bend, seg, rootshell, inside, sparse
def render(lashes, Rm, tv, box, B, bias, want_dir=False):
    """grey over box (x0, x1, y0, y1) for a frame whose pose is X_t = Rm X + tv (lid frame X); same image model as cl_tomo.render"""
    x0, x1, y0, y1 = box; Wv, P = cam_mats(box)
    mu, Sig, op, e1 = lashes.gaussians(); Xe = mu @ Rm.T + tv; Se = Rm[None] @ Sig @ Rm.T[None]
    ndc, v = project(Xe, Wv, P); cov = cov2d_px(v, Se)
    det0 = cov[:, 0, 0] * cov[:, 1, 1] - cov[:, 0, 1] ** 2
    with torch.no_grad(): sdof = APER * FPX * (v[:, 2] - FOCUS).abs() / (v[:, 2] * FOCUS) / 4.0
    cov = cov + (sdof ** 2 + 0.3)[:, None, None] * torch.eye(2, device=dev)[None]          # thin-lens defocus + GH's 0.3 px^2 low-pass
    det = cov[:, 0, 0] * cov[:, 1, 1] - cov[:, 0, 1] ** 2; opn = (op * torch.sqrt(torch.clamp(det0, min=1e-8) / det)).clamp(max=0.99)
    conic = torch.stack([cov[:, 1, 1], -cov[:, 0, 1], cov[:, 0, 0]], -1) / det[:, None]
    col = torch.zeros(len(mu), 10, device=dev); col[:, 0] = 1.0
    if want_dir:
        ex = Xe + 0.1 * (e1 @ Rm.T); n2, _ = project(ex, Wv, P); dd = (n2[:, :2] - ndc[:, :2]) * torch.tensor([(x1 - x0) / 2, (y1 - y0) / 2], device=dev)
        dd = dd / dd.norm(dim=-1, keepdim=True).clamp(min=1e-6); col[:, 1:3] = dd
    st = GaussianRasterizationSettings(image_height=int(y1 - y0), image_width=int(x1 - x0), tanfovx=(x1 - x0) / 2 / FPX, tanfovy=(y1 - y0) / 2 / FPX,
                                       bg=torch.zeros(10, device=dev), scale_modifier=1.0, viewmatrix=Wv.T.contiguous(), projmatrix=(P @ Wv).T.contiguous(),
                                       sh_degree=0, campos=C0, prefiltered=True, debug=False)
    out, radii = GaussianRasterizer(st)(means3D=Xe.detach().contiguous(), means2D=ndc.contiguous(), shs=None, colors_precomp=col, opacities=opn[:, None].contiguous(),
                                        scales=None, rotations=None, cov3D_precomp=Se.reshape(-1, 9)[:, [0, 1, 2, 4, 5, 8]].contiguous(), conic_precomp=conic.contiguous())
    A = out[0].clamp(0, 1); Tr = 1 - A
    l = torch.exp(lashes.l_lash); L = l + (B - l) * Tr
    L = L * torch.exp(Fn.interpolate(bias[None, None], size=L.shape, mode="bilinear", align_corners=True)[0, 0])
    L = gblur(L[None, None], SIG0)[0, 0]
    if want_dir:
        dvec = out[1:3]; ang = torch.atan2(dvec[1], dvec[0]); ang = torch.remainder(ang, math.pi) / math.pi      # [0, 1) orientation
        return enc(L), Tr, ang, A
    return enc(L), Tr
# ------------------------------------------------------------------------------------------- init from the detector
def detector_strands(Mf2o):
    d = json.load(open(DET + "BN_f531_lashes.json")); out = []
    for l in d["lashes"] + d.get("lashes_defocused", []):
        if l.get("detector_cls", l["cls"]) not in ("lash", "lash_defocused") and l["cls"] != "lash_defocused": continue
        g = lambda k: np.array(json.loads(l[k]) if isinstance(l[k], str) else l[k], float)
        p = g("points_picture_px"); w = np.nan_to_num(g("width_px"), nan=6.0)
        if len(p) < 3: continue
        q = np.c_[p, np.ones(len(p))] @ Mf2o.T; out.append((l["id"], q, float(np.median(w))))
    return out
def lift(q, d0=0.0, d1=3.0):
    """O picture polyline (root first) -> lid-frame 3D on rays through O, shell depth d0 (root) .. d1 (tip), resampled to NSEG segs"""
    qq = T32(q); dr = ray(qq[:, 0], qq[:, 1]); s = torch.linspace(0, 1, len(q), device=dev); r = R_SKIN + d0 + (d1 - d0) * s
    b = (dr * C0).sum(-1); cc = (C0 * C0).sum() - r ** 2; disc = torch.clamp(b * b - cc, min=0); t = -b - torch.sqrt(disc)
    X = (C0 + dr * t[:, None]).cpu().numpy(); seg = np.linalg.norm(np.diff(X, axis=0), axis=1); cs = np.r_[0, np.cumsum(seg)]
    u = np.linspace(0, cs[-1], NSEG + 1); return np.stack([np.interp(u, cs, X[:, k]) for k in range(3)], 1)
def main():
    name = sys.argv[1]; NIT = int(sys.argv[2]) if len(sys.argv) > 2 else 1500; NEXTRA = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    LOR = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05
    FULLMASK = os.environ.get("GH_FULLMASK") == "1"; BEND = float(os.environ.get("GH_BEND", "0.02"))
    torch.manual_seed(0); np.random.seed(0)
    gpu_lock.acquire("gh_lash " + name)
    W = np.load(OUT + "windows/C1.npy", mmap_mode="r"); w0 = int(np.load(OUT + "windows/C1_frames.npy")[0]); frame = lambda g: clean(np.array(W[g - w0]), 1)
    cp = np.load(OUT + "pose/C1_closedM.npz"); op_ = np.load(OUT + "pose/C1_open.npz"); TCO = json.load(open(OUT + "pose/C1_TCO.json"))["rot_deg"]
    ORF = np.load(OUT + "O_ref.npz"); bo = ORF["border"]; Mf2o = ORF["M_f531_to_O"]
    cf, cP, cR = cp["frames"], cp["pose"], cp["resid"]; dp = np.abs(np.diff(cP[:, 0])); sp = np.r_[np.inf, np.fmax(dp[:-1], dp[1:]), np.inf]
    sharpc = (sp < 0.5) & (cR < 3) & np.all(np.isfinite(cP), 1)
    closed_train = [int(g) for g, s in zip(cf, sharpc) if s and g >= 62650 and (g - 62650) % 8 == 0]
    closed_held = [int(g) for g, s in zip(cf, sharpc) if s and g >= 62650 and (g - 62650) % 8 == 4]
    creep_held = [int(g) for g in cf if 62630 <= g <= 62648]
    of, oP, oR = op_["frames"], op_["pose"], op_["resid"]
    open_train = [int(g) for g, r in zip(of, oR) if 63452 <= g <= 63558 and r < 3 and (g - 63452) % 3 == 0]
    sets = dict(closed_train=closed_train, closed_held=closed_held, creep_held=creep_held, open_train=open_train); print({k: len(v) for k, v in sets.items()}, flush=True)
    cidx = {int(g): i for i, g in enumerate(cf)}; oidx = {int(g): i for i, g in enumerate(of)}
    YC0 = int(np.nanmin(cp["ref_margin"][:, 1]) - 60); BOXC = (0, WP, YC0, HP); BOXO = (0, WP, 0, 640); X = np.arange(WP)
    def mask_open(g):
        if FULLMASK: return ~glint_mask(g[:640])          # GH-style: every pixel of the box is evidence (no lash where none is seen)
        yy = np.arange(640)[:, None]; m = (yy > bo[None] - 280) & (yy < bo[None] + 25); return m & ~glint_mask(g[:640])
    def mask_closed(g):
        if FULLMASK: return ~glint_mask(g[YC0:])
        xs, y, _, _ = margin(g.astype(np.uint8)); yi = np.interp(X, xs, np.nan_to_num(y, nan=-1)); ok = np.interp(X, xs, np.isfinite(y).astype(float)) > 0.5
        yy = np.arange(YC0, HP)[:, None]; m = (yy > yi[None] - 25) & (yy < HP - 2) & ok[None]; return m & ~glint_mask(g[YC0:])
    DC = {g: (lambda im: (im, mask_closed(im)))(frame(g)) for g in closed_train}; DO = {g: (lambda im: (im, mask_open(im)))(frame(g)) for g in open_train}
    Bc0 = dec(np.percentile(np.stack([DC[g][0][YC0:] for g in closed_train]), 85, axis=0)); Bo0 = lashfree(ORF["O"][:640])
    # GH orientation maps of the training frames (GH calc_orients, default argparse settings of calc_orientation_maps.py)
    ORI = {}
    if LOR > 0:
        sys.path.insert(0, GHSRC + "/preprocessing"); import calc_orientation_maps as CO
        for kind, D_, sl in (("c", DC, slice(YC0, HP)), ("o", DO, slice(0, 640))):
            for g, (im, m) in D_.items():
                img = np.repeat(im[sl][..., None], 3, 2)
                od, ov, _ = CO.calc_orients(img, 0.4, 10, 1, 180, 1, 1, 1, 64)
                conf = 1.0 / np.maximum(ov, 1e-4); ORI[(kind, g)] = (T32(od / 180.0), T32(np.clip(conf / np.percentile(conf[m], 90), 0, 1) * m))
        print("orientation maps", len(ORI), flush=True)
    # strands
    roots, dirs, th, opac, ex, ids = [], [], [], [], [], []
    INIT = os.environ.get("GH_INIT"); FREEZE = os.environ.get("GH_FREEZE") == "1"
    if INIT:   # strands from another method (lid frame O, mm), resampled to NSEG segments; FREEZE = photometric calibration only
        for k, q in enumerate(np.load(INIT, allow_pickle=True)["strands"]):
            q = np.asarray(q, float); seg = np.linalg.norm(np.diff(q, axis=0), axis=1); cs = np.r_[0, np.cumsum(seg)]
            if len(q) < 2 or cs[-1] < 0.3: continue
            u = np.linspace(0, cs[-1], NSEG + 1); Pp = np.stack([np.interp(u, cs, q[:, j]) for j in range(3)], 1)
            roots.append(Pp[0]); dirs.append(np.diff(Pp, axis=0)); th.append(0.03); opac.append(0.5); ex.append(False); ids.append(f"I{k:04d}")
        NEXTRA = 0
    else:
        for lid, q, wpx in detector_strands(Mf2o):
            Pp = lift(q); roots.append(Pp[0]); dirs.append(np.diff(Pp, axis=0)); th.append(max(0.02, wpx / 68.0 / 4)); opac.append(0.6); ex.append(False); ids.append(lid)
    xs_line = np.arange(40, 1300, 1.0); yb = np.interp(xs_line, np.arange(WP), np.nan_to_num(bo, nan=np.nanmedian(bo)))
    for k in range(NEXTRA):
        x = np.random.uniform(60, 1290); yb_ = float(np.interp(x, xs_line, yb)) - 8
        ang = np.radians(np.random.uniform(-150, -30)); L = 120
        q = np.array([[x, yb_], [x + L * np.cos(ang) * 0.5, yb_ + L * np.sin(ang) * 0.5], [x + L * np.cos(ang), yb_ + L * np.sin(ang)]])
        Pp = lift(q, 0.0, 2.0); roots.append(Pp[0]); dirs.append(np.diff(Pp, axis=0)); th.append(0.025); opac.append(0.05); ex.append(True); ids.append(f"X{k:03d}")
    LSH = Lashes(np.array(roots), np.array(dirs), np.array(th), np.array(opac), np.array(ex)); print("strands", len(ids), "of which extra", int(np.sum(ex)), flush=True)
    bgc = FullBG(Bc0); bgo = CoarseBG(Bo0)
    tco = torch.nn.Parameter(T32([TCO["rx"], TCO["ry"], TCO["rz"], 0, 0, 0]))
    nC, nO = len(cf), len(of); dc = torch.nn.Parameter(torch.zeros(nC, 2, device=dev)); do_ = torch.nn.Parameter(torch.zeros(nO, 2, device=dev))
    biasC = torch.nn.Parameter(torch.zeros(nC, 3, 3, device=dev)); biasO = torch.nn.Parameter(torch.zeros(nO, 3, 3, device=dev))
    cPt = T32(np.nan_to_num(cP)); oPt = T32(oP)
    def pose_closed(g):
        i = cidx[g]; p = cPt[i]; r = dc[i]; Rt = Rz(p[1] * D2R) @ Rx((p[0] + r[0]) * D2R); tt = torch.stack([p[2], p[3] + r[1], torch.zeros((), device=dev)])
        Rco = Rz(tco[2] * D2R) @ Ry(tco[1] * D2R) @ Rx(tco[0] * D2R); return Rt @ Rco, Rt @ tco[3:6] + tt, i
    def pose_open(g):
        i = oidx[g]; p = oPt[i]; r = do_[i]; Rt = Rz(p[1] * D2R) @ Rx((p[0] + r[0]) * D2R); tt = torch.stack([p[2], p[3] + r[1], p[4]]); return Rt, tt, i
    if FREEZE: LSH.root.requires_grad_(False); LSH.dirs.requires_grad_(False); LOR = 0.0
    opt = torch.optim.Adam(([] if FREEZE else [dict(params=[LSH.root], lr=0.002), dict(params=[LSH.dirs], lr=0.001)]) + [dict(params=[LSH.lthick, LSH.lopac], lr=0.02), dict(params=[LSH.l_lash], lr=0.01),
                            dict(params=list(bgc.parameters()) + list(bgo.parameters()), lr=0.01), dict(params=[tco], lr=0.02), dict(params=[dc, do_], lr=0.01), dict(params=[biasC, biasO], lr=0.01)])
    charb = lambda r: torch.sqrt(r * r + 4.0) - 2.0
    log = []; t0 = time.time(); MAPS = [lambda a: a, lambda a: 1 - a, lambda a: torch.remainder(a + 0.5, 1.0), lambda a: torch.remainder(0.5 - a, 1.0)]; omap = 0
    if LOR > 0:   # angle convention of the Gabor maps vs our rendered direction: picked by data at the detector-initialised start (logged)
        with torch.no_grad():
            sc = np.zeros(4)
            for g in closed_train[:6]:
                Rm, tv, i = pose_closed(g); _, _, ang, A = render(LSH, Rm, tv, BOXC, bgc(), biasC[i], want_dir=True); go, gc = ORI[("c", g)]; wgt = gc * (A > 0.15).float()
                for k, mp in enumerate(MAPS): sc[k] += float(or_loss(mp(ang)[None], go[None], weight=wgt[None]))
        omap = int(np.argmin(sc)); print("orientation convention losses", np.round(sc / 6, 3).tolist(), "-> map", omap, flush=True)
    for it in range(NIT):
        if it % 100 == 0: gpu_lock.between()
        opt.zero_grad(); tot = 0.0; tor = 0.0
        batch = [("c", int(g)) for g in np.random.choice(closed_train, 2, replace=False)] + [("o", int(np.random.choice(open_train)))]
        for kind, g in batch:
            if kind == "c":
                Rm, tv, i = pose_closed(g); im, m = DC[g]; pred, _, ang, A = render(LSH, Rm, tv, BOXC, bgc(), biasC[i], want_dir=True); obs = T32(im[YC0:]); mm = T32(m)
                pr = 4.0 * (dc[i, 0] ** 2 / 0.25 + dc[i, 1] ** 2 / 0.04)
            else:
                Rm, tv, i = pose_open(g); im, m = DO[g]; pred, _, ang, A = render(LSH, Rm, tv, BOXO, bgo(), biasO[i], want_dir=True); obs = T32(im[:640]); mm = T32(m)
                pr = 4.0 * (do_[i, 0] ** 2 / 0.25 + do_[i, 1] ** 2 / 0.04)
            l = (charb(pred - obs) * mm).sum() / mm.sum() + 1e-3 * pr
            if LOR > 0:
                go, gc = ORI[(kind, g)]; wgt = gc * (A.detach() > 0.15).float()
                if wgt.sum() > 50: lo = or_loss(MAPS[omap](ang)[None], go[None], weight=wgt[None]); l = l + LOR * lo; tor += float(lo)
            l.backward(); tot += float(l)
        bend, seg, rs, ins, spr = LSH.priors(); reg = BEND * bend + 0.02 * seg + 0.05 * rs + 0.05 * ins + 0.5 * spr + 5.0 * bgc.prior() + 1.0 * bgo.prior(); reg.backward()
        opt.step(); log.append((tot, tor))
        if it % 100 == 0 or it == NIT - 1:
            lg = np.array(log[-100:]); print(f"{it} loss {lg[:, 0].mean():.3f} or {lg[:, 1].mean():.3f} tco {tco.detach().cpu().numpy().round(2)} opac>0.3 {int((torch.sigmoid(LSH.lopac) > 0.3).sum())} "
                                              f"mem {torch.cuda.max_memory_allocated()/1e9:.2f} GB {time.time()-t0:.0f}s", flush=True)
    with torch.no_grad():
        np.savez_compressed(OUTD + f"{name}.npz", pts=LSH.pts().cpu().numpy(), thick=torch.exp(LSH.lthick).cpu().numpy(), opac=torch.sigmoid(LSH.lopac).cpu().numpy(), ids=np.array(ids),
                            extra=np.array(ex), l_lash=float(torch.exp(LSH.l_lash)), tco=tco.cpu().numpy(), dc=dc.cpu().numpy(), do=do_.cpu().numpy(), bgc=bgc().cpu().numpy(), bgo=bgo().cpu().numpy(),
                            YC0=YC0, sets=json.dumps(sets), log=np.array(log), note=__doc__, args=json.dumps(dict(NIT=NIT, NEXTRA=NEXTRA, LOR=LOR, FULLMASK=FULLMASK, BEND=BEND, INIT=INIT, FREEZE=FREEZE)))
    print("saved", OUTD + f"{name}.npz", flush=True)
if __name__ == "__main__":
    main()
