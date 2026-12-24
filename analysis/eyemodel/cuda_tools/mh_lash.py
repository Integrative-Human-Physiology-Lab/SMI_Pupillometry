"""MonoHair (Wu et al., CVPR 2024; KeyuWu-CS/MonoHair, commit 38c3bce) adapted to the BN_070622 LEFT lashes of closure C1.
MonoHair = (1) coarse geometry (Instant-NGP + COLMAP), (2) PMVO: patch-based multi-view optimisation of a 3D orientation per
point from 2D Gabor orientation maps, (3) DeepMVSHair interior (not applicable: lashes have no interior), (4) HairGrow: strands
traced through the voxelised orientation field from scalp seeds.
Used VERBATIM from the MonoHair source (imported, not copied): PMVO.PMVO (forward / filter_points / refine), PMVO.filter_negative_points,
PMVO.refine (voxelisation into Occ3D / Ori3D), preprocess_capture_data.GaborFilter.calOrientationGabor (the orientation and
confidence maps, DoG 0.4 / 10 as calculate_orientation), Utils.Camera_utils.Camera (projection model), HairGrow.HairGrowing
(GenerateGuideStrandFromScalp), Utils.PMVO_utils.compute_points_similarity; parameters of configs/reconstruct/base.yaml +
big_wavy1.yaml (patch 7, conf_threshold 0.15, threshold 0.025, grow_threshold 0.85).
Replaced (ours):
  - (1) coarse geometry: no COLMAP / NeRF is possible (fixed camera, nothing static in the lid frame but the lid). Candidate
    points = the closure agent's lid-frame lash tomography (tomo/<VOL>.npz, alpha > ALPHA_T on its shells) if present; else a
    dense frustum grid (O picture px step 3 x shell depth 0..9 mm step 0.25) that MonoHair's own filter_negative_points carves
    by the per-view lash masks (visual hull), exactly its 'filter low conf points' step;
  - cameras: one MonoHair Camera per C1 frame (closed: cl7 o T_CO, open: cl6), world = lid frame of O; geom_bn pinhole mapped to
    MonoHair's NDC convention (fx = -2F/W, cx = 2/W, fy = 2F/H, cy = 0; OpenGL camera z = -forward) so uv2pixel gives picture px;
  - units: MonoHair's thresholds and its fixed 256 x 256 x 192 voxel grid (2.5 mm voxels, +-0.32 m) are for heads in metres;
    lid-frame mm are scaled by S = 17 / 1000 (voxel = 0.147 mm real, grid 37.6 x 37.6 x 28.2 mm) and centred on the lash region;
  - depth maps: lashes are never hidden behind a bust here (thin fringe in front of the lid / globe), so every point is visible
    (depth = +inf in MonoHair's encoding);
  - hair mask per view = the cl10 lash region AND Gabor confidence > MASK_T;
  - scalp = the lash ROOT line: the O lid border lifted to the lid-skin shell r 13.36 mm, normals = shell outward normal tilted
    upward 45 deg (lashes leave the margin forward / up); bust = the skin shell (for PMVO's head-proximity rule).
usage: mh_lash.py NAME [VOL=V19 | grid] ; writes BENCHMARK/T9_cuda_tools/mh/<NAME>/ (MonoHair's own optimize/ refine/ files) + strands.npz"""
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__))); import gpu_lock   # lock BEFORE any CUDA import
if __name__ == "__main__": gpu_lock.acquire(_o.path.basename(_s.argv[0]) + " " + " ".join(_s.argv[1:3])); gpu_lock.cap()
import sys, os, json, time, math, numpy as np, torch, cv2
from easydict import EasyDict as edict
from scipy.spatial import KDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gpu_lock, c1data as CD
from c1data import *                                         # cl_tomo geometry + helpers
MH = "D:/Komisaruk_Lab/Iris Study/TOOLS/MonoHair/src"; sys.path.insert(0, MH); sys.path.insert(0, MH + "/preprocess_capture_data")
_argv = sys.argv; sys.argv = [sys.argv[0]]
import PMVO as PM, HairGrow as HG
from Utils.Camera_utils import Camera
from GaborFilter import calOrientationGabor
from skimage.filters import difference_of_gaussians
sys.argv = _argv
S = 17.0 / 1000.0; ALPHA_T = 0.3; MASK_T = 0.25; R_SKIN = 13.36; MASKMODE = os.environ.get("MH_MASK", "conf")
OUTD = "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/mh/"
def to_world(Pmm, c): return (Pmm - c) * S
def to_mm(Pw, c): return Pw / S + c
def mh_camera(Rm, tv, c, key):
    """lid-frame mm X -> eye X_e = Rm X + tv -> geom_bn camera. In MonoHair world coords w = (X - c) S:
    cam = [RT; UP; -FW] (X_e - C0) / 1000 * (S*1000 scale kept) -> pose acting on w"""
    Rv = np.stack([G.Rt, G.Up, -G.Fw]); R = Rv @ Rm; t = Rv @ (Rm @ c + tv - G.C_REF)          # cam (mm) = R X + t, X = w / S + c
    pose = np.eye(4); pose[:3, :3] = R; pose[:3, 3] = t * S                                      # cam (scaled) = R w + t S  (same scale as w)
    return Camera((-2 * G.F / WP, 2 * G.F / HP, 2.0 / WP, 0.0), pose.astype(np.float32), key)
def tiled_gabor(gab, img, tile=96, pad=8):
    """MonoHair calOrientationGabor.forward (iter 1, threshold 0) reproduced in ROW TILES with two passes over the 180 filters
    (pass 1 max / argmax, pass 2 variance), so no 180-map stack is ever held; normalisation by the GLOBAL max as in the original.
    Returns (best orientation rad, confidence) like forward()'s best_orientTensor / confidenceTensor."""
    import torch.nn.functional as Fn_
    K = [gab.gabor_fn(17, 1, 1, torch.full((1,), math.pi * k / gab.numKernels, device="cuda"), 1.8, 2.4, 4) for k in range(gab.numKernels)]
    th = torch.tensor([math.pi * k / gab.numKernels for k in range(gab.numKernels)], device="cuda"); H, W = img.shape
    best = np.zeros((H, W), np.float32); var = np.zeros((H, W), np.float32)
    for y0 in range(0, H, tile):
        a, b = max(0, y0 - pad), min(H, y0 + tile + pad); x = torch.tensor(img[a:b], dtype=torch.float32, device="cuda")[None, None]
        mx = None
        for k in range(gab.numKernels):
            r = Fn_.conv2d(x, K[k], padding=8).abs()[0, 0]
            if mx is None: mx = r; am = torch.zeros_like(r)
            else: m = r > mx; mx = torch.where(m, r, mx); am = torch.where(m, torch.full_like(r, k), am)
        bo = am * math.pi / gab.numKernels; v = torch.zeros_like(mx)
        for k in range(gab.numKernels):
            r = Fn_.conv2d(x, K[k], padding=8).abs()[0, 0]; d = torch.minimum((bo - th[k]).abs(), torch.minimum((bo - th[k] - math.pi).abs(), (bo - th[k] + math.pi).abs()))
            v = v + d * (r - mx) ** 2
        v = torch.sqrt(v); s0 = y0 - a; best[y0:min(H, y0 + tile)] = torch.where(v > 0, bo, torch.zeros_like(bo))[s0:s0 + min(tile, H - y0)].cpu().numpy()
        var[y0:min(H, y0 + tile)] = v[s0:s0 + min(tile, H - y0)].cpu().numpy(); torch.cuda.synchronize()
    conf = np.clip((var / max(var.max(), 1e-12) - gab.clamp_confidence_low) / (gab.clamp_confidence_high - gab.clamp_confidence_low), 0, 1)
    return best, conf.astype(np.float32)
def main():
    name = sys.argv[1]; VOL = sys.argv[2] if len(sys.argv) > 2 else "V19"; od = OUTD + name + "/"; os.makedirs(od, exist_ok=True)
    torch.manual_seed(0); np.random.seed(0)
    gpu_lock.acquire("mh_lash " + name)
    D = C1(tco_from=VOL if VOL != "grid" else None); dev_ = "cuda:0"
    views = [("c", g) for g in D.sets["closed_train"][::3]] + [("o", g) for g in D.sets["open_train"][::2]]   # every 3rd closed / 2nd open train frame (GPU memory: ~31 MB of maps per view, 2 GB cap)
    gab = calOrientationGabor().cuda(); cams, Ori, Conf, masks, depths = {}, {}, {}, {}, {}
    centre = np.array([0.0, 6.0, -12.0])                                                    # lid-frame centre of the fringe (mm)
    for kind, g in views:
        im = D.frame(g); key = f"{kind}{g}"
        if kind == "c":
            Rm, tv = D.pose_closed(g); reg = np.zeros((HP, WP), bool); reg[D.YC0:] = D.mask_closed(im)
        else:
            Rm, tv = D.pose_open(g); reg = np.zeros((HP, WP), bool); reg[:640] = D.mask_open(im)
        rows = slice(D.YC0, HP) if kind == "c" else slice(0, 640)                              # Gabor on the region rows only (memory)
        # MonoHair's Gabor bank (sigma 1.8 / 2.4 px, lambda 4 px) is tuned to hair 2-4 px wide; BN lashes are 7-15 px wide here, so
        # the maps are computed at HALF resolution (lashes 3.5-7 px) and brought back to full res (orientation nearest, confidence
        # bilinear). This also keeps the 180-filter stack inside the free VRAM (full res needed ~4 GB and crashed).
        reg_im = cv2.resize(im[rows], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        img = difference_of_gaussians(reg_im / 255.0, 0.4, 10)
        gpu_lock.between(); gpu_lock.guard(500, 'gabor')
        with torch.no_grad(): best, conf = tiled_gabor(gab, img)
        hr, wr = im[rows].shape
        ob = cv2.resize(best, (wr, hr), interpolation=cv2.INTER_NEAREST); cb = cv2.resize(conf, (wr, hr), interpolation=cv2.INTER_LINEAR)
        o = np.zeros((HP, WP), np.float32); o[rows] = ob / math.pi * 180; th = (180 - o) / 180 * math.pi   # as Load_Ori_And_Conf (degrees)
        Ori[key] = np.stack([np.sin(th), np.cos(th)], -1).astype(np.float32); c_ = np.zeros((HP, WP), np.float32); c_[rows] = cb; Conf[key] = c_
        del best, conf
        torch.cuda.empty_cache()
        if MASKMODE == "tophat":   # lash segmentation analog of MonoHair's hair mask: dark thin structures (black top-hat 15 px > 8 grey), dilated 3 px
            bt = cv2.morphologyEx(np.clip(im, 0, 255).astype(np.uint8), cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
            seg = cv2.dilate((bt > 8).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0; masks[key] = ((reg & seg).astype(np.float32))[..., None]
        else:
            masks[key] = ((reg & (c_ > MASK_T)).astype(np.float32))[..., None]
        depths[key] = np.full((HP, WP, 1), 1e9, np.float32)
        cams[key] = mh_camera(Rm.cpu().numpy(), tv.cpu().numpy(), centre, key)
        if len(cams) % 5 == 1: print('view', len(cams), key, 'mask px', int(masks[key].sum()), flush=True)
    print("views", len(cams), flush=True)
    # self-check: MonoHair's projection of a lid-frame point == geom_bn picture px
    k0 = next(iter(cams)); kind, g = k0[0], int(k0[1:]); Rm, tv = (D.pose_closed(g) if kind == "c" else D.pose_open(g)); Xt = np.array([[2.0, 8.0, -9.0], [-5.0, 6.0, -10.0]])
    q, _ = G.proj(Xt @ Rm.cpu().numpy().T + tv.cpu().numpy()); w = torch.tensor(to_world(Xt, centre), dtype=torch.float32, device="cuda")
    uv, _ = cams[k0].projection(w.clone()); pix = cams[k0].uv2pixel(uv.clone(), [HP, WP], "cuda").cpu().numpy()
    print("camera check (row, col) vs geom_bn (y, x):", pix.round(2).tolist(), q[:, ::-1].round(2).tolist(), flush=True)
    pm = PM.PMVO(cams, depths, Ori, Conf, masks, device=dev_, image_size=[HP, WP], patch_size=7, visible_threshold=1, conf_threshold=0.15)
    # candidate points
    if VOL != "grid":
        z = np.load(OUT + f"tomo/{VOL}.npz", allow_pickle=True); A = z["alpha"]; dps = list(z["depths"]); y0 = int(z["ybox"][0]); kk, vv, uu = np.where(A > ALPHA_T)
        src = f"tomo/{VOL}.npz alpha > {ALPHA_T}"
    else:
        yy, xx = np.mgrid[0:640:3, 0:WP:3]; bb = np.interp(xx, np.arange(WP), np.nan_to_num(D.bo, nan=np.nanmedian(D.bo))); ok = (yy > bb - 280) & (yy < bb + 25)
        dps = list(np.arange(0, 9.01, 0.25)); vv = np.repeat(yy[ok], len(dps)); uu = np.repeat(xx[ok], len(dps)); kk = np.tile(np.arange(len(dps)), ok.sum()); y0 = 0
        src = "grid (O px step 3 x shells 0..9 mm step 0.25)"
    qx = T32(uu.astype(np.float32)); qy = T32((vv + y0).astype(np.float32)); dr = ray(qx, qy); r = T32(np.array([R_SKIN + dps[k] for k in kk], np.float32))
    b = (dr * C0).sum(-1); disc = torch.clamp(b * b - ((C0 * C0).sum() - r * r), min=0); P = (C0 + dr * (-b - torch.sqrt(disc))[:, None]).cpu().numpy()
    P = P + np.random.uniform(-0.07, 0.07, P.shape)                                          # MonoHair samples num_sample_per_grid jittered points per voxel
    pts = to_world(P, centre).astype(np.float32); print("candidate points", len(pts), src, flush=True)
    # MonoHair module globals its functions expect
    PM.device = dev_; PM.Num_points = 0
    shell = np.random.randn(200000, 3); shell = shell / np.linalg.norm(shell, axis=1, keepdims=True) * R_SKIN; shell = shell[(shell[:, 2] < -3) & (shell[:, 1] > -4)]
    xs = np.arange(40, 1300, 4.0); yb = np.interp(xs, np.arange(WP), np.nan_to_num(D.bo, nan=np.nanmedian(D.bo)))
    dr2 = ray(T32(xs.astype(np.float32)), T32(yb.astype(np.float32))); b2 = (dr2 * C0).sum(-1); d2 = torch.clamp(b2 * b2 - ((C0 * C0).sum() - R_SKIN ** 2), min=0)
    roots = (C0 + dr2 * (-b2 - torch.sqrt(d2))[:, None]).cpu().numpy(); nrm = roots / np.linalg.norm(roots, axis=1, keepdims=True)
    nrm = nrm * np.cos(np.radians(45)) + np.array([0, 1.0, 0]) * np.sin(np.radians(45)); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    PM.bust_tree = KDTree(to_world(shell, centre)); PM.scalp_tree = KDTree(to_world(roots, centre)); PM.scalp_max = to_world(roots, centre).max(0)
    args = edict(device=dev_, save_root=od + "optimize", output_path=od, save_path=od + "refine", data=edict(root=od), PMVO=edict(visible_threshold=1, infer_inner=False, threshold=0.025))
    os.makedirs(args.save_root, exist_ok=True); os.makedirs(args.save_path, exist_ok=True); t0 = time.time()
    # PMVO step 1: MonoHair's filter_negative_points (keeps points seen inside the lash mask in > 1/2 of their visible views)
    # MonoHair's filter_negative_points, applied to 40000-point slices (it splits each into 30 chunks internally; 2 GB VRAM cap)
    si, fi = [], []
    for i in range(0, len(pts), 40000):
        gpu_lock.between(); a, _, c_ = PM.filter_negative_points(pts[i:i + 40000], pm, args); si.append(a); fi.append(c_); torch.cuda.empty_cache()
    surface_index = np.concatenate(si); filter_index = np.concatenate(fi); surface_points = pts[surface_index]
    np.save(args.save_root + "/surface.npy", pts[surface_index]); np.save(args.save_root + "/filter_unvisible.npy", pts[filter_index])
    print("after visual-hull filter", len(surface_points), "%.0f s" % (time.time() - t0), flush=True)
    PM.Num_points = surface_points.shape[0]
    # = PMVO.optimize (verbatim logic) with 1000-point chunks instead of 5000 (2 GB VRAM cap), lock/window check between chunks
    sel_p, sel_o, mls, hci = [], [], [], []
    for i in range(0, len(surface_points), 1000):
        gpu_lock.between(); a, b_, c_, d_ = pm.forward(surface_points[i:i + 1000]); sel_p.append(a.cpu().numpy()); sel_o.append(b_.cpu().numpy()); mls.append(c_.cpu().numpy()); hci.append(d_.cpu().numpy()); torch.cuda.empty_cache()
    np.save(args.save_root + "/select_p.npy", np.concatenate(sel_p)); np.save(args.save_root + "/select_o.npy", np.concatenate(sel_o)); np.save(args.save_root + "/min_loss.npy", np.concatenate(mls)); np.save(args.save_root + "/high_conf_index.npy", np.concatenate(hci))
    sp_ = np.load(args.save_root + "/select_p.npy"); so = np.load(args.save_root + "/select_o.npy"); ml = np.load(args.save_root + "/min_loss.npy"); fu = np.load(args.save_root + "/filter_unvisible.npy")
    print("PMVO optimized", len(sp_), "median loss %.4f" % float(np.median(ml)), "%.0f s" % (time.time() - t0), flush=True)
    # PMVO.refine verbatim except its two hard-coded 5000-point chunks -> 500 (2 GB VRAM cap: its N x 100 x 100 x 3 similarity tensors)
    import inspect, textwrap; src = textwrap.dedent(inspect.getsource(PM.refine)).replace("sub_num = 5000", "sub_num = 500"); exec(compile(src, PM.__file__, "exec"), PM.__dict__)
    PM.refine(sp_, so, ml, pm, fu, args, infer_inner=False, threshold=args.PMVO.threshold, genrate_ori_only=False)
    print("voxelised", "%.0f s" % (time.time() - t0), flush=True)
    # HairGrow from the lash root line
    HG.args = edict(device=dev_, PMVO=edict(infer_inner=False))
    solver = HG.HairGrowing(args.save_path + "/Occ3D.mat", args.save_path + "/Ori3D.mat", device=dev_, image_size=[HP, WP])
    sw = torch.tensor(to_world(roots, centre), dtype=torch.float32, device=dev_); sn = torch.tensor(nrm, dtype=torch.float32, device=dev_)
    sv = HG.points_to_voxel(sw.clone()); sn[:, 1:] *= -1
    strands, nroot = solver.GenerateGuideStrandFromScalp(sv, sn, KDTree(sv.cpu().numpy()), 0.85)
    out = []
    for s_ in strands[:nroot]:
        w_ = HG.voxel_to_points(s_.clone()).cpu().numpy(); out.append(to_mm(w_, centre))
    seg = [np.asarray(HG.voxel_to_points(s_.clone()).cpu().numpy()) for s_ in strands[nroot:]]
    np.savez_compressed(od + "strands.npz", strands=np.array(out, dtype=object), n_root=nroot, segments_mm=np.array([to_mm(x, centre) for x in seg], dtype=object),
                        select_p_mm=to_mm(sp_, centre), select_o=so, min_loss=ml, centre=centre, S=S, src=src, tco_src=D.tco_src, views=json.dumps(list(cams)), note=__doc__)
    print("strands from root line", nroot, "free segments", len(strands) - nroot, "%.0f s" % (time.time() - t0), flush=True)
if __name__ == "__main__":
    main()
