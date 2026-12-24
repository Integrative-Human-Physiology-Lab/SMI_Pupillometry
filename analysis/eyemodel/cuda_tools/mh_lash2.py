"""MonoHair re-run, v2 (Valentin: 'we didn't give it a fair shot'). Same MonoHair code as mh_lash.py (PMVO, filter_negative_points,
refine, calOrientationGabor maths, Camera, HairGrow, imported), with the four fixes asked for:
 (1) OCCUPANCY: candidate points = mh/envelope.npz (mh_envelope.py): every point reachable from the lash root line along curves 0..15 mm
     long, start direction within 55 deg of the take-off axis toward fullrec lash3d_r3, curl -0.05..+0.15 rad/mm; 2.16 M voxels of
     0.147 mm, covering 98.9 % of lash3d_r3 points. Generous on purpose: MonoHair's own visual-hull filter (lash masks in all views)
     carves it; the envelope must not decide the lengths. (Instant-NGP built, but a NeRF needs a static scene seen from many poses: in
     the lid frame there are 2 pose clusters + a few reopening frames, and its density would be the whole lid, not the lashes.)
 (2) RESOLUTION: Gabor orientation / confidence at FULL resolution (tiled row strips, two passes, global normalisation).
 (3) VIEWS: C1 closed (17) + C1 open (17) with the closure agent's poses (V19-refined) + fullrec reopening frames with the Monte Carlo
     agent's per-view poses (mh_views2.py: 13 frames whose MC pose is rigid to <= 2 px; C2 and most moving frames have a lid angle
     PROFILE that MonoHair's rigid Camera cannot represent and were dropped; my own DIS poses for half-open / partial-closure frames
     elsewhere in the hour failed (4-70 px) and were dropped).
     Each view is a 420-row crop of the lash band (Camera principal point shifted), so 47 views fit the 2 GB cap.
 (4) GROWTH: no length target, no cap from me; MonoHair's HairGrow traces until the voxelised orientation field / occupancy stops it
     (its own 256-voxel = 37 mm loop limit). Its hair-specific gravity term (seed direction pulled DOWN, d = [0, 1, 0] in voxel y) is
     REMOVED (seed direction = the skin's outward normal, unforced); lengths are reported, with a 0.5-15 mm safety band: strands > 15 mm
     are cut and FLAGGED (the bound decided, not the data), < 0.5 mm dropped.
Grid: MonoHair's 256 x 256 x 192 voxels at S = 17/1000 (0.147 mm), centred at (0, 6, -16) mm in the O lid frame (covers the envelope).
usage: mh_lash2.py NAME  -> mh/NAME/ (MonoHair's optimize/ refine/ files) + strands.npz"""
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__))); import gpu_lock   # lock BEFORE any CUDA import
if __name__ == "__main__": gpu_lock.acquire(_o.path.basename(_s.argv[0]) + " " + " ".join(_s.argv[1:3])); gpu_lock.cap()
import sys, os, json, time, math, inspect, textwrap, numpy as np, torch, cv2
from easydict import EasyDict as edict
from scipy.spatial import KDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from c1data import *
import mh_lash as ML                                   # tiled_gabor, to_world / to_mm, MonoHair imports (PM, HG, Camera, Gabor)
PM, HG, Camera = ML.PM, ML.HG, ML.Camera
from skimage.filters import difference_of_gaussians
T9 = "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/"; HC = 420; R_SKIN = 13.36; LMAX, LMIN = 15.0, 0.5
ENV = np.load(T9 + "mh/envelope.npz"); CENTRE = ENV["centre"].astype(float); S = float(ENV["S"])
def to_world(P): return (P - CENTRE) * S
def to_mm(W): return W / S + CENTRE
def cam_crop(Rm, tv, y0, key):
    """geom_bn pinhole for a 420-row crop starting at picture row y0 (MonoHair Camera NDC: fy = 2F/HC, cy = (H - 2 y0)/HC - 1)"""
    Rv = np.stack([G.Rt, G.Up, -G.Fw]); R = Rv @ Rm; t = Rv @ (Rm @ CENTRE + tv - G.C_REF)
    pose = np.eye(4); pose[:3, :3] = R; pose[:3, 3] = t * S
    return Camera((-2 * G.F / WP, 2 * G.F / HC, 2.0 / WP, (HP - 2.0 * y0) / HC - 1.0), pose.astype(np.float32), key)
def R_of(p):   # views2 rigid pose: X_e = Rz(p2) Ry(p1) Rx(p0) X_O + t
    return (Rz(T32(p[2]) * D2R) @ Ry(T32(p[1]) * D2R) @ Rx(T32(p[0]) * D2R)).cpu().numpy(), np.asarray(p[3:6], float)
def main():
    name = sys.argv[1]; od = T9 + "mh/" + name + "/"; os.makedirs(od, exist_ok=True); torch.manual_seed(0); np.random.seed(0)
    D = C1(tco_from="V19"); dev_ = "cuda:0"; V2 = np.load(T9 + "mh/views/views2.npz", allow_pickle=True)
    views = [("c", g, None) for g in D.sets["closed_train"][::3]] + [("o", g, None) for g in D.sets["open_train"][::2]]
    views += [("r", int(g), i) for i, (g, grp) in enumerate(zip(V2["g"], V2["group"])) if grp == "reopen_train"]
    gab = ML.calOrientationGabor().cuda(); cams, Ori, Conf, masks, depths, crops = {}, {}, {}, {}, {}, {}
    for kind, g, i in views:
        if kind == "c":
            im = D.frame(g); Rm, tv = D.pose_closed(g); Rm, tv = Rm.cpu().numpy(), tv.cpu().numpy(); y0 = HP - HC; reg = np.zeros((HP, WP), bool); reg[D.YC0:] = D.mask_closed(im)
        elif kind == "o":
            im = D.frame(g); Rm, tv = D.pose_open(g); Rm, tv = Rm.cpu().numpy(), tv.cpu().numpy(); y0 = 0; reg = np.zeros((HP, WP), bool); reg[:640] = D.mask_open(im)
        else:
            im = V2["img"][i].astype(np.float32); Rm, tv = R_of(V2["pose"][i]); y0 = int(np.clip(V2["border"][i] - 280, 0, HP - HC)); reg = ~glint_mask(im)
        key = f"{kind}{g}"; rows = slice(y0, y0 + HC); crops[key] = y0
        img = difference_of_gaussians(im[rows] / 255.0, 0.4, 10)
        gpu_lock.between(); gpu_lock.guard(300, "gabor")
        with torch.no_grad(): best, conf = ML.tiled_gabor(gab, img)                          # FULL resolution, tiled
        th = (180 - best / math.pi * 180) / 180 * math.pi; Ori[key] = np.stack([np.sin(th), np.cos(th)], -1).astype(np.float32); Conf[key] = conf
        bt = cv2.morphologyEx(np.clip(im, 0, 255).astype(np.uint8), cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        seg = cv2.dilate((bt > 8).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        masks[key] = ((reg & seg)[rows].astype(np.float32))[..., None]; depths[key] = np.full((HC, WP, 1), 1e9, np.float32)
        cams[key] = cam_crop(Rm, tv, y0, key); torch.cuda.empty_cache()
        if len(cams) % 6 == 1: print("view", len(cams), key, "crop y0", y0, "mask px", int(masks[key].sum()), flush=True)
    print("views", len(cams), {k: sum(1 for v in views if v[0] == k) for k in "cor"}, flush=True)
    # camera self-check on one view of each kind
    for k0 in [next(k for k in cams if k[0] == c) for c in "cor"]:
        kind, g = k0[0], int(k0[1:]); i = next(v[2] for v in views if f"{v[0]}{v[1]}" == k0)
        Rm, tv = (D.pose_closed(g) if kind == "c" else D.pose_open(g)) if kind != "r" else (None, None)
        if kind != "r": Rm, tv = Rm.cpu().numpy(), tv.cpu().numpy()
        else: Rm, tv = R_of(V2["pose"][i])
        Xt = np.array([[2.0, 8.0, -14.0], [-5.0, 6.0, -15.0]]); q, _ = G.proj(Xt @ Rm.T + tv)
        uv, _ = cams[k0].projection(torch.tensor(to_world(Xt), dtype=torch.float32, device="cuda")); pix = cams[k0].uv2pixel(uv.clone(), [HC, WP], "cuda").cpu().numpy()
        print("camera check", k0, "(row + y0, col):", (pix + [crops[k0], 0]).round(2).tolist(), "geom_bn (y, x):", q[:, ::-1].round(2).tolist(), flush=True)
    pm = PM.PMVO(cams, depths, Ori, Conf, masks, device=dev_, image_size=[HC, WP], patch_size=7, visible_threshold=1, conf_threshold=0.15)
    P = ENV["P"].astype(float); P = P + np.random.uniform(-0.07, 0.07, P.shape); pts = to_world(P).astype(np.float32)
    print("candidate points (envelope)", len(pts), flush=True)
    PM.device = dev_; PM.Num_points = 0
    shell = np.random.randn(200000, 3); shell = shell / np.linalg.norm(shell, axis=1, keepdims=True) * R_SKIN; shell = shell[(shell[:, 2] < -3) & (shell[:, 1] > -4)]
    roots = ENV["roots"].astype(float); nrm = roots / np.linalg.norm(roots, axis=1, keepdims=True)       # unforced: the skin's outward normal
    PM.bust_tree = KDTree(to_world(shell)); PM.scalp_tree = KDTree(to_world(roots)); PM.scalp_max = to_world(roots).max(0)
    args = edict(device=dev_, save_root=od + "optimize", output_path=od, save_path=od + "refine", data=edict(root=od), PMVO=edict(visible_threshold=1, infer_inner=False, threshold=0.025))
    os.makedirs(args.save_root, exist_ok=True); os.makedirs(args.save_path, exist_ok=True); t0 = time.time()
    si, fi = [], []
    for i in range(0, len(pts), 40000):
        gpu_lock.between(); a, _, c_ = PM.filter_negative_points(pts[i:i + 40000], pm, args); si.append(a); fi.append(c_); torch.cuda.empty_cache()
    surface_index = np.concatenate(si); filter_index = np.concatenate(fi); sp = pts[surface_index]
    np.save(args.save_root + "/surface.npy", sp); np.save(args.save_root + "/filter_unvisible.npy", pts[filter_index])
    print("after visual-hull filter", len(sp), "of", len(pts), "%.0f s" % (time.time() - t0), flush=True)
    sel_p, sel_o, mls, hci = [], [], [], []
    for i in range(0, len(sp), 1000):
        gpu_lock.between(); a, b_, c_, d_ = pm.forward(sp[i:i + 1000]); sel_p.append(a.cpu().numpy()); sel_o.append(b_.cpu().numpy()); mls.append(c_.cpu().numpy()); hci.append(d_.cpu().numpy()); torch.cuda.empty_cache()
    for nm_, arr in (("select_p", sel_p), ("select_o", sel_o), ("min_loss", mls), ("high_conf_index", hci)): np.save(args.save_root + f"/{nm_}.npy", np.concatenate(arr))
    sp_ = np.load(args.save_root + "/select_p.npy"); so = np.load(args.save_root + "/select_o.npy"); ml = np.load(args.save_root + "/min_loss.npy"); fu = np.load(args.save_root + "/filter_unvisible.npy")
    print("PMVO optimized", len(sp_), "median loss %.4f" % float(np.median(ml)), "%.0f s" % (time.time() - t0), flush=True)
    src = textwrap.dedent(inspect.getsource(PM.refine)).replace("sub_num = 5000", "sub_num = 500"); exec(compile(src, PM.__file__, "exec"), PM.__dict__)
    PM.refine(sp_, so, ml, pm, fu, args, infer_inner=False, threshold=args.PMVO.threshold, genrate_ori_only=False)
    print("voxelised", "%.0f s" % (time.time() - t0), flush=True)
    # HairGrow, its hair gravity term removed (seed direction not forced)
    src = textwrap.dedent(inspect.getsource(HG.HairGrowing.traceFromScalp))
    src2 = src.replace("Normal = seedNormal + d* min(torch.dot(seedNormal,d)+1, 1)", "Normal = seedNormal + 0 * d").replace(
        "nextTan = Tan + d * min(torch.dot(seedNormal, d) + 1, 1)", "nextTan = Tan")
    assert src2 != src, "HairGrow gravity patch did not apply"
    ns = {}; exec(compile(src2, HG.__file__, "exec"), HG.__dict__, ns); HG.HairGrowing.traceFromScalp = ns["traceFromScalp"]
    HG.args = edict(device=dev_, PMVO=edict(infer_inner=False))
    solver = HG.HairGrowing(args.save_path + "/Occ3D.mat", args.save_path + "/Ori3D.mat", device=dev_, image_size=[HC, WP])
    sw = torch.tensor(to_world(roots), dtype=torch.float32, device=dev_); sn = torch.tensor(nrm, dtype=torch.float32, device=dev_)
    sv = HG.points_to_voxel(sw.clone()); sn[:, 1:] *= -1
    strands, nroot = solver.GenerateGuideStrandFromScalp(sv, sn, KDTree(sv.cpu().numpy()), 0.85)
    out, hit, lens = [], [], []
    for s_ in strands[:nroot]:
        q = to_mm(HG.voxel_to_points(s_.clone()).cpu().numpy()); seg = np.linalg.norm(np.diff(q, axis=0), axis=1); cs = np.r_[0, np.cumsum(seg)]
        L = float(cs[-1]); lens.append(L)
        if L < LMIN: continue
        if L > LMAX: q = q[cs <= LMAX]; hit.append(len(out))
        out.append(q)
    lens = np.array(lens)
    np.savez_compressed(od + "strands.npz", strands=np.array(out, dtype=object), n_root=nroot, hit_bound=np.array(hit, int), raw_lengths_mm=lens, select_p_mm=to_mm(sp_), select_o=so, min_loss=ml,
                        centre=CENTRE, S=S, tco_src=D.tco_src, views=json.dumps(list(cams)), crops=json.dumps(crops), note=__doc__)
    print("strands from root line", nroot, "kept (>= 0.5 mm)", len(out), "hit the 15 mm bound", len(hit), "length median %.2f p10-p90 %s" % (np.median(lens), np.percentile(lens, [10, 90]).round(2).tolist()), "%.0f s" % (time.time() - t0), flush=True)
if __name__ == "__main__":
    main()
