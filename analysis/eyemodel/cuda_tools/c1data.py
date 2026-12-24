"""Closure C1 (BN_070622 LEFT, frames 62622..63563 = 2nd file 13242..14183, 7:21-7:49) data for the T9 hair-tool adapters, READ
from the closure agent (LASH_MATCH/closure; code analysis/eyemodel/closure): extracted windows (decoded once, sequentially, from
RAW), poses (cl6 open, cl7 closed, cl9 T_CO), the O reference, and its frame sets / masks, reproduced exactly as in cl10_fit.py.
Nothing here refits a pose. If the closure agent's tomography result tomo/<name>.npz exists, its refined T_CO can be used."""
import sys, os, json, numpy as np
CL = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/closure"; sys.path.insert(0, CL)
from cl_tomo import *
from cl_margin import margin
class C1:
    def __init__(s, tco_from=None):
        s.W = np.load(OUT + "windows/C1.npy", mmap_mode="r"); s.w0 = int(np.load(OUT + "windows/C1_frames.npy")[0])
        s.cp = np.load(OUT + "pose/C1_closedM.npz"); s.op = np.load(OUT + "pose/C1_open.npz")
        s.tco = list(json.load(open(OUT + "pose/C1_TCO.json"))["rot_deg"].values()) + [0.0, 0.0, 0.0]; s.tco_src = "pose/C1_TCO.json (cl9 init)"; s.dc = s.do = None
        if tco_from and os.path.exists(OUT + f"tomo/{tco_from}.npz"):
            zt = np.load(OUT + f"tomo/{tco_from}.npz", allow_pickle=True); s.tco = [float(x) for x in zt["tco"]]; s.dc = zt["dc"]; s.do = zt["do"]
            s.tco_src = f"tomo/{tco_from}.npz (cl10 refined T_CO + per-frame dphi, dy)"
        s.ORF = np.load(OUT + "O_ref.npz"); s.bo = s.ORF["border"]; s.Mf2o = s.ORF["M_f531_to_O"]
        cf, cP, cR = s.cp["frames"], s.cp["pose"], s.cp["resid"]; dp = np.abs(np.diff(cP[:, 0])); sp = np.r_[np.inf, np.fmax(dp[:-1], dp[1:]), np.inf]
        sharpc = (sp < 0.5) & (cR < 3) & np.all(np.isfinite(cP), 1)
        of, oR = s.op["frames"], s.op["resid"]
        s.sets = dict(closed_train=[int(g) for g, k in zip(cf, sharpc) if k and g >= 62650 and (g - 62650) % 8 == 0],
                      closed_held=[int(g) for g, k in zip(cf, sharpc) if k and g >= 62650 and (g - 62650) % 8 == 4],
                      creep_held=[int(g) for g in cf if 62630 <= g <= 62648],
                      open_train=[int(g) for g, r in zip(of, oR) if 63452 <= g <= 63558 and r < 3 and (g - 63452) % 3 == 0])
        s.cidx = {int(g): i for i, g in enumerate(cf)}; s.oidx = {int(g): i for i, g in enumerate(of)}
        s.YC0 = int(np.nanmin(s.cp["ref_margin"][:, 1]) - 60); s.BOXC = (0, WP, s.YC0, HP); s.BOXO = (0, WP, 0, 640); s.X = np.arange(WP)
    def frame(s, g): return clean(np.array(s.W[g - s.w0]), 1)
    def mask_open(s, g):
        yy = np.arange(640)[:, None]; m = (yy > s.bo[None] - 280) & (yy < s.bo[None] + 25); return m & ~glint_mask(g[:640])
    def mask_closed(s, g):
        xs, y, _, _ = margin(g.astype(np.uint8)); yi = np.interp(s.X, xs, np.nan_to_num(y, nan=-1)); ok = np.interp(s.X, xs, np.isfinite(y).astype(float)) > 0.5
        yy = np.arange(s.YC0, HP)[:, None]; m = (yy > yi[None] - 25) & (yy < HP - 2) & ok[None]; return m & ~glint_mask(g[s.YC0:])
    def Rco(s, t=None):
        t = s.tco if t is None else t; return Rz(T32(t[2]) * D2R) @ Ry(T32(t[1]) * D2R) @ Rx(T32(t[0]) * D2R)
    def pose_closed(s, g, t=None, refine=True):
        t = s.tco if t is None else t; i = s.cidx[g]; p = np.array(s.cp["pose"][i], float)
        if s.dc is not None and refine: p[0] += s.dc[i, 0]; p[3] += s.dc[i, 1]
        Rt = Rz(T32(p[1]) * D2R) @ Rx(T32(p[0]) * D2R); tt = T32([p[2], p[3], 0.0])
        return Rt @ s.Rco(t), Rt @ T32(t[3:6]) + tt
    def pose_open(s, g):
        i = s.oidx[g]; p = np.array(s.op["pose"][i], float)
        if s.do is not None: p[0] += s.do[i, 0]; p[3] += s.do[i, 1]
        Rt = Rz(T32(p[1]) * D2R) @ Rx(T32(p[0]) * D2R); return Rt, T32([p[2], p[3], p[4]])
    def thirds_of_O_x(s, xO, yO):
        """O picture px -> f531 picture px (inverse cl8 affine) -> detector third (0 temporal, 1 central, 2 nasal; x 0..1270 in thirds)"""
        M = np.r_[s.Mf2o, [[0, 0, 1]]]; q = np.c_[xO, yO, np.ones(len(xO))] @ np.linalg.inv(M).T
        return np.digitize(q[:, 0], [0, 1270 / 3, 2 * 1270 / 3, 1270]) - 1, q[:, :2]
THIRD_MM = np.array([8.6, 9.1, 15.7])           # lash-line length per third (fullrec README, detector x 0..1270 in thirds)
