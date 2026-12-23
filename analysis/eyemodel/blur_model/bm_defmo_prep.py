"""DeFMO input prep (repo .venv, CPU): DeFMO (Rozumnyi et al. CVPR 2021, eq. 3) assumes ONE object moving over a STATIC background
B. Here the whole lid moves, so the fast frame is first stabilised into the steady lid frame at the SKIN depth (the skin then stands
still up to its own blur; lashes in front keep their parallax + blur as the 'moving object'). Background = the steady frame with the
dark lashes removed (grey dilation 9 px + median 21 px, as bm_core's background init). Crops 320 x 240 (DeFMO's training size).
Writes LASH_MATCH/blur_model/defmo/<rid>_t<t>_in.npz (im, bg, steady: uint8 grey)"""
import sys, os, numpy as np, cv2, torch
sys.path.insert(0, __file__.replace("\\", "/").rsplit("/", 1)[0])
import bm_core as BC
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/blur_model/defmo"; os.makedirs(OUT, exist_ok=True)
for rid, ts in (("LS784", (5, 6, 7)), ("R53", (3, 4, 5)), ("R19", (4, 5, 6))):
    R = BC.Reo(rid); M = BC.BlurModel(R, [0.0], R.run, bg_mode="steady", use_alpha=False, blur=False)
    st = R.frame(R.il); bg = cv2.medianBlur(cv2.dilate(st, np.ones((9, 9), np.uint8)), 21)
    cx = int(R.xmax / 2 + 20); cy = int(R.border[cx] - 70); X0, Y0 = max(0, cx - 160), max(0, cy - 120)
    yy, xx = np.mgrid[Y0:Y0 + 240, X0:X0 + 320].astype(np.float32); pts = BC.T64(np.c_[xx.ravel(), yy.ravel()])
    for t in ts:
        with torch.no_grad():
            D = M.fwd_disp(float(t))[0].permute(2, 0, 1)[None]
            d = torch.nn.functional.grid_sample(D, M._norm_node(pts)[None, None], mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0].T.cpu().numpy()
        mx = (xx.ravel() + d[:, 0]).reshape(240, 320).astype(np.float32); my = (yy.ravel() + d[:, 1]).reshape(240, 320).astype(np.float32)
        im = cv2.remap(R.frame(t), mx, my, cv2.INTER_LINEAR)
        np.savez_compressed(f"{OUT}/{rid}_t{t}_in.npz", im=im, bg=bg[Y0:Y0 + 240, X0:X0 + 320], steady=st[Y0:Y0 + 240, X0:X0 + 320], box=np.array([X0, Y0]), speed=R.speed[t])
        print(rid, t, "speed", R.speed[t], "crop", X0, Y0, flush=True)
