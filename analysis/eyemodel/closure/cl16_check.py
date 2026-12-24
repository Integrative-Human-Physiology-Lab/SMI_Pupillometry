"""Check picture: the fitted volume's prediction of TRAINING frames (one closed, one open) next to the observations, with the
pose and background of the fit (no test-time refit). CPU (CL_CPU=1) so it can run while the GPU is held. usage: cl16_check.py VOL"""
import os; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"; os.environ["CL_CPU"] = "1"   # CPU worker: never touch the GPU
import os, sys, json, numpy as np, cv2
os.environ["CL_CPU"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from cl_tomo import *
import torch
VN = sys.argv[1]; z = np.load(OUT + f"tomo/{VN}.npz"); sets = json.loads(str(z["sets"]))
vol = Volume(list(z["depths"]), ybox=tuple(z["ybox"]))
with torch.no_grad():
    a = np.clip(z["alpha"].astype(np.float32), 1e-6, 1 - 1e-6); vol.theta.copy_(T32(np.log(a / (1 - a)))[None]); vol.l_lash.copy_(torch.tensor(float(np.log(z["l_lash"]))))
W = np.load(OUT + "windows/C1.npy", mmap_mode="r"); w0 = int(np.load(OUT + "windows/C1_frames.npy")[0])
cp = np.load(OUT + "pose/C1_closedM.npz"); op = np.load(OUT + "pose/C1_open.npz"); cidx = {int(g): i for i, g in enumerate(cp["frames"])}; oidx = {int(g): i for i, g in enumerate(op["frames"])}
t = z["tco"]; YC0 = int(z["YC0"])
def Rco(): return Rz(T32(t[2]) * D2R) @ Ry(T32(t[1]) * D2R) @ Rx(T32(t[0]) * D2R)
rows = []
with torch.no_grad():
    g = sets["closed_train"][len(sets["closed_train"]) // 2]; i = cidx[g]; p = cp["pose"][i]; dc = z["dc"][i]
    Rt = Rz(T32(p[1]) * D2R) @ Rx(T32(p[0] + dc[0]) * D2R); tt = T32([p[2], p[3] + dc[1], 0.0])
    pred, Tr = render(vol, Rt @ Rco(), Rt @ T32(t[3:6]) + tt, (0, WP, YC0, HP), T32(z["bgc"]), T32(z["biasC"][i]))
    obs = clean(np.array(W[g - w0]), 1)[YC0:]; bgl = enc(T32(z["bgc"])).numpy()
    rows.append(("closed train %d" % g, obs, pred.numpy(), bgl, (1 - Tr.numpy()) * 255))
    g = sets["open_train"][len(sets["open_train"]) // 2]; i = oidx[g]; p = op["pose"][i]; do = z["do"][i]
    Rt = Rz(T32(p[1]) * D2R) @ Rx(T32(p[0] + do[0]) * D2R); tt = T32([p[2], p[3] + do[1], p[4]])
    pred, Tr = render(vol, Rt, tt, (0, WP, 0, 640), T32(z["bgo"]), T32(z["biasO"][i]))
    obs = clean(np.array(W[g - w0]), 1)[:640]; rows.append(("open train %d" % g, obs, pred.numpy(), enc(T32(z["bgo"])).numpy(), (1 - Tr.numpy()) * 255))
out = []
for lab, *ims in rows:
    t8 = [cv2.cvtColor(np.clip(im, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR) for im in ims]
    for k, nm in enumerate(("observed", "model", "background", "lash opacity")): cv2.putText(t8[k], f"{lab}: {nm}", (8, 28), 0, 0.9, (0, 255, 255), 2)
    out.append(cv2.resize(np.vstack([np.hstack(t8[:2]), np.hstack(t8[2:])]), None, fx=0.45, fy=0.45))
Wd = max(o.shape[1] for o in out); cv2.imwrite(OUT + f"_scratch/check_{VN}.png", np.vstack([np.pad(o, ((0, 0), (0, Wd - o.shape[1]), (0, 0))) for o in out])); print("ok")
