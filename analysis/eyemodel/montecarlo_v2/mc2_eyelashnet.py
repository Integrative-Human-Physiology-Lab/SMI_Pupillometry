"""EyelashNet (Xiao et al., SIGGRAPH Asia 2021; authors' weights, TOOLS/EyelashNet) alpha matte of f531 over the FULL picture width
(T3 ran x 500-1451 only, so the temporal tangle was never covered), scale 0.3 (T3: best; at 1.0 / 0.5 the alpha is nearly empty),
no trimap, as BENCHMARK/code_t23/run_eyelashnet.py. T3: it never calls a lash SHADOW a lash (0 % of shadow tracks) and does not fire on
the cornea -> a confident lash / not-shadow cue for births. Output: montecarlo_v2/eyelashnet/alpha_f531.npy (full res, 0..1)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc2_gpu; mc2_gpu.acquire("EyelashNet alpha f531")
TOOL = "D:/Komisaruk_Lab/Iris Study/TOOLS/EyelashNet"; sys.path.insert(0, f"{TOOL}/src")
import numpy as np, cv2, toml, torch, torch.nn.functional as F
import utils, networks
from utils import CONFIG
import mc2_data as DA
OUT = DA.OUT + "eyelashnet/"; os.makedirs(OUT, exist_ok=True)
utils.load_config(toml.load(f"{TOOL}/src/config/EyelashNet.toml"))
model = networks.get_generator(encoder=CONFIG.model.arch.encoder, decoder=CONFIG.model.arch.decoder).cuda()
ck = torch.load(f"{TOOL}/weights/EyelashNet/best_model.pth", map_location="cuda"); model.load_state_dict(utils.remove_prefix_state_dict(ck["state_dict"]), strict=True); model.eval()
im, _ = DA.frame(DA.F531); g0 = np.clip(im[:700], 0, 255).astype(np.uint8); s = 0.3
g = cv2.resize(g0, None, fx=s, fy=s, interpolation=cv2.INTER_AREA); hh, ww = g.shape; th, tw = 32 * ((hh - 1) // 32 + 1), 32 * ((ww - 1) // 32 + 1)
img = np.pad(np.repeat(g[:, :, None], 3, 2), ((32, th - hh + 32), (32, tw - ww + 32), (0, 0)), mode="reflect")
mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
x = torch.from_numpy(img.transpose(2, 0, 1).astype(np.float32) / 255.).sub_(mean).div_(std)[None].cuda()
tr = F.one_hot(torch.from_numpy(np.ones(img.shape[:2], np.int64)), 3).permute(2, 0, 1).float()[None].cuda()
with torch.no_grad(): a, _ = model(x, tr)
a = a[0, 0].cpu().numpy()[32:hh + 32, 32:ww + 32]; A = cv2.resize(a, (g0.shape[1], g0.shape[0]), interpolation=cv2.INTER_LINEAR).clip(0, 1)
np.save(OUT + "alpha_f531.npy", A.astype(np.float32)); print("alpha > 0.25 fraction of the band %.3f" % (A[DA.band_mask()[:700]] > 0.25).mean())
o = cv2.cvtColor(g0, cv2.COLOR_GRAY2BGR); o[A > 0.25] = (0.4 * o[A > 0.25] + 0.6 * np.array([255, 0, 255])).astype(np.uint8)
cv2.imwrite(DA.OUT + "REVIEW/K_eyelashnet_f531.png", np.vstack([cv2.cvtColor(g0, cv2.COLOR_GRAY2BGR), o]))
