"""EyelashNet on every frame of the second BN file (24,119), on the card; same picture and settings as eyelashnet.py. reads the video once from the start (no jumping). skips finished frames. usage: eln_all.py [N]"""
import sys, os, json, time, numpy as np, cv2; sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo_v2"); import mc2_gpu; mc2_gpu.acquire("lash network on the whole video"); T = "D:/Komisaruk_Lab/Iris Study/TOOLS/EyelashNet"; sys.path.insert(0, T + "/src"); import toml, torch, torch.nn.functional as F, utils, networks
from utils import CONFIG
from concurrent.futures import ThreadPoolExecutor
utils.load_config(toml.load(T + "/src/config/EyelashNet.toml")); m = networks.get_generator(encoder=CONFIG.model.arch.encoder, decoder=CONFIG.model.arch.decoder).cuda(); m.load_state_dict(utils.remove_prefix_state_dict(torch.load(T + "/weights/EyelashNet/best_model.pth", map_location="cuda")["state_dict"]), strict=True); m.eval(); M = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1).cuda(); S = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1).cuda()
O = "D:/Komisaruk_Lab/Iris Study/_cache_eln/"; V = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/BN_070622/LEFT_BN_070622_V0215_20780207_165810_1.mp4"; N = int(sys.argv[1]) if len(sys.argv) > 1 else 24119; cap = cv2.VideoCapture(V); B = []; t0 = time.time(); n = 0; ex = ThreadPoolExecutor(6); fu = []
def save(f, a): t = O + f"t_{f}.png"; cv2.imwrite(t, (cv2.resize(a, (960, 1080)).clip(0, 1) * 255).astype(np.uint8)); os.replace(t, O + f"{f}.png")
def go():
    global B, fu, n
    if not B: return
    X = []
    for _, g0 in B: g = cv2.resize(g0, None, fx=.3, fy=.3, interpolation=cv2.INTER_AREA); h, w = g.shape; th, tw = 32 * ((h - 1) // 32 + 1), 32 * ((w - 1) // 32 + 1); X.append(np.pad(g, ((32, th - h + 32), (32, tw - w + 32)), mode="reflect"))
    x = torch.from_numpy(np.stack(X)).cuda().float()[:, None].expand(-1, 3, -1, -1) / 255.; t = torch.zeros_like(x); t[:, 1] = 1
    with torch.no_grad(): a = m((x - M) / S, t)[0][:, 0, 32:h + 32, 32:w + 32].cpu().numpy()
    fu += [ex.submit(save, f, q) for (f, _), q in zip(B, a)]; n += len(B); B = []
    if len(fu) > 200: [q.result() for q in fu]; fu = []
for i in range(N):
    ok, a = cap.read()
    if not ok: print("video ended at", i); break
    f = 49380 + i
    if os.path.exists(O + f"{f}.png"): continue
    B.append((f, cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)[:, 900:1860]))
    if len(B) == 6: go()
    if n and n % 3000 < 6 and not B: print(n, "frames, %.1f min" % ((time.time() - t0) / 60), flush=True)
go(); [q.result() for q in fu]; mc2_gpu.release(); print("ELNDONE", n, "%.1f min" % ((time.time() - t0) / 60))
