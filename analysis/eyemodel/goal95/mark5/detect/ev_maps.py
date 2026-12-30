"""finder answers (12 directions, size .6) for the 238 good frames, kept on disk for lash_memory3. usage: ev_maps.py dirnet3_final.pt d3"""
import sys, os, numpy as np, cv2; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect"); from track_out import good, T
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo_v2"); W = "D:/Komisaruk_Lab/Iris Study/TOOLS/lash_dirnet/"; sys.path.insert(0, W); import mc2_gpu; mc2_gpu.acquire("finder maps for the lash memory"); import torch, dirnet as dn
O = f"D:/Komisaruk_Lab/Iris Study/_cache_{sys.argv[2]}/"; os.makedirs(O, exist_ok=True); n = dn.Net(48).cuda(); n.load_state_dict(torch.load(W + sys.argv[1], map_location="cuda", weights_only=True)); n.eval()
with torch.no_grad():
    for f in (good if len(sys.argv) < 4 else sorted(int(q[1:-4]) for q in os.listdir(T) if q.startswith("p") and q.endswith(".npy") and not os.path.exists(O + q[1:]))):
        q = cv2.resize(np.load(T + f"p{f}.npy"), None, fx=.6, fy=.6, interpolation=cv2.INTER_AREA); h, w = q.shape; h -= h % 8; w -= w % 8; x = dn.norm(torch.from_numpy(q[:h, :w].copy()).cuda().float()[None, None] / 255)
        with torch.autocast("cuda", torch.float16): p = n(x)[0]
        np.save(O + f"{f}.npy", (p.float().sigmoid() * 255).byte().cpu().numpy())
mc2_gpu.release(); print("EVDONE")
