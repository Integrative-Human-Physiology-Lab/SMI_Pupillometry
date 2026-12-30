"""learned movement (RAFT large, torchvision, trained on public films) against DIS for carrying lashes over a blink: same frames, same judge as carry_dense.py. runs locally."""
import sys; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect"); sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo_v2")
import mc2_gpu; mc2_gpu.acquire("learned movement between lash frames")
import torch; from torchvision.models.optical_flow import raft_large, Raft_Large_Weights as RW
from carry_dense import *
net = raft_large(weights=RW.DEFAULT).cuda().eval()
def warp(a, b): A = np.load(T + f"p{a}.npy"); H_ = (np.vstack([pose(b), [0, 0, 1]]) @ np.vstack([inv(pose(a)), [0, 0, 1]]))[:2]; return H_, cv2.warpAffine(A, H_, (960, 1080), borderMode=cv2.BORDER_REPLICATE), np.load(T + f"p{b}.npy")
@torch.no_grad()
def raft(W, B, box, fine):
    x0, y0, x1, y1 = box; g = (hpv if fine else lambda I: I); t = lambda I: torch.from_numpy(np.ascontiguousarray(g(I)[y0:y1, x0:x1])).cuda().float()[None, None].expand(1, 3, -1, -1) / 127.5 - 1
    f = net(t(W), t(B), num_flow_updates=20)[-1][0].float().cpu().numpy(); F = np.zeros((1080, 960, 2), np.float32); F[y0:y1, x0:x1] = f.transpose(1, 2, 0); return F
R = []; k_ = ("flat", "DIS", "RAFT fine detail", "RAFT raw", "mean DIS + RAFT")
for b in good[::3]:
    A = sorted((a for a in good if EP[a] != EP[b]), key=lambda a: abs(Z[a] - Z[b])); s = []; u = set()
    for a in A:
        if EP[a] not in u: u.add(EP[a]); s.append(a)
        if len(s) == 3: break
    E = evid("d3", b); LB = [rs(np.asarray(l, float)) for l in N1[b]]; tr = cKDTree(np.concatenate(LB)); tb = np.concatenate([tang(l) for l in LB]); r = defaultdict(list); P = np.concatenate(G[b]); lo = np.maximum(P.min(0) - 60, 0).astype(int); hi = np.minimum(P.max(0) + 60, [960, 1080]).astype(int); hi = lo + np.maximum((hi - lo) // 8 * 8, 128); box = (*lo, *hi)
    if hi[0] > 960 or hi[1] > 1080: continue
    for a in s:
        H_, W, Bm = warp(a, b); F1 = dense(a, b, (0,))[1][0]; F2 = raft(W, Bm, box, True); F3 = raft(W, Bm, box, False); FF = dict(zip(k_, (None, F1, F2, F3, (F1 + F2) / 2))); Pa = np.concatenate(G[a]); l0, h0 = Pa.min(0) - 10, Pa.max(0) + 10; La = [l for l in (rs(np.asarray(l, float)) for l in N1[a]) if len(l) >= 9 and (l > l0).all() and (l < h0).all()]
        for push in (0, 6, 12):
            for l in La:
                t = tang(l); q = l + push * np.c_[-t[:, 1], t[:, 0]]
                for k, f in FF.items(): x = carry(q, H_, f); tx = tang(x); d, i = tr.query(x); r[k, push].append((look(E, x, tx).mean(), ((d < 2) & (np.abs((tx * tb[i]).sum(1)) > .93)).mean() >= .5))
    R.append((EP[b], {k: np.mean(v, 0) for k, v in r.items() if v}))
mc2_gpu.release()
for k in k_:
    o = []
    for p in (0, 6, 12): v = np.array([[*x[k, p]] for _, x in R if (k, p) in x]); eo = np.array([a for a, x in R if (k, p) in x]); o += list(np.mean([v[eo == q].mean(0) for q in np.unique(eo)], 0))
    print("%-18s other finder's map: right place %.3f, pushed 6 px %.3f, 12 px %.3f | own finder's line there %.2f, pushed %.2f, %.2f" % (k, o[0], o[2], o[4], o[1], o[3], o[5]))
print("RAFTDONE")
