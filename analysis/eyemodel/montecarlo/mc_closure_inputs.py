"""Closure evidence for the Monte Carlo (CPU): (1) the closure agent's clean CLOSED STACK of C1 (closed_stack_C1.npz: per-pixel median
of 407 sharp closed frames lid-registered to frame 63000) as an extra training view 'C1_stack' with the pose of C1_g63000; (2) the
roots of the lashes its detector found in the stack (closed_lashes_C1.json, class 'lash') mapped to root-line arc positions s
through the C1_g63000 pose (nearest projected root-line point) -> closure_births.json, a birth proposal component.
usage: mc_closure_inputs.py"""
import json, numpy as np, torch, cv2
import mc_geom as MG, mc_render as MR, mc_views as MV
A = MG.anchors(); RL = MG.RootLine(A); ref = MV.load_view("C1_g63000")
z = np.load(MG.LM + "closure/closed_stack_C1.npz"); y0 = int(z["y0"]); st = z["stack"].astype(np.float32); H = st.shape[0]
W1 = np.load(MG.LM + "closure/windows/C1.npy", mmap_mode="r"); w1 = int(np.load(MG.LM + "closure/windows/C1_frames.npy")[0])
full = np.array(W1[63000 - w1]).astype(np.float32); valid = np.zeros_like(full, bool)
full[y0:y0 + H] = np.where(np.isfinite(st), st, full[y0:y0 + H]); valid[y0:y0 + H] = np.isfinite(st)
# the stack already has the fixed pattern removed: build the view without a second cleaning
v = dict(ref); v["name"] = "C1_stack"; v["kind"] = "closure_stack"; v["obs"] = MV.half(full); v["bg"] = MV.background(full)
g = MV.glint_mask(full, np.zeros_like(valid)); v["glint"] = g | (MV.half(valid.astype(np.float32)) < 0.99)
v["mask"] = MV.roi_mask(v, RL); v["weight"] = 1.0; v["pose_src"] = "C1_g63000 (margin pose); obs = closure agent's closed stack"; MV.save(v)
print("C1_stack view: ROI px", int(v["mask"].sum()))
# closed-lash roots -> s
d = json.load(open(MG.LM + "closure/closed_lashes_C1.json")); roots = [np.array(l["root_px"], float) for l in d["lashes"] if l.get("cls") == "lash"]
VS = MR.ViewSet([dict(ref)]); sv = torch.linspace(-1, RL.length + 0.5, 1500, device=MG.dev); P0 = RL.torch_xyz(sv)[0][:, None]
with torch.no_grad(): q, _, _ = VS.transform(P0)
q = q[:, 0, 0, 0].cpu().numpy() * 2 + 0.5; out = []
for r in roots:
    k = int(np.argmin(np.linalg.norm(q - r, axis=1))); out.append(dict(root_px=r.tolist(), s=float(sv[k]), dist_px=float(np.linalg.norm(q[k] - r))))
json.dump(dict(note="closed-stack lash roots (closure agent) mapped to root-line arc s (mm) via the C1_g63000 pose", births=out), open(MG.OUT + "closure_births.json", "w"), indent=1)
print("closure births:", [(round(o["s"], 2), round(o["dist_px"])) for o in out])
