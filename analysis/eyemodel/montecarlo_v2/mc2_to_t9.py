"""Hand the montecarlo_v2 lashes to the T9 CUDA-tools held-out protocol UNCHANGED (coordinator 2026-12-24: the no-lash control is the
bar on every held-out frame type, scored with their code for comparability):
  BENCHMARK/T9_cuda_tools/code/gh_eval.py     closed C1 held-out frames + creep (+ f531 block median, 8 px background)
  BENCHMARK/T9_cuda_tools/code/eval_reopen.py held-out reopenings R19 / LS784 / R53 (t <= 14) + f531 with the 32 px-node background
Format (their Fixed strand set, = det_frozen.npz): pts (N, 17, 3) in the lid frame of O (X_O = X_f531 @ R, R = Rx(rx0) as
lash3d_to_O.py), thick (Gaussian scale, mm) = tube width / sqrt(12) (same second moment as our box profile), opac = our darkness,
l_lash = our hair radiance; every other array copied from det_frozen.npz (their C1 sets, poses, background).
usage: mc2_to_t9.py <step2 run dir>  -> <run dir>/t9_mc2.npz and run_t9_eval.bat"""
import os, sys, numpy as np, torch
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "montecarlo"))
import mc_geom as MG
T9 = "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/"
def main():
    d = sys.argv[1].rstrip("/") + "/"; z = np.load(d + next(f for f in ("joint.npz", "clump.npz", "closed.npz", "fit1.npz") if os.path.exists(d + f))); tmpl = np.load(T9 + "gh/det_frozen.npz", allow_pickle=True)
    A = MG.anchors(); RL = MG.RootLine(A)
    if "P3" in z.files: P = z["P3"].astype(np.float64)                          # clump model: the strands themselves (singles + children)
    else:
        with torch.no_grad(): P, wv = MG.lash_curves(RL, torch.tensor(z["marks"], dtype=torch.float32))
        P = P.numpy().astype(np.float64)
    out = []
    for p in P:
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; q = np.linspace(0, s[-1], 17)
        out.append(np.stack([np.interp(q, s, p[:, k]) for k in range(3)], -1))
    out = np.array(out)
    M = np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/closure/O_ref.npz")["M_f531_to_O"]; rx0 = np.radians(+float(M[1, 2]) / 15.5)
    cs, sn = np.cos(rx0), np.sin(rx0); R = np.array([[1, 0, 0], [0, cs, -sn], [0, sn, cs]]); pts = (out @ R).astype(np.float32)
    keep = {k: tmpl[k] for k in tmpl.files if k not in ("pts", "thick", "opac", "ids", "extra", "l_lash", "note", "args", "log")}
    np.savez_compressed(d + "t9_mc2.npz", pts=pts, thick=((z["w"] if "w" in z.files else np.full(len(pts), 0.09)) / np.sqrt(12)).astype(np.float32), opac=np.clip(z["rho"], 1e-4, 0.999).astype(np.float32),
                        ids=np.array([f"M{i:04d}" for i in range(len(pts))]), extra=np.zeros(len(pts), bool), l_lash=float(z["l_m"]), log=np.zeros((1, 2)),
                        note=np.array(f"montecarlo_v2 strands from {d} ({len(pts)} strands)"),
                        args=np.array(d), **keep)
    code = T9 + "code/"
    bat = f'''@echo off
call "{code}cudaenv.bat"
set GPY=D:\\Komisaruk_Lab\\IS_TOOLS\\GaussianHaircut\\venv\\Scripts\\python.exe
set FIX=C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo_v2/t9fix/
REM t9fix copies: the T9 evaluators with the f531 pose SIGN fixed (+4.01 deg) and the shared-registry lock shim (2026-12-24)
%GPY% "%FIX%gh_eval_rx.py" "{d}t9_mc2.npz" MC2 > "{d}t9_gh_eval.log" 2>&1
%GPY% "%FIX%eval_reopen_rx.py" "{d}t9_eval_reopen.json" "{d}t9_mc2.npz:MC2" "{T9}gh/nolash_control.npz:no_lash_control" > "{d}t9_eval_reopen.log" 2>&1
echo T9 EVAL DONE
'''
    open(d + "run_t9_eval.bat", "w").write(bat.replace("/", "\\")); print("wrote", d + "t9_mc2.npz", pts.shape, "rx0 %.2f deg" % np.degrees(rx0))
if __name__ == "__main__": main()
