"""TWO_EYES: the cross-eye LED hypothesis fitted to the N2 glints of BOTH eyes.
N2 of the LEFT eye = the RIGHT unit's nasal LED; N2 of the RIGHT eye = the LEFT unit's nasal LED. Each nasal LED lies on its own
unit's fitted line of sight (RIG_REFIT shared fit: the main glints fix its direction from the cornea, not its distance r_n).
The two unit frames are parallel and mirrored (anatomical frames), SEP mm apart along x (+ optional vertical / depth offsets dy, dzu
of the right unit). Poses per frame: limbus + both main glints with the rig of the given tag. Train = even 5-min blocks; scored on
odd blocks. Variants:
  sym   : r_nL = r_nR = r, SEP           (2)
  free  : r_nL, r_nR, SEP                (3)
  free5 : r_nL, r_nR, SEP, dy, dzu       (5)
Also the profile of the cost over SEP (sym variant) and the per-subject IOD = SEP + T_L,x + T_R,x (eye seats in each unit).
Usage: python te_fit.py <tag>   -> parts/fit_<tag>.json"""
import sys, json, pickle, numpy as np
from scipy.optimize import least_squares
import te_core as C
rig = C.rig; TAG = sys.argv[1] if len(sys.argv) > 1 else "shared"
EXCL = {"CL_060122b_R": "RIG_REFIT fit failure (35 px held-out; m at its bound)"}
R = pickle.load(open(C.OUT + "parts/rays_%s.pkl" % TAG, "rb"))
def rigLn(side):
    rid = [k for k in R if k.endswith("_" + side)][0]; return R[rid]["Ln"]
CC = np.array([0, 0, rig.COR_Z])
def on_line(Ln, r):
    u = (Ln - CC) / np.linalg.norm(Ln - CC); t = np.roots([1, 2 * (u @ CC), CC @ CC - r * r]).real.max(); return CC + t * u
O_ROT = CC.copy()   # rotation centre of the inter-frame rotation: the cornea centre at gaze 0
def rot_yp(yaw, pitch):
    a, b = np.radians(yaw), np.radians(pitch)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]); Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]); return Rx @ Ry
def wahba(A, B):
    """rotation R minimising sum |R a - b|^2 over unit vectors (rows)"""
    U, _, Vt = np.linalg.svd(B.T @ A); D = np.diag([1, 1, np.linalg.det(U @ Vt)]); return U @ D @ Vt
def rrel_from_leds():
    """symmetric hardware: the right unit's fitted LEDs = R_rel x (the left unit's LEDs), directions from the cornea centre"""
    SL = json.load(open(C.RR + "parts/L_shared.json")); SR = json.load(open(C.RR + "parts/R_shared.json"))
    A = np.array([np.array(SL[k]) - O_ROT for k in ("LED_temporal", "LED_nasal")]); B = np.array([np.array(SR[k]) - O_ROT for k in ("LED_temporal", "LED_nasal")])
    A /= np.linalg.norm(A, axis=1, keepdims=True); B /= np.linalg.norm(B, axis=1, keepdims=True); Rr = wahba(A, B)
    yaw = np.degrees(np.arctan2(Rr[0, 2], Rr[2, 2])); return Rr, dict(R=Rr.tolist(), yaw_deg=float(yaw), angle_deg=float(np.degrees(np.arccos((np.trace(Rr) - 1) / 2))),
                                                                       residual_deg=[float(np.degrees(np.arccos(np.clip((Rr @ a) @ b, -1, 1)))) for a, b in zip(A, B)])
RREL, RREL_INFO = rrel_from_leds()
def mir(p, sep): return np.array([-sep - p[0], p[1], p[2]])
def L2R(p, sep, Rr): return Rr @ (mir(p, sep) - O_ROT) + O_ROT          # left (= shell) frame point -> right unit frame
def R2L(p, sep, Rr): return mir(Rr.T @ (np.asarray(p) - O_ROT) + O_ROT, sep)
def sources(x, var):
    """sym / free / free5: PARALLEL mirrored frames (R_rel = I). rotLED: symmetric hardware, R_rel from the LED fits, r_nL = r_nR.
    rotLED2: R_rel from the LEDs, r_nL, r_nR free. rotfit: R_rel = yaw / pitch FREE (fitted to N2 only), r_nL = r_nR."""
    dy = dzu = 0.0; Rr = np.eye(3)
    if var == "sym": rL = rR = x[0]; sep = x[1]
    elif var == "free": rL, rR, sep = x
    elif var == "free5": rL, rR, sep, dy, dzu = x
    elif var == "rotLED": rL = rR = x[0]; sep = x[1]; Rr = RREL
    elif var == "rotLED2": rL, rR, sep = x; Rr = RREL
    elif var == "rotfit": rL = rR = x[0]; sep = x[1]; Rr = rot_yp(x[2], x[3])
    LnL, LnR = on_line(rigLn("L"), rL), on_line(rigLn("R"), rR); off = np.array([0, dy, dzu])
    return {"L": R2L(LnR, sep, Rr) - off, "R": L2R(LnL, sep, Rr) + off}
def resid(src, part):
    out = []
    for rid, d in R.items():
        if rid in EXCL: continue
        side = rid[-1]; blk = (d["t"] // 300).astype(int); ok = np.isfinite(d["n2"][:, 0]) & ((blk % 2 == 0) if part == "train" else (blk % 2 == 1))
        if ok.sum() < 20 or np.isfinite(d["n2"][:, 0]).mean() < 0.3: continue   # < 30 % = stray picks (LU, WT, DB: 5-57 frames), not N2
        px, _, _ = C.glint_px(dict(P=d["P"], dz=d["dz"], pose=d["pose"]), src[side], ok); e = px - d["n2"][ok, :2]; out.append((rid, e, 1 / np.sqrt(ok.sum())))
    return out
def vec(x, var): return np.concatenate([w * C.M.soft(e.ravel() / 1.5) for _, e, w in resid(sources(x, var), "train")])
def score(x, var):
    o = {}
    for part in ("train", "held"):
        for rid, e, w in resid(sources(x, var), part):
            o.setdefault(rid, {})[part] = dict(median_px=round(float(np.median(np.linalg.norm(e, axis=1))), 2), mean_dxdy=np.round(np.median(e, 0), 2).tolist(), n=int(len(e)))
    return o
res = dict(tag=TAG, excluded=EXCL, R_rel_from_LEDs=RREL_INFO); print("R_rel from LEDs", RREL_INFO, flush=True)
VARS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["sym", "free", "free5", "rotLED", "rotLED2", "rotfit"]
X0 = dict(sym=[35.0, 63.0], free=[35.0, 35.0, 63.0], free5=[35.0, 35.0, 63.0, 0.0, 0.0], rotLED=[35.0, 63.0], rotLED2=[35.0, 35.0, 63.0], rotfit=[35.0, 63.0, 0.0, 0.0])
LO = dict(sym=[12, 40], free=[12, 12, 40], free5=[12, 12, 40, -15, -15], rotLED=[12, 40], rotLED2=[12, 12, 40], rotfit=[12, 40, -20, -20]); HI = dict(sym=[300, 90], free=[300, 300, 90], free5=[300, 300, 90, 15, 15], rotLED=[300, 90], rotLED2=[300, 300, 90], rotfit=[300, 90, 20, 20])
for var in VARS:
    best = None
    for s0 in (55.0, 63.0, 70.0):
        x0 = list(X0[var]); x0[1 if var in ("sym", "rotLED", "rotfit") else 2] = s0
        o = least_squares(lambda x: vec(x, var), x0, bounds=(LO[var], HI[var]), diff_step=1e-3, max_nfev=200)
        if best is None or o.cost < best.cost: best = o
    J = best.jac; cov = np.linalg.pinv(J.T @ J) * (2 * best.cost / max(1, len(best.fun) - len(best.x)))
    src = sources(best.x, var)
    res[var] = dict(x=best.x.tolist(), sd=np.sqrt(np.maximum(np.diag(cov), 0)).tolist(), cost=float(best.cost), sources={k: v.tolist() for k, v in src.items()}, scores=score(best.x, var))
    print(var, np.round(best.x, 2), "sd", np.round(res[var]["sd"], 2), "cost %.3f" % best.cost, {k: v.get("held", {}).get("median_px") for k, v in res[var]["scores"].items()}, flush=True)
# profiles (PV = rotLED: symmetric hardware): best r at each SEP, best SEP at each r
PV = "rotLED"
prof = []
for sep in np.arange(50, 80.1, 2.5):
    o = least_squares(lambda x: vec([x[0], sep], PV), [35.0], bounds=([12], [300]), diff_step=1e-3, max_nfev=80)
    prof.append(dict(SEP=float(sep), r=float(o.x[0]), cost=float(o.cost))); print("SEP", sep, "r %.1f cost %.3f" % (o.x[0], o.cost), flush=True)
res["profile_SEP_" + PV] = prof
# profile over r (sym): best SEP at each r
prof = []
for r in (15, 20, 25, 30, 35, 40, 50, 65, 90, 150):
    o = least_squares(lambda x: vec([r, x[0]], PV), [63.0], bounds=([40], [90]), diff_step=1e-3, max_nfev=80)
    prof.append(dict(r=float(r), SEP=float(o.x[0]), cost=float(o.cost))); print("r", r, "SEP %.1f cost %.3f" % (o.x[0], o.cost), flush=True)
res["profile_r_" + PV] = prof
# eye seats and IOD for the subjects with both eyes
seat = {rid: np.r_[np.median(d["P"][:, 2:4], 0), np.median(d["dz"])].tolist() for rid, d in R.items()}
iod = {}
for subj, pr in C.PAIRS.items():
    if pr is None or pr[0] not in R or pr[1] not in R: continue
    sep = res[PV]["x"][1] if PV in res else 63.0; iod[subj] = round(sep + seat[pr[0]][0] + seat[pr[1]][0], 2)
res["seats_Tx_Ty_dz"] = seat; res["IOD_mm"] = iod; print("IOD", iod)
json.dump(res, open(C.OUT + "parts/fit_%s.json" % TAG, "w"), indent=1, default=float)
