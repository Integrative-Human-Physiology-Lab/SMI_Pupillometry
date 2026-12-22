"""Validation sheet: every hand-traced lid (GUI_RECORDS/*/lidref_f*.npz, READ ONLY; his curve = the GUI spline (f9093f8) through his
clicks after dropping a click that turns back in x by > 30 px - flagged magenta) on the real frame, with the two-line detector (lid_two_lines.detect): his spline red, BORDER
cyan, LASH yellow (solid measured / dashed estimated). Tile label: px error his - border at the pupil column and mean |.| over
his click span (also vs lash). f123/f125 (BN R Scratch) shown but flagged EXCLUDED (his tracings wrong, 2026-12-22).
usage: validate_two_lines.py out.png"""
import sys, glob, os, json, numpy as np, cv2
from scipy.interpolate import CubicSpline
def gui_curve(P, max_slope=1.5):
    """exactly the GUI's LidCurve (analysis/iris_inspect_qt.py, f9093f8): clicks sorted by x (< 0.5 px apart averaged),
    3 x -> not-a-knot, >= 4 natural cubic spline, 2 -> line; outside the span the end tangent, slope clamped +-1.5"""
    P = P[np.argsort(P[:, 0], kind="stable")]; gx, gy = [], []
    for x, y in P:
        if gx and x - gx[-1][-1] < 0.5: gx[-1].append(x); gy[-1].append(y)
        else: gx.append([x]); gy.append([y])
    X = np.array([np.mean(v) for v in gx]); Y = np.array([np.mean(v) for v in gy])
    if len(X) == 2: f = lambda u: np.interp(u, X, Y); m0 = m1 = (Y[1] - Y[0]) / (X[1] - X[0])
    else:
        cs = CubicSpline(X, Y, bc_type="not-a-knot" if len(X) == 3 else "natural"); f = cs; d = cs.derivative(); m0, m1 = float(d(X[0])), float(d(X[-1]))
    m0, m1 = np.clip(m0, -max_slope, max_slope), np.clip(m1, -max_slope, max_slope)
    return lambda u: np.where(u < X[0], Y[0] + m0 * (u - X[0]), np.where(u > X[-1], Y[-1] + m1 * (u - X[-1]), f(np.clip(u, X[0], X[-1]))))
def stray(P):
    """index of a click whose removal moves the curve by > 40 px over the span (e.g. a click turning back down-left), or None"""
    if len(P) < 5: return None
    xr = np.linspace(P[:, 0].min(), P[:, 0].max(), 80); full = gui_curve(P)(xr); best = (0, None)
    for k in range(len(P)):
        Q = np.delete(P, k, 0); dmax = float(np.max(np.abs(gui_curve(Q)(xr) - full)))
        if dmax > best[0]: best = (dmax, k)
    return best[1] if best[0] > 40 else None
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lid_two_lines as LT
GUI = "D:/Komisaruk_Lab/Iris Study/GUI_RECORDS"; TC = "D:/Komisaruk_Lab/Iris Study/TASK_CLIPS"; out = sys.argv[1]
EXCL = {("05_R_Scratch", 123), ("05_R_Scratch", 124), ("05_R_Scratch", 125), ("05_R_Scratch", 0)}   # one wrong tracing (f0/f124/f125 identical clicks)
def dashed(img, pts, col, t):
    for k in range(0, len(pts) - 1, 2): cv2.line(img, tuple(pts[k]), tuple(pts[k + 1]), col, t, cv2.LINE_AA)
tiles = []; rows = []; seen = {}
for rec in sorted(glob.glob(GUI + "/*")):
    refs = sorted(glob.glob(rec + "/lidref_f*.npz"))
    if not refs: continue
    name = os.path.basename(rec); clip = f"{TC}/{name.split('_LEFT')[0]}/{name}.mp4"; want = {}
    for f in refs:
        z = np.load(f, allow_pickle=False)
        if "source" in z.files and str(z["source"]) != "hand": continue   # review-queue prefills are not hand tracings
        P = np.array(z["pts"], float); want[int(z["frame"])] = P   # CLICK ORDER kept (the back-turning rule needs it)
    if not want: continue
    cap = cv2.VideoCapture(clip); i = 0; mx = max(want)
    while i <= mx:
        ok, fr = cap.read()
        if not ok: break
        if i in want:
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY); P = want[i]; task = "_".join(name.split("_")[-3:]); tag = name.split("_")[0] + " " + "_".join(name.split("_")[-2:])
            excl = any(task.endswith(t) and i == f_ for t, f_ in EXCL) or len(P) < 2
            D = LT.two_lines(g); cx = D["pupil"][0] if D["pupil"] is not None else g.shape[1] / 2
            if D["border"] is None: D.update(border=lambda x: np.full_like(np.asarray(x, float), np.nan), lash=lambda x: np.full_like(np.asarray(x, float), np.nan), xs=np.array([0, 1]))
            D["border_meas"], D["lash_meas"] = D["measured"]["border"], D["measured"]["lash"]
            key = tuple(np.round((P - P.mean(0)).ravel(), 0)); copy_of = seen.get((name, key)); seen.setdefault((name, key), i)
            spGUI = gui_curve(P); Pc, drp = LT.clean_clicks(P); ks = drp[0] if drp else None; sp = LT.gui_curve(Pc)   # Task-1 rule: back-turning clicks dropped
            Pc = Pc[np.argsort(Pc[:, 0])]; xr = np.linspace(Pc[0, 0], Pc[-1, 0], 60); hs = sp(xr); bd = D["border"](xr); la = D["lash"](xr)
            atp = float(sp(cx) - D["border"](cx)) if Pc[0, 0] <= cx <= Pc[-1, 0] else np.nan
            e_b = float(np.mean(np.abs(hs - bd))); e_l = float(np.mean(np.abs(hs - la)))
            im = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR); xs = np.arange(0, g.shape[1], 8)
            for key, col, meas in (("lash", (0, 230, 255), D["lash_meas"]), ("border", (255, 255, 0), D["border_meas"])):
                yv = D[key](xs)
                if not np.all(np.isfinite(yv)): continue
                pts = np.c_[xs, yv].astype(np.int32); pts = pts[(pts[:, 0] > D["xs"][0]) & (pts[:, 0] < D["xs"][-1])]
                (cv2.polylines(im, [pts], False, col, 3, cv2.LINE_AA) if meas else dashed(im, pts, col, 3))
            xg = np.linspace(Pc[:, 0].min(), Pc[:, 0].max(), 120); cv2.polylines(im, [np.c_[xg, sp(xg)].astype(np.int32)], False, (0, 0, 255), 3, cv2.LINE_AA)   # Task-1 rule: back-turning click dropped
            for k, p in enumerate(P): cv2.circle(im, (int(p[0]), int(p[1])), 9 if k == ks else 7, (255, 0, 255) if k == ks else (0, 0, 255), -1)
            cyi = int(D["pupil"][1]); crop = im[max(cyi - 560, 0):cyi + 240, max(int(cx) - 640, 0):int(cx) + 640]
            t = cv2.resize(crop, (480, 300)); t = cv2.copyMakeBorder(t, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(0, 0, 255) if excl else (90, 90, 90))
            band = np.zeros((44, t.shape[1], 3), np.uint8)
            cv2.putText(band, f"{tag} f{i}" + ("  EXCLUDED (tracing wrong)" if excl else "") + (f"  COPY of f{copy_of}" if copy_of is not None else "") + ("  CLOSED" if D["conf"] == "CLOSED" else "") + ("  BACK-TURNING CLICK dropped (magenta)" if ks is not None else ""), (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(band, f"his-border @pupil {atp:+.0f}px  mean|his-border| {e_b:.0f}  mean|his-lash| {e_l:.0f}", (5, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(np.vstack([band, t])); rows.append(dict(rec=tag, frame=i, excluded=excl, his_minus_border_at_pupil=atp, mean_abs_his_border=e_b, mean_abs_his_lash=e_l, border_measured=D["border_meas"], lash_measured=D["lash_meas"], stray_click=None if ks is None else [float(v) for v in P[ks]], copy_of=copy_of, conf=D["conf"], clicks=[[float(a), float(b)] for a, b in P]))
            print(rows[-1], flush=True)
        i += 1
while len(tiles) % 5: tiles.append(np.zeros_like(tiles[0]))
img = np.vstack([np.hstack(tiles[k:k + 5]) for k in range(0, len(tiles), 5)])
leg = np.zeros((34, img.shape[1], 3), np.uint8); x = 8
for col, txt in (((0, 0, 255), "Valentin's spline through his clicks (dots)"), ((255, 255, 0), "detector LID BORDER (posterior, on the globe)"), ((0, 230, 255), "detector LASH LINE (anterior)"), ((200, 200, 200), "solid = measured, dashed = estimated (66 px)")):
    cv2.rectangle(leg, (x, 9), (x + 16, 25), col, -1); cv2.putText(leg, txt, (x + 22, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA); x += 40 + 9 * len(txt)
cv2.imwrite(out, np.vstack([leg, img])); json.dump(rows, open(out.replace(".png", ".json"), "w"), indent=1)

# summary: trusted + independent (not excluded, not a GUI-tracking copy, not CLOSED)
T = [r for r in rows if not r["excluded"] and r["copy_of"] is None and r["conf"] != "CLOSED"]
print("trusted independent frames:", len(T), [f"{r['rec']} f{r['frame']}" for r in T])
v = np.array([r["mean_abs_his_border"] for r in T]); print("mean |his - border| over them: %.1f px (median %.1f)" % (np.nanmean(v), np.nanmedian(v)))
for r in rows:
    if r["frame"] == 664: print("f664: his-border @pupil %+.1f px, mean %.1f px" % (r["his_minus_border_at_pupil"], r["mean_abs_his_border"]))
