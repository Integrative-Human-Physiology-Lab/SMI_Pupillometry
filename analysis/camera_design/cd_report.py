"""camera_design/cd_report.py -- tables + figures for CAMERA_DESIGN/RESULTS.md from the cloud results (synthetic only).
    python cd_report.py <CAMERA_DESIGN dir>"""
import sys, os, json, glob, math, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import cv2

D = sys.argv[1]; C = os.path.join(D, sys.argv[2] if len(sys.argv) > 2 else "local_runs"); FIG = os.path.join(D, "figs"); os.makedirs(FIG, exist_ok=True)
def L(i):
    p = os.path.join(C, i + ".json"); return json.load(open(p))["res"] if os.path.exists(p) else None
def f(x, n=2):
    return "–" if x is None or (isinstance(x, float) and not math.isfinite(x)) else (f"{x:.{n}f}" if isinstance(x, float) else str(x))
out = []

# ------------------------------------------------------------------ task 1 tables
out.append("### Task 1 (lash tangle): candidates\n")
out.append("| config | density | FOV cover | recall (opening) | recall (open) | sigma_loc um | id-safe | max smear px | lash defocus px | sigma_z mono um | depth-resolvable crossings mono | stereo |")
out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
T1 = {}
for p in sorted(glob.glob(os.path.join(C, "t1__*.json"))):
    i = os.path.basename(p)[:-5]; r = json.load(open(p))["res"]; T1[i] = r
for i, r in T1.items():
    if i.count("__") == 2 and "__d" in i and not i.startswith("t1__C__"):
        st = f"{f(r.get('sz_stereo_um'), 0)} um / {f(r.get('resolvable_stereo'))}" if "sz_stereo_um" in r else "–"
        out.append(f"| {r['cfg']['name']} | {r['density']} | {f(r['fov_cover'])} | {f(r['recall_opening'])} | {f(r['recall_open'])} | {f(r['sig_loc_um'], 1)} | {f(r['idsafe'])} | {f(r['max_smear_px'], 1)} | {f(r['defocus_px'], 1)} | {f(r['sz_mono_um'], 0)} | {f(r['resolvable_mono'])} | {st} |")
out.append("\n### Task 1: one-at-a-time sweeps around C (temporal density x1.5 unless the row is the density sweep)\n")
out.append("| run | FOV cover | recall (opening) | recall (open) | sigma_loc um | id-safe | max smear px | lash defocus px | sigma_z mono um | resolvable mono |")
out.append("|---|---|---|---|---|---|---|---|---|---|")
for i, r in T1.items():
    if i.startswith("t1__C__"):
        out.append(f"| {i[7:]} | {f(r['fov_cover'])} | {f(r['recall_opening'])} | {f(r['recall_open'])} | {f(r['sig_loc_um'], 1)} | {f(r['idsafe'])} | {f(r['max_smear_px'], 1)} | {f(r['defocus_px'], 1)} | {f(r['sz_mono_um'], 0)} | {f(r['resolvable_mono'])} |")

# ------------------------------------------------------------------ task 2 tables
T2 = {}
for p in sorted(glob.glob(os.path.join(C, "t2__*.json"))):
    T2[os.path.basename(p)[:-5]] = json.load(open(p))["res"]
out.append("\n### Task 2 (gaze vs shape): per-frame residual sd of the shape estimate after gaze correction (um), recovered change (truth k2 4.0 um, pull 10.0 um)\n")
out.append("| run | method | k2 sd | k2 est | k2 d' | pull sd | pull est | pull d' | valid angles | dropped |")
out.append("|---|---|---|---|---|---|---|---|---|---|")
for i, r in T2.items():
    for m, v in r["methods"].items():
        out.append(f"| {i[4:]} | {m} | {f(v['k2']['sd_um'])} | {f(v['k2']['est_um'])} | {f(v['k2']['dprime'], 1)} | {f(v['pull']['sd_um'])} | {f(v['pull']['est_um'])} | {f(v['pull']['dprime'], 1)} | {f(r['valid_angle_frac'])} | {f(r['drop_frac'])} |")

# ------------------------------------------------------------------ task 3 / 4
P = os.path.join(D, "task3_power.json")
if os.path.exists(P):
    R3 = json.load(open(P)); out.append("\n### Task 3: minimum detectable breathing-locked k2 amplitude (80 % power, alpha 0.05, 10 min, 0.2 Hz)\n")
    out.append("| run | method | fps | white um/frame | MDE um | false-alarm rate at A=0 | null amplitude um |"); out.append("|---|---|---|---|---|---|---|")
    for i, mm in R3.items():
        for m, v in mm.items():
            out.append(f"| {i[4:]} | {m} | {v['fps']} | {f(v['white_um'])} | {f(v['mde_um'], 3)} | {f(v['alpha_at0'])} | {f(v['null_amp_um_median'], 3)} |")
P4 = os.path.join(D, "task4_calib.json")
if os.path.exists(P4):
    R4 = json.load(open(P4)); out.append("\n### Task 4: calibration (Monte Carlo mean +- sd of the recovery error)\n")
    for cam, rr in R4.items():
        for k, v in rr.items():
            out.append(f"- **{cam} / {k}:** " + "; ".join(f"{a} {b[0]:+.4g} +- {b[1]:.3g}" for a, b in v["mean_sd"].items()))
open(os.path.join(D, "tables.md"), "w", encoding="utf-8").write("\n".join(out))

# ------------------------------------------------------------------ figures: task 1 sweeps
BASE = "t1__C__fps120"                                                 # C at density 1.5: the sweep centre
SW = [("temporal density (x population)", {0.5: "t1__C__dens0.5", 1.0: "t1__C_IMX547_100__d1.0", 1.5: BASE, 2.0: "t1__C_IMX547_100__d2.0", 3.0: "t1__C__dens3.0"}),
      ("frame rate (fps), exposure 2 ms", {30: "t1__C__fps30", 60: "t1__C__exp2ms_fps60", 120: BASE, 250: "t1__C__fps250"}),
      ("exposure (ms) at 60 fps", {0.5: "t1__C__exp0.5ms", 2: "t1__C__exp2ms_fps60", 4: "t1__C__exp4ms", 12: "t1__C__exp12ms"}),
      ("px/mm", {50: "t1__C__px50", 100: BASE, 150: "t1__C__px150"}),
      ("f-number", {2.8: "t1__C__N2.8", 5.6: BASE, 11: "t1__C__N11.0"}),
      ("focus shift toward camera (mm)", {0: "t1__C__fz0.0", 2: BASE, 6: "t1__C__fz6.0"})]
fig, ax = plt.subplots(2, 3, figsize=(13, 7.5))
for a, (lab, mp) in zip(ax.ravel(), SW):
    pts = [(x, T1[i]) for x, i in mp.items() if i in T1]
    if not pts: continue
    xv = [p[0] for p in pts]; R = [p[1] for p in pts]
    a.plot(xv, [r["recall_opening"] for r in R], "o-", label="recall (opening)")
    a.plot(xv, [r["recall_open"] for r in R], "s-", label="recall (open)")
    a.plot(xv, [r["idsafe"] for r in R], "^-", label="id-safe tracking")
    a2 = a.twinx(); a2.plot(xv, [r["sig_loc_um"] for r in R], "k--", lw=1, label="sigma_loc (um)"); a2.set_ylabel("sigma_loc um (dashed)")
    a.set_xlabel(lab); a.set_ylim(0, 1.02); a.grid(alpha=0.3)
ax[0, 0].legend(fontsize=8, loc="lower left")
fig.suptitle("Task 1: temporal lash tangle during blink re-opening (config C sweeps, synthetic population eye)"); fig.tight_layout()
fig.savefig(os.path.join(FIG, "task1_sweeps.png"), dpi=110); plt.close(fig)

# ------------------------------------------------------------------ render montage (synthetic renders, for checking by eye)
ims = []
for p in sorted(glob.glob(os.path.join(C, "*__task2_frame0.png")))[:0] + [os.path.join(C, x) for x in (
        "t2__A_ref__slip0.0__task2_frame0.png", "t2__B_IMX273_100__slip0.0__task2_frame0.png", "t2__B__led_coax__task2_frame0.png", "t2__C_IMX547_100__slip0.0__task2_frame0.png",
        "t2__B__led_rim2__task2_frame0.png", "t2__B__el-20__slip0.0__task2_frame0.png", "t2__E_IMX287_hs__slip0.0__task2_frame0.png", "t2__F_OV9281_budget__slip0.0__task2_frame0.png", "t2__B__r3.0_rim2__task2_frame0.png")]:
    if os.path.exists(p):
        im = cv2.imread(p, 0); h_, w_ = im.shape; S_ = max(h_, w_)               # pad to square (keep the aspect; black = outside the sensor)
        im = cv2.copyMakeBorder(im, (S_ - h_) // 2, S_ - h_ - (S_ - h_) // 2, (S_ - w_) // 2, S_ - w_ - (S_ - w_) // 2, cv2.BORDER_CONSTANT, value=0)
        im = cv2.resize(im, (420, 420), interpolation=cv2.INTER_AREA)
        cv2.putText(im, os.path.basename(p).split("__task2")[0][4:], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1); ims.append(im)
if ims:
    while len(ims) % 3: ims.append(np.zeros_like(ims[0]))
    rows = [np.hstack(ims[i:i + 3]) for i in range(0, len(ims), 3)]; cv2.imwrite(os.path.join(FIG, "renders_task2.png"), np.vstack(rows))
ims = []
for i in ("t1__C_IMX547_100__d2.0", "t1__A_ref__d1.0", "t1__E_IMX287_hs__d1.0", "t1__C__exp12ms"):
    for k in ("task1_mid", "task1_open"):
        p = os.path.join(C, f"{i}__{k}.png")
        if os.path.exists(p):
            im = cv2.imread(p, 0); h, w = im.shape; s = 520 / h; im = cv2.resize(im, (max(1, int(w * s)), 520), interpolation=cv2.INTER_AREA)
            im = cv2.copyMakeBorder(im, 0, 0, 0, max(0, 300 - im.shape[1]), cv2.BORDER_CONSTANT, value=0)[:, :300]
            cv2.putText(im, (i[4:] + " " + k[6:])[:34], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, 255, 1); ims.append(im)
if ims: cv2.imwrite(os.path.join(FIG, "renders_task1.png"), np.hstack(ims))
print("\n".join(out))
