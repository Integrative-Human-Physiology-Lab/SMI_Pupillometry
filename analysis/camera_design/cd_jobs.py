"""camera_design/cd_jobs.py -- the synthetic job list (configs only) for cd_modal.py.  python cd_jobs.py pilot|main out.json"""
import sys, json
from cd_tasks import make_cfg

# ---- the candidate configurations (ranked in RESULTS.md). All views through a 45 deg hot mirror (virtual camera on the eye axis
# unless el != 0). f chosen so the working distance stays ~55-70 mm.
CAND = {
    "A_ref": make_cfg("A_ref", sensor="CCTV", f=12.0, N=2.8, pxmm=50, t_exp=12e-3, fps=30, bits=8, codec="crf26", leds="rim2"),
    "B_IMX273_100": make_cfg("B_IMX273_100", sensor="IMX273", f=16.0, N=4.0, pxmm=100, t_exp=2e-3, fps=120, bits=10, leds="wide2"),
    "C_IMX547_100": make_cfg("C_IMX547_100", sensor="IMX547", f=16.0, N=5.6, pxmm=100, t_exp=2e-3, fps=120, bits=10, leds="wide2", focus_dz=2.0, aim_y=3.0),
    "D_stereo_IMX547": make_cfg("D_stereo_IMX547", sensor="IMX547", f=16.0, N=5.6, pxmm=100, t_exp=2e-3, fps=120, bits=10, leds="wide2", focus_dz=2.0, stereo_deg=20.0, aim_y=3.0),
    "E_IMX287_hs": make_cfg("E_IMX287_hs", sensor="IMX287", f=6.0, N=2.8, pxmm=50, t_exp=1e-3, fps=250, bits=10, leds="wide2"),
    "F_OV9281_budget": make_cfg("F_OV9281_budget", sensor="OV9281", f=12.0, N=4.0, pxmm=60, t_exp=4e-3, fps=120, bits=8, codec="crf18", leds="wide2"),
}

def var(base, name, **kw):
    c = dict(base); c.update(kw); c["name"] = name; return c

def jobs_main():
    J = []
    # ---------------- TASK 1: lash tangle; candidates x density, + one-at-a-time sweeps around C
    for k, c in CAND.items():
        for dens in (1.0, 2.0):
            J.append(dict(id=f"t1__{k}__d{dens}", task="t1", cfg=c, kw=dict(density=dens)))
    C = CAND["C_IMX547_100"]
    for dens in (0.5, 1.5, 3.0): J.append(dict(id=f"t1__C__dens{dens}", task="t1", cfg=C, kw=dict(density=dens)))
    for te in (0.5e-3, 1e-3, 4e-3, 8e-3, 12e-3):
        J.append(dict(id=f"t1__C__exp{te*1e3:g}ms", task="t1", cfg=var(C, f"C_exp{te*1e3:g}", t_exp=te, fps=60), kw=dict(density=1.5)))
    J.append(dict(id="t1__C__exp2ms_fps60", task="t1", cfg=var(C, "C_exp2_fps60", fps=60), kw=dict(density=1.5)))
    for fps in (30, 60, 250):
        J.append(dict(id=f"t1__C__fps{fps}", task="t1", cfg=var(C, f"C_fps{fps}", fps=fps, t_exp=min(2e-3, 0.9 / fps)), kw=dict(density=1.5)))
    for px in (50, 75, 150):
        J.append(dict(id=f"t1__C__px{px}", task="t1", cfg=var(C, f"C_px{px}", pxmm=px), kw=dict(density=1.5)))
    for N in (2.8, 4.0, 8.0, 11.0):
        J.append(dict(id=f"t1__C__N{N}", task="t1", cfg=var(C, f"C_N{N}", N=N), kw=dict(density=1.5)))
    for fz in (0.0, 4.0, 6.0):
        J.append(dict(id=f"t1__C__fz{fz}", task="t1", cfg=var(C, f"C_fz{fz}", focus_dz=fz), kw=dict(density=1.5)))
    for cod in ("crf18", "crf28"):
        J.append(dict(id=f"t1__C__{cod}", task="t1", cfg=var(C, f"C_{cod}", codec=cod), kw=dict(density=1.5)))
    J.append(dict(id="t1__C__el20", task="t1", cfg=var(C, "C_el20", el=-20.0), kw=dict(density=1.5)))
    # ---------------- TASK 2: gaze vs shape; candidates x slip, + sweeps
    for k, c in CAND.items():
        for slip in (0.0, 0.1):
            J.append(dict(id=f"t2__{k}__slip{slip}", task="t2", cfg=c, kw=dict(slip_mm=slip)))
    B = CAND["B_IMX273_100"]
    for led in ("rim2", "near2", "coax", "wide4"):
        J.append(dict(id=f"t2__B__led_{led}", task="t2", cfg=var(B, f"B_{led}", leds=led), kw=dict(slip_mm=0.0)))
    for r0 in (1.5, 3.0):
        for led in ("rim2", "wide2"):
            J.append(dict(id=f"t2__B__r{r0}_{led}", task="t2", cfg=var(B, f"B_r{r0}_{led}", pupil_r0=r0, leds=led), kw=dict(slip_mm=0.0)))
    for el in (-10.0, -20.0):
        for slip in (0.0, 0.1):
            J.append(dict(id=f"t2__B__el{el:g}__slip{slip}", task="t2", cfg=var(B, f"B_el{el:g}", el=el), kw=dict(slip_mm=slip)))
    for te in (0.5e-3, 8e-3):
        J.append(dict(id=f"t2__B__exp{te*1e3:g}ms", task="t2", cfg=var(B, f"B_exp{te*1e3:g}", t_exp=te, fps=60), kw=dict(slip_mm=0.0)))
    for px in (50, 150):
        J.append(dict(id=f"t2__B__px{px}", task="t2", cfg=var(B, f"B_px{px}", pxmm=px), kw=dict(slip_mm=0.0)))
    for cod in ("crf18", "crf28"):
        J.append(dict(id=f"t2__B__{cod}", task="t2", cfg=var(B, f"B_{cod}", codec=cod), kw=dict(slip_mm=0.0)))
    J.append(dict(id="t2__B__stereo20__slip0.1", task="t2", cfg=var(B, "B_stereo20", stereo_deg=20.0), kw=dict(slip_mm=0.1)))
    J.append(dict(id="t2__B__breathslip", task="t2", cfg=B, kw=dict(slip_mm=0.0, breath_slip_mm=0.02)))
    J.append(dict(id="t2__D__breathslip", task="t2", cfg=CAND["D_stereo_IMX547"], kw=dict(slip_mm=0.0, breath_slip_mm=0.02)))
    for j in J:
        if j["task"] == "t2": j["kw"].setdefault("n_cal", 100); j["kw"].setdefault("n_test", 120)
    J.sort(key=lambda j: (j["task"] != "t2", j["id"]))        # long jobs first
    return J

def jobs_local():
    """REDUCED set for the local CPU run (the Modal workspace ran out of credit): the most informative runs only."""
    J = []; B = CAND["B_IMX273_100"]; C = CAND["C_IMX547_100"]
    t2kw = dict(n_cal=40, n_test=72, ss=1, margin_mm=0.5)
    def t2(i, cfg, **kw): J.append(dict(id="t2__" + i, task="t2", cfg=cfg, kw=dict(t2kw, **kw)))
    def t1(i, cfg, **kw): J.append(dict(id="t1__" + i, task="t1", cfg=cfg, kw=kw))
    t2("A_ref__slip0.0", CAND["A_ref"], slip_mm=0.0)
    t2("B_IMX273_100__slip0.0", B, slip_mm=0.0); t2("B_IMX273_100__slip0.1", B, slip_mm=0.1)
    t2("B__el-20__slip0.0", var(B, "B_el-20", el=-20.0), slip_mm=0.0); t2("B__el-20__slip0.1", var(B, "B_el-20", el=-20.0), slip_mm=0.1)
    t2("B__stereo20__slip0.1", var(B, "B_stereo20", stereo_deg=20.0), slip_mm=0.1)
    t2("B__led_rim2", var(B, "B_rim2", leds="rim2")); t2("B__led_coax", var(B, "B_coax", leds="coax"))
    t2("B__exp8ms", var(B, "B_exp8", t_exp=8e-3, fps=60)); t2("B__px50", var(B, "B_px50", pxmm=50, f=12.0)); t2("B__crf28", var(B, "B_crf28", codec="crf28"))
    t2("C_IMX547_100__slip0.0", C); t2("E_IMX287_hs__slip0.0", CAND["E_IMX287_hs"])
    for k in ("A_ref", "B_IMX273_100", "E_IMX287_hs", "F_OV9281_budget"): t1(f"{k}__d1.0", CAND[k], density=1.0)
    t1("C_IMX547_100__d1.0", C, density=1.0); t1("C_IMX547_100__d2.0", C, density=2.0); t1("D_stereo_IMX547__d2.0", CAND["D_stereo_IMX547"], density=2.0)
    for d in (0.5, 3.0): t1(f"C__dens{d}", C, density=d)
    for te in (0.5e-3, 4e-3, 12e-3): t1(f"C__exp{te*1e3:g}ms", var(C, f"C_exp{te*1e3:g}", t_exp=te, fps=60), density=1.5)
    t1("C__exp2ms_fps60", var(C, "C_exp2_fps60", fps=60), density=1.5)
    for fps in (30, 250): t1(f"C__fps{fps}", var(C, f"C_fps{fps}", fps=fps, t_exp=min(2e-3, 0.9 / fps)), density=1.5)
    t1("C__fps120", C, density=1.5)
    for px in (50, 150): t1(f"C__px{px}", var(C, f"C_px{px}", pxmm=px), density=1.5)
    for N in (2.8, 11.0): t1(f"C__N{N}", var(C, f"C_N{N}", N=N), density=1.5)
    for fz in (0.0, 6.0): t1(f"C__fz{fz}", var(C, f"C_fz{fz}", focus_dz=fz), density=1.5)
    t1("C__crf28", var(C, "C_crf28", codec="crf28"), density=1.5); t1("C__el20", var(C, "C_el20", el=-20.0), density=1.5)
    J.sort(key=lambda j: (j["task"] != "t2", j["id"]))
    return J

if __name__ == "__main__":
    which, out = sys.argv[1], sys.argv[2]
    if which == "pilot":
        J = [dict(id="pilot_t1_C", task="t1", cfg=CAND["C_IMX547_100"], kw=dict(density=1.0, max_frames=8)),
             dict(id="pilot_t2_B", task="t2", cfg=CAND["B_IMX273_100"], kw=dict(n_cal=30, n_test=30))]
    elif which == "local": J = jobs_local()
    else: J = jobs_main()
    json.dump(J, open(out, "w"), indent=1); print(len(J), "jobs ->", out)
