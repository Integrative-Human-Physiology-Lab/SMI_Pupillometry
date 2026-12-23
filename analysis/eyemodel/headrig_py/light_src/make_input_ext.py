"""Extended-source job input (2026-12-22, coordinator step 2): the light-source test input (make_input.py) with ONE extra kind of
basis source: HDRP RECTANGLE area lights centred at az -1, el +10 (rig frame), facing the globe centre, area-equivalent to a uniform disc
of angular radius alpha: side = sqrt(pi) * r * tan(alpha). Sizes from extended_derive.py: alpha 18 deg (iris top/bottom vs lid fit)
at 364 and 150 mm, and alpha 30 deg at 364 mm (the glint bound, >= 28 deg). The point source at 364 mm is kept as the reference basis.
Luminance 1 nit (render scale only; least squares fits the weight). Each area image = mean of basisAvg shots (ray-traced noise).
usage: make_input_ext.py gamma out.json [width height] [avg]"""
import sys, json, numpy as np
gam, outp = sys.argv[1], sys.argv[2]; W, H = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (1451, 1080); AVG = int(sys.argv[5]) if len(sys.argv) > 5 else 8
D = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/light_src"; J = json.load(open(f"{D}/input_g{gam}.json"))
def sdir(a, e): a, e = np.radians(a), np.radians(e); return np.array([-np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e)])
U = sdir(-1.0, 10.0); AREAS = [(364.0, 18.0), (150.0, 18.0), (364.0, 30.0)]; A = []
for r, al in AREAS: side = float(np.sqrt(np.pi) * r * np.tan(np.radians(al))); A += [*(r * U).tolist(), side, side]
J.update(outDir=f"{D}/render_ext_g{gam}", basisLights=[float(v) for v in (364.0 * U)], basisCd=[float(345.0 * (364 / 33.0) ** 2)], basisArea=A, basisAreaNits=1.0, basisAvg=AVG, basisAreaFilter=True, width=W, height=H)
json.dump(J, open(outp, "w"), indent=0)
json.dump(dict(areas=[dict(r_mm=r, alpha_deg=al, side_mm=A[5 * i + 3], pos_rig_mm=A[5 * i:5 * i + 3]) for i, (r, al) in enumerate(AREAS)], point=dict(r_mm=364, pos_rig_mm=(364 * U).tolist())), open(outp.replace(".json", "_sources.json"), "w"), indent=1)
print([(r, al, round(A[5 * i + 3])) for i, (r, al) in enumerate(AREAS)])
