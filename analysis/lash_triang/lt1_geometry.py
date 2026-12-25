"""STEP 1: geometry check of the lid pose model before any lash work (CPU).
For frames at different lid openings the f531 lid MARGIN (fullrec's checked f531 border lifted onto the globe, smoothed) is moved
by the frame's lid pose and projected, for TWO pose sources:
  v1  = montecarlo v1 views (mc_pose: fitted by correlating the f531 detector strands; rigid + slide + bend);
  new = lt_pose (fitted to the visible margin edge; rotations about the globe centre + bend, no slide).
Check = matched filter along the projected curve (lt_pose.segment_offsets): 8 segments, per segment the shift d (-25..25 px along
the normal) that maximises the mean margin-edge strength; only CLEAR segments (peak contrast >= 5 grey) count. Target |d| <= 3 px.
For the new poses the outer 15 % of the margin at each end are not used by the fit (held out); segments there are marked 'HO'.
Outputs: step1/geometry.json, REVIEW/S1_geometry_<g>.png (x1 strip + x4 zooms: raw only and raw + lines)."""
import sys, os, json, numpy as np, cv2
import lt_common as C, lt_pose as P
P.BEND_SD = 8.0
OUTD = C.OUT + "step1/"; os.makedirs(OUTD, exist_ok=True)
FR = {48686: "f531", 59261: "R47_t18", 39830: "R30_t18", 48956: "LS784_t18", 31600: "C2_g31600", 31100: "C2_g31100", 31130: "C2_g31130"}
Pm, Pr = P.margin_model(); res = {}
def stats(s, ho=None):
    cl = [x for x in s if x["contrast"] >= 5]; d = [abs(x["offset_px"]) for x in cl]
    return dict(n_clear=len(cl), n_seg=len(s), median_abs_px=round(float(np.median(d)), 2) if d else None, within3=int(sum(v <= 3 for v in d)),
                segments=[dict(x_mid=round(x["x_mid"]), offset_px=x["offset_px"], contrast=x["contrast"]) for x in s])
for g, v1n in FR.items():
    im = C.frame(g); E = P.edge_map(im); d = P.load(g) or P.fit(g); vn = P.view(d); v1 = C.load_view(v1n)
    qn, _ = C.project(Pm, vn); qrn, _ = C.project(Pr, vn); q1, _ = C.project(Pm, v1)
    sn = P.segment_offsets(E, qn); s1 = P.segment_offsets(E, q1)
    i0, i1 = d["fit_index_range"]
    for x in sn: x["held_out"] = bool(x["i1"] < i0 or x["i0"] > i1)
    r = dict(v1_pose=dict(src=v1["pose_src"], a_r=round(float(v1["rig"][0]), 2), **stats(s1)),
             new_pose=dict(a_r=round(d["a_r"], 2), roll=round(d["roll"], 2), yaw=round(d["yaw"], 2), c1=round(d["c1"], 2), c2=round(d["c2"], 2), eyeT_src=d["eyeT_src"], **stats(sn)),
             new_heldout_segments=[dict(x_mid=round(x["x_mid"]), offset_px=x["offset_px"], contrast=x["contrast"]) for x in sn if x["held_out"]])
    res[g] = r; print(g, "v1", r["v1_pose"]["median_abs_px"], r["v1_pose"]["within3"], "/", r["v1_pose"]["n_clear"], "| new", r["new_pose"]["median_abs_px"], r["new_pose"]["within3"], "/", r["new_pose"]["n_clear"])
    # figure
    y0 = int(max(0, min(qn[:, 1].min(), q1[:, 1].min()) - 150)); y1 = int(min(C.H, max(qn[:, 1].max(), q1[:, 1].max()) + 60))
    st = cv2.cvtColor(C.to_u8(im[y0:y1]), cv2.COLOR_GRAY2BGR)
    def poly(img, q, col, z=1, ox=0, oy=0, th=1):
        p = np.round((q - [ox, oy]) * z + (z - 1) / 2).astype(np.int32); cv2.polylines(img, [p], False, col, th, cv2.LINE_AA)
    poly(st, q1, (0, 140, 255), oy=y0); poly(st, qn, (0, 0, 255), oy=y0, th=2); poly(st, qrn, (0, 200, 0), oy=y0)
    for x in sn:
        k = (x["i0"] + x["i1"]) // 2; c = tuple(np.round(qn[k] - [0, y0]).astype(int))
        cv2.putText(st, f"{x['offset_px']:+.0f}{'' if x['contrast'] >= 5 else '?'}{' HO' if x['held_out'] else ''}", (c[0] - 20, c[1] + 28), 0, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
    zs = []
    for frac in (0.25, 0.5, 0.75):
        k = int(i0 + frac * (i1 - i0)); xc, yc = qn[k]; zx0 = int(np.clip(xc - 45, 0, C.W - 90)); zy0 = int(np.clip(yc - 35, 0, C.H - 70))
        a = cv2.resize(cv2.cvtColor(C.to_u8(im[zy0:zy0 + 70, zx0:zx0 + 90]), cv2.COLOR_GRAY2BGR), (360, 280), interpolation=cv2.INTER_NEAREST); b = a.copy()
        poly(b, qn, (0, 0, 255), 4, zx0, zy0); poly(b, q1, (0, 140, 255), 4, zx0, zy0); poly(b, qrn, (0, 200, 0), 4, zx0, zy0)
        zs.append(np.vstack([a, b]))
    zs = np.hstack(zs); wd = max(st.shape[1], zs.shape[1])
    pad = lambda a: np.hstack([a, np.zeros((a.shape[0], wd - a.shape[1], 3), np.uint8)]) if a.shape[1] < wd else a
    hd = C.header(wd, [f"STEP 1 geometry, raw frame g{g} ({v1n}). RED = lid margin with the NEW margin-fitted pose (a_r {d['a_r']:+.1f} deg); ORANGE = with the v1 pose ({v1['rig'][0]:+.1f} deg, strand-fitted); GREEN = root curve (new pose).",
                      "cyan numbers = matched-filter offset of the visible margin edge from RED per segment (px; '?' = no clear edge there; HO = held out from the fit).",
                      f"clear segments within 3 px: NEW {r['new_pose']['within3']}/{r['new_pose']['n_clear']} (median |d| {r['new_pose']['median_abs_px']} px), v1 {r['v1_pose']['within3']}/{r['v1_pose']['n_clear']} (median {r['v1_pose']['median_abs_px']} px). Zooms x4: top raw, bottom with lines."])
    cv2.imwrite(C.REV + f"S1_geometry_g{g}.png", np.vstack([hd, pad(st), pad(zs)]))
json.dump(dict(frames={str(k): v for k, v in res.items()}, method=__doc__), open(OUTD + "geometry.json", "w"), indent=1)
C.log_inputs(OUTD + "inputs_md5.json")
