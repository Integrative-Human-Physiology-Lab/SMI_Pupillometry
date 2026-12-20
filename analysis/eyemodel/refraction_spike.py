"""Incoming-refraction spike (Iris Study, Plan 1, Task 6 step 5).

Renders the lid shadow band on the iris with
  (a) HDRP ray-traced shadows + the HDRP eye shader (view ray refracted, iris shaded at the cornea surface),
  (b) the HDRP path tracer + a geometric eye (refracting cornea mesh, IOR 1.376, iris disc): light refracted too,
  (b0) as (b) with IOR 1.0 (control: geometry without refraction),
and measures the band at the centre column: lid lower edge, the row where the shadow factor crosses 0.5 (the
band's lower edge), the band width, and the 10-90 % penumbra.
Run from analysis/:  ../.venv/Scripts/python.exe -m eyemodel.refraction_spike
"""
from __future__ import annotations

import json
import time

import numpy as np

from eyemodel import unity_render as ur

OUT = ur.RENDERS / "spike"
# LEDs above-front of the eye (inside the eye cup), 3 mm emitters: a clear band just below the lid margin.
LEDS = [{"name": "LED_high_a", "x": 5.0, "y": 6.0, "z": -20.0, "size": 3.0, "intensity": 300.0},
        {"name": "LED_high_b", "x": 10.0, "y": 6.0, "z": -19.5, "size": 3.0, "intensity": 300.0}]
BASE = {"width": 720, "height": 540, "camDist": 60.0, "camFovDeg": 30.0, "lidY0": 2.0, "lidCurv": 0.015, "lidGap": 0.02,
        "leds": LEDS, "writeSeg": False}
HALF_COLS = 15          # profile = mean over the centre column +- 15 columns
PT_SAMPLES = int(__import__("os").environ.get("SPIKE_PT_SAMPLES", "4096"))


def lid_edge_row(p, info):
    """continuous image row of the lid's lower edge at the centre column: the lower of the projected inner and outer
    margin edges at x = 0 (margin polylines from info.json; the lid rests on the eye)."""
    f = info["camFocalPx"]
    rows = []
    for key in ("lidMarginInner", "lidMarginOuter"):
        P = np.asarray(info[key], float).reshape(-1, 3)
        i = int(np.argmin(np.abs(P[:, 0])))
        x, y, z = P[i]
        rows.append(p["height"] / 2 - f * y / (z + p["camDist"]))
    return max(rows)


def profile(f, p, start):
    c = p["width"] // 2
    prof = np.nanmean(f[:, c - HALF_COLS: c + HALF_COLS + 1], axis=1)
    k = np.ones(3) / 3
    sm = np.convolve(np.nan_to_num(prof, nan=0.0), k, mode="same")
    return prof, sm


def crossing(sm, start, level, stop):
    """first row >= start where the profile rises through `level` (linear interpolation)."""
    for i in range(int(np.ceil(start)), stop - 1):
        if sm[i] < level <= sm[i + 1]:
            return i + (level - sm[i]) / (sm[i + 1] - sm[i])
    return float("nan")


def measure(f, p, info):
    """band at the centre column. The band's lower edge = where the factor rises through half of the lit plateau
    below the band (plateau = median 60-90 px below the lid edge); width = lower edge - lid edge; penumbra =
    10 % to 90 % of the plateau. The absolute 0.5 crossing is reported too."""
    edge = lid_edge_row(p, info)
    prof, sm = profile(f, p, edge)
    stop = int(edge) + 150
    plateau = float(np.nanmedian(sm[int(edge) + 60: int(edge) + 90]))
    r_half = crossing(sm, edge, 0.5 * plateau, stop)
    r50 = crossing(sm, edge, 0.5, stop)
    r10 = crossing(sm, edge, 0.1 * plateau, stop)
    r90 = crossing(sm, edge, 0.9 * plateau, stop)
    mm_per_px = (p["camDist"] - info["irisZ"]) / info["camFocalPx"]
    return {"lidEdgeRow": float(edge), "plateau": plateau, "bandLowerEdgeRow": r_half, "bandWidthPx": r_half - edge,
            "absolute50Row": r50, "penumbra10_90Px": r90 - r10, "mmPerPx": mm_per_px,
            "profile": [None if not np.isfinite(v) else round(float(v), 4) for v in prof[int(edge) - 5: int(edge) + 90]],
            "profileStartRow": int(edge) - 5}


def shadow_factor_pair(withlid, nolid, iris_mask_from=None):
    w = ur._read_exr(withlid)
    n = ur._read_exr(nolid)
    m = n > 0.2 * np.nanpercentile(n[n > 0], 99) if iris_mask_from is None else iris_mask_from
    f = np.full(n.shape, np.nan, np.float32)
    f[m] = w[m] / n[m]
    return f


def run_a():
    p = dict(BASE)
    t0 = time.time()
    r = ur.render(p, "spike_a", out_root=OUT, timeout_s=1800)
    secs = r["info"]["renderSeconds"]
    f = ur.shadow_factor(r["iris_withlid"], r["iris_nolid"])
    return p, r["info"], f, secs, time.time() - t0


def run_b(ior, tag):
    p = {**BASE, "eyeModel": "geometric", "pathTracing": True, "ptSamples": PT_SAMPLES, "illumLook": True,
         "writeIllumination": False, "corneaIOR": ior, "emitterRadiance": 1.0}
    t0 = time.time()
    rw = ur.render({**p, "lidVisible": True}, f"spike_{tag}_withlid", out_root=OUT, timeout_s=3600)
    rn = ur.render({**p, "lidVisible": False}, f"spike_{tag}_nolid", out_root=OUT, timeout_s=3600)
    secs = rw["info"]["renderSeconds"] + rn["info"]["renderSeconds"]
    w = ur._read_exr(rw["dir"] / f"spike_{tag}_withlid_lit.exr")
    n = ur._read_exr(rn["dir"] / f"spike_{tag}_nolid_lit.exr")
    # iris = the bright diffuse disc in the no-lid render (sclera black); smooth the mask threshold over noise
    import scipy.ndimage as ndi
    ns = ndi.uniform_filter(n, 9)
    h, wd = n.shape
    iris_level = np.median(ns[int(0.55 * h): int(0.6 * h), int(0.45 * wd): int(0.55 * wd)])   # lower iris, unshadowed
    m = ns > 0.3 * iris_level                       # the emitters are far brighter: do not scale by the image max
    f = np.full(n.shape, np.nan, np.float32)
    f[m] = w[m] / np.maximum(n[m], 1e-12)
    # noise: average numerator and denominator over the column window instead of per-pixel ratios
    c = p["width"] // 2
    num = w[:, c - HALF_COLS: c + HALF_COLS + 1].sum(axis=1)
    den = n[:, c - HALF_COLS: c + HALF_COLS + 1].sum(axis=1)
    colratio = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
    f[:, c - HALF_COLS: c + HALF_COLS + 1] = colratio[:, None]
    f[~m] = np.nan
    return p, rw["info"], f, secs, time.time() - t0


def main():
    res = {}
    for key, fn in (("a_eye_shader_rt_shadows", run_a),
                    ("b_pathtraced_cornea_ior1376", lambda: run_b(1.376, "b")),
                    ("b0_pathtraced_cornea_ior1000", lambda: run_b(1.0, "b0"))):
        p, info, f, secs, wall = fn()
        m = measure(f, p, info)
        m.update(renderSeconds=round(secs, 1), wallSeconds=round(wall, 1))
        res[key] = m
        print(key, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in m.items() if k != "profile"})
    a, b, b0 = res["a_eye_shader_rt_shadows"], res["b_pathtraced_cornea_ior1376"], res["b0_pathtraced_cornea_ior1000"]
    res["diff_b_minus_a_px"] = b["bandLowerEdgeRow"] - a["bandLowerEdgeRow"]
    res["diff_b_minus_a_mm"] = res["diff_b_minus_a_px"] * a["mmPerPx"]
    res["diff_b_minus_b0_px"] = b["bandLowerEdgeRow"] - b0["bandLowerEdgeRow"]
    res["decision"] = "b (path tracer + geometric cornea)" if abs(res["diff_b_minus_a_px"]) > 3 else "a (ray-traced shadows + eye shader)"
    (OUT / "spike_result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k.startswith("diff") or k == "decision"}, indent=1))


if __name__ == "__main__":
    main()
