"""
eye3d_pass.py -- per-recording 3D EYE MODEL (pye3d), run once per video, cached in _cache/eye3d_*.npz.

Runs in its OWN environment (.venv_pye3d; pye3d's compiled code needs numpy<2; see requirements_eye3d.txt):
    .venv_pye3d\\Scripts\\python analysis\\eye3d_pass.py <video> <out.npz> [progress.json] [focal_px]

Why: when the eye rotates (yaw/pitch) the pupil is seen at an angle, so its image is foreshortened into an
ellipse and its centre and apparent diameter shift, independent of any real change. pye3d (Pupil Labs;
Swirski-style two-sphere model with corneal refraction correction, Dierkes et al. 2019) fits the eyeball
from the 2D pupil ellipses over time and gives, per frame, the pupil as a 3D circle (centre, normal) and
gaze angles. Roll (torsion about the line of sight) is NOT observable from the pupil outline.

Focal length: unknown for these recordings (no camera calibration). 4000 px (full-res) is the working value:
on BN the model is confident for 1500-5000 px and gaze CHANGES agree across them; absolute mm do not.
Future studies record a checkerboard calibration.

Output (per frame): conf2d, model_conf, theta, phi (rad), normal (nx, ny, nz), centre3d (x, y, z) in mm,
diameter_3d (mm), sphere centre (x, y, z); plus focal_px, scale, fps.
"""
import sys, time, json, cv2, numpy as np
from pupil_detectors import Detector2D
from pye3d.detector_3d import Detector3D, CameraModel, DetectorMode

S = 0.25            # same quarter-scale detection as the GUI's locator

def run(path, out, prog=None, focal_px=4000.0):
    cap = cv2.VideoCapture(path); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = cap.get(cv2.CAP_PROP_FRAME_WIDTH); H = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    d2 = Detector2D(properties={"pupil_size_min": 20, "pupil_size_max": 250})
    d3 = Detector3D(camera=CameraModel(focal_length=focal_px*S, resolution=(W*S, H*S)), long_term_mode=DetectorMode.blocking)
    A = np.full((n, 14), np.nan, np.float32); i = 0; t0 = time.time()
    while True:
        ok, fr = cap.read()
        if not ok: break
        if i >= n: A = np.vstack([A, np.full((1, 14), np.nan, np.float32)]); n += 1
        g = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), None, fx=S, fy=S, interpolation=cv2.INTER_AREA)
        r = d2.detect(g); r["timestamp"] = i/fps
        o = d3.update_and_detect(r, g)
        c3 = o.get("circle_3d") or {}; sp = o.get("sphere") or {}
        if c3.get("normal") is not None and o.get("confidence", 0) > 0:
            A[i] = [r.get("confidence", 0), o.get("model_confidence", np.nan), o.get("theta", np.nan), o.get("phi", np.nan),
                    *c3["normal"], *c3["center"], o.get("diameter_3d", np.nan), *sp.get("center", (np.nan,)*3)]
        else:
            A[i, 0] = r.get("confidence", 0)
        if prog and i % 500 == 0:
            el = time.time()-t0; json.dump(dict(frame=i, n=n, elapsed=el, eta=el/max(i, 1)*(n-i)), open(prog, "w"))
        i += 1
    cap.release(); A = A[:i]
    np.savez_compressed(out, conf2d=A[:, 0], model_conf=A[:, 1], theta=A[:, 2], phi=A[:, 3], normal=A[:, 4:7],
                        centre3d=A[:, 7:10], diameter_3d=A[:, 10], sphere=A[:, 11:14], focal_px=focal_px, scale=S, fps=fps, version=1)
    if prog: json.dump(dict(frame=i, n=i, elapsed=time.time()-t0, eta=0, done=True), open(prog, "w"))
    good = np.isfinite(A[:, 1]) & (A[:, 1] >= 0.9)
    return dict(n=i, frames_3d=int(np.isfinite(A[:, 4]).sum()), model_conf_ge_0p9=int(good.sum()), seconds=round(time.time()-t0))

if __name__ == "__main__":
    a = sys.argv
    print(run(a[1], a[2], a[3] if len(a) > 3 and a[3] else None, float(a[4]) if len(a) > 4 else 4000.0))
