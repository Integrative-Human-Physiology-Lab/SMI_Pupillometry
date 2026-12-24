"""Glints of the refit LEDs on the cornea mesh Unity ACTUALLY renders (ScanEye default: UNITY_HEAD_SPIKE/scan_eye/meta/080187a6d4be_014/
cornea.obj, apex frame, flipX, apex at Eye z -13.85; ScanEye.Build), with the RigRefitDemo eye pose / camera / LEDs / plate.
Exact specular point on the mesh: vertex normals (Unity RecalculateNormals: area-weighted face normals), the point where the normal
bisects (camera - P, LED - P), refined sub-vertex by a local linear fit of the tangential mismatch. Also the sphere r 7.89 model.
-> separates 'frame conversion' (sphere model vs Unity render) from 'cornea shape' (sphere vs scan mesh). Writes UNITY_CHECK/mesh_glints.json."""
import json, numpy as np, sys
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/rig_refit")
import rrmodel as M
OBJ = "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/scan_eye/meta/080187a6d4be_014/cornea.obj"
OUT = "D:/Komisaruk_Lab/Iris Study/RIG_REFIT/UNITY_CHECK/"
A = json.load(open("D:/Komisaruk_Lab/Iris Study/UNITY_VIEW2/rig_refit_input.json"))
def load_front(path):
    V, Fc, grp = [], [], None
    for ln in open(path):
        if ln.startswith("v "): V.append([float(x) for x in ln.split()[1:4]])
        elif ln.startswith("g "): grp = ln.split()[1]
        elif ln.startswith("f ") and grp == "cornea_front": Fc.append([int(x.split("/")[0]) - 1 for x in ln.split()[1:4]])
    return np.array(V), np.array(Fc)
def unity_euler(gx, gy):
    """Quaternion.Euler(gazeY, -gazeX, 0) as a matrix acting on column vectors (Unity: Z, then X, then Y)"""
    a, b = np.radians(gy), np.radians(-gx)
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]); Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    return Ry @ Rx
def mesh_world(V, Fc, T, R):
    P = V.copy(); P[:, 0] *= -1; P[:, 2] -= 13.85
    used = np.unique(Fc); W = (R @ P.T).T + T
    fn = np.cross(W[Fc[:, 1]] - W[Fc[:, 0]], W[Fc[:, 2]] - W[Fc[:, 0]])     # area-weighted
    N = np.zeros_like(W)
    for k in range(3): np.add.at(N, Fc[:, k], fn)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    if np.nanmean(N[used, 2]) > 0: N = -N                                   # outward = toward the camera (-z)
    return W[used], N[used]
def glint(W, N, C, L):
    u = C - W; u /= np.linalg.norm(u, axis=1, keepdims=True); v = L - W; v /= np.linalg.norm(v, axis=1, keepdims=True)
    h = u + v; h /= np.linalg.norm(h, axis=1, keepdims=True); e = N - h
    i = int(np.argmin((e ** 2).sum(1))); near = np.argsort(((W - W[i]) ** 2).sum(1))[:60]
    X = np.c_[W[near, :2] - W[i, :2], np.ones(len(near))]; cx = np.linalg.lstsq(X, e[near, 0], rcond=None)[0]; cy = np.linalg.lstsq(X, e[near, 1], rcond=None)[0]
    d = np.linalg.solve(np.array([cx[:2], cy[:2]]), -np.array([cx[2], cy[2]]))
    cz = np.linalg.lstsq(X, W[near, 2] - W[i, 2], rcond=None)[0]; P = np.r_[W[i, :2] + d, W[i, 2] + cz[:2] @ d + cz[2]]
    return P, float(np.degrees(np.arccos(np.clip((N[i] * h[i]).sum(), -1, 1))))
def proj_unity(P):
    px = M.rig.proj(P); return [float(1450 - px[0]), float(px[1])]
if __name__ == "__main__":
    V, Fc = load_front(OBJ); T = np.array(A["eyeT"]); R = unity_euler(A["gazeX"], A["gazeY"]); C = np.array(A["camPos"])
    assert np.allclose(C, M.rig.C0, atol=1e-3)
    W, N = mesh_world(V, Fc, T, R)
    c, n = np.array(A["platePoint"]), np.array(A["plateNormal"]); Lt, Ln = np.array(A["ledTemporal"]), np.array(A["ledNasal"])
    Vt = Lt - 2 * ((Lt - c) @ n) * n
    out = {}
    for k, L in (("T", Lt), ("N", Ln), ("M", Vt)):
        P, err = glint(W, N, C, L); out[k] = dict(mesh=proj_unity(P), mesh_point=P.tolist(), vertex_err_deg=err)
    print(json.dumps(out, indent=1)); json.dump(dict(obj=OBJ, glints_unity_px=out, observed=A["observed_unity_px"], sphere_model=A["predicted_unity_px"]), open(OUT + "mesh_glints.json", "w"), indent=1)
