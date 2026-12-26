"""local-contrast video (replaces the withdrawn shadow-only one, whose eye texture could not be registered, px_fine_regtest*.py): raw beside raw with the broad brightness removed. Nothing is divided out: streaks are lash, shadow OR eye."""
from px_fine_video2 import *
SO3 = OUT + "local_contrast/"; os.makedirs(SO3, exist_ok=True); x0, y0, x1, y1 = BOX; z = 1.25
for n, (a, s, b) in CLIPS.items():
    A, g = grab(a, b + 12); G_ = g.tolist(); Lk = lash_track(A, g, TK[n[:5]]); vw = None; fr = []; o = []; S = []
    for q in [q for q in range(s, b + 1) if q in Lk]:
        i = G_.index(q); L, m = lg(A[i]), ok_(A[i]); br, _ = nconv(L, m.astype(np.float32), 30.); r = np.where(m, L - br, 0); p = np.clip(np.where(m, 140 + 230 * cv2.GaussianBlur(r, (0, 0), 1.), 90), 0, 255).astype(np.uint8); raw = np.clip((A[i].astype(float) - 15) * 1.5, 0, 255).astype(np.uint8); pic = [cv2.cvtColor(cv2.resize(u[y0:y1, x0:x1], None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR) for u in (raw, p)]
        for l in Lk[q]: cv2.polylines(pic[1], [np.round((l - [x0, y0]) * z * 8).astype(np.int32)], False, (0, 200, 255), 1, cv2.LINE_AA, 3)
        im = np.hstack([text(pic[0], f"raw, frame {q}"), np.zeros((pic[0].shape[0], 6, 3), np.uint8), text(pic[1], "local contrast (eye texture NOT removed)")]); h_, w_ = im.shape[0] // 2 * 2, im.shape[1] // 2 * 2
        if vw is None: vw = cv2.VideoWriter(SO3 + n + "_local_contrast.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 5, (w_, h_))
        vw.write(im[:h_, :w_]); fr.append(q); o.append(im); S.append(r[y0:y1, x0:x1].astype(np.float16))
    vw.release(); np.savez_compressed(SO3 + n + "_local_contrast.npz", frames=fr, local_contrast_log_light=np.array(S), raw_px_offset=np.array([x0 + 235, y0]), lashes=np.array([[l + [235, 0] for l in Lk[q]] for q in fr])); print(n, len(fr), fr[0], fr[-1], flush=True); cv2.imwrite(OUT + f"tmp/lc_{n[:5]}.png", cv2.resize(np.vstack([o[len(o) // 6], o[len(o) * 5 // 6]]), None, fx=.8, fy=.8, interpolation=cv2.INTER_AREA))
