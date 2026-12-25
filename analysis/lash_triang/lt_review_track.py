"""raw-crop review of 2D lash tracks: per lash, 12 frames spread over its track, crop around the track, x3 nearest-neighbour;
top = raw only, bottom = raw + track (cyan), so the eye can judge whether the cyan sits on ONE lash in every frame.
usage: lt_review_track.py [lash names]"""
import sys, json, numpy as np, cv2
import lt_common as C
T = json.load(open(C.OUT + "step2/tracks.json")); names = sys.argv[1:] or list(T)
for nm in names:
    fr = sorted(T[nm]["frames"], key=int); pick = [fr[int(round(k))] for k in np.linspace(0, len(fr) - 1, min(12, len(fr)))]
    cells = []
    for f in pick:
        Q = np.array(T[nm]["frames"][f]["poly"]); im = C.frame(int(f)); c = Q.mean(0); w = int(max(np.ptp(Q[:, 0]), np.ptp(Q[:, 1])) + 50); w = min(max(w, 90), 260)
        x0 = int(np.clip(c[0] - w / 2, 0, C.W - w)); y0 = int(np.clip(c[1] - w / 2, 0, C.H - w))
        a = cv2.cvtColor(C.to_u8(im[y0:y0 + w, x0:x0 + w]), cv2.COLOR_GRAY2BGR); z = 600 // w; a = cv2.resize(a, (w * z, w * z), interpolation=cv2.INTER_NEAREST)
        b = a.copy(); p = np.round((Q - [x0, y0]) * z + z / 2).astype(np.int32)
        for k in range(0, len(p) - 1, 2): cv2.line(b, tuple(p[k]), tuple(p[k + 1]), (255, 255, 0), 1, cv2.LINE_AA)
        C.put(b, [f"g{f} q {T[nm]['frames'][f]['quality']:.2f}"], col=(0, 255, 255)); cells.append(np.vstack([cv2.resize(a, (300, 300), interpolation=cv2.INTER_NEAREST), cv2.resize(b, (300, 300), interpolation=cv2.INTER_NEAREST)]))
    rows = [np.hstack(cells[i:i + 6]) for i in range(0, len(cells), 6)]; wmax = max(r.shape[1] for r in rows)
    rows = [np.hstack([r, np.zeros((r.shape[0], wmax - r.shape[1], 3), np.uint8)]) for r in rows]
    hd = C.header(wmax, [f"STEP 2 track {nm}: {len(fr)} frames g{fr[0]}-g{fr[-1]} (C2 window, every decoded frame, sequential cache). Raw pixels, nearest-neighbour zoom.",
                         "per frame: top = raw only, bottom = raw + tracked centre line (cyan). Judge: does the cyan follow ONE lash in every frame?"])
    cv2.imwrite(C.REV + f"S2_track_{nm}.png", np.vstack([hd] + rows))
    print("wrote", C.REV + f"S2_track_{nm}.png")
