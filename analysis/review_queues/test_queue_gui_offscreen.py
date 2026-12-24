"""Offscreen check that the GUI (iris_inspect_qt.py) loads a review queue and shows the record's image for its items.
ALL GUI state goes to a sandbox: IRIS_LIVE, IRIS_GUI_RECORDS must be set to a scratch folder BEFORE this runs (the
script refuses otherwise), IRIS_QUEUE = the queue to test. Valentin's real _live / GUI_RECORDS are never touched.
For each tested item: 'load queue' -> go to the item -> the GUI's frame index == item frame, the GUI's clip->source map
(_clipSource) == clipframe.clip_source, and the image the GUI holds (m.cur) == the RAW frame raw_index (mean abs grey
difference after a 5x5 blur; neighbours are >= ~0.8). Then one verdict is written and must land in the sandbox.
usage: IRIS_LIVE=<tmp>/live IRIS_GUI_RECORDS=<tmp>/rec IRIS_QUEUE=<queue.json> QT_QPA_PLATFORM=offscreen
       CUDA_VISIBLE_DEVICES=-1 python test_queue_gui_offscreen.py <id> [<id> ...]"""
import os, sys, json, subprocess, numpy as np
for k in ("IRIS_LIVE", "IRIS_GUI_RECORDS", "IRIS_QUEUE"):
    assert os.environ.get(k), "set %s (sandbox)" % k
for k in ("IRIS_LIVE", "IRIS_GUI_RECORDS"):
    assert os.path.normcase(os.path.abspath(os.environ[k])) not in [os.path.normcase(os.path.abspath(p)) for p in (
        "D:/Komisaruk_Lab/Iris Study/GUI_RECORDS", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_live"))], k
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen"); os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
HERE = os.path.dirname(os.path.abspath(__file__)); A = os.path.dirname(HERE); sys.path.insert(0, A); sys.path.insert(0, HERE)
import cv2, clipframe as cf, frametime as ft
from PyQt5 import QtWidgets as W
import iris_inspect_qt as IQ
app = W.QApplication(sys.argv); m = IQ.Main()
assert m.QUEUE_FILE == os.environ["IRIS_QUEUE"] and m.REC_ROOT == os.environ["IRIS_GUI_RECORDS"] and m.liveDir == os.environ["IRIS_LIVE"]
m._qLoad(); Q = m.queue; print("loaded", len(Q), "items; GUI label:", m.lblQ.text().splitlines()[0])
assert m.qi == 0 and m.fi == int(Q[0]["frame"]), (m.qi, m.fi)
byid = {str(d["id"]): k for k, d in enumerate(Q)}; bad = 0
for i in sys.argv[1:]:
    k = byid[i]; it = Q[k]; m._qGo(k)
    j = json.load(open(it["clip"][:-4] + ".json")); src = cf.clip_source(it["clip"][:-4] + ".json", m.n)
    gsrc = [(os.path.basename(s[0]),) + tuple(s[1:]) for s in m._src]
    part = [s for s in src if s[2] <= it["raw_index"] < s[2] + s[4]][0][0]; rawf = os.path.join(cf.RAW, j["subject"], part)
    pts = ft.pts_list(rawf); T = pts[it["raw_index"]] - pts[0]
    Wd, Hh = m.cur.shape[1], m.cur.shape[0]
    g = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-ss", "%.6f" % T, "-i", rawf, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                                     capture_output=True).stdout, np.uint8).reshape(Hh, Wd).astype(np.float32)
    cur = m.cur if m.cur.ndim == 2 else cv2.cvtColor(m.cur, cv2.COLOR_BGR2GRAY)
    mad = float(np.mean(np.abs(cv2.GaussianBlur(cur.astype(np.float32), (5, 5), 0) - cv2.GaussianBlur(g, (5, 5), 0))))
    ok = m.fi == int(it["frame"]) and gsrc == src and mad < 0.5
    bad += not ok
    print("id %s %s %s %s: GUI frame %d (item %d) | _clipSource == clipframe: %s | GUI image vs record raw frame MAD %.2f -> %s" % (
        i, it["subject"], it["eye"], it["task"], m.fi, it["frame"], gsrc == src, mad, "OK" if ok else "FAIL"))
m._qVerdict("ok")
pf = os.path.join(os.environ["IRIS_GUI_RECORDS"], "_review_queue", "progress.json")
print("verdict written to sandbox:", os.path.exists(pf), list(json.load(open(pf)).keys()))
assert os.path.exists(pf) and not bad
print("PASS")
