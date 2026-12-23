"""lash_curator.py -- review the lash detector's strands by eye and fix them (Valentin, 2026-12-23).

Shows the lid-registered stack (or the raw frame) with every detected strand drawn in its class colour:
  lash = green, lash shadow = cyan, unsure (unrooted) = yellow, rejected = grey (hidden by default).
Click near a strand to select it, then press
  L = lash   S = shadow   U = unsure   X = reject   (Z = undo last change)
D = draw a missed lash: click points from ROOT to TIP, Enter to finish, Esc to cancel.
Tab = raw frame <-> stack   H = show/hide rejected   wheel = zoom   right-drag = pan   F = fit view.
Your edits save automatically to <detector>/BN_f531_lashes_curated.json (the detector's files are never changed).

usage: python lash_curator.py [detector_dir]
"""
import sys, os, json, datetime, numpy as np
from PyQt5 import QtWidgets as W, QtGui as G, QtCore as C

DET = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("LASH_DET", "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/detector")
OUT = os.path.join(DET, "BN_f531_lashes_curated.json")
COL = {"lash": (40, 220, 90), "lash_shadow": (0, 210, 255), "unsure": (255, 210, 0), "rejected": (150, 150, 150)}
SRC2CLS = {"lashes": "lash", "lash_shadows": "lash_shadow", "lash_unrooted": "unsure"}


def to_qimage(a):
    a = np.asarray(a, np.float32); lo, hi = np.nanpercentile(a, 1), np.nanpercentile(a, 99.5)
    u8 = np.clip((np.nan_to_num(a, nan=lo) - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    u8 = np.ascontiguousarray(u8); h, w = u8.shape
    return G.QImage(u8.data, w, h, w, G.QImage.Format_Grayscale8).copy()


class View(W.QGraphicsView):
    def __init__(s, app):
        super().__init__(); s.app = app; s.setRenderHint(G.QPainter.Antialiasing); s._pan = None
        s.setTransformationAnchor(W.QGraphicsView.AnchorUnderMouse); s.setMouseTracking(True)
    def wheelEvent(s, e):
        f = 1.25 if e.angleDelta().y() > 0 else 0.8; s.scale(f, f)
    def mousePressEvent(s, e):
        if e.button() == C.Qt.RightButton: s._pan = e.pos(); return
        p = s.mapToScene(e.pos()); s.app.click(p.x(), p.y())
    def mouseMoveEvent(s, e):
        if s._pan is not None:
            d = e.pos() - s._pan; s._pan = e.pos()
            s.horizontalScrollBar().setValue(s.horizontalScrollBar().value() - d.x())
            s.verticalScrollBar().setValue(s.verticalScrollBar().value() - d.y())
    def mouseReleaseEvent(s, e):
        if e.button() == C.Qt.RightButton: s._pan = None


class Curator(W.QMainWindow):
    def __init__(s):
        super().__init__(); s.setWindowTitle("Lash curator - BN f531 (click a strand: L lash, S shadow, U unsure, X reject, D draw)")
        J = json.load(open(os.path.join(DET, "BN_f531_lashes.json")))
        R = json.load(open(os.path.join(DET, "BN_f531_rejected.json")))
        s.strands = []
        for key, cls in SRC2CLS.items():
            for d in J.get(key, []):
                s.strands.append(dict(id=str(d["id"]), orig=cls, cls=cls, pts=np.asarray(d["points_picture_px"], float), info=d))
        for d in R.get("rejected", []):
            s.strands.append(dict(id=str(d["id"]), orig="rejected", cls="rejected", pts=np.asarray(d["points_picture_px"], float), info=d))
        s.undo = []; s.sel = None; s.drawing = None; s.show_rej = False; s.use_stack = True
        if os.path.exists(OUT):   # resume earlier edits
            P = json.load(open(OUT)); ed = P.get("edits", {})
            for st in s.strands:
                if st["id"] in ed: st["cls"] = ed[st["id"]]
            for j, d in enumerate(P.get("drawn_lashes", [])):   # hand-drawn strands are normal, relabelable strands
                s.strands.append(dict(id=d.get("id", "D%03d" % (j + 1)), orig="drawn", cls=d.get("cls", "lash"),
                                      pts=np.asarray(d["points_picture_px"], float), info={}))
        z = np.load(os.path.join(DET, "_cache", "blk_481_581.npz"), allow_pickle=False)
        s.img_stack = to_qimage(z["median"])
        try: s.img_raw = to_qimage(np.load(os.path.join(DET, "_cache", "band.npy"), mmap_mode="r")[531])
        except Exception: s.img_raw = s.img_stack
        s.scene = W.QGraphicsScene(); s.view = View(s); s.view.setScene(s.scene); s.setCentralWidget(s.view)
        s.pix = s.scene.addPixmap(G.QPixmap.fromImage(s.img_stack)); s.items = []
        s.status = W.QLabel(); s.statusBar().addWidget(s.status, 1)
        s.lines_on = True
        tb = s.addToolBar("tools"); tb.setToolButtonStyle(C.Qt.ToolButtonTextOnly)
        f = tb.font(); f.setPointSize(11); tb.setFont(f)
        def btn(text, fn, tip=""):
            a = W.QAction(text, s); a.triggered.connect(fn); a.setToolTip(tip); tb.addAction(a); return a
        s.aLines = btn("Lines: ON  (Space)", s.toggle_lines, "show / hide all lines to see the image underneath")
        s.aImg = btn("Image: STACK  (Tab)", s.toggle_img, "lid-registered stack <-> raw frame f531")
        tb.addSeparator()
        btn("Lash (L)", lambda: s.label("lash")); btn("Shadow (S)", lambda: s.label("lash_shadow"))
        btn("Unsure (U)", lambda: s.label("unsure")); btn("Reject (X)", lambda: s.label("rejected"))
        btn("Undo (Z)", s.do_undo); tb.addSeparator()
        btn("Draw missed lash (D)", s.start_draw, "click root -> tip, then Enter")
        btn("Show rejected (H)", s.toggle_rej); btn("Fit view (F)", lambda: s.view.fitInView(s.pix, C.Qt.KeepAspectRatio))
        s.redraw(); s.resize(1600, 850); s.view.fitInView(s.pix, C.Qt.KeepAspectRatio)

    def toggle_lines(s):
        s.lines_on = not s.lines_on; s.aLines.setText("Lines: %s  (Space)" % ("ON" if s.lines_on else "OFF")); s.redraw()
    def toggle_img(s):
        s.use_stack = not s.use_stack; s.pix.setPixmap(G.QPixmap.fromImage(s.img_stack if s.use_stack else s.img_raw))
        s.aImg.setText("Image: %s  (Tab)" % ("STACK" if s.use_stack else "RAW f531"))
    def toggle_rej(s): s.show_rej = not s.show_rej; s.redraw()
    def start_draw(s): s.drawing = []; s.sel = None; s.redraw()
    def label(s, lab):
        if s.sel is None: return
        st = s.strands[s.sel]; s.undo.append(("cls", s.sel, st["cls"])); st["cls"] = lab; s.save(); s.redraw()
    def do_undo(s):
        if not s.undo: return
        kind, i, old = s.undo.pop()
        if kind == "cls": s.strands[i]["cls"] = old
        elif kind == "draw": s.strands = [t for t in s.strands if t["id"] != old]; s.sel = None
        s.save(); s.redraw()

    # ---- drawing ----
    def redraw(s):
        for it in s.items: s.scene.removeItem(it)
        s.items = []
        for i, st in enumerate(s.strands if getattr(s, "lines_on", True) else []):
            if st["cls"] == "rejected" and not s.show_rej: continue
            s.items += s._poly(st["pts"], COL[st["cls"]], 3.5 if i == s.sel else (2.4 if st["orig"] == "drawn" else 1.6),
                               root=(st["cls"] == "lash" or st["orig"] == "drawn"), rootcol=(255, 60, 200) if st["orig"] == "drawn" else None)
        if s.drawing is not None and len(s.drawing):
            s.items += s._poly(np.asarray(s.drawing), (255, 60, 200), 2.0, root=True, dots=True)
        n = {k: sum(1 for st in s.strands if st["cls"] == k) for k in COL}; ch = sum(1 for st in s.strands if st["orig"] != "drawn" and st["cls"] != st["orig"])
        txt = "lash %d | shadow %d | unsure %d | rejected %d | drawn %d | changed %d" % (n["lash"], n["lash_shadow"], n["unsure"], n["rejected"], sum(1 for t in s.strands if t["orig"] == "drawn"), ch)
        if s.sel is not None:
            st = s.strands[s.sel]; inf = st["info"]
            txt += "    SELECTED %s: now %s (detector: %s) | len %.0f px | width %.1f | persistence %s | motion %s" % (
                st["id"], st["cls"], st["orig"], inf.get("length_px", 0) or 0, inf.get("width_med_px", 0) or 0,
                (inf.get("persistence") or {}).get("found_again", "?") if isinstance(inf.get("persistence"), dict) else inf.get("persistence", "?"),
                (inf.get("motion") or {}).get("verdict", "?") if isinstance(inf.get("motion"), dict) else inf.get("motion", "?"))
        if s.drawing is not None: txt += "    DRAWING: click root -> tip, Enter = done, Esc = cancel"
        s.status.setText(txt)

    def _poly(s, pts, rgb, w, root=False, dots=False, rootcol=None):
        out = []
        if len(pts) < 1: return out
        path = G.QPainterPath(C.QPointF(*pts[0]))
        for x, y in pts[1:]: path.lineTo(x, y)
        pen = G.QPen(G.QColor(*rgb)); pen.setWidthF(w); pen.setCosmetic(True)
        out.append(s.scene.addPath(path, pen))
        marks = [pts[0]] if root else []
        if dots: marks = list(pts)
        for x, y in marks:
            out.append(s.scene.addEllipse(x - 3, y - 3, 6, 6, G.QPen(G.QColor(255, 255, 255)), G.QBrush(G.QColor(*(rootcol or rgb)))))
        return out

    # ---- interaction ----
    def click(s, x, y):
        if s.drawing is not None: s.drawing.append((x, y)); s.redraw(); return
        best, bd = None, 10.0 / max(s.view.transform().m11(), 1e-3) + 4
        for i, st in enumerate(s.strands):
            if st["cls"] == "rejected" and not s.show_rej: continue
            d = np.min(np.hypot(st["pts"][:, 0] - x, st["pts"][:, 1] - y))
            if d < bd: best, bd = i, d
        s.sel = best; s.redraw()

    def keyPressEvent(s, e):
        k = e.key()
        if s.drawing is not None:
            if k in (C.Qt.Key_Return, C.Qt.Key_Enter):
                if len(s.drawing) >= 2:
                    nid = "D%03d" % (1 + max([int(t["id"][1:]) for t in s.strands if t["orig"] == "drawn"] or [0]))
                    s.strands.append(dict(id=nid, orig="drawn", cls="lash", pts=np.asarray(s.drawing), info={}))
                    s.sel = len(s.strands) - 1; s.undo.append(("draw", None, nid)); s.save()
                s.drawing = None
            elif k == C.Qt.Key_Escape: s.drawing = None
            elif k == C.Qt.Key_Backspace and s.drawing: s.drawing.pop()
            s.redraw(); return
        lab = {C.Qt.Key_L: "lash", C.Qt.Key_S: "lash_shadow", C.Qt.Key_U: "unsure", C.Qt.Key_X: "rejected"}.get(k)
        if lab: s.label(lab)
        elif k == C.Qt.Key_Z: s.do_undo()
        elif k == C.Qt.Key_D: s.start_draw()
        elif k == C.Qt.Key_Space: s.toggle_lines()
        elif k == C.Qt.Key_Tab: s.toggle_img()
        elif k == C.Qt.Key_H: s.toggle_rej()
        elif k == C.Qt.Key_F: s.view.fitInView(s.pix, C.Qt.KeepAspectRatio)

    def focusNextPrevChild(s, nxt): return False   # let Tab reach keyPressEvent

    def save(s):
        edits = {st["id"]: st["cls"] for st in s.strands if st["orig"] != "drawn" and st["cls"] != st["orig"]}
        drawn = [st for st in s.strands if st["orig"] == "drawn"]
        json.dump(dict(what="Valentin's review of the lash detector strands (BN f531). edits: strand id -> class he chose; "
                             "drawn_lashes: lashes he drew root->tip. Coordinates: picture px (full-frame x = picture x + 235).",
                       source=os.path.join(DET, "BN_f531_lashes.json"), saved=datetime.datetime.now().isoformat(timespec="seconds"),
                       edits=edits, drawn_lashes=[dict(id=d["id"], cls=d["cls"], points_picture_px=np.round(d["pts"], 1).tolist(),
                                                       points_full_px=np.round(d["pts"] + [235, 0], 1).tolist()) for d in drawn]),
                  open(OUT, "w"), indent=1)


if __name__ == "__main__":
    app = W.QApplication(sys.argv); w = Curator(); w.show(); sys.exit(app.exec_())
