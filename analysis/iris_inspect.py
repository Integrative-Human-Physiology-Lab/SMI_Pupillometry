"""
iris_inspect.py -- Python inspection GUI for the Iris study (MAUI-style, matplotlib).
ONE detector (the validated pipeline): Detector2D locates, we trace the pupil boundary and
compute radius(angle) with glare and eyelid sectors marked MISSING (NaN) -- never filled/faked.
The overlay shows the valid boundary with GAPS where data is missing, so you inspect honestly.
Open a video, scrub frames, read non-circularity (from the valid arc only) + coverage; Track-all
writes a per-frame CSV; Export writes an overlay video.
Run:  python iris_inspect.py            (then click Open)
  or: python iris_inspect.py <video>
Deps: opencv-python, pupil-detectors, numpy, matplotlib (tkinter stdlib for the file dialog).
"""
import sys, cv2, numpy as np
import matplotlib; matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from pupil_detectors import Detector2D

SCALE=0.25; NANG=360; GLINT=200
# ---- reuse the ONE validated detector from batch_all (no reimplementation) ----
import os
_ba=open(os.path.join(os.path.dirname(__file__),"batch_all.py"),encoding="utf-8").read().split("allrows=[]")[0]
_ns={}; exec(_ba.split("det=Detector2D",1)[0]+"det=Detector2D"+_ba.split("det=Detector2D",1)[1], _ns)
det=_ns['det']; contour=_ns['contour']; valid=_ns['valid']; lid=_ns['lid']

def analyze(gray):
    """ONE validated detector (batch_all): Detector2D locates, contour() traces the glint-robust
    pupil boundary; then glint-on-margin and eyelid sectors are marked MISSING (NaN) -- not filled."""
    sm=cv2.resize(gray,None,fx=SCALE,fy=SCALE,interpolation=cv2.INTER_AREA)
    r=det.detect(sm); el=r.get('ellipse',{}); conf=r.get('confidence',0)
    out=dict(ok=False,conf=conf)
    if conf<0.7: return out
    cx,cy=[c/SCALE for c in el['center']]; ax=[a/SCALE for a in el['axes']]; ang=el['angle']; Rr=max(ax)/2
    c,dark=contour(gray,cx,cy,ax,ang)        # validated, glint-robust, clean boundary
    if c is None or len(c)<50 or not valid(gray,c,dark): return out
    pts=c.reshape(-1,2).astype(float)
    # glint mask (bright, dilated) -> margin sectors touching a glint are MISSING (honest, not filled)
    _,gl=cv2.threshold(gray,GLINT,255,cv2.THRESH_BINARY); gl=cv2.dilate(gl,np.ones((9,9),np.uint8))
    up=lid(gray,cx,cy,Rr,True); lo=lid(gray,cx,cy,Rr,False)
    dx=pts[:,0]-cx; dy=pts[:,1]-cy
    ap=(np.degrees(np.arctan2(dy,dx))%360); rp=np.hypot(dx,dy)
    miss=np.zeros(len(pts),bool)
    for i,(px,py) in enumerate(pts):
        xi,yi=int(px),int(py)
        if 0<=yi<gray.shape[0] and 0<=xi<gray.shape[1] and gl[yi,xi]>0: miss[i]=True   # glint on margin
    if up is not None: miss|= pts[:,1]<np.polyval(up,pts[:,0])
    if lo is not None: miss|= pts[:,1]>np.polyval(lo,pts[:,0])
    R=np.full(NANG,np.nan)
    binid=np.floor(ap).astype(int)%NANG
    for b in range(NANG):
        sel=(binid==b)&(~miss)
        if sel.any(): R[b]=np.median(rp[sel])
    vmask=np.isfinite(R)
    nc=100*np.nanstd(R)/np.nanmean(R) if vmask.sum()>30 else np.nan
    out.update(ok=True,cx=cx,cy=cy,pts=pts,miss=miss,R=R,valid=vmask,
               nc=nc,cov=100*vmask.mean(),dia=2*np.nanmean(R) if vmask.any() else np.nan,
               glint=gl,up=up,lo=lo,Rr=Rr)
    return out

class App:
    def __init__(self,path=None):
        self.cap=None; self.n=0; self.fi=0; self.playing=False
        self.fig=plt.figure("Iris Inspector (Python)",figsize=(13,8))
        self.fig.patch.set_facecolor('0.12')
        self.ax=self.fig.add_axes([0.02,0.14,0.78,0.84]); self.ax.axis('off'); self.ax.set_facecolor('k')
        self.txt=self.fig.text(0.82,0.9,"",color='w',fontsize=11,va='top',family='monospace')
        # controls
        axsl=self.fig.add_axes([0.08,0.06,0.66,0.03]); self.sl=Slider(axsl,'frame',0,1,valinit=0,valstep=1)
        self.sl.on_changed(self.onslide)
        def btn(x,lbl,cb):
            a=self.fig.add_axes([x,0.01,0.09,0.04]); b=Button(a,lbl); b.on_clicked(cb); return b
        self.b_open=btn(0.02,'Open',self.open); self.b_prev=btn(0.12,'< prev',lambda e:self.goto(self.fi-1))
        self.b_next=btn(0.22,'next >',lambda e:self.goto(self.fi+1)); self.b_play=btn(0.32,'play',self.toggle)
        self.b_track=btn(0.60,'Track->CSV',self.track); self.b_exp=btn(0.70,'Export vid',self.export)
        self.b_s1=btn(0.82,'+100',lambda e:self.goto(self.fi+100)); self.b_s2=btn(0.92,'-100',lambda e:self.goto(self.fi-100))
        self.timer=self.fig.canvas.new_timer(interval=60); self.timer.add_callback(self.tick)
        if path: self.load(path)
        plt.show()
    def load(self,path):
        self.path=path; self.cap=cv2.VideoCapture(path)
        self.n=int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)); self.fps=self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.sl.valmax=max(1,self.n-1); self.sl.ax.set_xlim(0,self.sl.valmax); self.goto(0)
    def open(self,e):
        import tkinter as tk; from tkinter import filedialog
        root=tk.Tk(); root.withdraw()
        p=filedialog.askopenfilename(initialdir=r"C:\Komisaruk_Lab\Studies\Iris Study\iris\RAW",
                                     filetypes=[("video","*.mp4 *.avi *.mov")])
        root.destroy()
        if p: self.load(p)
    def frame(self,i):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES,i); ok,fr=self.cap.read()
        return cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY) if ok else None
    def goto(self,i):
        if self.cap is None: return
        i=int(max(0,min(self.n-1,i))); self.fi=i
        g=self.frame(i)
        if g is None: return
        a=analyze(g); self.show(g,a)
        if abs(self.sl.val-i)>=1: self.sl.eventson=False; self.sl.set_val(i); self.sl.eventson=True
    def onslide(self,v):
        if int(v)!=self.fi: self.goto(int(v))
    def toggle(self,e):
        self.playing=not self.playing
        self.b_play.label.set_text('pause' if self.playing else 'play')
        (self.timer.start if self.playing else self.timer.stop)()
    def tick(self):
        if self.playing: self.goto(self.fi+1)
    def show(self,g,a):
        self.ax.clear(); self.ax.axis('off'); self.ax.imshow(g,cmap='gray',vmin=0,vmax=255)
        if a['ok']:
            pts=a['pts']; miss=a['miss']
            # draw valid boundary as green dots, missing as red (honest gaps)
            self.ax.plot(pts[~miss,0],pts[~miss,1],'.',color='lime',ms=1.5)
            if miss.any(): self.ax.plot(pts[miss,0],pts[miss,1],'.',color='red',ms=2.0)
            self.ax.plot(a['cx'],a['cy'],'r+',ms=12,mew=2)
            self.txt.set_text("frame %d/%d\nconf %.2f\nnon-circularity %s %%\ncoverage %.0f%% (red=missing)\ndiameter %s px"%(
                self.fi,self.n, a['conf'],
                ("%.1f"%a['nc']) if np.isfinite(a['nc']) else "--", a['cov'],
                ("%.0f"%a['dia']) if np.isfinite(a['dia']) else "--"))
        else:
            self.txt.set_text("frame %d/%d\nconf %.2f  (no pupil / blink)"%(self.fi,self.n,a['conf']))
        self.ax.set_title("")
        self.fig.canvas.draw_idle()
    def track(self,e):
        if self.cap is None: return
        import tkinter as tk; from tkinter import filedialog
        root=tk.Tk(); root.withdraw(); out=filedialog.asksaveasfilename(defaultextension=".csv",initialfile="track.csv"); root.destroy()
        if not out: return
        rows=[]
        for i in range(self.n):
            g=self.frame(i)
            if g is None: break
            a=analyze(g)
            rows.append("%d,%.3f,%s,%s,%s,%s"%(i,i/self.fps,
                "%.1f"%a['cx'] if a['ok'] else "", "%.1f"%a['cy'] if a['ok'] else "",
                "%.2f"%a['nc'] if a['ok'] and np.isfinite(a['nc']) else "",
                "%.0f"%a['cov'] if a['ok'] else ""))
            if i%100==0: self.txt.set_text("tracking %d/%d..."%(i,self.n)); self.fig.canvas.draw_idle(); plt.pause(0.001)
        open(out,"w").write("frame,t_s,cx,cy,noncirc_pct,coverage_pct\n"+"\n".join(rows))
        self.txt.set_text("saved %s"%out); self.fig.canvas.draw_idle()
    def export(self,e):
        if self.cap is None: return
        out=self.path.replace(".mp4","_overlay.mp4")
        g0=self.frame(0); H,W=g0.shape
        vw=cv2.VideoWriter(out,cv2.VideoWriter_fourcc(*'mp4v'),self.fps,(W,H))
        for i in range(self.n):
            g=self.frame(i)
            if g is None: break
            a=analyze(g); vis=cv2.cvtColor(g,cv2.COLOR_GRAY2BGR)
            if a['ok']:
                for j,(px,py) in enumerate(a['pts']):
                    cv2.circle(vis,(int(px),int(py)),2,(0,0,255) if a['miss'][j] else (0,255,0),-1)
                cv2.circle(vis,(int(a['cx']),int(a['cy'])),4,(0,0,255),-1)
                cv2.putText(vis,"f%d nc %s cov %.0f%%"%(i,"%.1f"%a['nc'] if np.isfinite(a['nc']) else "--",a['cov']),
                            (20,30),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,255),2)
            vw.write(vis)
            if i%100==0: self.txt.set_text("exporting %d/%d..."%(i,self.n)); self.fig.canvas.draw_idle(); plt.pause(0.001)
        vw.release(); self.txt.set_text("saved %s"%out); self.fig.canvas.draw_idle()

if __name__=="__main__":
    App(sys.argv[1] if len(sys.argv)>1 else None)
