"""
iris_inspect_qt.py -- MAUI-style PyQt5 inspection GUI for the Iris study.
Left control panel (INPUT / numbered pipeline steps 1-5 + DISPLAY, scrollable / MEASUREMENTS / TRACK-OUTPUT),
central video display with overlay, bottom playback controls -- mirrors MAUI's layout.
ONE validated detector (reused from batch_all): Detector2D locates, contour() traces the glint-robust
pupil; glare-on-margin and eyelid sectors are marked MISSING (red gaps), never filled.
Run:  python iris_inspect_qt.py
Deps: PyQt5, opencv-python, pupil-detectors, numpy.
"""
import sys, os, cv2, json, glob, numpy as np
from PyQt5 import QtWidgets as W, QtGui as G, QtCore as C
import matplotlib; matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure

HERE=os.path.dirname(os.path.abspath(__file__))
_ba=open(os.path.join(HERE,"batch_all.py"),encoding="utf-8").read().split("allrows=[]")[0]
_ns={}; exec(_ba.split("det=Detector2D",1)[0]+"det=Detector2D"+_ba.split("det=Detector2D",1)[1],_ns)
from pupil_detectors import Detector2D
contour=_ns['contour']; valid=_ns['valid']; lid=_ns['lid']; ransac=_ns['ransac']

# ---- LID CURVES (2026-12-22): a hand-placed lid is a smooth SPLINE through ALL the user's clicks, so it follows the
# real lid contour along its whole length (the old least-squares parabola only matched near the pupil column).
# Legacy lids (auto fits, SAM lids, old sessions) stay np.polyfit coefficients. Every lid is evaluated through
# lid_eval(); lid_shift() moves either kind; lid_coef() gives a parabola for code that needs coefficients.
from scipy.interpolate import CubicSpline
class LidCurve:
    """Interpolating cubic spline through hand clicks (sorted by x; clicks < 0.5 px apart in x are averaged).
    3 distinct x -> the exact parabola through them (not-a-knot); >= 4 -> natural cubic spline; 2 -> straight line.
    Outside the clicked span: straight continuation of the end tangent, slope clamped to +-MAX_SLOPE (no parabola
    blow-up). dx, dy: a rigid shift (lid tracking) applied without refitting: y(x) = S(x - dx) + dy."""
    kind = "spline"
    MAX_SLOPE = 1.5
    def __init__(self, pts, dx=0.0, dy=0.0):
        P = np.asarray(pts, float).reshape(-1, 2); P = P[np.argsort(P[:, 0], kind="stable")]
        gx, gy = [], []
        for x, y in P:
            if gx and x - gx[-1][-1] < 0.5: gx[-1].append(x); gy[-1].append(y)
            else: gx.append([x]); gy.append([y])
        X = np.array([np.mean(v) for v in gx]); Y = np.array([np.mean(v) for v in gy])
        if len(X) < 2: raise ValueError("LidCurve needs clicks at >= 2 distinct x")
        self.pts = P; self.X = X; self.Y = Y; self.dx = float(dx); self.dy = float(dy)
        if len(X) == 2:
            self._s = None; m0 = m1 = (Y[1] - Y[0]) / (X[1] - X[0])
        else:
            self._s = CubicSpline(X, Y, bc_type="not-a-knot" if len(X) == 3 else "natural")
            d = self._s.derivative(); m0 = float(d(X[0])); m1 = float(d(X[-1]))
        c = self.MAX_SLOPE; self._m0 = float(np.clip(m0, -c, c)); self._m1 = float(np.clip(m1, -c, c))
    def __call__(self, x):
        u = np.asarray(x, float) - self.dx; X, Y = self.X, self.Y
        if self._s is None: y = Y[0] + (Y[1] - Y[0]) / (X[1] - X[0]) * (np.clip(u, X[0], X[-1]) - X[0])
        else: y = self._s(np.clip(u, X[0], X[-1]))
        y = np.where(u < X[0], Y[0] + self._m0 * (u - X[0]), np.where(u > X[-1], Y[-1] + self._m1 * (u - X[-1]), y)) + self.dy
        return float(y) if np.ndim(y) == 0 else y
    def shifted(self, dx=0.0, dy=0.0):
        """the same curve moved rigidly by (dx, dy) -- no refit (== the spline through the shifted clicks)."""
        n = object.__new__(LidCurve); n.__dict__.update(self.__dict__); n.dx = self.dx + float(dx); n.dy = self.dy + float(dy)
        return n
    def points(self):
        """the clicks as they apply now (with the shift)."""
        return self.pts + np.array([self.dx, self.dy])
    def coef(self):
        """least-squares parabola through the (shifted) clicks, for code that needs coefficients (He shape prior,
        eye-model back-projection)."""
        P = self.points()
        return np.polyfit(P[:, 0], P[:, 1], 2) if len(self.X) >= 3 else np.r_[0.0, np.polyfit(P[:, 0], P[:, 1], 1)]
    def __array__(self, dtype=None, copy=None):
        # fallback for outside code that still calls np.polyval(lid, x): it gets the parabola approximation
        return np.asarray(self.coef(), dtype=dtype if dtype is not None else float)
    def __repr__(self):
        return "LidCurve(%d clicks, dx=%.1f, dy=%.1f)" % (len(self.pts), self.dx, self.dy)
class ArcCurve(LidCurve):
    """Flexible ARC through hand clicks (Valentin 2026-12-22: "it should be an arc, just a flexible one"):
    a least-squares smoothing cubic spline constrained to a single arch (y'' >= 0 in image coordinates, i.e. no
    wiggle / inflection), so it can be lopsided (more bend nasal than temporal) but a stray click cannot make an S.
    Smoothing starts at ~3 px click noise and is relaxed until the curve is a single arch; parabola as a last resort."""
    kind = "arc"
    def __init__(self, pts, dx=0.0, dy=0.0):
        super().__init__(pts, dx, dy)
        X, Y = self.X, self.Y
        if len(X) < 4: return                              # 3 clicks: the exact parabola already (a single arch)
        from scipy.interpolate import UnivariateSpline
        xx = np.linspace(X[0], X[-1], 300); s = None
        for f in (1, 2, 3, 5, 8, 13, 21, 34):
            try: c = UnivariateSpline(X, Y, k=3, s=len(X) * (3.0 * f) ** 2)
            except Exception: continue
            if np.all(c.derivative(2)(xx) >= -1e-5): s = c; break
        if s is None: s = np.poly1d(np.polyfit(X, Y, 2))
        self._s = s; d = s.derivative() if hasattr(s, "derivative") else np.polyder(s)
        c_ = self.MAX_SLOPE; self._m0 = float(np.clip(d(X[0]), -c_, c_)); self._m1 = float(np.clip(d(X[-1]), -c_, c_))
        self.Y = np.array([float(s(X[0])), *Y[1:-1], float(s(X[-1]))])   # end values on the curve (extrapolation joins it)
    def shifted(self, dx=0.0, dy=0.0):
        n = object.__new__(ArcCurve); n.__dict__.update(self.__dict__); n.dx = self.dx + float(dx); n.dy = self.dy + float(dy)
        return n
def lid_eval(curve, x):
    """y of a lid at x: LidCurve (hand clicks) or legacy np.polyfit coefficients (exactly np.polyval)."""
    return curve(x) if isinstance(curve, LidCurve) else np.polyval(curve, x)
def lid_shift(curve, dx, dy):
    """the lid moved by (dx, dy): y'(x) = y(x - dx) + dy (legacy coefficients: the same closed form as before)."""
    if isinstance(curve, LidCurve): return curve.shifted(dx, dy)
    a, b, c = curve
    return np.array([a, b - 2*a*dx, a*dx*dx - b*dx + c + dy])
def lid_coef(curve):
    """polynomial coefficients of a lid (a LidCurve's least-squares parabola), or None."""
    if curve is None: return None
    return curve.coef() if isinstance(curve, LidCurve) else np.asarray(curve, float)
def lid_from_points(pts, min_pts=3):
    """the hand-placed lid through the clicks, or None (fewer than min_pts clicks / degenerate)."""
    if len(pts) < min_pts: return None
    try: return LidCurve(pts)
    except Exception: return None

# ---- eyelid detectors ported from eyelid_trace.py / lash_improves_lid.py (the existing methods) ----
# The lid modes ('lid', 'lid+lash', 'contact') are He et al. 2009 eyelid localization, Sec. 2.3
# (Z. He, T. Tan, Z. Sun, X. Qiu, "Toward Accurate and Fast Iris Segmentation for Iris Biometrics",
# IEEE TPAMI 31(9):1670-1684; PDF in C:\Komisaruk_Lab\Studies\Iris Study\):
#   1 ROI around the iris  2 1-D horizontal rank filter, L=7, p=2 (lashes)  3 vertical edge, ONE point
#   per column  4 HISTOGRAM FILTER: shape similarity vs 3 lid models, keep points near the peak
#   5 least-squares parabola.  Step 4 was missing (RANSAC stood in); now implemented as in the paper.
def illum_view(gray,mode,sigma=10):
    """Display-only illumination views of a raw grey frame (never feeds a measurement).
    mode 1: smoothed brightness, false colour (turbo, 3-97 % stretch); 2: relative gradient arrows (toward brighter,
    colour = steepness) over the frame; 3: gradient strength heatmap. Pupil (<40) and glare (>235) are masked and filled
    by normalised convolution so they don't dominate the field."""
    g=gray.astype(np.float32)
    w=((cv2.GaussianBlur(g,(0,0),3)>=40)&(g<=235)).astype(np.float32)
    w=cv2.erode(w,np.ones((7,7),np.uint8))
    L=cv2.GaussianBlur(g*w,(0,0),sigma)/(cv2.GaussianBlur(w,(0,0),sigma)+1e-6)
    if mode==1:
        v=L[w>0.5]; lo,hi=(np.percentile(v,[3,97]) if v.size else (0,255))
        out=cv2.applyColorMap(np.clip((L-lo)/max(hi-lo,1)*255,0,255).astype(np.uint8),cv2.COLORMAP_TURBO)
        out[w<0.5]=(out[w<0.5]*0.35).astype(np.uint8)
        cv2.putText(out,"brightness map: blue dark -> red bright (sigma %d px)"%sigma,(20,30),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,255),2)
        return out
    gx=cv2.Sobel(L,cv2.CV_32F,1,0,ksize=5)/(L+1); gy=cv2.Sobel(L,cv2.CV_32F,0,1,ksize=5)/(L+1); mag=np.hypot(gx,gy)
    valid=cv2.erode(w,np.ones((2*int(sigma)+1,)*2,np.uint8))>0.5
    top=max(np.percentile(mag[valid],98) if valid.any() else 1.0,1e-6)
    if mode==3:
        out=cv2.applyColorMap(np.clip(mag/top*255,0,255).astype(np.uint8),cv2.COLORMAP_MAGMA); out[~valid]=(40,40,40)
        cv2.putText(out,"gradient strength (bright = steep brightness change)",(20,30),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,255),2)
        return out
    out=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR); step=max(30,int(3*sigma)); ln=0.85*step
    cm=cv2.applyColorMap(np.arange(256,dtype=np.uint8).reshape(-1,1),cv2.COLORMAP_AUTUMN)[:,0]
    for y in range(step//2,gray.shape[0],step):
        for x in range(step//2,gray.shape[1],step):
            if not valid[y,x] or mag[y,x]<=0: continue
            u,v=gx[y,x]/mag[y,x],gy[y,x]/mag[y,x]; c=tuple(int(k) for k in cm[255-int(min(mag[y,x]/top,1)*255)])
            cv2.arrowedLine(out,(int(x-u*ln/2),int(y-v*ln/2)),(int(x+u*ln/2),int(y+v*ln/2)),c,2,tipLength=0.35)
    cv2.putText(out,"gradient arrows: toward brighter, red = steep, yellow = gentle",(20,30),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,255),2)
    return out

EV_DARK=40     # pixels darker than this in BOTH frames (pupil interior) carry only sensor/compression noise
EV_ABS=6.0    # minimum absolute grey-level change for an event (dark/compression noise floor)
LOG_OFS=12.0  # grey-level offset before log (keeps the dark pupil / shadow noise from exploding)

def log_events(g,gprev,thr):
    """Event-camera emulation (Afshar et al., IEEE Sens J 2020; arXiv 2001.02060): ON/OFF where log brightness changed by > thr."""
    d=np.log(g.astype(np.float32)+LOG_OFS)-np.log(gprev.astype(np.float32)+LOG_OFS)
    d=cv2.GaussianBlur(d,(0,0),1.0)                  # 1 px blur against H.264 block/ringing noise
    a=cv2.GaussianBlur(g.astype(np.float32)-gprev.astype(np.float32),(0,0),1.0)
    big=np.abs(a)>=EV_ABS                            # dark-noise floor: also require an absolute change (grey levels)
    big&=np.maximum(cv2.GaussianBlur(g,(0,0),2),cv2.GaussianBlur(gprev,(0,0),2))>=EV_DARK   # inside the pupil in both frames: no events
    return (d>thr)&big, (d<-thr)&big

def event_view(g,gprev,thr,k):
    out=(cv2.cvtColor(g,cv2.COLOR_GRAY2BGR)*0.35).astype(np.uint8)
    if gprev is None or gprev.shape!=g.shape:
        cv2.putText(out,"delta events: frame -%d not in memory; step/play forward a few frames"%k,(20,30),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,255),2); return out
    on,off=log_events(g,gprev,thr); out[on]=(0,230,0); out[off]=(0,0,255)
    cv2.putText(out,"delta events vs %d frame(s) back, |dlog I|>%.2f & |dI|>=6: ON (brighter) green, OFF (darker) red; static lighting cancels; %d ON / %d OFF"
                %(k,thr,int(on.sum()),int(off.sum())),(20,30),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)
    return out

def timesurf_view(ts,pol,i,tau,g):
    """Exponentially decaying time surface (Afshar et al., Front Neurosci 2019; arXiv 1603.04223), signed by polarity."""
    out=(cv2.cvtColor(g,cv2.COLOR_GRAY2BGR)*0.25).astype(np.uint8)
    if ts is None or ts.shape!=g.shape:
        cv2.putText(out,"time surface: play forward to build it",(20,30),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,255),2); return out
    v=np.exp(-(i-ts)/float(tau)); v[ts<0]=0
    out[...,1]=np.maximum(out[...,1],(255*v*(pol>0)).astype(np.uint8)); out[...,2]=np.maximum(out[...,2],(255*v*(pol<0)).astype(np.uint8))
    cv2.putText(out,"time surface: brightness = how recently a pixel changed (decay %d frames); green brighter, red darker"%tau,(20,30),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)
    return out

def loggrad_view(g,sigma):
    """Spatial gradient of log brightness: an illumination field multiplies the image, so in log it adds and its slow
    gradient is small; reflectance edges (pupil margin) keep their RELATIVE contrast even inside the lid shadow."""
    L=np.log(cv2.GaussianBlur(g.astype(np.float32),(0,0),max(1.0,sigma/5.0))+LOG_OFS)
    gx=cv2.Sobel(L,cv2.CV_32F,1,0,ksize=3); gy=cv2.Sobel(L,cv2.CV_32F,0,1,ksize=3); m=np.hypot(gx,gy)
    out=cv2.applyColorMap(np.clip(m/np.percentile(m,99.5)*255,0,255).astype(np.uint8),cv2.COLORMAP_INFERNO)
    cv2.putText(out,"log-gradient: edge strength relative to local brightness (shadowed edges count as much as lit ones)",(20,30),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)
    return out

def _lash_suppress(band,L=7,p=2):
    """He 2009 step 2: 1-D horizontal rank-p filter. Each pixel becomes the p-th BRIGHTEST of the L pixels
    in its row window (Fig. 8a: 104 80 51 5 6 53 121 -> 104). Eyelashes are thin, near-vertical dark
    lines, so they vanish while the near-horizontal lid edge survives."""
    h=L//2; b=np.pad(band,((0,0),(h,h)),mode='edge'); w=band.shape[1]
    return np.sort(np.stack([b[:,i:i+w] for i in range(L)]),axis=0)[L-p]

# He 2009 step 4 models. The paper LEARNS three upper-lid models by clustering hand-labelled lids and does
# not publish them; these three are read off its Fig. 9a (columns -100..100 about the pupil centre, image
# rows), as the original eyelid_detection_test.py prototype did: M2 symmetric arc, M1/M3 tilted.
# Units: Fig. 9 units, 100 units = one iris radius. Lower lid: the paper uses three other learned models;
# here the upper models mirrored (assumption, not from the paper).
HE_MODELS=((0.0002,0.16),(0.001,0.0),(0.0002,-0.16))     # (curvature, tilt) per model, y grows DOWN
IRIS_PER_PUPIL=1.53   # fallback when the limbus isn't found: BN median limbus/pupil radius (2026-12-18)
HE_USER_TILTS=(-0.08,0.0,0.08)   # a user-given lid shape becomes 3 models: as drawn, and tilted +-0.08

def he_models(cx,Riris,upper=True,shape=None):
    """He models as pixel parabolas y = a*(x-cx)^2 + t*(x-cx) (offset free: step 4 finds it).
    shape=None: the three Fig. 9a models scaled by the iris radius (100 units = Riris).
    shape=(a,b,c) polynomial: the USER's lid shape (e.g. the manual lid), as drawn and tilted +-0.08,
    in pixels, so no scaling guess is involved."""
    sg=1.0 if upper else -1.0      # image y grows DOWN: upper lid y=+a*u^2 (top at centre), lower y=-a*u^2
    if shape is not None:
        a,b,_=shape; t0=2*a*cx+b
        return [(a if upper else -a, t0+dt) for dt in HE_USER_TILTS]
    s=max(Riris,1.0)/100.0
    return [(sg*A/s, T) for A,T in HE_MODELS]

HE08_LOWER_FLAT=0.5   # lower-lid arc vs upper: He 2008 Fig. 3a plots it clearly flatter (read off, ~half)

def he08_cne(xs,ys,cx,Riris,upper=True,keep=5.0,shape=None):
    """He et al. ICIP 2008 'curvature noise elimination' (Sec. 2; PDF in C:\\Komisaruk_Lab\\Studies\\Iris Study\\).
    ONE learned arc per lid (E_upper / E_lower, from 1000 hand-labelled CASIA images; plotted in Fig. 3a,
    not published) is subtracted from E_raw; what remains of a genuine lid is a STRAIGHT LINE of any tilt
    (the chord A-B between where the lid meets the iris-bounding lines l1,l2, Fig. 2c). A line Hough
    transform finds that line; only points on it are kept (Fig. 3b), then a parabola is fitted (Fig. 3c).
    Tilt is therefore free (the 2009 version approximates it with 3 tilted models).
    Arc: shape=(a,b,c) -> the user's lid curvature a (e.g. the manual lid); else the Fig. 9a M2 arc
    (0.001 per unit^2, 100 units = Riris). Returns (mask, slope)."""
    xs=np.asarray(xs,float); ys=np.asarray(ys,float)
    if len(xs)<15: return None,None
    s=max(Riris,1.0)/100.0; dx=xs-cx
    a=shape[0] if shape is not None else 0.001/s
    a=abs(a)*(1.0 if upper else -HE08_LOWER_FLAT)  # upper arcs up (y down: +a), lower arcs down & flatter
    r=ys-a*dx*dx                                   # E_raw - E_model: a straight line if genuine
    g=np.exp(-0.5*np.arange(-3,4)**2); g/=g.sum()
    K=np.arange(-0.6,0.6001,0.005)                  # line Hough: slope k, intercept b, votes in 1-unit bins
    Bm=(r[None,:]-K[:,None]*dx[None,:])/s           # all slopes at once (vectorized 2026-12-19; same bins/votes)
    st=np.floor(Bm.min(1))-1; nb=(np.ceil(Bm.max(1))+2-st-1).astype(int)          # bins: st+0..st+nb, width 1
    ii=np.minimum(np.floor(Bm-st[:,None]).astype(int),nb[:,None]-1)
    H=np.zeros((len(K),int(nb.max())+6)); np.add.at(H,(np.repeat(np.arange(len(K)),Bm.shape[1]),ii.ravel()),1.0)
    Hc=np.zeros_like(H)
    for t,gt in zip(range(-3,4),g): Hc[:,max(0,t):H.shape[1]+min(0,t)]+=gt*H[:,max(0,-t):H.shape[1]-max(0,t)]
    Hc[np.arange(H.shape[1])[None,:]>=nb[:,None]]=-1                               # outside each slope's bins
    j=np.argmax(Hc,1); hv=Hc[np.arange(len(K)),j]; kb=int(np.argmax(hv)); jb=j[kb]
    return np.abs(Bm[kb]-(st[kb]+jb+0.5))<=keep, K[kb]

def he_histogram_filter(xs,ys,cx,Riris,upper=True,keep=5.0,shape=None):
    """He 2009 step 4. For each model M_i, D_i = M_i - E_raw per column. If E_raw has M_i's shape, D_i is
    a horizontal line -> one sharp histogram peak; the model with the highest (Gaussian-smoothed) peak is
    the shape guess, and only points with D within +-keep units of that peak are kept (1 unit = Riris/100
    px, the Fig. 9 scale; also the histogram bin). Returns (mask, model index)."""
    xs=np.asarray(xs,float); ys=np.asarray(ys,float)
    if len(xs)<15: return None,None
    s=max(Riris,1.0)/100.0; dx=xs-cx
    g=np.exp(-0.5*np.arange(-3,4)**2); g/=g.sum(); best=None
    for k,(a,t) in enumerate(he_models(cx,Riris,upper,shape)):
        D=(a*dx*dx+t*dx-ys)/s
        bins=np.arange(np.floor(D.min())-1,np.ceil(D.max())+2,1.0)
        h=np.convolve(np.histogram(D,bins)[0].astype(float),g,mode='same'); j=int(np.argmax(h))
        if best is None or h[j]>best[0]: best=(h[j],k,0.5*(bins[j]+bins[j+1]),D)
    return np.abs(best[3]-best[2])<=keep, best[1]

def _ransac_batch(xs,ys,idx,cx,amax,smax,thr,amin=None):
    """Vectorized RANSAC core (2026-12-19 night): parabolas through the sampled triples (exact interpolation =
    np.polyfit on 3 points), the same priors and inlier rule; returns the inlier mask of the FIRST sample with the
    most inliers (the loops kept the first strict maximum), or (None, 0)."""
    X=xs[idx]; Yv=ys[idx]                                            # (n,3)
    V=np.stack([X*X,X,np.ones_like(X)],2)
    det=np.linalg.det(V); ok=np.abs(det)>1e-9
    C=np.zeros((len(idx),3)); C[ok]=np.linalg.solve(V[ok],Yv[ok][...,None])[...,0]
    good=ok&(np.abs(2*C[:,0]*cx+C[:,1])<=smax)
    good&=(np.abs(C[:,0])<=amax) if amin is None else ((C[:,0]>=amin)&(C[:,0]<=amax))
    if not good.any(): return None,0
    Cg=C[good]; R=np.abs(Cg[:,0:1]*xs[None,:]**2+Cg[:,1:2]*xs[None,:]+Cg[:,2:3]-ys[None,:])<thr
    cnt=R.sum(1); k=int(np.argmax(cnt))
    if cnt[k]<=0: return None,0
    return R[k],int(cnt[k])
def _fit_parabola_constrained(xs,ys,cx,amax=0.004,smax=0.45,thr=6.0,n=400):
    """RANSAC parabola with an anatomical shape PRIOR (the eyelid is a gently curved, near-horizontal
    arc): reject samples whose curvature |a| or whose tilt (slope at the eye center) is implausible.
    This is what makes the lid fit stable frame-to-frame instead of latching onto slanted lash edges."""
    xs=np.asarray(xs,float); ys=np.asarray(ys,float); N=len(xs)
    if N<15: return None
    rng=np.random.default_rng(0); idx=np.array([rng.choice(N,3,replace=False) for _ in range(n)])
    best,bc=_ransac_batch(xs,ys,idx,cx,amax,smax,thr)               # curvature + tilt priors, inlier count
    if best is None or bc<max(15,0.35*N): return None
    return np.polyfit(xs[best],ys[best],2)

def _eyeball_level(img,cx,cy,Rr):
    L=img[int(cy-25):int(cy+25), int(cx-1.45*Rr):int(cx-1.12*Rr)]
    R=img[int(cy-25):int(cy+25), int(cx+1.12*Rr):int(cx+1.45*Rr)]
    v=np.concatenate([L.ravel(),R.ravel()]) if L.size and R.size else img.ravel()
    return float(np.median(v))

def _med(a):
    """median of a small 1-D array, as np.median (mean of the two middle values), without its overhead"""
    t=a.dtype.type; b=sorted(a.tolist()); n=len(b); h=n//2
    return t(b[h]) if n%2 else (t(b[h-1])+t(b[h]))/t(2)
def slit_fit(img,cx,cy,Rr,run=4,frac=0.6):
    """Lash-base SLIT (lid-eyeball contact): per column walk UP from the pupil top; the first SUSTAINED
    dark run (the lash BAND, not a single lash) marks the slit at its bottom. Lands on the real lid
    margin, unlike 'contact' which takes the lowest edge just above the pupil. Constrained-parabola fit."""
    H,W=img.shape; sm=cv2.GaussianBlur(img,(5,5),0)
    T=frac*_eyeball_level(sm,cx,cy,Rr)
    ytop=int(max(1,cy-2.2*Rr)); ystart=int(cy-Rr-3); xs=[]; ys=[]
    x0,x1=int(max(0,cx-1.05*Rr)),int(min(W,cx+1.05*Rr))
    if ystart>ytop and x1>x0 and ystart-ytop>=run:
        # vectorized (same result as walking each column up from ystart): first run of `run` dark pixels
        D=(sm[ytop+1:ystart+1,x0:x1][::-1]<T).astype(np.int32)         # row k = image row ystart-k
        c=np.vstack([np.zeros((1,D.shape[1]),np.int32),np.cumsum(D,0)])
        hit=(c[run:]-c[:-run])>=run                                      # rows k..k+run-1 all dark
        has=hit.any(0); k=hit.argmax(0)+run-1
        xs=[int(v) for v in np.arange(x0,x1)[has]]; ys=[int(v) for v in (ystart-k+run)[has]]
    return _fit_parabola_constrained(xs,ys,cx,amax=0.006,smax=0.6)

def lid_fit(gray,cx,cy,Rr,upper=True,pick="strong",lash=False,thr=40,he=True,keep=5.0,info=None,ell=None,on_pupil=0.03,Riris=None,shape=None,he_ver="2008",limb=None,guide=None,topk=4,guide_dev=60):
    """He eyelid localization: ROI -> (lash) rank filter -> per-column Sobel-y edge (one point per column)
    -> noise elimination -> parabola. Noise elimination: he_ver='2008' = ICIP 2008 curvature noise
    elimination (one arc + line Hough, free tilt; default), '2009' = TPAMI 2009 histogram filter (3 models).
    pick='strong' = max gradient (lid margin); pick='contact' = LOWEST strong edge = the lid-eyeball slit
    closest to the eye. he=False = the old RANSAC fit (comparison only). limb=(lx,R): the limbus bounds the
    columns, as He's iris-bounding lines l1,l2 (2008 Fig. 2c). info receives raw/kept points, for display."""
    H,W=gray.shape
    if limb is not None: xlo,xhi=int(max(0,limb[0]-limb[1])),int(min(W,limb[0]+limb[1]))
    else: xlo,xhi=int(max(0,cx-1.3*Rr)),int(min(W,cx+1.3*Rr))
    if upper:
        # contact pick takes the LOWEST edge, so the band must stop ABOVE the pupil top (else it
        # lands inside the pupil); the strongest-edge pick can use the wider band down to cy-0.15Rr.
        rlo,rhi=0,int(cy-(0.95 if pick=="contact" else 0.15)*Rr)
    else:
        rlo,rhi=int(cy+0.15*Rr),H
    if rhi-rlo<10 or xhi-xlo<10: return None
    band=gray[rlo:rhi,xlo:xhi]
    if band.size==0: return None
    if lash: band=_lash_suppress(band)
    band=cv2.GaussianBlur(band,(5,5),0)
    sob=cv2.Sobel(band,cv2.CV_32F,0,1,ksize=5)        # +ve = dark-above / bright-below
    if pick=="contact": v=sob if upper else -sob       # lash-band bottom (our own rule, not He)
    else: v=-sob if upper else sob   # He polarity: lid SKIN (bright, lashes rank-filtered out) meets darker
                                     # iris/pupil. The old dark-above sign found the lash band TOP, 45 px off.
    if ell is not None and pick!="contact":
        # He localizes the pupil BEFORE the lids (Sec. 2.2 -> 2.3), so the pupil boundary is never lid
        # evidence. It has the same polarity as a lid edge, so blank the gradient ON the fitted pupil
        # ellipse (|s-1|<on_pupil) before the per-column pick; the column's next edge (the lid) can then
        # win. A lid covering the pupil cuts across INSIDE the ellipse, so it survives.
        ea,eb,ph=ell; yy,xx=np.mgrid[rlo:rhi,xlo:xhi].astype(np.float32); dx=xx-cx; dy=yy-cy
        s=np.sqrt(((dx*np.cos(ph)+dy*np.sin(ph))/ea)**2+((-dx*np.sin(ph)+dy*np.cos(ph))/eb)**2)
        v=np.where(np.abs(s-1.0)<on_pupil,0.0,v)
    jj=np.arange(v.shape[1])
    if pick=="contact":                                                # lowest strong edge = slit
        strong=v>thr; has=strong.any(0); last=v.shape[0]-1-np.argmax(strong[::-1],0)
        xs=list(xlo+jj[has]); ys=list(rlo+last[has])
    elif guide is not None:
        # (2026-12-20, Valentin) He's per-column CANDIDATES, picked by a guide line (SAM's upper lid): keep the
        # top-k edge peaks of each column, take the one closest to the guide (within guide_dev px). The lid's
        # shadow on the iris can be the STRONGEST edge (BN 07-06 L Scratch f531); the guide picks the lid edge.
        pk=np.zeros_like(v,bool); pk[1:-1]=(v[1:-1]>v[:-2])&(v[1:-1]>=v[2:])&(v[1:-1]>thr)
        xs=[];ys=[]; gy=np.polyval(guide,xlo+jj)-rlo
        for j in jj:
            r_=np.where(pk[:,j])[0]
            if not len(r_): continue
            r_=r_[np.argsort(v[r_,j])[::-1][:topk]]; d_=np.abs(r_-gy[j]); b_=int(np.argmin(d_))
            if d_[b_]<=guide_dev: xs.append(xlo+j); ys.append(rlo+r_[b_])
    else:                                                              # strongest edge = margin
        k=np.argmax(v,0); keep_=v[k,jj]>thr
        xs=list(xlo+jj[keep_]); ys=list(rlo+k[keep_])
    if not he: return _fit_parabola_constrained(xs,ys,cx)
    xs=np.asarray(xs,float); ys=np.asarray(ys,float)
    Ri=Riris if Riris else IRIS_PER_PUPIL*Rr
    if he_ver=="2009": m,model=he_histogram_filter(xs,ys,cx,Ri,upper,keep,shape)
    else: m,model=he08_cne(xs,ys,cx,Ri,upper,keep,shape)
    if m is None or m.sum()<15: return None
    if info is not None: info.update(raw=np.stack([xs,ys],1),kept=m,model=model)
    return np.polyfit(xs[m],ys[m],2)
def limbus_fit(gray,cx,cy,Rp,glint_th=200,rmin=1.2,rmax=2.6,sector=30,min_grad=1.0):
    """Limbus (iris -> sclera boundary), from limbus_prototype.py. Rays from the pupil centre, only in the
    LATERAL sectors (+-sector deg about horizontal: lids and lashes cover the iris top/bottom); on each ray
    the steepest dark->bright step (iris darker than sclera) between rmin and rmax pupil radii, glints
    ignored. Two near-vertical side arcs fix the horizontal centre and the radius but NOT the vertical
    centre (a free fit drifted ~150 px up onto lashes on BN), so the centre height is held at the pupil
    centre's: fit x^2+(y-cy)^2 = 2*lx*x + (R^2-lx^2), then refit after dropping outliers.
    Returns dict(lx,ly,R,pts,inl) or None. The limbus does not move with the iris muscles, so its radius
    is the eye's fixed scale (and, once its vertical centre is measured, the gaze reference)."""
    H,W=gray.shape; gb=cv2.GaussianBlur(gray,(0,0),2.5).astype(np.float32)
    angs=np.radians(np.r_[np.arange(-sector,sector+1,1.0),np.arange(180-sector,180+sector+1,1.0)])
    rr=np.arange(rmin*Rp,rmax*Rp,1.0); pts=[]
    for a in angs:
        xs=cx+rr*np.cos(a); ys=cy+rr*np.sin(a); ok=(xs>=1)&(xs<W-1)&(ys>=1)&(ys<H-1)
        if ok.sum()<20: continue
        xi=np.rint(xs[ok]).astype(int); yi=np.rint(ys[ok]).astype(int); v=_bil(gb,xs[ok],ys[ok])   # bilinear (fix 2026-12-23)
        gr=np.gradient(v); gr[(gray[yi,xi]>glint_th)|(np.r_[gray[yi,xi][1:],0]>glint_th)]=0
        if gr.max()<min_grad: continue
        # FIRST strong step outward (>= half the ray's max), not the strongest: the limbus is the first big
        # dark->bright step out of the iris; lashes/lid edges lie FURTHER out and are often stronger.
        strong=np.where(gr>=max(0.5*gr.max(),min_grad))[0]; k=int(strong[0])
        while k+1<len(gr) and gr[k+1]>gr[k]: k+=1       # climb to that step's own peak
        pts.append((xs[ok][k],ys[ok][k]))
    if len(pts)<20: return None
    P=np.array(pts,float); inl=np.ones(len(P),bool)
    ly=cy
    for _ in range(3):                                 # circle with centre height = pupil's; reject outliers
        A=np.c_[2*P[inl,0],np.ones(inl.sum())]; b=P[inl,0]**2+(P[inl,1]-ly)**2
        (lx,c),*_=np.linalg.lstsq(A,b,rcond=None); R=np.sqrt(max(c+lx*lx,1.0))
        res=np.abs(np.hypot(P[:,0]-lx,P[:,1]-ly)-R); inl=res<max(2.5*np.median(res[inl]),3.0)
        if inl.sum()<15: return None
    side=np.sign(P[inl,0]-lx)
    if min((side<0).sum(),(side>0).sum())<5: return None   # need BOTH side arcs, else R is unconstrained
    return dict(lx=float(lx),ly=float(ly),R=float(R),pts=P,inl=inl)

SCALE=0.25; NANG=360
# Unity eye model overlay (Plan 2): settings keys in the record, restored with these defaults (all OFF)
MODEL_KEYS=("model_shadow_show","model_glint_mask_show","model_apply","model_excl_below_pct","model_undo_below_pct",
            "model_ambient","model_lut_version")
MODEL_DEFAULTS=dict(model_shadow_show=False,model_glint_mask_show=False,model_apply=False,model_excl_below_pct=40,
                    model_undo_below_pct=98,model_ambient=-1.0,model_lut_version=None)   # ambient -1 = the session's value

def detect_stuck_pixels(path,n_sample=40,dev_thr=28,std_thr=10):
    """Find HOT (stuck-bright) and DEAD (stuck-dark) sensor pixels: sample frames over time, a stuck
    pixel is a persistent spatial outlier (|value - local median| large) with near-zero temporal
    variation. Returns (hot_yx, dead_yx). These are hardware faults with no signal -> safe to repair."""
    cap=cv2.VideoCapture(path); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx=np.linspace(max(0,int(n*0.05)),max(1,int(n*0.85)),n_sample).astype(int); fr=[]
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(i)); ok,f=cap.read()
        if ok: fr.append(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY))
    cap.release()
    if len(fr)<8: return np.zeros((0,2),int),np.zeros((0,2),int)
    st=np.stack(fr).astype(np.float32); med=np.median(st,axis=0); std=st.std(axis=0)
    sp=cv2.medianBlur(med.astype(np.uint8),5).astype(np.float32); dev=med-sp
    hot=np.argwhere((dev>dev_thr)&(std<std_thr)); dead=np.argwhere((dev<-dev_thr)&(std<std_thr))
    return hot.astype(int), dead.astype(int)

def flatten_illum(gray,cx,cy,ax,ang,glint_th,strength,f=0.25,scope="global",depth_scale=200,manual_up=None):
    """Flat-field illumination correction: estimate the smooth lighting across the eye with the pupil
    and glints removed, then divide it out. Eyelid SHADOW (too dark) is lifted and the GLARE halo
    (too light) is tamed, so ONE dark-offset threshold reads the same everywhere. Pupil stays dark
    (low reflectance survives the divide). scope='global' corrects the whole frame; scope='band'
    applies the lift ONLY to the superior shadow band (between the lid and the pupil), leaving the
    rest of the image untouched. Done at low res (fast); nothing is fabricated on the pupil."""
    H,Wd=gray.shape; Rr=max(ax)/2
    gs=cv2.resize(gray,None,fx=f,fy=f,interpolation=cv2.INTER_AREA)
    pm=np.zeros(gs.shape,np.uint8)
    cv2.ellipse(pm,(int(cx*f),int(cy*f)),(int((ax[0]/2+18)*f),int((ax[1]/2+18)*f)),ang,0,360,255,-1)
    _,gm=cv2.threshold(gs,max(glint_th-10,0),255,cv2.THRESH_BINARY); gm=cv2.dilate(gm,np.ones((5,5),np.uint8))
    mask=cv2.bitwise_or(pm,gm); inp=cv2.inpaint(gs,mask,7,cv2.INPAINT_TELEA)
    Ls=cv2.GaussianBlur(inp.astype(np.float32),(0,0),max(Rr*f*0.6,6))
    L=cv2.resize(Ls,(Wd,H),interpolation=cv2.INTER_LINEAR); target=float(np.median(L))
    delta=gray.astype(np.float32)*(target/(L+1.0))-gray.astype(np.float32)
    a=ax[0]/2.0; b=ax[1]/2.0
    if scope=="band":                                  # lift the whole superior arch
        m=np.zeros((H,Wd),np.float32)
        cv2.ellipse(m,(int(cx),int(cy)),(int(a*1.7),int(b*1.7)),ang,0,360,1.0,-1)
        cv2.ellipse(m,(int(cx),int(cy)),(int(a*1.03),int(b*1.03)),ang,0,360,0.0,-1)
        m[int(cy):,:]=0; m=cv2.GaussianBlur(m,(0,0),max(b*0.08,3)); delta=delta*m
    elif scope=="shadow":                              # SLIT-anchored shadow correction (brighten-only)
        up=manual_up if manual_up is not None else slit_fit(gray,cx,cy,max(a,b))   # manual lid wins
        eb=_eyeball_level(cv2.GaussianBlur(gray,(5,5),0),cx,cy,max(a,b))   # unshadowed iris reference
        m=np.zeros((H,Wd),np.uint8); xlo,xhi=int(max(0,cx-1.1*a)),int(min(Wd,cx+1.1*a))
        slitY=np.full(Wd,-1,int)
        if up is not None:
            for x in range(xlo,xhi):
                ys=int(lid_eval(up,x))
                if 0<=ys<int(cy): m[ys:int(cy),x]=1; slitY[x]=ys   # crescent: slit -> pupil-center level
        else:
            cv2.ellipse(m,(int(cx),int(cy)),(int(a*1.7),int(b*1.7)),ang,180,360,1,-1)
        cv2.ellipse(m,(int(cx),int(cy)),(int(a*1.02),int(b*1.02)),ang,0,360,0,-1)   # keep off the pupil
        mf=cv2.GaussianBlur(m.astype(np.float32),(0,0),max(b*0.05,3))
        for x in np.where(slitY>=0)[0]: mf[:slitY[x],x]=0          # hard cut: nothing ABOVE the slit
        # lift each shadowed pixel toward the iris level -> corrects the WHOLE shadow across the slit,
        # strongest where it is darkest (a natural gradient), brighten-only.
        delta=np.maximum(0.0, eb-gray.astype(np.float32))*mf
    elif scope=="model":                               # PHYSICS MODEL: lid edge + light direction (from the glint)
        # The lid margin (slit) is a raised edge; a directional IR source casts its shadow onto the
        # spherical iris. The cast shadow is SHALLOW on the side toward the light and LONG on the grazing
        # (anti-light) side. We read the light direction from the corneal glint, then model the shadow
        # depth per column growing toward the anti-light side -- so we can fill it even where the pupil
        # hides the shadow's lower end (which direct measurement cannot).
        up=manual_up if manual_up is not None else slit_fit(gray,cx,cy,max(a,b))   # manual lid wins
        eb=_eyeball_level(cv2.GaussianBlur(gray,(5,5),0),cx,cy,max(a,b))
        _,gm2=cv2.threshold(gray,max(glint_th,200),255,cv2.THRESH_BINARY); ysg,xsg=np.where(gm2>0)
        sgn=1.0 if (not xsg.size or xsg.mean()>=cx) else -1.0   # light side (+x=right by default)
        m=np.zeros((H,Wd),np.float32); xlo,xhi=int(max(0,cx-1.1*a)),int(min(Wd,cx+1.1*a)); R=max(a,b)
        slitY=np.full(Wd,-1,int)
        if up is not None:
            for x in range(xlo,xhi):
                ys=int(lid_eval(up,x))
                if not (0<=ys<int(cy)): continue
                slitY[x]=ys
                t=np.clip((cx-x)*sgn/(1.3*R),0.0,1.0)          # 0 toward light, 1 on the grazing side
                depth=int(depth_scale*(0.12+0.88*t))           # grazing side gets the long shadow
                ye=min(int(cy),ys+max(depth,1))
                yy=np.arange(ys,ye); m[ys:ye,x]=1.0-(yy-ys)/max(depth,1)   # penumbra: strong at lid, fading down
        cv2.ellipse(m,(int(cx),int(cy)),(int(a*1.02),int(b*1.02)),ang,0,360,0.0,-1)
        mf=cv2.GaussianBlur(m,(0,0),max(b*0.03,2))
        for x in np.where(slitY>=0)[0]: mf[:slitY[x],x]=0       # hard cut: NOTHING above the (manual) slit
        delta=np.maximum(0.0, eb-gray.astype(np.float32))*mf
    return np.clip(gray.astype(np.float32)+strength*delta,0,255).astype(np.uint8)

def _bil(a,X,Y):
    """Bilinear sample of image a at float positions (X,Y) (2026-12-23 sampling fix: replaces truncation, which put every
    edge sample on average (-0.5,-0.5) px off its point = a constant ~0.7 px down-right one-lobe bias; FINALFIX/RESULTS.md)."""
    x0=np.floor(X).astype(int); y0=np.floor(Y).astype(int); fx=X-x0; fy=Y-y0
    x1=np.minimum(x0+1,a.shape[1]-1); y1=np.minimum(y0+1,a.shape[0]-1)
    return (a[y0,x0]*(1-fx)*(1-fy)+a[y0,x1]*fx*(1-fy)+a[y1,x0]*(1-fx)*fy+a[y1,x1]*fx*fy).astype(np.float32)

def grad_edge_boundary(img,cx,cy,A,B,phi,glint_th=200,win=28,min_grad=1.5,nang=360,log=False):
    """Gradient/edge boundary: along each radial ray, in a narrow band around the fitted ellipse radius,
    take the steepest dark->bright transition (sub-pixel). Independent of any brightness THRESHOLD (so the
    non-circularity does not depend on dark-offset), and it steps over a glint's bright core to the true
    edge. Returns pts and a per-point low-gradient 'miss' (edge too weak -> unreliable)."""
    H,W=img.shape; blur=cv2.GaussianBlur(img,(0,0),1.5).astype(np.float32)
    if log:   # 'log-gradient' (2026-12-21, after Afshar's log front end): edge strength RELATIVE to local brightness, so a
              # pupil edge inside the lid shadow is as strong as a lit one. min_grad is then in log units/px (x100 ~ %/px).
        blur=np.log(blur+LOG_OFS)*100.0
    # rays at HALF-degree angles (fix 2026-12-19 night): at whole degrees float rounding put ~45 of 360 points into the
    # neighbouring 1-degree bin of radius_profile, leaving 45 bins empty (the "comb" in the gradient coverage)
    angs=np.linspace(0,2*np.pi,nang,endpoint=False)+np.pi/nang
    rho=1.0/np.sqrt((np.cos(angs-phi)/A)**2+(np.sin(angs-phi)/B)**2)
    lens=np.array([len(np.arange(r0-win,r0+win)) for r0 in rho])    # np.arange length varies by 1 with rounding
    out_p=np.zeros((nang,2)); out_m=np.zeros(nang,bool); done=np.zeros(nang,bool)
    for n_ in np.unique(lens):                         # vectorized per ray length (2026-12-19; identical maths)
        sel=np.where(lens==n_)[0]; RS=rho[sel,None]-win+np.arange(n_)[None,:]
        XS=cx+RS*np.cos(angs[sel])[:,None]; YS=cy+RS*np.sin(angs[sel])[:,None]
        inb=((XS>=1)&(XS<W-1)&(YS>=1)&(YS<H-1)).all(1)
        if not inb.any() or n_<3: continue
        sel=sel[inb]; RS=RS[inb]; XS=XS[inb]; YS=YS[inb]
        XI=np.rint(XS).astype(int); YI=np.rint(YS).astype(int); GR=np.gradient(_bil(blur,XS,YS),axis=1); GR[img[YI,XI]>glint_th]=0   # bilinear (fix 2026-12-23)
        K=np.argmax(GR,1); r_=np.arange(len(sel)); gk=GR[r_,K]; weak=gk<min_grad
        inner=(K>0)&(K<n_-1); Km=np.clip(K-1,0,n_-1); Kp=np.clip(K+1,0,n_-1)
        den=GR[r_,Km]-2*gk+GR[r_,Kp]; big=np.abs(den)>1e-6
        d=np.where(big,0.5*(GR[r_,Km]-GR[r_,Kp])/np.where(big,den,1.0),0.0)
        rstar=np.where(weak|~inner,RS[r_,K],RS[r_,K]+d)
        out_p[sel]=np.stack([cx+rstar*np.cos(angs[sel]),cy+rstar*np.sin(angs[sel])],1); out_m[sel]=weak; done[sel]=True
    if done.all(): return out_p.astype(float), out_m
    pts=[]; gm=[]
    for th in angs:
        rho=1.0/np.sqrt((np.cos(th-phi)/A)**2+(np.sin(th-phi)/B)**2)
        rs=np.arange(rho-win,rho+win); xs=cx+rs*np.cos(th); ys=cy+rs*np.sin(th)
        ok=(xs>=1)&(xs<W-1)&(ys>=1)&(ys<H-1)
        if ok.sum()<8: continue
        xi=np.rint(xs[ok]).astype(int); yi=np.rint(ys[ok]).astype(int); rr=rs[ok]
        gr=np.gradient(_bil(blur,xs[ok],ys[ok])); gr[img[yi,xi]>glint_th]=0        # ignore glint core; bilinear (fix 2026-12-23)
        k=int(np.argmax(gr))
        if gr[k]<min_grad: pts.append((cx+rr[k]*np.cos(th),cy+rr[k]*np.sin(th))); gm.append(True); continue
        if 0<k<len(gr)-1:
            den=gr[k-1]-2*gr[k]+gr[k+1]; d=0.5*(gr[k-1]-gr[k+1])/den if abs(den)>1e-6 else 0.0; rstar=rr[k]+d
        else: rstar=rr[k]
        pts.append((cx+rstar*np.cos(th),cy+rstar*np.sin(th))); gm.append(False)
    return np.array(pts,float), np.array(gm,bool)

REL_DOUBT,REL_BAD=2.0,3.0   # expected error (px) of an edge point: doubtful / unreliable (edge_reliability.py)
def analyze(gray, det, dark_off, glint_th, glare_pad=3, lid_mode="edge", reject_pct=8, flatten=False, flat_strength=1.0, manual_up=None, flat_scope="global", conf_thr=35, depth_scale=200, boundary="gradient", track_manual=False, track_base=0.0, grad_win=28, grad_min=1.5, limbus=True, he_shape=None, he_ver="2008", center="detector", compare=False, spike_px=6.0, lid_band=6.0, min_conf=0.55, prev_el=None, limbus_cal=None, shape_corr=None, lower="auto", manual_lo=None, defects=None, defect_pad=6, sam_up=None, illum=None, glint_pred=None, model_ambient=0.0, model_undo_below=0.98, rel_max=None):
    raw=gray                                       # keep the ORIGINAL (pre-flatten) for confidence scoring
    sm=cv2.resize(gray,None,fx=SCALE,fy=SCALE,interpolation=cv2.INTER_AREA)
    r=det.detect(sm); el=r.get('ellipse',{}); conf=r.get('confidence',0)
    o=dict(ok=False,conf=conf,img=gray)
    # Detector2D is only the LOCATOR (our boundary methods measure the edge). It fails outright (conf 0) on ~10%
    # of open-eye BN frames and its confidence depends on the frames it saw before (stateful). So when it fails
    # or is unsure, reuse the last good ellipse from a few frames ago (prev_el; the pupil barely moves in
    # 1/30 s) and judge the frame by OUR boundary QC below instead.
    good=(conf>=min_conf and el and 'center' in el and min(el.get('axes',(0,0)))/SCALE>=20)
    o['lowconf']=conf<0.55; o['locator']='detector'
    if good:
        cx,cy=[c/SCALE for c in el['center']]; ax=[a/SCALE for a in el['axes']]; ang=el['angle']
    elif prev_el is not None:
        (cx,cy),ax,ang=prev_el[0],list(prev_el[1]),prev_el[2]; o['locator']='carried'
    else: return o
    o['ellipse']=((cx,cy),tuple(ax),ang)
    # manual lid TRACKING: the curve sits EXACTLY on the user's clicks on the frame they drew it, and only
    # moves as the eyelid moves AWAY from there. So we track the CHANGE in lash-base since the click frame:
    # applied offset = (current slit-vs-manual) - baseline(at click frame). o['track_off'] feeds the baseline.
    mu=manual_up
    if manual_up is not None and track_manual:
        auto=slit_fit(gray,cx,cy,max(ax)/2)
        if auto is not None:
            xs=np.linspace(cx-max(ax)/2,cx+max(ax)/2,40)
            off=float(np.median(np.polyval(auto,xs)-lid_eval(manual_up,xs)))
            o['track_off']=off
            if isinstance(manual_up,LidCurve): mu=manual_up.shifted(0.0,off-track_base)
            else: mu=np.array(manual_up,float).copy(); mu[2]+=(off-track_base)   # relative to the click frame (0 there)
    if flatten:                                   # lift shadow / tame glare so the dark-offset reads evenly
        gray=flatten_illum(gray,cx,cy,ax,ang,glint_th,flat_strength,scope=flat_scope,depth_scale=depth_scale,manual_up=mu)
        sm=cv2.resize(gray,None,fx=SCALE,fy=SCALE,interpolation=cv2.INTER_AREA)
        r2=det.detect(sm); el2=r2.get('ellipse')
        if el2 and r2.get('confidence',0)>=max(0.5,min_conf) and min(el2.get('axes',(0,0)))/SCALE>=20:   # re-fit on the corrected frame
            el=el2; conf=r2['confidence']; cx,cy=[c/SCALE for c in el['center']]; ax=[a/SCALE for a in el['axes']]; ang=el['angle']
            o['locator']='detector'; o['ellipse']=((cx,cy),tuple(ax),ang)
        o['conf']=conf
    o['img']=gray; Rr=max(ax)/2
    # Unity eye model (Plan 2): with illum, the boundary runs on the UNDONE image (A + (I - A)/f where the predicted lid
    # shadow factor f is in [exclude, undo) ); points where illum is NaN (f < exclude) are MISSING (model_excl)
    gb_=gray
    if illum is not None:
        from eyemodel.shadow_overlay import undo_image as _undo
        gb_=np.clip(np.round(_undo(gray,illum,model_ambient,model_undo_below)),0,255).astype(np.uint8)
    def _bound(method):
        """Boundary points by one method -> (pts, weak-edge mask, clean flag) or None."""
        if method=="shadow-proof":                  # local half level per ray (edge_shadow_proof.py)
            import edge_shadow_proof as _SP
            return (*_SP.edge(gb_,cx,cy,ax[0]/2.0,ax[1]/2.0,np.radians(ang),glint_th=glint_th),True)
        if method in ("gradient","log-gradient"):   # edge-based boundary (no brightness threshold)
            p_,g_=grad_edge_boundary(gb_,cx,cy,ax[0]/2.0,ax[1]/2.0,np.radians(ang),glint_th=glint_th,win=int(grad_win),
                                     min_grad=grad_min,log=(method=="log-gradient"))
            return None if len(p_)<30 else (p_,g_,True)
        c_,dark=contour(gb_,cx,cy,ax,ang,dark_offset=dark_off,glint_thresh=glint_th)   # intensity/threshold
        if c_ is None or len(c_)<50: return None
        p_=c_.reshape(-1,2).astype(float)
        return p_,np.zeros(len(p_),bool),valid(gb_,c_,dark)   # clean = quality FLAG, not a gate
    B=_bound(boundary)
    if B is None: return o
    pts,gm,clean=B
    # glare = no data: a boundary point sitting on/next to a bright glint is occluded -> MISSING.
    # glare_pad px of dilation sets how far from a glint counts; the clean edge away from glints stays valid.
    _,gl=cv2.threshold(gray,glint_th,255,cv2.THRESH_BINARY)
    k=int(glare_pad)+2       # +2 base so the dark undershoot RING around a glint (compression ringing) is covered
    gl=cv2.dilate(gl,np.ones((2*k+1,2*k+1),np.uint8))
    # stuck (hot/dead) sensor pixels (2026-12-20, Valentin): video compression smears each one into a small blob,
    # which the edge methods read as edge. Edge points within defect_pad px of a known defect are MISSING, like glare
    # (no pixel values are changed). defects = (row, col) pairs from the calibration pass.
    if defects is not None and len(defects):
        dm=np.zeros_like(gl); dd=np.asarray(defects,int); ok_=(dd[:,0]>=0)&(dd[:,0]<gl.shape[0])&(dd[:,1]>=0)&(dd[:,1]<gl.shape[1])
        dm[dd[ok_,0],dd[ok_,1]]=255; dm=cv2.dilate(dm,np.ones((2*int(defect_pad)+1,2*int(defect_pad)+1),np.uint8)); gl=cv2.bitwise_or(gl,dm)
    if glint_pred is not None:                           # model-predicted glints (Plan 2): OR-ed into the glare mask
        gl=cv2.bitwise_or(gl,((np.asarray(glint_pred)>0)*255).astype(np.uint8))
    o['glmask']=gl                                       # shown in the right pane (what is ruled out)
    # ---- limbus (on the RAW frame): the eye's fixed scale; sets He's model scale ----
    if limbus and limbus_cal is not None and np.isfinite(limbus_cal[0]):   # calibrated (calib_pass): pooled + eye shift
        L=dict(lx=float(limbus_cal[0]),ly=float(limbus_cal[1]),R=float(limbus_cal[2]),pts=np.zeros((0,2)),inl=np.zeros(0,bool),calibrated=True)
    elif limbus and limbus_cal is not None:
        # calibrated recording, but this frame is outside a good segment: the limbus is RIGID, so never show a
        # per-frame fit that changes size; keep only the recording radius (for scale), no circle
        L=None; o['limbus_R_rec']=float(limbus_cal[2])
    else:
        L=limbus_fit(raw,cx,cy,Rr,glint_th) if limbus else None
    if L is None and o.get('limbus_R_rec'): Riris_fallback=o['limbus_R_rec']
    else: Riris_fallback=None
    o['limbus']=L; Riris=L['R'] if L is not None else Riris_fallback
    # ---- eyelid curves: selectable methods, tracked per frame (test live) ----
    up=lo=None
    if mu is not None:           # human-placed lid curve (optionally tracked) OVERRIDES the auto fit
        up=mu; o['mu']=mu
    elif lid_mode=="shadow":     # upper-lid SHADOW bleeds the dark region up; reject superior bulge past the ellipse
        up=lid(gray,cx,cy,Rr,True)                       # reference line only
    elif lid_mode=="slit":       # lash-base lid-eyeball contact (recommended)
        up=slit_fit(gray,cx,cy,Rr)
    elif lid_mode in ("lid","lid+lash","contact","margin","lid+lash+sam"):   # He 2008/2009 eyelid localization (see lid_fit)
        lash=lid_mode in ("lid+lash","lid+lash+sam"); pick="contact" if lid_mode=="contact" else "strong"
        ell=(ax[0]/2.0,ax[1]/2.0,np.radians(ang))       # the pupil, localized first, is not lid evidence
        lb=(L['lx'],L['R']) if L is not None else None
        up=lid_fit(gray,cx,cy,Rr,True,pick,lash,ell=ell,Riris=Riris,shape=he_shape,he_ver=he_ver,limb=lb,
                   guide=sam_up if lid_mode=="lid+lash+sam" else None)
        lo=lid_fit(gray,cx,cy,Rr,False,"strong",lash,ell=ell,Riris=Riris,shape=he_shape,he_ver=he_ver,limb=lb)
        if lid_mode=="margin":
            # 'margin' (2026-12-19): He's line = TOP of the dark lid band; Valentin traces the dark lid-margin LINE just
            # below it. Per column take the darkest row 8 px above .. 40 px below He's line, robust parabola.
            # Benchmark vs his 33 hand-drawn lids: median 4.5 px (He 11.2, slit 55); see LID_BENCH. Falls back to He.
            import lid_margin as _LM
            cm,_n=_LM.refine_valley(gray,up,cx,cy,Rr)
            if cm is not None: up=cm
            # + the pupil's flat top when the lid crosses it (circle fit to the lid-free lower half; points > 6 px
            # inside it on top follow the lid): the lid = the lower of the two cues. Occlusion disagreement with the
            # hand-drawn lids where the lid crosses the pupil: mean 5.1 % of edge points (He 8.3 %, slit 21 %).
            cc,_n=_LM.pupil_cut(pts,cx,cy,Rr,min_deficit=6.0)
            up=_LM.combine(up,cc,cx,half_width=0.5*Rr)   # shift the curved line, never swap in a straight one (2026-12-20)
    # LOWER lid (2026-12-20): 'auto' = He's lower lid (only computed in the He/margin modes), 'off' = none,
    # a hand-placed lower lid (LidCurve through the clicks, or coefficients e.g. from SAM) overrides both
    if manual_lo is not None: lo=manual_lo if isinstance(manual_lo,LidCurve) else np.asarray(manual_lo,float)
    elif lower=="off": lo=None
    def _occluded(p_,g_):
        """MISSING mask for any boundary: glare, weak edge (gradient), and the eyelids above/below."""
        xi=np.clip(np.rint(p_[:,0]).astype(int),0,gray.shape[1]-1); yi=np.clip(np.rint(p_[:,1]).astype(int),0,gray.shape[0]-1)   # nearest pixel (fix 2026-12-23)
        m_=(gl[yi,xi]>0)|g_
        if illum is not None: m_|=np.isnan(illum[yi,xi])       # model: too little light to undo -> MISSING
        # (2026-12-20) the RAY, not only the point: a glint inside the pupil near the edge makes the search stop at
        # its halo, just outside the mask (BN 07-06 L Scratch f530, nasal 10-25 deg: points ran along the mask
        # outline). A point is missing if its ray crosses the glare mask between 0.6 r and r + 6 px.
        if len(p_):
            vx=p_[:,0]-cx; vy=p_[:,1]-cy; rr_=np.hypot(vx,vy)+1e-9; ux=vx/rr_; uy=vy/rr_
            fr=np.linspace(0.6,1.0,17)[None,:]*rr_[:,None]; fr=np.concatenate([fr,rr_[:,None]+np.arange(1,7)[None,:]],1)
            sx=np.clip(np.rint(cx+ux[:,None]*fr).astype(int),0,gray.shape[1]-1); sy=np.clip(np.rint(cy+uy[:,None]*fr).astype(int),0,gray.shape[0]-1)
            m_|=(gl[sy,sx]>0).any(1)
        if mu is None and lid_mode=="shadow":
            ddx=p_[:,0]-cx; ddy=p_[:,1]-cy; a2=max(ax[0]/2.0,1); b2=max(ax[1]/2.0,1); th_=np.radians(ang)
            s_=np.sqrt(((ddx*np.cos(th_)+ddy*np.sin(th_))/a2)**2+((-ddx*np.sin(th_)+ddy*np.cos(th_))/b2)**2)
            m_|=(ddy<-0.25*Rr)&(s_>1.0+reject_pct/100.0)   # superior bulge past the ellipse = lid shadow
        else:
            # above the upper lid / below the lower lid = occluded (red). lid_band px: where the lid covers the
            # pupil, the dark region's outline IS the lid edge, so points ALONG the lid line (within the band)
            # are lid, not pupil boundary (BN f318: 75 intensity points ran along it); also absorbs lid-line error
            if up is not None: m_|=p_[:,1]<lid_eval(up,p_[:,0])+lid_band
            if lo is not None: m_|=p_[:,1]>lid_eval(lo,p_[:,0])-lid_band
        return m_
    def _spikes(p_,m_):
        """Isolated radial SPIKES among the valid points: |r - median r of valid neighbours within +-6 deg| >
        max(spike_px, 4*robust scatter). A real boundary is smooth over a few degrees; a 20 px jump over 3 deg
        is the edge search grabbing something else (e.g. a glint's halo just outside the glare mask, BN f7)."""
        sp=np.zeros(len(p_),bool)
        if spike_px<=0 or (~m_).sum()<20: return sp
        th=np.degrees(np.arctan2(p_[:,1]-cy,p_[:,0]-cx))%360; r=np.hypot(p_[:,0]-cx,p_[:,1]-cy)
        v=np.where(~m_)[0]; tv=th[v]; rv=r[v]; dev=np.zeros(len(v))
        # sorted-angle windows (same neighbours as |d|<=6 deg, d>0) instead of comparing every pair
        o_=np.argsort(tv,kind='stable'); ts=tv[o_]; rs=rv[o_]
        t64=ts.astype(np.float64); te=np.concatenate([t64-360,t64,t64+360])      # window search only (generous)
        to=np.concatenate([ts,ts,ts]); re_=np.concatenate([rs,rs,rs])             # original values for the exact test
        lo=np.searchsorted(te,tv.astype(np.float64)-6.01,'left'); hi=np.searchsorted(te,tv.astype(np.float64)+6.01,'right')
        for j in range(len(v)):
            d=np.abs(((to[lo[j]:hi[j]]-tv[j]+180)%360)-180); w=re_[lo[j]:hi[j]][(d<=6.0)&(d>0)]   # same arithmetic as before
            dev[j]=rv[j]-_med(w) if len(w)>=3 else 0.0
        tol=max(spike_px,4*1.4826*np.median(np.abs(dev)))
        sp[v[np.abs(dev)>tol]]=True
        return sp
    miss=_occluded(pts,gm); spk=_spikes(pts,miss); miss=miss|spk; o['spike']=spk
    if rel_max is not None:                              # edge reliability (2026-12-28): leave out points expected to be off by > rel_max px
        import edge_reliability as _ER
        B2_=_bound("intensity" if boundary=="gradient" else "gradient"); a2_=None
        if B2_ is not None: a2_=dict(pts=B2_[0],miss=_occluded(B2_[0],B2_[1]))
        ex_=_ER.expected_px(raw,dict(pts=pts,miss=miss,cx=cx,cy=cy,up=up,alt=a2_,method=boundary),lid_eval)
        if ex_ is not None:
            o['rel_drop']=(ex_>float(rel_max))&~miss; miss=miss|o['rel_drop']
            t_=(np.degrees(np.arctan2(pts[:,1]-cy,pts[:,0]-cx))%360).astype(int)%360; o['_rel_bins']=np.zeros(360,bool); o['_rel_bins'][t_[o['rel_drop']]]=True
            o['rel_px']=ex_
    if illum is not None:
        o['model_excl']=np.isnan(illum[np.clip(np.rint(pts[:,1]).astype(int),0,gray.shape[0]-1),np.clip(np.rint(pts[:,0]).astype(int),0,gray.shape[1]-1)])
    # ---- viewing-angle (gaze/camera obliquity) correction from the 3D eye model: a circle seen at angle a is
    # squashed by cos(a) along the tilt direction u in the image; stretch the boundary back along u by 1/cos
    # about the detector centre. Removes the viewing-angle oval; real shape (k>=3) is kept. Shape measures
    # (centre fits, r(theta), non-circularity, diameter) use the CORRECTED points; drawing stays in the image.
    det_c=(cx,cy)
    if shape_corr is not None:
        u=np.array(shape_corr[:2],float); kk=1.0/max(float(shape_corr[2]),0.3)-1.0
        fwd=lambda P:(lambda V:np.asarray(P,float)+kk*(V@u)[:,None]*u)(np.asarray(P,float).reshape(-1,2)-det_c)
        inv=lambda P:(lambda V:np.asarray(P,float)-(kk/(1+kk))*(V@u)[:,None]*u)(np.asarray(P,float).reshape(-1,2)-det_c)
        o['shape_corr']=(u[0],u[1],float(shape_corr[2])); o['to_img']=inv; o['to_corr']=fwd
    else:
        fwd=inv=lambda P:np.asarray(P,float).reshape(-1,2)
    ptsC=fwd(pts)
    # ---- centre: every method computed on the VALID points (compare them); the chosen one is used ----
    ctrs=pupil_centers(ptsC[~miss],det_c,ax,ang)
    o['centers']={k:tuple(inv(np.array(v))[0]) for k,v in ctrs.items()}; o['det_c']=det_c   # shown in image space
    ccx,ccy=ctrs.get(center,ctrs['detector']); o['cc']=(ccx,ccy)                          # corrected-space centre
    cx,cy=inv(np.array([ccx,ccy]))[0]                                                     # image-space centre
    dx=pts[:,0]-cx; dy=pts[:,1]-cy; rpi=np.hypot(dx,dy)
    dxc=ptsC[:,0]-ccx; dyc=ptsC[:,1]-ccy; ap=(np.degrees(np.arctan2(dyc,dxc))%360); rp=np.hypot(dxc,dyc)
    # ---- eye OPENNESS from lid geometry (palpebral aperture at the pupil column / limbus diameter, as
    # Nousias et al. 2022 normalise by iris diameter) and how much of the pupil the upper lid covers ----
    Ri=Riris if Riris else IRIS_PER_PUPIL*Rr
    yu=float(lid_eval(up,cx)) if up is not None else None; yl=float(lid_eval(lo,cx)) if lo is not None else None
    o['openness']=(yl-yu)/(2*Ri) if (yu is not None and yl is not None) else None
    o['lid_cover']=float(np.clip((yu-(cy-Rr))/(2*Rr),0,1)) if yu is not None else None
    # ---- the OTHER boundary method, same lids/glare/centre, for side-by-side comparison ----
    if compare:
        alt="intensity" if boundary=="gradient" else "gradient"; B2=_bound(alt)
        if B2 is not None:
            p2,g2,_=B2; m2=_occluded(p2,g2); m2=m2|_spikes(p2,m2)
            if o.get('_rel_bins') is not None: m2=m2|o['_rel_bins'][(np.degrees(np.arctan2(p2[:,1]-det_c[1],p2[:,0]-det_c[0]))%360).astype(int)%360]   # same angles for both methods
            o['alt']=dict(method=alt,pts=p2,miss=m2)
    # ---- confidence zones: how REAL is the edge? measured on the RAW (pre-flatten) frame, because
    # brightening a shadow reconstructs signal it doesn't have ("absence of light = absence of info").
    # confidence = radial contrast (iris just outside minus pupil just inside). Low where shadow/glare
    # killed the true edge. conf: 2=high (trust), 1=low (reconstructed/uncertain), 0=missing.
    ux=dx/np.maximum(rpi,1.0); uy=dy/np.maximum(rpi,1.0)
    def _s(img,xx,yy):
        xi=np.clip(np.round(xx).astype(int),0,img.shape[1]-1); yi=np.clip(np.round(yy).astype(int),0,img.shape[0]-1)
        return img[yi,xi].astype(np.float32)
    inner=np.median(np.stack([_s(raw,pts[:,0]-ux*d,pts[:,1]-uy*d) for d in (4,7,10)]),axis=0)
    outer=np.median(np.stack([_s(raw,pts[:,0]+ux*d,pts[:,1]+uy*d) for d in (4,7,10)]),axis=0)
    contrast=outer-inner
    cpt=np.where(contrast>=conf_thr,2,1); cpt[miss]=0
    R=radius_profile(ap,rp,miss)
    vm=np.isfinite(R)
    hi=100*(cpt==2).sum()/max(len(cpt),1)
    o.update(ok=True,clean=clean,cx=cx,cy=cy,pts=pts,miss=miss,cpt=cpt,up=up,lo=lo,Rr=Rr,hiconf=hi,
             nc=100*np.nanstd(R)/np.nanmean(R) if vm.sum()>30 else np.nan,
             cov=100*vm.mean(), dia=2*np.nanmean(R) if vm.any() else np.nan, prof=R, method=boundary)
    if o['locator']=='carried':
        # carried-over locator: accept only if OUR boundary is sound; then refit the ellipse from this frame's
        # own valid points so the next frame inherits an up-to-date position, not a stale one
        if not (o['cov']>=40 and np.isfinite(o['nc']) and o['nc']<8 and (~miss).sum()>=60):
            o['ok']=False; o['reject']='carried locator failed boundary QC'; return o
        try:
            (ex,ey),(ea,eb),eang=cv2.fitEllipse(pts[~miss].astype(np.float32)); o['ellipse']=((ex,ey),(ea,eb),eang)
        except Exception: pass
    if 'alt' in o:                                  # the other method's profile, about the SAME centre
        p2=fwd(o['alt']['pts']); d2x=p2[:,0]-ccx; d2y=p2[:,1]-ccy          # same correction + corrected centre
        R2=radius_profile(np.degrees(np.arctan2(d2y,d2x))%360,np.hypot(d2x,d2y),o['alt']['miss'])
        v2=np.isfinite(R2)
        o['alt'].update(prof=R2,nc=100*np.nanstd(R2)/np.nanmean(R2) if v2.sum()>30 else np.nan,cov=100*v2.mean())
    return o

def radius_profile(ap,rp,miss):
    """r(theta) in 1-degree bins (median of the valid points in each bin); NaN where no valid data."""
    R=np.full(NANG,np.nan); b=np.floor(ap).astype(int)%NANG
    v=~np.asarray(miss,bool); bv=b[v]; rv=np.asarray(rp,float)[v]
    if rv.size==0: return R
    o=np.lexsort((rv,bv)); bs=bv[o]; rs=rv[o]                      # grouped median, vectorized (2026-12-19 night):
    cnt=np.bincount(bs,minlength=NANG); st=np.r_[0,np.cumsum(cnt)[:-1]]   # middle value, or the mean of the two
    k=np.where(cnt>0)[0]; c=cnt[k]; m=st[k]+(c-1)//2                     # middle values (= np.median)
    R[k]=np.where(c%2==1,rs[m],(rs[m]+rs[np.minimum(m+1,len(rs)-1)])/2.0)
    return R

CENTER_METHODS=("detector","circle fit","ellipse fit","He pull-push","harmonic k1=0","point centroid")
def pupil_centers(P,det_c,ax,ang):
    """Pupil centre by several methods, all from the VALID boundary points P (missing never used), so they
    can be compared. r(theta), and so non-circularity, is measured about the chosen one; a wrong centre adds
    a spurious 1-lobe (k1) term to every frame.
      detector       Detector2D ellipse centre (1/4-scale image, its own fit)
      circle fit     geometric least squares: the centre minimising the spread of radii (Gauss-Newton)
      ellipse fit    centre of cv2.fitEllipse on the points
      He pull-push   He et al. 2009 Sec. 2.2.1 eq. 6-10: springs from the centre to every edge point,
                     rest length = mean radius, k=1/N; iterate until the forces balance (centre part only:
                     the paper also re-detects edge points each round)
      harmonic k1=0  shift the centre by the k1 Fourier term of r(theta) (gap-aware least squares, k<=3,
                     damped) until the 1-lobe term vanishes
      point centroid plain mean of the points (biased toward the side with more points; shown as a warning)"""
    c={"detector":tuple(det_c)}
    if len(P)<20:
        for k in CENTER_METHODS[1:]: c[k]=c["detector"]
        return c
    P=np.asarray(P,float); x,y=P[:,0],P[:,1]
    # circle fit: algebraic (Kasa) start, then geometric Gauss-Newton
    A=np.c_[2*x,2*y,np.ones(len(x))]; (a,b,_),*_=np.linalg.lstsq(A,x*x+y*y,rcond=None)
    for _ in range(20):
        d=np.hypot(x-a,y-b); d=np.maximum(d,1e-6); Rm=d.mean()
        J=np.c_[(a-x)/d-np.mean((a-x)/d),(b-y)/d-np.mean((b-y)/d)]; res=d-Rm
        step,*_=np.linalg.lstsq(J,-res,rcond=None); a+=step[0]; b+=step[1]
        if np.hypot(*step)<1e-3: break
    c["circle fit"]=(float(a),float(b))
    try: (ex,ey),_,_=cv2.fitEllipse(P.astype(np.float32)); c["ellipse fit"]=(float(ex),float(ey))
    except Exception: c["ellipse fit"]=c["circle fit"]
    # He pull-push (eq. 6-10): f_i = -k(Rbar - r_i) e_i, k = 1/N, F = sum f_i; O' += F
    ox,oy=det_c; N=len(x)
    for _ in range(200):
        r=np.hypot(x-ox,y-oy); r=np.maximum(r,1e-6); ex_=(x-ox)/r; ey_=(y-oy)/r; Rb=r.mean()
        Fx=np.sum(-(1.0/N)*(Rb-r)*ex_); Fy=np.sum(-(1.0/N)*(Rb-r)*ey_); ox+=Fx; oy+=Fy
        if np.hypot(Fx,Fy)<1e-3: break
    c["He pull-push"]=(float(ox),float(oy))
    # harmonic k1 = 0
    hx,hy=det_c   # k<=3 and damped steps: with a lid gap, more harmonics are underdetermined (k1 trades off
    for _ in range(60):  # against them) and the undamped k<=8 version diverged on a synthetic gapped pupil
        t=np.arctan2(y-hy,x-hx); r=np.hypot(x-hx,y-hy)
        M=np.stack([np.ones_like(t)]+[f(k*t) for k in range(1,4) for f in (np.cos,np.sin)],1)
        co,*_=np.linalg.lstsq(M,r,rcond=None); st=np.array([co[1],co[2]])*0.5
        n=np.hypot(*st); st=st*min(1.0,5.0/max(n,1e-9)); hx+=st[0]; hy+=st[1]
        if n<1e-3: break
    c["harmonic k1=0"]=(float(hx),float(hy))
    c["point centroid"]=(float(x.mean()),float(y.mean()))
    return c

def jump_on_click(sl):
    """Left-click on a horizontal slider's line jumps the handle centre to the click (Qt's default moves one
    page step, ~10 frames of 49k, so the handle appeared not to move). Dragging the handle is unchanged."""
    base=sl.mousePressEvent
    def press(e):
        if e.button()==C.Qt.LeftButton:
            opt=W.QStyleOptionSlider(); sl.initStyleOption(opt)
            hr=sl.style().subControlRect(W.QStyle.CC_Slider,opt,W.QStyle.SC_SliderHandle,sl)
            if not hr.contains(e.pos()):               # on the line, not on the handle
                hw=max(hr.width(),1); span=max(sl.width()-hw,1)
                v=W.QStyle.sliderValueFromPosition(sl.minimum(),sl.maximum(),int(e.pos().x()-hw/2),span)
                sl.setValue(v)
        base(e)                                        # keeps press-and-drag working
    sl.mousePressEvent=press

def section(title):
    g=W.QGroupBox(title); g.setStyleSheet("QGroupBox{color:#222;font-weight:bold;border:1px solid #c4c4c4;border-radius:4px;margin-top:9px;padding-top:12px;background:#fafafa;}QGroupBox::title{subcontrol-origin:margin;left:8px;}")
    return g

class Main(W.QMainWindow):
    def __init__(self):
        super().__init__(); self.setWindowTitle("Iris Inspector (MAUI-style)"); self.resize(1320,820)
        self.setStyleSheet("QMainWindow{background:#eceff1;} QWidget{color:#222;} QLabel{color:#222;} "
                           "QPushButton{background:#ffffff;color:#222;border:1px solid #b6bcc2;border-radius:4px;padding:6px;} "
                           "QPushButton:hover{background:#e3f0fb;border-color:#5b9bd5;} "
                           "QSpinBox,QProgressBar,QComboBox{background:#ffffff;color:#222;border:1px solid #b6bcc2;padding:2px;} "
                           "QComboBox QAbstractItemView{background:#ffffff;color:#222;selection-background-color:#e3f0fb;selection-color:#222;} "
                           "QCheckBox{color:#222;} QSlider::groove:horizontal{background:#cfd4d8;height:5px;border-radius:2px;} "
                           "QSlider::handle:horizontal{background:#2e7dd1;width:14px;margin:-5px 0;border-radius:7px;} "
                           "QLabel:disabled,QCheckBox:disabled{color:#a9b0b7;} "
                           "QComboBox:disabled,QSpinBox:disabled,QPushButton:disabled{color:#a9b0b7;background:#f2f3f4;border-color:#d5d9dd;} "
                           "QSlider::handle:horizontal:disabled{background:#c3c9cf;} QSlider::groove:horizontal:disabled{background:#e3e6e9;}")
        self.cap=None; self.n=0; self.fi=0; self.path=None
        self.det=Detector2D(properties={"pupil_size_min":20,"pupil_size_max":250})
        cw=W.QWidget(); self.setCentralWidget(cw); H=W.QHBoxLayout(cw)

        # ---------- left control panel ----------
        # Controls are laid out in PIPELINE ORDER, one numbered section per processing step:
        #   1 pupil fit -> 2 illumination -> 3 boundary -> 4 occlusion (missing) -> 5 edge confidence
        # and a control is only enabled when it actually affects the result (see _syncEnabled).
        # Method-specific parameters (boundary) are swapped in a stacked page, so only live knobs show.
        self._vals=[]; self._rowOf={}
        panel=W.QWidget(); panel.setFixedWidth(360); pv=W.QVBoxLayout(panel); pv.setContentsMargins(0,0,0,0); H.addWidget(panel)
        gi=section("INPUT"); giv=W.QVBoxLayout(gi)
        b=W.QPushButton("+  Open video..."); b.clicked.connect(self.openVid); giv.addWidget(b)
        self.lblFile=W.QLabel("(no video)"); self.lblFile.setStyleSheet("color:#1565a8;"); self.lblFile.setWordWrap(True); giv.addWidget(self.lblFile)
        self.bCalib=W.QPushButton("Run calibration pass (blinks + pixel map)"); self.bCalib.clicked.connect(self._startCalib)
        self.bCalib.setToolTip("One forward pass over the whole video, cached per recording: blink events (full/partial)\n"
                               "and a dead/hot/warm pixel map from whole-recording statistics. ~10 min for 27 min of video.")
        giv.addWidget(self.bCalib)
        self.lblCalib=W.QLabel("calibration: --"); self.lblCalib.setWordWrap(True); self.lblCalib.setStyleSheet("color:#6b7280;font-size:11px;"); giv.addWidget(self.lblCalib)
        self.slBlinkPad=W.QSlider(C.Qt.Horizontal); self.slBlinkPad.setRange(0,10); self.slBlinkPad.setValue(2)
        self.lblBlinkPad=W.QLabel("2"); self.slBlinkPad.valueChanged.connect(lambda v:(self.lblBlinkPad.setText(str(v)),self._applyBlinkMargin()))
        self.slBlinkPad.setToolTip("Frames before/after each detected blink marked 'near blink (margin)': the eye is usually still\n"
                                   "open there, but the lid may be starting or finishing its movement. Kept in the CSV as blink=3.")
        rw=W.QWidget(); rh=W.QHBoxLayout(rw); rh.setContentsMargins(0,0,0,0); rh.addWidget(W.QLabel("blink margin ± frames")); rh.addWidget(self.slBlinkPad,1); rh.addWidget(self.lblBlinkPad)
        giv.addWidget(rw)
        # 2026-12-24 (DIAMONDS.md): optional blink source = the NEW detector (BLINKS/, Nystrom 2024 method). Off by default:
        # the calibration pass's blinks stay what you had. Display, margin, blink jumps and the CSV 'blink' column follow it.
        self.cbNewBlinks=W.QCheckBox("blinks from the new detector (BLINKS, Nyström 2024)")
        self.cbNewBlinks.setToolTip("Replace the calibration pass's blink events by the new detector's events\n"
                                    "(D:/Komisaruk_Lab/Iris Study/BLINKS/<subject>_<eye>_blinks.json; full, long = full; partial).\n"
                                    "BLINKS/RESULTS.md: the old pass excluded 19 % open-eye frames and kept 61 % of blink-event frames.\n"
                                    "Needs the calibration pass for this recording (seeking, limbus). Off = the old blinks.")
        self.cbNewBlinks.toggled.connect(lambda _v: self._applyBlinkSource()); giv.addWidget(self.cbNewBlinks)
        pv.addWidget(gi)
        steps=W.QWidget(); sv=W.QVBoxLayout(steps); sv.setContentsMargins(0,0,6,0)
        scroll=W.QScrollArea(); scroll.setWidgetResizable(True); scroll.setFrameShape(W.QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(C.Qt.ScrollBarAlwaysOff); scroll.setWidget(steps); pv.addWidget(scroll,1)
        def hint(f):
            l=W.QLabel(); l.setWordWrap(True); l.setStyleSheet("color:#6b7280;font-size:11px;font-weight:normal;"); f.addRow(l); return l

        # 1 · PUPIL FIT: the Detector2D ellipse every later step is anchored to
        g1=section("1 · PUPIL FIT  +  LIMBUS"); f1=W.QFormLayout(g1)
        self.spMin=W.QSpinBox(); self.spMin.setRange(5,200); self.spMin.setValue(20); self.spMin.valueChanged.connect(self.remakeDet)
        self.spMax=W.QSpinBox(); self.spMax.setRange(50,400); self.spMax.setValue(250); self.spMax.valueChanged.connect(self.remakeDet)
        self._add(f1,"pupil size min",self.spMin); self._add(f1,"pupil size max",self.spMax)
        self.slMinConf,self.lblMinConf=self._srow(f1,"detector min conf %",0,100,55)
        self._rowOf[self.slMinConf][0].setToolTip("Detector2D only LOCATES the pupil. Below this confidence (or when it finds nothing) the\n"
                                                  "last good ellipse from <=15 frames ago is used instead, and the frame must pass our own\n"
                                                  "boundary QC (coverage >= 40 %, non-circularity < 8 %). Readout shows 'locator: carried'.")
        self.cbLimb=W.QCheckBox("detect limbus (iris edge = the eye's fixed scale)"); self.cbLimb.setChecked(True); self.cbLimb.stateChanged.connect(self.redraw)
        self.cbLimb.setToolTip("Side arcs only (lids cover the top/bottom); centre height held at the pupil's.\nIts radius scales He's lid shapes.")
        self._add(f1,None,self.cbLimb)
        sv.addWidget(g1)

        # 2 · ILLUMINATION: what counts as glare, and the shadow/glare flattening applied before the boundary
        g2=section("2 · ILLUMINATION"); f2=W.QFormLayout(g2)
        self.slGl,self.lblGl=self._srow(f2,"glint threshold",120,255,200)
        self.cbFlat=W.QCheckBox("flatten illumination (shadow/glare)"); self.cbFlat.setChecked(False);   # default OFF (2026-12-19: no pixel modification) self.cbFlat.stateChanged.connect(self.redraw)
        self._add(f2,None,self.cbFlat)
        self.cbScope=W.QComboBox(); self.cbScope.addItems(["global","slit-band","shadow-lift","shadow-model"]); self.cbScope.currentTextChanged.connect(self.redraw)
        self._add(f2,"   scope",self.cbScope)
        self.slFlat,self.lblFlat=self._srow(f2,"   strength %",0,100,100)
        self.slDepth,self.lblDepth=self._srow(f2,"   shadow depth px",20,400,200)
        sv.addWidget(g2)

        # 3 · BOUNDARY: how the pupil edge points are found (each method has its own parameters)
        g3=section("3 · BOUNDARY"); f3=W.QFormLayout(g3)
        self.cbBound=W.QComboBox(); self.cbBound.addItems(["gradient","intensity","log-gradient"]); self.cbBound.setCurrentText("gradient"); self.cbBound.currentTextChanged.connect(self.redraw)
        self.cbProof=W.QCheckBox("shadow-proof edge (green = shadow-proof, orange = normal gradient edge)"); self.cbProof.setChecked(False); self.cbProof.stateChanged.connect(self.redraw)
        self.cbProof.setToolTip("Edge = half way between pupil and iris brightness AT EACH ANGLE, so a lid / lash shadow moves it less.\nChanges the measures; the picture itself is not changed.")
        self._add(f3,None,self.cbProof)
        self._add(f3,"method",self.cbBound)        # hidden (2026-12-20): BOTH methods are always measured and shown
        self.slWin,self.lblWin=self._srow(f3,"gradient (green): search ± px",5,80,28)
        self.slMinG,self.lblMinG=self._srow(f3,"gradient (green): min edge strength",1,100,15,lambda v:"%.1f"%(v/10.0))
        self.slDark,self.lblDark=self._srow(f3,"intensity (orange): dark offset",5,70,25)
        self.lblBoundHelp=hint(f3)
        self.cbCenter=W.QComboBox(); self.cbCenter.addItems(list(CENTER_METHODS)); self.cbCenter.currentIndexChanged.connect(self.redraw)
        self.cbCenter.setToolTip("Centre that r(theta) and non-circularity are measured about. All are computed from the\n"
                                 "VALID boundary points; a wrong centre adds a false 1-lobe term. See 'all centre estimates'.")
        self._add(f3,"centre",self.cbCenter)
        self.cbCompare=W.QCheckBox("both boundary methods, always (gradient + intensity)"); self.cbCompare.setChecked(True); self.cbCompare.stateChanged.connect(self.redraw)
        # decision 2026-12-19 (Valentin): BOTH boundaries are used as two parallel measurements, never one or the other
        self.cbCompare.setEnabled(False); self.cbCompare.setToolTip("Both boundary methods are always computed and saved:\nevery measure is reported for both (decision 2026-12-19).")
        self._add(f3,None,self.cbCompare)
        self.cbShapeCorr=W.QCheckBox("correct shape for viewing angle (3D model) - EXPERIMENTAL"); self.cbShapeCorr.setChecked(False); self.cbShapeCorr.stateChanged.connect(self.redraw)
        self.cbShapeCorr.setToolTip("Stretches the boundary by 1/cos(viewing angle) along the tilt from the 3D eye model (pye3d).\n"
                                    "NOT VALIDATED: on BN 20000-24000 pye3d predicts 2.3-2.8 % squash but the image shows 0.8 %, along a\n"
                                    "direction ~52 deg off the observed short axis, so the correction ADDS ellipticity (1.03 -> 1.43 %).\n"
                                    "Likely cause: unknown focal length (no camera calibration). Needs a checkerboard calibration.")
        self._add(f3,None,self.cbShapeCorr)
        sv.addWidget(g3)

        # 4 · OCCLUSION: boundary points hidden by glare or eyelid become MISSING (red), never guessed
        g4=section("4 · OCCLUSION  (red = missing)"); f4=W.QFormLayout(g4)
        self.slDefect,self.lblDefect=self._srow(f4,"stuck-pixel mask ± px",0,20,6)   # edge points this close to a known hot/dead pixel = missing (compression smear)
        self.slGlare,self.lblGlare=self._srow(f4,"glare mask ± px",0,60,28)   # default 28; 60: glint tails (BN f90: 38 px from the glint, iris-bright) need ~25-30
        self.slSpike,self.lblSpike=self._srow(f4,"spike tolerance px",0,30,6,lambda v:"off" if v==0 else str(v))
        self.slLidBand,self.lblLidBand=self._srow(f4,"lid margin px",0,30,6)
        self._rowOf[self.slLidBand][0].setToolTip("Boundary points closer than this to a lid line count as LID (missing): where the lid covers\n"
                                                  "the pupil, the dark outline runs along the lid edge itself. Also absorbs lid-line error.")
        self._rowOf[self.slSpike][0].setToolTip("A boundary point whose radius differs from its neighbours' (within ±6°) by more than this\n"
                                                "is a SPIKE (purple, missing): e.g. the edge search catching a glint halo. 0 = off.")
        self.manual_up=None; self.manual_pts=[]; self.manual_base=0.0; self._need_base=False; self.lid_ref=None; self._lidShift=(0.0,0.0,1.0,False)
        self.zoom=1.0; self.cx_v=None; self.cy_v=None; self._cropXY=(0,0); self._panstart=None
        # eyelid: automatic detector, optionally overridden by a human-placed lid. Switching the override off
        # keeps the clicked points, so auto methods and the manual lid can be compared back and forth.
        self.cbMode=W.QComboBox()
        for key,label in self.LID_MODES: self.cbMode.addItem(label,key)        # label shown, key stored
        self._setMode("margin"); self.cbMode.currentIndexChanged.connect(self.redraw)
        self._add(f4,"auto eyelid",self.cbMode)
        self.slRej,self.lblRej=self._srow(f4,"   shadow reject %",2,30,8)
        self.cbHeShape=W.QComboBox(); self.cbHeShape.addItems(["Fig. 9a models","my manual lid"]); self.cbHeShape.setCurrentIndex(1); self.cbHeShape.currentIndexChanged.connect(self.redraw)
        self.cbHeShape.setToolTip("He's lid shape. The papers LEARN it from hand-labelled lids and don't publish it.\n"
                                  "'Fig. 9a' = read off the 2009 figure, scaled by the limbus.\n"
                                  "'my manual lid' = the curvature you clicked (falls back to Fig. 9a until you place a lid).")
        self._add(f4,"   He lid shape",self.cbHeShape)
        self.cbHeVer=W.QComboBox(); self.cbHeVer.addItems(["2008: 1 arc + line Hough","2009: 3-model histogram"]); self.cbHeVer.currentIndexChanged.connect(self.redraw)
        self.cbHeVer.setToolTip("He's noise elimination.\n2008 (ICIP): subtract ONE lid arc; the rest is a straight line of ANY tilt, found by line Hough.\n"
                                "2009 (TPAMI): pick the best of 3 fixed (tilted) models by histogram peak.\n"
                                "BN 200-400 with the manual-lid shape: 2008 4.3 px vs 2009 4.8 px, steadier.")
        self._add(f4,"   He filter",self.cbHeVer)
        bpl=W.QPushButton("✎ place lid (click pts)"); bpl.setCheckable(True); bpl.toggled.connect(self._manualToggle); self.bPlaceLid=bpl
        bcl=W.QPushButton("clear"); bcl.clicked.connect(self._manualClear)
        self._add(f4,"manual lid",self._row2(bpl,bcl))
        self.cbLidCurve=W.QComboBox(); self.cbLidCurve.addItems(["arc (flexible, best fit)","parabola (best fit)","spline (through clicks)"])
        self.cbLidCurve.setToolTip("arc: one smooth arch through your clicks, may bend more on one side, never wiggles (default)\n"
                                   "parabola: least-squares through your clicks (smooth; a stray click barely bends it)\n"
                                   "spline: passes exactly through every click (follows any shape, also stray clicks)")
        self.cbLidCurve.currentIndexChanged.connect(self._curveChanged)
        self._add(f4,"   lid curve",self.cbLidCurve)
        self.bPair=W.QPushButton("✎ lash → shadow pairs"); self.bPair.setCheckable(True); self.bPair.toggled.connect(self._pairToggle)
        self.bPair.setToolTip("Click a point on a LASH (tip or a bend), then the SAME point on its SHADOW (on the eye).\n"
                              "Yellow = lash point, blue = its shadow, joined by a line. Right-click: cancel the open point,\n"
                              "or remove this frame's last pair. Saved per frame in GUI_RECORDS/<clip>/lash_shadow_pairs.json\n"
                              "(each pair is a ray to an LED: it fixes the light positions and the lash depth).")
        self.lblPair=W.QLabel("pairs: 0"); self._add(f4,"lash shadows",self._row2(self.bPair,self.lblPair))
        self.pairs={}; self._pairPend=None
        # REVIEW QUEUE (2026-12-22): flagged frames from the corrected lid border; the lid is pre-filled from the
        # automatic border, you accept it or fix it (drag / re-click), verdicts saved to GUI_RECORDS/_review_queue/
        self.queue=[]; self.qi=-1; self.qprog={}; self._prefilling=False; self._lidSource="hand"
        bq=W.QPushButton("load queue"); bq.clicked.connect(self._qLoad)
        bqp=W.QPushButton("◀ prev"); bqp.clicked.connect(lambda: self._qGo(self.qi-1))
        bqn=W.QPushButton("next ▶"); bqn.clicked.connect(lambda: self._qGo(self._qNextOpen(self.qi)))
        self._add(f4,"review queue",self._row2(bq,self._row2(bqp,bqn)))
        bqa=W.QPushButton("✓ border OK"); bqa.clicked.connect(lambda: self._qVerdict("ok"))
        bqf=W.QPushButton("✎ fixed it"); bqf.clicked.connect(lambda: self._qVerdict("fixed"))
        bqu=W.QPushButton("? can't tell"); bqu.clicked.connect(lambda: self._qVerdict("unsure"))
        bqa.setToolTip("the pre-filled (automatic) lid border is on the lid edge: accept, go to the next frame")
        bqf.setToolTip("you corrected the lid (drag it, or clear + place lid): save your version, go to the next frame")
        self._add(f4,None,self._row2(bqa,self._row2(bqf,bqu)))
        self.lblQ=W.QLabel("queue: not loaded"); self.lblQ.setWordWrap(True); self._add(f4,None,self.lblQ)
        self.cbUseManual=W.QCheckBox("use manual lid (overrides auto)"); self.cbUseManual.setChecked(True); self.cbUseManual.stateChanged.connect(self.redraw)
        self._add(f4,None,self.cbUseManual)
        self.cbTrackLid=W.QCheckBox("   track manual lid with eyelid"); self.cbTrackLid.setChecked(True); self.cbTrackLid.stateChanged.connect(self.redraw)
        self._add(f4,None,self.cbTrackLid)
        # LASH LINE (2026-12-29, Valentin): where the lashes grow out. Its own line and file; never used for the pupil (lash_line.py)
        self.lash=None; self.cbLashKind=W.QComboBox(); self.cbLashKind.addItems(["top (skin edge)","bottom (pale strip, eye wide open)"])
        self.cbLashKind.setToolTip("The roots are a band. top = its upper end, bottom = its lower end (only seen with the eye wide open).")
        self.bLash=W.QPushButton("✎ lash line"); self.bLash.setCheckable(True); self.bLash.toggled.connect(self._lashToggle)
        self.bLash.setToolTip("Click along the roots of the lashes (3 or more clicks, at least 300 px wide). Right-click: take back the last click.\n"
                              "Works with the eye shut. The line follows into all other frames, also through blinks.\n"
                              "It is NOT the lid of the pupil tool and never changes a pupil number.")
        bcs=W.QPushButton("clear here"); bcs.clicked.connect(self._lashClear)
        self._add(f4,"lash line",self._row2(self.bLash,bcs)); self._add(f4,None,self.cbLashKind)
        self.cbShowLash=W.QCheckBox("   show lash line (orange; follows blinks)"); self.cbShowLash.setChecked(True); self.cbShowLash.stateChanged.connect(self.redraw)
        self._add(f4,None,self.cbShowLash); self.lblLash=W.QLabel(""); self._add(f4,None,self.lblLash)
        # LOWER lid (2026-12-20): auto (He) / off / manual (click points like the upper lid; right-click undoes)
        self.cbLower=W.QComboBox(); self.cbLower.addItems(["auto [He]","off","manual","SAM"]); self.cbLower.currentIndexChanged.connect(self.redraw)
        self._add(f4,"lower lid",self.cbLower)
        self.manual_lo_pts=[]; self.manual_lo=None
        bplo=W.QPushButton("✎ place LOWER lid"); bplo.setCheckable(True); bplo.toggled.connect(self._lowerToggle); self.bPlaceLo=bplo
        bclo=W.QPushButton("clear"); bclo.clicked.connect(self._lowerClear)
        self._add(f4,"manual lower",self._row2(bplo,bclo))
        self.lblLidNote=hint(f4)
        sv.addWidget(g4)

        # 5 · EDGE CONFIDENCE: how real is each edge point (radial contrast on the RAW frame)
        g5=section("5 · EDGE CONFIDENCE  (white ring = low)"); f5=W.QFormLayout(g5)
        self.cbConf=W.QCheckBox("mark low-confidence points (white rings)"); self.cbConf.stateChanged.connect(self.redraw)
        self._add(f5,None,self.cbConf)
        self.slConf,self.lblConfT=self._srow(f5,"   min edge contrast",5,90,35)
        hint(f5).setText("Edge contrast = iris just outside minus pupil just inside, measured on the RAW frame. "
                         "Below the minimum = white ring (edge reconstructed or uncertain). The threshold always feeds "
                         "the high-confidence % readout, even when the marking is hidden.")
        self.cbRel=W.QCheckBox("colour the edge by reliability (green / yellow / red ring)"); self.cbRel.setChecked(True); self.cbRel.stateChanged.connect(self.redraw)
        self.cbRel.setToolTip("display only. Expected error of each edge point, learnt from open frames of other people (edge_reliability.py)")
        self._add(f5,None,self.cbRel)
        self.cbRelDrop=W.QCheckBox("leave out unreliable points (changes the measures)"); self.cbRelDrop.setChecked(False); self.cbRelDrop.stateChanged.connect(self.redraw)
        self._add(f5,None,self.cbRelDrop)
        self.slRel,self.lblRelT=self._srow(f5,"   max expected error",10,60,30,lambda v:"%.1f px"%(v/10.0))
        self.lblRel=hint(f5)
        sv.addWidget(g5)

        # DISPLAY: overlays only, never change the numbers
        g6=section("DISPLAY  (overlays only)"); f6=W.QFormLayout(g6)
        self.cbMiss=W.QCheckBox("pupil edge points (green; red = missing)"); self.cbMiss.setChecked(True)
        self.cbLid=W.QCheckBox("eyelid line"); self.cbLid.setChecked(True)
        self.cbCen=W.QCheckBox("center"); self.cbCen.setChecked(True)
        self.cbShowLimb=W.QCheckBox("limbus (blue circle, its edge points)"); self.cbShowLimb.setChecked(True)
        self.cbShowAlt=W.QCheckBox("other boundary method (orange)"); self.cbShowAlt.setChecked(True)
        self.cbShowCtrs=W.QCheckBox("all centre estimates (labelled)")
        self.cbStuck=W.QCheckBox("repaired stuck pixels (cyan)"); self.cbStuck.setChecked(True)
        self.cbShow3d=W.QCheckBox("3D eye model pane (right): eyeball, 3D pupil circle, gaze"); self.cbShow3d.setChecked(True)
        self.cbShowSam=W.QCheckBox("SAM outlines in the right pane (visible eye = lids, pupil)"); self.cbShowSam.setChecked(True); self.cbShowSam.stateChanged.connect(self.redraw)
        self.cbShowGlare=W.QCheckBox("glare / stuck-pixel mask in the right pane (magenta = ruled out)"); self.cbShowGlare.setChecked(True); self.cbShowGlare.stateChanged.connect(self.redraw)
        self.cbDelta=W.QCheckBox("flatten Δ heatmap"); self.cbDelta.setToolTip("red = brightened, blue = darkened by flatten")
        for c in (self.cbMiss,self.cbLid,self.cbCen,self.cbShowCtrs,self.cbShowAlt,self.cbShowLimb,self.cbStuck,self.cbShow3d,self.cbShowSam,self.cbShowGlare,self.cbDelta):
            c.stateChanged.connect(self.redraw); self._add(f6,None,c)
        self.cbIllum=W.QComboBox(); self.cbIllum.addItems(["image","brightness map (false colour)","gradient arrows (toward brighter)","gradient strength",
                                                            "Δ events: log change vs k frames back (ON green / OFF red)",
                                                            "time surface (recent events, fading)","log-gradient (lighting-normalised edges)"])
        self.cbIllum.setToolTip("Illumination views of the raw frame, display only: slow brightness field, its direction and steepness.\n"
                                "Pupil (<40) and glare (>235) are masked before smoothing.")
        self.cbIllum.currentIndexChanged.connect(self.redraw); self._add(f6,"illumination view",self.cbIllum)
        self.spIllumSig=W.QSpinBox(); self.spIllumSig.setRange(2,60); self.spIllumSig.setValue(10); self.spIllumSig.setSuffix(" px smoothing")
        self.spIllumSig.valueChanged.connect(self.redraw); self._add(f6,"illumination σ",self.spIllumSig)
        self.spEvGap=W.QSpinBox(); self.spEvGap.setRange(1,8); self.spEvGap.setValue(1); self.spEvGap.setSuffix(" frames back")
        self.spEvThr=W.QDoubleSpinBox(); self.spEvThr.setRange(0.02,1.0); self.spEvThr.setSingleStep(0.02); self.spEvThr.setValue(0.15)
        self.spEvThr.setToolTip("event threshold on |Δ log brightness| (0.15 ≈ 16 % change); raise it above the H.264 flicker")
        self.spEvTau=W.QSpinBox(); self.spEvTau.setRange(1,120); self.spEvTau.setValue(15); self.spEvTau.setSuffix(" frames decay")
        for lab,w_ in (("Δ events: gap",self.spEvGap),("Δ events: threshold",self.spEvThr),("time surface: decay",self.spEvTau)):
            w_.valueChanged.connect(self.redraw); self._add(f6,lab,w_)
        sv.addWidget(g6)
        gU=section("UNITY MODEL  (lid shadow + glints; default OFF)"); fU=W.QFormLayout(gU)
        self.cbModelShadow=W.QCheckBox("model shadow overlay (red x = excluded, orange = undone, grey = no model)")
        self.cbModelGlint=W.QCheckBox("predicted glint mask (model; right pane, cyan outline)")
        self.cbModelApply=W.QCheckBox("apply model to measures"); self.cbModelApply.setToolTip("only after the pilot is approved")
        self.slModelExcl=W.QSlider(C.Qt.Horizontal); self.slModelExcl.setRange(0,100); self.slModelExcl.setValue(40)
        self.slModelUndo=W.QSlider(C.Qt.Horizontal); self.slModelUndo.setRange(0,100); self.slModelUndo.setValue(98)
        self.spModelAmb=W.QDoubleSpinBox(); self.spModelAmb.setRange(-1,255); self.spModelAmb.setValue(-1); self.spModelAmb.setSpecialValueText("session")
        self.lblModel=W.QLabel("model: off"); self.lblModel.setWordWrap(True)
        for c in (self.cbModelShadow,self.cbModelGlint,self.cbModelApply): c.stateChanged.connect(self.redraw); self._add(fU,None,c)
        for lab,w in (("exclude below %",self.slModelExcl),("undo below %",self.slModelUndo)):
            w.valueChanged.connect(self.redraw); self._add(fU,lab,w)
        self.spModelAmb.valueChanged.connect(self.redraw); self._add(fU,"model ambient",self.spModelAmb)
        self._add(fU,None,self.lblModel); self._model=None; self._modelLut=None
        sv.addWidget(gU); sv.addStretch(1)

        gm=section("MEASUREMENTS"); gmv=W.QVBoxLayout(gm); gmv.setSpacing(2)
        self.lblNC=W.QLabel("non-circularity: --"); self.lblNC.setStyleSheet("color:#1b7d1b;font-size:15px;font-weight:bold;")
        self.lblDia=W.QLabel("diameter: -- px"); self.lblDia.setStyleSheet("color:#b4620a;font-size:15px;font-weight:bold;")
        self.lblCov=W.QLabel("coverage: -- %"); self.lblCov.setStyleSheet("color:#1565a8;font-size:15px;font-weight:bold;")
        self.lblHi=W.QLabel("high-confidence: -- %"); self.lblHi.setStyleSheet("color:#7a5a00;font-size:13px;font-weight:bold;")
        self.lblConf=W.QLabel("confidence: --"); self.lblConf.setStyleSheet("color:#666;")
        self.lblLimb=W.QLabel("limbus: --"); self.lblLimb.setStyleSheet("color:#2a7ab0;")
        self.lblAlt=W.QLabel("other method: --"); self.lblAlt.setStyleSheet("color:#c2610c;")
        self.lblCtr=W.QLabel("centre: --"); self.lblCtr.setStyleSheet("color:#666;")
        self.lblGaze=W.QLabel("gaze (3D model): --"); self.lblGaze.setStyleSheet("color:#0b6e4f;")
        self.lblOpen=W.QLabel("eye openness: --"); self.lblOpen.setStyleSheet("color:#6a3d9a;")
        self.lblOpen.setToolTip("openness = upper-to-lower lid distance at the pupil column / limbus diameter (needs both lids:\n"
                                "an auto lid mode, e.g. lid [He]); pupil under upper lid = fraction of the pupil height covered.")
        for l in (self.lblNC,self.lblDia,self.lblCov,self.lblHi,self.lblConf,self.lblGaze,self.lblOpen,self.lblAlt,self.lblCtr,self.lblLimb): gmv.addWidget(l)
        pv.addWidget(gm)

        go=section("TRACK / OUTPUT"); gov=W.QVBoxLayout(go); gov.setSpacing(4)
        bt=W.QPushButton("Track all → CSV"); bt.clicked.connect(self.trackAll)
        be=W.QPushButton("Export overlay video"); be.clicked.connect(self.exportVid)
        gov.addWidget(self._row(bt,be))
        # REVIEW: verdict / note on the shown frame; everything (settings per frame, views, notes) is recorded
        self.edNote=W.QLineEdit(); self.edNote.setPlaceholderText("note on this frame (Enter = note)"); gov.addWidget(self.edNote)
        # timeline: make the settings shown at this frame run to the end of the clip (2026-12-20)
        bFwd=W.QPushButton("✔ use this from here (until the next ✔)"); bFwd.clicked.connect(self._useThis)
        bFwd.setToolTip("Pins the settings shown at this frame: they are used from here until the next ✔ pin (or the end).\n"
                        "Older, unpinned keyframes in between are replaced (kept in history.jsonl; nothing is lost).\n"
                        "Pins are the green ticks on the timeline.")
        bClr=W.QPushButton("✖ clear ✔"); bClr.clicked.connect(self._clearPin)
        bClr.setToolTip("Removes the ✔ pin AT THIS FRAME (only if there is one here).\n"
                        "Its settings are dropped (kept in history.jsonl); the settings in effect before it apply again.")
        gov.addWidget(self._row2(bFwd,bClr))
        bOK=W.QPushButton("OK"); bOK.clicked.connect(lambda:self._review("OK"))
        bPr=W.QPushButton("problem"); bPr.clicked.connect(lambda:self._review("problem"))
        bNo=W.QPushButton("note"); bNo.clicked.connect(lambda:self._review("note")); self.edNote.returnPressed.connect(lambda:self._review("note"))
        rw=W.QWidget(); rh=W.QHBoxLayout(rw); rh.setContentsMargins(0,0,0,0); [rh.addWidget(b) for b in (bOK,bPr,bNo)]; gov.addWidget(rw)
        # MANUAL BLINK MARKS: override the automatic blink label (saved in GUI_RECORDS/<clip>/manual_blinks.json)
        self._mbAnchor=None
        bRs=W.QPushButton("range start"); bRs.setToolTip("set the first frame of a range; the next mark applies from there to the current frame")
        bRs.clicked.connect(self._mbSetAnchor)
        rw2=W.QWidget(); rh2=W.QHBoxLayout(rw2); rh2.setContentsMargins(0,0,0,0); rh2.addWidget(W.QLabel("blink:")); rh2.addWidget(bRs)
        for t,k,tip in [("full",2,"mark as FULL blink (excluded from measures)"),("partial",1,"mark as PARTIAL blink (lid over pupil; flagged)"),
                        ("not blink",0,"the automatic detector was wrong: NOT a blink here"),("clear",None,"remove your mark (automatic label again)")]:
            b_=W.QPushButton(t); b_.setToolTip(tip); b_.clicked.connect(lambda _=False,k=k:self._markBlink(k)); rh2.addWidget(b_)
        gov.addWidget(rw2)
        self.lblMB=W.QLabel("manual blink marks: none"); self.lblMB.setStyleSheet("color:#555;font-size:9pt;"); gov.addWidget(self.lblMB)
        self.lblRec=W.QLabel("record: -"); self.lblRec.setStyleSheet("color:#555;font-size:9pt;"); gov.addWidget(self.lblRec)
        self.prog=W.QProgressBar(); self.prog.setValue(0); self.prog.setTextVisible(False); self.prog.setFixedHeight(8); gov.addWidget(self.prog)
        self.lblStat=W.QLabel("ready"); self.lblStat.setWordWrap(True); gov.addWidget(self.lblStat)
        pv.addWidget(go)                                # the scroll area above takes all spare height

        # ---------- right: video + playback ----------
        right=W.QVBoxLayout(); H.addLayout(right,1)
        self.view=W.QLabel("open a video"); self.view.setAlignment(C.Qt.AlignCenter); self.view.setStyleSheet("background:#000;color:#666;")
        self.lblTask=W.QLabel(""); self.lblTask.setTextFormat(C.Qt.RichText); self.lblTask.setStyleSheet("font-size:10pt;padding:2px;"); right.addWidget(self.lblTask)
        self.lblCalStrip=W.QLabel("calibration: --"); self.lblCalStrip.setTextFormat(C.Qt.RichText); self.lblCalStrip.setStyleSheet("font-size:10pt;padding:3px;background:#f2f2f2;")
        right.addWidget(self.lblCalStrip)
        self.view3d=W.QLabel("3D eye model"); self.view3d.setAlignment(C.Qt.AlignCenter); self.view3d.setStyleSheet("background:#000;color:#666;")
        self.view3d.setMinimumSize(420,420); self.view3d.setSizePolicy(W.QSizePolicy.Expanding,W.QSizePolicy.Expanding)
        self.view.setMinimumSize(420,420); self.view.setSizePolicy(W.QSizePolicy.Expanding,W.QSizePolicy.Expanding)
        hv=W.QHBoxLayout(); hv.setSpacing(4); hv.addWidget(self.view,1); hv.addWidget(self.view3d,1); right.addLayout(hv,1)   # video | 3D model
        # boundary radius r(theta) for BOTH boundary methods about the chosen centre (gaps = missing data)
        # r(theta) plot drawn directly with OpenCV into a QLabel (2026-12-19 night): matplotlib's draw + text layout cost
        # ~100 ms per frame; this costs ~2 ms. Same content: shown method green, other orange, dotted means, selected
        # angle blue (click = select, right-click = clear), title with both methods' non-circularity / coverage.
        self.rplot=W.QLabel(); self.rplot.setFixedHeight(190); self.rplot.setMinimumWidth(300)
        self.rplot.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Fixed); right.addWidget(self.rplot)
        self.rplot.mousePressEvent=self._plotClick; self._rgeom=None; self._rstate=None
        # linked selection: one angle shared by the plot (vertical line + markers) and the image (a ray)
        self.selAng=None; self._lastA=None
        # WATERFALL (as an RF spectrum waterfall): x = angle, one row per frame, newest (current frame) at the TOP,
        # colour = radius minus that frame's mean radius (red = edge further out, blue = further in, grey = missing).
        # Left panel gradient, right panel intensity. Click = go to that frame + angle; mouse wheel = colour range.
        self.wf=W.QLabel(); self.wf.setFixedHeight(190); self.wf.setMinimumWidth(300); self.wf.setStyleSheet("background:#222;")
        self.wf.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Fixed); right.addWidget(self.wf)
        self.wf.mousePressEvent=self._wfClick; self.wf.wheelEvent=self._wfWheel
        self.wf.setToolTip("Waterfall: x = angle (0 right, 90 down, 180 left, 270 up), rows = frames, current frame at the top.\n"
                           "Colour = radius minus the frame's mean radius: red = out, blue = in, grey = missing angle,\n"
                           "dark = frame not measured yet (play through, or Track all). Left strip: gold = stimulus,\n"
                           "red/orange = full/partial blink. Click = go there. Mouse wheel = colour range.")
        self._wf={}; self.WF_N=220; self.WF_LIM=6.0; self._wfGeom=None
        self.view.mousePressEvent=self.onViewClick
        self.view.wheelEvent=self.onWheel
        self.view.mouseMoveEvent=self.onViewDrag
        self.view.mouseDoubleClickEvent=self.onViewDouble
        self.view.mouseReleaseEvent=self.onViewRelease
        pc=W.QHBoxLayout(); right.addLayout(pc)
        for t,fn in [("|<",lambda:self.goto(0)),("< prev",lambda:self.goto(self.fi-1)),
                     ("play",self.togglePlay),("next >",lambda:self.goto(self.fi+1)),
                     ("-100",lambda:self.goto(self.fi-100)),("+100",lambda:self.goto(self.fi+100))]:
            bb=W.QPushButton(t); bb.clicked.connect(fn); pc.addWidget(bb)
            if t=="play": self.bPlay=bb
        for t,fn in [("< blink",lambda:self._jumpBlink(-1)),("blink >",lambda:self._jumpBlink(+1))]:
            bb=W.QPushButton(t); bb.clicked.connect(fn); bb.setToolTip("jump to the previous/next detected blink"); pc.addWidget(bb)
        self.lblFrame=W.QLabel("-/-"); pc.addStretch(1); pc.addWidget(self.lblFrame)
        # the frame slider on its OWN full-width row, directly above the timeline strip, so the blue handle lines up
        # with the strip's marks (2026-12-20)
        self.slFrame=W.QSlider(C.Qt.Horizontal); self.slFrame.setRange(0,1); self.slFrame.valueChanged.connect(self.onSlide)
        jump_on_click(self.slFrame)                   # click on the line = jump there (not one page step)
        right.addWidget(self.slFrame)
        # blink timeline (from the calibration pass): red = full blink, orange = partial; click to jump
        self.tl=W.QLabel(); self.tl.setFixedHeight(20); self.tl.setStyleSheet("background:#e6e9ec;"); right.addWidget(self.tl)
        self.tl.mousePressEvent=self._tlClick; self.tl.setToolTip("blinks: red = full, orange = partial (click to jump)")
        self.calib=None; self.calibProc=None; self.calibTimer=C.QTimer(); self.calibTimer.setInterval(1000); self.calibTimer.timeout.connect(self._pollCalib)
        self.timer=C.QTimer(); self.timer.setInterval(66); self.timer.timeout.connect(lambda:self.goto(self.fi+1)); self.playing=False
        # live sync so Claude can see the current view + parameters without screenshots
        self.liveDir=os.environ.get("IRIS_LIVE",os.path.join(HERE,"_live"));   # tests point this elsewhere
        self._live_vis=None; self._live_state={}
        self.syncTimer=C.QTimer(); self.syncTimer.setSingleShot(True); self.syncTimer.timeout.connect(self._writeLive)
        # command channel ("backdoor"): Claude writes _live/cmd.json to drive the app while the user runs it
        self._cmdid=None
        try:
            cp=os.path.join(self.liveDir,"cmd.json")
            if os.path.exists(cp): self._cmdid=json.load(open(cp)).get("id")   # ignore any pre-existing command
        except Exception: pass
        self.cmdTimer=C.QTimer(); self.cmdTimer.setInterval(400); self.cmdTimer.timeout.connect(self._pollCmd); self.cmdTimer.start()
        C.QTimer.singleShot(0,self._restore)           # restore last session (params + manual lid + video) after show
    def _pollCmd(self):
        """Backdoor: execute a command written by Claude to _live/cmd.json (jump frame, step, set a param)."""
        try:
            p=os.path.join(self.liveDir,"cmd.json")
            if not os.path.exists(p): return
            cmd=json.load(open(p))
            if cmd.get("id")==self._cmdid: return      # already ran this one
            self._cmdid=cmd.get("id"); self._applyCmd(cmd)
        except Exception as e:
            self.lblStat.setText("cmd error: %s"%e)
    def _applyCmd(self,cmd):
        a=cmd.get("action"); args=cmd.get("args",{}) or {}
        if a=="goto": self.goto(int(args.get("frame",self.fi)))
        elif a=="step": self.goto(self.fi+int(args.get("delta",1)))
        elif a=="set":
            sl={"dark_offset":self.slDark,"glint_thresh":self.slGl,"glare_mask_px":self.slGlare,"defect_mask_px":self.slDefect,"spike_tol_px":self.slSpike,"lid_margin_px":self.slLidBand,
                "shadow_reject_pct":self.slRej,"flatten_strength_pct":self.slFlat,"min_edge_contrast":self.slConf,
                "shadow_depth_px":self.slDepth,"pupil_size_min":self.spMin,"pupil_size_max":self.spMax,
                "grad_window_px":self.slWin}
            cb={"flatten_scope":self.cbScope,"boundary":self.cbBound,"center_method":self.cbCenter}
            if "eyelid_mode" in args: self._setMode(str(args.pop("eyelid_mode")))
            if "he_shape" in args: self.cbHeShape.setCurrentIndex(1 if str(args.pop("he_shape")).startswith("my") else 0)
            if "he_filter" in args: self.cbHeVer.setCurrentIndex(1 if str(args.pop("he_filter")).startswith("2009") else 0)
            ck_extra={"detect_limbus":self.cbLimb,"show_limbus":self.cbShowLimb,"compare_boundary":self.cbCompare,
                      "show_other_boundary":self.cbShowAlt,"show_centers":self.cbShowCtrs}
            for k in list(args):
                if k in ck_extra: ck_extra[k].setChecked(bool(args.pop(k)))
            ck={"flatten":self.cbFlat,"confidence_zones":self.cbConf,"show_delta":self.cbDelta,
                "show_missing":self.cbMiss,"show_eyelid":self.cbLid,"show_center":self.cbCen,"mark_stuck":self.cbStuck,
                "track_manual_lid":self.cbTrackLid,"use_manual_lid":self.cbUseManual}
            for k,v in args.items():
                if k=="grad_min_strength": self.slMinG.setValue(int(round(float(v)*10)))
                elif k in sl: sl[k].setValue(int(v))
                elif k in cb: cb[k].setCurrentText(str(v))
                elif k in ck: ck[k].setChecked(bool(v))
            self.redraw()
        elif a=="clear_lid": self._manualClear()
    def _applyParams(self,pa,lidref=lambda:False):
        """Set EVERY GUI control from a settings dict (as _paramsDict() writes it), signals blocked; the caller redraws.
        lidref() reloads the manual lid's click-frame patch (True if found). Used by session restore and by the
        per-frame record (revisiting a frame restores the settings it was viewed with)."""
        mm=(self.spMin.value(),self.spMax.value())
        ws=(self.slDark,self.slGl,self.slGlare,self.slDefect,self.slRej,self.slFlat,self.slConf,self.slDepth,self.slWin,self.slMinG,
            self.spMin,self.spMax,self.cbMode,self.cbScope,self.cbBound,self.cbTrackLid,self.cbUseManual,self.cbFlat,self.cbConf,self.cbDelta,
            self.cbMiss,self.cbLid,self.cbCen,self.cbStuck,self.cbLimb,self.cbShowLimb,self.cbHeShape,self.cbHeVer,
            self.cbCenter,self.cbCompare,self.cbShowAlt,self.cbShowCtrs)
        for w in ws: w.blockSignals(True)
        self.cbCenter.setCurrentText(pa.get("center_method","detector")); self.cbCompare.setChecked(True)   # always both (decision 2026-12-19)
        self.slSpike.blockSignals(True); self.slSpike.setValue(int(pa.get("spike_tol_px",6))); self.slSpike.blockSignals(False)
        self.slLidBand.blockSignals(True); self.slLidBand.setValue(int(pa.get("lid_margin_px",6))); self.slLidBand.blockSignals(False)
        self.cbShapeCorr.blockSignals(True); self.cbShapeCorr.setChecked(bool(pa.get("shape_correction",False))); self.cbShapeCorr.blockSignals(False)
        self.slMinConf.blockSignals(True); self.slMinConf.setValue(int(pa.get("detector_min_conf_pct",55))); self.slMinConf.blockSignals(False)
        self.slBlinkPad.blockSignals(True); self.slBlinkPad.setValue(int(pa.get("blink_margin",2))); self.lblBlinkPad.setText(str(self.slBlinkPad.value())); self.slBlinkPad.blockSignals(False)
        if (pa.get("blink_source","calib")=="new")!=self.cbNewBlinks.isChecked():   # changed: re-apply (no-op without a calibration)
            self.cbNewBlinks.blockSignals(True); self.cbNewBlinks.setChecked(pa.get("blink_source","calib")=="new"); self.cbNewBlinks.blockSignals(False); self._applyBlinkSource()
        for w_ in (self.cbRel,self.cbRelDrop,self.slRel,self.cbProof): w_.blockSignals(True)
        self.cbProof.setChecked(bool(pa.get("shadow_proof_edge",False)))
        self.cbRel.setChecked(bool(pa.get("show_reliability",True))); self.cbRelDrop.setChecked(bool(pa.get("reliability_drop",False)))
        if "reliability_max_px" in pa: self.slRel.setValue(int(round(pa["reliability_max_px"]*10))); self.lblRelT.setText("%.1f px"%pa["reliability_max_px"])
        for w_ in (self.cbRel,self.cbRelDrop,self.slRel,self.cbProof): w_.blockSignals(False)
        self.cbShowAlt.setChecked(pa.get("show_other_boundary",True)); self.cbShowCtrs.setChecked(pa.get("show_centers",False))
        self.cbHeVer.setCurrentIndex(1 if str(pa.get("he_filter","2008")).startswith("2009") else 0)
        self.cbLimb.setChecked(pa.get("detect_limbus",True)); self.cbShowLimb.setChecked(pa.get("show_limbus",True))
        self.cbHeShape.setCurrentIndex(0 if str(pa.get("he_shape","my")).startswith("Fig") else 1)
        self.slWin.setValue(pa.get("grad_window_px",28)); self.slMinG.setValue(int(round(pa.get("grad_min_strength",1.5)*10)))
        for k,w in (("show_delta",self.cbDelta),("show_missing",self.cbMiss),("show_eyelid",self.cbLid),("show_center",self.cbCen),("mark_stuck",self.cbStuck)):
            if k in pa: w.setChecked(bool(pa[k]))
        self.slDark.setValue(pa.get("dark_offset",25)); self.slGl.setValue(pa.get("glint_thresh",200))
        self.slGlare.setValue(pa.get("glare_mask_px",28)); self.slDefect.setValue(pa.get("defect_mask_px",6)); self.slRej.setValue(pa.get("shadow_reject_pct",8))
        self.slFlat.setValue(pa.get("flatten_strength_pct",100)); self.slConf.setValue(pa.get("min_edge_contrast",35))
        self.slDepth.setValue(pa.get("shadow_depth_px",200))
        self.spMin.setValue(pa.get("pupil_size_min",20)); self.spMax.setValue(pa.get("pupil_size_max",250))
        self._setMode(pa.get("eyelid_mode","margin")); self.cbScope.setCurrentText(pa.get("flatten_scope","global")); self.cbBound.setCurrentText(pa.get("boundary","gradient")); self.cbTrackLid.setChecked(pa.get("track_manual_lid",True)); self.cbUseManual.setChecked(pa.get("use_manual_lid",True))
        self.cbFlat.setChecked(pa.get("flatten",False)); self.cbConf.setChecked(pa.get("confidence_zones",False))
        ll=pa.get("lower_lid",{}) or {}; self.manual_lo_pts=[tuple(pt) for pt in ll.get("points",[])]; self._fitLower()
        if hasattr(self,'cbModelShadow'): self._applyModelParams(pa)
        self.cbLower.blockSignals(True); self.cbLower.setCurrentText(ll.get("mode","auto [He]")); self.cbLower.blockSignals(False)
        ml=pa.get("manual_lid",{}); self.manual_pts=[tuple(pt) for pt in ml.get("points",[])]; self._fitManual()
        if self.manual_up is not None and lidref(): self._need_base=False   # reuse the real click-frame patch
        elif self.manual_up is None: self.lid_ref=None; self._need_base=False
        else: self._need_base=True                                     # else re-anchor at the shown frame
        for w in ws: w.blockSignals(False)
        if (self.spMin.value(),self.spMax.value())!=mm: self.remakeDet()   # only a size change needs a new detector
    def _restore(self):
        """Reload the last session from _live/state.json so my relaunches don't wipe the user's work
        (params, manual lid points, video, frame). Everything is set with signals blocked, then one redraw."""
        if getattr(self,'_noRestore',False): return     # started with a clip: its own record decides the settings
        try:
            p=os.path.join(self.liveDir,"state.json")
            if not os.path.exists(p): return
            st=json.load(open(p)); pa=st.get("params",{})
            W.QApplication.processEvents()
            self._applyParams(pa,lambda:self._loadLidRef(st.get("video_path")))
            vp=st.get("video_path")
            if vp and os.path.exists(vp):
                self.load(vp); self.goto(int(st.get("frame",0)))
            self.lblStat.setText("restored last session")
        except Exception as e:
            self.lblStat.setText("restore skipped: %s"%e)

    def _row(self,a,b):
        w=W.QWidget(); h=W.QHBoxLayout(w); h.setContentsMargins(0,0,0,0); h.addWidget(a); h.addWidget(b); return w
    def _add(self,form,label,widget):
        """Add a form row and remember its label, so _en() can grey out label + control together."""
        lab=None
        if label is None: form.addRow(widget)
        else: lab=W.QLabel(label); form.addRow(lab,widget)
        self._rowOf[widget]=(lab,widget); return widget
    def _srow(self,form,label,lo,hi,val,fmt=str):
        """Slider + live value readout as one form row. Returns (slider, value label)."""
        s=W.QSlider(C.Qt.Horizontal); s.setRange(lo,hi); s.setValue(val); s.valueChanged.connect(self.redraw)
        l=W.QLabel(fmt(val)); l.setMinimumWidth(32); l.setAlignment(C.Qt.AlignRight|C.Qt.AlignVCenter)
        row=self._row(s,l); self._add(form,label,row); self._rowOf[s]=self._rowOf[row]; self._vals.append((s,l,fmt))
        return s,l
    def _en(self,w,on):
        lab,box=self._rowOf.get(w,(None,w)); box.setEnabled(on)
        if lab is not None: lab.setEnabled(on)
    def _vis(self,w,on):
        lab,box=self._rowOf.get(w,(None,w)); box.setVisible(on)
        if lab is not None: lab.setVisible(on)
    def _syncEnabled(self):
        """Enable only the controls that affect the current result (pipeline-aware), and explain why."""
        # BOTH boundary methods are measured and drawn (2026-12-20): all their knobs are always shown
        if self.cbBound.currentText()!="gradient": self.cbBound.setCurrentText("gradient")   # gradient = green, intensity = orange
        self._vis(self.cbBound,False); self._vis(self.slWin,True); self._vis(self.slMinG,True); self._vis(self.slDark,True)
        self.lblBoundHelp.setText(
            "GRADIENT (green): steepest dark→bright edge along 360 rays, searched ± px around the fitted ellipse; no "
            "brightness threshold; weaker than the minimum strength = missing.  INTENSITY (orange): outline of the "
            "pixels darker than the pupil level + dark offset; depends on that threshold (shadow / uneven light).")
        fl=self.cbFlat.isChecked()
        self._en(self.cbScope,fl); self._en(self.slFlat,fl)
        self._en(self.slDepth,fl and self.cbScope.currentText()=="shadow-model")
        self.cbDelta.setEnabled(fl)
        have=self.manual_up is not None; man=self._manualOn()
        self._en(self.cbMode,not man)
        self._en(self.slRej,(not man) and self._mode()=="shadow")
        self._en(self.cbHeShape,(not man) and self._mode() in ("lid","lid+lash","contact"))
        self._en(self.cbHeVer,(not man) and self._mode() in ("lid","lid+lash","contact"))
        self.cbUseManual.setEnabled(have); self.cbTrackLid.setEnabled(man)
        if man: self.lblLidNote.setText("Using the manual lid (%d pts); it overrides the auto eyelid. Untick 'use manual lid' to compare auto methods; your points are kept."%len(self.manual_pts))
        elif have: self.lblLidNote.setText("Auto eyelid '%s' in use; manual lid (%d pts) kept but switched off."%(self._mode(),len(self.manual_pts)))
        elif self.manual_pts: self.lblLidNote.setText("%d of 3 lid points placed; the auto eyelid is used until then."%len(self.manual_pts))
        else: self.lblLidNote.setText("Auto eyelid '%s' in use. Place ≥3 points on the lid to override it."%self._mode())
    CTR_COLS=((0,0,255),(255,0,255),(0,200,255),(160,255,160),(0,255,0),(180,180,180))   # BGR per centre method (pure cyan is reserved for repaired sensor pixels)
    def _relUpdate(self,a):
        """expected error (px) of every edge point -> a['rel_px'], a['rel_mean'] (valid points), and the text in panel 5"""
        if not a.get('ok'): self.lblRel.setText("no pupil edge on this frame"); return
        try:
            import edge_reliability as ER
            if a.get('rel_px') is None: a['rel_px']=ER.expected_px(self.cur,a,lid_eval)
        except Exception as e: a['rel_px']=None; self.lblRel.setText("reliability not available: %s"%e); return
        if a['rel_px'] is None: self.lblRel.setText("reliability model file missing"); return
        v=~a['miss']; e=a['rel_px'][v]
        if not len(e): self.lblRel.setText("no valid edge points"); return
        a['rel_mean']=float(e.mean()); nd=int(a['rel_drop'].sum()) if a.get('rel_drop') is not None else 0
        self.lblRel.setText("this frame: expected edge error %.1f px on average | green %.0f %%, yellow (> %.0f px) %.0f %%, red ring (> %.0f px) %.0f %%%s"%(
            a['rel_mean'],100*(e<=REL_DOUBT).mean(),REL_DOUBT,100*((e>REL_DOUBT)&(e<=REL_BAD)).mean(),REL_BAD,100*(e>REL_BAD).mean()," | left out: %d points"%nd if nd else ""))
    def _plotProfile(self,a):
        """r(theta) for the shown method (green) and the other (orange) about the SAME chosen centre."""
        st=dict(ok=bool(a.get('ok')),P=None,A=None,title="",tcol=(0,0,0),faded=False,sel=self.selAng,xl="")
        if a.get('ok'):
            st['P']=np.asarray(a['prof'],float); alt=a.get('alt'); st['pm']=a.get('method'); st['am']=(alt or {}).get('method')
            if alt is not None and 'prof' in alt: st['A']=np.asarray(alt['prof'],float)
            full=self._blinkAt(self.fi)==2; st['faded']=full
            t="%s  non-circ %.2f%%  cov %.0f%%"%(a['method'],a['nc'],a['cov'])
            if st['A'] is not None: t+="   |   %s  non-circ %.2f%%  cov %.0f%%"%(alt['method'],alt['nc'],alt['cov'])
            st['title']=("FULL BLINK - excluded from output (faded)   " if full else "")+t+"   (centre: %s)"%self.cbCenter.currentText()
            st['tcol']=(192,57,43) if full else (0,0,0)
        else:
            st['title']="no pupil" if not self._blinkAt(self.fi) else "no pupil (blink)"
        st['xl']="angle (deg; 0 = right, 90 = down, 270 = up)"+("   |  "+self._selInfo(a) if self.selAng is not None else
                 "   |  click the plot or the image to link a location (right-click clears)")
        self._rstate=st; self._drawRPlot()
        self._wfStore(self.fi,a); self._drawWF()
    def _wfStore(self,i,a):
        if not a.get('ok') or a.get('prof') is None: return
        d={a['method']:np.asarray(a['prof'],float)}
        if a.get('alt') is not None and a['alt'].get('prof') is not None: d[a['alt']['method']]=np.asarray(a['alt']['prof'],float)
        self._wf[int(i)]=d
    def _wfLoad(self):
        """rows already measured in earlier sessions (frames.jsonl keeps both methods' 360-angle profiles)."""
        self._wf={}
        f=os.path.join(self._recDir() or "","frames.jsonl")
        if not os.path.exists(f): return
        try:
            for line in open(f):
                e=json.loads(line); ms=(e.get('measure') or {}).get('methods') or []
                d={m['method']:np.array([np.nan if v is None else v for v in m['profile_px']],float) for m in ms if m.get('profile_px')}
                if d: self._wf[int(e['frame'])]=d
        except Exception as ex: self.lblStat.setText("waterfall: frames.jsonl unreadable (%s)"%ex)
    def _drawWF(self):
        if not hasattr(self,'wf') or not self.path: return
        w=max(self.wf.width(),300); h=self.wf.height(); N=self.WF_N; top=int(self.fi); L=self.WF_LIM
        head=16; strip=12; gap=6; pw=(w-strip-3*gap)//2; hh=h-head-2
        img=np.full((h,w,3),34,np.uint8)
        fr=top-np.arange(N)                                        # row r = frame top-r
        j=getattr(self,'_meta',None) or {}; on,off=j.get('stim_on_clip_s'),j.get('stim_off_clip_s')
        S=np.full((N,2,3),34,np.uint8)
        for r,f in enumerate(fr):
            if f<0: continue
            if on is not None and on*self.fps<=f<=(off if off is not None else 1e9)*self.fps: S[r,0]=(255,200,0)
            bk=self._blinkAt(int(f)); S[r,1]={0:(34,34,34),1:(255,150,20),2:(220,40,40),3:(250,200,200)}[bk]
        img[head:head+hh,gap:gap+strip]=cv2.resize(S,(strip,hh),interpolation=cv2.INTER_NEAREST)
        for k,name in enumerate(("shadow-proof","gradient") if self.cbProof.isChecked() else ("gradient","intensity")):
            A=np.full((N,NANG,3),48,np.uint8); A[fr<0]=18
            for r,f in enumerate(fr):
                d=self._wf.get(int(f))
                if not d or name not in d: continue
                p=d[name]; m=np.isfinite(p)
                if m.sum()<10: A[r]=120; continue
                t=np.clip((p-np.nanmean(p))/L,-1,1); t[~m]=0
                pos=np.clip(t,0,1); neg=np.clip(-t,0,1)
                row=np.stack([255*(1-neg),255*(1-pos-neg),255*(1-pos)],1)   # RGB: red out, white 0, blue in
                row[~m]=120
                if self._blinkAt(int(f))==2: row=row*0.35                    # full blink: not in the output
                A[r]=row.astype(np.uint8)
            x0=gap+strip+gap+k*(pw+gap)
            img[head:head+hh,x0:x0+pw]=cv2.resize(A,(pw,hh),interpolation=cv2.INTER_NEAREST)
            if self.selAng is not None:
                xs=x0+int(self.selAng/360*pw); img[head:head+hh,max(xs-1,0):xs+1]=(31,111,209)
            for a_ in (90,180,270): img[head:head+hh,x0+int(a_/360*pw)]=(img[head:head+hh,x0+int(a_/360*pw)]*0.6).astype(np.uint8)
            al=self._anatLabels(); tag=("   left edge %s, right edge %s"%(al[0],al[180]) if al else "")
            cv2.putText(img,"%s   (top = frame %d)%s"%(name,top,("   0 deg = "+al[0]+", 180 = "+al[180]) if al else ""),(x0+2,12),cv2.FONT_HERSHEY_SIMPLEX,0.38,(230,230,230),1,cv2.LINE_AA)
        cv2.putText(img,"+-%.0fpx"%L,(w-60,12),cv2.FONT_HERSHEY_SIMPLEX,0.38,(230,230,230),1,cv2.LINE_AA)
        self._wfGeom=(head,hh,gap+strip+gap,pw,gap,N,top)
        qi=G.QImage(img.data,w,h,3*w,G.QImage.Format_RGB888); self.wf.setPixmap(G.QPixmap.fromImage(qi.copy()))
    def _wfClick(self,e):
        if self._wfGeom is None: return
        head,hh,x0,pw,gap,N,top=self._wfGeom; x,y=e.pos().x(),e.pos().y()
        if y<head: return
        r=int((y-head)/hh*N); xr=x-x0
        k=0 if xr<pw else 1; xa=xr-k*(pw+gap)
        if 0<=xa<pw: self.selAng=float(xa/pw*360)
        self.goto(top-r)
    def _wfWheel(self,e):
        self.WF_LIM=float(min(30,max(1,self.WF_LIM*(0.8 if e.angleDelta().y()>0 else 1.25)))); self._drawWF()
    def _selInfo(self,a):
        """Text for the selected angle: radius of each boundary method there (NaN = missing at that angle)."""
        if self.selAng is None or not a.get('ok'): return ""
        k=int(self.selAng)%NANG; r1=a['prof'][k]; t="  angle %.0f°: %s r=%s"%(self.selAng,a['method'],"%.1f"%r1 if np.isfinite(r1) else "missing")
        if a.get('alt') is not None and 'prof' in a['alt']:
            r2=a['alt']['prof'][k]; t+=", %s r=%s"%(a['alt']['method'],"%.1f"%r2 if np.isfinite(r2) else "missing")
        return t
    def _anatLabels(self):
        """{angle: label} for the shown eye. Image left/right = the subject's anatomical left/right (Valentin 2026-12-20,
        inner canthus): left eye nasal = image RIGHT (0 deg), right eye nasal = image LEFT (180 deg). 90 = inferior, 270 = superior."""
        eye=((getattr(self,'_meta',None) or {}).get('eye') or "").upper()
        if not eye: b=os.path.basename(self.path or "").upper(); eye="LEFT" if "LEFT" in b else ("RIGHT" if "RIGHT" in b else "")
        if eye=="LEFT": return {0:"nasal",90:"inferior",180:"temporal",270:"superior",360:"nasal"}
        if eye=="RIGHT": return {0:"temporal",90:"inferior",180:"nasal",270:"superior",360:"temporal"}
        return {}
    def _drawRPlot(self):
        st=self._rstate
        if st is None or not hasattr(self,'rplot'): return
        w=max(self.rplot.width(),300); h=self.rplot.height(); L,Rm,T,B=48,10,20,32
        img=np.full((h,w,3),250,np.uint8); pw,ph=w-L-Rm,h-T-B
        cv2.rectangle(img,(L,T),(L+pw,T+ph),(255,255,255),-1)
        vals=np.concatenate([v[np.isfinite(v)] for v in (st['P'],st['A']) if v is not None]) if st['P'] is not None else np.zeros(0)
        if vals.size: lo,hi=np.percentile(vals,1),np.percentile(vals,99); pad=max(3.0,0.15*(hi-lo)); y0,y1=lo-pad,hi+pad
        else: y0,y1=0.0,1.0
        X=lambda ang: (L+np.asarray(ang,float)/360.0*pw)
        Y=lambda r: (T+ph-(np.asarray(r,float)-y0)/(y1-y0)*ph)
        F=cv2.FONT_HERSHEY_SIMPLEX
        for g in range(0,361,45):
            x=int(round(X(g))); cv2.line(img,(x,T),(x,T+ph),(225,225,225),1)
            lab=self._anatLabels().get(g)
            cv2.putText(img,str(g)+(" "+lab if lab else ""),(x-8,T+ph+13),F,0.36,(150,40,120) if lab else (60,60,60),1,cv2.LINE_AA)
        if vals.size:
            step=[1,2,5,10,20,50,100][int(np.searchsorted([1,2,5,10,20,50,100],(y1-y0)/5.0))] if (y1-y0)/5.0<=100 else 200
            for v in np.arange(np.ceil(y0/step)*step,y1,step):
                y=int(round(Y(v))); cv2.line(img,(L,y),(L+pw,y),(225,225,225),1)
                cv2.putText(img,("%g"%v),(4,y+4),F,0.34,(60,60,60),1,cv2.LINE_AA)
        def col(c): return tuple(int(255-(255-v)*0.2) for v in c) if st['faded'] else c
        ang=np.arange(NANG)+0.5
        for prof,c,lw in ((st['A'],(224,123,20),1),(st['P'],(26,158,26),2)):
            if prof is None: continue
            ok=np.isfinite(prof); xs=X(ang); ys=Y(np.where(ok,prof,0))
            segs=[]; cur=[]
            for k in range(NANG):
                if ok[k]: cur.append((int(round(xs[k])),int(round(ys[k]))))
                elif cur: segs.append(np.array(cur,np.int32)); cur=[]
            if cur: segs.append(np.array(cur,np.int32))
            cv2.polylines(img,[sg for sg in segs if len(sg)>1],False,col(c),lw,cv2.LINE_AA)
            if ok.any():
                ym=int(round(Y(np.nanmean(prof))))
                for x in range(L,L+pw,8): cv2.line(img,(x,ym),(min(x+3,L+pw),ym),col(c),1)
        if st['sel'] is not None:
            x=int(round(X(st['sel']))); cv2.line(img,(x,T),(x,T+ph),(31,111,209),1)
            k=int(st['sel'])%NANG
            for prof in (st['P'],st['A']):
                if prof is not None and np.isfinite(prof[k]): cv2.circle(img,(x,int(round(Y(prof[k])))),5,(31,111,209),2,cv2.LINE_AA)
        cv2.rectangle(img,(L,T),(L+pw,T+ph),(120,120,120),1)
        # legend (2026-12-20): which colour is which boundary method, in the strip ABOVE the plot (never over data)
        lx=L+pw-400; yy=T-10
        for k_,(nm,c_) in enumerate(((st.get('pm') or "gradient",(26,158,26)),(st.get('am') or "intensity",(224,123,20)))):
            x_=lx+k_*200; cv2.line(img,(x_,yy),(x_+26,yy),c_,3,cv2.LINE_AA)
            cv2.putText(img,{"gradient":"gradient (edge)","intensity":"intensity (dark outline)"}.get(nm,nm),(x_+32,yy+4),F,0.4,(30,30,30),1,cv2.LINE_AA)
        cv2.putText(img,st['title'][:max(10,int((w-460)/6.2))],(L,T-6),F,0.4,st['tcol'],1,cv2.LINE_AA)
        cv2.putText(img,st['xl'][:int(w/6.0)],(L,h-5),F,0.36,(40,40,40),1,cv2.LINE_AA)
        self._rgeom=(L,pw); qi=G.QImage(img.data,w,h,3*w,G.QImage.Format_RGB888); self.rplot.setPixmap(G.QPixmap.fromImage(qi.copy()))
    def _plotClick(self,ev):
        """Click on the r(theta) plot -> select that angle (shown on the image as a ray). Right-click clears."""
        if self._rgeom is None: return
        L,pw=self._rgeom; x=ev.pos().x()
        if ev.button()==C.Qt.RightButton: self.selAng=None
        elif L<=x<=L+pw: self.selAng=float(np.clip((x-L)/pw*360.0,0,359.999))
        else: return
        self.redraw()
    LID_MODES=(("off","off"),("shadow","shadow"),("slit","slit"),("lid","lid [He]"),("lid+lash","lid+lash [He]"),("contact","contact"),("margin","margin [best vs hand-drawn]"),("lid+lash+sam","lid+lash [He], SAM picks the edge"))
    def _mode(self): return self.cbMode.currentData()
    def _setMode(self,key):
        i=self.cbMode.findData(key)
        if i<0: i=self.cbMode.findText(key)            # also accept a label
        if i>=0: self.cbMode.setCurrentIndex(i)
    def _heShape(self):
        """User-given He shape: the manual lid's curve, if chosen and placed (works with the override off)."""
        return lid_coef(self.manual_up) if (self.cbHeShape.currentIndex()==1 and self.manual_up is not None) else None   # He's prior needs a parabola
    def _manualOn(self):
        return self.manual_up is not None and self.cbUseManual.isChecked()
    def _params(self,g=None):
        """Every analysis parameter from the UI, as analyze() kwargs: one place, used by view, track and export.
        Pass the frame g to get the manual lid tracked onto it."""
        scope={"slit-band":"band","shadow-lift":"shadow","shadow-model":"model"}.get(self.cbScope.currentText(),"global")
        return dict(dark_off=self.slDark.value(),glint_th=self.slGl.value(),glare_pad=self.slGlare.value(),
                    lid_mode=self._mode(),reject_pct=self.slRej.value(),flatten=self.cbFlat.isChecked(),
                    flat_strength=self.slFlat.value()/100.0,manual_up=self._lidFor(g),flat_scope=scope,
                    conf_thr=self.slConf.value(),depth_scale=self.slDepth.value(),boundary="shadow-proof" if self.cbProof.isChecked() else self.cbBound.currentText(),
                    track_manual=False,track_base=0.0,      # lid tracking is done here (_lidFor), not by slit_fit
                    grad_win=self.slWin.value(),grad_min=self.slMinG.value()/10.0,
                    limbus=self.cbLimb.isChecked(),he_shape=self._heShape(),
                    he_ver="2009" if self.cbHeVer.currentIndex()==1 else "2008",
                    center=self.cbCenter.currentText(),        # compare: only the live view (see redraw)
                    spike_px=float(self.slSpike.value()),lid_band=float(self.slLidBand.value()),
                    min_conf=self.slMinConf.value()/100.0,
                    defects=getattr(self,'deadpts',None),defect_pad=self.slDefect.value(),
                    lower={"off":"off"}.get(self.cbLower.currentText(),"auto"),
                    manual_lo=self.manual_lo if self.cbLower.currentText()=="manual" else (self._samLower(self.fi) if self.cbLower.currentText()=="SAM" else None),
                    sam_up=self._samUpper(self.fi) if self._mode()=="lid+lash+sam" else None,
                    rel_max=self.slRel.value()/10.0 if self.cbRelDrop.isChecked() else None)
    def _row2(self,a,b):
        w=W.QWidget(); h=W.QHBoxLayout(w); h.setContentsMargins(0,0,0,0); h.addWidget(a,2); h.addWidget(b,1); return w
    # ---- manual lid placement (human-in-the-loop) ----
    def _lowerToggle(self,on):
        if on and getattr(self,'bLash',None) is not None and self.bLash.isChecked(): self.bLash.setChecked(False)
        self.bPlaceLo.setText("✎ placing LOWER… (click pts)" if on else "✎ place LOWER lid")
        if on and self.bPlaceLid.isChecked(): self.bPlaceLid.setChecked(False)
    def _fitLower(self):
        if len(self.manual_lo_pts)>=3: self.manual_lo=lid_from_points(self.manual_lo_pts)   # spline through ALL clicks
        elif len(self.manual_lo_pts)==2:
            xs=np.array([q[0] for q in self.manual_lo_pts],float); ys=np.array([q[1] for q in self.manual_lo_pts],float)
            self.manual_lo=np.r_[0.0,np.polyfit(xs,ys,1)]
        else: self.manual_lo=None
    def _lowerClear(self,*_):
        self.manual_lo_pts=[]; self.manual_lo=None
        if self.cbLower.currentText()=="manual": self.cbLower.setCurrentIndex(0)
        self.redraw()
    def _manualToggle(self,on):
        if on and getattr(self,'bLash',None) is not None and self.bLash.isChecked(): self.bLash.setChecked(False)
        if on and getattr(self,'bPlaceLo',None) is not None and self.bPlaceLo.isChecked(): self.bPlaceLo.setChecked(False)
        self.bPlaceLid.setText("✎ placing… (click pts)" if on else "✎ place lid (click pts)")
    QUEUE_FILE=os.environ.get("IRIS_QUEUE","D:/Komisaruk_Lab/Iris Study/LID_COVARIATE/review_queue/queue.json")
    def _qProgFile(self):
        return os.path.join(self.REC_ROOT,"_review_queue","progress.json")
    def _qLoad(self,*_):
        try:
            self.queue=json.load(open(self.QUEUE_FILE))["items"]
            f=self._qProgFile(); self.qprog=json.load(open(f)) if os.path.exists(f) else {}
        except Exception as ex: self.lblQ.setText("queue not loaded: %s"%ex); return
        self._qGo(self._qNextOpen(-1))
    def _qNextOpen(self,i):
        for k in range(i+1,len(self.queue)):
            if str(self.queue[k]["id"]) not in self.qprog: return k
        return min(i+1,len(self.queue)-1)
    def _qGo(self,k):
        if not self.queue or k<0 or k>=len(self.queue): return
        self.qi=k; it=self.queue[k]
        if os.path.normcase(os.path.abspath(str(self.path or "")))!=os.path.normcase(os.path.abspath(it["clip"])):
            if not os.path.exists(it["clip"]): self.lblQ.setText("clip missing: %s"%it["clip"]); return
            self.load(it["clip"])
        self.goto(int(it["frame"]))
        a,b,c=it["border"]; cx,cy,R=it["pupil"]
        xs=np.linspace(cx-1.3*R,cx+1.3*R,7)
        self._prefilling=True
        try:
            if self.bPlaceLid.isChecked(): self.bPlaceLid.setChecked(False)
            self.cbLidCurve.setCurrentIndex(0); self.cbUseManual.setChecked(True)
            self.manual_pts=[(float(x),float(a*x*x+b*x+c)) for x in xs]; self._fitManual(); self._lidSource="auto_prefill"
        finally: self._prefilling=False
        done=sum(1 for q in self.queue if str(q["id"]) in self.qprog)
        v=self.qprog.get(str(it["id"]),{}).get("verdict")
        self.lblQ.setText("item %d/%d (reviewed %d)  P%d  %s %s %s  frame %d  t=%+.1f s from onset\nwhy: %s%s"%(
            k+1,len(self.queue),done,it["priority"],it["subject"],it["eye"],it["task"],it["frame"],it["t_from_onset"],it["why"],
            "   [already: %s]"%v if v else ""))
        self.redraw()
    def _qVerdict(self,verdict):
        if not self.queue or self.qi<0: return
        it=self.queue[self.qi]
        self.qprog[str(it["id"])]=dict(verdict=verdict,time=__import__("datetime").datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),clip=os.path.basename(it["clip"]),
                                         frame=it["frame"],source=self._lidSource,pts=[[round(x,1),round(y,1)] for x,y in self.manual_pts])
        f=self._qProgFile(); os.makedirs(os.path.dirname(f),exist_ok=True); json.dump(self.qprog,open(f,"w"),indent=0)
        self._qGo(self._qNextOpen(self.qi))
    def _pairToggle(self,on):
        if on and getattr(self,'bLash',None) is not None and self.bLash.isChecked(): self.bLash.setChecked(False)
        if on and self.bPlaceLid.isChecked(): self.bPlaceLid.setChecked(False)
        if on and self.bPlaceLo.isChecked(): self.bPlaceLo.setChecked(False)
        self._pairPend=None
        self.bPair.setText("✎ pairing… (lash, then shadow)" if on else "✎ lash → shadow pairs"); self.redraw()
    def _pairFile(self):
        d=self._recDir(); return os.path.join(d,"lash_shadow_pairs.json") if d else None
    def _pairSave(self):
        f=self._pairFile(); n=sum(len(v) for v in self.pairs.values())
        self.lblPair.setText("pairs: %d (this frame %d)"%(n,len(self.pairs.get(self.fi,[]))))
        if not f: return
        os.makedirs(os.path.dirname(f),exist_ok=True)
        json.dump({"what":"lash point (lx,ly) and the same point on its shadow (sx,sy), full-frame px, per clip frame",
                   "video":self.path,"pairs":{str(k):v for k,v in sorted(self.pairs.items())}},open(f,"w"),indent=1)
    def _pairLoad(self):
        self.pairs={}; self._pairPend=None; f=self._pairFile()
        try:
            if f and os.path.exists(f): self.pairs={int(k):v for k,v in json.load(open(f))["pairs"].items()}
        except Exception as ex: self.lblStat.setText("pairs not loaded: %s"%ex)
        self.lblPair.setText("pairs: %d"%sum(len(v) for v in self.pairs.values()))
        # SUGGESTED pairs from the lash-depth analysis (read only; shown thin orange, for you to confirm by clicking your own)
        self.sugg={}; base=os.path.splitext(os.path.basename(str(self.path or "")))[0]
        root=os.environ.get("IRIS_SUGG","D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth")
        files=glob.glob(os.path.join(root,"**","suggested_pairs_%s.json"%base),recursive=True)
        if base=="BN_070622_LEFT_V0215_20780207_165810_06_L_Scratch": files+=glob.glob(os.path.join(root,"auto_pairs_f531_v3.json"))
        for f in files:
            try:
                for k,v in json.load(open(f))["pairs"].items(): self.sugg.setdefault(int(k),[]).extend(v)
            except Exception: pass
    def _manualClear(self,*_):
        self.manual_pts=[]; self.manual_up=None; self.manual_base=0.0; self._need_base=False; self.lid_ref=None; self.redraw()
    # ---- manual lid TRACKING by image registration ----
    # The clicked lid is followed by template-matching the image patch around it, captured on the CLICK
    # frame, into each new frame. Always matched against the click frame (never frame-to-frame), so it
    # cannot drift. (The old method followed slit_fit's lash-base parabola, whose tilt jumps frame to frame
    # on this eye: the lid moved 27 px between two identical frames.) Weak match -> hold last good shift.
    LID_SEARCH=40        # px searched up/down (half that sideways)
    LID_MIN_SCORE=0.5    # normalized cross-correlation below this = lost (blink, occlusion)
    def _lidBand(self,g):
        xs=[p[0] for p in self.manual_pts]; xx=np.arange(int(min(xs)),int(max(xs))+1); yy=lid_eval(self.manual_up,xx)
        H,Wd=g.shape
        return max(0,int(xx[0])),max(0,int(yy.min())-35),min(Wd,int(xx[-1])),min(H,int(yy.max())+15)
    def _captureLidRef(self,g):
        """Store the image patch around the clicked lid at THIS frame (the click frame)."""
        x0,y0,x1,y1=self._lidBand(g)
        if x1-x0<20 or y1-y0<20: self.lid_ref=None; return
        self.lid_ref=dict(patch=cv2.GaussianBlur(g,(0,0),1.5)[y0:y1,x0:x1].copy(),x0=x0,y0=y0,frame=self.fi)
        self._lidShift=(0.0,0.0,1.0,False)
        try:
            os.makedirs(self.liveDir,exist_ok=True)
            np.savez(os.path.join(self.liveDir,"lid_ref.npz"),patch=self.lid_ref['patch'],x0=x0,y0=y0,frame=self.fi,
                     video=str(self.path),pts=np.array(self.manual_pts,float),kind=self._lidKind())
            if self.path:
                d=self._recDir(); os.makedirs(d,exist_ok=True)
                np.savez(os.path.join(d,"lidref_f%06d.npz"%self.fi),patch=self.lid_ref['patch'],x0=x0,y0=y0,frame=self.fi,pts=np.array(self.manual_pts,float),kind=self._lidKind(),
                         source=getattr(self,'_lidSource','hand'))   # 'auto_prefill' = review-queue prefill, not a hand tracing
        except Exception: pass
    def _loadLidRef(self,video):
        """Reuse the saved click-frame patch on restore, if it belongs to these exact points on this video."""
        try:
            z=np.load(os.path.join(self.liveDir,"lid_ref.npz"))
            if str(z['video'])==str(video) and np.allclose(z['pts'],np.array(self.manual_pts,float)):
                self.lid_ref=dict(patch=z['patch'],x0=int(z['x0']),y0=int(z['y0']),frame=int(z['frame'])); self._lidShift=(0.0,0.0,1.0,False)
                return True
        except Exception: pass
        return False
    # ---- LASH LINE: separate from the lid, never in the settings, the record keyframes or the pupil measurement ----
    def _lashKind(self): return "top" if self.cbLashKind.currentIndex()==0 else "bottom"
    def _lashOf(self):
        d=self._recDir()
        if d and (self.lash is None or self.lash.f!=__import__("os").path.join(d,"lash_line.json")):
            import lash_line; self.lash=lash_line.LashLine(d,str(self.path))
        return self.lash
    def _lashGray(self,i): return self.cur if i==self.fi else self.frame(i)
    def _lashToggle(self,on):
        if on: self.bPlaceLid.setChecked(False); self.bPlaceLo.setChecked(False); self.bPair.setChecked(False); self.cbShowLash.setChecked(True)
        self.redraw()
    def _lashClear(self,*_):
        L=self._lashOf()
        if L is not None: L.set(self._lashKind(),self.fi,[]); self.redraw()
    def _lashClick(self,ix,iy,right):
        L=self._lashOf(); k=self._lashKind(); P=list(L.P[k].get(self.fi,[]))
        if right: P=P[:-1]
        else: P.append((float(ix),float(iy)))
        L.set(k,self.fi,P); self.redraw()
    def _lashDraw(self,vis):
        self.lblLash.setText("")
        if not self.cbShowLash.isChecked(): return
        try:
            L=self._lashOf()
            if L is None: return
            say=[]
            for k,col in (("top",(0,150,255)),("bottom",(0,220,255))):
                if not L.P[k]: continue
                r=L.at(k,self.fi,self.cur,self._lashGray)
                if r is not None:
                    q=np.c_[r['xs'],r['ys']]; q=q[np.isfinite(q[:,1])]; cv2.polylines(vis,[(q*16).round().astype(np.int32)],False,col,2,cv2.LINE_AA,4)
                say.append(k+": "+("not found here" if r is None else "drawn here" if r['frm']==self.fi else "from frame %d, match %.2f"%(r['frm'],r['match'])))
                for x,y in L.P[k].get(self.fi,[]): cv2.circle(vis,(int(x),int(y)),4,col,-1)
            self.lblLash.setText("lash line  "+" | ".join(say) if say else "")
        except Exception as ex: self.lblLash.setText("lash line: %s"%ex)
    def _ptsShown(self):
        """the clicks where the lid is NOW (moved / bent with it)."""
        L=getattr(self,'lid_ref',None)
        if L is None or not self.cbTrackLid.isChecked() or L['frame']==self.fi: return list(self.manual_pts)
        dx,dy=self._lidShift[:2]; return [(x+dx,y+dy) for x,y in self.manual_pts]
    def _trackLid(self,g):
        r=self.lid_ref; S=self.LID_SEARCH; ph,pw=r['patch'].shape; H,Wd=g.shape
        sx0=max(0,r['x0']-S//2); sy0=max(0,r['y0']-S); sx1=min(Wd,r['x0']+pw+S//2); sy1=min(H,r['y0']+ph+S)
        reg=cv2.GaussianBlur(g,(0,0),1.5)[sy0:sy1,sx0:sx1]
        if reg.shape[0]<ph or reg.shape[1]<pw: return None
        res=cv2.matchTemplate(reg,r['patch'],cv2.TM_CCOEFF_NORMED); _,sc,_,loc=cv2.minMaxLoc(res)
        return float(sx0+loc[0]-r['x0']),float(sy0+loc[1]-r['y0']),float(sc)
    def _lidFor(self,g,i=None):
        """The manual lid as it applies to frame g: the clicked curve moved by the tracked shift, or None if off.
"""
        if not self._manualOn(): return None
        if not self.cbTrackLid.isChecked() or getattr(self,'lid_ref',None) is None or g is None: return self.manual_up
        t=self._trackLid(g)
        if t is not None and t[2]>=self.LID_MIN_SCORE: self._lidShift=(t[0],t[1],t[2],False)
        else: self._lidShift=(self._lidShift[0],self._lidShift[1],t[2] if t else 0.0,True)    # lost: hold last good
        dx,dy=self._lidShift[:2]
        return lid_shift(self.manual_up,dx,dy)     # y(x-dx)+dy: the clicks shifted, same spline (legacy: same parabola)
    def _lidKind(self):
        return getattr(self.manual_up,'kind','poly') if self.manual_up is not None else None
    def _curveChanged(self,*_):
        """another curve type through the SAME clicks: the clicks still belong to the frame they were made on.
        (Until 2026-12-29 changing it on another frame re-anchored the lid there, at the old place.)"""
        nb=self._need_base; self._fitManual()
        if not getattr(self,'_applying',False) and self.lid_ref is not None and self.lid_ref.get('frame')!=self.fi: self._need_base=nb   # by hand only: saved clips load as before
        self.redraw()
    def _fitManual(self):
        if not getattr(self,'_prefilling',False): self._lidSource="hand"   # any click/drag/restore = your lid
        mode=self.cbLidCurve.currentIndex() if getattr(self,'cbLidCurve',None) is not None else 0
        if mode==0 and len(self.manual_pts)>=3:            # flexible arc (default)
            try: self.manual_up=ArcCurve(self.manual_pts)
            except Exception: self.manual_up=None
        elif mode==1 and len(self.manual_pts)>=3:
            P=np.asarray(self.manual_pts,float)            # parabola: least-squares fit (legacy polyfit coefficients)
            self.manual_up=np.polyfit(P[:,0],P[:,1],2) if np.ptp(P[:,0])>1 else None
        else:
            self.manual_up=lid_from_points(self.manual_pts)   # spline through ALL clicks (>= 3), so the whole contour is right
        self._need_base=True   # recompute the tracking baseline at THIS frame so the lid sits on the clicks here
    def _labelToImg(self,px,py):
        if not hasattr(self,'_visHW'): return None,None
        ch,cw=self._visHW; lw,lh=self.view.width(),self.view.height()
        sc=min(lw/cw,lh/ch); ox,oy=(lw-cw*sc)/2,(lh-ch*sc)/2; x0,y0=self._cropXY
        return x0+(px-ox)/sc, y0+(py-oy)/sc
    def _crop(self,vis):
        H,W=vis.shape[:2]; z=max(1.0,self.zoom)
        cw=int(round(W/z)); ch=int(round(H/z))
        cx=self.cx_v if self.cx_v is not None else W/2; cy=self.cy_v if self.cy_v is not None else H/2
        x0=int(min(max(0,cx-cw/2),max(0,W-cw))); y0=int(min(max(0,cy-ch/2),max(0,H-ch)))
        self._cropXY=(x0,y0); self._visHW=(ch,cw)
        return vis[y0:y0+ch, x0:x0+cw]
    def onViewClick(self,e):
        if e.button()==C.Qt.MiddleButton:                      # start pan
            cx=self.cx_v if self.cx_v is not None else self._visHW[1]/2+self._cropXY[0]
            cy=self.cy_v if self.cy_v is not None else self._visHW[0]/2+self._cropXY[1]
            self._panstart=(e.pos().x(),e.pos().y(),cx,cy); return
        ix,iy=self._labelToImg(e.pos().x(),e.pos().y())
        if ix is None: return
        if self.bLash.isChecked(): self._lashClick(ix,iy,e.button()==C.Qt.RightButton); return      # the lash line, not the lid
        if self.bPair.isChecked():                             # lash -> shadow pairs
            L=self.pairs.setdefault(self.fi,[])
            if e.button()==C.Qt.RightButton:
                if self._pairPend is not None: self._pairPend=None
                elif L: L.pop()
            elif self._pairPend is None: self._pairPend=(ix,iy)
            else: L.append([round(self._pairPend[0],1),round(self._pairPend[1],1),round(ix,1),round(iy,1)]); self._pairPend=None
            if not L: self.pairs.pop(self.fi,None)
            self._pairSave(); self.redraw(); return
        if self.bPlaceLo.isChecked():                          # placing the LOWER lid
            if e.button()==C.Qt.RightButton:
                if self.manual_lo_pts: self.manual_lo_pts.pop()
            else: self.manual_lo_pts.append((ix,iy))
            self._fitLower()
            if self.manual_lo is not None and self.cbLower.currentText()!="manual": self.cbLower.setCurrentText("manual")
            self.redraw(); return
        if not self.bPlaceLid.isChecked() and e.button()==C.Qt.LeftButton and self._manualOn() and self.manual_pts:
            dx,dy=(self._lidShift[:2] if (self.cbTrackLid.isChecked() and self.lid_ref is not None) else (0.0,0.0))
            xs=[q[0] for q in self.manual_pts]
            yl=lid_eval(self.manual_up,ix-dx)+dy
            if min(xs)-60<=ix-dx<=max(xs)+60 and abs(yl-iy)<25:
                # grab the lid AS SHOWN on this frame (clicked curve + tracked shift)
                self._lidDrag=(ix,iy,self._ptsShown()); return
        if not self.bPlaceLid.isChecked():
            # click on the image -> select the angle of that point about the measurement centre (shown on the
            # r(theta) plot); right-click clears. Angle convention as the plot: 0 = right, 90 = down.
            a=self._lastA
            if e.button()==C.Qt.RightButton: self.selAng=None
            elif e.button()==C.Qt.LeftButton and a is not None and a.get('ok'):
                Pc=a['to_corr'](np.array([[ix,iy]]))[0] if 'to_corr' in a else np.array([ix,iy]); cc=a.get('cc',(a['cx'],a['cy']))
                self.selAng=float(np.degrees(np.arctan2(Pc[1]-cc[1],Pc[0]-cc[0]))%360)     # angle in the profile's frame
            self.redraw(); return
        self.manual_pts=self._ptsShown()                 # on another frame: correct the line as shown HERE
        if e.button()==C.Qt.RightButton:
            if self.manual_pts: self.manual_pts.pop()
        else: self.manual_pts.append((ix,iy))
        self._fitManual(); self.redraw()
    def onViewDrag(self,e):
        if getattr(self,'_lidDrag',None) is not None:
            ix,iy=self._labelToImg(e.pos().x(),e.pos().y())
            if ix is None: return
            x0,y0,P=self._lidDrag
            self.manual_pts=[(x+ix-x0,y+iy-y0) for x,y in P]; self._fitManual(); self._lidShift=(0.0,0.0,1.0,False)
            self.redraw(); return
        if self._panstart is None or self.zoom<=1.0: return
        lw,lh=self.view.width(),self.view.height(); ch,cw=self._visHW; sc=min(lw/cw,lh/ch)
        sx,sy,cx0,cy0=self._panstart
        self.cx_v=cx0-(e.pos().x()-sx)/sc; self.cy_v=cy0-(e.pos().y()-sy)/sc; self.redraw()
    def onViewRelease(self,e):
        self._panstart=None; self._lidDrag=None
    def onWheel(self,e):
        ix,iy=self._labelToImg(e.pos().x(),e.pos().y()); d=e.angleDelta().y()
        self.zoom=min(8.0,max(1.0,self.zoom*(1.25 if d>0 else 0.8)))
        if self.zoom<=1.0: self.cx_v=self.cy_v=None
        elif ix is not None: self.cx_v,self.cy_v=ix,iy
        self.redraw()
    def onViewDouble(self,e):
        self.zoom=1.0; self.cx_v=self.cy_v=None; self._panstart=None; self.redraw()
    def remakeDet(self,*_):
        self.det=Detector2D(properties={"pupil_size_min":self.spMin.value(),"pupil_size_max":self.spMax.value()}); self.redraw()
    def openVid(self):
        d=C.QSettings("Komisaruk","IrisInspect").value("lastdir",r"C:\Komisaruk_Lab\Studies\Iris Study\iris\RAW")
        p,_=W.QFileDialog.getOpenFileName(self,"Open eye video",d,"Video (*.mp4 *.avi *.mov)")
        if not p: return
        C.QSettings("Komisaruk","IrisInspect").setValue("lastdir",os.path.dirname(p))
        self.load(p)
    def load(self,p):
        self.path=p; self.cap=cv2.VideoCapture(p); self.n=int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)); self._pos=0
        self._recLoad()                                # this clip's settings timeline + logs
        self._src=self._clipSource(p)                  # task clip -> its frames in the source recording (calibration)
        self.fps=self.cap.get(cv2.CAP_PROP_FPS) or 30; self.lblFile.setText(os.path.basename(p))
        self._clipInfo(p)                              # task, LabChart times, stimulus, comments (needs fps)
        self._samLoad()                                # SAM masks of the source recording, if computed
        self._pairLoad()                               # lash -> shadow pairs clicked for this clip
        self.slFrame.setRange(0,max(1,self.n-1))
        self._ensureDeadmap(p)                         # dead/hot-pixel map (cached per video)
        self._loadCalib(p)                             # blinks + whole-recording pixel map, if computed
        self._loadEye3d(p)                             # 3D eye model (pye3d), if computed
        # videos start with setup frames where no pupil is detectable -> jump to the first good frame
        self.lblStat.setText("finding first pupil frame..."); W.QApplication.processEvents()
        first=0
        if os.path.exists(os.path.splitext(p)[0]+".json"):   # a TASK clip starts at its LabChart label: show frame 0
            self.lblStat.setText("ready (task clip: frame 0 = task label)"); self.goto(0); return
        for i in range(0,min(self.n,5000),20):
            g=self.frame(i)
            if g is None: break
            pa=self._params(); pa.update(manual_up=None)      # same boundary method/params as the view; lid irrelevant here
            if analyze(g,self.det,**pa)['ok']: first=i; break
        self.lblStat.setText("ready (first pupil frame %d; repaired %d hot + %d dead px)"%(first,self.n_hot,self.n_dead)); self.goto(first)
    # ---- calibration pass (calib_pass.py): blinks + whole-recording pixel map, cached per video ----
    # ---- TASK CLIPS use the WHOLE-RECORDING calibration (blinks, pixel map, calibrated limbus, 3D eye model) ----
    # A clip is a new file, so its own cache key finds nothing; its sidecar .json + the manifest give where every
    # clip frame sits in the original Cloner part(s), and the per-frame calibration arrays are sliced from there.
    MAN_DIR="C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/manifests"; RAW_DIR="C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW"
    def _clipSource(self,p):
        """[(raw part path, raw part frames, first raw frame, first clip frame, n frames)] or None (not a task clip)."""
        side=os.path.splitext(p)[0]+".json"
        if not os.path.exists(side): return None
        try:
            j=json.load(open(side)); M=json.load(open(os.path.join(self.MAN_DIR,j['subject']+".json")))
            R=[r for r in M['recordings'] if r['id']==j['recording'] and r['eye']==j['eye']][0]
            f0=int(round(j['video_start_s']*R['fps'])); out=[]
            # 2026-12-23 (FINALFIX/RIGHT_EYE_FIX.md): the RIGHT REC recorder's PTS skips a slot every ~240 s, so
            # time*fps is NOT the decoded index the calibration cache uses (4-16 frames late). Gap-free files
            # (all LEFT Cloner files) keep the old formula unchanged.
            import frametime as _ft
            for part in R['parts']:
                p0=part['first_frame']/R['fps']
                if p0<=j['video_start_s']<p0+part['frames']/R['fps']:
                    pts=_ft.pts_list(os.path.join(self.RAW_DIR,j['subject'],part['file']),int(part['frames']))
                    if _ft.has_gaps(pts,R['fps']): f0=part['first_frame']+_ft.first_index_at(pts,float("%.6f"%(j['video_start_s']-p0)))
                    break
            for part in R['parts']:
                a=max(f0,part['first_frame']); e=min(f0+self.n,part['first_frame']+part['frames'])
                if e>a: out.append((os.path.join(self.RAW_DIR,j['subject'],part['file']),int(part['frames']),a-part['first_frame'],a-f0,e-a))
            return out or None
        except Exception as ex:
            self.lblStat.setText("clip source unknown: %s"%ex); return None
    @staticmethod
    def _coreEvents(z):
        pad=int(z['pad']) if 'pad' in z else 3; ev=z['events'].copy(); nfr=len(z['bright'])
        ev[:,0]=np.where(ev[:,0]>0,ev[:,0]+pad,0); ev[:,1]=np.where(ev[:,1]<nfr-1,ev[:,1]-pad,nfr-1); return ev
    def _calibFile(self,p=None,n=None):
        p=p or self.path; n=self.n if n is None else n
        key="calib_"+"".join(c if c.isalnum() else "_" for c in (os.path.basename(p)+"_"+str(n)))+".npz"
        return os.path.join(HERE,"_cache",key)
    def _loadCalib(self,p):
        self.calib=None
        if getattr(self,'_src',None): return self._loadCalibClip()
        cf=self._calibFile(p)
        if not os.path.exists(cf):
            self.lblCalib.setText("calibration: not run for this video (blinks unknown; old 40-frame pixel map in use)")
            self._drawTimeline(); return
        try:
            import calib_pass as cp
            z=np.load(cf); self.calib=dict(events=z['events'],fp=(z['bright'],z['dark']))   # fp: per-frame fingerprint for verified seeking
            # events in the cache include the pass's padding; keep the CORE blink and apply the user's margin
            pad=int(z['pad']) if 'pad' in z else 3; ev=z['events'].copy(); nfr=len(z['bright'])
            ev[:,0]=np.where(ev[:,0]>0,ev[:,0]+pad,0); ev[:,1]=np.where(ev[:,1]<nfr-1,ev[:,1]-pad,nfr-1)
            self.calib['core']=ev; self.calib['nfr']=nfr; self._applyBlinkMargin()
            # defects re-derived from the saved whole-recording pixel statistics (blob classification), so
            # older caches upgrade without re-running the pass
            hot,dead,blobs=cp.defect_blobs(z['pix_mean_dev'],z['pix_std']); self.calib['blobs']=blobs
            if 'limbus_x' in z:                       # calibrated limbus (pooled per segment + eye-motion track)
                lx,ly,lR=z['limbus_x'].copy(),z['limbus_y'].copy(),z['limbus_R'].copy(); T=z['limbus_segments']
                good,Rrec=cp.limbus_good_segments(T)
                for row,gd in zip(T,good):
                    if not gd: a_,b_=int(row[1]),int(row[2])+1; lx[a_:b_]=np.nan; ly[a_:b_]=np.nan; lR[a_:b_]=np.nan
                self.calib['limbus']=(lx,ly,lR); self.calib['limbus_info']=(int(good.sum()),len(good),Rrec,float(np.isfinite(lx).mean()))
            # the whole-recording map replaces the 40-frame, seek-based one
            self.deadpts=np.vstack([hot,dead]).astype(int) if (len(hot)+len(dead))>0 else np.zeros((0,2),int)
            self.n_hot,self.n_dead=len(hot),len(dead)
            nh=sum(1 for b in blobs if b[3]>0); nd=len(blobs)-nh
            ev=self.calib['events']; nf=int((ev[:,2]==2).sum()) if len(ev) else 0; npar=int((ev[:,2]==1).sum()) if len(ev) else 0
            mins=self.n/max(self.fps,1)/60
            li=self.calib.get('limbus_info')
            self.lblCalib.setText("calibration: %d full + %d partial blinks (%.1f/min); sensor defects: %d (%d hot, %d dead), %d px repaired; %s"
                                  %(nf,npar,(nf+npar)/max(mins,1e-6),len(blobs),nh,nd,len(hot)+len(dead),
                                    "limbus: %d/%d segments OK, R %.0f px, %.0f %% of frames"%(li[0],li[1],li[2],100*li[3]) if li else "limbus: not calibrated (re-run the pass)"))
        except Exception as e:
            self.lblCalib.setText("calibration load failed: %s"%e)
        self._applyBlinkSource()
        self._drawTimeline()
    def _loadCalibClip(self):
        """calibration for a task clip = slices of the source recording's caches (parts without one: unknown)."""
        import calib_pass as cp
        N=self.n; br=np.full(N,np.nan); dk=np.full(N,np.nan); core=[]; lx=np.full(N,np.nan); ly=lx.copy(); lR=lx.copy()
        info=None; got=[]; missing=[]; blobs=None; hot=dead=np.zeros((0,2))
        for raw,nraw,a,k,L in self._src:
            cf=self._calibFile(raw,nraw)
            if not os.path.exists(cf): missing.append(os.path.basename(raw)); continue
            z=np.load(cf); got.append("%s f%d-%d"%(os.path.basename(raw),a,a+L-1))
            br[k:k+L]=z['bright'][a:a+L]; dk[k:k+L]=z['dark'][a:a+L]
            for s_,e_,kk in self._coreEvents(z):
                if e_>=a and s_<a+L: core.append((max(0,s_-a)+k,min(L-1,e_-a)+k,kk))
            if blobs is None: hot,dead,blobs=cp.defect_blobs(z['pix_mean_dev'],z['pix_std'])
            if 'limbus_x' in z:
                X,Y,RR=z['limbus_x'].copy(),z['limbus_y'].copy(),z['limbus_R'].copy(); T=z['limbus_segments']; good,Rrec=cp.limbus_good_segments(T)
                for row,gd in zip(T,good):
                    if not gd: a_,b_=int(row[1]),int(row[2])+1; X[a_:b_]=np.nan; Y[a_:b_]=np.nan; RR[a_:b_]=np.nan
                lx[k:k+L]=X[a:a+L]; ly[k:k+L]=Y[a:a+L]; lR[k:k+L]=RR[a:a+L]; info=(int(good.sum()),len(good),Rrec)
        if not got:
            self.lblCalib.setText("calibration: NOT RUN for the source recording (%s) - blinks / limbus / 3D model unavailable"%", ".join(missing))
            self._drawTimeline(); return
        self.calib=dict(events=np.zeros((0,3),int),fp=(br,dk),core=np.array(core,int).reshape(-1,3),nfr=N,blobs=blobs)
        self._applyBlinkMargin()
        if info is not None:
            self.calib['limbus']=(lx,ly,lR); self.calib['limbus_info']=(info[0],info[1],info[2],float(np.isfinite(lx).mean()))
        self.deadpts=np.vstack([hot,dead]).astype(int) if (len(hot)+len(dead))>0 else np.zeros((0,2),int); self.n_hot,self.n_dead=len(hot),len(dead)
        ev=self.calib['events']; nf=int((ev[:,2]==2).sum()) if len(ev) else 0; npar=int((ev[:,2]==1).sum()) if len(ev) else 0
        li=self.calib.get('limbus_info')
        self.lblCalib.setText("calibration FROM THE WHOLE RECORDING (%s)%s: %d full + %d partial blinks in this clip; %s"
                              %("; ".join(got)," - MISSING for "+", ".join(missing) if missing else "",nf,npar,
                                "limbus calibrated: R %.0f px, %.0f %% of clip frames"%(li[2],100*li[3]) if li else "limbus NOT calibrated"))
        self._applyBlinkSource()
        self._drawTimeline()
    def _startCalib(self):
        if self.path is None or self.calibProc is not None: return
        import subprocess
        tgt,tn=self.path,self.n
        if getattr(self,'_src',None):                   # task clip: calibrate the WHOLE source part this frame is in
            raw,nraw,a,k,L=next((s_ for s_ in self._src if s_[3]<=self.fi<s_[3]+s_[4]),self._src[0]); tgt,tn=raw,nraw
        self._calibTgt=(tgt,tn)
        cf=self._calibFile(tgt,tn)
        if os.path.exists(cf):                          # never silently replace a calibration the user has checked
            r=W.QMessageBox.question(self,"Calibration exists",
                "A calibration already exists for the whole recording\n%s\n\nRe-run it (hours)? The current one is kept as a timestamped backup."%os.path.basename(tgt),
                W.QMessageBox.Yes|W.QMessageBox.No,W.QMessageBox.No)
            if r!=W.QMessageBox.Yes: return
            import shutil,time
            for f_ in (cf,self._eye3dFile(tgt,tn)):
                if os.path.exists(f_): shutil.copy2(f_,f_.replace(".npz","_backup_%s.npz"%time.strftime("%Y%m%d_%H%M%S")))
        os.makedirs(os.path.join(HERE,"_cache"),exist_ok=True); self._calibProg=os.path.join(HERE,"_cache","calib_progress.json")
        if os.path.exists(self._calibProg): os.remove(self._calibProg)
        py=sys.executable.replace("pythonw.exe","python.exe")
        self.calibProc=subprocess.Popen([py,os.path.join(HERE,"calib_pass.py"),tgt,self._calibFile(tgt,tn),self._calibProg],
                                        creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        self.bCalib.setEnabled(False); self.lblCalib.setText("calibration: running..."); self.calibTimer.start()
    def _pollCalib(self):
        try:
            pr=json.load(open(self._calibProg))
            self.lblCalib.setText("%s: frame %d/%d, ~%.0f s left"%("3D eye model" if getattr(self,'_calibStage','calib')=='eye3d' else "calibration",
                                                                  pr['frame'],pr['n'],pr.get('eta',0)))
        except Exception: pass
        if self.calibProc is not None and self.calibProc.poll() is not None:
            ok=self.calibProc.returncode==0; stage=getattr(self,'_calibStage','calib'); self.calibProc=None
            if ok and stage=='calib':
                self._loadCalib(self.path); self.redraw()
                vpy=os.path.join(HERE,"..",".venv_pye3d","Scripts","python.exe")     # then the 3D eye model, own env
                if os.path.exists(vpy):
                    import subprocess
                    self._calibStage='eye3d'; self._calibProg=os.path.join(HERE,"_cache","eye3d_progress.json")
                    if os.path.exists(self._calibProg): os.remove(self._calibProg)
                    tgt,tn=getattr(self,'_calibTgt',(self.path,self.n))
                    self.calibProc=subprocess.Popen([vpy,os.path.join(HERE,"eye3d_pass.py"),tgt,self._eye3dFile(tgt,tn),self._calibProg,"4000"],
                                                    creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                    self.lblCalib.setText(self.lblCalib.text()+"   | 3D eye model: running..."); return
            self.calibTimer.stop(); self.bCalib.setEnabled(True); self._calibStage='calib'
            if ok: self._loadCalib(self.path); self._loadEye3d(self.path); self.redraw()
            else: self.lblCalib.setText("%s FAILED (see console)"%("3D eye model" if stage=='eye3d' else "calibration"))
    def _applyBlinkSource(self):
        """Blink events from the calibration pass (default) or from the new detector (cbNewBlinks), then the margin."""
        if self.calib is None or 'core' not in self.calib: return
        if 'core_calib' not in self.calib: self.calib['core_calib']=np.asarray(self.calib['core'],int).reshape(-1,3).copy()
        txt=self.lblCalib.text().split("   | blinks:")[0]
        if self.cbNewBlinks.isChecked():
            try:
                from blinks import blink_events as _be
                pieces=self._src if getattr(self,'_src',None) else [(self.path,self.n,0,0,self.n)]
                ev,info=_be.events_for_pieces(pieces,self.calib['nfr'])
            except Exception as ex: ev,info=None,"load failed: %s"%ex
            if ev is None:
                self.calib['core']=self.calib['core_calib']; txt+="   | blinks: new detector UNAVAILABLE (%s) - calibration-pass blinks shown"%info
            else:
                self.calib['core']=ev; nf=int((ev[:,2]==2).sum()); npar=int((ev[:,2]==1).sum())
                txt+="   | blinks: NEW detector (%d full/long + %d partial, %s)"%(nf,npar,", ".join(f for f,_ in info['files']))
        else:
            self.calib['core']=self.calib['core_calib']
        self.lblCalib.setText(txt); self._applyBlinkMargin()
    def _applyBlinkMargin(self,*_):
        """Per-frame label from the CORE blink events + the user's margin: 2 full, 1 partial (the blink itself),
        3 = margin (eye usually still open; the lid may be starting/finishing its movement)."""
        if self.calib is None or 'core' not in self.calib: return
        m=self.slBlinkPad.value(); N=self.calib['nfr']
        lab=np.zeros(N,np.uint8); margin=np.zeros(N,bool)
        for s,e,k in self.calib['core']:
            lab[s:e+1]=np.maximum(lab[s:e+1],k)                 # the blink itself: 2 full / 1 partial
            margin[max(0,s-m):min(N,e+m+1)]=True
        lab[margin&(lab==0)]=3                                   # margin only where there is no blink
        self.calib['blink']=lab
        self.calib['events']=np.array([(max(0,s-m),min(N-1,e+m),k) for s,e,k in self.calib['core']],int).reshape(-1,3)
        if hasattr(self,'cur'): self._drawTimeline(); self.redraw()
    def _eye3dFile(self,p=None,n=None):
        p=p or self.path; n=self.n if n is None else n
        key="eye3d_"+"".join(c if c.isalnum() else "_" for c in (os.path.basename(p)+"_"+str(n)))+".npz"
        return os.path.join(HERE,"_cache",key)
    def _loadEye3d(self,p):
        """3D eye model (eye3d_pass.py, pye3d): per-frame pupil circle normal + centre. Valid where model_conf>=0.9."""
        self.eye3d=None
        if getattr(self,'_src',None):                       # task clip: slice the source recording's model
            N=np.full((self.n,3),np.nan); Cc=N.copy(); Sp=N.copy(); mc=np.full(self.n,np.nan); D3=mc.copy(); focal=None; sc3=0.25
            for raw,nraw,a,k,L in self._src:
                f=self._eye3dFile(raw,nraw)
                if not os.path.exists(f): continue
                z=np.load(f); N[k:k+L]=z['normal'][a:a+L]; Cc[k:k+L]=z['centre3d'][a:a+L]; mc[k:k+L]=z['model_conf'][a:a+L]; focal=float(z['focal_px'])
                Sp[k:k+L]=z['sphere'][a:a+L]; D3[k:k+L]=z['diameter_3d'][a:a+L]; sc3=float(z['scale'])
            if focal is None: return
            z={'focal_px':focal}
            fz=np.load(self._eye3dFile(*next((r_,n_) for r_,n_,a_,k_,L_ in self._src if os.path.exists(self._eye3dFile(r_,n_)))))
            okA=np.isfinite(fz['model_conf'])&(fz['model_conf']>=0.9)&np.all(np.isfinite(fz['normal']),1)
            refA=np.median(fz['normal'][okA].astype(float),0) if okA.any() else None   # 'typical' gaze = whole recording
        else:
            f=self._eye3dFile(p)
            if not os.path.exists(f): return
            z=np.load(f); N=z['normal'].astype(float); Cc=z['centre3d'].astype(float); mc=z['model_conf'].astype(float)
            Sp=z['sphere'].astype(float) if 'sphere' in z else np.full_like(N,np.nan); D3=z['diameter_3d'].astype(float) if 'diameter_3d' in z else np.full(len(mc),np.nan); sc3=float(z['scale']) if 'scale' in z else 0.25
        ok=np.isfinite(mc)&(mc>=0.9)&np.all(np.isfinite(N),1)&np.all(np.isfinite(Cc),1)
        ref=np.median(N[ok],0) if ok.any() else np.array([0,0,-1.0])
        if getattr(self,'_src',None) and locals().get('refA') is not None: ref=refA
        self.eye3d=dict(n=N,c=Cc,ok=ok,ref=ref/np.linalg.norm(ref),focal=float(z['focal_px']),frac=float(ok.mean()),sphere=Sp,d3=D3,scale=sc3)
    def _shapeCorr(self,i):
        """(ux, uy, cos) viewing-angle correction for frame i, or None. The angle is between the pupil normal and
        the line of sight to the pupil (not the optical axis), so off-centre pupils are handled too."""
        e=getattr(self,'eye3d',None)
        if e is None or not self.cbShapeCorr.isChecked() or i<0 or i>=len(e['ok']) or not e['ok'][i]: return None
        n=e['n'][i]/np.linalg.norm(e['n'][i]); v=e['c'][i]/np.linalg.norm(e['c'][i]); d=float(n@v)
        nper=n-d*v; nn=np.hypot(nper[0],nper[1])
        if nn<1e-6: return None
        return (nper[0]/nn,nper[1]/nn,abs(d))
    def _gazeText(self,i):
        e=getattr(self,'eye3d',None)
        if e is None: return "gaze (3D model): not computed (run the calibration pass)"
        if i<0 or i>=len(e['ok']) or not e['ok'][i]: return "gaze (3D model): no confident model at this frame"
        n=e['n'][i]/np.linalg.norm(e['n'][i]); r=e['ref']; sc=self._shapeCorr(i)
        yaw=np.degrees(np.arcsin(np.clip(n[0],-1,1))-np.arcsin(np.clip(r[0],-1,1))); pitch=np.degrees(np.arcsin(np.clip(n[1],-1,1))-np.arcsin(np.clip(r[1],-1,1)))
        va=np.degrees(np.arccos(np.clip(abs(float(n@(e['c'][i]/np.linalg.norm(e['c'][i])))),0,1)))
        return "gaze vs typical (3D model, est. focal): yaw %+.1f°, pitch %+.1f°  |  model view angle %.1f°%s"%(yaw,pitch,va,"" if sc else "  [shape correction off]")
    def _limbusCal(self,i):
        """Calibrated limbus (x, y, R) for frame i from the calibration pass, or None (per-frame fit is used)."""
        L=(self.calib or {}).get('limbus')
        if L is None or i<0 or i>=len(L[0]): return None
        if not np.isfinite(L[0][i]): return (np.nan,np.nan,float(self.calib['limbus_info'][2]))   # gap: radius only
        return (float(L[0][i]),float(L[1][i]),float(L[2][i]))
    CARRY_FRAMES=15                                  # how far (frames) a good ellipse may be carried as locator
    def _prevEl(self,i):
        """Last good ellipse, if it is from within CARRY_FRAMES of frame i and i is not a full blink."""
        pe=getattr(self,'_lastEl',None)
        if pe is None or self._blinkAt(i)==2 or abs(i-pe[0])>self.CARRY_FRAMES: return None
        return pe[1]
    def _keepEl(self,a,i):
        if a.get('ok') and a.get('ellipse') is not None: self._lastEl=(i,a['ellipse'])
    def _blinkAt(self,i):
        mb=getattr(self,'_mb',{})
        if i in mb: return int(mb[i])                    # the user's mark wins over the automatic label
        if self.calib is None or i<0 or i>=len(self.calib['blink']): return 0
        return int(self.calib['blink'][i])
    def _jumpBlink(self,d):
        if self.calib is None or not len(self.calib['events']): return
        st=self.calib['events'][:,0]
        nxt=st[st>self.fi+1] if d>0 else st[st<self.fi-1]
        if len(nxt): self.goto(int(nxt[0] if d>0 else nxt[-1]))
    def _tlRange(self):
        """x pixels in the timeline strip where frame 0 and the last frame sit = the slider HANDLE CENTRE at its min and
        max, mapped into the strip, so the strip lines up with the blue slider handle (2026-12-20)."""
        try:
            sl=self.slFrame; opt=W.QStyleOptionSlider(); sl.initStyleOption(opt); st=sl.style()
            gr=st.subControlRect(W.QStyle.CC_Slider,opt,W.QStyle.SC_SliderGroove,sl); hd=st.subControlRect(W.QStyle.CC_Slider,opt,W.QStyle.SC_SliderHandle,sl)
            a=self.tl.mapFromGlobal(sl.mapToGlobal(C.QPoint(int(gr.left()+hd.width()/2),0))).x()
            b=self.tl.mapFromGlobal(sl.mapToGlobal(C.QPoint(int(gr.right()-hd.width()/2),0))).x()
            if b-a>20: return a,b
        except Exception: pass
        return 0,max(self.tl.width(),10)-1
    def _tlX(self,f):
        a,b=self._tlRange(); return int(round(a+min(max(f,0),self.n-1)/max(self.n-1,1)*(b-a)))
    def _tlClick(self,e):
        a,b=self._tlRange()
        if self.n>1: self.goto(int(round(min(max((e.pos().x()-a)/max(b-a,1),0),1)*(self.n-1))))
    def _drawTimeline(self):
        w=max(self.tl.width(),10); h=self.tl.height(); img=np.full((h,w,3),(236,233,230),np.uint8)
        if self.calib is not None and self.n>1:
            X=self._tlX
            for (s,e,k),(s2,e2,_) in zip(self.calib['core'],self.calib['events']):
                img[:,X(s2):max(X(s2)+1,X(e2)+1)]=(200,200,250)            # margin: pale pink
            for s,e,k in self.calib['core']:
                img[:,X(s):max(X(s)+1,X(e)+1)]=(40,40,220) if k==2 else (20,150,245)   # BGR: red full, orange partial
        if getattr(self,'_mb',None) and self.n>1:
            X=self._tlX
            for f_,v in self._mb.items():
                img[2*h//3:,X(f_):X(f_)+1]={2:(140,0,140),1:(220,120,220),0:(60,170,60)}[v]
        j=getattr(self,'_meta',None)
        if j and self.n>1:
            X=self._tlX
            on,off=j.get('stim_on_clip_s'),j.get('stim_off_clip_s')
            if on is not None:                         # stimulus (LabChart Start..Stop Stimulus): gold band, top half
                img[:h//2,X(on*self.fps):max(X(on*self.fps)+2,X((off if off is not None else self.n/self.fps)*self.fps))]=(0,200,255)
            for f_,t_,x_ in getattr(self,'_cms',[]):    # every LabChart comment in the clip: black tick
                img[:,max(0,X(f_)-1):X(f_)+1]=(0,0,0)
        if self.n>1:
            x=self._tlX(self.fi); img[:,max(0,x-1):x+1]=(200,90,20)
            # "use this" pins AFTER the playhead (never hidden by it): small green block, lower half, 5 px wide
            for f_ in getattr(self,'_pins',set()):
                xp=self._tlX(f_); img[h//2:,max(0,xp-2):min(w,xp+3)]=(40,170,40)
        rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB); qi=G.QImage(rgb.data,w,h,3*w,G.QImage.Format_RGB888)
        self.tl.setPixmap(G.QPixmap.fromImage(qi.copy()))
    def _ensureDeadmap(self,p):
        """Load or build the stuck-pixel map for this video, cached so it's computed once per recording."""
        self.deadpts=np.zeros((0,2),int); self.n_hot=self.n_dead=0
        try:
            cdir=os.path.join(HERE,"_cache"); os.makedirs(cdir,exist_ok=True)
            key="dead_"+"".join(c if c.isalnum() else "_" for c in (os.path.basename(p)+"_"+str(self.n)))+".npz"
            cf=os.path.join(cdir,key)
            if os.path.exists(cf):
                z=np.load(cf); hot,dead=z['hot'],z['dead']
            else:
                self.lblStat.setText("scanning for dead/hot pixels (once per video)..."); W.QApplication.processEvents()
                hot,dead=detect_stuck_pixels(p); np.savez(cf,hot=hot,dead=dead)
            self.n_hot,self.n_dead=len(hot),len(dead)
            self.deadpts=np.vstack([hot,dead]).astype(int) if (len(hot)+len(dead))>0 else np.zeros((0,2),int)
        except Exception as e:
            self.lblStat.setText("dead-pixel scan skipped: %s"%e)
    def frame(self,i):
        # cv2 seeking was found UNRELIABLE on the Cloner H.264 (wrong frames), so this decoded forward only.
        # 2026-12-18: the actual failure is an OFF-BY-ONE. BN has keyframes every 60 frames and no B-frames;
        # cv2 POS_FRAMES seeks return intact frames, exact up to ~frame 25000 and ONE EARLY after (timestamp
        # rounding). With a calibration pass we have a per-frame fingerprint (eye-region brightness + dark
        # area), so a seek is VERIFIED and corrected: fast (~0.1 s) and exact. Without one: forward decoding.
        if self.cap is None: return None
        i=int(max(0,min(self.n-1,i))); fr=None; ok=False
        # FRAME CACHE (2026-12-19): the last ~120 decoded frames (grey, before pixel repair) are kept, so stepping
        # back ('< prev', detector warm-up) needs no re-decode from the start of the clip
        C_=getattr(self,'_fcache',None)
        if C_ is None or C_[0]!=self.path: C_=self._fcache=(self.path,{})
        if i in C_[1]: return self._repair(C_[1][i].copy())
        pos=getattr(self,'_pos',None)
        if pos is None or self.cap is None: pos=int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        if not (pos<=i<pos+90):                       # a jump: verified seek if we can, else decode from start
            # task clips are RE-ENCODED: the source fingerprint can match a neighbour frame by chance (2-3 frames
            # late, seen 2026-12-19), so clips (short) are always decoded forward, never seeked
            tried=getattr(self,'calib',None) is not None and 'fp' in self.calib and not getattr(self,'_src',None)
            g0=self._seekVerified(i) if tried else None
            if g0 is not None: fr=g0; ok=True
            else:
                # a FAILED verified seek has already moved the decoder (cap.set + read), so 'pos' is stale: reopen
                # and decode from the start. (Bug until 2026-12-19: forward jumps in task clips - whose re-encoded
                # frames never match the source fingerprint - showed a frame ~i further on, e.g. 260 for 135.)
                if i<pos or tried: self.cap.release(); self.cap=cv2.VideoCapture(self.path); pos=0
        if fr is None:
            for k in range(pos,i+1):                  # decode forward to i (frames near i go into the cache)
                if i-k>=self.FCACHE:                  # far from i: grab only (no colour conversion / copy-out)
                    ok=self.cap.grab(); fr=None
                    if not ok: break
                    continue
                ok,fr=self.cap.read()
                if not ok: break
                self._cachePut(k,fr)
            self._pos=i+1
        if not ok or fr is None: self._pos=None; return None
        g=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY) if fr.ndim==3 else fr
        self._cachePut(i,g)
        return self._repair(g.copy())
    FCACHE=120
    def _cachePut(self,k,fr):
        d=self._fcache[1]
        if k in d: return
        d[k]=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY) if fr.ndim==3 else fr
        while len(d)>self.FCACHE: d.pop(min(d,key=lambda q:abs(q-k)*-1))   # drop the frame farthest from k
    def _repair(self,g):
        if getattr(self,'deadpts',None) is not None and len(self.deadpts):   # repair stuck pixels (local median)
            H,Wd=g.shape
            for y,x in self.deadpts:
                y0,y1=max(0,y-3),min(H,y+4); x0,x1=max(0,x-3),min(Wd,x+4)
                g[y,x]=int(np.median(g[y0:y1,x0:x1]))
        return g
    def _fingerprint(self,fr):
        import calib_pass as cp
        g4=cv2.resize(cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY),None,fx=0.25,fy=0.25,interpolation=cv2.INTER_AREA); r=cp._roi(g4)
        return float(r.mean()),float((r<cp.DARK_T).mean())
    def _seekVerified(self,i):
        """Seek near i, identify which frame we actually got from the calibration fingerprint (+-3), then
        read forward to i. Returns the BGR frame, or None (caller falls back to forward decoding)."""
        br,dk=self.calib['fp']
        for attempt in range(2):
            tgt=max(0,i-2)                              # land a little early: we can only read FORWARD
            self.cap.set(cv2.CAP_PROP_POS_FRAMES,tgt); ok,fr=self.cap.read()
            if not ok: return None
            b,d=self._fingerprint(fr); best=None
            for k in range(-3,4):
                j=tgt+k
                if 0<=j<len(br):
                    e=abs(b-br[j])+abs(d-dk[j])
                    if best is None or e<best[1]: best=(j,e)
            if best is None or best[1]>2e-3: return None   # no confident match -> safe path
            j=best[0]
            if j>i: continue                            # landed past the target (shouldn't happen): retry lower
            while j<i:
                ok,fr=self.cap.read()
                if not ok: return None
                j+=1
            self._pos=i+1; return fr
        return None
    def _warm(self,i,n=8):
        # Detector2D is stateful: it locks onto the pupil over several CONSECUTIVE frames. After a jump
        # the first frames read confidence 0 until it warms. Feed the n preceding frames so the target
        # detects reliably on the first try.
        for j in range(max(0,i-n),i):
            gj=self.frame(j)
            if gj is not None:
                self._remember(j,gj)
                self.det.detect(cv2.resize(gj,None,fx=SCALE,fy=SCALE,interpolation=cv2.INTER_AREA))
    def _remember(self,i,g):
        """Short frame history for the temporal (event / time-surface) views; also keeps the time surface current."""
        h=self.__dict__.setdefault('_hist',{}); h[i]=g
        for k in [k for k in h if k<i-12 or k>i+12]: del h[k]
        thr=self.spEvThr.value() if hasattr(self,'spEvThr') else 0.15
        if getattr(self,'_tsLast',None)==i-1 and getattr(self,'_ts',None) is not None and (i-1) in h and h[i-1].shape==g.shape:
            on,off=log_events(g,h[i-1],thr); self._ts[on|off]=i; self._tsPol[on]=1; self._tsPol[off]=-1
        elif getattr(self,'_tsLast',None)!=i:
            self._ts=np.full(g.shape,-1e9,np.float32); self._tsPol=np.zeros(g.shape,np.int8)
        self._tsLast=i
    def goto(self,i):
        if self.cap is None: return
        if self.playing and i>self.n-1:                # playing past the last frame: stop (2026-12-20)
            self.togglePlay(); self.lblStat.setText("end of video (last frame %d)"%(self.n-1)); return
        i=int(max(0,min(self.n-1,i)));
        if i!=getattr(self,'_lastgoto',-99)+1: self._warm(i)   # jump -> warm the stateful detector first
        prev=self.fi; self._lastgoto=i; self.fi=i
        g=self.frame(i)
        if g is None:                                  # e.g. the container's last frame does not decode
            self.fi=prev
            if self.playing: self.togglePlay()
            self.lblStat.setText("frame %d cannot be decoded: staying on frame %d (end of the readable video)"%(i,prev)); return
        self._followTimeline(i)                        # the settings in effect at this frame
        self._remember(i,g)
        self.cur=g; self.redraw()
        self.slFrame.blockSignals(True); self.slFrame.setValue(i); self.slFrame.blockSignals(False)
        self.lblFrame.setText("frame %d / last %d"%(i,self.n-1)); self._drawTimeline()   # both 0-based
    def onSlide(self,v):
        if v!=self.fi: self.goto(v)
    def togglePlay(self):
        self.playing=not self.playing; self.bPlay.setText("pause" if self.playing else "play")
        (self.timer.start if self.playing else self.timer.stop)()
    def _greyMeasures(self,on):
        """grey the pupil numbers on a frame marked full blink; their own colours come back on the next frame."""
        if not hasattr(self,'_mStyles'):
            self._mStyles={l:l.styleSheet() for l in (self.lblNC,self.lblDia,self.lblCov,self.lblHi,self.lblConf,self.lblGaze,self.lblOpen,self.lblAlt,self.lblCtr,self.lblLimb)}
        for l,st in self._mStyles.items(): l.setStyleSheet(st+";color:#b0b5bb;" if on else st)
    def redraw(self,*_):
        for s,l,fmt in self._vals: l.setText(fmt(s.value()))
        self._syncEnabled()
        if self.cap is None or not hasattr(self,'cur'): return
        if self._need_base:                            # points just placed/changed: THIS frame is the click frame
            self._need_base=False
            if self.manual_up is not None: self._captureLidRef(self.cur)
        _kw=dict(self._params(self.cur),compare=self.cbCompare.isChecked(),prev_el=self._prevEl(self.fi),limbus_cal=self._limbusCal(self.fi),shape_corr=self._shapeCorr(self.fi))
        a=analyze(self.cur,self.det,**_kw); self._model=None
        if self.cbModelShadow.isChecked() or self.cbModelGlint.isChecked() or self.cbModelApply.isChecked():
            a=self._applyModel(a,_kw)
        else: self.lblModel.setText("model: off")
        # YOUR full-blink mark = no pupil here: hide the false detection and grey the numbers (2026-12-29, Valentin).
        # Automatic blink labels keep showing the detection, so a wrong label can still be seen.
        marked=getattr(self,'_mb',{}).get(self.fi)==2
        if marked: a=dict(a,ok=False,reject="full blink, your mark")
        self._greyMeasures(marked)
        self._lastA=a
        self._relUpdate(a)
        self._keepEl(a,self.fi)
        if self._manualOn() and self.cbTrackLid.isChecked() and self.lid_ref is not None:
            dx,dy,sc,lost=self._lidShift
            self.lblLidNote.setText(self.lblLidNote.text()+"\nTracking vs click frame %d: shift x %+.0f, y %+.0f px, match %.2f%s"
                                    %(self.lid_ref['frame'],dx,dy,sc,"  LOST, holding last position" if lost else ""))
            self.lblLidNote.setStyleSheet("color:%s;font-size:11px;"%("#c0392b" if lost else "#6b7280"))
        else: self.lblLidNote.setStyleSheet("color:#6b7280;font-size:11px;")
        delta_mode=self.cbDelta.isChecked() and self.cbFlat.isChecked()
        if delta_mode:                                 # show WHERE flatten changed the image (heatmap)
            d=a.get('img',self.cur).astype(np.int16)-self.cur.astype(np.int16)
            vis=cv2.applyColorMap(np.clip(d+128,0,255).astype(np.uint8),cv2.COLORMAP_JET)
            cv2.putText(vis,"flatten change: red=brightened  green=none  blue=darkened",(20,30),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
        elif self.cbIllum.currentIndex()>=4:           # Afshar-style temporal / log views (display only)
            m=self.cbIllum.currentIndex(); h=getattr(self,'_hist',{}); k=self.spEvGap.value()
            if m==4: vis=event_view(self.cur,h.get(self.fi-k),self.spEvThr.value(),k)
            elif m==5: vis=timesurf_view(getattr(self,'_ts',None),getattr(self,'_tsPol',None),self.fi,self.spEvTau.value(),self.cur)
            else: vis=loggrad_view(self.cur,self.spIllumSig.value())
        elif self.cbIllum.currentIndex()>0:            # illumination views (display only): brightness / gradient maps
            vis=illum_view(self.cur,self.cbIllum.currentIndex(),self.spIllumSig.value())
        else:
            vis=cv2.cvtColor(a.get('img',self.cur),cv2.COLOR_GRAY2BGR)
        if a['ok']:
            pts=a['pts']; miss=a['miss']; cpt=a.get('cpt'); showc=self.cbConf.isChecked(); spk=a.get('spike')
            if not delta_mode and self.cbMiss.isChecked():   # pupil edge points (green; red missing, purple spike)
                for j,(px,py) in enumerate(pts):
                    if spk is not None and spk[j]:
                        if self.cbMiss.isChecked(): cv2.circle(vis,(int(px),int(py)),3,(255,0,200),-1)   # purple = spike (rejected)
                    elif miss[j]:
                        if self.cbMiss.isChecked(): cv2.circle(vis,(int(px),int(py)),2,(0,0,255),-1)
                    elif showc and cpt is not None and cpt[j]==1:
                        cv2.circle(vis,(int(px),int(py)),5,(255,255,255),1)  # WHITE RING = low confidence (2026-12-20: amber clashed with the orange 2nd method)
                    else: cv2.circle(vis,(int(px),int(py)),2,(0,255,0),-1)
            L=a.get('limbus')
            if L is not None and self.cbShowLimb.isChecked() and not delta_mode:
                cv2.circle(vis,(int(L['lx']),int(L['ly'])),int(L['R']),(255,170,40),2)
                for (lx_,ly_),k in zip(L['pts'],L['inl']): cv2.circle(vis,(int(lx_),int(ly_)),2,(255,170,40) if k else (120,120,120),-1)
            alt=a.get('alt')
            if alt is not None and self.cbShowAlt.isChecked() and not delta_mode:   # other method, orange (grey = missing)
                for (px,py),mm in zip(alt['pts'],alt['miss']): cv2.circle(vis,(int(px),int(py)),1,(120,120,120) if mm else (20,130,240),-1)
            if self.cbRel.isChecked() and a.get('rel_px') is not None and not delta_mode:   # reliability, on top of both edges
                for (px,py),mm,e_ in zip(pts,miss,a['rel_px']):
                    if mm or e_<=REL_DOUBT: continue
                    if e_>REL_BAD: cv2.circle(vis,(int(px),int(py)),7,(0,0,255),2)          # red RING = probably wrong
                    else: cv2.circle(vis,(int(px),int(py)),4,(0,255,255),-1)                 # yellow = doubtful
            if self.cbShowCtrs.isChecked():                 # every centre estimate, labelled
                for i,(nm,(qx,qy)) in enumerate(a.get('centers',{}).items()):
                    col=self.CTR_COLS[i%len(self.CTR_COLS)]
                    cv2.drawMarker(vis,(int(round(qx)),int(round(qy))),col,cv2.MARKER_TILTED_CROSS,14,2)
                    cv2.putText(vis,nm,(int(qx)+10,int(qy)-8+16*i),cv2.FONT_HERSHEY_SIMPLEX,0.45,col,1)
            if self.cbCen.isChecked(): cv2.drawMarker(vis,(int(a['cx']),int(a['cy'])),(0,0,255),cv2.MARKER_CROSS,20,2)
            if self.selAng is not None:                   # linked selection: the selected angle as a ray
                # the profile lives in the (viewing-angle) CORRECTED frame: build points there, map to the image
                t=np.radians(self.selAng); ux,uy=np.cos(t),np.sin(t); L=1.35*a['Rr']; cc=a.get('cc',(a['cx'],a['cy']))
                toI=a.get('to_img',lambda P:np.asarray(P,float).reshape(-1,2))
                P0=toI(np.array([cc]))[0]; P1=toI(np.array([[cc[0]+L*ux,cc[1]+L*uy]]))[0]
                cv2.line(vis,(int(P0[0]),int(P0[1])),(int(P1[0]),int(P1[1])),(209,111,31),2)
                k=int(self.selAng)%NANG
                for prof,col in ((a['prof'],(0,255,0)),(a['alt']['prof'] if a.get('alt') is not None and 'prof' in a['alt'] else None,(20,130,240))):
                    if prof is not None and np.isfinite(prof[k]):
                        rr=prof[k]; Q=toI(np.array([[cc[0]+rr*ux,cc[1]+rr*uy]]))[0]; cv2.circle(vis,(int(Q[0]),int(Q[1])),9,col,2)
                cv2.putText(vis,"%.0f deg"%self.selAng,(int(P1[0])+8,int(P1[1])),cv2.FONT_HERSHEY_SIMPLEX,0.8,(209,111,31),2)
            if self.cbLid.isChecked():
                xr=np.arange(int(a['cx']-1.3*a['Rr']),int(a['cx']+1.3*a['Rr']))
                for co in (a['up'],a['lo']):
                    if co is not None:
                        for x,y in zip(xr,np.asarray(lid_eval(co,xr)).astype(int)):
                            if 0<=y<vis.shape[0]: cv2.circle(vis,(x,y),1,(0,255,255),-1)
            # manual lid: draw the EFFECTIVE curve (tracked if tracking is on, else the drawn one), magenta
            drawcurve=a.get('mu') if a.get('mu') is not None else (self.manual_up if self._manualOn() else None)   # switched-off lid isn't drawn
            if drawcurve is not None:
                xr=np.arange(int(a['cx']-1.3*a['Rr']),int(a['cx']+1.3*a['Rr']))
                if self.manual_pts:                       # always cover every click, also when the pupil circle is lost or small (display only)
                    px_=[q[0] for q in self.manual_pts]; xr=np.arange(max(0,int(min(min(px_),xr[0] if len(xr) else 1e9))),min(vis.shape[1],int(max(max(px_),xr[-1] if len(xr) else 0))+1))
                for x,y in zip(xr,np.asarray(lid_eval(drawcurve,xr)).astype(int)):
                    if 0<=y<vis.shape[0]: cv2.circle(vis,(x,y),1,(255,0,255),-1)
            for (mx,my) in self._ptsShown(): cv2.circle(vis,(int(mx),int(my)),3,(255,120,200),-1)  # original anchor pts
            for (mx,my) in getattr(self,'manual_lo_pts',[]): cv2.circle(vis,(int(mx),int(my)),4,(255,120,200),-1)  # lower-lid clicks
            if self.cbLower.currentText()=="manual" and self.manual_lo is not None:     # hand-placed lower lid: magenta
                xr=np.arange(int(a['cx']-1.3*a['Rr']),int(a['cx']+1.3*a['Rr']))
                for x,y in zip(xr,np.asarray(lid_eval(self.manual_lo,xr)).astype(int)):
                    if 0<=y<vis.shape[0]: cv2.circle(vis,(x,y),1,(255,0,255),-1)
            q="" if a.get('clean',True) else "   [low quality]"
            al_=a.get('alt') or {}; f_=lambda v: "%.1f"%v if v is not None and np.isfinite(v) else "--"
            self.lblNC.setText("non-circularity: %s %s %% | %s %s %%%s"%(a['method'],f_(a['nc']),al_.get('method','intensity'),f_(al_.get('nc')),q))
            self.lblDia.setText("diameter: %s px"%("%.0f"%a['dia'] if np.isfinite(a['dia']) else "--"))
            self.lblCov.setText("coverage: %s %.0f %% | %s %s %%  (red=missing)"%(a['method'],a['cov'],al_.get('method','intensity'),"%.0f"%al_['cov'] if al_.get('cov') is not None else "--"))
            self.lblHi.setText("high-confidence: %.0f %%  (white ring = low)"%a.get('hiconf',0))
            L=a.get('limbus')
            self.lblLimb.setText("limbus: R %.0f px  (iris/pupil %.2f)  %s"%(L['R'],L['R']/a['Rr'],"CALIBRATED (pooled + eye track)" if L.get('calibrated') else "per-frame fit (no calibration here)") if L is not None else
                                 ("limbus: not calibrated at this frame (tracking gap); scale uses the recording R %.0f px"%a['limbus_R_rec'] if a.get('limbus_R_rec') else
                                  ("limbus: not found (He scale falls back to %.2f x pupil)"%IRIS_PER_PUPIL if self.cbLimb.isChecked() else "limbus: off")))
        else:
            self.lblLimb.setText("limbus: --")
            self.lblNC.setText("non-circularity: --"); self.lblDia.setText("diameter: --"); self.lblCov.setText("coverage: -- (no pupil/blink)"); self.lblHi.setText("high-confidence: --")
            # no pupil (blink / partial blink): still show the hand-placed lid, so tracing works on these frames
            if self.manual_up is not None and self._manualOn() and not marked:      # marked full blink: there is no lid edge on the eyeball
                mu_=a.get('mu') if a.get('mu') is not None else self.manual_up; px_=[q[0] for q in self.manual_pts] or [0,vis.shape[1]]
                xr=np.arange(max(0,int(min(px_))),min(vis.shape[1],int(max(px_))+1))
                for x,y in zip(xr,np.asarray(lid_eval(mu_,xr)).astype(int)):
                    if 0<=y<vis.shape[0]: cv2.circle(vis,(x,y),1,(255,0,255),-1)
            for (mx,my) in ([] if marked else self._ptsShown()): cv2.circle(vis,(int(mx),int(my)),3,(255,120,200),-1)
        self._lashDraw(vis)
        self.lblConf.setText("confidence: %.2f%s"%(a['conf'],
            "   (locator: carried from frame %d)"%self._lastEl[0] if a.get('ok') and a.get('locator')=='carried' and getattr(self,'_lastEl',None) else
            ("   (%s)"%a['reject'] if a.get('reject') else "")))
        self.lblGaze.setText(self._gazeText(self.fi))
        if self.bPair.isChecked():                        # suggested pairs (analysis), only while pairing: thin orange
            for lx,ly,sx,sy in getattr(self,'sugg',{}).get(self.fi,[]):
                cv2.line(vis,(int(lx),int(ly)),(int(sx),int(sy)),(0,140,255),1)
                cv2.circle(vis,(int(lx),int(ly)),3,(0,140,255),-1); cv2.circle(vis,(int(sx),int(sy)),3,(0,140,255),1)
        for lx,ly,sx,sy in self.pairs.get(self.fi,[]):    # lash -> shadow pairs (yellow lash point, blue shadow point)
            cv2.line(vis,(int(lx),int(ly)),(int(sx),int(sy)),(255,255,255),1)
            cv2.circle(vis,(int(lx),int(ly)),5,(0,230,255),2); cv2.circle(vis,(int(sx),int(sy)),5,(255,140,0),2)
        if self._pairPend is not None and self.bPair.isChecked():
            cv2.circle(vis,(int(self._pairPend[0]),int(self._pairPend[1])),8,(0,230,255),2)
            cv2.putText(vis,"now click the SAME point on its shadow",(30,110),cv2.FONT_HERSHEY_SIMPLEX,1.0,(0,0,0),5)
            cv2.putText(vis,"now click the SAME point on its shadow",(30,110),cv2.FONT_HERSHEY_SIMPLEX,1.0,(0,230,255),2)
        bk=self._blinkAt(self.fi)
        if bk:                                          # blink from the calibration pass: say so on the frame
            txt={2:"BLINK (excluded from measures)",1:"PARTIAL BLINK (lid over pupil; masked, flagged)",
                 3:"near blink (margin %d fr) - measured, flagged"%self.slBlinkPad.value()}[bk]
            if self.fi in getattr(self,'_mb',{}): txt+="  [your mark]"
            col={2:(0,0,255),1:(0,80,255),3:(150,150,255)}[bk]
            cv2.putText(vis,txt,(30,60),cv2.FONT_HERSHEY_SIMPLEX,1.4 if bk!=3 else 1.0,(0,0,0),6); cv2.putText(vis,txt,(30,60),cv2.FONT_HERSHEY_SIMPLEX,1.4 if bk!=3 else 1.0,col,3)
        op=a.get('openness') if a['ok'] else None; lc=a.get('lid_cover') if a['ok'] else None
        self.lblOpen.setText("eye openness: %s   |   pupil under upper lid: %s%s"%(
            "%.2f iris-diam"%op if op is not None else "--", "%.0f %%"%(100*lc) if lc is not None else "--",
            "" if self.calib is not None else "   (run calibration for blinks)"))
        alt=a.get('alt') if a['ok'] else None
        self.lblAlt.setText("%s (other): non-circ %.2f %%, cov %.0f %%"%(alt['method'],alt['nc'],alt['cov']) if alt is not None and 'nc' in alt
                            else ("other method: off" if not self.cbCompare.isChecked() else "other method: --"))
        if a['ok'] and 'det_c' in a:
            ddx=a['cx']-a['det_c'][0]; ddy=a['cy']-a['det_c'][1]
            sp=np.array(list(a['centers'].values())); sp=sp[[k!="point centroid" for k in a['centers']]]
            self.lblCtr.setText("centre: %s, %+.1f,%+.1f px from detector; methods spread %.1f px"%(self.cbCenter.currentText(),ddx,ddy,
                                np.hypot(*(sp.max(0)-sp.min(0)))))
        else: self.lblCtr.setText("centre: --")
        self._plotProfile(a)
        if self.cbStuck.isChecked() and getattr(self,'deadpts',None) is not None and len(self.deadpts):
            dp=self.deadpts; ok=(dp[:,0]>=0)&(dp[:,0]<vis.shape[0])&(dp[:,1]>=0)&(dp[:,1]<vis.shape[1])
            vis[dp[ok,0],dp[ok,1]]=(255,255,0)            # the repaired pixels themselves, pure cyan (no markers)
        self._calStrip(self.fi); self._taskLine(self.fi)
        if self._model is not None and self.cbModelShadow.isChecked():
            from eyemodel.shadow_overlay import draw_overlay as _dro; vis=_dro(vis,self._model)
        self.showImg(self._crop(vis))
        showSam=self.cbShowSam.isChecked() and bool(getattr(self,'_sam',None))
        showGl=self.cbShowGlare.isChecked() and a.get('glmask') is not None
        showMG=self.cbModelGlint.isChecked() and self._model is not None and self._model['glint_pred'].any()
        self.view3d.setVisible(self.cbShow3d.isChecked() or showSam or showGl or showMG)
        if self.cbShow3d.isChecked() or showSam or showGl or showMG:   # right pane: 3D model / SAM / glare mask, same frame, same zoom/pan
            v3=cv2.cvtColor(self.cur,cv2.COLOR_GRAY2BGR)
            if showGl:                                  # ruled-out pixels: magenta tint + outline
                gm_=a['glmask']>0; v3[gm_]=(0.45*v3[gm_]+0.55*np.array((255,0,255))).astype(np.uint8)
                cs_,_=cv2.findContours(gm_.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(v3,cs_,-1,(255,0,255),1)
            if showMG:                                  # model-predicted glint mask: cyan outline
                cs_,_=cv2.findContours(self._model['glint_pred'],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(v3,cs_,-1,(255,255,0),1)
            if self.cbShow3d.isChecked(): self._draw3d(v3,self.fi)
            if showSam: self._drawSam(v3,self.fi)
            self.showImg(self._crop(v3),self.view3d)
        # stash current view + state and schedule a debounced live-sync write
        self._live_vis=vis; self._live_state={
            "video":os.path.basename(self.path) if self.path else None,"video_path":self.path,"frame":self.fi,"n_frames":self.n,
            "stuck_pixels":{"hot":int(getattr(self,'n_hot',0)),"dead":int(getattr(self,'n_dead',0))},
            "params":self._paramsDict(),
            "measure":{"ok":bool(a['ok']),"confidence":round(float(a['conf']),3),
                       "noncirc_pct":round(float(a['nc']),2) if a['ok'] and np.isfinite(a['nc']) else None,
                       "diameter_px":round(float(a['dia']),1) if a['ok'] and np.isfinite(a['dia']) else None,
                       "coverage_pct":round(float(a['cov']),1) if a['ok'] else None,
                       "blink":self._blinkAt(self.fi),
                       "openness":round(a['openness'],3) if a['ok'] and a.get('openness') is not None else None,
                       "lid_cover":round(a['lid_cover'],3) if a['ok'] and a.get('lid_cover') is not None else None,
                       "limbus_R_px":round(a['limbus']['R'],1) if a['ok'] and a.get('limbus') is not None else None,
                       "edge_expected_err_px":round(a['rel_mean'],2) if a['ok'] and a.get('rel_mean') is not None else None,
                       "methods":self._methodsOut(a)}}
        # EVERY shown frame is recorded (also while playing): the 300 ms debounce below only throttles the
        # heavy live-view PNG; the per-frame measurement goes to frames.jsonl now (fixed 2026-12-19)
        try: self._record()
        except Exception: pass
        self.syncTimer.start(300)
    EYE_R_MM=10.392304845413264                      # pye3d eyeball radius (Le Grand)
    def _proj3d(self,P):
        """pye3d camera coords (mm) -> full-resolution pixels (pinhole at the model's quarter scale)."""
        e=self.eye3d; S=e['scale']; f=e['focal']*S; H,Wd=self.cur.shape[:2]
        P=np.atleast_2d(P); u=f*P[:,0]/P[:,2]+Wd*S/2; v=f*P[:,1]/P[:,2]+H*S/2
        return np.c_[u/S,v/S]
    def _draw3d(self,vis,i):
        """the 3D eye model at frame i: eyeball silhouette, its centre, the model's 3D pupil circle, gaze ray."""
        e=getattr(self,'eye3d',None)
        if e is None or i<0 or i>=len(e['ok']): return
        sp=e['sphere'][i]; c=e['c'][i]; n=e['n'][i]; d=e['d3'][i]
        col=(255,0,255) if e['ok'][i] else (160,90,160)          # dim magenta = model not confident here
        if np.all(np.isfinite(sp)):
            v=sp/np.linalg.norm(sp); a=np.cross(v,[0,1.0,0]); a/=np.linalg.norm(a); b=np.cross(v,a)
            t=np.linspace(0,2*np.pi,90); ring=sp+self.EYE_R_MM*(np.outer(np.cos(t),a)+np.outer(np.sin(t),b))
            cv2.polylines(vis,[self._proj3d(ring).astype(np.int32)],True,col,2)
            q=self._proj3d(sp)[0]; cv2.drawMarker(vis,(int(q[0]),int(q[1])),col,cv2.MARKER_TILTED_CROSS,18,2)
        if np.all(np.isfinite(c)) and np.all(np.isfinite(n)) and np.isfinite(d):
            nn=n/np.linalg.norm(n); a=np.cross(nn,[0,1.0,0]); a/=np.linalg.norm(a); b=np.cross(nn,a)
            t=np.linspace(0,2*np.pi,90); circ=c+d/2*(np.outer(np.cos(t),a)+np.outer(np.sin(t),b))
            cv2.polylines(vis,[self._proj3d(circ).astype(np.int32)],True,col,1)
            g=self._proj3d(np.vstack([c,c+nn*6.0])).astype(int)          # gaze: 6 mm along the pupil normal
            cv2.arrowedLine(vis,tuple(g[0]),tuple(g[1]),col,2,tipLength=0.25)
    SAM_ROOT=os.environ.get("IRIS_SAM","D:/Komisaruk_Lab/Iris Study/SAM")
    def _samLoad(self):
        """SAM 2.1 results (sam_pass.py) for this task clip's source recording: per frame visible-eye mask (its
        top/bottom edges are the lids) and pupil mask, 1/4 resolution, matched to clip frames by video time."""
        self._sam=[]; self._samCache={}
        j=getattr(self,'_meta',None)
        if not j: return
        try:
            for f in glob.glob(os.path.join(self.SAM_ROOT,j['subject'],"*%s*"%j['recording'],"*.sam.npz")):
                z=np.load(f,allow_pickle=True)
                if str(z['eye'])!=str(j.get('eye','LEFT')): continue
                vt=z['video_time']
                if not np.isfinite(vt).any(): continue
                if vt[-1]<j['video_start_s']-1 or vt[0]>j['video_end_s']+1: continue
                d={k:z[k] for k in ('video_time','eye_mask','pup_mask','mask_shape','scale','crop_x0')}
                # 2026-12-24: 7 of 122 SAM files (LEFT blocks across the 2 GB part seam) have more video_time entries than
                # masks (masks stop at the seam); a lookup past the last mask raised IndexError. Keep the times that have masks.
                nm=min(len(d['eye_mask']),len(d['pup_mask'])); d['video_time']=d['video_time'][:nm]
                if nm: self._sam.append(d)
        except Exception as ex: self.lblStat.setText("SAM not loaded: %s"%ex); self._sam=[]
    def _samFrame(self,i):
        """(eye mask, pupil mask, scale, crop_x0) of clip frame i, or None (no SAM frame within 20 ms)."""
        if not getattr(self,'_sam',None) or not getattr(self,'_meta',None): return None
        if i in self._samCache: return self._samCache[i]
        t=self._meta['video_start_s']+i/self.fps; out=None
        for Z in self._sam:
            vt=Z['video_time']
            if vt[0]-0.02<=t<=vt[-1]+0.02:
                k=int(np.argmin(np.abs(vt-t)))
                if abs(vt[k]-t)<=0.02:
                    h,w=Z['mask_shape']
                    e=np.unpackbits(Z['eye_mask'][k])[:h*w].reshape(h,w).astype(np.uint8); pm=np.unpackbits(Z['pup_mask'][k])[:h*w].reshape(h,w).astype(np.uint8)
                    out=(e,pm,float(Z['scale']),float(Z['crop_x0']))
                break
        if len(self._samCache)>300: self._samCache.clear()
        self._samCache[i]=out; return out
    def _samUpper(self,i):
        """upper lid from SAM's visible-eye mask (its TOP edge per column) near the pupil, full-res coefficients, or None."""
        F=self._samFrame(i); el=getattr(self,'_lastEl',None)
        if F is None: return None
        e,pm,sc,x0=F
        if e.sum()<50: return None
        cols=np.where(e.any(0))[0]; top=np.argmax(e[:,cols],0); X=x0+cols/sc; Y=top/sc
        if el is not None:
            (cx,cy),ax,_=el[1]; m=np.abs(X-cx)<2.3*max(ax)/2
            if m.sum()>=12: X,Y=X[m],Y[m]
        if len(X)<12: return None
        c=np.polyfit(X,Y,2)
        return c if abs(c[0])<0.01 else np.r_[0.0,np.polyfit(X,Y,1)]
    def _samLower(self,i):
        """lower lid from SAM's visible-eye mask (its bottom edge per column) near the pupil, as polynomial coefficients
        in full-resolution pixels, or None. (He's lower lid hugged the pupil bottom; SAM's sits on the lid margin.)"""
        F=self._samFrame(i); el=getattr(self,'_lastEl',None)
        if F is None: return None
        e,pm,sc,x0=F
        if e.sum()<50: return None
        cols=np.where(e.any(0))[0]; bot=e.shape[0]-1-np.argmax(e[::-1,cols],0); X=x0+cols/sc; Y=bot/sc
        if el is not None:
            (cx,cy),ax,_=el[1]; m=np.abs(X-cx)<2.3*max(ax)/2
            if m.sum()>=12: X,Y=X[m],Y[m]
        if len(X)<12: return None
        c=np.polyfit(X,Y,2)
        return c if abs(c[0])<0.01 else np.r_[0.0,np.polyfit(X,Y,1)]
    def _drawSam(self,vis,i):
        F=self._samFrame(i)
        if F is None:
            cv2.putText(vis,"SAM: no frame here",(30,60),cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,200,255),3); return
        e,pm,sc,x0=F
        for m,col,lab in ((e,(0,255,255),"SAM visible eye (lids)"),(pm,(255,200,0),"SAM pupil")):
            cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
            for c in cs:
                if len(c)<5: continue
                P=c.reshape(-1,2).astype(float); P[:,0]=x0+P[:,0]/sc; P[:,1]=P[:,1]/sc
                cv2.polylines(vis,[P.astype(np.int32)],True,col,3)
        cv2.putText(vis,"SAM: yellow = visible eye (lids), blue = pupil",(30,60),cv2.FONT_HERSHEY_SIMPLEX,1.1,(0,255,255),3)
    def _clipInfo(self,p):
        """task clip: its protocol task, LabChart record/time of every frame, stimulus on/off and every LabChart
        comment inside the clip (for the timeline and the task line)."""
        self._meta=None; self._cms=[]
        side=os.path.splitext(p)[0]+".json"
        if not os.path.exists(side): self.lblTask.setText(""); return
        try:
            j=json.load(open(side)); self._meta=j
            M=json.load(open(os.path.join(self.MAN_DIR,j['subject']+".json")))
            rec=[r for r in M['labchart']['records'] if r['record']==j['labchart_record']]
            if rec:
                for t,x in rec[0]['comments']:
                    if j['labchart_start_s']-0.01<=t<=j['labchart_end_s']+0.01: self._cms.append((int(round((t-j['labchart_start_s'])*self.fps)),t,x))
        except Exception as e: self.lblTask.setText("task info unavailable: %s"%e)
    def _taskLine(self,i):
        j=getattr(self,'_meta',None)
        if not j: self.lblTask.setText(""); return
        t=i/self.fps; lc=j['labchart_start_s']+t; on,off=j.get('stim_on_clip_s'),j.get('stim_off_clip_s')
        ph=("" if on is None else ("<b style='color:#b8860b'>STIMULUS ON</b>" if t>=on and (off is None or t<off) else ("before stimulus" if t<on else "after stimulus")))
        last=[x for f_,t_,x in self._cms if f_<=i]
        self.lblTask.setText("<b>%s</b> &nbsp; <b>%s</b> &nbsp;(LabChart record %d, as LabChart numbers it) &nbsp;|&nbsp; clip %.2f s &nbsp;=&nbsp; LabChart %.2f s &nbsp;|&nbsp; %s &nbsp;|&nbsp; last comment: <i>%s</i>"
                             %(j['subject'],j['task'],int(j['labchart_record'])+1,t,lc,ph,last[-1] if last else "-"))
    def _calStrip(self,i):
        """always-visible status: which whole-recording calibrations this view is using, at THIS frame."""
        def tag(name,state,detail=""):
            colr={"ok":"#0a7a2f","gap":"#c77700","no":"#c0141c"}[state]; sym={"ok":"&#10004;","gap":"&#9888;","no":"&#10008;"}[state]
            return "<span style='color:%s'><b>%s %s</b> %s</span>"%(colr,sym,name,detail)
        cal=self.calib; parts=[]
        src="from WHOLE RECORDING" if getattr(self,'_src',None) else "this file"
        parts.append(tag("blinks","ok" if cal is not None else "no"))
        parts.append(tag("pixel map","ok" if cal is not None else "no"))
        L=(cal or {}).get('limbus')
        if L is None: parts.append(tag("limbus","no","not calibrated - per-frame guess"))
        elif 0<=i<len(L[0]) and np.isfinite(L[0][i]): parts.append(tag("limbus","ok","R %.0f px"%L[2][i]))
        else: parts.append(tag("limbus","gap","no good segment here - NOT shown"))
        e=getattr(self,'eye3d',None)
        if e is None: parts.append(tag("3D model","no","not computed"))
        elif 0<=i<len(e['ok']) and e['ok'][i]: parts.append(tag("3D model","ok"))
        else: parts.append(tag("3D model","gap","not confident at this frame"))
        self.lblCalStrip.setText("<b>calibration (%s):</b> &nbsp; "%src+" &nbsp;|&nbsp; ".join(parts))
    @staticmethod
    def _methodsOut(a):
        """BOTH boundary methods (the measured one + the comparison), with their 360-angle radius profiles."""
        if not a.get('ok'): return None
        def one(m):
            pr=m.get('prof')
            return dict(method=m.get('method'),noncirc_pct=None if not np.isfinite(m.get('nc',np.nan)) else round(float(m['nc']),3),
                        coverage_pct=None if m.get('cov') is None else round(float(m['cov']),1),
                        profile_px=None if pr is None else [None if not np.isfinite(v) else round(float(v),2) for v in pr])
        out=[one(a)]
        if a.get('alt') is not None: out.append(one(a['alt']))
        return out
    def _modelParams(self):
        if not hasattr(self,'cbModelShadow'): return dict(MODEL_DEFAULTS)
        return dict(model_shadow_show=self.cbModelShadow.isChecked(),model_glint_mask_show=self.cbModelGlint.isChecked(),
                    model_apply=self.cbModelApply.isChecked(),model_excl_below_pct=self.slModelExcl.value(),
                    model_undo_below_pct=self.slModelUndo.value(),model_ambient=float(self.spModelAmb.value()),
                    model_lut_version=self._modelLut)
    def _applyModelParams(self,pa):
        """model settings from a record (missing keys -> MODEL_DEFAULTS, i.e. OFF), signals blocked."""
        d=dict(MODEL_DEFAULTS); d.update({k:pa[k] for k in MODEL_KEYS if k in pa and pa[k] is not None})
        for w,v in ((self.cbModelShadow,d["model_shadow_show"]),(self.cbModelGlint,d["model_glint_mask_show"]),(self.cbModelApply,d["model_apply"])):
            w.blockSignals(True); w.setChecked(bool(v)); w.blockSignals(False)
        for w,v in ((self.slModelExcl,d["model_excl_below_pct"]),(self.slModelUndo,d["model_undo_below_pct"])):
            w.blockSignals(True); w.setValue(int(v)); w.blockSignals(False)
        self.spModelAmb.blockSignals(True); self.spModelAmb.setValue(float(d["model_ambient"])); self.spModelAmb.blockSignals(False)
    def _modelSettings(self):
        from eyemodel.shadow_overlay import ModelSettings
        amb=self.spModelAmb.value()
        return ModelSettings(excl_below=self.slModelExcl.value()/100.0,undo_below=self.slModelUndo.value()/100.0,ambient=None if amb<0 else amb)
    def _applyModel(self,a,kw):
        """Unity model for the current frame: overlay data (self._model) and, with 'apply', a second analyze pass on the
        undone image with the excluded points MISSING and the predicted glints masked. No state -> measures unchanged."""
        try:
            from eyemodel import shadow_overlay as SO
            st=self._modelSettings(); m=SO.model_for_frame(self.cur,a,self.path,self.fi,st)
        except Exception as e:
            self._model=None; self.lblModel.setText("model error: %s"%e); return a
        self._model=m; self._modelLut=m.get('lut_version'); self.lblModel.setText(m.get('message',''))
        if not self.cbModelApply.isChecked(): return a
        has_shadow=m.get('state') is not None and np.isfinite(m['f_edge']).any()
        has_gl=m['glint_pred'] is not None and m['glint_pred'].any()
        if not (has_shadow or has_gl): return a
        a2=analyze(self.cur,self.det,**kw,illum=m['illum'] if has_shadow else None,glint_pred=m['glint_pred'] if has_gl else None,
                   model_ambient=m.get('ambient') or 0.0,model_undo_below=st.undo_below)
        if a2.get('ok'): a2['model']=m; return a2
        return a
    def _paramsDict(self):
        """EVERY GUI setting (analysis + display + manual lid) as one dict: live sync, the per-clip record, restore."""
        rel_={"reliability_drop":True,"reliability_max_px":self.slRel.value()/10.0} if self.cbRelDrop.isChecked() else {}   # only written when ON: old records stay equal
        if self.cbProof.isChecked(): rel_["shadow_proof_edge"]=True
        return {**self._modelParams(),**rel_,"show_reliability":self.cbRel.isChecked(),"dark_offset":self.slDark.value(),"glint_thresh":self.slGl.value(),"glare_mask_px":self.slGlare.value(),"defect_mask_px":self.slDefect.value(),
                      "eyelid_mode":self._mode(),"shadow_reject_pct":self.slRej.value(),
                      "flatten":self.cbFlat.isChecked(),"flatten_strength_pct":self.slFlat.value(),"flatten_scope":self.cbScope.currentText(),
                      "confidence_zones":self.cbConf.isChecked(),"min_edge_contrast":self.slConf.value(),"shadow_depth_px":self.slDepth.value(),"boundary":self.cbBound.currentText(),"track_manual_lid":self.cbTrackLid.isChecked(),"use_manual_lid":self.cbUseManual.isChecked(),
                      "grad_window_px":self.slWin.value(),"grad_min_strength":self.slMinG.value()/10.0,
                      "show_delta":self.cbDelta.isChecked(),"show_missing":self.cbMiss.isChecked(),"show_eyelid":self.cbLid.isChecked(),
                      "show_center":self.cbCen.isChecked(),"mark_stuck":self.cbStuck.isChecked(),
                      "detect_limbus":self.cbLimb.isChecked(),"show_limbus":self.cbShowLimb.isChecked(),"he_shape":self.cbHeShape.currentText(),"he_filter":self.cbHeVer.currentText(),
                      "center_method":self.cbCenter.currentText(),"compare_boundary":self.cbCompare.isChecked(),"blink_margin":self.slBlinkPad.value(),"blink_source":"new" if self.cbNewBlinks.isChecked() else "calib","spike_tol_px":self.slSpike.value(),"lid_margin_px":self.slLidBand.value(),"detector_min_conf_pct":self.slMinConf.value(),"shape_correction":self.cbShapeCorr.isChecked(),
                      "show_other_boundary":self.cbShowAlt.isChecked(),"show_centers":self.cbShowCtrs.isChecked(),
                      "pupil_size_min":self.spMin.value(),"pupil_size_max":self.spMax.value(),
                      "lower_lid":{"mode":self.cbLower.currentText(),"points":[[round(float(x),1),round(float(y),1)] for x,y in self.manual_lo_pts]},
                      "manual_lid":{"active":self.manual_up is not None,"n_points":len(self.manual_pts),"placing":self.bPlaceLid.isChecked(),
                                    "points":[[round(float(x),1),round(float(y),1)] for x,y in self.manual_pts],
                                    "kind":self._lidKind(),"up_coef":[float(c) for c in lid_coef(self.manual_up)] if self.manual_up is not None else None,
                                    "ref_frame":self.lid_ref['frame'] if self.lid_ref is not None else None,
                                    "track":{"dx":round(self._lidShift[0],1),"dy":round(self._lidShift[1],1),"match":round(self._lidShift[2],3),"lost":bool(self._lidShift[3])}}}
    # ---- per-clip RECORD (GUI_RECORDS/<clip>/): nothing the user does is lost --------------------------------
    # settings_timeline.json : keyframes {frame: settings}. A change made while at frame f applies from f onward,
    #                          until the next keyframe; revisiting a frame restores the settings in effect there.
    # history.jsonl          : append-only log of every keyframe ever written (old values are never lost)
    # frames.jsonl           : append-only log of every settled view: frame, settings key, measurements
    # review.jsonl           : the user's verdicts / notes (also appended to GUI_RECORDS/REVIEW_LOG.csv)
    # lidref_f<frame>.npz    : manual-lid click-frame patches, so a restored manual lid tracks exactly as before
    DISPLAY_KEYS=("show_reliability","show_delta","show_missing","show_eyelid","show_center","mark_stuck","show_limbus","show_other_boundary","show_centers")
    REC_ROOT=os.environ.get("IRIS_GUI_RECORDS","D:/Komisaruk_Lab/Iris Study/GUI_RECORDS")
    def _recDir(self):
        return os.path.join(self.REC_ROOT,os.path.splitext(os.path.basename(self.path))[0]) if self.path else None
    @staticmethod
    def _skey(pa):
        """settings identity: everything except per-frame state (lid tracking result, 'placing' toggle)."""
        q=json.loads(json.dumps(pa)); ml=q.get("manual_lid",{}) or {}
        for k in Main.DISPLAY_KEYS: q.pop(k,None)
        for k in ("track","placing","n_points","kind","up_coef"): ml.pop(k,None)   # kind/up_coef follow from the points
        return json.dumps(q,sort_keys=True)
    def _recLoad(self):
        self._tl={}; self._recLast=None; self._applying=False
        f=os.path.join(self._recDir(),"settings_timeline.json")
        if os.path.exists(f):
            try: self._tl={int(k):v for k,v in json.load(open(f)).items()}
            except Exception as e: self.lblStat.setText("timeline unreadable: %s"%e)
        self._mbLoad(); self._wfLoad(); self._pinsLoad(); self._recInfo()
    def _mbLoad(self):
        self._mb={}; self._mbAnchor=None
        f=os.path.join(self._recDir() or "","manual_blinks.json")
        if os.path.exists(f):
            try: self._mb={int(k):int(v) for k,v in json.load(open(f))['frames'].items()}
            except Exception as e: self.lblStat.setText("manual blinks unreadable: %s"%e)
        self._mbInfo()
    def _mbInfo(self):
        if not hasattr(self,'lblMB'): return
        mb=getattr(self,'_mb',{}); n={k:sum(1 for v in mb.values() if v==k) for k in (2,1,0)}
        a="   range start: frame %d"%self._mbAnchor if self._mbAnchor is not None else ""
        self.lblMB.setText("manual blink marks: %d full, %d partial, %d not-blink frames%s"%(n[2],n[1],n[0],a))
    def _mbSetAnchor(self):
        self._mbAnchor=int(self.fi); self._mbInfo()
    def _markBlink(self,k):
        """mark the current frame (or range start..current) as full (2) / partial (1) / not a blink (0); None clears."""
        if not self.path: return
        a=self._mbAnchor if self._mbAnchor is not None else int(self.fi); f0,f1=sorted((a,int(self.fi)))
        for f in range(f0,f1+1):
            if k is None: self._mb.pop(f,None)
            else: self._mb[f]=int(k)
        self._mbAnchor=None
        d=self._recDir(); os.makedirs(d,exist_ok=True); now=C.QDateTime.currentDateTime().toString(C.Qt.ISODate)
        tmp=os.path.join(d,"manual_blinks.json.tmp")
        json.dump(dict(codes={"2":"full blink","1":"partial blink","0":"not a blink (overrides automatic)"},
                       frames={str(f):v for f,v in sorted(self._mb.items())}),open(tmp,"w"),indent=0)
        os.replace(tmp,os.path.join(d,"manual_blinks.json"))
        with open(os.path.join(d,"manual_blinks_history.jsonl"),"a") as fh:
            fh.write(json.dumps(dict(time=now,first=f0,last=f1,mark={2:"full",1:"partial",0:"not blink",None:"clear"}[k]))+"\n")
        self._mbInfo(); self._drawTimeline(); self.redraw()
    def _recInfo(self):
        if hasattr(self,'lblRec'):
            n=len(getattr(self,'_tl',{}))
            self.lblRec.setText("record: %s  -  %d settings keyframe%s"%(os.path.basename(self._recDir() or "-"),n,"" if n==1 else "s"))
    def _settingsAt(self,i):
        tl=getattr(self,'_tl',{})
        if not tl: return (None,None)
        ks=[k for k in tl if k<=i]
        k=max(ks) if ks else min(tl)                    # before the first keyframe: the first keyframe's settings
        return (k,tl[k])
    def _lidRefFromRec(self,ml):
        """reload the click-frame patch of a recorded manual lid (exact points + frame)."""
        try:
            rf=ml.get("ref_frame")
            if rf is None: return False
            z=np.load(os.path.join(self._recDir(),"lidref_f%06d.npz"%int(rf)))
            if np.allclose(z['pts'],np.array(self.manual_pts,float)):
                self.lid_ref=dict(patch=z['patch'],x0=int(z['x0']),y0=int(z['y0']),frame=int(z['frame'])); self._lidShift=(0.0,0.0,1.0,False); return True
        except Exception: pass
        return False
    def _followTimeline(self,i):
        """before showing frame i: put the GUI in the settings in effect at i (if they differ from what is shown)."""
        k,pa=self._settingsAt(i)
        if pa is None or self._skey(pa)==self._skey(self._paramsDict()): return
        keep={k:v for k,v in self._paramsDict().items() if k in self.DISPLAY_KEYS}   # what the user chose to SEE stays
        self._applying=True
        try: self._applyParams(dict(pa,**keep),lambda:self._lidRefFromRec(pa.get("manual_lid",{}) or {}))
        finally: self._applying=False
        self.lblStat.setText("frame %d: settings of keyframe %d restored"%(i,k))
    def _record(self):
        """called after each settled view: settings changed here -> new keyframe; always log the view."""
        st=self._live_state
        if not st or not self.path or st.get('video_path')!=self.path or getattr(self,'_applying',False): return
        d=self._recDir(); os.makedirs(d,exist_ok=True); fr=int(st['frame']); pa=st['params']; now=C.QDateTime.currentDateTime().toString(C.Qt.ISODate)
        k,cur=self._settingsAt(fr)
        if cur is not None and self._skey(cur)!=self._skey(pa) and fr in getattr(self,'_pins',set()):
            # PIN PROTECTION (2026-12-20, Valentin): a ✔ pin is only replaced by clicking ✔ again. Changes made while
            # standing ON a pinned frame are a preview: shown, logged, NOT saved; leaving the frame restores the pin.
            if getattr(self,'_pinWarned',None)!=(fr,self._skey(pa)):
                self._pinWarned=(fr,self._skey(pa))
                with open(os.path.join(d,"history.jsonl"),"a") as f: f.write(json.dumps(dict(time=now,frame=fr,preview_on_pin=True,settings=pa))+"\n")
            self.lblStat.setText("frame %d is a ✔ pin: this change is a PREVIEW (not saved). Click ✔ use this to replace the pin."%fr)
        elif cur is None or self._skey(cur)!=self._skey(pa):
            self._tl[fr]=json.loads(json.dumps(pa))
            tmp=os.path.join(d,"settings_timeline.json.tmp"); json.dump({str(a):b for a,b in sorted(self._tl.items())},open(tmp,"w"),indent=1)
            os.replace(tmp,os.path.join(d,"settings_timeline.json"))
            with open(os.path.join(d,"history.jsonl"),"a") as f: f.write(json.dumps(dict(time=now,frame=fr,replaced_keyframe=k,settings=pa))+"\n")
            self._recInfo()
        key=(fr,self._skey(pa))
        if key!=self._recLast:
            self._recLast=key
            with open(os.path.join(d,"frames.jsonl"),"a") as f:
                f.write(json.dumps(dict(time=now,frame=fr,t_s=round(fr/self.fps,4),keyframe=self._settingsAt(fr)[0],measure=st.get('measure')))+"\n")
            self._csvRow(d,now,fr,st.get('measure') or {})
    CSV_COLS=["time","frame","t_s","settings_keyframe","ok","confidence","blink","diameter_px","noncirc_pct","coverage_pct",
              "method","noncirc_method_pct","coverage_method_pct","method2","noncirc_method2_pct","coverage_method2_pct",
              "lid_cover","openness","limbus_R_px","eyelid_mode","manual_lid"]
    def _csvRow(self,d,now,fr,m):
        """MAUI-style plain per-frame CSV (Excel), one row per SHOWN frame, written as the video plays
        (GUI_RECORDS/<clip>/frames_live.csv). Revisited frames add a new row; the latest row per frame is current."""
        try:
            f=os.path.join(d,"frames_live.csv"); new=not os.path.exists(f)
            ms=(m.get('methods') or [])+[{},{}]; pa=self._live_state.get('params',{}) if hasattr(self,'_live_state') else {}
            v=[now,fr,round(fr/self.fps,4),self._settingsAt(fr)[0],m.get('ok'),m.get('confidence'),m.get('blink'),m.get('diameter_px'),
               m.get('noncirc_pct'),m.get('coverage_pct'),ms[0].get('method'),ms[0].get('noncirc_pct'),ms[0].get('coverage_pct'),
               ms[1].get('method'),ms[1].get('noncirc_pct'),ms[1].get('coverage_pct'),m.get('lid_cover'),m.get('openness'),
               m.get('limbus_R_px'),pa.get('eyelid_mode'),bool((pa.get('manual_lid') or {}).get('active'))]
            with open(f,"a") as fh:
                if new: fh.write(",".join(self.CSV_COLS)+"\n")
                fh.write(",".join("" if x is None else str(x) for x in v)+"\n")
        except Exception: pass
    def _pinsFile(self): return os.path.join(self._recDir() or "","pins.json")
    def _pinsLoad(self):
        self._pins=set()
        try:
            f=self._pinsFile()
            if os.path.exists(f): self._pins=set(int(x) for x in json.load(open(f))['pins'])
        except Exception as e: self.lblStat.setText("pins unreadable: %s"%e)
    def _useThis(self):
        """'use this from here': pin the current settings at this frame; they apply until the next pin (or the end).
        Unpinned keyframes between here and the next pin are removed (logged in history.jsonl)."""
        if not self.path: return
        self._writeLive(); fr=int(self.fi); pa=self._paramsDict()
        nxt=min([k for k in self._pins if k>fr] or [10**9])
        d=self._recDir(); os.makedirs(d,exist_ok=True); now=C.QDateTime.currentDateTime().toString(C.Qt.ISODate)
        drop=sorted(k for k in self._tl if fr<k<nxt and k not in self._pins)
        with open(os.path.join(d,"history.jsonl"),"a") as f:
            for k in drop: f.write(json.dumps(dict(time=now,frame=k,removed_keyframe=k,reason="✔ use this at frame %d"%fr,settings=self._tl[k]))+"\n")
            f.write(json.dumps(dict(time=now,frame=fr,pinned=True,settings=pa))+"\n")
        for k in drop: self._tl.pop(k)
        self._tl[fr]=json.loads(json.dumps(pa)); self._pins.add(fr)
        tmp=os.path.join(d,"settings_timeline.json.tmp"); json.dump({str(a):b for a,b in sorted(self._tl.items())},open(tmp,"w"),indent=1)
        os.replace(tmp,os.path.join(d,"settings_timeline.json"))
        tmp=self._pinsFile()+".tmp"; json.dump({"pins":sorted(self._pins)},open(tmp,"w")); os.replace(tmp,self._pinsFile())
        self._recInfo(); self._drawTimeline()
        self.lblStat.setText("✔ settings of frame %d used until %s (replaced keyframes %s)"%(fr,"the next ✔ at %d"%nxt if nxt<10**9 else "the end",drop))
    def _clearPin(self):
        """remove the ✔ pin AT THIS FRAME only, and its keyframe (logged); earlier settings apply here again."""
        if not self.path: return
        fr=int(self.fi)
        if fr not in self._pins: self.lblStat.setText("no ✔ pin at frame %d (pins: %s)"%(fr,sorted(self._pins))); return
        k=fr; d=self._recDir(); now=C.QDateTime.currentDateTime().toString(C.Qt.ISODate)
        with open(os.path.join(d,"history.jsonl"),"a") as f:
            f.write(json.dumps(dict(time=now,frame=k,unpinned=True,removed_keyframe=k if k!=0 else None,settings=self._tl.get(k)))+"\n")
        self._pins.discard(k)
        if k!=0: self._tl.pop(k,None)
        tmp=os.path.join(d,"settings_timeline.json.tmp"); json.dump({str(a):b for a,b in sorted(self._tl.items())},open(tmp,"w"),indent=1)
        os.replace(tmp,os.path.join(d,"settings_timeline.json"))
        tmp=self._pinsFile()+".tmp"; json.dump({"pins":sorted(self._pins)},open(tmp,"w")); os.replace(tmp,self._pinsFile())
        self._followTimeline(fr); self.redraw(); self._recInfo(); self._drawTimeline()
        self.lblStat.setText("✖ removed the ✔ pin at frame %d (kept in history.jsonl)"%k)
    def _review(self,verdict):
        """the user's verdict / note on the shown frame, with the settings in effect (also -> REVIEW_LOG.csv)."""
        if not self.path: return
        self._writeLive()                                # make sure this exact view is recorded first
        note=self.edNote.text().strip(); now=C.QDateTime.currentDateTime().toString(C.Qt.ISODate); fr=int(self.fi)
        side=os.path.splitext(self.path)[0]+".json"; meta=json.load(open(side)) if os.path.exists(side) else {}
        e=dict(time=now,clip=os.path.basename(self.path),subject=meta.get("subject"),task=meta.get("task"),frame=fr,t_s=round(fr/self.fps,3),
               verdict=verdict,note=note,keyframe=self._settingsAt(fr)[0],measure=self._live_state.get('measure'))
        d=self._recDir(); os.makedirs(d,exist_ok=True)
        with open(os.path.join(d,"review.jsonl"),"a") as f: f.write(json.dumps(e)+"\n")
        import csv
        lp=os.path.join(self.REC_ROOT,"REVIEW_LOG.csv"); new=not os.path.exists(lp)
        with open(lp,"a",newline="",encoding="utf-8") as f:
            w=csv.writer(f)
            if new: w.writerow(["time","subject","task","clip","frame","t_s","verdict","note","settings_keyframe"])
            w.writerow([now,e['subject'],e['task'],e['clip'],fr,e['t_s'],verdict,note,e['keyframe']])
        self.edNote.clear(); self.lblStat.setText("saved: frame %d  %s  %s"%(fr,verdict,note))
    def _writeLive(self):
        try:
            os.makedirs(self.liveDir,exist_ok=True)
            v=self._live_vis
            if v is not None:
                if v.shape[1]>960:
                    sc=960.0/v.shape[1]; v=cv2.resize(v,None,fx=sc,fy=sc,interpolation=cv2.INTER_AREA)
                cv2.imwrite(os.path.join(self.liveDir,"view.png"),v)
            self._live_state["updated"]=C.QDateTime.currentDateTime().toString(C.Qt.ISODate)
            json.dump(self._live_state,open(os.path.join(self.liveDir,"state.json"),"w"),indent=2)
        except Exception:
            pass
        try: self._record()
        except Exception as e: self.lblStat.setText("RECORD NOT SAVED: %s"%e)
    def showImg(self,bgr,target=None):
        target=target or self.view
        rgb=np.ascontiguousarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)); h,w,_=rgb.shape
        qi=G.QImage(rgb.data,w,h,3*w,G.QImage.Format_RGB888)
        target.setPixmap(G.QPixmap.fromImage(qi).scaled(target.size(),C.Qt.KeepAspectRatio,C.Qt.SmoothTransformation))
    def resizeEvent(self,e):
        if self.cap is not None and hasattr(self,'cur'): self.redraw()
        super().resizeEvent(e); C.QTimer.singleShot(0,self._drawTimeline)
    def trackAll(self):
        if self.cap is None: return
        p,_=W.QFileDialog.getSaveFileName(self,"Save CSV",self.path.replace(".mp4","_track.csv"),"CSV (*.csv)")
        if not p: return
        pa=self._params(); rows=[]; profs=[]; self.prog.setRange(0,self.n)
        orig=self._paramsDict(); lastk=object()          # each frame is measured with the settings IN EFFECT there (timeline)
        for i in range(self.n):
            g=self.frame(i)
            if g is None: break
            k,pk=self._settingsAt(i)
            if pk is not None and k!=lastk:
                lastk=k; self._applying=True
                try: self._applyParams(pk,lambda:self._lidRefFromRec(pk.get('manual_lid',{}) or {}))
                finally: self._applying=False
                pa=self._params()
            pa['manual_up']=self._lidFor(g,i)
            if self._mode()=="lid+lash+sam": pa['sam_up']=self._samUpper(i)
            if self.cbLower.currentText()=="SAM": pa['manual_lo']=self._samLower(i); pa['lower']="auto" if pa['manual_lo'] is not None else "off"
            a=analyze(g,self.det,**pa,compare=True,prev_el=self._prevEl(i),limbus_cal=self._limbusCal(i),shape_corr=self._shapeCorr(i)); self._keepEl(a,i)
            al=a.get('alt') if a['ok'] else None
            if a['ok']: profs.append((i,a.get('prof'),al.get('prof') if al is not None else None)); self._wfStore(i,a)
            tr=self._manualOn() and self.cbTrackLid.isChecked() and self.lid_ref is not None
            dx,dy,sc,lost=self._lidShift
            bk=self._blinkAt(i); ok=a['ok'] and bk!=2       # full blink: measures left blank (no pupil to measure)
            op=a.get('openness') if a['ok'] else None; lc=a.get('lid_cover') if a['ok'] else None
            rows.append("%d,%.3f,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s"%(i,i/self.fps,
                "%.1f"%a['cx'] if ok else "","%.1f"%a['cy'] if ok else "",
                "%.2f"%a['nc'] if ok and np.isfinite(a['nc']) else "","%.0f"%a['cov'] if ok else "",
                "%.0f"%dy if tr else "","%.3f"%sc if tr else "","%d"%lost if tr else "",
                ("%d"%bk) if self.calib is not None else "","%.3f"%op if op is not None else "","%.3f"%lc if lc is not None else "")
                +",%s,%.3f,%s"%(a.get('locator','') if a['ok'] else "",a['conf'],"" if self._settingsAt(i)[0] is None else self._settingsAt(i)[0])
                +",%s,%s,%s,%s"%(a.get('method','') if a['ok'] else "",al.get('method','') if al is not None else "",
                                 "%.3f"%al['nc'] if al is not None and np.isfinite(al.get('nc',np.nan)) else "","%.1f"%al['cov'] if al is not None and al.get('cov') is not None else ""))
            if i%25==0: self.prog.setValue(i); self.lblStat.setText("tracking %d/%d"%(i,self.n)); W.QApplication.processEvents()
        open(p,"w").write("frame,t_s,cx,cy,noncirc_pct,coverage_pct,lid_dy_px,lid_match,lid_lost,blink,openness_irisdiam,lid_cover,locator,detector_conf,settings_keyframe,method,method_other,noncirc_other_pct,coverage_other_pct\n"+"\n".join(rows))
        if profs:                                       # 360-angle radius profiles of BOTH methods, every measured frame
            nan=np.full(NANG,np.nan)
            np.savez_compressed(os.path.splitext(p)[0]+"_profiles.npz",frame=np.array([f_ for f_,_,_ in profs]),
                                measured=np.array([q if q is not None else nan for _,q,_ in profs],float),other=np.array([q if q is not None else nan for _,_,q in profs],float))
        json.dump(dict(video=self.path,timeline={str(a):b for a,b in sorted(getattr(self,'_tl',{}).items())},settings_if_no_timeline=orig),
                  open(os.path.splitext(p)[0]+"_settings.json","w"),indent=1)   # exactly which settings made this CSV
        self._applying=True
        try: self._applyParams(orig,lambda:self._lidRefFromRec(orig.get('manual_lid',{}) or {}))
        finally: self._applying=False
        self.prog.setValue(self.n); self.lblStat.setText("saved "+os.path.basename(p)); self.goto(self.fi)
    def exportVid(self):
        if self.cap is None: return
        p,_=W.QFileDialog.getSaveFileName(self,"Save overlay",self.path.replace(".mp4","_overlay.mp4"),"MP4 (*.mp4)")
        if not p: return
        pa=self._params(); g0=self.frame(0); h,w=g0.shape
        vw=cv2.VideoWriter(p,cv2.VideoWriter_fourcc(*'mp4v'),self.fps,(w,h)); self.prog.setRange(0,self.n)
        orig=self._paramsDict(); lastk=object()          # 2026-12-24: the settings IN EFFECT at each frame, as trackAll (the overlay = the CSV)
        for i in range(self.n):
            g=self.frame(i)
            if g is None: break
            k,pk=self._settingsAt(i)
            if pk is not None and k!=lastk:
                lastk=k; self._applying=True
                try: self._applyParams(pk,lambda:self._lidRefFromRec(pk.get('manual_lid',{}) or {}))
                finally: self._applying=False
                pa=self._params()
            pa['manual_up']=self._lidFor(g,i)
            if self._mode()=="lid+lash+sam": pa['sam_up']=self._samUpper(i)
            if self.cbLower.currentText()=="SAM": pa['manual_lo']=self._samLower(i); pa['lower']="auto" if pa['manual_lo'] is not None else "off"
            a=analyze(g,self.det,**pa,prev_el=self._prevEl(i),limbus_cal=self._limbusCal(i),shape_corr=self._shapeCorr(i)); self._keepEl(a,i); vis=cv2.cvtColor(a.get('img',g),cv2.COLOR_GRAY2BGR)
            if a['ok']:
                for j,(px,py) in enumerate(a['pts']): cv2.circle(vis,(int(px),int(py)),2,(0,0,255) if a['miss'][j] else (0,255,0),-1)
                cv2.drawMarker(vis,(int(a['cx']),int(a['cy'])),(0,0,255),cv2.MARKER_CROSS,20,2)
                cv2.putText(vis,"f%d nc %s cov %.0f%%"%(i,"%.1f"%a['nc'] if np.isfinite(a['nc']) else "--",a['cov']),(20,30),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,255),2)
            vw.write(vis)
            if i%25==0: self.prog.setValue(i); self.lblStat.setText("exporting %d/%d"%(i,self.n)); W.QApplication.processEvents()
        self._applying=True
        try: self._applyParams(orig,lambda:self._lidRefFromRec(orig.get('manual_lid',{}) or {}))
        finally: self._applying=False
        vw.release(); self.prog.setValue(self.n); self.lblStat.setText("saved "+os.path.basename(p)); self.goto(self.fi)

if __name__=="__main__":
    app=W.QApplication(sys.argv); m=Main()
    if len(sys.argv)>1 and os.path.exists(sys.argv[1]): m._noRestore=True
    # open MAXIMIZED on the screen it was last closed on; first time: the last (non-primary) screen (2026-12-20)
    _st=C.QSettings("Komisaruk","IrisInspect"); _scr=app.screens(); _name=_st.value("screen","")
    _pick=[q for q in _scr if q.name()==_name] or [q for q in _scr if q is not app.primaryScreen()] or _scr
    m.setGeometry(_pick[0].availableGeometry().adjusted(40,40,-40,-40)); m.showMaximized()
    def _saveScreen():
        try: _st.setValue("screen",m.screen().name())
        except Exception: pass
    app.aboutToQuit.connect(_saveScreen)
    if getattr(m,'_noRestore',False): m.load(sys.argv[1])     # e.g. a TASK_CLIPS clip
    sys.exit(app.exec_())
