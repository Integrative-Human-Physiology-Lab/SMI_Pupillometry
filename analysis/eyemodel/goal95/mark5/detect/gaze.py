# where the eye looks in each frame, from the measured pupil centre (raw picture px): unit axis of the cornea from the ball centre. apparent pupil 9.9 mm in front of the ball centre (13 mm apex - 3.05 mm)
import numpy as np,fan_eye as E;from scipy.optimize import least_squares
ZP=np.load("../../../fullrec/frames.npz",allow_pickle=True)["pupil_full"]
def axis(f,d=9.9):   # E.BALL must be set for the clip
    p=ZP[f]-[900,0]
    if not np.isfinite(p).all():
        g=np.arange(max(f-15,0),f+16);k=np.isfinite(ZP[g]).all(1)
        if not k.any():return None
        p=ZP[g[k][np.argmin(abs(g[k]-f))]]-[900,0]
    v=lambda t:np.array([t[0],t[1],-np.sqrt(max(1-t[0]**2-t[1]**2,1e-6))]);t=least_squares(lambda t:E.cam(d*v(t)[None])[0]-p,[0.,0.],bounds=([-.8,-.8],[.8,.8])).x;return v(t)
_C={}
def clip_axes(c,fr):   # junk pupils (closed lid) rejected: more than 8 deg from the running median, or looking more than 35 deg down
    key=(c,tuple(fr))
    if key not in _C:
        fr=np.array(fr);A=np.array([axis(f) if np.isfinite(ZP[f]).all() else [np.nan]*3 for f in fr],float);ang=np.degrees(np.arcsin(np.clip(A[:,:2],-1,1)));med0=np.nanmedian(ang,0);ok=np.isfinite(A).all(1)&(ang[:,1]>-35);m=np.array([np.nanmedian(ang[(abs(fr-f)<=8)&ok],0) if ((abs(fr-f)<=8)&ok).any() else med0 for f in fr]);ok&=(abs(ang-m)<8).all(1);t=np.stack([np.interp(fr,fr[ok],ang[ok,j]) for j in(0,1)],1);s=np.sin(np.radians(t));_C[key]=np.c_[s,-np.sqrt(1-(s**2).sum(1))]
    return _C[key]
