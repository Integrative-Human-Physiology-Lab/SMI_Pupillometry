"""The LASH LINE: where the upper lashes grow out of the lid (2026-12-29, Valentin). NOT the lid of the pupil tool: that one is the lid edge
(or its shadow) on the eyeball and exists only while the eye is open. The lash line exists in every frame, also with the eye shut.
Lashes start along it, or a little above or below (the roots are a band), and may grow down, up or across it: it is not a border for lashes.
  top    = upper end of the roots (skin edge); easy with the eye shut or half shut
  bottom = lower end of the roots (upper edge of the pale strip of the lid); only seen with the eye wide open
Drawn by hand on one or more frames, followed into every other frame by lid_follow (from the drawn frame closest in time that matches).
Kept in GUI_RECORDS/<clip>/lash_line.json. No Qt here. Nothing in the pupil measurement reads this file."""
import os,json,numpy as np,lid_follow as LF
KINDS=("top","bottom");MIN_SPAN=300
def curve(pts,x):
    """smooth line through the clicks (monotone cubic, no overshoot); nan outside the clicks"""
    from scipy.interpolate import PchipInterpolator
    p=np.asarray(pts,float);p=p[np.argsort(p[:,0])];p=p[np.r_[True,np.diff(p[:,0])>.5]];return PchipInterpolator(p[:,0],p[:,1],extrapolate=False)(np.asarray(x,float))
class LashLine:
    def __init__(s,folder,video=""):
        s.f=os.path.join(folder,"lash_line.json") if folder else None;s.video=video;s.P={k:{} for k in KINDS};s.R={};s.C={}
        if s.f and os.path.exists(s.f):
            q=json.load(open(s.f));[s.P[k].update({int(i):[tuple(a) for a in v] for i,v in q.get("lines",{}).get(k,{}).items()}) for k in KINDS]
    def save(s):
        if not s.f:return
        os.makedirs(os.path.dirname(s.f),exist_ok=True);t=s.f+".tmp"
        with open(t,"w") as h:json.dump(dict(what="lash line = where the upper lashes grow out; full-frame px; never used for the pupil",video=s.video,lines={k:{str(i):[[round(a,1),round(b,1)] for a,b in v] for i,v in sorted(d.items())} for k,d in s.P.items()}),h,indent=1)
        os.replace(t,s.f)
    def set(s,k,i,pts):
        if pts:s.P[k][i]=list(pts)
        else:s.P[k].pop(i,None)
        s.R.pop((k,i),None);s.C.clear();s.save()
    def ref(s,k,i,gray_of):
        if (k,i) not in s.R:
            p=np.asarray(sorted(s.P[k][i]),float);R=None
            if len(p)>=3 and np.ptp(p[:,0])>=MIN_SPAN:
                g=gray_of(i)
                if g is not None:x=np.arange(max(0.,np.ceil(p[0,0])),min(g.shape[1]-1.,p[-1,0]),4.);R=LF.reference(g,x,curve(p,x))
            s.R[k,i]=R
        return s.R[k,i]
    def at(s,k,i,gray,gray_of):
        """line k in frame i -> dict(xs, ys, match, frm) or None when not drawn or not found. a drawn frame gives the drawn line (match 1)"""
        D=s.P[k]
        if i in D and len(D[i])>=2:x=np.arange(np.ceil(min(a for a,_ in D[i])),max(a for a,_ in D[i]),4.);return dict(xs=x,ys=curve(D[i],x),match=1.,frm=i)
        if (k,i) in s.C:return s.C[k,i]
        best=None
        for j in sorted((j for j in D if len(D[j])>=3),key=lambda j:abs(j-i))[:3]:
            r=s.ref(k,j,gray_of)
            if r is None:continue
            y,q=LF.find(r,gray)
            if q>=(LF.MIN_MATCH if k=="top" else .53) and (best is None or q>best["match"]+.1):best=dict(xs=r["xs"],ys=y,match=q,frm=j)
        if k=="bottom" and best is not None:      # must lie below the top line, at a believable distance (wide open: 85-115 px in BN; wrong places had less, crossings or more)
            t=s.at("top",i,gray,gray_of)
            if t is None:best=None
            else:
                w=best["ys"]-np.interp(best["xs"],t["xs"],t["ys"],left=np.nan,right=np.nan);w=w[np.isfinite(w)]
                if len(w)<20 or np.mean(w>0)<.95 or not 30<np.median(w)<160:best=None
        if len(s.C)>4000:s.C.clear()
        s.C[k,i]=best;return best
