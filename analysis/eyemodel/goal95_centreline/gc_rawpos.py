"""FINAL POSITIONS IN THE SINGLE RAW FRAMES. Every lash of a solution (trace_K<sol>_<g>) is carried by the frame's map into the raw frame (native pixels, no resampling of the image), then all lashes are fitted
jointly there, positions free, no moves, no tie between frames. The across-line shift of every point is read in reference coordinates and averaged over frames. The map only gives the start and the common coordinates.
START=1 : start 1 px to the side (does the measurement come back, or does it echo its start?).   usage: gc_rawpos.py <sol, {g} = stretch> [stretches]   -> raw_<sol>.pkl"""
from gc_clump import *
import mc2_gpu; (None if mc2_gpu._held else mc2_gpu.acquire("goal95 raw positions"))
import torch, gc_bez as BZ
from gc_bezsearch import pts
ST=float(os.environ.get("START","0")); STEP=6; B=6; PAD=14
def measure(d,g,frames,start=0.):
    c=GR[g][0]; P0=[resample(pts(C)) for C in d["C"]]; keep=[i for i,p in enumerate(P0) if len(p)>=12]; P0=[P0[i] for i in keep]; N=[(lambda t:np.stack([-t[:,1],t[:,0]],1))(tang(p)) for p in P0]; REF=np.array([X0,Y0],float); off={}
    for b in range(0,len(frames),B):
        fr=frames[b:b+B]; W=[]; 
        for f in fr: m=Map(c,f); q=[m(p+start*n+REF) for p,n in zip(P0,N)]; W.append((m,q,np.floor(np.concatenate(q).min(0)).astype(int)-PAD,np.ceil(np.concatenate(q).max(0)).astype(int)+PAD))
        w=max((hi-lo)[0] for _,_,lo,hi in W); h=max((hi-lo)[1] for _,_,lo,hi in W); I=np.full((len(fr)*(h+16),w),100.,np.float32); M=np.zeros_like(I); Cs=[]; qs=[]
        for k,(f,(m,q,lo,hi)) in enumerate(zip(fr,W)):
            im=raw(c,f); lo=np.maximum(lo,0); a=im[lo[1]:lo[1]+h,lo[0]:lo[0]+w]; y=k*(h+16); I[y:y+a.shape[0],:a.shape[1]]=a; yy,xx=np.mgrid[:a.shape[0],:a.shape[1]]; gl=~DA.sparkle(a,np.zeros(a.shape,bool)); near=np.zeros(a.shape,np.uint8); hull=cv2.convexHull(np.round(np.concatenate(q)-lo).astype(np.int32)); cv2.fillConvexPoly(near,hull,1); near=cv2.dilate(near,np.ones((15,15),np.uint8)); M[y:y+a.shape[0],:a.shape[1]]=(gl&(near>0)); Cs+=[BZ.bez_of(p-lo+[0,y]) for p in q]; qs.append((m,lo,y))
        par={k:np.concatenate([d["par"][k][keep]]*len(fr)) for k in d["par"]}
        f_=BZ.fitb(torch.as_tensor(I,device="cuda"),torch.as_tensor(M,device="cuda"),Cs,par,None,its=250,KB=14,bgw=2.); n=len(P0)
        for k,f in enumerate(fr):
            m,lo,y=qs[k]; o=[]
            for i in range(n):
                R=m.inv(resample(pts(f_["C"][k*n+i],200))-[0,y]+lo)-REF; ix=np.arange(0,len(P0[i]),STEP); v=[]
                for p,nn in zip(P0[i][ix],N[i][ix]):                       # where the frame's curve crosses the normal of the reference curve
                    e=R-p; al=np.abs(e@np.array([nn[1],-nn[0]])); j=al.argmin(); v.append((e[j]@nn) if al[j]<2 and abs(e[j]@nn)<8 else np.nan)
                cn=f_["con"][k*n+i]; o.append((np.array(v),float(np.median(cn))))
            off[f]=o
        mc2_gpu.between()
    return dict(keep=keep,P=[p[::STEP] for p in P0],N=[n_[::STEP] for n_ in N],frames=list(frames),off=[np.array([off[f][i][0] for f in frames]) for i in range(len(P0))],con=np.array([[off[f][i][1] for f in frames] for i in range(len(P0))]))
if __name__=="__main__":
    sol=sys.argv[1]; out={}
    for g in (sys.argv[2] if len(sys.argv)>2 else "bacde"):
        d=pickle.load(open(OUT+f"trace_K{sol.format(g=g)}.pkl","rb")); fr=list(GR[g][1]); r=measure(d,g,fr); out[g]=r; h=len(fr)//2; A=[np.nanmean(o[:h],0) for o in r["off"]]; Bm=[np.nanmean(o[h:],0) for o in r["off"]]; dd=np.abs(np.concatenate(A)-np.concatenate(Bm)); m=np.abs(np.concatenate([np.nanmean(o,0) for o in r["off"]])); s=np.concatenate([np.nanstd(o,0) for o in r["off"]])
        print(f"{NAME[g]}: lashes {len(r['P'])} frames {len(fr)} | raw frames against the stack line: mean |shift| {np.nanmean(m):.2f} median {np.nanmedian(m):.2f} | frame to frame sd median {np.nanmedian(s):.2f} | first against second half mean {np.nanmean(dd):.2f} median {np.nanmedian(dd):.2f} (same lash set: precision only)",flush=True)
        if ST: q=measure(d,g,fr[:B],ST); e=np.concatenate([(np.nanmean(x,0)-np.nanmean(y[:B],0)) for x,y in zip(q["off"],r["off"])]); print(f"   started {ST} px to the side: left over after the fit, median {np.nanmedian(np.abs(e)):.2f} mean {np.nanmean(np.abs(e)):.2f} px",flush=True)
    pickle.dump(out,open(OUT+f"raw_{sol.replace('{g}','x')}.pkl","wb"))
