"""LID MODEL for the Kalman tracker (Valentin 2026-12-30: the lid is the roller coaster track). Learned from this person's own blinks, tested on the blink left out.
SHAPE: height h of the lid line in the middle -> whole line (9 places); h = one number, shape = running average over the other blinks near that height, closing and opening apart or together.
MOTION: where is the lid in the next frame, from this and the last frame only: stay | same speed | learned (other blinks: next step for a similar height and speed).
Height = measured line blend/top.npz, itself a measurement, not truth. python run.py tracker/lidtrack_model.py"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from parts import *
X=np.linspace(60,740,9).astype(int);cs=[c for c in rt.FF if c!=13]
Y={c:np.array([np.asarray(S.K.TOP[f],float)[X] for f in rt.FF[c]]) for c in cs};H={c:Y[c][:,4] for c in cs}
def blink(c):h=H[c];b=np.median(h[2:14]);k=np.where(h>b+25)[0];k=k[(k>=14)&(k<=36)];return b,max(k.min()-1,1),min(k.max()+1,len(h)-2)
B={c:blink(c) for c in cs}
def shape(c,h,v,bw=25,split=False,only=None):   # line minus its height, averaged over other blinks
    n=d=0.
    for o in (only or cs):
        if o==c:continue
        V=np.r_[0,np.diff(H[o])];w=np.exp(-((H[o]-h)/bw)**2/2)*(1 if not split else np.where(np.sign(V)==np.sign(v),1,.15))+1e-9*np.exp(-np.abs(H[o]-h)/40);n=n+(w[:,None]*(Y[o]-H[o][:,None])).sum(0);d+=w.sum()
    return h+n/d
def nxt(c,h,v,bh=60,bv=45):
    n=d=0.
    for o in cs:
        if o==c:continue
        a,b,e=B[o];i=np.arange(max(2,b-4),min(e+6,len(H[o])-1));h0=H[o][i];v0=h0-H[o][i-1];w=np.exp(-((h0-h)/bh)**2/2-((v0-v)/bv)**2/2);n+=(w*(H[o][i+1]-h0)).sum();d+=w.sum()
    return h+n/d if d>.05 else h+v
if __name__=="__main__":
    print("clip: open height, blink frames, deepest px");[print(" ",c+1,round(B[c][0]),B[c][1]+1,B[c][2]+1,round(H[c].max()),"steps",np.diff(H[c])[B[c][1]:B[c][2]].round().astype(int).tolist()) for c in cs]
    R=[];M=[]
    for c in cs:
        b0,a,e=B[c];op=np.median(Y[c][2:14]-H[c][2:14,None],0)
        for i in range(a,e+1):
            h=H[c][i];v=h-H[c][i-1];t=Y[c][i];k=np.arange(9)!=4;f=lambda p:np.abs(p-t)[k].mean();R.append((c+1,i+1,h-b0,f(h+op),f(shape(c,h,v)),f(shape(c,h,v,split=True))))
            M.append((c+1,i+1,h-b0,abs(H[c][i+1]-h),abs(h+v-H[c][i+1]),abs(nxt(c,h,v)-H[c][i+1]),abs(v)))
    R=np.array(R);M=np.array(M)
    print("\nSHAPE, height given, mean error px over the line: open shape moved | learned | learned, closing/opening apart")
    for lo,hi in((-99,50),(50,150),(150,300),(300,999)):
        k=(R[:,2]>=lo)&(R[:,2]<hi);print("  lid %4d..%3d px down, n %3d: "%(lo,hi,k.sum()),R[k,3:].mean(0).round(1),"median",np.median(R[k,3:],0).round(1))
    print("  better than open shape in",sum(R[R[:,0]==c+1,4].mean()<R[R[:,0]==c+1,3].mean() for c in cs),"of",len(cs),"blinks")
    print("MOTION, next frame, error px: stay | same speed | learned")
    for n,k in(("all blink frames",M[:,0]>0),("next step > 40 px",M[:,3]>40)):print("  %-18s n %3d"%n if 0 else "  %-18s n %3d"%(n,k.sum()),M[k,3:6].mean(0).round(1),"median",np.median(M[k,3:6],0).round(1))
    print("  learned beats stay in",sum(M[M[:,0]==c+1,5].mean()<M[M[:,0]==c+1,3].mean() for c in cs),"and same speed in",sum(M[M[:,0]==c+1,5].mean()<M[M[:,0]==c+1,4].mean() for c in cs),"of",len(cs))
    np.savez(os.environ["LASH_DATA"]+"/tracker/lidtrack_model.npz",R=R,M=M,X=X)
    import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
    F,ax=plt.subplots(1,2,figsize=(15,6.5));
    for c in cs:
        a,e=B[c][1:];ax[0].plot(np.arange(a-3,e+7)-int(np.argmax(H[c])),(H[c][a-3:e+7]-B[c][0])/57.4,"o-",ms=4,label="clip %d"%(c+1))
    ax[0].invert_yaxis();ax[0].set_xlabel("frames from the lowest point");ax[0].set_ylabel("lid drop, mm");ax[0].set_title("Every blink: how the lid falls and rises");ax[0].legend(ncol=2,fontsize=8);ax[0].grid(alpha=.3)
    m=int(np.median([B[c][0] for c in cs]))
    for d in range(0,501,50):
        for s,q in((1,"-"),(-1,"--")):ax[1].plot(X,shape(None,m+d,s*50,split=True),q,color=plt.cm.viridis(d/500),lw=2)
    ax[1].invert_yaxis();ax[1].set_title("The track: learned lid line at each height (solid closing, dashed opening)");ax[1].set_xlabel("px across the picture");ax[1].set_ylabel("px down");plt.tight_layout();plt.savefig(os.environ["LASH_DATA"]+"/tracker/lidtrack_model.png",dpi=80)
