# width of gaps between two followed lash lines, on many rows, 19 frames: inside K (14 to 15) and between K and the trident (15 to the next line on the right). lines followed along each row on the finder map (smooth path), so a line that fades for some frames is carried and marked weak
import pickle,numpy as np
from scipy.ndimage import gaussian_filter as G
Q=pickle.load(open("detect/hole_kinds.pkl","rb"));P=Q["P"];F=sorted(P);T=np.array([G(P[f],(2.5,.7)) for f in F]);M=Q["M"]>0;h0=F.index(Q["h0"]);n,H,W=T.shape;off=Q["off"]
def follow(y,x0):   # sideways path from frame h0 both ways, at most 3 px per frame
    xs=np.arange(max(1,x0-14),min(W-1,x0+15));p=np.zeros(n);
    for sg in(1,-1):
        fr=range(h0,n) if sg==1 else range(h0,-1,-1);fr=list(fr);c=np.where(np.abs(xs-x0)<=1,0,-1e9)+T[fr[0],y,xs];bk=[]
        for f in fr[1:]:
            S=c[:,None]-np.where(np.abs(xs[:,None]-xs[None])<=3,.05*np.abs(xs[:,None]-xs[None]),1e9);bk.append(S.argmax(0));c=S.max(0)+T[f,y,xs]
        j=int(c.argmax());pt=[j]
        for b in bk[::-1]:j=int(b[j]);pt.append(j)
        for f,j in zip(fr,pt[::-1]):p[f]=xs[j]
    return p,np.array([T[f,y,int(p[f])] for f in range(n)])
R={"inside K":[],"K / trident":[]};pos={k:[] for k in R}
def rid(v):return [i for i in range(2,W-2) if v[i]>.35 and v[i]==v[i-2:i+3].max()]
for y in range(10,H-10,5):
    r=rid(T[h0,y]);m=np.flatnonzero(M[y])
    if len(m)<15 or len(r)<3:continue
    lo_,hi=m[0],m[-1];right=min(r,key=lambda v:abs(v-hi))
    if abs(right-hi)>5:continue
    inn=[v for v in r if lo_-5<=v<right-9];out=[v for v in r if v>right+9]
    for k,o in(("inside K",inn[-1] if inn else None),("K / trident",out[0] if out else None)):
        if o is None:continue
        a,sa=follow(y,o);b,sb=follow(y,right);d=np.abs(a-b);ok=(sa>.25)&(sb>.25)
        if ok.sum()<10:continue
        R[k].append((y+off[1],d[h0],np.std(d[ok]),np.median(np.abs(np.diff(d))[ok[1:]&ok[:-1]]),(~ok).mean(),np.where(ok,d,np.nan)))
for k,v in R.items():
    if not v:print(k,"no rows");continue
    a=np.array([z[:5] for z in v],float);D=np.array([z[5] for z in v]);D=D-np.nanmedian(D,1,keepdims=True);c=np.nanmedian(D,0);print("%-12s rows %d (y %d-%d), width median %.0f px | change over the 19 frames: sd %.2f px (%.0f %% of the width), step from frame to frame %.2f px | common to all rows: sd %.2f | line too weak in %.0f %% of frames"%(k,len(v),a[0,0],a[-1,0],np.median(a[:,1]),np.median(a[:,2]),100*np.median(a[:,2]/a[:,1]),np.median(a[:,3]),np.nanstd(c),100*a[:,4].mean()));print("    widening over time, middle of the rows:",np.round(c,1))
A,B=(np.array([z[2] for z in R[k]]) for k in R)
if len(A) and len(B):
    Y={z[0]:z[2] for z in R["K / trident"]};pr=[(z[2],Y[z[0]]) for z in R["inside K"] if z[0] in Y];print("same row, inside changes less than between: %d of %d"%(sum(a<b for a,b in pr),len(pr)))
