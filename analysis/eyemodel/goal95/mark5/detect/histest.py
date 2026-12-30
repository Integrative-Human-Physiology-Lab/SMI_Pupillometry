# Valentin's trident + K settings (corrected eyeball), unchanged, on every open frame: darkness under each shadow against the same shadow moved sideways
import sys,json,glob;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import kboth as B
B.init();kt5,np=B.kt5,B.np;src=sorted(glob.glob("detect/valentin_fit_*.json"))[-1];o=json.load(open(src));k=o["cast"]["knobs"];print(src,"set at frame",o["frame"]-42699)
T5=json.load(open("detect/trident5.json"));X=json.load(open("detect/long5.json"));DX=list(range(-60,61,5));R={}
def line(n,f):
    if n=="K":
        p=k["K"];return kt5.cast(B.PT[f],B.hg([p[a] for a in("h0","h1","hm","ht")]),p["up"],k["lamp"])
    e=k["L"+n];q=np.array(T5[str(f)][n])
    if n=="19" and n in X[str(f)]:q=np.vstack([q,X[str(f)][n]])
    t=np.linspace(0,1,len(q));t=np.arange(len(q))/(len(q)-1);return kt5.cast(q,np.maximum(0,e["h0"]+(e["h1"]-e["h0"])*t+4*t*(1-t)*e["hm"]),e["up"],k["lamp"])
for n in("18","?","19","K"):
    A=[];C=[]
    for f in B.FR:
        c=line(n,f)-[900,0];c=c[np.isfinite(c).all(1)];D,ok=B.S[f];r=[]
        for d in DX:
            i=np.round(c+[d,0]).astype(int);i=i[(i[:,0]>=0)&(i[:,0]<787)&(i[:,1]>=0)&(i[:,1]<1080)];z=ok[i[:,1],i[:,0]];r.append(D[i[:,1],i[:,0]][z].mean() if z.sum()>4 else np.nan)
            if d==0:C.append(z.sum()/max(len(c),1))
        A.append(r)
    A=np.array(A);m=np.nanmean(A,0);best=[DX[int(np.nanargmax(a))] if np.isfinite(a).any() else None for a in A]
    print({"18":"left","?":"middle","19":"right","K":"K"}[n],"| at your place %.2f%% darker, clear part %.0f%% | by sideways move:"%(m[DX.index(0)],100*np.mean(C)),dict(zip(DX[::2],m[::2].round(1).tolist())),"| best move over all frames %+d px (%.2f)"%(DX[int(np.nanargmax(m))],np.nanmax(m)),"| frames darker than 0:",int((A[:,DX.index(0)]>0).sum()),"of",len(A))
