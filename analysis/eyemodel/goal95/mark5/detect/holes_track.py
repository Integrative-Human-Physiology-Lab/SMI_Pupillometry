# Valentin #167: clumps with holes. a hole = gap closed in by finder lines in ONE frame. it keeps its shape while the lid moves only if its lashes move together. common lash coordinates, inside openings, then across openings. control: every frame shifted by its own 14-46 px; second control: hole shape of another hole of the same size
import numpy as np,cv2,pickle
Z=np.load("detect/_dir_tmp.npz");PR=Z["PR"].max(1);HG=Z["HG"];ep=Z["ep"];bd=Z["bd"];dk=Z["dkA"];lo=Z["lo"];n,H,W=PR.shape;zone=(dk<30)&bd
def holes(P):
    w=((P>90)|~zone).astype(np.uint8);w=cv2.dilate(w,np.ones((2,2),np.uint8));m,lab,st,ce=cv2.connectedComponentsWithStats(1-w,connectivity=4);o=[]
    for i in range(1,m):
        a=st[i,4];x,y,ww,hh=st[i,:4]
        if not 40<=a<=2500 or x<3 or y<3 or x+ww>W-3 or y+hh>H-3:continue
        M=(lab[y:y+hh,x:x+ww]==i);ring=cv2.dilate(M.astype(np.uint8),np.ones((5,5),np.uint8)) if False else None
        if (~zone[max(0,y-3):y+hh+3,max(0,x-3):x+ww+3]).mean()>.02:continue   # closed by lines, not by the border of the zone
        o.append((x,y,M,a,ce[i]))
    return o
HO=[holes(p) for p in PR];print("holes per frame: median %d, area median %d px2"%(np.median([len(h) for h in HO]),np.median([q[3] for h in HO for q in h])),flush=True)
def iou(a,b,sh=(0,0),slack=4):   # best overlap within a small shift (the clump may move a little as one body)
    A=np.zeros((H+20,W+20),bool);A[a[1]+10:a[1]+10+a[2].shape[0],a[0]+10:a[0]+10+a[2].shape[1]]=a[2];x0,y0,x1,y1=a[0]-6,a[1]-6,a[0]+a[2].shape[1]+26,a[1]+a[2].shape[0]+26;best=0
    for dy in range(-slack,slack+1,2):
        for dx in range(-slack,slack+1,2):
            X=b[0]+sh[0]+dx+10;Y=b[1]+sh[1]+dy+10;h,w=b[2].shape
            if X<0 or Y<0 or X+w>W+20 or Y+h>H+20:continue
            i=(A[Y:Y+h,X:X+w]&b[2]).sum();best=max(best,i/(a[3]+b[3]-i))
    return best
def seen(a,k,sh):
    b=[q for q in HO[k] if abs(q[4][0]+sh[0]-a[4][0])<16 and abs(q[4][1]+sh[1]-a[4][1])<16 and .4<q[3]/a[3]<2.5];return max([iou(a,q,sh) for q in b] or [0])
def shift(k,on):g=np.random.default_rng(300+k);return tuple(int(v) for v in g.choice([-1,1],2)*g.integers(14,47,2)) if on else (0,0)
res={};ue,ct=np.unique(ep,return_counts=True)
for e in ue[ct>=15]:
    F=np.nonzero(ep==e)[0];A,B=F[::2],F[1::2];m="opening %d (%d frames):"%(HG[F[0]],len(F))
    for on in(1,0):
        K=[]
        for k in A[::2]:
            for a in HO[k]:
                aa=(a[0]+shift(k,on)[0],a[1]+shift(k,on)[1],a[2],a[3],a[4]+np.array(shift(k,on)))
                if aa[0]<3 or aa[1]<3 or aa[0]+a[2].shape[1]>W-3 or aa[1]+a[2].shape[0]>H-3:continue
                s=[seen(aa,j,shift(j,on)) for j in A if j!=k];v=np.mean(np.array(s)>.5)
                if v>=.4:K.append((v,aa))
        K.sort(key=lambda q:-q[0]);U=[]
        for v,a in K:
            if any(iou(a,u[1])>.3 for u in U):continue
            c=np.array([seen(a,j,shift(j,on)) for j in B])
            if (c>.5).mean()>=.35:U.append((v,a,(c>.5).mean(),np.median(c[c>.3]) if (c>.3).any() else 0))
        m+=" %s %d holes hold their shape"%("SCRAMBLED" if on else "| REAL",len(U))
        if not on:res[int(HG[F[0]])]=U;m+=" (areas %s; seen in %s of unseen frames)"%([int(u[1][3]) for u in U][:12],np.round([u[2] for u in U][:12],2))
    print(m,flush=True)
# do they come back after blinks?
E_=list(res)
if len(E_)>1:
    T=[];N=[]
    for a in E_:
        for u in res[a]:
            for b in E_:
                if a!=b:T.append(max([iou(u[1],w[1],slack=8) for w in res[b]] or [0]));N.append(max([iou(u[1],w[1],(int(np.sign(np.random.default_rng(len(N)).normal())*30),20),slack=8) for w in res[b]] or [0]))
    print("same hole in another opening (overlap > .5): %.2f of %d, pushed aside %.2f"%(np.mean(np.array(T)>.5),len(T),np.mean(np.array(N)>.5)))
pickle.dump(dict(res=res,lo=lo),open("detect/holes_track.pkl","wb"));print("HOLESDONE")
