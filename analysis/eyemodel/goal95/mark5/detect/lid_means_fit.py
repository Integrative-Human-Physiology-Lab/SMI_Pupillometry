# clean averages at several lid heights: lash lines redrawn on them; per lash one lamp + tip height + rise chosen on all lid heights but one, scored on the one left out; against slid / mirrored placements through the same search. rival: streak pattern glued to the lid. receiver = white of the eye (12 mm ball; gazes are mixed in the averages)
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import pickle,numpy as np,cv2,fan_eye as E,shadow_heights as SH;from subpix_real import ridgepath
E.BALL[:]=np.array(E.G["T"][0])+[-2.78,0,0];M=pickle.load(open("detect/lid_means2.pkl","rb"));V=pickle.load(open("detect/fan_data.pkl","rb"))[0];LD=pickle.load(open("detect/layer_data.pkl","rb"));good=pickle.load(open("clean/detect/fan_data.pkl","rb"))[0];FR=sorted(M,key=lambda f:M[f]["lid"][500]);n=len(FR);AX=np.array([-1.,0,0]);u=np.linspace(0,1,24);TIP=np.arange(1.5,8.01,.1);CD=[(l,r,t) for l in("near","far") for r in(1.,2.) for t in TIP]
D=[];OK=[];DS=[]
def lashfree(f):   # below the lashes of this frame: clip 1's own lash mask without its iris cut (the iris is cut frame by frame in the averages)
    lo=cv2.imread(f"v/lashnet2/{f}.png",0)[:,:787]>90;lo[760:]=False;l=LD[f]["lid"];yy=np.arange(1080)[:,None];band=lo&(yy>l[None]-20)&(yy<l[None]+260);last=np.array([np.flatnonzero(band[:,i])[-1] if band[:,i].any() else -1 for i in range(787)],float);last=np.where(last<0,l+20,last);
    # only below the lowest lash of the column (envelope over 41 px), 12 px clear
    env=cv2.dilate(last.astype(np.float32)[None],np.ones((1,41)))[0];return (yy>env[None]+12)[::2,::2]&(cv2.dilate(band.astype(np.uint8),np.ones((13,13)))[::2,::2]==0)

for f in FR:
    A=M[f]["mean"].astype(np.float32);bad=~np.isfinite(A);w=(~bad).astype(np.float32);g=np.where(bad,0,np.log(np.nan_to_num(A)+4)).astype(np.float32);B=lambda s:cv2.GaussianBlur(g,(0,0),s)/np.maximum(cv2.GaussianBlur(w,(0,0),s),.05)
    d=np.clip(np.where(bad,0,100*(B(16)-B(2))),-15,15).astype(np.float32);ok=lashfree(f)&(cv2.dilate(bad.astype(np.uint8),np.ones((25,25)))[::2,::2]==0);D.append(d[::2,::2]);ok&=(np.mgrid[:540,:394][0]*2>LD[f]['lid'][::2][None]+40)&(np.mgrid[:540,:394][0]*2<760)&(np.mgrid[:540,:394][0]*2<LD[f]['lid'][::2][None]+330);OK.append(ok)
DC=[d.copy() for d in D];OKC=[o.copy() for o in OK]   # contrast that sets how dark a casting lash pixel is (unchanged)
import os
if os.environ.get("AREA") in("2","3"):   # all the white that no lash covers; reflections out; lashes left out BEFORE the band filter, so that they leave no halo
    for i_,f in enumerate(FR):
        A=M[f]["mean"].astype(np.float32);l=LD[f]["lid"];yy=np.arange(1080)[:,None];net=cv2.imread(f"v/lashnet2/{f}.png",0)[:,:787];iris=~np.isfinite(A);X=np.nan_to_num(A);hi=(X>1.18*cv2.medianBlur(X.clip(0,255).astype(np.uint8),101)).astype(np.uint8);hi=cv2.morphologyEx(hi,cv2.MORPH_OPEN,np.ones((5,5),np.uint8));el=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))
        lash=cv2.dilate((net>45).astype(np.uint8),el(15))>0;gl=cv2.dilate(hi,el(25))>0;bad=iris|lash|gl|(yy<l[None]+10);w=(~bad).astype(np.float32);g=np.where(bad,0,np.log(X+4)).astype(np.float32);B=lambda s:cv2.GaussianBlur(g,(0,0),s)/np.maximum(cv2.GaussianBlur(w,(0,0),s),.02)
        ok=~bad&(cv2.dilate(iris.astype(np.uint8),el(25))==0)&(yy>l[None]+25)&(yy<800)&(np.arange(787)[None]<770)&(cv2.GaussianBlur(w,(0,0),16)>.2);D[i_]=np.clip(np.where(bad,0,100*(B(16)-B(2))),-15,15).astype(np.float32)[::2,::2];OK[i_]=ok[::2,::2]
        if os.environ["AREA"]=="3":   # only the streaks Valentin called shadows (A, B, C); his probable lashes 1 and 2 cut out, carried with the lid (.25 sideways, .75 down per px, measured)
            sh=np.array([.25,.75])*(l[500]-LD[FR[2]]["lid"][500]);cut=np.zeros((1080,787),np.uint8)
            for pl in([[418,636],[442,652],[468,672]],[[414,621],[440,622],[470,622]]):cv2.polylines(cut,[(np.array(pl)+sh).round().astype(np.int32)],False,1,17)
            c0,c1=np.array([265,505])+sh[0];xx=np.arange(787)[None];OK[i_]=(ok&(cut==0)&(xx>c0)&(xx<c1))[::2,::2]
P={}
for k in V:
    if k not in good:continue
    q=[]
    for f in FR:
        v=V[k];ff=f if f in v else min(v,key=lambda x:abs(x-f))
        if abs(ff-f)>3:q.append(None);continue
        p=SH.rs(v[ff] if v[ff][0,1]<=v[ff][-1,1] else v[ff][::-1],60);q.append(SH.rs(ridgepath(cv2.GaussianBlur(np.nan_to_num(M[f]["mean"],nan=100).astype(np.float32),(0,0),.7),p,2.2,R=5.)[0]))
    if sum(x is not None for x in q)>=5:P[k]=q
def table(q):
    S=np.full((len(CD),n),np.nan);N=np.zeros((len(CD),n))
    for i,p in enumerate(q):
        if p is None:continue
        for j,(l,r,t) in enumerate(CD):
            s=np.round(SH.cast(E.lift(p,1.36+(t-1.36)*u**r),np.array(E.G["L"][l],float),AX)/2).astype(int);g=(s[:,0]>=0)&(s[:,0]<394)&(s[:,1]>=0)&(s[:,1]<540);s=s[g];g=OK[i][s[:,1],s[:,0]];N[j,i]=g.sum();S[j,i]=D[i][s[g,1],s[g,0]].sum()
    return np.nan_to_num(S),N
def loo(q,full=False):
    S,N=table(q);num=den=0;ch=[]
    for i in range(n):
        T=np.arange(n)!=i;c=S[:,T].sum(1)/np.sqrt(N[:,T].sum(1)+20);c[N[:,T].sum(1)<20]=-9;j=c.argmax()
        if c[j]<=-9:continue
        num+=S[j,i];den+=N[j,i];ch.append(CD[j])
    return (num/den if den>=12 else np.nan,ch)
lid=[M[f]["lid"] for f in FR]
def slide(q,dx,mir,mid):
    o=[]
    for i,p in enumerate(q):
        if p is None:o.append(None);continue
        L=lambda x:np.interp(x,np.arange(787),lid[i]);x,r=p[:,0],p[0,0];X,R=(2*mid-x+dx,2*mid-r+dx) if mir else (x+dx,r+dx);o.append(np.c_[X,p[:,1]-L(r)+L(R)])
    return o
def job(k):
    q=P[k];mid=np.median([p[12,0] for p in q if p is not None]);a,ch=loo(q);w=np.array([loo(slide(q,d,False,mid))[0] for d in list(range(-160,-29,5))+list(range(30,161,5))]+[loo(slide(q,d,True,mid))[0] for d in range(-120,121,6)]);w=w[np.isfinite(w)];return k,a,ch,w
if __name__=="__main__":
    from multiprocessing import Pool
    print(n,"lid heights,",len(P),"lashes")
    with Pool(3) as p:R=p.map(job,list(P),chunksize=1)
    R=[(k,a,ch,w,(1+(w>=a).sum())/(1+len(w)) if np.isfinite(a) and len(w)>=20 else 1) for k,a,ch,w in R];R.sort(key=lambda r:r[4])
    for k,a,ch,w,p in R:print(k,"left-out contrast %+.2f | wrong median %+.2f 95%% %+.2f best %+.2f | p %.3f (%d) |"%(a,*( (np.median(w),np.percentile(w,95),w.max()) if len(w) else (np.nan,)*3),p,len(w)),[(c[0],round(float(c[2]),1),int(c[1])) for c in ch])
    pickle.dump((R,P,FR),open("detect/lid_means_fit.pkl","wb"))
